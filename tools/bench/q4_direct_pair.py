#!/usr/bin/env python3
"""Check completed Qwen4 Direct-SCAL logs in ABBA or ABBA BAAB order.

Use the same six prompt files twice per process. Check exit status, firmware
digest and input files separately. Only lengths and generated IDs occur in
every request record. This tool never opens a device.
"""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median
from typing import NamedTuple

PROMPTS = (36, 173, 116, 127, 97, 80)
# Rounded byte estimates from Qwen4 readout::{step,spec_step} for this exact
# context, vocabulary, drafter and precision. No physical counter is implied.
TRAFFIC = {
    "bf16": {0: 6904477332, 1: 9966021694, 3: 13896880494, 7: 20928833869},
    "hybrid-moe-fp8": {0: 5394210460, 1: 7484388422, 3: 9562631422, 7: 13224278676},
    "fp8": {0: 4499348132, 1: 6589526094, 3: 8667769094, 7: 12329416348},
}
SUMMARY = (
    r"^\[gaudium\] prefill: (\d+) tok in ([\d.]+) ms \([\d.]+ tok/s\) \| "
    r"decode: (\d+) tok in ([\d.]+) ms \([\d.]+ tok/s, [\d.]+ ms/step\) \| eos=(true|false)$"
)
REQUEST = re.compile(r"^\[gaudium\] request (\d+): prompt_tokens=(\d+) sampling: greedy$", re.M)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def one(pattern, text, name):
    hits = re.findall(pattern, text, re.M)
    require(len(hits) == 1, f"expected one {name}, found {len(hits)}")
    return hits[0]


def tokens(text):
    ids = json.loads(one(r"^TOKENS: (.*)$", text, "output ID list"))
    require(isinstance(ids, list) and ids and all(type(x) is int and 0 <= x < 248320 for x in ids),
            "invalid Qwen4 token IDs")
    return ids


def identity(reference, actual, label):
    require(len(reference) == len(actual), f"{label} length {len(actual)}, expected {len(reference)}")
    for pos, (a, b) in enumerate(zip(reference, actual)):
        require(a == b, f"{label} differs at position {pos}")


PLAN = re.compile(
    r"^\[gaudium\] Direct-SCAL plan parity=(\w+) group=(\d+) fused_chains=(\d+) "
    r"tpc_train_lengths=(\[[0-9, ]*\]) independent_pairs=(\d+) window_increments=(\[[0-9, ]*\]) "
    r"command_pages=(\d+) counters=(\[[0-9, ]*\])$"
)


def program_plans(text, schedule):
    """Check each resident program, including the unjoined readout."""
    lines = [line for line in text.splitlines() if line.startswith("[gaudium] Direct-SCAL plan ")]
    joined = schedule == "Token"
    order = ([("even", "0"), ("odd", "0"), ("shared", "2"), ("even", "3"), ("odd", "3")]
             if joined else [("even", "0"), ("even", "1"), ("odd", "0"), ("odd", "1"), ("shared", "2")])
    require(len(lines) == len(order), "missing or extra resident programs")
    plans = []
    for line, key in zip(lines, order):
        match = PLAN.fullmatch(line)
        require(match and match.groups()[:2] == key, f"missing or invalid program {key}")
        _, _, fused, trains, pairs, windows, pages, counters = match.groups()
        trains, windows, counters = map(json.loads, (trains, windows, counters))
        require(int(pages) > 0 and windows and all(0 < w < 128 for w in windows)
                and len(counters) == 2 and all(0 <= c < 32768 for c in counters)
                and all(2 <= n <= (64 if joined else 8) for n in trains), f"invalid program counts {key}")
        if joined:
            require(len(windows) == 1 and trains and counters[0] == 0
                    and (counters[1] == 0) == (key[0] == "shared"), f"invalid token program {key}")
        else:
            require(all(counters), f"empty completion target {key}")
        policy = "Grouped" if key[0] == "shared" and not joined else schedule
        require((policy != "Grouped" or len(windows) == 1)
                and (not int(fused) or policy in ("Fused", "TpcTrains", "Independent"))
                and (not trains or policy in ("TpcTrains", "Independent", "Token"))
                and (not int(pairs) or policy == "Independent"), f"unexpected grouping {key}")
        plans.append(dict(fused_chains=int(fused), tpc_train_lengths=trains, independent_pairs=int(pairs),
                          window_increments=windows, command_pages=int(pages), counters=counters))
    if joined:
        require(plans[0] == plans[1] and plans[3] == plans[4], "even and odd token schedules differ")
        groups = re.findall(r"^\[gaudium\] Direct-SCAL groups (\d\.\.\d): nodes=(\d+) "
                            r"windows=1 increments=(\d+)$", text, re.M)
        expected = [("0..2", "1500", plans[0]), ("2..3", "67", plans[2]), ("0..3", "1567", plans[3])]
        require(groups == [(group, nodes, str(plan["window_increments"][0])) for group, nodes, plan in expected],
                "inconsistent token groups")
    else:
        require(plans[:2] == plans[2:4], "even and odd schedules differ")
    pages = one(r"^\[gaudium\] Direct-SCAL prepared both parities, .*?, (\d+) command pages,",
                text, "resident command pages")
    require(sum(plan["command_pages"] for plan in plans) == int(pages), "wrong resident page count")
    result = dict(resident_pages=int(pages))
    if joined:
        result.update(bodies=plans[:1], head=plans[2], token=plans[3])
    else:
        result.update(bodies=plans[:2], head=plans[4])
    # Older logs predate the resident byte report. The plan includes the
    # command and kernel buffers in addition to the decoder allocation.
    if "HBM plan by part:" in text or " HBM bytes, SRAM " in text:
        gib = float(one(r"^\[gaudium\] HBM plan by part: ([\d.]+) GiB in \d+ buffers$", text, "HBM plan"))
        hbm, hot, scratch = map(int, one(r"^\[gaudium\] Direct-SCAL prepared both parities, \d+ kernels, "
                                       r"(\d+) HBM bytes, SRAM (\d+) hot \+ (\d+) scratch,", text, "residency"))
        require(math.isfinite(gib) and 0 < hbm <= (gib + .005) * 2**30
                and hot > 0 and scratch > 0, "inconsistent resident memory")
        result["memory"] = dict(plan_gib=gib, decoder_hbm_bytes=hbm,
                                hot_sram_bytes=hot, scratch_sram_bytes=scratch)
    return result


class Request(NamedTuple):
    prompt: int
    ttft: float
    decoded: int
    ms: float
    drain: float
    bell: float


class Trial(NamedTuple):
    policy: tuple[str, str]
    completions: list[list[int]]
    timings: list[Request]
    plans: dict
    controls: dict


def trial(text):
    require(not any(marker in text for marker in
                    ("[profile]", "teacher-forced", "sample-check:", "private state bytes", "saved private prefill",
                     "captured Qwen4", "shutdown error", "GENERATE FAIL")),
            "expected unmarked generation with fresh prefill")
    one(r"^\[gaudium\] Qwen4-35B-A3B BF16 Direct-SCAL ready in [\d.]+s, no libSynapse\.so$",
        text, "resident session")
    reader, schedule, paced = one(r"^\[gaudium\] Direct-SCAL reader=(\w+) schedule=(\w+)"
                                 r"(?: streamed=(true|false))?$", text, "policy")
    caps = one(r"^MME 31/32 G2M1 ABI 1 caps=(0x\w+) heartbeats advancing$", text, "ARC pair")
    # Pre-unification G2R1 logs have no pacing field and use the older capability word.
    g2r1 = ("0x7ff",) if paced or schedule == "Token" else ("0x3ff", "0x7ff")
    require(reader in ("Compact", "G2r1Parallel", "G2r1Reports") and
            caps in (("0x1ff",) if reader == "Compact" else g2r1), "reader and capabilities disagree")
    require(schedule in ("Windowed", "Fused", "TpcTrains", "Independent", "Token"), "unknown schedule")
    controls = dict(caps=caps, streamed=(paced == "true") if paced else None)
    if schedule == "Token":
        require(reader == "G2r1Reports", "token plan requires Reports")
        cpus, spin = one(r"^\[gaudium\] Direct-SCAL token setup: (\d+) CPUs, completion spin (true|false)$",
                         text, "token setup")
        require(int(cpus) > 0, "missing CPUs")
        controls.update(cpus=int(cpus), spin=spin == "true")
    if paced == "true":
        require(reader == "G2r1Reports" and schedule in ("Windowed", "TpcTrains"),
                "unexpected streamed schedule")
    if reader == "Compact":
        reader += "/" + one(r"^\[gaudium\] Direct-SCAL using (parallel|serial) MME readback\b",
                            text, "Compact readback")
    else:
        require(not re.search(r"Direct-SCAL using (serial|parallel) MME readback", text),
                "unexpected Compact reader on G2R1")

    requests = list(REQUEST.finditer(text))
    require([(int(h[1]), int(h[2])) for h in requests] == list(enumerate(PROMPTS * 2)),
            "expected the same six prompts twice")
    require(len(re.findall(r"^TOKENS:", text, re.M)) == len(requests), "wrong number of completions")
    completions, rows = [], []
    for i, h in enumerate(requests):
        end = requests[i+1].start() if i+1 < len(requests) else len(text)
        body = text[h.end():end]
        prompt, ttft, decoded, ms, eos = one(SUMMARY, body, "timing summary")
        launches = one(r"^\[gaudium\] method: K=0 BF16 Direct-SCAL greedy \| launches: (\d+) "
                       r"\| tokens/launch: 1\.000 \| ms/launch: [\d.]+$", body, "unit-step decode")
        drain, bell, programs = one(r"summed submit-to-drain ([\d.]+) ms, doorbells ([\d.]+) ms, "
                                    r"(\d+) programs, 640 routed WDs per ARC", body, "decoder counters")
        require(int(programs) == (1 if schedule == "Token" else 3), "wrong program count")
        drain, bell = float(drain), float(bell)
        ids = tokens(body)
        n, ttft, ms = int(decoded), float(ttft), float(ms)
        require(prompt == h[2] and launches == decoded and 0 < n == len(ids)-1 < 128
                and (eos == "true" or n == 127), f"inconsistent request {i}")
        require(all(math.isfinite(t) and t > 0 for t in (ttft, ms)), "invalid time")
        require(0 < bell <= drain and drain * n <= ms + 0.1, "invalid per-step timings")
        if i >= len(PROMPTS):
            identity(completions[i-len(PROMPTS)], ids, f"repeat request {i}")
        completions.append(ids)
        if i % len(PROMPTS):
            rows.append(Request(int(prompt), ttft, n, ms, drain, bell))
    return Trial((reader, schedule), completions, rows, program_plans(text, schedule), controls)


def rates(*rows: Request):
    ms = sum(row.ms for row in rows)
    ttft = sum(row.ttft for row in rows)
    n = sum(row.decoded for row in rows)
    return n * 1000 / ms, (n + len(rows)) * 1000 / (ttft + ms)


def score(rows):
    decode, wall = map(median, zip(*map(rates, rows)))
    traffic = decode * TRAFFIC["bf16"][0] / 1e9
    return dict(decode=decode, wall=wall, ms_step=median(r.ms/r.decoded for r in rows),
                ttft_ms=median(r.ttft for r in rows), prefill=median(r.prompt*1000/r.ttft for r in rows),
                drain_ms=median(r.drain for r in rows), doorbell_us=median(r.bell*1000 for r in rows),
                est_GB_s=traffic, est_peak_pct=traffic/24.5)


def compare(logs):
    runs = list(map(trial, logs))
    require(len(runs) in (4, 8), "expected ABBA or ABBA BAAB")
    order = "ABBABAAB"[:len(runs)]
    arms = {name: [run for run, side in zip(runs, order) if side == name] for name in "AB"}
    a1, b1 = runs[:2]
    for name, arm in arms.items():
        if "Token" not in (a1.policy[1], b1.policy[1]):
            require(arm[0].plans["head"] == a1.plans["head"], "shared prediction head changed")
        for run in arm:
            require(run.policy == arm[0].policy and run.controls == arm[0].controls, f"{name} changed policy")
            require(run.plans == arm[0].plans, f"{name} changed resident plans")
            for i, (ref, actual) in enumerate(zip(a1.completions, run.completions, strict=True)):
                identity(ref, actual, f"{name} request {i}")
    if a1.policy[1] == b1.policy[1]:
        require(a1.plans == b1.plans, "different plans for the same schedule")
        for field in ("cpus", "spin"):
            require(a1.controls.get(field) == b1.controls.get(field), f"token setup changed {field}")
    if a1.policy[0] == b1.policy[0]:
        require(a1.controls["caps"] == b1.controls["caps"], "capabilities changed for the same reader")
    result = dict(A=a1.policy, B=b1.policy, plans=dict(A=a1.plans, B=b1.plans),
                  order=order, controls=dict(A=a1.controls, B=b1.controls),
                  ids_checked=len(order) * sum(map(len, a1.completions)))
    for name, offset in (("second_pass", len(PROMPTS)-1), ("both_passes", 0)):
        a, b = ([row for run in arm for row in run.timings[offset:]] for arm in arms.values())
        # Wall includes the first token of each request.
        total_a, total_b = rates(*a), rates(*b)
        comparison = dict(A=score(a), B=score(b), pairs=len(a))
        for index, metric in enumerate(("decode", "wall")):
            comparison[metric + "_wins"] = sum(rates(y)[index] > rates(x)[index] for x, y in zip(a, b))
            comparison[metric + "_aggregate_gain_pct"] = 100 * (total_b[index] / total_a[index] - 1)
        result[name] = comparison
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+", metavar="LOG", help="A1 B1 B2 A2 [B3 A3 A4 B4]")
    args = parser.parse_args()
    try:
        require(len(args.logs) in (4, 8) and len({path.resolve() for path in args.logs}) == len(args.logs),
                "use four or eight distinct log files")
        print(json.dumps(compare(path.read_text() for path in args.logs), indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))
