#!/usr/bin/env python3
"""Check four completed, unmarked Qwen4 Direct-SCAL logs in ABBA order.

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

from q4_wave_gate import PROMPTS, REQUEST, SUMMARY, TRAFFIC, identity, one, require, tokens


PLAN = re.compile(
    r"^\[gaudium\] Direct-SCAL plan parity=(\w+) group=(\d+) fused_chains=(\d+) "
    r"tpc_train_lengths=(\[[0-9, ]*\]) independent_pairs=(\d+) window_increments=(\[[0-9, ]*\]) "
    r"command_pages=(\d+) counters=(\[[0-9, ]*\])$"
)


def program_plans(text, schedule):
    """Keep the exact executed schedule, including the shared grouped head."""
    lines = [line for line in text.splitlines() if line.startswith("[gaudium] Direct-SCAL plan ")]
    order = [("even", "0"), ("even", "1"), ("odd", "0"), ("odd", "1"), ("shared", "2")]
    require(len(lines) == len(order), "missing or extra resident programs")
    plans = []
    for line, key in zip(lines, order):
        match = PLAN.fullmatch(line)
        require(match and match.groups()[:2] == key, f"missing or invalid program {key}")
        _, _, fused, trains, pairs, windows, pages, counters = match.groups()
        trains, windows, counters = map(json.loads, (trains, windows, counters))
        require(int(pages) > 0 and windows and all(0 < w < 128 for w in windows)
                and len(counters) == 2 and all(0 < c < 32768 for c in counters)
                and all(2 <= n <= 8 for n in trains), f"invalid program counts {key}")
        policy = "Grouped" if key[0] == "shared" else schedule
        require((policy != "Grouped" or len(windows) == 1)
                and (not int(fused) or policy in ("Fused", "TpcTrains", "Independent"))
                and (not trains or policy in ("TpcTrains", "Independent"))
                and (not int(pairs) or policy == "Independent"), f"unexpected grouping {key}")
        plans.append(dict(fused_chains=int(fused), tpc_train_lengths=trains, independent_pairs=int(pairs),
                          window_increments=windows, command_pages=int(pages), counters=counters))
    require(plans[:2] == plans[2:4], "even and odd schedules differ")
    pages = one(r"^\[gaudium\] Direct-SCAL prepared both parities, .*?, (\d+) command pages,",
                text, "resident command pages")
    require(sum(plan["command_pages"] for plan in plans) == int(pages), "wrong resident page count")
    return dict(bodies=plans[:2], head=plans[4], resident_pages=int(pages))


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


def trial(text):
    require(not any(marker in text for marker in
                    ("[profile]", "teacher-forced", "sample-check:", "private state bytes", "GENERATE FAIL")),
            "expected unmarked generation with fresh prefill")
    one(r"^\[gaudium\] Qwen4-35B-A3B BF16 Direct-SCAL ready in [\d.]+s, no libSynapse\.so$",
        text, "resident session")
    reader, schedule = one(r"^\[gaudium\] Direct-SCAL reader=(\w+) schedule=(\w+)$", text, "policy")
    caps = one(r"^MME 31/32 G2M1 ABI 1 caps=(0x\w+) heartbeats advancing$", text, "ARC pair")
    require(reader in ("Compact", "G2r1Parallel", "G2r1Reports") and
            caps == ("0x1ff" if reader == "Compact" else "0x3ff"), "reader and capabilities disagree")
    require(schedule in ("Windowed", "Fused", "TpcTrains", "Independent"), "unknown schedule")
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
        drain, bell = one(r"summed submit-to-drain ([\d.]+) ms, doorbells ([\d.]+) ms, "
                          r"3 programs, 640 routed WDs per ARC", body, "decoder counters")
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
    return Trial((reader, schedule), completions, rows, program_plans(text, schedule))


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
    a1, b1, b2, a2 = map(trial, logs)
    for name, arm in (("A", (a1, a2)), ("B", (b1, b2))):
        require(arm[0].policy == arm[1].policy, f"{name} changed policy")
        require(arm[0].plans == arm[1].plans, f"{name} changed resident plans")
        require(arm[0].plans["head"] == a1.plans["head"], "shared prediction head changed")
        for run in arm:
            for i, (ref, actual) in enumerate(zip(a1.completions, run.completions, strict=True)):
                identity(ref, actual, f"{name} request {i}")
    if a1.policy[1] == b1.policy[1]:
        require(a1.plans == b1.plans, "different plans for the same schedule")
    result = dict(A=a1.policy, B=b1.policy, plans=dict(A=a1.plans, B=b1.plans),
                  ids_checked=4 * sum(map(len, a1.completions)))
    for name, offset in (("second_pass", len(PROMPTS)-1), ("both_passes", 0)):
        a, b = (first.timings[offset:] + second.timings[offset:] for first, second in ((a1, a2), (b1, b2)))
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
    parser.add_argument("logs", type=Path, nargs=4, metavar="LOG", help="A1 B1 B2 A2")
    args = parser.parse_args()
    try:
        require(len({path.resolve() for path in args.logs}) == 4, "use four distinct log files")
        print(json.dumps(compare(path.read_text() for path in args.logs), indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))
