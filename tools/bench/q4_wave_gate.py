#!/usr/bin/env python3
"""Offline Qwen4 Wave release check. See docs/measurements/qwen4-wave-mme/compact.md.

Input is verbose --dump-tokens output, including separate untimed profile logs
and TSVs. No subprocesses, model code, server or card access. Exit 0 on parity
and no measured slowdown, 1 on slowdown, 2 on incomplete evidence or mismatch.
"""

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

PRECISIONS = ("bf16", "hybrid-moe-fp8", "fp8")
WIDTHS = {"0": "0", "7": "7", "137": "1,3,7"}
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


def contract(text, precision, key, candidate, count):
    """A V1 fallback cannot pass as a V2 measurement, even with identical IDs."""
    require(not re.search(r"^FAIL:|^FATAL:|\[gaudium\].*(?:\bNaN\b|fault=[1-9])", text, re.M),
            "run reports a fault or nonfinite value")
    fw = one(r"^\[gaudium\] MME firmware .*?\(sha256 ([a-f0-9]{16}), ABI v1\)", text, "firmware")
    cores = one(r"^\[gaudium\] MME cores: (.+)$", text, "MME pair")
    require(fw in {"ea2502fe92eb28de", "c604f7051c1fbda8", "af807551f6be1574"}, "unknown firmware")
    compact = fw == "ea2502fe92eb28de"
    caps = "0x1ff" if compact else "0xff"
    require(f"verified on ARC 31 (caps={caps}) and ARC 32 (caps={caps})" in cores, "missing live V2 pair")
    if candidate:
        require("G2CF_MME_INDIRECT_V1+V2 " in cores, "V2 negotiation missing")
    planned = re.findall(r"^\[gaudium\] \S+ Wave MME mode 3, T=(\d+), (\d+) routed", text, re.M)
    expected = {int(k)+1 for k in WIDTHS[key].split(",")} if candidate and key != "0" else set()
    require(len(planned) == len(expected) and {int(t) for t, _ in planned} == expected
            and all(int(r) == int(t)*640 for t, r in planned),
            f"expected mode 3 recipe heights {sorted(expected)}")
    if compact:
        admitted = re.findall(r"^\[gaudium\] \S+ Wave MME mode 3, .*resident=true, compact=true$", text, re.M)
        require(len(admitted) == len(planned), "expected resident compact runs")
    label = ("" if key == "0" else "dflash2 ") + f"K={WIDTHS[key]} {precision.upper()} greedy"
    methods = re.findall(r"^\[gaudium\] method: (.+?) \|", text, re.M)
    require(methods == [label]*count, f"wrong method or missing requests for {label}")
    require(("[gaudium] lm-head: FP8 codes" in text) == (precision == "hybrid-moe-fp8"),
            "unexpected LM head precision")
    positions = 4096 if key == "0" else 8192
    require(f"qwen4 HBM plan (lanes=1, max_ctx=4096, positions={positions}, tile=64, moe=routed,"
            in text, "wrong batch, context or prefill tile")
    return fw


def timed(text, key, precision=None, *, warm=False):
    require("[profile] window" not in text and "teacher-forced" not in text, "instrumented timed run")
    prompts = PROMPTS * (2 if warm else 1)
    require(len(re.findall(r"^TOKENS:", text, re.M)) == len(prompts), "unexpected request count")
    requests = list(REQUEST.finditer(text))
    require([(int(m[1]), int(m[2])) for m in requests] == list(enumerate(prompts)),
            "wrong prompt sequence or incomplete timed run")
    ids, samples = [], []
    exercised = [set() for _ in range(2 if warm else 1)]
    for i, request in enumerate(requests):
        body = text[request.end():requests[i+1].start() if i+1 < len(requests) else None]
        prompt, ttft, decoded, ms, eos = one(SUMMARY, body, "timing summary")
        reported_prompt, reported_n, steps = one(
            r"\[gaudium\] qwen4 \(.+?\): prompt (\d+) tok, TTFT .*?, decode (\d+) tok in (\d+) steps",
            body, "step count")
        require((reported_prompt, reported_n) == (prompt, decoded), "timing summaries disagree")
        steps = int(steps)
        row = tokens(body)
        n = int(decoded)
        require(int(prompt) == prompts[i] and len(row) == n+1 and 1 <= steps <= n and
                len(row) <= 128 and (eos == "true" or len(row) == 128), f"bad lengths in request {i}")
        if key != "0":
            hist = one(r"\[gaudium\] qwen4 dflash2 widths: (.*)$", body, "width histogram")
            require(re.fullmatch(r"K=\d+ x\d+(, K=\d+ x\d+)*", hist), "invalid width histogram")
            bins = re.findall(r"K=(\d+) x(\d+)", hist)
            exercised[i // len(PROMPTS)].update(k for k, v in bins if int(v))
            require([k for k, _ in bins] == WIDTHS[key].split(",") and sum(int(v) for _, v in bins) == steps,
                    "width histogram does not account for all steps")
        else:
            require(n == steps, "non-unit K=0 acceptance")
            bins = [("0", steps)]
        ms, ttft = float(ms), float(ttft)
        require(all(math.isfinite(x) and x > 0 for x in (ms, ttft)), "invalid timing")
        ids.append(row)
        if i > len(prompts) - len(PROMPTS):
            sample = (n*1000/ms, len(row)*1000/(ttft+ms), ms/steps, n/steps, ttft)
            if precision:
                gb = sum(TRAFFIC[precision][int(k)]*int(v) for k, v in bins)/1e9
                sample += (gb/steps, gb*1000/ms, gb*1000/ms/24.5)
            samples.append(sample)
    if key != "0":
        require(all(seen == set(WIDTHS[key].split(",")) for seen in exercised),
                "not every advertised width ran in each pass")
    if warm:
        for i, got in enumerate(ids[len(PROMPTS):]):
            identity(ids[i], got, f"repeat request {i}")
        ids = ids[:len(PROMPTS)]
    names = ("decode", "wall", "cycle", "AL", "TTFT")
    if precision:
        names += ("est_GB/cycle", "est_GB/s", "est_peak_pct")
    return ids, dict(zip(names, map(statistics.median, zip(*samples)), strict=True))


def forced(text):
    ids = tokens(text)
    nll, ppl, count, top = one(
        r"^\[gaudium\] teacher-forced NLL: ([\d.]+) \| PPL: ([\d.]+) \((\d+) tokens, top-1 agree: ([\d.]+)%\)$",
        text, "teacher forcing report")
    prefix = json.loads(one(r"^\[gaudium\] prompt_tokens=16 ids=(\[.*\])$", text, "forced prefix"))
    require(isinstance(prefix, list) and len(prefix) == 16 and len(ids) == int(count) == 1708, "wrong forced sequence length")
    require(all(math.isfinite(float(x)) for x in (nll, ppl, top)) and
            0 <= float(top) <= 100 and float(nll) >= 0 and float(ppl) >= 1,
            "invalid forced score")
    rows = re.findall(r"\[gaudium\] qwen4 top20 @(\d+): (.*)$", text, re.M)
    require([int(i) for i, _ in rows] == list(range(len(ids))), "missing forced logit rows")
    for _, row in rows:
        values = row.split()
        require(len(values) == 20 and all(re.fullmatch(r"\d+:[-+.\deE]+", v) and
                math.isfinite(float(v.split(":")[1])) for v in values), "invalid forced logits")
    return prefix, ids, rows, (nll, ppl, top)


def ns(s):
    whole, frac = s.split(".")
    require(whole.isdigit() and frac.isdigit() and len(frac) == 3, "unexpected trace timestamp")
    return int(whole)*1000+int(frac)


def union(events, engines, start, stop):
    total, end = 0, start
    for a, b, engine in events:
        if engine in engines and b > end and a < stop:
            total += min(b, stop)-max(end, a)
            end = min(b, stop)
    return total


def profile(path, text):
    require("[profile] qwen4 request 0 decode launches 5-20 " in text, "wrong profile window")
    expected = int(one(r"\[profile\] window .*? over 16 launches .*?; (\d+) device events;", text, "16-step profile"))
    steps, events, previous, embedding, count = [], [], 0, False, 0

    def close():
        compute = {"MME", "TPC"}
        start = min(a for a, _, t in events if t in compute)
        stop = max(b for _, b, t in events if t in compute)
        span = stop-start
        times = [union(events, engines, start, stop) for engines in ({"MME"}, {"TPC"}, compute, compute | {"DMA"})]
        require(times[0] and times[1] and 0 < times[2] <= times[3] <= span, "invalid engine spans")
        steps.append((span, times[0], times[1], times[2], span-times[3]))
        return stop

    # A DMA may start in a gap or an earlier launch and cross the next embed.
    dma_end = 0
    with path.open(encoding="utf-8") as source:
        for line in source:
            a, d, engine, _, _, name = line.rstrip("\n").split("\t", 5)
            t = ns(a)
            require(t >= previous and engine in {"MME", "TPC", "DMA"}, "unordered or unknown profile event")
            count += 1
            previous = t
            end = t + ns(d)
            if engine == "DMA":
                dma_end = max(dma_end, end)
            else:
                embed = engine == "TPC" and name == "embed"
                if embed and not embedding:
                    if events:
                        require(close() <= t, "overlapping compute steps")
                    events = [(t, dma_end, "DMA")] if dma_end > t else []
                elif not events:
                    raise ValueError("incomplete first launch")
                embedding = embed
            if events or engine != "DMA":
                events.append((t, end, engine))
    require(count == expected and events, "truncated trace")
    close()
    require(len(steps) == 16, "wrong launch count")
    return dict(zip(("span", "MME", "TPC", "union", "idle"),
                    (statistics.median(v)/1e6 for v in zip(*steps))))


def compare(directory, control, candidate, ppl_candidate, *, warm=False):
    hashes, forced_runs = set(), []
    failures = []

    def load(tag, prec, key, kind, experimental):
        path = directory / f"{tag}.{prec}.{key}.{kind}.log"
        text = path.read_text(encoding="utf-8")
        try:
            count = {"repeat": 12, "timed": 6}.get(kind, 1)
            hashes.add(contract(text, prec, key, experimental, count))
            require(len(hashes) == 1, "different firmware digest prefixes")
            if kind in ("timed", "repeat"):
                return timed(text, key, prec, warm=kind == "repeat")
            if kind == "ppl":
                return forced(text)
            return tokens(text), profile(path.with_suffix(".tsv"), text)
        except ValueError as exc:
            raise ValueError(f"{path.name}: {exc}") from exc

    for tag, experiment in [(control, False), (ppl_candidate, True)]:
        forced_runs.append(load(tag, "fp8", "0", "ppl", experiment))
    for name, before, after in zip(("prefix", "forced IDs", "top-20 logits", "NLL/PPL/top-1"), *forced_runs):
        identity(before, after, name)
    print(f"FP8 K=0 forced positions 1708, top-20 identical, PPL {forced_runs[0][-1][1]}")
    for prec in PRECISIONS:
        scores, ref = {}, None
        for key in WIDTHS:
            pair = []
            for tag, experiment in [(control, False), (candidate, True)]:
                kind = "repeat" if warm and key != "0" else "timed"
                ids, metrics = load(tag, prec, key, kind, experiment)
                if ref is None:
                    ref = ids
                for i, (want, got) in enumerate(zip(ref, ids, strict=True)):
                    identity(want, got, f"{tag} {prec} K={WIDTHS[key]} request {i}")
                pair.append(metrics)
            scores[key] = pair
        print(f"{prec}  {sum(map(len,ref))} identical IDs per policy")
        prof = [load(tag, prec, "7", "profile", exp) for tag, exp in [(control, False), (candidate, True)]]
        for ids, _ in prof:
            identity(ref[1], ids, f"{prec} profile vs JSON K=0")
        scores["profile"] = [row[1] for row in prof]
        for key, (a, b) in scores.items():
            print(" ", "profile" if key == "profile" else f"K={WIDTHS[key]}", " ".join(f"{m}={v:.3f}->{b[m]:.3f}" for m, v in a.items()))
            if key == "profile":
                if b["span"] > a["span"]:
                    failures.append(f"{prec} K=7 device span")
            elif key != "0":
                for metric in ("decode", "wall"):
                    if b[metric] < a[metric]:
                        failures.append(f"{prec} K={WIDTHS[key]} {metric}")
    print(f"Common firmware digest prefix {next(iter(hashes))}")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--control", default="base")
    parser.add_argument("--candidate", default="v2")
    parser.add_argument("--ppl-candidate", help="tag of a separately recorded FP8 K=0 forced log")
    parser.add_argument("--warm", action="store_true", help="check both passes in *.repeat.log for K>0, score the second")
    args = parser.parse_args()
    try:
        failed = compare(args.directory, args.control, args.candidate, args.ppl_candidate or args.candidate, warm=args.warm)
    except (OSError, ValueError) as error:
        print(f"INVALID: {error}", file=sys.stderr)
        return 2
    if failed:
        print("REGRESSION: "+", ".join(failed), file=sys.stderr)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
