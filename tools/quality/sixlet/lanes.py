#!/usr/bin/env python3
"""Compare saved Qwen4 K=0 CLI runs at different lane counts without inference."""
import argparse
from ctypes import c_float
import hashlib
import heapq
import json
import math
from pathlib import Path
import re
import shlex
import statistics
import sys

import b2
import lane_clock
from screen import require, valid


ROW = re.compile(r"lane=(?P<lane>\d+) " + b2.LANE)
SIZE = r"([0-9]+\.[0-9]+)"
LAYOUT = re.compile(r"layout ready: lanes=(\d+) \(width=(\d+)\) max_ctx=(\d+) \(nch=(\d+)\) HBM=" + SIZE +
                    r" GiB \(weights=" + SIZE + " GiB, kv=" + SIZE + " GiB, recurrent=" + SIZE +
                    " GiB, scratch=" + SIZE + r" MiB\)")
PANEL = re.compile(r"T(\d+) 40-layer Compact-MME DAGs ready \(sections=\d+, free_pages=\d+\)")
BATCH = "[q4-batch] "


def inputs(raw, ctx=b2.CTX):
    rows = b2.jsonl(raw.decode("utf-8"))
    names = set()
    for q in rows:
        require(isinstance(q, dict) and set(q) == {"id", "prompt_ids", "max_new"},
                "expected an explicit ID, prompt and limit per request")
        name = q["id"]
        require(type(name) is str and name and name not in names, "missing or duplicate request ID")
        require(valid(q["prompt_ids"]) and len(q["prompt_ids"]) <= ctx and
                type(q["max_new"]) is int and 1 <= q["max_new"] <= ctx, "invalid request bounds")
        names.add(name)
    require(rows, "empty prompt set")
    return rows


def device_plan(record):
    """Parse and check the engine's one-line device memory plan."""
    shape = LAYOUT.fullmatch(record)
    require(shape, "missing or malformed device layout")
    count, width, ctx, chunks = map(int, shape.groups()[:4])
    total, weights, kv, recurrent, scratch = map(float, shape.groups()[4:])
    require(ctx and ctx % 4096 == 0 and chunks == ctx // 4096, "inconsistent layout context")
    require(0 < total <= 93 and min(weights, kv, recurrent, scratch) > 0 and
            weights + kv + recurrent + scratch / 1024 <= total + .021, "invalid device plan")
    return dict(lanes=count, width=width, max_ctx=ctx, hbm_gib=total, weights_gib=weights,
                kv_gib=kv, recurrent_gib=recurrent, scratch_mib=scratch)


def unsigned(text):
    require(re.fullmatch(r"\+?[0-9]+", text), "invalid unsigned argument")
    value = int(text)
    require(value < 2**64, "unsigned argument overflow")
    return value


def sampler_float(text):
    require(re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", text),
            "invalid sampler number")
    return c_float(float(text)).value


def invocation(lines, digest, *, switches=()):
    commands = [s for s in lines if s.startswith("--q4-direct-batch ")]
    require(len(commands) == 1, "record exactly one batch argument line")
    flags = {"--no-eos", *switches}
    required = {"--model", "--kernels", "--lanes", "--max-ctx", "--max-new",
                "--seed", "--temperature", "--prompts", "--out"}
    allowed = required | flags | {"--h6", "--top-k", "--top-p"}
    args = iter(shlex.split(commands[0])[1:])
    options = {}
    for flag in args:
        require(flag in allowed and flag not in options, f"unexpected or repeated option {flag}")
        value = True if flag in flags else next(args, "")
        require(value and (value is True or not value.startswith("--")), f"missing value for {flag}")
        options[flag] = value
    require(required <= options.keys(), "incomplete batch settings")
    count = unsigned(options.pop("--lanes"))
    source = options.pop("--prompts")
    options.pop("--out")
    checksums = [s for s in lines if re.fullmatch(r"[0-9A-Fa-f]{64} [ *]" + re.escape(source), s)]
    checks = [s for s in lines if s.startswith(f"{source}: ")]
    require(checksums == [f"{digest}  {source}"] and checks == [f"{source}: OK"],
            "missing or inconsistent input digest")
    statuses = [s.strip() for s in lines if s.lstrip().startswith("Exit status:")]
    require(statuses == ["Exit status: 0"], "missing or failed exit")
    records = [i for i, line in enumerate(lines) if line.startswith(BATCH)]
    end = next(i for i, line in enumerate(lines) if line.strip() == statuses[0])
    require(records and lines.index(checksums[0]) < lines.index(checks[0]) < lines.index(commands[0])
            < records[0] <= records[-1] < end, "out-of-order input, invocation or exit")
    unsigned(options["--seed"])
    unsigned(options.get("--top-k", "0"))
    t = sampler_float(options["--temperature"])
    require(unsigned(options["--max-new"]) > 0 and 0 <= sampler_float(options.get("--top-p", "1")) <= 1
            and 0 <= t < math.inf and (not t or math.isfinite(c_float(1/t).value)), "invalid sampler controls")
    return count, options


def settings(lines, digest):
    count, options = invocation(lines, digest)
    require(options["--max-ctx"] == "4096" and 2 <= count <= 64, "expected 2..64 lanes at 4K")
    return count, options


def replay(requests, outputs, lanes, no_eos):
    # One real input or decode position advances per live lane per step.
    # Equal finish steps release slots in ascending order. A final prompt
    # token already yields the first output, even at position 4095.
    queue = [(0, slot) for slot in range(lanes)]
    pending = []
    for req in requests:
        key = req["id"]
        first, slot = heapq.heappop(queue)
        n = len(req["prompt_ids"])
        cap = min(req["max_new"], b2.CTX + 1 - n)
        answer = outputs[key]
        require(b2.stop(answer, cap, no_eos), f"{key}: incorrect limit or EOS")
        end = first + n + len(answer["generated_ids"]) - 1
        heapq.heappush(queue, (end, slot))
        pending.append((end, slot, key))
    return sorted(pending)


def measure(raw, log, text, *, queue_clock=False):
    requests = inputs(raw)
    answers = b2.answers(requests, text)
    lines = log.splitlines()
    lanes, config = settings(lines, hashlib.sha256(raw).hexdigest())
    order = replay(requests, answers, lanes, "--no-eos" in config)
    # The engine seeds request i with seed ^ (i << 16), so only greedy
    # requests with the same prompt and limit must repeat exactly.
    if sampler_float(config["--temperature"]) == 0:
        repeats = {}
        for q in requests:
            signature = (tuple(q["prompt_ids"]), q["max_new"])
            r = answers[q["id"]]
            response = r["generated_ids"], r["stopped_by_eos"]
            require(repeats.setdefault(signature, response) == response,
                    f"{q['id']}: identical greedy prompt yielded different results")
    records = [line[len(BATCH):] for line in lines if line.startswith(BATCH)]
    require(records, "no batch records")
    live = any(line.startswith(b2.LIVE) for line in lines)
    if live:
        require(not queue_clock, "the historical one-row queue clock cannot model live prompt tiles")
        report = b2.live_timing(log, requests, answers, lanes, 4096, 0)
        done, timings, gib = report["reported"], report["lanes"], report["hbm_gib"]
        w = None  # The live scheduler can use several widths in one run.
    else:
        plan = device_plan(records[0])
        panel = PANEL.fullmatch(records[1]) if len(records) > 1 else None
        require(plan["max_ctx"] == 4096 and panel,
                "expected a uniform 4K layout and one K=0 panel")
        i = 3 if len(records) > 2 and re.fullmatch(r"weights uploaded in [0-9]+\.[0-9]+s", records[2]) else 2
        require(len(records) == i + len(order) + 1 and records[-1].startswith("DONE:") and
                all(v.startswith("lane=") for v in records[i:-1]), "unexpected or out-of-order batch records")
        b, w, gib = plan["lanes"], plan["width"], plan["hbm_gib"]
        require(b == lanes and lanes <= w and w in (2, 4, 8, 16, 32, 64) and
                int(panel[1]) == w, "unexpected batch shape or footprint")
        totals = [b2.parse(b2.K0_DONE, v) for v in records if v.startswith("DONE:")]
        timings = [b2.parse(ROW, v) for v in records if v.startswith("lane=")]
        require(len(totals) == 1 and len(timings) == len(order), "missing or extra timing rows")
        chain = [0.0] * lanes
        for (_, slot, key), row, observed in zip(order, timings, answers, strict=True):
            require(slot == row["lane"] and key == observed, f"{key}: incorrect completion order or lane")
            b2.lane(row, answers[key], False)
            chain[slot] += row["ttft_ms"] + row["decode_ms"]
        done = totals[0]
    wall, steps = done["wall_ms"], done["steps"]
    n = len(order)
    prompt = sum(r["prompt"] for r in timings)
    generated = sum(r["generated"] for r in timings)
    if not live:
        require((n, prompt, generated, order[-1][0]) ==
            (done["completed"], done["prompt"], done["generated"], steps), "wrong aggregate counts")
        require(wall > 0 and max(chain) <= wall + .051 + .001 * n and
            abs(steps * done["ms_per_step"] - wall) <= .0051 * steps + .051, "inconsistent timing")
        b2.rate(generated, wall, done["gen_tps"], .051, .051)
        b2.rate(prompt + generated, wall, done["total_tps"], .051, .051)
    ttft = sorted(r["ttft_ms"] for r in timings)
    dec = sum(r["decode_ms"] for r in timings)
    stats = dict(lanes=lanes, width=w, hbm_gib=gib, requests=n, refills=max(0, n-lanes),
                 eos=sum(a["stopped_by_eos"] for a in answers.values()), prompt=prompt, generated=generated,
                 steps=steps, mean_active_lanes=None if live else (prompt+generated-n)/steps, ms_per_step=wall/steps,
                 wall_ms=wall, output_tps=1000*generated/wall,
                 admitted_p50_ms=statistics.median(ttft), admitted_p95_ms=ttft[math.ceil(.95*n)-1],
                 lane_decode_tps=1000*(generated-n)/dec if generated > n else None)
    if queue_clock:
        require(all(re.search(r"\b" + k + r"=\d+\.\d{3} ", v)
                    for v in records if v.startswith("lane=") for k in ("ttft_ms", "decode_ms"))
                and all(re.search(r" wall=\d+\.\dms ", v) for v in records if v.startswith("DONE:")),
                "unexpected timer precision")
        stats.update(lane_clock.bounds(order, timings, wall))
    return config, answers, stats


def compare(raw, runs, *, queue_clock=False):
    require(len(runs) >= 2, "provide at least two runs")
    require(len({log for log, _ in runs}) == len(runs), "the same log was given twice")
    baseline = None
    stats = []
    for log, answers in runs:
        config, results, row = measure(raw, log, answers, queue_clock=queue_clock)
        if baseline is None:
            baseline = config, results
        else:
            require(baseline[0] == config, "model, kernels or generation settings differ")
            for key, answer in results.items():
                require(baseline[1][key] == answer, f"{key}: output IDs or stop flag differ")
        stats.append(row)
    require(len({r["lanes"] for r in stats}) > 1, "need different lane counts")
    return dict(prompts_sha256=hashlib.sha256(raw).hexdigest(), identical=True, runs=stats)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompts", required=True, type=Path)
    p.add_argument("--run", action="append", nargs=2, type=Path, metavar=("LOG", "ANSWERS"), required=True)
    p.add_argument("--queue-clock", action="store_true", help="bound time to first prediction since batch start")
    args = p.parse_args()
    try:
        report = compare(args.prompts.read_bytes(),
                         [(a.read_text(encoding="utf-8"), b.read_text(encoding="utf-8")) for a, b in args.run],
                         queue_clock=args.queue_clock)
    except (OSError, ValueError) as e:
        sys.exit(str(e))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
