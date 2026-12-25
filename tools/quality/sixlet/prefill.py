#!/usr/bin/env python3
"""Compare saved Qwen4 Direct single-lane prompt programs and their output tokens."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys

import b2
import lanes
from screen import require


WIDE = {"--q4-prompt-128": 128, "--q4-prompt-256": 256}
PROGRAM = re.compile(r"T(\d+) 40-layer Compact-MME DAGs ready \(sections=(\d+), free_pages=(\d+)\)")
RESET = re.compile(r"prompt and reset programs ready \(free_pages=(\d+)\)")


def programs(records, cfg, ctx):
    plan = lanes.device_plan(records[0])
    require((plan["lanes"], plan["width"], plan["max_ctx"]) == (1, 1, ctx), "mismatched single-lane layout")
    plans = {}
    previous = 16384
    for record in records[1:]:
        panel = PROGRAM.fullmatch(record)
        if not panel:
            break
        width, sections, free = map(int, panel.groups())
        require(width not in plans and 0 < sections <= 40 and 0 < free < previous, "invalid or repeated panel")
        previous = free
        plans[width] = dict(sections=sections, free_pages=free)
    switches = [width for flag, width in WIDE.items() if cfg.pop(flag, False)]
    # Above the last four-layer T256 allocation the sparse attention
    # boundary splits each section into two. The one-row program takes
    # the entire remainder because there is no eight-row program.
    split = switches == [256] and ctx > 303_104
    if switches:
        expected = [1, 256] if split else [1, 8, switches[0]]
        require(len(switches) == 1 and list(plans) == expected, "wrong wide program")
    else:
        require(list(plans) in ([1, 8], [1, 8, 32], [1, 8, 64], [1, 8, 64, 32]), "unknown default panels")
    rest = records[1 + len(plans):]
    reset = RESET.fullmatch(rest[0]) if rest else None
    reset_free = None
    if reset:
        reset_free = int(reset[1])
        sections = [v["sections"] for v in plans.values()]
        require(switches == [256] and sections == ([1, 20] if split else [1, 1, 10]),
                "wrong reset program topology")
        require(0 < reset_free < previous, "invalid reset command budget")
        rest = rest[1:]
    require(not split or reset, "missing split program reset")
    require(len(rest) == 1, "extra or missing program or upload record")
    upload = re.fullmatch("weights uploaded in " + lanes.SIZE + "s", rest[0])
    require(upload and 0 < float(upload[1]) < math.inf, "missing or invalid model upload")
    del plan["lanes"], plan["width"], plan["max_ctx"]
    return dict(programs=plans, reset_free_pages=reset_free, upload_s=float(upload[1]), **plan)


def cohort(rows):
    n = len(rows)
    generated = sum(r["generated"] for r in rows)
    prompt = sum(r["prompt"] for r in rows)
    prefill = sum(r["ttft_ms"] for r in rows)
    decode = sum(r["decode_ms"] for r in rows)
    steps = generated - n
    return dict(requests=n, input_tokens=prompt, generated=generated, decode_steps=steps,
                median_ttft_ms=statistics.median(r["ttft_ms"] for r in rows),
                prefill_tps=1000*prompt/prefill, decode_tps=1000*steps/decode if steps else None,
                decode_ms_per_step=decode/steps if steps else None, request_output_tps=1000*generated/(prefill+decode))


def measure(raw, log, text):
    lines = log.splitlines()
    count, cfg = lanes.invocation(lines, hashlib.sha256(raw).hexdigest(), switches=WIDE)
    ctx = lanes.unsigned(cfg["--max-ctx"])
    require(count == 1 and 4096 <= ctx <= 1048576 and ctx % 4096 == 0, "expected a single lane in 4K chunks")
    require(lanes.sampler_float(cfg["--temperature"]) == 0, "this comparison requires greedy decoding")
    requests = lanes.inputs(raw, ctx)
    answers = b2.answers(requests, text)
    records = [line[len(lanes.BATCH):] for line in lines if line.startswith(lanes.BATCH)]
    n = len(requests)
    live = any(line.startswith(b2.LIVE) for line in lines)
    if live:
        report = b2.live_timing(log, requests, answers, count, ctx, 0)
        rows = report["lanes"]
        wanted = [width for flag, width in WIDE.items() if cfg.pop(flag, False)]
        require(len(wanted) <= 1 and (256 not in wanted or ctx <= 49152), "invalid wide prompt flags")
        widths = re.findall(r"^\[gaudium\] Qwen4 Direct prompt widths (\[[0-9, ]*\]) loaded,", log, re.M)
        require(len(widths) == 1, "expected one live prompt width list")
        loaded = json.loads(widths[0])
        require(len(set(loaded)) == len(loaded) and all(w in (32, 64, 128, 256) for w in loaded) and
                (max(loaded, default=0) == wanted[0] if wanted else max(loaded, default=0) <= 64),
                "unexpected live prompt widths")
        stats = dict(hbm_gib=report["hbm_gib"], hbm_bytes=report["hbm_bytes"], loaded_widths=loaded)
        plans = {}
    else:
        require(len(records) >= n + 5 and records[-1].startswith("DONE:"), "incomplete batch records")
        stats = programs(records[:-(n+1)], cfg, ctx)
        plans = stats["programs"]
        rows = [b2.parse(lanes.ROW, line) for line in records[-(n+1):-1]]
    steps = Counter()
    repeats = {}
    for q, key, row in zip(requests, answers, rows, strict=True):
        require(row["lane"] == 0 and key == q["id"], "expected FIFO completion in lane zero")
        remaining = len(q["prompt_ids"])
        if live:
            require(remaining + q["max_new"] <= ctx - 128, "reply exceeds the serial context budget")
        cap = min(q["max_new"], ctx + 1 - remaining)
        a = answers[key]
        require(b2.stop(a, cap, "--no-eos" in cfg), f"{key}: unexpected stop")
        b2.lane(row, a, False)
        response = a["generated_ids"], a["stopped_by_eos"]
        signature = (tuple(q["prompt_ids"]), q["max_new"])
        require(repeats.setdefault(signature, response) == response, f"{key}: inconsistent repeated output")
        for width in sorted(plans, reverse=True):
            used, remaining = divmod(remaining, width)
            steps[width] += used
    done = b2.parse(b2.K0_DONE, records[-1])
    all_rows = cohort(rows)
    launches = sum(steps.values()) + all_rows["decode_steps"]
    prompt, generated = all_rows["input_tokens"], all_rows["generated"]
    require((done["completed"], done["prompt"], done["generated"], done["steps"]) ==
            (n, prompt, generated, launches), "wrong batch totals or prompt schedule")
    wall = done["wall_ms"]
    elapsed = sum(r["ttft_ms"] + r["decode_ms"] for r in rows)
    require(live or 0 < wall and elapsed <= wall + .051 + n*.001 and
            abs(launches * done["ms_per_step"] - wall) <= .0051 * launches + .051, "inconsistent clocks")
    # The batch summary prints one decimal. Six output tokens after a
    # million-token prefill can legitimately display as 0.0 tokens/s.
    if done["gen_tps"] == 0:
        require(1000 * generated <= .05 * (wall + .05), "implausible rounded zero output rate")
    else:
        b2.rate(generated, wall, done["gen_tps"], .051, .051)
    b2.rate(prompt + generated, wall, done["total_tps"], .051, .051)
    longest = max(r["prompt"] for r in rows)
    stats.update(context=ctx, kernels=cfg.pop("--kernels"), steps=launches, prompt_steps=None if live else dict(steps),
                 scheduler_ms=wall, scheduler_output_tps=1000*generated/wall, all_requests=all_rows,
                 longest_input=longest, longest_requests=cohort([r for r in rows if r["prompt"] == longest]))
    other = [r for r in rows if r["prompt"] < longest]
    if other:
        stats["shorter_requests"] = cohort(other)
    return cfg, answers, stats


def compare(raw, runs, *, allow_kernel_change=False):
    require(len(runs) >= 2, "provide at least two runs")
    require(len({log for log, _ in runs}) == len(runs), "the same log was given twice")
    stats = []
    for log, text in runs:
        cfg, answers, report = measure(raw, log, text)
        if stats:
            require(cfg == config, "model, context or generation settings differ")
            require(allow_kernel_change or report["kernels"] == stats[0]["kernels"], "kernel paths differ")
            for key in answers:
                require(reference[key] == answers[key], f"{key}: output tokens or stop flag differ")
        else:
            config, reference = cfg, answers
        stats.append(report)
    return dict(prompts_sha256=hashlib.sha256(raw).hexdigest(), identical_outputs=True,
                model=config["--model"], seed=lanes.unsigned(config["--seed"]), runs=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--run", action="append", nargs=2, required=True, type=Path, metavar=("LOG", "ANSWERS"))
    parser.add_argument("--allow-kernel-change", action="store_true", help="allow different kernel paths")
    args = parser.parse_args()
    try:
        runs = [(log.read_text(encoding="utf-8"), out.read_text(encoding="utf-8")) for log, out in args.run]
        report = compare(args.prompts.read_bytes(), runs, allow_kernel_change=args.allow_kernel_change)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError) as err:
        sys.exit(str(err))


if __name__ == "__main__":
    main()
