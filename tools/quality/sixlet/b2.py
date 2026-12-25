#!/usr/bin/env python3
"""Recreate two-lane Qwen4 inputs or compare saved K=0 and paired K=3 batch outputs."""
import argparse
import json
import math
from pathlib import Path
import re
import shlex
import sys
from types import SimpleNamespace

from screen import EOS, compact, expected, host, require, save, tasks, valid

CTX = 4096
SUITES = ("fixed", "short", "edges")
TEXTS = (
    "Write a Python function that merges overlapping half-open integer intervals. "
    "Include two tests and explain its running time.\n",
    "A box holds 7 red tokens and 5 blue tokens. Two are drawn without replacement. "
    "Derive and simplify the probability they have different colors.\n",
    "Return only a JSON array of 16 objects with keys n, square, and parity for consecutive "
    "integers starting at 1.\n",
    "Explain why the seasons are reversed across the equator. Give a short example in each hemisphere.\n",
)


def fixtures(tok, suite):
    prompts = [tok("chat", messages=[dict(role="user", content=text)]) for text in TEXTS]
    regular = [dict(id=str(i), prompt_ids=ids, max_new=128) for i, ids in enumerate(prompts * 2)]
    if suite == "fixed":
        return regular
    cases = [r for r, _ in expected(tok, SimpleNamespace(command="tasks"))]
    if suite == "short":
        tiny = [dict(row, id=f"tiny-{i}", max_new=n) for i, (row, n) in
                enumerate(zip(regular, (1, 63, 19, 2, 3, 4, 5, 11), strict=True))]
        prefixes = [dict(id=f"len-{i+1}", prompt_ids=r["prompt_ids"][:i+1], max_new=23-i)
                    for i, r in enumerate(regular)]
        return tiny + prefixes + [cases[i] for i in (0, 7, 6, 1, 5, 3, 4, 2)]

    require(suite == "edges", "unknown suite")
    args = SimpleNamespace(command="niah", length=3944, depth=None, reserve=24)
    start, middle, end = (r for r, _ in expected(tok, args))
    extra = start["prompt_ids"][120:280]
    limits = {}
    for n in range(4092, 4097):
        tail = prompts[(n-4092) % len(prompts)]
        ids = middle["prompt_ids"][:n-len(tail)-len(extra)] + extra + tail
        require(len(ids) == n, "truncated boundary fixture")
        limits[n] = dict(id=f"limit-{n}", prompt_ids=ids, max_new=15)
    boundary = [start, limits[4095], limits[4092], limits[4093], limits[4094], limits[4096], end, middle]
    mixed = [regular[1], middle, cases[2], cases[3], dict(regular[4], max_new=2), regular[5]]
    return boundary + [dict(r, id="mixed-" + r["id"]) for r in mixed]


def prepare(tok, out):
    out.mkdir()
    for suite in SUITES:
        encode = json.dumps if suite == "fixed" else compact
        save(out / f"{suite}.jsonl", "".join(encode(row) + "\n" for row in fixtures(tok, suite)))


def jsonl(text):
    return [tasks.read_json(line) for line in text.splitlines()]


def answers(requests, text):
    lengths = {r["id"]: len(r["prompt_ids"]) for r in requests}
    found = {}
    for row in jsonl(text):
        require(isinstance(row, dict) and set(row) == {"id", "prompt_tokens", "generated_ids", "stopped_by_eos"},
                "invalid batch result fields")
        tag = row["id"]
        require(type(tag) is str and tag in lengths and tag not in found, "unexpected or duplicate output ID")
        require(type(row["prompt_tokens"]) is int and row["prompt_tokens"] == lengths[tag],
                f"{tag}: wrong prompt length")
        require(type(row["stopped_by_eos"]) is bool and valid(row["generated_ids"]),
                f"{tag}: invalid EOS flag or token sequence")
        found[tag] = row
    require(found.keys() == lengths.keys(), "missing outputs")
    return found


def stop(row, cap, no_eos):
    ids, stopped = row["generated_ids"], row["stopped_by_eos"]
    if len(ids) > cap:
        return False
    if no_eos:
        return not stopped and len(ids) == cap
    first = next((i for i, token in enumerate(ids) if token in EOS), None)
    if stopped:
        return first == len(ids)-1
    return first is None and len(ids) == cap


def check(request, control, candidate, no_eos):
    n = len(request["prompt_ids"])
    # The last input position still produces one output before another decode position is needed.
    cap = min(request["max_new"], CTX + 1 - n)
    left, right = control["generated_ids"], candidate["generated_ids"]
    diff = next((i for i, (x, y) in enumerate(zip(left, right)) if x != y),
                min(len(left), len(right)) if len(left) != len(right) else None)
    ok0, ok3 = stop(control, cap, no_eos), stop(candidate, cap, no_eos)
    return dict(id=request["id"], prompt_tokens=n, max_new=request["max_new"], cap=cap,
                k0_tokens=len(left), candidate_tokens=len(right), k0_eos=control["stopped_by_eos"],
                candidate_eos=candidate["stopped_by_eos"], k0_stop_ok=ok0, candidate_stop_ok=ok3,
                first_difference=diff, passed=ok0 and ok3 and control == candidate)


# Archived K=0 logs report completion order without request IDs. Paired logs include
# the input pair number and lane. Earlier versions also printed the output IDs.
LANE = (r"prompt=(?P<prompt>\d+) generated=(?P<generated>\d+) ttft_ms=(?P<ttft_ms>[\d.]+) "
        r"prefill_tok_s=(?P<prefill_tps>[\d.]+) decode_ms=(?P<decode_ms>[\d.]+) "
        r"decode_tok_s=(?P<decode_tps>[\d.]+)")
K0_ROW = re.compile(r"lane=(?P<lane>[01]) " + LANE)
K3_ROW = re.compile(
    r'pair=(?P<pair>\d+) lane=(?P<lane>[01]) id=(?P<id>"[\w-]+"|[\w-]+) ' + LANE +
    r" decode_cycles=(?P<cycles>\d+) ms_per_cycle=(?P<ms_per_cycle>[\d.]+) al=(?P<al>[\d.]+) "
    r"draft_acc=(?P<accepted>\d+)/(?P<drafted>\d+) target_ms=(?P<target_ms>[\d.]+) "
    r"draft_ms=(?P<draft_ms>[\d.]+) eos=(?P<eos>true|false)(?: generated_ids=(?P<ids>\[.*\]))?")
TOTAL = r"prompt_tok=(?P<prompt>\d+) gen_tok=(?P<generated>\d+) "
K0_DONE = re.compile(
    r"DONE: completed=(?P<completed>\d+) steps=(?P<steps>\d+) \((?P<ms_per_step>[\d.]+) ms/step\) " +
    TOTAL + r"wall=(?P<wall_ms>[\d.]+)ms gen_tps=(?P<gen_tps>[\d.]+) tok/s total_tps=(?P<total_tps>[\d.]+) tok/s")
K3_DONE = re.compile(
    r"DONE: completed=(?P<completed>\d+) pairs=(?P<pairs>\d+) cycles=(?P<cycles>\d+) "
    r"\(verify4=(?P<verify4>\d+) single1=(?P<single1>\d+)\) ms_per_cycle=(?P<ms_per_cycle>[\d.]+) "
    r"avg_ttft_ms=(?P<avg_ttft_ms>[\d.]+) \(min=(?P<min_ttft_ms>[\d.]+) max=(?P<max_ttft_ms>[\d.]+)\) "
    r"al=(?P<al>[\d.]+) draft_acc=(?P<accepted>\d+)/(?P<drafted>\d+) "
    r"target_ms=(?P<target_ms>[\d.]+) \((?P<target_ms_per_cycle>[\d.]+) ms/cycle\) "
    r"draft_ms=(?P<draft_ms>[\d.]+) \((?P<draft_ms_per_call>[\d.]+) ms/call "
    r"calls=(?P<calls>\d+) ctx=(?P<ctx>\d+)\) " + TOTAL +
    r"wall_ms=(?P<wall_ms>[\d.]+) gen_tps=(?P<gen_tps>[\d.]+) total_tps=(?P<total_tps>[\d.]+)")


def parse(pattern, line):
    match = pattern.fullmatch(line)
    require(match, "malformed batch timing record")
    result = {}
    for key, text in match.groupdict().items():
        if key == "id":
            result[key] = text.strip('"')
        elif key == "eos":
            result[key] = text == "true"
        elif key == "ids":
            if text is not None:
                result[key] = tasks.read_json(text)
        else:
            result[key] = int(text) if text.isdigit() else float(text)
            require(math.isfinite(result[key]), "non-finite timing field")
    return result


def command(log, spec, fixed):
    statuses = [s.strip() for s in log.splitlines() if s.lstrip().startswith("Exit status:")]
    require(not statuses or statuses == ["Exit status: 0"], "missing success or repeated CLI exit")
    commands = [s for s in log.splitlines() if s.lstrip().startswith("--q4-direct-batch ")]
    if not commands:
        return None
    require(len(commands) == 1, "multiple CLI invocations")
    args = ["--lanes" if arg == "--parallel" else arg for arg in shlex.split(commands[0])]

    def value(flag):
        pos = args.index(flag)+1 if flag in args else len(args)
        require(args.count(flag) == 1 and pos < len(args) and not args[pos].startswith("--"),
                f"missing or duplicate {flag}")
        return args[pos]

    require(value("--lanes") == "2" and value("--max-ctx") == str(CTX), "wrong batch geometry")
    require(value("--max-new") == ("128" if fixed else "768") and args.count("--no-eos") == int(fixed),
            "wrong output controls")
    for key, default in (("--temperature", 0), ("--top-k", 0), ("--top-p", 1)):
        if key in args:
            require(float(value(key)) == default, "unexpected sampling controls")
    require(args.count("--draft-k") == args.count("--draft-model") == int(spec), "wrong draft mode")
    if spec:
        require(value("--draft-k") == "3" and value("--draft-model"), "expected a K=3 drafter")
    return value("--model"), value("--kernels")


def rate(tokens, ms, tps, time_error, rate_error):
    # Compare rounded clock and rate fields without dividing by very short durations.
    require((tokens == 0 and tps == 0) or (tokens > 0 and ms > 0 and tps > 0), "invalid time or rate")
    require(abs(1000*tokens - ms*tps) <= time_error*tps + rate_error*(ms+time_error),
            "time and throughput disagree")


def lane(row, answer, spec):
    n = len(answer["generated_ids"])
    require((row["prompt"], row["generated"]) == (answer["prompt_tokens"], n), "lane token counts differ")
    precision = .0051 if spec else .00051
    rate(row["prompt"], row["ttft_ms"], row["prefill_tps"], .00051, precision)
    rate(n-1, row["decode_ms"], row["decode_tps"], .00051, precision)
    if spec:
        require(row["eos"] == answer["stopped_by_eos"], "lane EOS disagrees with answer")
        if "ids" in row:
            ids = row.pop("ids")
            require(valid(ids) and ids == answer["generated_ids"], "inline output IDs differ")
        c = row["cycles"]
        require(n-1 == c+row["accepted"] and row["accepted"] <= row["drafted"] <= 3*c,
                "invalid lane decode accounting")
        require(c or row["ms_per_cycle"] == row["decode_ms"] == 0, "time charged to an absent cycle")
        require(abs(row["al"] - ((n-1)/c if c else 0)) <= .00051 and
                abs(row["ms_per_cycle"]*c - row["decode_ms"]) <= .00051*(1+c),
                "lane AL or cycle time disagrees")


def read_log(log, requests, results, spec):
    marker = "[q4-batch-spec] " if spec else "[q4-batch] "
    rows, done, layout = [], None, False
    live = [r["id"] for r in requests[:2]]
    for line in log.splitlines():
        line = line.strip()
        if not line.startswith(("[q4-batch] ", "[q4-batch-spec] ")):
            continue
        require(line.startswith(marker) and done is None, "wrong or repeated batch run")
        text = line[len(marker):]
        if text.startswith("layout ready:"):
            prefix = ("lanes=2 max_ctx=4096 draft_k=3 " if spec else "lanes=2 (width=2) max_ctx=4096 ")
            require(not layout and not rows and text.startswith("layout ready: " + prefix), "wrong batch layout")
            layout = True
        elif text.startswith(("lane=", "pair=")):
            row = parse(K3_ROW if spec else K0_ROW, text)
            i, slot = len(rows), row["lane"]
            require(layout and i < len(requests), "unexpected lane record")
            if spec:
                require(row["pair"] == i//2 and row["id"] == requests[2*(i//2)+slot]["id"],
                        "unexpected pair, lane or request ID")
            else:
                # K=0 refills the next free lane with the next pending request.
                row["id"] = live[slot]
                live[slot] = requests[i+2]["id"] if i+2 < len(requests) else None
            require(row["id"] in results, "unexpected lane completion")
            lane(row, results[row["id"]], spec)
            rows.append(row)
        elif text.startswith("DONE:"):
            done = parse(K3_DONE if spec else K0_DONE, text)

    require(done and len(rows) == len(results) == done["completed"] and
            {r["id"] for r in rows} == results.keys(), "missing, repeated or extra completions")
    return rows, done


LIVE = "[q4-batch] live "
LIVE_HEADER = re.compile(r"live lanes=(\d+) max_ctx=(\d+) draft_k=(\d+) hbm_bytes=(\[.*\])")
LIVE_ROW = re.compile(r"lane=(?P<lane>\d+) " + LANE)
LIVE_REPLY = re.compile(r"reply lane=(\d+) launches=(\d+) draft_acc=(\d+)/(\d+) step=(\d+) eos=(true|false) id=(.+)")


def live_timing(log, requests, results, count, ctx, k):
    """Replay the live scheduler from completion IDs. A scheduler step may read a whole tile."""
    records = [s.removeprefix("[q4-batch] ") for s in log.splitlines()
               if s.startswith(("[q4-batch] ", "[q4-batch-spec] "))]
    n = len(requests)
    require(len(records) == 2*n + 2 and len(results) == n > 0, "missing or extra live batch records")
    head = LIVE_HEADER.fullmatch(records[0])
    require(head and tuple(map(int, head.groups()[:3])) == (count, ctx, k), "wrong live batch configuration")
    hbm = json.loads(head[4])
    require(isinstance(hbm, list) and len(hbm) == 5 and all(type(v) is int and v >= 0 for v in hbm)
            and hbm[0] > 0 and hbm[1] > 0 and sum(hbm) <= 96 * (1 << 30), "invalid live HBM ledger")
    done = parse(K0_DONE, records[-1])
    rows, busy = [], [0.] * count
    pending = iter(q["id"] for q in requests)
    active = [next(pending, None) for _ in range(count)]
    previous = 0
    for i, (key, answer) in enumerate(results.items()):
        row = parse(LIVE_ROW, records[1 + 2*i])
        detail = LIVE_REPLY.fullmatch(records[2 + 2*i])
        require(detail and json.loads(detail[7]) == key, "wrong completion ID or order")
        slot, launches, accepted, drafted, step = map(int, detail.groups()[:5])
        require(row["lane"] == slot < count and (detail[6] == "true") == answer["stopped_by_eos"],
                "inconsistent live lane or EOS")
        if count == 1:
            require(step == previous + launches and requests[i]["id"] == key, "wrong serial completion")
        else:
            require(step >= previous and step > 0, "out-of-order completions")
            if k:
                require(count == 2 and n % 2 == 0, "wrong pair geometry")
            # At each boundary the engine refills vacant slots in lane order.
            # Paired mode waits for both slots to finish first.
            if step > previous and (not k or not any(active)):
                for j, name in enumerate(active):
                    if name is None:
                        active[j] = next(pending, None)
            require(active[slot] == key, "wrong completion or refill lane")
            active[slot] = None
        previous = step
        lane(row, answer, False)
        require(row["generated"]-1 == launches+accepted and accepted <= drafted <= k*launches,
                "invalid live launch or proposal count")
        row.update(id=key, step=step, launches=launches, accepted=accepted, drafted=drafted, eos=answer["stopped_by_eos"])
        rows.append(row)
        busy[slot] += row["ttft_ms"] + row["decode_ms"]
    def total(field):
        return sum(r[field] for r in rows)

    require((n, total("prompt"), total("generated")) == (done["completed"], done["prompt"], done["generated"]),
            "wrong live token totals")
    wall, steps = done["wall_ms"], done["steps"]
    require(wall > 0 and max(busy) <= wall + .051 + n*.0011, "lane times exceed wall clock")
    require(steps == previous, "wrong final step count")
    require((steps == 0 and done["ms_per_step"] == 0) or
            (steps and abs(steps*done["ms_per_step"] - wall) <= .0051*steps + .051), "incorrect live step clock")
    for field, tokens in (("gen_tps", total("generated")), ("total_tps", total("prompt")+total("generated"))):
        if done[field] == 0:
            require(1000*tokens <= .05*(wall+.05), "incorrect rounded zero rate")
        else:
            rate(tokens, wall, done[field], .051, .051)
    decoded = total("generated") - n
    report = dict(reported=done, lanes=rows, hbm_bytes=hbm, hbm_gib=sum(hbm)/(1 << 30),
                mean_ttft_ms=total("ttft_ms")/n, decode_tokens=decoded,
                wall_gen_tps=1000*total("generated")/wall,
                lane_decode_tps=1000*decoded/total("decode_ms") if decoded else None,
                lane_cycles=total("launches"), accepted=total("accepted"), drafted=total("drafted"),
                al=decoded/total("launches") if total("launches") else 0)
    return pair_times(report, .051) if k else report


def timing(log, requests, results, spec):
    if any(s.startswith(LIVE) for s in log.splitlines()):
        return live_timing(log, requests, results, 2, CTX, 3 if spec else 0)
    rows, done = read_log(log, requests, results, spec)

    def total(key):
        return sum(r[key] for r in rows)

    n, wall = len(rows), done["wall_ms"]
    require(done["prompt"] == total("prompt") and done["generated"] == total("generated"),
            "aggregate token totals disagree")
    require(all(r["ttft_ms"] + r["decode_ms"] <= wall+.052 for r in rows), "lane time exceeds wall")
    for key, count in (("gen_tps", done["generated"]), ("total_tps", done["generated"]+done["prompt"])):
        error = .0051 if spec else .051
        rate(count, wall, done[key], error, error)
    ttft = [r["ttft_ms"] for r in rows]
    decoded = done["generated"] - n
    report = dict(reported=done, lanes=rows, mean_ttft_ms=sum(ttft)/n, decode_tokens=decoded,
                  wall_gen_tps=1000*done["generated"]/wall,
                  lane_decode_tps=1000*decoded/total("decode_ms") if decoded else None)
    if not spec:
        require(done["steps"] > 0 and abs(done["steps"]*done["ms_per_step"] - wall) <=
                .0051*done["steps"] + .051, "wrong K=0 step time")
        return report

    cycles, calls = done["cycles"], done["calls"]+done["ctx"]
    require(done["pairs"] == n//2 and cycles == done["verify4"]+done["single1"] > 0 and
            calls <= cycles and total("cycles") <= 2*cycles,
            "invalid pair or global cycle counts")
    require(done["accepted"] == total("accepted") and done["drafted"] == total("drafted"),
            "draft totals disagree")
    lane_cycles = total("cycles")
    al = decoded/lane_cycles if lane_cycles else 0
    require(abs(done["al"] - al) <= .00051, "incorrect aggregate AL")
    require(done["target_ms"] + done["draft_ms"] <= wall+.0061 and
            abs(done["ms_per_cycle"]*cycles - wall) <= .00051*cycles + .0051 and
            abs(done["target_ms_per_cycle"]*cycles - done["target_ms"]) <= .00051*(1+cycles) and
            abs(done["draft_ms_per_call"]*calls - done["draft_ms"]) <= .00051*(1+calls),
            "incorrect aggregate timing")
    require(all(abs(done[k]-v) <= .00101 for k, v in (("avg_ttft_ms", sum(ttft)/n),
                ("min_ttft_ms", min(ttft)), ("max_ttft_ms", max(ttft)))), "TTFT totals disagree")

    report.update(lane_cycles=lane_cycles, al=al)
    return pair_times(report, .0051)


def pair_times(report, wall_error):
    rows, done = report["lanes"], report["reported"]
    n, wall = len(rows), done["wall_ms"]
    # The two lanes enter together. Use the later lane finish as an estimate.
    pairs = []
    for i in range(0, n, 2):
        group = sorted(rows[i:i+2], key=lambda r: r["lane"])
        finish = [r["ttft_ms"] + r["decode_ms"] for r in group]
        pairs.append(dict(pair=i//2, ids=[r["id"] for r in group], active_ms=max(finish),
                          finish_gap_ms=max(finish)-min(finish)))
    active = sum(p["active_ms"] for p in pairs)
    outside = wall-active
    require(outside >= -(wall_error + .00101*len(pairs)), "pair completion times exceed batch wall")
    report.update(pairs=pairs, pair_active_ms=active,
                  outside_pairs_ms=outside, outside_pairs_pct=100*outside/wall,
                  outside_per_transition_ms=outside/(len(pairs)-1) if len(pairs)>1 else None,
                  active_gen_tps=1000*done["generated"]/active)
    return report


def compare(requests, suite, prompts, k0, candidate, *, k0_prompts=None, k0_log=None, candidate_log=None):
    require(len(requests) > 0 and len(requests) % 2 == 0 and
            len({r["id"] for r in requests}) == len(requests), "expected complete, unique request pairs")
    for text in (prompts, k0_prompts) if k0_prompts is not None else (prompts,):
        require(tasks.typed_equal(jsonl(text), requests), "archived prompts differ from regenerated inputs")
    control, paired = answers(requests, k0), answers(requests, candidate)
    fixed = suite == "fixed"
    rows = [check(r, control[r["id"]], paired[r["id"]], fixed) for r in requests]
    passed = all(r["passed"] for r in rows)
    metrics = {}
    if passed:
        configs = []
        for key, log, results, spec in (("k0", k0_log, control, False),
                                         ("candidate", candidate_log, paired, True)):
            if log is not None:
                configs.append(command(log, spec, fixed))
                metrics[key] = timing(log, requests, results, spec)
        if len(configs) == 2:
            require(configs[0] == configs[1], "different or incomplete model and kernel command evidence")
            metrics["wall_speedup"] = metrics["k0"]["reported"]["wall_ms"]/metrics["candidate"]["reported"]["wall_ms"]
        if configs:
            metrics["command_echoes_checked"] = bool(configs[0])
    return dict(suite=suite, passed=passed, requests=len(rows), exact_requests=sum(r["passed"] for r in rows),
                prompt_tokens=sum(r["prompt_tokens"] for r in rows),
                k0_tokens=sum(r["k0_tokens"] for r in rows), candidate_tokens=sum(r["candidate_tokens"] for r in rows),
                k0_eos=sum(r["k0_eos"] for r in rows), candidate_eos=sum(r["candidate_eos"] for r in rows),
                rows=rows, timing=metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    grade = sub.add_parser("compare")
    for cmd in (prep, grade):
        cmd.add_argument("--host", type=Path, required=True, help="compiled host.rs helper")
        cmd.add_argument("--model", type=Path, required=True, help="Qwen4 tokenizer directory")
    prep.add_argument("--out", type=Path, required=True, help="new directory")
    grade.add_argument("--suite", choices=SUITES, required=True)
    grade.add_argument("--prompts", type=Path, required=True, help="shared or candidate input JSONL")
    grade.add_argument("--k0-prompts", type=Path, help="K=0 input JSONL when archived separately")
    grade.add_argument("--k0", type=Path, required=True, help="K=0 answer JSONL")
    grade.add_argument("--candidate", type=Path, required=True, help="paired K=3 answer JSONL")
    grade.add_argument("--k0-log", type=Path, help="optional K=0 batch stderr")
    grade.add_argument("--candidate-log", type=Path, help="optional paired K=3 batch stderr")
    args = parser.parse_args()
    try:
        with host(args.host, args.model) as tok:
            if args.command == "prepare":
                prepare(tok, args.out)
                return 0
            requests = fixtures(tok, args.suite)
        files = {k: v.read_text(encoding="utf-8") for k, v in vars(args).items()
                 if isinstance(v, Path) and k not in ("host", "model")}
        result = compare(requests, args.suite, **files)
        print(json.dumps(result, indent=2, allow_nan=False))
        return int(not result["passed"])
    except (ValueError, OSError, KeyError, TypeError, RecursionError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
