#!/usr/bin/env python3
"""Join one lane's unmarked stage calls by step on the host monotonic clock.

The server log must contain a single load and a clean shutdown. Pass one prompt
length and number of decode launches per request, in order, from the client.
"""
import argparse
from bisect import bisect_left
from collections import defaultdict
import hashlib
import json
from pathlib import Path

PREFIX = "[step-wall] "


def require(condition, message):
    if not condition:
        raise ValueError(message)


def streams(lines, stages):
    events, closes = defaultdict(list), {}
    issued, request, begun = 0, 0, defaultdict(int)
    scheduler = ("scheduler", 0)
    for line in lines:
        if PREFIX not in line:
            continue
        x = json.loads(line.split(PREFIX, 1)[1])
        require(x["v"] == 1, "unknown version")
        key = (x["source"], x["rank"])
        # The scheduler lives for one request. Sessions and workers span the load.
        require(key == scheduler or key not in closes, f"repeated or interleaved loads for {key}")
        count = len(events[key]) - (issued if key == scheduler else 0)
        if "records" in x:
            require(x["dropped"] == 0 and x["records"] == count, f"incomplete {key}")
            require(closes.setdefault(key, x["build"]) == x["build"], "different builds")
            if key == scheduler:
                require(count > 0, "empty scheduler trace")
                issued += count
                request += 1
        else:
            seq = events[key]
            require(x["i"] == count and x["ns"] > 0, f"invalid record for {key}")
            if key == scheduler:
                x["request"] = request
            if x["source"] == "worker":
                if x["event"] == "begin":
                    begun[key] += 1
                x["request"] = begun[key] - 1
            require(not seq or x["ns"] >= seq[-1]["ns"], f"clock reversed for {key}")
            seq.append(x)
    expected = {("scheduler", 0)} | {(role, rank) for role in ("worker", "session") for rank in range(stages)}
    require(set(closes) == expected and set(events) == expected, "missing or unexpected source or trailer")
    require(len(set(closes.values())) == 1, "different builds")
    require(len(events[scheduler]) == issued, "missing scheduler trailer")
    require(all(n == request for n in begun.values()), "different request counts")
    return events, closes[scheduler]


def sequences(rows, names):
    by_seq = defaultdict(dict)
    for e in rows:
        name, seq = e["event"], (e["request"], e["seq"])
        require(name in names and name not in by_seq[seq], f"invalid {name} for {seq}")
        by_seq[seq][name] = e
    for seq, group in by_seq.items():
        require(tuple(group) == names, f"missing or reordered event in step {seq}")
    return by_seq


def submissions(events):
    require(len(events) % 2 == 0, "unpaired submission")
    pairs = list(zip(events[::2], events[1::2]))
    for first, last in pairs:
        require(first["event"] in ("decode_hit", "decode_miss", "draft") and last["event"] == "return", "bad session pair")
    return [first["ns"] for first, _ in pairs], pairs


def join(log, stages, expected):
    """All durations are integer nanoseconds. Only serialized, exposed intervals enter the sum."""
    require(stages > 0 and expected, "expected stages and at least one request")
    sources, build = streams(log, stages)
    dispatch = sequences(sources["scheduler", 0], ("dispatch", "complete"))
    workers, runs, epochs = [], [], []
    for rank in range(stages):
        worker = sources["worker", rank]
        epochs.append([x for x in worker if x["event"] == "begin"])
        calls = sequences((x for x in worker if x["event"] != "begin"), ("queue", "receive", "compute", "send", "sent"))
        require(list(calls) == list(dispatch), f"unmatched steps on rank {rank}")
        workers.append(calls)
        runs.append(submissions(sources["session", rank]))
    require(all([x["a"] for x in e] == [n for n, _ in expected] for e in epochs), "prompt sequence mismatch")
    spans = []
    for (epoch, seq), times in dispatch.items():
        begin = times["dispatch"]
        start, end = begin["ns"], times["complete"]["ns"]
        cuts = {}
        prev, sent = start, start
        details = []
        for rank, (worker, (starts, pairs), requests) in enumerate(zip(workers, runs, epochs)):
            event = worker[epoch, seq]
            q, receive, compute, send, done = (e["ns"] for e in event.values())
            req = bisect_left([e["ns"] for e in requests], q + 1) - 1
            require(req == epoch, f"inconsistent epoch for step {seq}")
            require((event["queue"]["a"], event["queue"]["b"]) == (begin["a"], begin["b"]), f"row mismatch {rank}/{seq}")
            require(start <= q and prev <= receive and done <= end, f"order violation {rank}/{seq}")
            lo, hi = bisect_left(starts, compute), bisect_left(starts, send)
            require(hi == lo + 1, f"expected one cached decode on rank {rank}, step {seq}, found {hi-lo}")
            call, ret = pairs[lo]
            require(call["event"] in ("decode_hit", "decode_miss") and ret["ns"] <= send, f"unexpected program {rank}/{seq}")
            # A sender can still be returning when its peer starts to receive.
            # Charge just the visible part. Waiting for a peer's compute is not additional work.
            if rank:
                cuts[f"tx{rank-1}"] = min(sent, receive) - prev
                cuts[f"gap{rank-1}"] = receive - min(sent, receive)
            else:
                cuts["first"] = receive - start
            cuts[f"rx{rank}"] = compute - receive
            cuts[f"before{rank}"] = call["ns"] - compute
            cuts[f"program{rank}"] = ret["ns"] - call["ns"]
            cuts[f"after{rank}"] = send - ret["ns"]
            details.append(dict(rank=rank, bucket=call["a"], prepared=call["event"] == "decode_miss",
                                programs=call["b"], queued_ns=receive-q,
                                send_ns=done-send, send_bytes=event["sent"]["a"], send_dma_ns=event["sent"]["b"],
                                receive_bytes=event["compute"]["a"], receive_dma_ns=event["compute"]["b"]))
            prev, sent = send, done
        cuts["last"] = end - prev
        require(sum(cuts.values()) == end - start and min(cuts.values()) >= 0, f"unreconciled step {seq}")
        spans.append(dict(request=epoch, seq=seq, pos=begin["a"], rows=begin["b"], start_ns=start, end_ns=end,
                          duration_ns=end-start, cuts_ns=cuts, ranks=details))
    requests = []
    for i, (prompt, launches) in enumerate(expected):
        rows = [r for r in spans if r["request"] == i]
        require(len(rows) == launches and rows, f"request {i} has {len(rows)} steps, expected {launches}")
        elapsed = rows[-1]["end_ns"] - rows[0]["start_ns"]
        require(elapsed > 0, "empty client interval")
        # The draft session also runs during prefill. Only full calls between
        # consecutive step boundaries belong to the measured generation span.
        drafts = []
        for a, b in zip(rows, rows[1:]):
            left, right = a["end_ns"], b["start_ns"]
            require(left <= right, "overlapping steps")
            for rank, (starts, pairs) in enumerate(runs):
                for call, ret in pairs[bisect_left(starts, left):bisect_left(starts, right)]:
                    require(rank == stages - 1 and call["event"] == "draft" and ret["ns"] <= right,
                            f"unexpected submission between steps on rank {rank}")
                    drafts.append(dict(before_seq=b["seq"], start_ns=call["ns"], end_ns=ret["ns"],
                                       duration_ns=ret["ns"] - call["ns"]))
        residual = elapsed - sum(r["duration_ns"] for r in rows)
        draft_ns = sum(d["duration_ns"] for d in drafts)
        require(0 <= draft_ns <= residual, "drafts exceed the between-step interval")
        avg = {name: sum(r["cuts_ns"][name] for r in rows) / launches / 1e6 for name in rows[0]["cuts_ns"]}
        misses = [r["seq"] for r in rows if any(rank["prepared"] for rank in r["ranks"])]
        steady = [r for r in rows if all(not rank["prepared"] for rank in r["ranks"])]
        hit_ms = {name: sum(r["cuts_ns"][name] for r in steady) / len(steady) / 1e6
                  for name in rows[0]["cuts_ns"]} if steady else None
        requests.append(dict(request=i, prompt=prompt, launches=launches, span_ns=elapsed, between_ns=residual,
                             prepared_steps=misses, hit_mean_ms=hit_ms, drafts=drafts, draft_ns=draft_ns, other_between_ns=residual - draft_ns,
                             dispatch_fraction=1 - residual / elapsed, mean_ms=avg))
    return dict(version=1, build=build, requests=requests, steps=spans)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    p.add_argument("--stages", type=int, required=True)
    p.add_argument("--experiment", required=True)
    p.add_argument("--plan", type=Path, required=True, help="resolved plan of this load, used for its digest")
    p.add_argument("requests", nargs="+", metavar="INPUT:LAUNCHES")
    args = p.parse_args()
    try:
        require(args.stages > 0, "expected a positive stage count")
        with args.log.open(encoding="utf-8") as lines:
            report = join(lines, args.stages, [tuple(map(int, spec.split(":"))) for spec in args.requests])
        report.update(experiment=args.experiment, plan_sha256=hashlib.sha256(args.plan.read_bytes()).hexdigest())
    except (KeyError, ValueError, OSError, TypeError) as e:
        p.error(str(e))
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
