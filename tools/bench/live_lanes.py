#!/usr/bin/env python3
"""Check engine JSONL records against independent streaming client intervals.

Capture a quiet server with one or more workers serving the same requests.
Repeat --client SUMMARY SSE for each request, including reused slots. SUMMARY
is a JSON object with started_s, first_s, last_s and ended_s in client clock
seconds (POST start, first and last token, response end). SSE is JSONL of
[receive_time_s, event] on that clock. The first event has id and created
(integer server Unix seconds). Client and server clocks must advance together.

For example, to require samples from both workers during two-way overlap and
again with one active stream, run

  python3 tools/bench/live_lanes.py records.jsonl --pids 41 42 --require 1 2 \
    --client a.json a.jsonl --client b.json b.jsonl

Use separate captures for different worker groups. Transitions where the
number of admitted requests is uncertain do not establish coverage.
"""
import argparse
import json
import math
from pathlib import Path


def interval(summary, header):
    """Bound clock offset by the POST and first response, allowing for timestamp rounding."""
    received, event = header
    start, first, last, end = (summary[k] for k in ("started_s", "first_s", "last_s", "ended_s"))
    if not all(math.isfinite(x) for x in (start, received, first, last, end)):
        raise ValueError("non-finite client time")
    if not start <= received <= first < last <= end:
        raise ValueError("invalid stream interval")
    if type(event["created"]) is not int or not event["id"]:
        raise ValueError("missing request identity or creation second")
    low = event["created"] - received
    high = event["created"] + 1 - start
    # The client is definitely decoding within the inner interval. It may
    # hold a lane anywhere in the outer interval, including during prefill.
    return event["id"], (start + low, first + high, last + low, end + high)


def check(records, clients, pids, required):
    windows = dict(clients)
    if not windows or len(windows) != len(clients):
        raise ValueError("expected distinct request IDs")
    seen = {pid: set() for pid in pids}
    errors = []
    for record in records:
        pid = record["pid"]
        if pid not in seen or record["source"] != "engine":
            continue
        ts = record["ts"]
        if not math.isfinite(ts):
            raise ValueError("non-finite record timestamp")
        # Live records round their Unix timestamp to milliseconds.
        active = sum(first < ts - .0005 and ts + .0005 < last for _, first, last, _ in windows.values())
        possible = sum(start <= ts + .0005 and ts - .0005 <= end for start, _, _, end in windows.values())
        if not active or active != possible:
            continue
        actual = record["requests_running"]
        seen[pid].add(active)
        if type(actual) is not int or actual != active or record["phase"] not in ("prefill", "decode"):
            errors.append(f"pid {pid} at {ts} expected {active}, got {actual} in {record['phase']}")
    for pid, counts in seen.items():
        missing = set(required) - counts
        if missing:
            errors.append(f"pid {pid} missing unambiguous samples at {sorted(missing)}")
    return seen, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("records", type=Path, help="saved live reporter JSONL")
    parser.add_argument("--client", type=Path, nargs=2, metavar=("SUMMARY", "SSE"), action="append", required=True)
    parser.add_argument("--pids", type=int, nargs="+", required=True, help="expected worker PIDs")
    parser.add_argument("--require", type=int, nargs="+", required=True, help="concurrent stream counts required per worker")
    args = parser.parse_args()
    if min(args.pids + args.require) <= 0:
        parser.error("expected positive PIDs and counts")
    clients = []
    try:
        for summary, sse in args.client:
            with sse.open() as stream:
                clients.append(interval(json.loads(summary.read_text()), json.loads(stream.readline())))
        with args.records.open() as stream:
            records = (json.loads(line) for line in stream if line.strip())
            seen, errors = check(records, clients, args.pids, args.require)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    for pid, counts in seen.items():
        print(f"pid {pid} observed client counts {sorted(counts)}")
    for error in errors:
        print(error)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
