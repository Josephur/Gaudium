#!/usr/bin/env python3
"""Check that one engine process was seen in every required phase, also in phases shorter than the dashboard's interval.

RECORDS is JSONL of [seen_at_s, record], both on the Unix clock, saved by a
job that reads the dashboard (live.primary) or the live directory. --since is
the time the job started its engine. A record counts only when it comes from
that process's engine and was fresh when it was seen. A decode counts only
with a positive number of generated tokens, in a look and in "published".

A dashboard that looks every three seconds can miss a reply of two seconds
in every look. The engine therefore names in "published" each phase whose
record it has already put in place, with that record's own time. Such an entry
counts from a fresh record of the same process. Older engines have no
"published", and for them only a look during the phase counts. A copy in a
second live directory carries the publication history of the first one.

Before stopping the engine, wait for a look taken after the last reply, or
nothing can show that reply.

  python3 tools/bench/live_phases.py records.jsonl --pid 41 --since 1000.0
"""
import argparse
import json
import math
from pathlib import Path

MAX_AGE_S = 6.0
CLOCK_S = 0.001     # records round their time to milliseconds


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def proves(phase, entry):
    """A decode without a token shows no generation. The other phases need no count."""
    tokens = entry.get("gen_tokens")
    return phase != "decode" or (type(tokens) is int and tokens > 0)


def phases(seen_at, record, pid, since):
    """{phase: how it was seen} of one look: "look" for the phase itself, "published" for an earlier one."""
    ts = record.get("ts")
    if record.get("source") != "engine" or record.get("pid") != pid or not number(ts):
        return {}
    if not -1 <= seen_at - ts < MAX_AGE_S or ts < since - CLOCK_S:
        return {}
    found = {}
    for phase, p in (record.get("published") or {}).items():
        # an entry from before the start, or newer than its own record, is not this run's
        if number(p.get("ts")) and since - CLOCK_S <= p["ts"] <= ts and proves(phase, p):
            found[phase] = "published"
    if proves(record.get("phase"), record):
        found[record.get("phase")] = "look"
    return found


def check(looks, pid, since, required):
    seen = {}
    for seen_at, record in looks:
        for phase, how in phases(seen_at, record, pid, since).items():
            if seen.get(phase) != "look":
                seen[phase] = how
    return seen, [p for p in required if p not in seen]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("records", type=Path, help="JSONL of [seen_at_s, record]")
    parser.add_argument("--pid", type=int, required=True, help="the process that opened the card")
    parser.add_argument("--since", type=float, required=True, help="Unix time at which the engine was started")
    parser.add_argument("--require", nargs="+", default=["loading", "prefill", "decode"], help="phases that must be seen")
    args = parser.parse_args()
    try:
        with args.records.open() as stream:
            seen, missing = check([json.loads(line) for line in stream if line.strip()], args.pid, args.since, args.require)
    except (AttributeError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    for phase, how in sorted(seen.items(), key=str):
        print(f"pid {args.pid} {phase}: {how}")
    if missing:
        print(f"LIVE_MISSING pid {args.pid}: {', '.join(missing)}")
    return int(bool(missing))


if __name__ == "__main__":
    raise SystemExit(main())
