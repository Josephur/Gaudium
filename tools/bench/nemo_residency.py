#!/usr/bin/env python3
"""Reconcile a Direct NemoChonk load's command pages, table space and executed expert paths."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys


def fields(text):
    return dict(re.findall(r"\b(\w+)=([^ ,)]+)", text))


def numbers(text, keys):
    data = fields(text)
    got = {key: int(data[key]) for key in keys.split()}
    if min(got.values()) < 0:
        raise ValueError(f"negative resource count in {text!r}")
    return got


def unique(rows, what):
    if len(rows) != 1:
        raise ValueError(f"expected one {what}, found {len(rows)}")
    return rows[0]


def expert_build(line):
    data = fields(line)
    record = numbers(line, "block T dags pages free table_free table_extent")
    # The pool can shrink when another kernel window is staged. A later
    # snapshot cannot be used to check the capacity of this allocation.
    if "total" in data:
        record.update(numbers(line, "total"))
        if record["free"] + record["pages"] > record["total"]:
            raise ValueError("expert build outside the current command pool")
    if not record["T"] or not record["dags"] or not record["pages"]:
        raise ValueError("empty expert build")
    if record["table_extent"] > record["table_free"]:
        raise ValueError("impossible run table extent")
    if data["warm"] not in ("true", "false") or data["class"] not in ("Reading", "Writing"):
        raise ValueError("unknown expert build")
    record.update(warm=data["warm"] == "true", operation=data["class"])
    if data["routed"] not in ("true", "false"):
        raise ValueError("unknown dispatch")
    record.update(numbers(line, "slot_rows waves live"), routed=data["routed"] == "true")
    if record["routed"] and not (record["slot_rows"] and record["waves"] and record["live"]):
        raise ValueError("missing routed geometry")
    return record


def automatic_rows(session):
    """Widths at which a prompt may use routed H64 while ordinary H32 stays static."""
    scope = session.get("v2_compact_scope")
    if scope not in ("auto_wide_read", "auto_narrow_read"):
        return set()
    widths = {4096} if scope == "auto_wide_read" else set()
    if session.get("v2_narrow_h64") == "true":
        widths.add(1024)
    return widths


def stage(rows, need):
    # A cache hit references an owner. Only what the owner returns counts as a release.
    warm = {}
    failed = 0
    for line in rows["prewarm_prefill"]:
        if not line.startswith("lane="):
            continue
        f = fields(line)
        if f["built"] != "true":
            failed += 1
            continue
        key = (f["lane"], f["T"], f["ctx_bucket"])
        warm[key] = max(warm.get(key, 0), int(f["cmd_pages"]))
    stats = fields(unique(rows["cache_close"], "cache close"))
    evictions = {k: int(stats[k].split("/")[2]) for k in ("wide", "prefill")}
    close = unique(rows["residency"], "residency").split(" pages ")[1]
    pages = numbers(close, "packed decode mtp wide prefill")
    counters = numbers(unique(rows["expert"], "expert close"), "executed_routed executed_static_wide executed_static_short")
    session = fields(unique(rows["session"], "session"))
    routed = counters["executed_routed"]
    static = counters["executed_static_wide"]
    problems = []
    # The ordinary 32-row switch stays off for automatically routed prompt tiles.
    # Check the loaded capability and the builds separately from the execution counts.
    widths = automatic_rows(session)
    h64 = session["v2_compact_128"] == "true"
    ordinary = session["v2_compact"] == "true"
    if need == "compact" and (not routed or static or not (ordinary or (widths and h64))):
        problems.append("expected routed experts on every wide tile")
    if need == "mixed" and (not routed or not static or not h64):
        problems.append("expected both routed and static wide experts")
    if need == "static" and (routed or not static):
        problems.append("expected static experts on every wide tile")
    if any(evictions.values()):
        problems.append("prompt or expert eviction")
    if failed:
        problems.append("failed prompt prewarm")
    if not warm:
        problems.append("no successful prompt prewarm")
    # Legacy logs give charged and free pages at selected events only. Their last
    # event need not coincide with close. Never assert a peak or an admission from it.
    floors = [int(fields(line)["free_pages"]) for kind in ("prewarm_prefill", "cache", "prefill_cache", "packed-cache", "mtp-cache")
              for line in rows[kind] if "free_pages=" in line]
    builds = [expert_build(line) for line in rows["expert_build"]]
    if session.get("v2_compact_scope", "").startswith("auto_"):
        routed_builds = [b for b in builds if b["routed"]]
        if ordinary or (routed and not routed_builds):
            problems.append("automatic routing disagrees with the session or lacks a routed build")
        if any(b["operation"] != "Reading" or b["T"] not in widths or b["slot_rows"] != 64
               for b in routed_builds):
            problems.append("routed build outside the automatic prompt scope")
    # Builds are observed before insertion. They may overlap the entry that will be
    # replaced, so never use their sum as a cache total.
    for build in builds:
        if build["routed"] and build["slot_rows"] >= 64 and not h64:
            problems.append("routed H64 without both 128-row controllers")
            break
    floors.extend(b["free"] for b in builds)
    extents = [b["table_extent"] for b in builds]
    snapshots = {}
    for line in rows["command_pool"]:
        event = fields(line)["event"]
        if event in snapshots:
            raise ValueError(f"repeated {event} snapshot")
        sample = numbers(line, "used free total windows table_free table_total table_extent")
        if sample["used"] + sample["free"] != sample["total"]:
            raise ValueError("command pool does not balance")
        if not sample["table_extent"] <= sample["table_free"] <= sample["table_total"]:
            raise ValueError("run table does not balance")
        snapshots[event] = sample
        floors.append(sample["free"])
        extents.append(sample["table_extent"])
    difference = None
    if snapshots:
        before, after = snapshots["close"], snapshots["released"]
        if list(snapshots) != ["close", "released"]:
            raise ValueError("unexpected pool snapshots or order")
        if before["table_total"] != after["table_total"] or before["table_free"] > after["table_free"]:
            raise ValueError("run table changed capacity or lost space at release")
        if any(b["table_free"] > before["table_total"] for b in builds):
            raise ValueError("expert build outside the session capacity")
        if before["total"] != after["total"]:
            raise ValueError("command capacity changed during release")
        difference = before["used"] - after["used"] - sum(pages.values())
        if difference:
            problems.append(f"{difference} command pages unaccounted for")
    return dict(pages=pages, cache_total=sum(pages.values()), execution=counters,
                warm_keys=len(warm), warm_charge=sum(warm.values()), warm_failures=failed,
                prompt_builds=len(rows["prefill_cache"]), evictions=evictions, expert_builds=builds,
                min_observed_free=min(floors, default=None), min_observed_extent=min(extents, default=None),
                pools=snapshots, unaccounted_pages=difference, problems=problems)


def analyze(lines, ranks, need=None, require_pool=False):
    if ranks < 1:
        raise ValueError("need at least one stage")
    stages = defaultdict(lambda: defaultdict(list))
    for line in lines:
        match = re.match(r"\[PROFILE (\S+) stage (\d+)\] (.*)", line)
        if match:
            kind, rank, payload = match.groups()
            if kind in ("prewarm_prefill", "prefill_cache", "cache", "packed-cache", "mtp-cache",
                        "cache_close", "residency", "expert_build", "command_pool"):
                stages[int(rank)][kind].append(payload)
        match = re.match(r"\[stage (\d+)\] (session=|v2_moe_prefill: )(.*)", line)
        if match:
            rank, key, payload = match.groups()
            stages[int(rank)]["session" if key == "session=" else "expert"].append(payload)
    if set(stages) != set(range(ranks)):
        raise ValueError(f"expected ranks 0..{ranks-1}, got {sorted(stages)}")
    report = []
    for rank in range(ranks):
        try:
            row = stage(stages[rank], need)
        except (KeyError, IndexError, ValueError) as e:
            raise ValueError(f"stage {rank} has incomplete or conflicting records ({e})") from e
        if require_pool and row["pages"]["wide"] and not row["expert_builds"]:
            row["problems"].append("missing builds for resident experts")
        if require_pool and row["unaccounted_pages"] is None:
            row["problems"].append("no release snapshots")
        report.append(dict(rank=rank, **row))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", type=Path, help="one complete server log with GAUDIUM_NEMO_PROFILE=1")
    ap.add_argument("--stages", type=int, required=True)
    ap.add_argument("--expect", choices=("compact", "static", "mixed"))
    ap.add_argument("--require-pool", action="store_true", help="fail on older logs without release snapshots")
    args = ap.parse_args()
    try:
        with args.log.open() as logs:
            report = analyze(logs, args.stages, args.expect, args.require_pool)
    except (OSError, ValueError) as e:
        ap.error(str(e))
    print(json.dumps(report, indent=2))
    return int(any(r["problems"] for r in report))


if __name__ == "__main__":
    sys.exit(main())
