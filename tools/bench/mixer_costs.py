#!/usr/bin/env python3
"""Prices the mixers of long NemoChonk prompts from `GAUDIUM_NEMO_MIXER_TIMING` logs.

usage: mixer_costs.py --walls LOG [LOG ...] [--queues LOG [LOG ...]] [--at POS[,POS...]] [--stages N]
                      [--json FILE]

`--walls` are server logs with `GAUDIUM_NEMO_MIXER_TIMING=walls`, the control. `--queues` are logs of the
same build and request with `queues=POS,...`. For every tile start and stage it prints:

  - the wall time of the programs of each kind (`scan+select`, `gather+attention`, `recurrent`, ...). No two
    programs of a stage overlap, so these add up. They are medians over the repeats;
  - for the index scan, the selection, the gather and the recurrence, the two bounds of the marked run:
    `alone`, the time in which no other part had work queued, and `any`, the time in which this part had.
    Queue windows include waits inside an engine's list. Neither bound is time a faster part would save;
  - what stays unassigned.

A part is `unknown`, never zero, if a program was not traced, if its steps could not be told apart, if the
control has other programs, or if the marks changed the wall time of its programs by more than 5 %.
A tile whose parts miss its wall by more than 5 %, or whose records are incomplete, makes the tool fail.
`--stages N` also demands every tile of every log from stages 0 to N-1, equally often, and with `--at` a
marked tile at each position.

Only the Python standard library is used.
"""

import argparse
import collections
import json
import re
import statistics
import sys

LIMIT = 0.05
PARTS = ("scan", "select", "gather", "recurrent")
FAILED = {"whole_lists": "traced by whole lists", "refused": "without room for a trace", "unresolved": "with steps out of sight"}
LINE = re.compile(r"\[MIXER (sequence|tile) stage (\d+)\] (\{.*)$")


class Refused(Exception):
    """The logs cannot support a number."""


class Tile:
    """One prompt tile on one stage."""

    def __init__(self, stage, head, sequences):
        self.stage, self.head, self.sequences = stage, head, sequences
        self.kinds = collections.defaultdict(lambda: collections.Counter())
        self.roles = collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0.0]))
        for s in sequences:
            for name, k in s["kinds"].items():
                for field, v in k.items():
                    if field == "longest_us":
                        self.kinds[name][field] = max(self.kinds[name][field], v)
                    elif field == "roles":
                        for role, (alone, any_) in v.items():
                            self.roles[name][role][0] += alone
                            self.roles[name][role][1] += any_
                    else:
                        self.kinds[name][field] += v

    @property
    def key(self):
        return (self.head["lane"], self.head["pos"], self.head["rows"], self.head["valid"], self.head["ctx"], self.stage)

    @property
    def wall(self):
        return self.head["wall_us"]

    def shape(self):
        """The programs of each sequence, which two runs must share to be compared."""
        return [(s["before_experts"], sorted((n, k["programs"]) for n, k in s["kinds"].items())) for s in self.sequences]

    def parts(self):
        """Disjoint intervals of the tile's wall time. `submission` is host work around the programs."""
        programs = {n: k["wall_us"] for n, k in self.kinds.items()}
        h = self.head
        out = {"programs": programs, "submission": h["sequences_us"] - sum(programs.values()), "setup": h["setup_us"],
               "experts": h["experts_us"], "steps inside": h["between_us"]}
        out["unassigned"] = self.wall - h["sequences_us"] - h["setup_us"] - h["experts_us"] - h["between_us"]
        return out

    def check(self):
        where = f"stage {self.stage} tile {self.head['pos']}"
        if not self.wall > 0:
            raise Refused(f"{where}: a wall time of {self.wall} us")
        p = self.parts()
        for name in ("unassigned", "submission"):
            share = p[name] / self.wall
            # (a marked run prepares and reads each trace between its programs)
            most = float("inf") if self.head["marked"] and name == "submission" else LIMIT
            if not -0.001 <= share <= most:
                raise Refused(f"{where}: {name} is {share:.1%} of the wall time, more than {LIMIT:.0%} or below zero")
        summed = sum(s["wall_us"] for s in self.sequences)
        if abs(summed - self.head["sequences_us"]) > 0.1 * (len(self.sequences) + 1):
            raise Refused(f"{where}: the sequences add up to {summed:.1f} us, the tile says {self.head['sequences_us']:.1f}")


def tiles(lines, name="log", at=None):
    """The checked tiles of a log in order, or those that start at one of `at`. Every stage writes the sequences of a tile, then the tile."""
    waiting, out = collections.defaultdict(list), []
    for number, line in enumerate(lines, 1):
        m = LINE.search(line)
        if not m:
            if "[MIXER " in line:
                raise Refused(f"{name}:{number}: a cut mixer record")
            continue
        kind, stage = m[1], int(m[2])
        try:
            r = json.loads(m[3])
        except ValueError as e:
            raise Refused(f"{name}:{number}: {e}") from None
        if r.get("v") != 1:
            raise Refused(f"{name}:{number}: record version {r.get('v')}, this tool reads 1")
        if kind == "sequence":
            waiting[stage].append(r)
            continue
        seqs = waiting.pop(stage, [])
        try:
            same = all(all(s[k] == r[k] for k in ("lane", "pos", "rows", "marked")) for s in seqs)
            if [s["at"] for s in seqs] != list(range(r["sequences"])) or not same:
                raise Refused(f"{name}:{number}: stage {stage} tile {r['pos']} lacks records or mixes two tiles")
            if at is None or r["pos"] in at:
                t = Tile(stage, r, seqs)
                t.check()
                t.key, t.shape()  # (so that a missing field shows here)
                out.append(t)
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            raise Refused(f"{name}:{number}: a stage {stage} tile with a missing or wrong field: {e!r}") from None
    if waiting:
        raise Refused(f"{name}: stages {sorted(waiting)} end inside a tile")
    return out


def bounds(part, control, marked):
    """`(alone, any)` in microseconds, None if no program holds the part, or the reason it is unknown."""
    kinds = [n for n in control[0].kinds if part in n.split("+")]
    if "unlabelled" in control[0].kinds:
        return "a program has no role"
    if not kinds:
        return None
    if not marked:
        return "no marked run"
    if any(t.shape() != control[0].shape() for t in control + marked):
        return "the runs hold other programs"
    found = []
    for t in marked:
        low = high = 0.0
        for n in kinds:
            # A count or role left out would read as zero in the sums over the sequences.
            for k in (s["kinds"][n] for s in t.sequences if n in s["kinds"]):
                if not {"traced", *FAILED} <= k.keys():
                    return f"{n} programs without trace counts"
                if k["traced"] == k["programs"] and part not in k.get("roles", {}):
                    return f"no {part} time in the trace of {n} programs"
            k = t.kinds[n]
            for why, text in FAILED.items():
                if k[why]:
                    return f"{k[why]} of {k['programs']} {n} programs {text}"
            if k["traced"] != k["programs"]:
                return f"{k['traced']} of {k['programs']} {n} programs traced"
            usual = statistics.median(c.kinds[n]["wall_us"] for c in control)
            if not usual > 0:
                return f"the control has no wall time for the {n} programs"
            change = k["wall_us"] / usual - 1
            if abs(change) > LIMIT:
                return f"the marks changed the {n} programs by {change:+.1%}"
            low += t.roles[n][part][0]
            high += t.roles[n][part][1]
        found.append((low, high))
    return min(f[0] for f in found), max(f[1] for f in found)


def price(walls, queues):
    """One row for each tile start and stage."""
    groups, marks = collections.defaultdict(list), collections.defaultdict(list)
    for t in walls:
        if t.head["marked"]:
            raise Refused(f"stage {t.stage} tile {t.head['pos']}: a marked tile in a control log")
        groups[t.key].append(t)
    for t in queues:
        if t.head["marked"]:
            marks[t.key].append(t)
    lost = sorted(set(marks) - set(groups))
    if lost:
        raise Refused(f"marked tiles without a control (lane, start, rows, valid, context, stage): {lost}")
    rows = []
    for key in sorted(groups):
        control = groups[key]
        if any(t.shape() != control[0].shape() for t in control):
            raise Refused(f"stage {key[5]} tile {key[1]}: the control runs hold different programs")
        median = lambda of: statistics.median(of(t) for t in control)  # noqa: E731
        split = [t.parts() for t in control]
        rows.append({
            "pos": key[1], "rows": key[2], "valid": key[3], "ctx": key[4], "lane": key[0], "stage": key[5],
            "repeats": len(control), "marked_repeats": len(marks[key]),
            "wall_us": median(lambda t: t.wall), "wall_range_us": [min(t.wall for t in control), max(t.wall for t in control)],
            "programs_us": {n: {"programs": k["programs"], "wall_us": median(lambda t, n=n: t.kinds[n]["wall_us"])}
                            for n, k in sorted(control[0].kinds.items())},
            "other_us": {n: statistics.median(p[n] for p in split) for n in split[0] if n != "programs"},
            "bounds_us": {p: bounds(p, control, marks[key]) for p in PARTS},
        })
    return rows


def ranking(rows):
    """For each tile the stages seen, the slowest of them, its parts with a known `alone` bound, the largest
    first, and its unknown parts."""
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["lane"], r["pos"], r["rows"], r["valid"], r["ctx"]].append(r)
    out = {}
    for at, seen in sorted(groups.items()):
        slowest = max(seen, key=lambda r: r["wall_us"])
        known = {p: b[0] for p, b in slowest["bounds_us"].items() if isinstance(b, tuple)}
        unknown = [p for p, b in slowest["bounds_us"].items() if isinstance(b, str)]
        out[at] = (sorted(r["stage"] for r in seen), slowest["stage"], sorted(known.items(), key=lambda x: -x[1]), unknown)
    return out


def report(rows):
    ms = lambda us: f"{us / 1e3:.2f}"  # noqa: E731
    out = []
    for r in rows:
        out.append(f"tile {r['pos']}+{r['rows']} (valid {r['valid']}) ctx {r['ctx']} lane {r['lane']} stage {r['stage']}: {ms(r['wall_us'])} ms "
                   f"({ms(r['wall_range_us'][0])} to {ms(r['wall_range_us'][1])}, n={r['repeats']}, marked n={r['marked_repeats']})")
        for n, k in r["programs_us"].items():
            out.append(f"  {n:<24}{ms(k['wall_us']):>10} ms  {k['programs']} programs")
        for n, v in r["other_us"].items():
            out.append(f"  ({n}){'':<{22 - len(n)}}{ms(v):>10} ms")
        for p, b in r["bounds_us"].items():
            text = "does not run" if b is None else f"unknown: {b}" if isinstance(b, str) else f"alone {ms(b[0])} ms, any {ms(b[1])} ms"
            out.append(f"  part {p:<19}{text}")
    for (lane, pos, width, valid, ctx), (stages, stage, parts, unknown) in ranking(rows).items():
        text = ", ".join(f"{p} {ms(v)} ms" for p, v in parts) or "nothing known"
        text += f"; unknown: {', '.join(unknown)}" if unknown else ""
        out.append(f"exposed on the slowest stage ({stage} of {stages} seen) of tile {pos}+{width} (valid {valid}) ctx {ctx} lane {lane}: {text}")
    return out


def covered(found, stages, name):
    """Refuses a log unless each of its tiles ran on stages 0 to `stages` - 1, equally often."""
    seen = collections.defaultdict(collections.Counter)
    for t in found:
        seen[t.head["marked"], *t.key[:-1]][t.stage] += 1
    for (marked, lane, pos, *_), count in sorted(seen.items()):
        if sorted(count) != list(range(stages)) or len(set(count.values())) != 1:
            raise Refused(f"{name}: {'marked ' if marked else ''}tile {pos} lane {lane} ran {dict(sorted(count.items()))} times by stage, not equally often on all {stages}")


def read(paths, at, stages=None):
    out = []
    for path in paths:
        with open(path, encoding="utf-8", errors="replace") as f:
            found = tiles(f, path, at)
        if not found:
            raise Refused(f"{path}: no mixer records{' of these tiles' if at else ''}")
        if stages is not None:
            covered(found, stages, path)
        out += found
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--walls", nargs="+", required=True, metavar="LOG")
    ap.add_argument("--queues", nargs="+", default=[], metavar="LOG")
    ap.add_argument("--at", help="only tiles that start at these positions")
    ap.add_argument("--stages", type=int, metavar="N", help="demand every tile from N stages, equally often")
    ap.add_argument("--json", metavar="FILE")
    a = ap.parse_args(argv)
    try:
        try:
            at = None if a.at is None else {int(p) for p in a.at.split(",")}
        except ValueError:
            raise Refused(f"--at {a.at}: takes tile starts as whole numbers, for example 0,28672") from None
        if a.stages is not None and a.stages < 1:
            raise Refused(f"--stages {a.stages}: takes 1 or more")
        queues = read(a.queues, at, a.stages)
        rows = price(read(a.walls, at, a.stages), queues)
        missing = sorted((at or set()) - {r["pos"] for r in rows})
        if missing:
            raise Refused(f"no tile starts at {missing}")
        unmarked = sorted((at or set()) - {t.head["pos"] for t in queues if t.head["marked"]})
        if a.stages is not None and a.queues and unmarked:
            raise Refused(f"no marked tile starts at {unmarked}")
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    print("\n".join(report(rows)))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
