#!/usr/bin/env python3
"""Reads a Gaudium flight-recorder file (`gaudium --flight-recorder <file> ...`).

usage: flight_recorder.py <file> [--list N] [--profile] [--from MS] [--csv out.csv]

Prints:
  - the header: whether the recorder stopped in order, or was cut off (a kill, a crash, a hang),
    how long it ran, its polling rate and the recorder thread's CPU use;
  - a launch census: each launch's signal set, start, how long its counters moved, the gap to the
    launch before, and the final count of every engine class (MME, TPC, EDMA);
  - launch shapes (launches with the same final counts: a decode step of one width, a prefill
    chunk, ...) with their median device time;
  - with --profile, for the two most common shapes, the time each sixteenth of the MME signals
    takes inside a launch (a per-layer-group timeline), and when the TPC and EDMA counters move;
  - the last launch seen: for a file that was not stopped in order, where the card was.

Format (little-endian, written by gaudium/card/src/synapse/flight_recorder.rs; see
docs/flight-recorder.md): a header of `header_bytes`, then a ring of 16-byte records
(t_ns u64, sm u16, obj u16, val u32). The n-th record written is in slot n % capacity, and the
header's count says how many were written, so the ring holds the last min(count, capacity).

Engine slots inside a signal set of 128 objects (sync manager 3, objects 2048 + 128 * set):
0-15 MME, 16-79 TPC, 80-95 EDMA, 96-111 rotator, 112-119 debug, 120-127 semaphore. A set's
counters run up during a launch and are set back to zero when it completes.

Only the Python standard library is used.
"""
import collections
import statistics
import struct
import sys

MAGIC = b"GDMFLREC"
HDR = struct.Struct("<8sIIII QQQQQQQQQ IIIIII QII 256s")
REC = struct.Struct("<QHHI")
STATES = {1: "starting", 2: "polling", 3: "stopped in order", 4: "gave up"}
KIND_INITIAL, KIND_MARK = 0x8000, 0x4000
SETS_LO, SETS_HI, SET_SIZE = 2048, 4096, 128
CLASSES = (("mme", 0, 16), ("tpc", 16, 80), ("edma", 80, 96), ("rot", 96, 112))
POOLS = ((1024, 1408, "completion queue slots"), (1408, 1920, "long objects"),
         (2048, 4096, "signal sets"), (4096, 4111, "watchdog objects"))


def _snapshot(f):
    """Reads the header and the ring once; returns (header bytes, file bytes, count before, count after)."""
    f.seek(0)
    head = f.read(HDR.size)
    f.seek(0)
    b = f.read()
    f.seek(0)
    tail = f.read(HDR.size)
    return head, b, HDR.unpack_from(head, 0)[6], HDR.unpack_from(tail, 0)[6]


def load(path):
    """The header and the records kept, oldest first. A file still being written is read again until
    the copy is consistent: records whose slot the writer reused while the copy was made are dropped."""
    with open(path, "rb") as f:
        head = f.read(HDR.size)
        if len(head) < HDR.size or head[:8] != MAGIC:
            sys.exit("%s: not a flight-recorder file" % path)
        for _ in range(5):
            head, b, c_before, c_after = _snapshot(f)
            capacity = HDR.unpack_from(head, 0)[5]
            if c_after - c_before < capacity:
                break
    (magic, version, hdr_bytes, rec_bytes, state, capacity, count, t0_unix, t_hb, t_end, passes, reads,
     cpu_ns, max_read_ns, pid, session, sleep_us, hot_ms, cold, objects, block_addr, block_bytes, sm,
     note) = HDR.unpack_from(head, 0)
    if version != 1 or rec_bytes != REC.size:
        sys.exit("%s: format version %d with %d-byte records is not known here" % (path, version, rec_bytes))
    hdr = dict(version=version, state=state, capacity=capacity, count=count, t0_unix_ns=t0_unix,
               t_heartbeat_ns=t_hb, t_end_ns=t_end, passes=passes, reads=reads, cpu_ns=cpu_ns,
               max_read_ns=max_read_ns, pid=pid, session=session, sleep_us=sleep_us, hot_ms=hot_ms,
               cold_quota=cold, objects=objects, block_addr=block_addr, block_bytes=block_bytes,
               sync_manager=sm, note=note.split(b"\0")[0].decode(errors="replace"))
    # records n < c_after - capacity may have been overwritten during the copy; n >= count were not
    # published when the header was read
    first = max(count - min(count, capacity), c_after - capacity, 0)
    recs = []
    for n in range(first, count):
        off = hdr_bytes + (n % capacity) * rec_bytes
        if off + rec_bytes > len(b):
            break
        recs.append(REC.unpack_from(b, off))
    hdr["overwritten"] = first
    hdr["dropped_while_reading"] = first - (count - min(count, capacity))
    return hdr, recs


def pool(obj):
    for lo, hi, name in POOLS:
        if lo <= obj < hi:
            return name
    return "other"


def launches(recs):
    """Splits signal-set changes into launches. Each launch: set, t0/t1/t_reset (ms), samples per
    slot [(ms, value)], final count per engine class."""
    out, cur = [], {}
    for t, sm, obj, raw in recs:
        if sm & KIND_MARK and obj == 4:
            # a new device session: what was counting before is over (its end was not seen)
            out += [L for L in cur.values() if L is not None]
            cur = {}
            continue
        if sm & (KIND_INITIAL | KIND_MARK) or not SETS_LO <= obj < SETS_HI:
            continue
        val = raw & 0x7FFF
        s, slot = divmod(obj - SETS_LO, SET_SIZE)
        ms = t / 1e6
        L = cur.get(s)
        # a new launch on this set: its counters were set back and move again, or a counter is lower
        # than it was (the reset fell between two samples)
        if L is not None and val != 0 and (L["reset"] is not None or (L["samp"].get(slot) and val < L["samp"][slot][-1][1])):
            out.append(L)
            L = cur[s] = None
        if L is None:
            if val == 0:
                continue
            L = cur[s] = dict(set=s, t0=ms, reset=None, samp=collections.defaultdict(list))
        if val == 0:
            # only a slot that counted in this launch can show its reset; a zero from a slot that has
            # not moved yet is the previous launch's reset read late in the polling order
            if L["reset"] is None and slot in L["samp"]:
                L["reset"] = ms
            continue
        L["samp"][slot].append((ms, val))
    out += [L for L in cur.values() if L is not None]
    for L in out:
        L["t1"] = max(x[-1][0] for x in L["samp"].values())
        L["final"] = {}
        for name, lo, hi in CLASSES:
            L["final"][name] = [x[-1][1] for o, x in sorted(L["samp"].items()) if lo <= o < hi]
        L["n"] = sum(len(x) for x in L["samp"].values())
        L["shape"] = tuple(max(L["final"][c] or [0]) for c in ("mme", "tpc", "edma"))
    out.sort(key=lambda L: L["t0"])
    for i, L in enumerate(out):
        L["gap"] = L["t0"] - out[i - 1]["t1"] if i else None
    return out


def describe(hdr, recs):
    st = hdr["state"]
    end = hdr["t_end_ns"] or hdr["t_heartbeat_ns"]
    print("state: %s%s" % (STATES.get(st, "unknown %d" % st), (": " + hdr["note"]) if hdr["note"] else ""))
    if st == 2 and not hdr["t_end_ns"]:
        print("  NOT STOPPED IN ORDER: the process was killed or crashed, is still running, or never closed"
              " the device; last heartbeat %.3f s after the start" % (hdr["t_heartbeat_ns"] / 1e9))
        last_change = max((t for t, sm, o, v in recs if not sm & (KIND_INITIAL | KIND_MARK)), default=0)
        print("  last counter change at %.3f s (%.1f ms before the last heartbeat)" % (
            last_change / 1e9, (hdr["t_heartbeat_ns"] - last_change) / 1e6))
    print("pid %d, session %d, sync manager %d (block 0x%x, %d bytes), %d objects followed" % (
        hdr["pid"], hdr["session"], hdr["sync_manager"], hdr["block_addr"], hdr["block_bytes"], hdr["objects"]))
    print("records: %d written, %d kept (ring of %d), %d overwritten" % (
        hdr["count"], len(recs), hdr["capacity"], hdr["overwritten"]))
    if hdr["dropped_while_reading"]:
        print("  (the file was being written: %d records overwritten while it was read were left out)" % hdr["dropped_while_reading"])
    if end:
        secs = end / 1e9
        print("ran %.3f s: %d passes (%.1f us apart), %d reads; sleep %d us between passes; longest read pass %.1f us" % (
            secs, hdr["passes"], 1e6 * secs / max(1, hdr["passes"]), hdr["reads"], hdr["sleep_us"], hdr["max_read_ns"] / 1e3))
        print("recorder thread CPU %.3f s = %.1f %% of one host core" % (hdr["cpu_ns"] / 1e9, 100 * hdr["cpu_ns"] / end))
    marks = collections.defaultdict(list)
    for t, sm, o, v in recs:
        if sm & KIND_MARK:
            marks[o].append((t, v))
    if len(marks.get(0, [])) > 1 and len(marks.get(3, [])) > 1:
        # each mark covers the time since the one before
        span = marks[3][-1][0] - marks[3][0][0]
        busy = sum(v for t, v in marks[3][1:])
        hot = [v for t, v in marks.get(2, [])] or [0]
        print("per mark window (%d windows): passes median %d; reading took %.1f %% of the time; hot objects median %d, max %d" % (
            len(marks[0]), statistics.median(v for t, v in marks[0]), 100 * busy / max(1, span),
            statistics.median(hot), max(hot)))
    sessions = [(t, v) for t, sm, o, v in recs if sm & KIND_MARK and o == 4]
    if sessions:
        print("device sessions in the kept records: %s" % ", ".join("%d at %.3f s" % (v, t / 1e9) for t, v in sessions))
    per = collections.Counter(pool(o) for t, sm, o, v in recs if not sm & (KIND_INITIAL | KIND_MARK))
    print("changes by pool: %s" % dict(per))


def profile(g, shape, steps=16):
    g = [L for L in g if L["gap"] is not None and L["gap"] < 1.0 and 0 in L["samp"]]
    if len(g) < 3:
        return
    total = shape[0]
    print("MME progress inside launches of shape %s (%d launches seen from their start): time per 1/%d of %d MME signals" % (
        shape, len(g), steps, total))
    prev = [0.0] * len(g)
    for k in range(1, steps + 1):
        target = total * k / steps
        ts = []
        for L in g:
            s = L["samp"][0]
            tt, pv = None, (L["t0"], 0)
            for t, v in s:
                if v >= target:
                    tt = pv[0] + (t - pv[0]) * (target - pv[1]) / max(1, v - pv[1])
                    break
                pv = (t, v)
            ts.append((tt if tt is not None else s[-1][0]) - L["t0"])
        seg = [b - a for a, b in zip(prev, ts)]
        prev = ts
        print("  %5.1f %%  at %7.3f ms   this sixteenth %6.3f ms (min %.3f, max %.3f)" % (
            100 * k / steps, statistics.median(ts), statistics.median(seg), min(seg), max(seg)))
    sp = [statistics.median(b[0] - a[0] for a, b in zip(L["samp"][0], L["samp"][0][1:])) for L in g if len(L["samp"][0]) > 2]
    if sp:
        print("  MME sample spacing median %.0f us" % (statistics.median(sp) * 1e3))
    for name, lo, hi in CLASSES[1:3]:
        f = [min(x[0][0] for o, x in L["samp"].items() if lo <= o < hi) - L["t0"] for L in g if any(lo <= o < hi for o in L["samp"])]
        last = [max(x[-1][0] for o, x in L["samp"].items() if lo <= o < hi) - L["t0"] for L in g if any(lo <= o < hi for o in L["samp"])]
        if f:
            print("  %s counters move from %.3f ms to %.3f ms after the first signal (medians)" % (
                name.upper(), statistics.median(f), statistics.median(last)))


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    path = argv[0]
    opt = argv[1:]
    nlist = int(opt[opt.index("--list") + 1]) if "--list" in opt else 12
    t_from = float(opt[opt.index("--from") + 1]) if "--from" in opt else 0.0
    hdr, recs = load(path)
    print("file %s" % path)
    describe(hdr, recs)
    Ls = [L for L in launches(recs) if L["t0"] >= t_from]
    print("%d launches from %.1f ms; by signal set: %s" % (
        len(Ls), t_from, dict(sorted(collections.Counter(L["set"] for L in Ls).items()))))
    for L in Ls[:nlist]:
        f = L["final"]
        print("  set %2d  start %10.3f ms  moving %7.3f ms  gap before %s  samples %5d | MME x%d %s | TPC x%d %s..%s | EDMA x%d %s" % (
            L["set"], L["t0"], L["t1"] - L["t0"], "%7.3f ms" % L["gap"] if L["gap"] is not None else "      -   ",
            L["n"], len(f["mme"]), max(f["mme"] or [0]), len(f["tpc"]), min(f["tpc"] or [0]), max(f["tpc"] or [0]),
            len(f["edma"]), max(f["edma"] or [0])))
    by = collections.defaultdict(list)
    for L in Ls:
        by[L["shape"]].append(L)
    print("launch shapes (final MME, TPC, EDMA count): launches, moving time median (min, max), gap before median")
    for sh, g in sorted(by.items(), key=lambda x: -len(x[1])):
        if len(g) < 3:
            continue
        d = [L["t1"] - L["t0"] for L in g]
        gp = [L["gap"] for L in g if L["gap"] is not None and L["gap"] < 5]
        print("  %-20s x%-4d %7.3f ms (%.3f, %.3f)  gap %s" % (
            sh, len(g), statistics.median(d), min(d), max(d), "%.3f ms" % statistics.median(gp) if gp else "-"))
    if "--profile" in opt:
        for sh, g in sorted(by.items(), key=lambda x: -len(x[1]))[:2]:
            profile(g, sh)
    if Ls:
        L = Ls[-1]
        f = L["final"]
        common = max(by.items(), key=lambda x: len(x[1]))[0] if by else None
        done = "completed (counters set back at %.3f ms)" % L["reset"] if L["reset"] is not None else "NOT completed: still counting when the record ends"
        print("last launch: set %d, started %.3f ms, last change %.3f ms, %s; MME %s TPC %s EDMA %s" % (
            L["set"], L["t0"], L["t1"], done, max(f["mme"] or [0]), max(f["tpc"] or [0]), max(f["edma"] or [0])))
        if L["reset"] is None and common and common[0]:
            print("  that is %.0f %% of the MME signals of the most common launch shape %s" % (
                100 * max(f["mme"] or [0]) / common[0], common))
    if "--csv" in opt:
        out = opt[opt.index("--csv") + 1]
        with open(out, "w") as fo:
            fo.write("t_ms,kind,sm,obj,raw,value,pool\n")
            for t, sm, o, v in recs:
                kind = "mark" if sm & KIND_MARK else "initial" if sm & KIND_INITIAL else "change"
                fo.write("%.4f,%s,%d,%d,0x%x,%d,%s\n" % (t / 1e6, kind, sm & 0xFF, o, v, v & 0x7FFF, pool(o) if kind != "mark" else ""))
        print("wrote %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
