#!/usr/bin/env python3
"""Summarises a host-gap baseline run (docs/measurements/host-gap/README.md).

usage: host_gap_report.py <run dir> [--csv summary.csv] [--gaps gaps.csv]

The run directory holds what one card job wrote:

  runs.jsonl            one line per request (tools/bench/host_gap.py)
  <label>.server.log    the server's `--verbose` log (one `token callback` line per request)
  <label>.fr.bin        the server's flight-recorder file (`--flight-recorder`)

A label may carry a suffix after the server's name (`<server>-<suffix>`) when one server process
served more than one client run: its log and recorder file are then looked up under the longest
leading part of the label that has a log.

For every (label, concurrency, mode) it reports, over the timed repeats:

  - the client's and the engine's decode rate, time and tokens per launch;
  - the engine's host clock around each launch, from the `profile` block (the launches of about
    the last second of the round): launch-outstanding time, the launch call, and the host gap
    from one launch's tokens to the next launch call;
  - the time the request's output handlers took per generated token (the server's two log lines
    of each request): the token callback, and the launch feed's writers;
  - the client's wait from its last content chunk to the end of the stream;
  - the device's own view from the flight recorder: for the launches that began between the
    first and the last content chunk of a round, how long the counters of a launch moved and the
    gap from the last change of one launch to the first change of the next.

Only the Python standard library is used.
"""

import collections
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import flight_recorder as fr  # noqa: E402

# device gap histogram: upper bounds in milliseconds (the last bin is open)
GAP_BINS_MS = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
HANDLER = re.compile(r"request (\d+) \((.*?)\): (token callback|launch feed) on the (.+?): (\d+) calls, "
                     r"mean ([\d.]+) us, max ([\d.]+) us, total ([\d.]+) ms")


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


def callbacks(path):
    """The output-handler lines of a server log, one entry per request in the order the requests
    ended: {"id", "thread", "calls", "total_ms", "max_us"} of the token callback ("id" = the
    request's id, as its client read it in the stream), and "feed_calls", "feed_total_ms",
    "feed_max_us" of the launch feed when the log has that line."""
    out = collections.OrderedDict()
    if os.path.exists(path):
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                m = HANDLER.search(line)
                if not m:
                    continue
                e = out.setdefault(m.group(1), {"id": m.group(2), "thread": m.group(4), "calls": 0,
                                                "total_ms": 0.0, "max_us": 0.0})
                pre = "" if m.group(3) == "token callback" else "feed_"
                e[pre + "calls"] = int(m.group(5))
                e[pre + "max_us"] = float(m.group(7))
                e[pre + "total_ms"] = float(m.group(8))
    return [e for e in out.values() if e["calls"]]


def attach_callbacks(rows, cbs):
    """Gives each of one server's records its handler times (`callback`), or None.

    A record that names its request (`request_id`) takes the log entry of that request, so a
    request that failed after its handlers were logged cannot shift the entries of the requests
    after it. A failed record never gets handler times. Records written before the id was kept
    fall back to order: the n-th request without an error is the n-th entry of the log (the
    requests of a round end together: they are taken as a group)."""
    if any(r.get("request_id") for r in rows):
        by_id = {e["id"]: e for e in cbs}
        for r in rows:
            r["callback"] = by_id.get(r.get("request_id")) if "error" not in r else None
        return
    cb_iter = iter(cbs)
    for r in rows:
        r["callback"] = next(cb_iter, None) if "error" not in r else None


def recorder(path):
    """The launches of a flight-recorder file with their wall-clock start (unix ns)."""
    if not os.path.exists(path):
        return None, []
    hdr, recs = fr.load(path)
    ls = fr.launches(recs)
    for L in ls:
        L["unix0"] = hdr["t0_unix_ns"] + int(L["t0"] * 1e6)
    return hdr, ls


def device_view(ls, t_first, t_last):
    """The launches that began inside [t_first, t_last] (unix ns): the most common shape's count,
    moving time, and the gaps before every launch of the window."""
    win = [L for L in ls if t_first <= L["unix0"] <= t_last and L["gap"] is not None]
    if len(win) < 3:
        return None
    shape = collections.Counter(L["shape"] for L in win).most_common(1)[0][0]
    main = [L for L in win if L["shape"] == shape]
    return dict(launches=len(win), shape=shape, shape_launches=len(main),
                moving_ms=[L["t1"] - L["t0"] for L in main], gaps_ms=[L["gap"] for L in win],
                span_ms=(t_last - t_first) / 1e6)


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    run = argv[0]
    opt = argv[1:]
    rows = [json.loads(line) for line in open(os.path.join(run, "runs.jsonl"), encoding="utf-8")]
    labels = list(dict.fromkeys(r["label"] for r in rows))

    def server_of(label):
        parts = label.split("-")
        for n in range(len(parts), 0, -1):
            stem = "-".join(parts[:n])
            if os.path.exists(os.path.join(run, stem + ".server.log")):
                return stem
        return label

    servers = {label: server_of(label) for label in labels}
    recorders = {}
    for stem in dict.fromkeys(servers.values()):
        attach_callbacks([r for r in rows if servers[r["label"]] == stem],
                         callbacks(os.path.join(run, stem + ".server.log")))
        recorders[stem] = recorder(os.path.join(run, stem + ".fr.bin"))
    summary, gap_rows = [], []
    for label in labels:
        mine = [r for r in rows if r["label"] == label]
        hdr, ls = recorders[servers[label]]
        groups = collections.OrderedDict()
        for r in mine:
            groups.setdefault((r["concurrency"], r["mode"], r["repeat"]), []).append(r)
        for conc, mode in dict.fromkeys((k[0], k[1]) for k in groups):
            rounds = [g for (c, m, rep), g in groups.items() if c == conc and m == mode and rep > 0]
            ok = [g for g in rounds if all("error" not in r for r in g)]
            if not ok:
                summary.append(dict(label=label, concurrency=conc, mode=mode, rounds=0))
                continue
            flat = [r for g in ok for r in g]
            gd = [r["gaudium"] or {} for r in flat]
            profs = [g[0]["profile"] or {} for g in ok]
            cb = [r["callback"] for r in flat if r["callback"]]
            dev = []
            for g in ok:
                firsts = [r["first_unix_ns"] for r in g if r.get("first_unix_ns")]
                lasts = [r["last_unix_ns"] for r in g if r.get("last_unix_ns")]
                if firsts and lasts:
                    d = device_view(ls, min(firsts), max(lasts))
                    if d:
                        dev.append(d)
            gaps = [x for d in dev for x in d["gaps_ms"]]
            moving = [x for d in dev for x in d["moving_ms"]]
            row = dict(
                label=label, concurrency=conc, mode=mode, rounds=len(ok),
                method=gd[0].get("engine_method"),
                tokens=med([(r["timings"] or {}).get("predicted_n") for r in flat]),
                finish=",".join(sorted({str(r.get("finish_reason")) for r in flat})),
                client_tail_ms=med([r.get("client_tail_ms") for r in flat]),
                client_total_ms=med([r.get("client_total_ms") for r in flat]),
                client_tok_s=med([sum(r["client_decode_tok_s"] or 0 for r in g) for g in ok]),
                engine_tok_s=med([sum((r["gaudium"] or {}).get("decode_tok_s") or 0 for r in g) for g in ok]),
                prefill_ms=med([x.get("prefill_ms") for x in gd]),
                ms_per_step=med([x.get("ms_per_step") for x in gd]),
                tok_per_step=med([x.get("tok_per_step") for x in gd]),
                prof_step_ms=med([p.get("step_ms") for p in profs]),
                prof_dev_ms=med([p.get("dev_ms") for p in profs]),
                prof_gap_ms_mean=med([p.get("gap_ms_mean") for p in profs]),
                prof_gap_ms_max=max([p.get("gap_ms_max") or 0 for p in profs], default=None),
                prof_launch_us=med([(p.get("host") or {}).get("launch_us") for p in profs]),
                prof_gap_hist=[sum(x) for x in zip(*[p["gap_hist"] for p in profs if p.get("gap_hist")])] or None,
                callback_thread=cb[0]["thread"] if cb else None,
                callback_us_mean=(sum(c["total_ms"] for c in cb) * 1e3 / sum(c["calls"] for c in cb)) if cb else None,
                callback_us_max=max((c["max_us"] for c in cb), default=None),
                # the launch feed's writers, per generated token (logs that have the line)
                feed_us_per_token=(sum(c["feed_total_ms"] for c in cb) * 1e3 / sum(c["calls"] for c in cb))
                if cb and all("feed_total_ms" in c for c in cb) else None,
                feed_us_max=max((c["feed_max_us"] for c in cb), default=None)
                if cb and all("feed_max_us" in c for c in cb) else None,
                dev_launches=sum(d["launches"] for d in dev) or None,
                dev_shape=str(dev[0]["shape"]) if dev else None,
                dev_moving_ms=med(moving),
                dev_gap_ms_median=med(gaps), dev_gap_ms_mean=(sum(gaps) / len(gaps)) if gaps else None,
                dev_gap_ms_p95=pct(gaps, 0.95), dev_gap_ms_max=max(gaps, default=None),
                dev_gap_share_pct=(100 * sum(gaps) / sum(d["span_ms"] for d in dev)) if dev else None,
                recorder_pass_us=(1e6 * (hdr["t_end_ns"] or hdr["t_heartbeat_ns"]) / 1e9 / max(1, hdr["passes"])) if hdr else None,
            )
            summary.append(row)
            hist = [0] * (len(GAP_BINS_MS) + 1)
            for x in gaps:
                hist[next((i for i, b in enumerate(GAP_BINS_MS) if x < b), len(GAP_BINS_MS))] += 1
            gap_rows.append((label, conc, mode, hist))

    def f(v, p=2):
        return "-" if v is None else ("%.*f" % (p, v) if isinstance(v, float) else str(v))

    print("| configuration | streams | sampling | method | client tok/s | engine tok/s | ms/launch | tok/launch |"
          " host gap ms | launch call us | callback + feed us/token (thread) | device moving ms |"
          " device gap ms median (mean, p95) | device gap share |")
    print("|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in summary:
        if not r.get("rounds"):
            print("| %s | %s | %s | failed |" % (r["label"], r["concurrency"], r["mode"]))
            continue
        print("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s + %s (%s) | %s | %s (%s, %s) | %s %% |" % (
            r["label"], r["concurrency"], r["mode"], r["method"], f(r["client_tok_s"]), f(r["engine_tok_s"]),
            f(r["ms_per_step"], 3), f(r["tok_per_step"], 3), f(r["prof_gap_ms_mean"], 4), f(r["prof_launch_us"], 1),
            f(r["callback_us_mean"], 1), f(r["feed_us_per_token"], 1), r["callback_thread"] or "-", f(r["dev_moving_ms"], 3),
            f(r["dev_gap_ms_median"], 3), f(r["dev_gap_ms_mean"], 3), f(r["dev_gap_ms_p95"], 3), f(r["dev_gap_share_pct"], 2)))
    if "--csv" in opt:
        cols = [k for k in summary[0] if k != "prof_gap_hist"] if summary else []
        keys = sorted({k for r in summary for k in r} - {"prof_gap_hist"}, key=lambda k: (cols + [k]).index(k))
        with open(opt[opt.index("--csv") + 1], "w", encoding="utf-8") as fo:
            fo.write(",".join(keys + ["prof_gap_hist_lt_10us", "lt_100us", "lt_1ms", "lt_10ms", "ge_10ms"]) + "\n")
            for r in summary:
                h = r.get("prof_gap_hist") or [""] * 5
                fo.write(",".join(('"%s"' % r[k] if isinstance(r.get(k), str) else f(r.get(k), 4)) for k in keys)
                         + "," + ",".join(str(x) for x in h) + "\n")
    if "--gaps" in opt:
        with open(opt[opt.index("--gaps") + 1], "w", encoding="utf-8") as fo:
            fo.write("label,concurrency,mode," + ",".join("lt_%gms" % b for b in GAP_BINS_MS) + ",ge_%gms\n" % GAP_BINS_MS[-1])
            for label, conc, mode, hist in gap_rows:
                fo.write("%s,%d,%s,%s\n" % (label, conc, mode, ",".join(str(x) for x in hist)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
