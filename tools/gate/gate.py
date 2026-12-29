#!/usr/bin/env python3
"""Regression gate: token identity of the served methods, on the card, run by hand (docs/gate.md).

    tools/gate/gate.py --models <dir> --kernels <dir> [--h6 <file>] [--gaudium <bin>] [--full] [--only <row>]

Rows come from tools/gate/gate.json, each one engine process, one after another:

  generate  `gaudium --generate --compare-k0 --dump-tokens` with the row's model and method, every prompt
            under every sampling (greedy and seeded sampled). Every run must be token-identical to its own
            K=0 reference on the same engine (a fork listed in known_ties.json, at that index and traced in
            the log, excepted) and equal the committed golden stream of its golden key, written earlier by
            this engine (tools/gate/golden/<key>.json, `--write-golden`).
  vision    `gaudium --vision-suite gaudium/tests/vision_suite/suite.json` (its `only` rows; all in vision/all).
  lanes     a `gaudium --serve --parallel N` on a free local port, then tools/lanes_check.py: references one
            request at a time, then the same requests side by side; every stream must equal its reference.

Quick rows run by default (a few minutes); --full adds the rest. Direct engines compile no Synapse recipes;
pass --h6 <file> (or set GAUDIUM_H6) for the coefficient file, or --dry-run to print the exact commands
without opening the card.

This opens the card: run it under the card lock of your site, with nothing else holding the device, and
never from a scheduled or push-triggered job. Exit status 0 only when every selected row passed.
"""

import argparse
import datetime
import json
import os
import random
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SUITE = os.path.join(ROOT, "gaudium", "tests", "vision_suite", "suite.json")
LANES = os.path.join(ROOT, "tools", "lanes_check.py")

PREFILL_RE = re.compile(r"\[gaudium\] prefill: (\d+) tok in ([\d.]+) ms .* \| decode: (\d+) tok in ([\d.]+) ms \(([\d.]+) tok/s")
METHOD_RE = re.compile(r"\[gaudium\] method: (.+?) \| launches: (\d+) \| tokens/launch: ([\d.]+)")
IDENT_RE = re.compile(r"\[gaudium\] IDENTITY vs K=0 \(([^)]*)\): (.*)")
DIVERGE_RE = re.compile(r"FIRST DIVERGENCE at generated index (\d+)")
TRACE_RE = re.compile(r"\[gaudium\] FORK TRACE at generated index (\d+): (.*)")
TOKENS_RE = re.compile(r"^TOKENS: \[(.*)\]$")
CHECK_RE = re.compile(r"\[gaudium\] sample-check:(.*)")


def parse_log(text):
    """One entry per request, in order: its tokens, identity verdict, fork traces, method, rates."""
    reqs, tokens = [], None
    for line in text.splitlines():
        line = line.rstrip()
        m = TOKENS_RE.match(line)
        if m:
            tokens = [int(x) for x in m.group(1).split(",") if x.strip()]
            continue
        m = PREFILL_RE.search(line)
        if m:
            reqs.append({"tokens": tokens, "prompt_tokens": int(m.group(1)), "decode_tok_s": float(m.group(5)), "traces": {}})
            tokens = None
            continue
        if not reqs:
            continue
        cur = reqs[-1]
        if (m := METHOD_RE.search(line)):
            cur["method"], cur["tok_per_launch"] = m.group(1), float(m.group(3))
        elif (m := IDENT_RE.search(line)):
            d = DIVERGE_RE.search(m.group(2))
            cur["identity"] = {"identical": m.group(2).startswith("identical"), "first_divergence": int(d.group(1)) if d else None,
                               "text": m.group(2)}
        elif (m := TRACE_RE.search(line)):
            cur["traces"][int(m.group(1))] = m.group(2)
        elif (m := CHECK_RE.search(line)):
            cur["sample_check"] = m.group(1).strip()
    return reqs


def prompt_text(p):
    """A prompt's text: given, or a long synthetic record of `synthetic_words` words (seeded, the same on every host) with
    the question `tail` after it, for rows that must cross the K/V chunk boundary."""
    if "prompt" in p:
        return p["prompt"]
    rng = random.Random(p.get("seed", 1))
    places = "harbour mill ford bridge market chapel quarry orchard warehouse tannery".split()
    goods = "salt rope barley wool timber cloth iron candles cheese nails".split()
    words, out = 0, []
    while words < p["synthetic_words"]:
        s = (f"On day {rng.randint(1, 365)} the {rng.choice(places)} recorded {rng.randint(2, 900)} loads of "
             f"{rng.choice(goods)} and sent {rng.randint(1, 90)} of them to the {rng.choice(places)}.")
        out.append(s)
        words += len(s.split())
    return " ".join(out) + "\n\n" + p["tail"]


def sub_models(args, models):
    return [a.replace("{models}", models) for a in args]


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def golden_path(key):
    return os.path.join(HERE, "golden", key + ".json")


def load_golden(key):
    try:
        with open(golden_path(key), encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {"about": "", "streams": {}}


def save_golden(key, g):
    g["about"] = ("Golden K=0 token streams of one model configuration, written by tools/gate/gate.py --write-golden "
                  "from runs that were token-identical to their K=0 reference. Key: <prompt>|<sampling>.")
    with open(golden_path(key), "w", encoding="utf-8") as f:
        json.dump(g, f, indent=1, sort_keys=True)
        f.write("\n")


def engine_version(gaudium):
    try:
        out = subprocess.run([gaudium, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
        return out.splitlines()[0] if out else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class Gate:
    def __init__(self, a, cfg, ties):
        self.a, self.cfg = a, cfg
        self.ties = {(t["row"], t["prompt"], t["sampling"], int(t["index"])): t for t in ties}
        self.prompts = {p["name"]: prompt_text(p) for p in cfg["prompts"]}
        self.common = ["--kernels", a.kernels]
        if a.h6:
            self.common += ["--h6", a.h6]
        if a.cache_dir:
            self.common += ["--cache-dir", a.cache_dir]
        self.golden_changed = {}
        self.goldens = {}            # golden key -> its streams, loaded once: rows sharing a key see each other's writes
        self.written = set()         # (golden key, stream key) written by this run

    def log(self, msg):
        print(msg, flush=True)

    def run_cmd(self, cmd, log_path, timeout, out_path=None):
        self.log("  $ " + " ".join(shlex.quote(c) for c in cmd))
        if self.a.dry_run:
            return 0, ""
        t0 = time.monotonic()
        with open(log_path, "w", encoding="utf-8") as err, open(out_path or os.devnull, "w", encoding="utf-8") as out:
            p = subprocess.Popen(cmd, stdout=out, stderr=err)
            try:
                rc = p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                # never SIGKILL an engine that may have launches queued (AGENTS.md section 8): SIGTERM, wait for it
                rc = "timeout"
                if not stop_server(p):
                    raise SystemExit(f"gate: {cmd[0]} (pid {p.pid}) did not exit {STOP_WAIT_S} s after SIGTERM; "
                                     "stopping here, with nothing else started on the card")
            except BaseException:
                # cancelled (Ctrl-C, or SIGTERM to the gate): the engine drains and exits before the gate does
                print(f"gate: cancelled; stopping {cmd[0]} (pid {p.pid}) with SIGTERM and waiting for it", file=sys.stderr)
                stop_server(p)
                raise
        with open(log_path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        self.log(f"  exit {rc} after {time.monotonic() - t0:.0f} s")
        return rc, text

    # --------------------------------------------------------------------------- generate rows
    def generate(self, row, rdir):
        names = row.get("prompts") or [p["name"] for p in self.cfg["prompts"]]
        samplings = row.get("samplings") or self.cfg["samplings"]
        files = []
        for n in names:
            path = os.path.join(rdir, f"prompt-{n}.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.prompts[n])
            files.append(path)
        cmd = [self.a.gaudium, "--generate", "--model", os.path.join(self.a.models, row["model"])] + self.common
        cmd += sub_models(self.cfg["args"] + row.get("args", []), self.a.models)
        cmd += ["--prompt-file", files[0]] + [x for f in files[1:] for x in ("--also-prompt-file", f)]
        for s in samplings:
            cmd += ["--sampling", s]
        cmd += self.a.extra
        rc, text = self.run_cmd(cmd, os.path.join(rdir, "stderr.log"), self.a.timeout, os.path.join(rdir, "stdout.txt"))
        if self.a.dry_run:
            return {"status": "dry", "failures": []}
        failures, notes = [], []
        if rc != 0:
            failures.append(f"the engine exited with status {rc} (log: {os.path.join(rdir, 'stderr.log')})")
        reqs = parse_log(text)
        plan = [(n, s) for n in names for s in samplings]
        if len(reqs) != len(plan):
            failures.append(f"{len(reqs)} reports in the log for {len(plan)} runs")
        golden = self.goldens.setdefault(row["golden"], load_golden(row["golden"]))
        pending = []   # (stream key, tokens) to write once the whole row passed
        runs = []
        for (n, s), r in zip(plan, reqs):
            key = f"{n}|{s}"
            run = {"prompt": n, "sampling": s, "method": r.get("method", "0"), "tokens": len(r["tokens"] or []),
                   "tok_per_launch": r.get("tok_per_launch"), "decode_tok_s": r["decode_tok_s"]}
            ident = r.get("identity")
            tie_at = None   # where the golden comparison stops: a known tie, or a reported divergence
            if ident is None:
                failures.append(f"{key}: no identity verdict against K=0 in the log")
            elif not ident["identical"]:
                i = ident["first_divergence"]
                tie = self.ties.get((row["name"], n, s, i)) if i is not None else None
                if tie and i in r["traces"]:
                    tie_at = i
                    notes.append(f"{key}: known tie at index {i} ({tie.get('note', '')}); trace: {r['traces'][i]}")
                else:
                    tie_at = i  # the golden comparison checks the stream before the fork only
                    failures.append(f"{key}: not identical to K=0: {ident['text']}"
                                    + (f"; fork trace: {r['traces'][i]}" if i in r["traces"] else ""))
            if "--sample-check" in row.get("args", []) and s != "0":
                m = re.search(r"(\d+) rows sampled again on the host, (\d+) mismatches", r.get("sample_check") or "")
                if not m:
                    failures.append(f"{key}: no sample-check report in the log")
                elif int(m.group(2)) or not int(m.group(1)):
                    failures.append(f"{key}: sample-check: {r['sample_check']}")
            toks = r["tokens"]
            if toks is not None and len(toks) >= 16 and len(set(toks)) == 1:
                # identity alone cannot catch a broken K=0 (NaN logits give token 0 forever, in both runs alike)
                failures.append(f"{key}: the stream is one token ({toks[0]}) repeated {len(toks)} times: a broken K=0, not a reply")
            if toks is None:
                failures.append(f"{key}: no TOKENS line (the row needs --dump-tokens)")
            elif self.a.write_golden:
                if ident and ident["identical"]:
                    old = golden["streams"].get(key)
                    if (row["golden"], key) in self.written and old != toks:
                        # an earlier row of this run wrote it: two processes of one configuration disagree on K=0
                        failures.append(f"{key}: differs from the stream another row of golden key {row['golden']} wrote in this "
                                        f"run, at index {first_diff(old, toks)}: K=0 is not the same in both processes")
                    elif old != toks:
                        pending.append((key, toks))
                        run["golden"] = "written" if old is None else f"rewritten (was different from index {first_diff(old, toks)})"
                    else:
                        self.written.add((row["golden"], key))
                else:
                    failures.append(f"{key}: not written to the golden file: the run was not identical to K=0")
            else:
                want = golden["streams"].get(key)
                if want is None:
                    failures.append(f"{key}: no golden stream in {os.path.relpath(golden_path(row['golden']), ROOT)} (--write-golden)")
                else:
                    a, b = (toks[:tie_at], want[:tie_at]) if tie_at is not None else (toks, want)
                    d = first_diff(a, b)
                    if d is not None:
                        failures.append(f"{key}: the K=0 stream changed: differs from the golden stream at index {d} "
                                        f"({toks[d] if d < len(toks) else 'end'} vs {want[d] if d < len(want) else 'end'})")
            runs.append(run)
        # golden streams are written only from a row whose every run passed: one bad run makes the whole row suspect
        if pending and failures:
            failures.append(f"no golden stream of this row was written ({len(pending)} held back): the row has failures")
            for run in runs:
                run.pop("golden", None)
        elif pending:
            for key, toks in pending:
                golden["streams"][key] = toks
                self.written.add((row["golden"], key))   # later rows of this key must agree
            self.golden_changed[row["golden"]] = golden
            golden["engine"] = engine_version(self.a.gaudium)
        return {"status": "fail" if failures else "pass", "failures": failures, "notes": notes, "runs": runs}

    # --------------------------------------------------------------------------- vision rows
    def vision(self, row, rdir):
        cmd = [self.a.gaudium, "--vision-suite", SUITE, "--models", self.a.models] + self.common + ["--out", os.path.join(rdir, "suite")]
        for o in row.get("only") or []:
            cmd += ["--only", o]
        if self.a.extra:
            cmd += ["--"] + self.a.extra
        rc, text = self.run_cmd(cmd, os.path.join(rdir, "stderr.log"), self.a.timeout * 8, os.path.join(rdir, "stdout.txt"))
        if self.a.dry_run:
            return {"status": "dry", "failures": []}
        failures = [] if rc == 0 else [f"the vision suite exited with status {rc} (see {rdir}/suite/report.json and stdout.txt)"]
        return {"status": "fail" if failures else "pass", "failures": failures}

    # --------------------------------------------------------------------------- lanes rows
    def lanes(self, row, rdir):
        model = row["model"]
        serve = [self.a.gaudium, "--serve", "--model", f"{model}={os.path.join(self.a.models, model)}"] + self.common
        serve += sub_models(row.get("serve_args", []), self.a.models) + self.a.extra
        port = self.a.port or free_port()
        serve += ["--host", "127.0.0.1", "--port", str(port)]
        base = f"http://127.0.0.1:{port}"
        self.log("  $ " + " ".join(shlex.quote(c) for c in serve) + " &")
        if self.a.dry_run:
            return {"status": "dry", "failures": []}
        failures = []
        with open(os.path.join(rdir, "server.log"), "w", encoding="utf-8") as slog:
            srv = subprocess.Popen(serve, stdout=slog, stderr=subprocess.STDOUT)
            try:
                if not wait_health(base, srv, self.a.timeout):
                    failures.append(f"the server did not answer /health (exit {srv.poll()}; see {rdir}/server.log)")
                else:
                    ref = os.path.join(rdir, "lanes-ref.json")
                    check = [sys.executable, LANES, "--base", base, "--model", model] + row.get("check_args", [])
                    # the references: one request at a time (the concurrency list is for the check only)
                    refcmd = list(check)
                    if "--concurrency" in refcmd:
                        i = refcmd.index("--concurrency")
                        del refcmd[i:i + 2]
                    steps = (("write-ref", refcmd + ["--write-ref", ref]),
                             ("check", check + ["--check", ref, "--out", os.path.join(rdir, "lanes.json")]))
                    for step, cmd in steps:
                        rc, _ = self.run_cmd(cmd, os.path.join(rdir, f"lanes-{step}.log"), self.a.timeout * 4,
                                             os.path.join(rdir, f"lanes-{step}.txt"))
                        if rc != 0:
                            failures.append(f"lanes_check {step} failed with status {rc} (see {rdir}/lanes-{step}.txt)")
                            break
            finally:
                if not stop_server(srv):
                    raise SystemExit(f"gate: the lanes server (pid {srv.pid}) did not exit {STOP_WAIT_S} s after SIGTERM; "
                                     "stopping here, with nothing else started on the card")
        return {"status": "fail" if failures else "pass", "failures": failures}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_health(base, proc, timeout):
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(base + "/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except OSError:
            pass
        time.sleep(3)
    return False


STOP_WAIT_S = 300   # how long an engine may take to drain and exit after SIGTERM


def stop_server(proc):
    """SIGTERM, so the engine drains what it queued on the card before it exits (AGENTS.md section 8). False when it is
    still running after STOP_WAIT_S: it is left running (never SIGKILLed), and the caller must start nothing else."""
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=STOP_WAIT_S)
        except subprocess.TimeoutExpired:
            print("gate: the engine did not exit %d s after SIGTERM; it is left running (pid %d): stop it by hand, "
                  "never with SIGKILL while it may have launches queued" % (STOP_WAIT_S, proc.pid), file=sys.stderr)
            return False
    return True


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--models", help="directory the model names and {models} resolve in")
    ap.add_argument("--kernels", help="built kernel directory (or GAUDIUM_KERNELS)", default=os.environ.get("GAUDIUM_KERNELS"))
    ap.add_argument("--h6", help="Direct H6 coefficient file (or GAUDIUM_H6)")
    ap.add_argument("--cache-dir", help="optional scratch directory for Direct edited weight views")
    ap.add_argument("--gaudium", default="gaudium", help="the engine binary (default: gaudium on PATH)")
    ap.add_argument("--config", default=os.path.join(HERE, "gate.json"))
    ap.add_argument("--ties", default=os.path.join(HERE, "known_ties.json"))
    ap.add_argument("--full", action="store_true", help="every row, not only the quick ones")
    ap.add_argument("--only", action="append", default=[], help="run the rows whose name starts with this (repeatable)")
    ap.add_argument("--out", help="output directory (default: gate-out/<UTC time>)")
    ap.add_argument("--write-golden", action="store_true", help="write the golden streams of the selected rows from runs identical to K=0")
    ap.add_argument("--build-cache", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    ap.add_argument("--list", action="store_true", help="list the rows and exit")
    ap.add_argument("--timeout", type=float, default=1800, help="seconds per engine process (default 1800)")
    ap.add_argument("--port", type=int, default=0, help="port of a lanes row's server (default: a free one)")
    a = ap.parse_args(argv)
    if a.build_cache:
        ap.error("--build-cache has been retired: Direct engines compile no Synapse recipes. "
                 "Use --dry-run to inspect commands or run the gate directly with --h6 <file> / GAUDIUM_H6")
    a.extra = extra
    with open(a.config, encoding="utf-8") as f:
        cfg = json.load(f)
    with open(a.ties, encoding="utf-8") as f:
        ties = json.load(f)["ties"]
    rows = [r for r in cfg["rows"] if (a.full or r.get("quick") or a.only) and (not a.only or any(r["name"].startswith(o) for o in a.only))]
    if a.list:
        for r in cfg["rows"]:
            tag = f"  [DEFERRED: {r['deferred']}]" if r.get("deferred") else ""
            print(f"{'quick' if r.get('quick') else 'full ':5s} {r['kind']:8s} {r['name']}{tag}")
        return 0
    if not rows:
        ap.error("no row selected")
    if all(r.get("deferred") for r in rows):
        details = "; ".join(f"{r['name']}: {r['deferred']}" for r in rows)
        ap.error(f"every selected gate row is deferred on Direct: {details}")
    if not a.models or not a.kernels:
        ap.error("--models and --kernels are needed")
    a.models = os.path.abspath(a.models)
    a.out = a.out or os.path.join("gate-out", datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    os.makedirs(a.out, exist_ok=True)
    gate = Gate(a, cfg, ties)
    print(f"gate: {len(rows)} row(s), {'full' if a.full else 'quick'}; engine {engine_version(a.gaudium)}; out {a.out}")
    results, t_all = [], time.monotonic()
    for row in rows:
        print(f"\n== {row['name']} ({row['kind']})", flush=True)
        t0 = time.monotonic()
        if row.get("deferred"):
            res = {"status": "deferred", "failures": [], "notes": [f"deferred: {row['deferred']}"]}
        else:
            rdir = os.path.join(a.out, row["name"].replace("/", "__"))
            os.makedirs(rdir, exist_ok=True)
            missing = [p for p in sub_models(row.get("requires", []), a.models) if not os.path.exists(p)]
            if missing:
                res = {"status": "skip", "failures": [], "notes": [f"not on this host: {', '.join(os.path.basename(m) for m in missing)}"]}
            else:
                res = getattr(gate, row["kind"])(row, rdir)
        res.update({"row": row["name"], "seconds": round(time.monotonic() - t0, 1)})
        results.append(res)
        for n in res.get("notes", []):
            print("  note: " + n)
        for f in res["failures"]:
            print("  FAIL: " + f)
        print(f"  -> {res['status'].upper()} ({res['seconds']:.0f} s)", flush=True)
    for key, g in gate.golden_changed.items():
        save_golden(key, g)
        print(f"gate: wrote {os.path.relpath(golden_path(key), ROOT)}")
    report = {"engine": engine_version(a.gaudium), "full": a.full, "rows": results, "seconds": round(time.monotonic() - t_all, 1)}
    with open(os.path.join(a.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    failed = [r["row"] for r in results if r["status"] == "fail"]
    print(f"\ngate: {len(results) - len(failed)} of {len(results)} rows passed or skipped in {report['seconds']:.0f} s"
          + (f"; FAILED: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


def cancel_on_sigterm(*_):
    """SIGTERM to the gate cancels it like Ctrl-C, so a running engine is drained before the gate exits."""
    raise KeyboardInterrupt("SIGTERM")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, cancel_on_sigterm)
    sys.exit(main())
