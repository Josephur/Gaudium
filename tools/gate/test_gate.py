#!/usr/bin/env python3
"""Card-free tests of the regression gate: a fake engine stands in for gaudium.

    python3 -m unittest discover -s tools/gate -p 'test_*.py'
"""

import io
import json
import os
import shutil
import stat
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate  # noqa: E402

# A fake `gaudium --generate`: one report per (prompt file, --sampling) in the engine's order, tokens derived from the
# prompt text and the sampling. FAKE_MODE: identical (default), diverge (fork at index 2 with a trace), drift (K=0 changes),
# short (one report missing), crash (exit 3).
FAKE = r'''#!/usr/bin/env python3
import hashlib, os, sys
a = sys.argv[1:]
if a[:1] == ["--version"]:
    print("gaudium 0.0.0-fake"); sys.exit(0)
mode = os.environ.get("FAKE_MODE", "identical")
if mode in ("hang", "hang_hard"):
    import signal, time
    marker = os.environ["FAKE_MARKER"]
    def term(*_):
        open(marker, "w").write("SIGTERM")
        if mode == "hang":
            sys.exit(0)
    signal.signal(signal.SIGTERM, term)
    open(marker + ".started", "w").write("")
    for _ in range(80):
        time.sleep(0.05)
    sys.exit(0)
files = [a[i + 1] for i, x in enumerate(a) if x in ("--prompt-file", "--also-prompt-file")]
samps = [a[i + 1] for i, x in enumerate(a) if x == "--sampling"] or ["0"]
runs = [(f, s) for f in files for s in samps]
if mode == "short":
    runs = runs[:-1]
for f, s in runs:
    h = hashlib.sha256((open(f).read() + "|" + s + ("drift" if mode == "drift" else "")).encode()).digest()
    toks = [b for b in h[:8]]
    out = list(toks)
    if mode == "zeros":
        toks = out = [0] * 20
    first = (f, s) == runs[0]
    if mode == "diverge" or (mode == "diverge_first" and first):
        out[2] += 1
    print("[gaudium] K=0 reference: 0 | prefill 1.0 ms | decode: 7 tok in 7.0 ms (1000.00 tok/s, 1.00 ms/step)", file=sys.stderr)
    print("TOKENS: [" + ", ".join(map(str, out)) + "]", file=sys.stderr)
    print("[gaudium] prefill: 20 tok in 5.0 ms (4000.0 tok/s) | decode: 7 tok in 7.0 ms (1000.00 tok/s, 1.00 ms/step) | eos=false", file=sys.stderr)
    print("[gaudium] method: dspine K=15 BF16 greedy | launches: 3 | tokens/launch: 2.333 | ms/launch: 2.33", file=sys.stderr)
    if "--sample-check" in a and s != "0":
        print("[gaudium] sample-check: 12 rows sampled again on the host, %d mismatches" % (1 if mode == "badcheck" else 0), file=sys.stderr)
    if mode == "diverge" or (mode == "diverge_first" and first):
        print("[gaudium] IDENTITY vs K=0 (greedy): FIRST DIVERGENCE at generated index 2: K=0 %d vs speculative %d (of 8 / 8 tokens)" % (toks[2], out[2]), file=sys.stderr)
        print("[gaudium] FORK TRACE at generated index 2: K=0 token %d logit 9.0000 vs the run's token %d logit 9.0000 (margin 0.0000 BF16 logits)" % (toks[2], out[2]), file=sys.stderr)
    else:
        print("[gaudium] IDENTITY vs K=0 (greedy): identical, 8 tokens", file=sys.stderr)
sys.exit(3 if mode == "crash" else 0)
'''

CFG = {
    "args": ["--chat", "--max-new", "8", "--dump-tokens", "--compare-k0"],
    "samplings": ["0", "0.7:20:0.95:0:7"],
    "prompts": [{"name": "a", "prompt": "first"}, {"name": "b", "prompt": "second"}],
    "rows": [
        {"name": "m/ds", "quick": True, "kind": "generate", "model": "M", "golden": "m-bf16", "args": ["--spec", "dspine"]},
        {"name": "m/check", "kind": "generate", "model": "M", "golden": "m-bf16", "prompts": ["a"], "samplings": ["0.7:20:0.95:0:7"],
         "args": ["--spec", "dspine", "--sample-check"]},
        {"name": "m/needs", "kind": "generate", "model": "M", "golden": "m-bf16", "requires": ["{models}/absent"], "args": []},
    ],
}


def load_json(path):
    with open(path) as f:
        return json.load(f)


class GateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.eng = os.path.join(self.tmp, "gaudium")
        with open(self.eng, "w") as f:
            f.write(FAKE)
        os.chmod(self.eng, os.stat(self.eng).st_mode | stat.S_IEXEC)
        self.cfg = os.path.join(self.tmp, "gate.json")
        with open(self.cfg, "w") as f:
            json.dump(CFG, f)
        self.ties = os.path.join(self.tmp, "ties.json")
        self.set_ties([])
        self.golden_dir = os.path.join(self.tmp, "golden")
        os.makedirs(self.golden_dir)
        self._orig = gate.HERE
        gate.HERE = self.tmp                                         # golden files go to the scratch directory
        os.environ.pop("FAKE_MODE", None)

    def tearDown(self):
        gate.HERE = self._orig
        os.environ.pop("FAKE_MODE", None)
        shutil.rmtree(self.tmp)

    def set_ties(self, ties):
        with open(self.ties, "w") as f:
            json.dump({"ties": ties}, f)

    def run_gate(self, *extra, mode=None):
        if mode:
            os.environ["FAKE_MODE"] = mode
        else:
            os.environ.pop("FAKE_MODE", None)
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            rc = gate.main(["--models", self.tmp, "--kernels", self.tmp, "--gaudium", self.eng, "--config", self.cfg,
                            "--ties", self.ties, "--out", os.path.join(self.tmp, "out"), *extra])
        return rc, out.getvalue()

    def test_golden_written_then_checked(self):
        rc, out = self.run_gate()
        self.assertEqual(rc, 1, out)
        self.assertIn("no golden stream", out)
        rc, out = self.run_gate("--write-golden")
        self.assertEqual(rc, 0, out)
        with open(os.path.join(self.golden_dir, "m-bf16.json")) as f:
            g = json.load(f)
        self.assertEqual(sorted(g["streams"]), ["a|0", "a|0.7:20:0.95:0:7", "b|0", "b|0.7:20:0.95:0:7"])
        self.assertEqual(g["engine"], "gaudium 0.0.0-fake")
        rc, out = self.run_gate()
        self.assertEqual(rc, 0, out)
        self.assertIn("1 of 1 rows passed", out)
        report = load_json((os.path.join(self.tmp, "out", "report.json")))
        self.assertEqual(report["rows"][0]["status"], "pass")
        self.assertEqual(len(report["rows"][0]["runs"]), 4)
        # the engine's method line has spaces in it (method, K, precision, sampling)
        self.assertEqual(report["rows"][0]["runs"][0]["method"], "dspine K=15 BF16 greedy")
        self.assertEqual(report["rows"][0]["runs"][0]["tok_per_launch"], 2.333)

    def test_a_changed_k0_stream_fails_and_names_the_index(self):
        self.run_gate("--write-golden")
        rc, out = self.run_gate(mode="drift")
        self.assertEqual(rc, 1)
        self.assertIn("the K=0 stream changed: differs from the golden stream at index", out)

    def test_a_fork_fails_unless_it_is_a_listed_traced_tie(self):
        self.run_gate("--write-golden")
        rc, out = self.run_gate(mode="diverge")
        self.assertEqual(rc, 1)
        self.assertIn("not identical to K=0", out)
        self.assertIn("fork trace: K=0 token", out)
        self.assertNotIn("golden stream at index", out, "a fork is reported once, not again as a golden change")
        self.set_ties([{"row": "m/ds", "prompt": p, "sampling": s, "index": 2, "note": "test"}
                       for p in "ab" for s in CFG["samplings"]])
        rc, out = self.run_gate(mode="diverge")
        self.assertEqual(rc, 0, out)
        self.assertIn("known tie at index 2", out)
        # a tie at another index does not cover it
        self.set_ties([{"row": "m/ds", "prompt": "a", "sampling": "0", "index": 3}])
        rc, _ = self.run_gate(mode="diverge")
        self.assertEqual(rc, 1)
        # a diverged run is never written as golden
        rc, out = self.run_gate("--write-golden", mode="diverge")
        self.assertEqual(rc, 1)
        self.assertIn("not written to the golden file", out)

    def test_missing_reports_and_a_crash_fail(self):
        self.run_gate("--write-golden")
        rc, out = self.run_gate(mode="short")
        self.assertEqual(rc, 1)
        self.assertIn("3 reports in the log for 4 runs", out)
        rc, out = self.run_gate(mode="crash")
        self.assertEqual(rc, 1)
        self.assertIn("exited with status 3", out)

    def test_full_rows_sample_check_and_skips(self):
        self.run_gate("--write-golden")
        rc, out = self.run_gate("--full")
        self.assertEqual(rc, 0, out)
        self.assertIn("not on this host: absent", out)
        self.assertIn("-> SKIP", out)
        rc, out = self.run_gate("--only", "m/check", mode="badcheck")
        self.assertEqual(rc, 1)
        self.assertIn("sample-check: 12 rows sampled again on the host, 1 mismatches", out)

    def test_rows_sharing_a_golden_key_check_each_other_while_writing(self):
        cfg = json.loads(json.dumps(CFG))
        cfg["rows"].append({"name": "m/other", "quick": True, "kind": "generate", "model": "M", "golden": "m-bf16", "args": ["--x"]})
        with open(self.cfg, "w") as f:
            json.dump(cfg, f)
        rc, out = self.run_gate("--write-golden")
        self.assertEqual(rc, 0, out)
        # the second row's K=0 differs from the first one's (FAKE_MODE drift applies to both here, so fake it per row)
        cfg["rows"][-1]["args"] = ["--x", "--drift-me"]
        with open(self.cfg, "w") as f:
            json.dump(cfg, f)
        with open(self.eng) as f:
            src = f.read()
        with open(self.eng, "w") as f:
            f.write(src.replace('("drift" if mode == "drift" else "")', '("drift" if mode == "drift" or "--drift-me" in a else "")'))
        rc, out = self.run_gate("--write-golden")
        self.assertEqual(rc, 1, out)
        self.assertIn("K=0 is not the same in both processes", out)

    def test_a_broken_k0_fails_even_when_identical_and_one_bad_run_blocks_the_rows_goldens(self):
        rc, out = self.run_gate("--write-golden", mode="zeros")
        self.assertEqual(rc, 1)
        self.assertIn("is one token (0) repeated 20 times", out)
        self.assertIn("no golden stream of this row was written", out)
        self.assertFalse(os.path.exists(os.path.join(self.golden_dir, "m-bf16.json")))
        rc, out = self.run_gate("--write-golden", mode="diverge_first")
        self.assertEqual(rc, 1)
        self.assertIn("3 held back", out)
        self.assertFalse(os.path.exists(os.path.join(self.golden_dir, "m-bf16.json")))

    def test_a_timeout_stops_the_engine_with_sigterm_never_sigkill(self):
        os.environ["FAKE_MARKER"] = marker = os.path.join(self.tmp, "term")
        try:
            rc, out = self.run_gate("--timeout", "1", mode="hang")
            self.assertEqual(rc, 1, out)
            self.assertIn("exited with status timeout", out)
            with open(marker) as f:
                self.assertEqual(f.read(), "SIGTERM")
            # an engine that does not exit after SIGTERM is left running and the gate stops: nothing else starts
            os.remove(marker)
            orig, gate.STOP_WAIT_S = gate.STOP_WAIT_S, 1
            try:
                with self.assertRaises(SystemExit) as cm:
                    self.run_gate("--timeout", "1", mode="hang_hard")
            finally:
                gate.STOP_WAIT_S = orig
            self.assertIn("did not exit 1 s after SIGTERM", str(cm.exception))
            self.assertTrue(os.path.exists(marker))
        finally:
            os.environ.pop("FAKE_MARKER", None)

    def test_a_cancelled_gate_drains_its_engine_first(self):
        import signal
        import threading
        import time
        os.environ["FAKE_MARKER"] = marker = os.path.join(self.tmp, "term")
        try:
            def interrupt_when_started():   # Ctrl-C once the fake engine runs, so the cancellation lands while it runs
                t_end = time.monotonic() + 60
                while not os.path.exists(marker + ".started") and time.monotonic() < t_end:
                    time.sleep(0.02)
                os.kill(os.getpid(), signal.SIGINT)
            threading.Thread(target=interrupt_when_started, daemon=True).start()
            with self.assertRaises(KeyboardInterrupt):
                self.run_gate(mode="hang")
            with open(marker) as f:
                self.assertEqual(f.read(), "SIGTERM")
            with self.assertRaises(KeyboardInterrupt):
                gate.cancel_on_sigterm(signal.SIGTERM, None)
        finally:
            os.environ.pop("FAKE_MARKER", None)

    def test_options_after_the_separator_reach_the_lanes_server(self):
        cfg = dict(CFG, rows=[{"name": "lanes/m", "kind": "lanes", "model": "M", "serve_args": ["--parallel", "2"]}])
        with open(self.cfg, "w") as f:
            json.dump(cfg, f)
        rc, out = self.run_gate("--dry-run", "--full", "--", "--no-cache")
        self.assertEqual(rc, 0, out)
        serve = [line for line in out.splitlines() if "--serve" in line]
        self.assertEqual(len(serve), 1, out)
        self.assertIn("--parallel 2 --no-cache --host 127.0.0.1", serve[0])

    def test_dry_run_runs_nothing(self):
        rc, out = self.run_gate("--dry-run", "--full")
        self.assertEqual(rc, 0)
        self.assertIn("--compare-k0", out)
        self.assertFalse(os.listdir(self.golden_dir))

    def test_build_cache_is_retired_and_never_runs_rows(self):
        with self.assertRaises(SystemExit) as cm:
            self.run_gate("--build-cache")
        self.assertEqual(cm.exception.code, 2)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "out")))

    def test_h6_reaches_generate_vision_and_lanes_and_recipe_cache_env_is_ignored(self):
        cfg = dict(CFG, rows=[
            CFG["rows"][0],
            {"name": "vision/m", "quick": True, "kind": "vision", "only": ["m/ds"]},
            {"name": "lanes/m", "quick": True, "kind": "lanes", "model": "M", "serve_args": ["--parallel", "2"]},
        ])
        with open(self.cfg, "w") as f:
            json.dump(cfg, f)
        prev = os.environ.get("GAUDIUM_RECIPE_CACHE")
        os.environ["GAUDIUM_RECIPE_CACHE"] = "/legacy/recipe-cache"
        try:
            rc, out = self.run_gate("--dry-run", "--h6", "/h6/coeffs.bin")
        finally:
            if prev is None:
                os.environ.pop("GAUDIUM_RECIPE_CACHE", None)
            else:
                os.environ["GAUDIUM_RECIPE_CACHE"] = prev
        self.assertEqual(rc, 0, out)
        cmds = [line for line in out.splitlines() if line.startswith("  $ ")]
        self.assertEqual(len(cmds), 3, out)
        for line in cmds:
            self.assertIn("--h6 /h6/coeffs.bin", line)
            self.assertNotIn("--cache-dir", line)

    def test_deferred_row_is_reported_in_full_and_refused_alone_without_creating_out(self):
        cfg = dict(CFG, rows=[
            CFG["rows"][0],
            dict(CFG["rows"][0], name="m/mtp-chain", quick=False, args=["--spec", "mtp"], deferred="Direct checkpoint MTP for Qwen is pending (#784)"),
        ])
        with open(self.cfg, "w") as f:
            json.dump(cfg, f)
        rc, out = self.run_gate("--dry-run", "--full")
        self.assertEqual(rc, 0, out)
        self.assertIn("-> DEFERRED", out)
        self.assertIn("#784", out)
        self.assertNotIn("--spec mtp", out)
        # Selecting only the deferred row fails cleanly before creating --out.
        out_only = os.path.join(self.tmp, "deferred-only-out")
        buf = io.StringIO()
        with self.assertRaises(SystemExit) as cm, redirect_stdout(buf), redirect_stderr(buf):
            gate.main([
                "--config", self.cfg, "--ties", self.ties, "--models", self.tmp,
                "--kernels", self.tmp, "--gaudium", self.eng, "--out", out_only,
                "--only", "m/mtp-chain",
            ])
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("#784", buf.getvalue())
        self.assertFalse(os.path.exists(out_only))


class ShippedConfig(unittest.TestCase):
    def test_the_tracked_files_are_consistent(self):
        here = os.path.dirname(os.path.abspath(__file__))
        # the standing gate, and the sweep of the opt-in FP8 readout matrix in the same format
        for name in ("gate.json", "lm_head_fp8.json"):
            cfg = load_json((os.path.join(here, name)))
            names = {p["name"] for p in cfg["prompts"]}
            rows = cfg["rows"]
            self.assertEqual(len({r["name"] for r in rows}), len(rows), "row names are unique")
            self.assertTrue(any(r.get("quick") for r in rows))
            for r in rows:
                self.assertIn(r["kind"], ("generate", "vision", "lanes"))
                if r["kind"] == "lanes":
                    args = r["serve_args"]
                    slots = int(args[args.index("--parallel") + 1])
                    total = int(args[args.index("--max-ctx") + 1])
                    # The server splits one budget across all slots, in whole KV chunks.
                    self.assertGreaterEqual(slots, 2, r["name"])
                    self.assertGreaterEqual(total, slots * 4096, r["name"])
                if r["kind"] == "generate":
                    self.assertTrue(set(r.get("prompts", names)) <= names, r["name"])
                    self.assertIn("golden", r)
                    for a in r["args"]:
                        self.assertFalse(a.startswith("/"), f"{r['name']}: a site path in a tracked row ({a}); use {{models}}")
                    if "--spec" in r["args"] and r["args"][r["args"].index("--spec") + 1] == "mtp":
                        self.assertTrue(r.get("deferred"), f"{name} {r['name']}: Qwen MTP row must be marked deferred (#784)")
                        self.assertIn("#784", r["deferred"])
            self.assertIn("--compare-k0", cfg["args"])
            self.assertIn("--dump-tokens", cfg["args"])
        sweep = load_json((os.path.join(here, "lm_head_fp8.json")))
        self.assertEqual(sweep["prompts"], load_json((os.path.join(here, "gate.json")))["prompts"], "the sweep runs the gate's prompts")
        for r in sweep["rows"]:
            self.assertIn("--lm-head", r.get("args", []) + r.get("serve_args", []), r["name"])
            self.assertIn("lm8", r.get("golden", "lm8"), f"{r['name']}: an FP8 readout stream under a BF16 readout's golden key")
        ties = load_json((os.path.join(here, "known_ties.json")))["ties"]
        for t in ties:
            self.assertTrue({"row", "prompt", "sampling", "index", "note"} <= set(t), t)
        for f in os.listdir(os.path.join(here, "golden")):
            if f.endswith(".json"):
                g = load_json((os.path.join(here, "golden", f)))
                self.assertIn("streams", g)


if __name__ == "__main__":
    unittest.main()
