#!/usr/bin/env python3
"""Card-free tests of the quality suite: a fake engine stands in for gaudium (tokenizer included).

    python3 -m unittest discover -s tools/quality -p 'test_*.py'
"""

import io
import json
import os
import shutil
import stat
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout, redirect_stderr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quality  # noqa: E402

# --tokenize: one id per character (digits keep their value + 100). --generate: the gen run answers every needle with the
# passkey of its prompt (FAKE_MISS=1: the needles are missed), the forced runs report NLL / PPL / disagreement; the fp8
# variant (its args name fp8) is a bit worse.
FAKE = r'''#!/usr/bin/env python3
import os, re, sys
a = sys.argv[1:]
if a[:1] == ["--tokenize"]:
    t = a[2]
    ids = [100 + int(c) if c.isdigit() else ord(c) % 97 for c in t]
    print("vocab=1000 tokens=%d" % len(ids)); print("ids=[" + ", ".join(map(str, ids)) + "]"); sys.exit(0)
if os.environ.get("FAKE_HANG"):
    import signal, time
    marker = os.environ["FAKE_HANG"]
    def term(*_):
        open(marker, "w").write("SIGTERM")
        if not os.environ.get("FAKE_HANG_HARD"):
            sys.exit(0)
    signal.signal(signal.SIGTERM, term)
    open(marker + ".started", "w").write("")
    for _ in range(80):
        time.sleep(0.05)
    sys.exit(0)
fp8 = "fp8" in a
def val(f):
    return a[a.index(f) + 1] if f in a else None
if "--force-tokens-file" in a:
    if "--build-cache" in a and os.environ.get("FAKE_BC_FAIL"):
        sys.exit(2)
    n = len([x for x in open(val("--force-tokens-file")).read().replace(",", " ").split() if x])
    if os.environ.get("FAKE_SHORT"):
        n -= 1   # a run that stopped early (a timeout drained by SIGTERM) reports what it scored
    nll = 1.20 if not fp8 else 1.21
    dis = 0 if not fp8 else max(1, n // 20)
    print("[gaudium] teacher-forced %d positions: %d disagree with greedy K=0" % (n, dis), file=sys.stderr)
    print("[gaudium] teacher-forced NLL: %.6f | PPL: %.6f (%d tokens, top-1 agree: %.2f%%)" % (nll, 2.718281828 ** nll, n, 60.0), file=sys.stderr)
    sys.exit(0)
files = [val("--prompt-file")] + [a[i + 1] for i, x in enumerate(a) if x == "--also-prompt-file"]
for f in files:
    text = open(f).read()
    m = re.search(r"the passkey is (\d+)", text)
    toks = list(range(5, 45)) if not m or os.environ.get("FAKE_MISS") else [220] + [100 + int(c) for c in m.group(1)]
    print("TOKENS: [" + ", ".join(map(str, toks)) + "]", file=sys.stderr)
    print("[gaudium] prefill: 10 tok in 1.0 ms (10000.0 tok/s) | decode: 2 tok in 2.0 ms (1000.00 tok/s, 1.00 ms/step) | eos=true", file=sys.stderr)
sys.exit(0)
'''


def interrupt_when_started(started_file, limit_s=60):
    """Ctrl-C (SIGINT to this process) once the fake engine has started, so the cancellation lands while it runs."""
    import signal
    t_end = time.monotonic() + limit_s
    while not os.path.exists(started_file) and time.monotonic() < t_end:
        time.sleep(0.02)
    os.kill(os.getpid(), signal.SIGINT)


def load_json(path):
    with open(path) as f:
        return json.load(f)


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.eng = os.path.join(self.tmp, "gaudium")
        with open(self.eng, "w") as f:
            f.write(FAKE)
        os.chmod(self.eng, os.stat(self.eng).st_mode | stat.S_IEXEC)
        os.environ.pop("FAKE_MISS", None)

    def tearDown(self):
        for k in ("FAKE_MISS", "FAKE_HANG", "FAKE_HANG_HARD", "FAKE_SHORT", "FAKE_BC_FAIL"):
            os.environ.pop(k, None)
        shutil.rmtree(self.tmp)

    def run_suite(self, *extra):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            rc = quality.main(["--models", self.tmp, "--kernels", self.tmp, "--gaudium", self.eng, "--out",
                               os.path.join(self.tmp, "out"), "--ppl-tokens", "64", *extra])
        return rc, out.getvalue()

    def test_variants_are_scored_against_the_reference(self):
        rc, out = self.run_suite()
        self.assertEqual(rc, 0, out)
        with open(os.path.join(self.tmp, "out", "score.json")) as f:
            s = json.load(f)
        ref, fp8 = s["rows"]
        self.assertEqual((ref["variant"], fp8["variant"]), ("bf16", "fp8"))
        self.assertEqual(ref["agreement"], 1.0)
        self.assertEqual(ref["needles"], "6/6")
        self.assertAlmostEqual(fp8["nll delta"], 0.01, places=6)
        self.assertAlmostEqual(fp8["ppl ratio prose.txt+code.rs"], 2.718281828 ** 0.01, places=4)
        self.assertGreater(fp8["agreement"], 0.9)
        self.assertIn("| bf16 |", out)

    def test_bars_fail_a_variant(self):
        os.environ["FAKE_MISS"] = "1"
        rc, out = self.run_suite()
        self.assertEqual(rc, 1)
        self.assertIn("needles missed: 8000@10%", out)
        os.environ.pop("FAKE_MISS")
        cfg = load_json(os.path.join(quality.HERE, "variants.json"))
        cfg["bars"]["ppl_ratio_max"] = 1.001
        path = os.path.join(self.tmp, "v.json")
        with open(path, "w") as f:
            json.dump(cfg, f)
        rc, out = self.run_suite("--config", path)
        self.assertEqual(rc, 1)
        self.assertIn("perplexity of prose.txt+code.rs is", out)

    def test_a_timeout_stops_the_engine_with_sigterm_never_sigkill(self):
        os.environ["FAKE_HANG"] = marker = os.path.join(self.tmp, "term")
        rc, out = self.run_suite("--variants", "bf16", "--timeout", "1")
        self.assertEqual(rc, 1, out)
        self.assertIn("exit timeout", out)
        with open(marker) as f:
            self.assertEqual(f.read(), "SIGTERM")
        # an engine that does not exit after SIGTERM is left running and the suite stops
        os.remove(marker)
        os.environ["FAKE_HANG_HARD"] = "1"
        orig, quality.STOP_WAIT_S = quality.STOP_WAIT_S, 1
        try:
            with self.assertRaises(SystemExit) as cm:
                self.run_suite("--variants", "bf16", "--timeout", "1")
        finally:
            quality.STOP_WAIT_S = orig
        self.assertIn("did not exit 1 s after SIGTERM", str(cm.exception))
        self.assertTrue(os.path.exists(marker))

    def test_a_cancelled_suite_drains_its_engine_first(self):
        import signal
        import threading
        os.environ["FAKE_HANG"] = marker = os.path.join(self.tmp, "term")
        threading.Thread(target=interrupt_when_started, args=(marker + ".started",), daemon=True).start()
        with self.assertRaises(KeyboardInterrupt):
            self.run_suite("--variants", "bf16")
        with open(marker) as f:
            self.assertEqual(f.read(), "SIGTERM")
        # a SIGTERM to the suite is the same cancellation
        with self.assertRaises(KeyboardInterrupt):
            quality.cancel_on_sigterm(signal.SIGTERM, None)

    def test_a_partial_or_failed_scoring_run_is_never_scored(self):
        os.environ["FAKE_SHORT"] = "1"
        rc, out = self.run_suite("--variants", "bf16")
        self.assertEqual(rc, 1, out)
        self.assertIn("tokens scored", out)
        self.assertIn("positions forced", out)
        score = load_json(os.path.join(self.tmp, "out", "score.json"))
        self.assertEqual(score["raw"][0]["ppl"], [])
        self.assertNotIn("agree", score["raw"][0])
        del os.environ["FAKE_SHORT"]
        # a scoring process that fails to compile its recipes fails --build-cache
        os.environ["FAKE_BC_FAIL"] = "1"
        rc, out = self.run_suite("--variants", "bf16", "--build-cache")
        self.assertEqual(rc, 1, out)

    def test_needles_are_deterministic_and_hold_one_passkey(self):
        a = quality.needle_text(5000, 0.5, 42424, seed=7)
        self.assertEqual(a, quality.needle_text(5000, 0.5, 42424, seed=7))
        self.assertEqual(a.count("passkey is 42424"), 2)
        self.assertGreater(len(a), 5000)
        self.assertLess(a.index("passkey"), len(a) * 0.6)
        self.assertTrue(quality.contains([1, 2, 3, 4], [2, 3]))
        self.assertFalse(quality.contains([1, 2, 3, 4], [3, 2]))
        self.assertFalse(quality.contains([1], []))

    def test_shipped_files(self):
        cfg = load_json(os.path.join(quality.HERE, "variants.json"))
        for t in cfg["texts"]:
            self.assertTrue(os.path.getsize(os.path.join(quality.DATA, t)) > 1000, t)
        self.assertFalse(cfg["variants"][0].get("full"), "the reference runs in every mode")
        for v in cfg["variants"]:
            self.assertFalse(any(x.startswith("/") for x in v["args"]), "no site paths: use {models}")


if __name__ == "__main__":
    unittest.main()
