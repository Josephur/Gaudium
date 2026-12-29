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
if a[:1] == ["--apply-template"]:
    import json
    r = json.load(sys.stdin)
    assert r["chat_template_kwargs"] == {"enable_thinking": False, "current_date": "2026-12-24"}
    print("U:" + r["messages"][0]["content"] + "\nA:"); sys.exit(0)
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
def forced(n, alone=False):
    nll = 1.20 if not fp8 else 1.21
    dis = 0 if not fp8 else max(1, n // 20)
    if fp8 and os.environ.get("FAKE_LOSES") == val("--max-ctx"):
        dis = n // 5   # wrong after a prompt of this context only
    print("[gaudium] teacher-forced %d positions: %d disagree with greedy K=0" % (n, dis), file=sys.stderr)
    print("[gaudium] teacher-forced NLL: %.6f | PPL: %.6f (%d tokens, top-1 agree: %.2f%%)" % (nll, 2.718281828 ** nll, n, 60.0), file=sys.stderr)
    for i in range(dis) if alone else ():
        print("FORK @%d: engine 999 (logit 2.0) vs forced 1 (logit 1.0) gap 1.0" % (n - 1 - i), file=sys.stderr)
    for i in () if alone else range(dis if fp8 else 2):
        print("FORK @%d: engine %d (logit 2.0) vs forced 5 (logit 1.0) gap 1.0" % (i, 7 + (fp8 and i == 1)), file=sys.stderr)
def ids_in(f):
    return len([x for x in open(f).read().replace(",", " ").split() if x])
several = [a[i + 1] for i, x in enumerate(a) if x == "--force-tokens-file"]
if "--score-rows" in a:
    import numpy as np
    ids = [int(x) for f in several for x in open(f).read().replace(",", " ").split()]
    assert len(several) == 1 + a.count("--also-prompt-ids-file") and not os.path.exists(val("--score-rows"))
    x = np.random.default_rng(1).normal(0, 1, (len(ids), 1000)).astype(np.float32)
    # a prompt that starts with neither the template (U) nor the begin token (^) is read badly
    starts = [open(f).read().split(",")[0] for f in [val("--prompt-ids-file")] + [a[i + 1] for i, y in enumerate(a) if y == "--also-prompt-ids-file"]]
    assert len(set(starts)) == 1 or starts[0] not in ("85", "94")
    x[np.arange(len(ids)), ids] += 12 if starts[0] in ("85", "94") else 3
    if fp8:   # the forced tokens lose some of their lead, by turns or (FAKE_LOSES) all of them
        x[np.arange(len(ids)), ids] -= 3 if os.environ.get("FAKE_LOSES") else np.where(np.arange(len(ids)) % 2, 0.5, -0.5)
    (x.view(np.uint32) >> 16).astype("<u2")[: len(ids) - bool(os.environ.get("FAKE_SHORT"))].tofile(val("--score-rows"))
    sys.exit(0)
if len(several) == 1:
    n = ids_in(several[0])
    if os.environ.get("FAKE_SHORT"):
        n -= 1   # a run that stopped early (a timeout drained by SIGTERM) reports what it scored
    forced(n, alone=True)
    sys.exit(0)
files = [val("--prompt-file")] + [a[i + 1] for i, x in enumerate(a) if x == "--also-prompt-file"]
if "--max-ctx" in a and re.search("labelled passkeys", open(files[0]).read()):
    text = open(files[0]).read()
    keys = re.findall(r"the passkey labelled (\w+) is (\d+)", text)
    if os.environ.get("FAKE_MISS"):
        keys[2] = (keys[2][0], "7")
    print("Looking: " + ", ".join(k for _, k in keys) + ("" if os.environ.get("FAKE_CUT") else "</think>" + "\n".join(f"**{l}**: {k}" for l, k in keys)))
    print("[gaudium] HBM plan by part: 43.59 GiB in 5 buffers", file=sys.stderr)
    print("[gaudium] prefill: %d tok in 2000.0 ms (500.0 tok/s) | decode: 99 tok in 2.0 ms (50.00 tok/s, 20.00 ms/step) | eos=%s"
          % (len(text), "false" if os.environ.get("FAKE_CUT") else "true"), file=sys.stderr)
    sys.exit(0)
files[1:1] = [a[i + 1] for i, x in enumerate(a) if x == "--also-prompt-ids-file"]     # the engine's order
if several:
    assert len(several) == len(files), (several, files)
    assert all((".ids" in s) <= (".ids" in f or f.endswith("agree.txt")) for s, f in zip(several, files)), (several, files)
for i, f in enumerate(files):
    text = open(f).read()
    m = re.search(r"the passkey is (\d+)", text)
    toks = list(range(5, 45)) if not m or os.environ.get("FAKE_MISS") else [220] + [100 + int(c) for c in m.group(1)]
    print("TOKENS: [" + ", ".join(map(str, toks)) + "]", file=sys.stderr)
    print("[gaudium] prefill: 10 tok in 1.0 ms (10000.0 tok/s) | decode: 2 tok in 2.0 ms (1000.00 tok/s, 1.00 ms/step) | eos=true", file=sys.stderr)
    if several and several[i] != "-":
        forced((40 if several[i] == "@0" else ids_in(several[i])) - bool(os.environ.get("FAKE_SHORT")))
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


class FakeEngine(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.eng = os.path.join(self.tmp, "gaudium")
        with open(self.eng, "w") as f:
            f.write(FAKE)
        os.chmod(self.eng, os.stat(self.eng).st_mode | stat.S_IEXEC)
        os.environ.pop("FAKE_MISS", None)

    def tearDown(self):
        for k in ("FAKE_MISS", "FAKE_CUT", "FAKE_HANG", "FAKE_HANG_HARD", "FAKE_SHORT", "FAKE_LOSES"):
            os.environ.pop(k, None)
        shutil.rmtree(self.tmp)

    def run_suite(self, *extra):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            rc = quality.main(["--models", self.tmp, "--kernels", self.tmp, "--gaudium", self.eng, "--out",
                               os.path.join(self.tmp, "out"), "--ppl-tokens", "64", *extra])
        return rc, out.getvalue()


class QualityTests(FakeEngine):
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

    def test_one_load_a_variant_scores_the_same(self):
        rc, out = self.run_suite()
        want = load_json(os.path.join(self.tmp, "out", "score.json"))["rows"]
        cfg = load_json(os.path.join(quality.HERE, "variants.json"))
        cfg["one_load"] = True
        path = os.path.join(self.tmp, "v.json")
        with open(path, "w") as f:
            json.dump(cfg, f)
        rc, out = self.run_suite("--config", path)
        self.assertEqual(rc, 0, out)
        self.assertEqual(load_json(os.path.join(self.tmp, "out", "score.json"))["rows"], want)
        self.assertEqual(out.count("  $ "), 2)
        os.environ["FAKE_SHORT"] = "1"
        rc, out = self.run_suite("--config", path)
        self.assertEqual(rc, 1, out)
        self.assertIn("tokens scored", out)

    def test_every_config_reads_and_the_shared_framed_texts_match_their_files(self):
        here = os.path.dirname(os.path.abspath(quality.__file__))
        shared = quality.read_config(os.path.join(here, "framed.json"))
        for f in sorted(n for n in os.listdir(here) if n.startswith("variants") and n.endswith(".json")):
            cfg = quality.read_config(os.path.join(here, f))
            if cfg.get("framed"):
                self.assertEqual([t["name"] for t in cfg["framed"]["texts"]], [t["name"] for t in shared["texts"]], f)
        for t in shared["texts"]:
            if not t["file"].startswith("{"):
                with open(os.path.join(here, "data", t["file"]), "rb") as h:
                    self.assertEqual(quality.hashlib.sha256(h.read()).hexdigest(), t["sha256"], t["name"])

    def test_framed_texts_are_pooled_and_known_ones_stand_beside_them(self):
        cfg = load_json(os.path.join(quality.HERE, "variants.json"))
        cfg["one_load"] = True
        ids = os.path.join(self.tmp, "known.ids")
        quality.write_ids(ids, list(range(40)))
        code = {"name": "code", "file": "code.rs", "ask": "Write it.", "tokens": 100}
        cfg["framed"] = {"texts": [code, {"name": "old", "prompt_ids": ids, "ids": ids, "tokens": 40, "known": True}],
                         "bars": {"ppl_ratio_max": 1.03, "agreement_min": 0.9}}
        path = os.path.join(self.tmp, "v.json")

        def run():
            with open(path, "w") as f:
                json.dump(cfg, f)
            return self.run_suite("--config", path)
        rc, out = run()
        self.assertEqual(rc, 0, out)
        row = load_json(os.path.join(self.tmp, "out", "score.json"))["rows"][1]
        self.assertAlmostEqual(row["framed ratio, pooled"], 2.718281828 ** 0.01, places=5)
        # the fake's fp8 differs from the forced tokens at five positions, and from the reference's choice at four
        self.assertEqual((row["same greedy token code"], row["same greedy token, pooled"]), (0.96, 0.96))
        self.assertIn("framed ratio old (known)", row)
        with open(os.path.join(self.tmp, "out", "inputs", "framed.code.prefix.ids")) as f:
            self.assertEqual(len(f.read().replace(",", " ").split()), len("U:Write it.\nA:"))
        cfg["framed"]["bars"] = {"ppl_ratio_max": 1.005, "agreement_min": 0.97}
        rc, out = run()
        self.assertEqual(rc, 1, out)
        self.assertIn("pooled perplexity of the framed texts", out)
        self.assertIn("greedy token on 0.960", out)
        for bad in ({**code, "sha256": "0"}, {**code, "tokens": 10**6}):
            cfg["framed"]["texts"] = [bad]
            with self.assertRaises(SystemExit):
                run()

    def test_a_text_starts_with_the_begin_token_its_tokenizer_has(self):
        def start(config):
            if config is not None:
                with open(os.path.join(self.tmp, "tokenizer_config.json"), "w") as f:
                    json.dump(config, f)
            return quality.text_start(self.eng, self.tmp)
        self.assertEqual(start(None), [])
        for none in ({}, {"bos_token": None}, {"bos_token": "B", "add_bos_token": False}):
            self.assertEqual(start(none), [], none)
        for one in ({"bos_token": "B"}, {"bos_token": {"content": "B"}, "add_bos_token": True}):
            self.assertEqual(start(one), [ord("B") % 97], one)
        with self.assertRaises(SystemExit):
            start({"bos_token": "BB"})

    def test_a_variant_can_run_its_own_build(self):
        other = os.path.join(self.tmp, "gaudium-branch")
        marker = os.path.join(self.tmp, "branch-ran")
        with open(other, "w") as f:
            f.write(FAKE.replace("a = sys.argv[1:]", "a = sys.argv[1:]\nopen(%r, 'a').write(' '.join(a) + '\\n')" % marker, 1))
        os.chmod(other, os.stat(other).st_mode | stat.S_IEXEC)
        cfg = load_json(os.path.join(quality.HERE, "variants.json"))
        cfg["variants"] = [{"name": "main", "args": []}, {"name": "branch", "args": [], "gaudium": other, "kernels": "/branch-kernels"}]
        path = os.path.join(self.tmp, "v.json")
        with open(path, "w") as f:
            json.dump(cfg, f)
        rc, out = self.run_suite("--config", path)
        self.assertEqual(rc, 0, out)
        with open(marker) as f:
            runs = [line.split() for line in f if "--kernels" in line]
        self.assertTrue(runs)
        self.assertEqual({r[r.index("--kernels") + 1] for r in runs}, {"/branch-kernels"})
        rows = load_json(os.path.join(self.tmp, "out", "score.json"))["rows"]
        self.assertEqual([r["variant"] for r in rows], ["main", "branch"])
        self.assertEqual(rows[1]["agreement"], 1.0)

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

    def run_long(self, *extra):
        model = os.path.join(self.tmp, load_json(os.path.join(quality.HERE, "variants.json"))["model"])
        os.makedirs(model, exist_ok=True)
        with open(os.path.join(model, "config.json"), "w") as f:
            json.dump({"text_config": {"max_position_embeddings": 400000, "sliding_window": 4096}}, f)
        rc, out = self.run_suite("--variants", "fp8", "--reply-tokens", "512", *extra)
        return rc, out, load_json(os.path.join(self.tmp, "out", "long-needles.json"))

    def test_long_needles_fill_the_context_and_score_the_final_answer(self):
        rc, out, res = self.run_long("--long-needles", "max/4,max")
        self.assertEqual(rc, 0, out)
        self.assertEqual([r["context"] for r in res], [100000, 400000])
        for r in res:
            # the fake tokenizer has one token per character: the prompt fills the context up to the reserves
            left = r["context"] - 512 - quality.CTX_RESERVE - r["input_tokens"]
            self.assertTrue(0 <= left < 500, left)
            self.assertTrue(all(n["final"] and n["reasoning"] for n in r["needles"]))
            self.assertEqual(len({n["passkey"] for n in r["needles"]}), 7)
        self.assertEqual([n["in_last_window"] for n in res[0]["needles"]], [False] * 6 + [True])
        self.assertIn("| 7/7 | 7/7 |", out)
        # a second call adds its length to the first one's
        rc, out, res = self.run_long("--long-needles", "50000", "--depths", "50")
        self.assertEqual([r["context"] for r in res], [50000, 100000, 400000])

    def test_long_needles_tell_a_miss_from_a_reply_that_was_cut(self):
        os.environ["FAKE_MISS"] = "1"
        rc, out, res = self.run_long("--long-needles", "50000")
        self.assertEqual(rc, 1)
        self.assertEqual([n["final"] for n in res[0]["needles"]], [True, True, False, True, True, True, True])
        os.environ.pop("FAKE_MISS")
        os.environ["FAKE_CUT"] = "1"
        rc, out, res = self.run_long("--long-needles", "50000")
        self.assertEqual((rc, len(res)), (1, 1))
        self.assertFalse(res[0]["finished"] or any(n["final"] for n in res[0]["needles"]))
        self.assertTrue(all(n["reasoning"] for n in res[0]["needles"]))
        with self.assertRaises(SystemExit):
            self.run_long("--long-needles", "400001")

    def test_a_long_score_holds_the_bars_at_each_length(self):
        text = os.path.join(self.tmp, "text.txt")
        with open(text, "w") as f:
            f.write("".join(f"Line {i} of a long text about nothing in particular.\n" for i in range(3000)))
        ask = ("--long-score", "20000,60000", "--long-text", text, "--long-positions", "600")
        rc, out = self.run_suite(*ask)
        self.assertEqual(rc, 0, out)
        with open(os.path.join(self.tmp, "out", "long-score.json")) as f:
            ref, fp8 = json.load(f)["rows"]
        self.assertEqual((ref["quote 20000 tokens"], fp8["agreement 20000 tokens"], fp8["agreement 60000 tokens"]), (1.0, 0.95, 0.95))
        self.assertEqual(fp8["quote 60000 tokens"], 0.85)
        # the scored tokens: the text after the prompt, then a passage of the prompt itself
        def ids(part):
            with open(os.path.join(self.tmp, "out", "inputs", f"long-score-20000.{part}.ids")) as f:
                return [int(x) for x in f.read().split(",")]
        prefix, rest = ids("prefix"), ids("rest")
        self.assertEqual((len(prefix), len(rest)), (20000, 600))
        self.assertEqual(rest[-200:], prefix[8000:8200])
        self.assertNotEqual(rest[:50], prefix[8000:8050])
        # a variant that is wrong after the longer prompt only fails there
        os.environ["FAKE_LOSES"] = "61440"
        rc, out = self.run_suite(*ask)
        self.assertEqual(rc, 1)
        self.assertIn("agreement after 60000 tokens is 0.800", out)
        self.assertNotIn("agreement after 20000", out)
        os.environ["FAKE_SHORT"] = "1"
        rc, out = self.run_suite(*ask)
        self.assertEqual(rc, 1)
        self.assertIn("long score 20000 tokens: exit 0, no complete score of 600 positions", out)
        with self.assertRaises(SystemExit):
            self.run_suite("--long-score", "200000", "--long-text", text)

    def test_one_load_scores_the_long_prompts_too(self):
        cfg = load_json(os.path.join(quality.HERE, "variants.json"))
        cfg["one_load"] = True
        path, text = os.path.join(self.tmp, "v.json"), os.path.join(self.tmp, "text.txt")
        with open(path, "w") as f:
            json.dump(cfg, f)
        with open(text, "w") as f:
            f.write("".join(f"Line {i} of a long text about nothing in particular.\n" for i in range(3000)))
        rc, out = self.run_suite("--config", path, "--long-score", "20000,60000", "--long-text", text, "--long-positions", "600")
        self.assertEqual(rc, 0, out)
        self.assertEqual(out.count("  $ "), 2)
        self.assertIn("--max-ctx 61440", out)
        ref, fp8 = load_json(os.path.join(self.tmp, "out", "score.json"))["rows"]
        self.assertEqual((ref["quote 20000 tokens"], ref["quote 60000 tokens"], ref["needles"]), (1.0, 1.0, "6/6"))
        self.assertTrue(all(0.9 < fp8[f"agreement {n} tokens"] < 1 for n in (20000, 60000)))
        self.assertAlmostEqual(fp8["ppl ratio 60000 tokens"], 2.718281828 ** 0.01, places=4)
        self.assertIn("ppl ratio prose.txt+code.rs", fp8)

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

    def test_build_cache_is_retired_and_h6_forwards_without_recipe_cache_env(self):
        with self.assertRaises(SystemExit) as cm:
            self.run_suite("--variants", "bf16", "--build-cache")
        self.assertEqual(cm.exception.code, 2)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "out")))
        prev = os.environ.get("GAUDIUM_RECIPE_CACHE")
        os.environ["GAUDIUM_RECIPE_CACHE"] = "/legacy/recipe-cache"
        try:
            rc, out = self.run_suite("--variants", "bf16", "--dry-run", "--h6", "/h6/coeffs.bin")
        finally:
            if prev is None:
                os.environ.pop("GAUDIUM_RECIPE_CACHE", None)
            else:
                os.environ["GAUDIUM_RECIPE_CACHE"] = prev
        self.assertEqual(rc, 0, out)
        cmds = [line for line in out.splitlines() if line.startswith("  $ ")]
        self.assertEqual(len(cmds), 3, out)
        for line in cmds:
            self.assertIn("--generate", line)
            self.assertIn("--h6 /h6/coeffs.bin", line)
            self.assertNotIn("--cache-dir", line)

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


class LongRowsTest(FakeEngine):
    def long_rows(self, *extra):
        model = os.path.join(self.tmp, load_json(os.path.join(quality.HERE, "variants.json"))["model"])
        os.makedirs(model, exist_ok=True)
        with open(os.path.join(model, "config.json"), "w") as f:
            json.dump({"vocab_size": 1000}, f)
        with open(os.path.join(model, "tokenizer_config.json"), "w") as f:
            json.dump({"bos_token": "^"}, f)
        text = os.path.join(self.tmp, "t.txt")
        with open(text, "w") as f:
            f.write("".join(chr(97 + i * i % 26) for i in range(9000)))
        return self.run_suite("--long-rows", "500,2000", "--rows-tokens", "640", "--rows-window", "80",
                              "--rows-texts", f"prose={text},code={text}", *extra)

    def test_long_rows_tell_a_loss_from_chance(self):
        rc, out = self.long_rows("--rows-pairs", "fp8:bf16")
        self.assertEqual(rc, 0, out)
        self.assertEqual(out.count("  $ "), 2)
        got = load_json(os.path.join(self.tmp, "out", "long-rows.json"))
        self.assertEqual(set(got), {"reference_nll", "bf16:fp8", "fp8:bf16"})
        self.assertEqual({k: v["positions"] for k, v in got["bf16:fp8"].items()},
                         {f"{t}-{n}": 640 for t in ("prose", "code") for n in (500, 1000, 2000)} | {"prose": 1920, "code": 1920, "all": 3840})
        self.assertEqual((got["bf16:fp8"]["code-500"]["blocks"], got["bf16:fp8"]["all"]["blocks"]), (8, 48))
        self.assertAlmostEqual(got["bf16:fp8"]["all"]["delta_nll"], -got["fp8:bf16"]["all"]["delta_nll"], places=9)
        self.assertEqual([f for f in os.listdir(os.path.join(self.tmp, "out")) if f.endswith(".rows")], [])
        os.environ["FAKE_LOSES"] = "1"
        rc, out = self.long_rows("--keep-rows")
        self.assertEqual(rc, 1)
        self.assertIn("FAIL: fp8, code:", out)
        self.assertEqual(len([f for f in os.listdir(os.path.join(self.tmp, "out")) if f.endswith(".rows")]), 2)
        # rows that an earlier run kept are never replaced, and a dry run changes nothing at all
        def files():
            found = {}
            for at, _, names in os.walk(os.path.join(self.tmp, "out")):
                for name in names:
                    with open(os.path.join(at, name), "rb") as f:
                        found[os.path.join(at, name)] = f.read()
            return found
        kept = files()
        with self.assertRaisesRegex(SystemExit, "in the way: .*bf16.rows, .*fp8.rows"):
            self.long_rows()
        for how in (["--dry-run"], ["--dry-run", "--keep-rows"]):
            rc, out = self.long_rows(*how)
            self.assertEqual((rc, out.count("  $ ")), (0, 2), out)
            self.assertIn(os.path.join(self.tmp, "out", "bf16.rows"), out)
        self.assertEqual(files(), kept)
        # a run that stops at its reference leaves the rows of a variant it did not reach alone, and the
        # results of an earlier run; those of a run cut short never count
        os.remove(os.path.join(self.tmp, "out", "bf16.rows"))
        os.environ["FAKE_SHORT"] = "1"
        rc, out = self.long_rows("--variants", "bf16")
        self.assertEqual(rc, 1)
        self.assertIn("FAIL bf16: exit 0", out)
        left = files()
        for name in ("fp8.rows", "long-rows.json"):
            path = os.path.join(self.tmp, "out", name)
            self.assertEqual(left[path], kept[path])
        self.assertNotIn(os.path.join(self.tmp, "out", "bf16.rows"), left)

    def test_the_reference_must_follow_the_texts_itself(self):
        rc, out = self.long_rows("--rows-frame", "text")     # good: behind the begin token
        self.assertEqual(rc, 0, out)
        rc, out = self.long_rows("--rows-frame", "bare")     # bad: without it, and no variant is scored
        self.assertEqual(rc, 1)
        self.assertIn("REFUSED", out)
        self.assertEqual(out.count("  $ "), 1)
        good = {("prose", 1000): 0.9, ("prose", 100000): 0.7}
        self.assertEqual(quality.rows_unfit(good), [])
        self.assertEqual(len(quality.rows_unfit(good | {("prose", 100000): 1.25})), 1)
        self.assertEqual(len(quality.rows_unfit({("code", 1000): 2.6, ("code", 9000): float("nan")})), 2)

    def test_a_passage_is_scored_once(self):
        long, short = "a passage that is long enough to be copied from the prompt it stands in", "short"
        self.assertEqual(quality.without_repeats(f"{long}\n\n{short}\n\nnew\n \n  {long.replace(' ', '  ')}\n\n{short}"), f"{long}\n\n{short}\n\nnew\n\n{short}")

    def test_the_text_stands_inside_the_template(self):
        rc, out = self.long_rows()
        self.assertEqual(rc, 0, out)
        with open(os.path.join(self.tmp, "out", "inputs", "rows-prose-500-0.prefix.ids")) as f:
            ids = [int(x) for x in f.read().split(",")]
        fake = lambda t: [100 + int(c) if c.isdigit() else ord(c) % 97 for c in t]
        head, tail = fake("U:" + quality.ROWS_ASK), fake("\nA:")
        self.assertEqual((ids[:len(head)], ids[-len(tail):], len(ids)), (head, tail, len(head) + 500 + len(tail)))

    def test_stretches_are_spread_over_a_text_and_never_scored_twice(self):
        for have, length, tokens, window in ((5000, 1000, 1600, 200), (9000, 1000, 5000, 600), (12000, 3000, 8000, 1000)):
            got = quality.rows_windows(have, length, tokens, window)
            self.assertEqual(sum(n for _, n in got), tokens)
            self.assertTrue(all(b[0] - a[0] >= a[1] for a, b in zip(got, got[1:])))
            self.assertLessEqual(max(at + length + n for at, n in got), have)
        with self.assertRaises(SystemExit):
            quality.rows_windows(5000, 1000, 8000, 1000)
        with self.assertRaises(SystemExit):
            quality.rows_windows(90000, 1000, 7000, 1000)

    def test_a_ratio_over_the_bar_by_chance_is_unsettled(self):
        def of(ratio, stderr):
            return quality.rows_verdict({"ppl_ratio": ratio, "delta_nll": quality.math.log(ratio), "delta_nll_stderr": stderr, "positions": 1600, "blocks": 32}, 1.03)
        self.assertEqual(of(1.02, 0.03), "pass")
        self.assertEqual(of(1.08, 0.01), "FAIL")
        self.assertIn("unsettled (about 5,", of(1.06, 0.027))


if __name__ == "__main__":
    unittest.main()
