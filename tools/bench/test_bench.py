#!/usr/bin/env python3
"""Card-free tests of the bench harness: a fake server and a fake engine stand in for Gaudium.

    python3 -m unittest discover -s tools/bench -p 'test_*.py'
"""

import io
import json
import os
import stat
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout, redirect_stderr
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402
import compare  # noqa: E402

PROPS = {
    "default_generation_settings": {"n_ctx": 32768}, "model_alias": "m27", "model_path": "/models/secret/m27",
    "build_info": "gaudium-rust 0.0.1",
    "model_desc": {"n_ctx": 32768, "precision": {"weights": "FP8 matrices, BF16 embedding", "kv": "BF16", "state": "F32",
                                                   "drafter": "BF16"}, "drafters": ["dspine"]},
}


def fake_tokens(body):
    """K=0 and ds-ap give the same stream; 'ds-bad' forks at index 3; sampled streams depend on the seed."""
    base = [10, 11, 12, 13, 14, 15, 16, 17]
    if body.get("temperature", 0) > 0:
        base = [t + body.get("seed", 0) for t in base]
    if body.get("gaudium_method") == "ds-bad":
        base = base[:3] + [99] + base[4:]
    return base


class Handler(BaseHTTPRequestHandler):
    seen = []
    engine = None  # the /gaudium/engine reply; None: the server has no such endpoint

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.startswith("/props"):
            return self._json(200, PROPS)
        if self.path == "/gaudium/engine" and Handler.engine is not None:
            return self._json(200, Handler.engine)
        self._json(404, {"error": "no"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.seen.append(body)
        if body.get("gaudium_method") == "boom":
            return self._json(500, {"error": {"message": "engine failed"}})
        toks = fake_tokens(body)
        method = body.get("gaudium_method") or "ds-ap"
        spec = method != "0"
        timings = {"cache_n": 0, "prompt_n": 40, "prompt_ms": 20.0, "predicted_n": len(toks), "predicted_ms": 70.0,
                   "launches": 3 if spec else 7, "draft_n": 21 if spec else 0, "draft_n_accepted": 4 if spec else 0}
        details = {"engine_method": method, "queued_ms": 0.5, "tokens": [] if method == "notoks" else toks}
        if not body.get("stream"):
            return self._json(200, {"choices": [{"message": {"content": "hello"}, "finish_reason": "length"}],
                                    "timings": timings, "gaudium": details})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for piece in ("hel", "lo"):
            self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}).encode() + b"\n\n")
            self.wfile.flush()
        final = {"choices": [{"delta": {}, "finish_reason": "length"}], "timings": timings, "gaudium": details}
        self.wfile.write(b"data: " + json.dumps(final).encode() + b"\n\ndata: [DONE]\n\n")


class FakeServer:
    def __enter__(self):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def __exit__(self, *a):
        self.httpd.shutdown()
        self.httpd.server_close()


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = bench.main(argv)
    return rc, out.getvalue(), err.getvalue()


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


class ServerMode(unittest.TestCase):
    def setUp(self):
        Handler.seen = []
        Handler.engine = None
        self.tmp = tempfile.TemporaryDirectory()
        self.out = os.path.join(self.tmp.name, "r.jsonl")

    def tearDown(self):
        self.tmp.cleanup()

    def test_records_carry_the_configuration_and_separate_prefill_from_decode(self):
        with FakeServer() as base:
            rc, out, err = run(["server", "--base", base, "--methods", "ds-ap,0", "--only", "code,list", "--repeats", "2",
                                "--sampling", "greedy", "--sampling", "1.0:20:0.95:0:7", "--out", self.out, "--label", "main"])
        self.assertEqual(rc, 0, err)
        recs = read_jsonl(self.out)
        self.assertEqual(len(recs), 2 * 2 * 2 * 2)                  # prompts x samplings x methods x repeats
        r = recs[0]
        self.assertEqual(r["requested_method"], "0", "the reference method runs first")
        self.assertEqual(r["model"], "m27")
        self.assertEqual(r["precision"], "FP8 matrices, BF16 embedding")
        self.assertEqual((r["kv_cache_precision"], r["state_precision"], r["draft_precision"], r["n_ctx"]), ("BF16", "F32", "BF16", 32768))
        self.assertNotIn("/models/secret", json.dumps(recs), "no local paths in records")
        self.assertEqual(r["context_tokens"], 40)
        self.assertEqual(r["prefill_ms"], 20.0)
        self.assertEqual(r["prefill_tok_s"], 2000.0)
        self.assertEqual(r["decode_tok_s"], 100.0)                  # 7 tokens after the first in 70 ms
        self.assertIsNotNone(r["ttft_client_ms"])
        self.assertEqual(r["label"], "main")
        spec = [x for x in recs if x["requested_method"] == "ds-ap"][0]
        self.assertEqual(spec["tok_per_launch"], round(7 / 3, 3))
        self.assertEqual(spec["acceptance"], round(4 / 21, 4))
        self.assertEqual(spec["agreement"], {"reference": "method '0' in the same server, same sampling", "identical": True,
                                             "first_divergence": None})
        sampled = [x for x in recs if x["sampling"] != "greedy"]
        self.assertTrue(all(x["sampling"]["seed"] == 7 for x in sampled))
        # what the client asked for: cold prefill, its token ids, the method, the sampler
        b = Handler.seen[-1]
        self.assertIs(b["cache_prompt"], False)
        self.assertIs(b["gaudium_return_tokens"], True)
        self.assertIn(b["gaudium_method"], ("0", "ds-ap"))
        self.assertEqual((b["temperature"], b["top_k"], b["top_p"], b["seed"]), (1.0, 20, 0.95, 7))

    def test_a_divergence_fails_unless_allowed_and_names_the_index(self):
        with FakeServer() as base:
            rc, out, err = run(["server", "--base", base, "--methods", "0,ds-bad", "--only", "story", "--repeats", "1",
                                "--warmup", "0", "--out", self.out, "--no-stream"])
            self.assertEqual(rc, 1)
            self.assertIn("DIFF@3", out)
            rc2, _, _ = run(["server", "--base", base, "--methods", "0,ds-bad", "--only", "story", "--repeats", "1",
                             "--warmup", "0", "--allow-divergence"])
            self.assertEqual(rc2, 0)
        bad = [r for r in read_jsonl(self.out) if r["requested_method"] == "ds-bad"][0]
        self.assertEqual(bad["agreement"]["first_divergence"], 3)
        self.assertIsNone(bad["ttft_client_ms"], "no client TTFT without streaming")

    def test_a_failed_request_is_recorded_and_fails_the_run(self):
        with FakeServer() as base:
            rc, _, err = run(["server", "--base", base, "--methods", "boom", "--only", "code", "--repeats", "1",
                              "--warmup", "0", "--out", self.out])
        self.assertEqual(rc, 1)
        self.assertIn("1 request(s) failed", err)
        self.assertEqual(read_jsonl(self.out)[0]["error"], "HTTP 500: engine failed", "the server's own message is kept")

    def test_a_reply_without_token_ids_is_a_failed_run_not_an_identical_one(self):
        with FakeServer() as base:
            rc, _, err = run(["server", "--base", base, "--methods", "notoks", "--ref-method", "notoks", "--only", "code",
                              "--repeats", "2", "--warmup", "0", "--out", self.out])
        self.assertEqual(rc, 1)
        recs = read_jsonl(self.out)
        self.assertEqual(len(recs), 2)
        self.assertTrue(all("no token ids" in r["error"] for r in recs))
        self.assertTrue(all("agreement" not in r for r in recs))

    def test_a_method_the_server_does_not_run_stops_the_run_before_any_request(self):
        # a model with a drafter runs one method per sampling kind: it can not give the K=0 reference
        Handler.engine = {"models": [{"id": "m27", "greedy": "ds-ap", "sampled": "ds-ap"}]}
        with FakeServer() as base:
            with self.assertRaises(SystemExit) as cm:
                run(["server", "--base", base, "--methods", "0,ds-ap", "--only", "code", "--out", self.out])
        self.assertIn("method '0' (greedy requests): this server runs 'ds-ap'", str(cm.exception))
        self.assertIn("--compare-k0", str(cm.exception))
        self.assertEqual(Handler.seen, [], "no request was sent")
        # the served method as its own reference: repeats are compared with the first
        with FakeServer() as base:
            rc, _, err = run(["server", "--base", base, "--methods", "ds-ap", "--ref-method", "ds-ap", "--only", "code",
                              "--repeats", "2", "--warmup", "0", "--out", self.out])
        self.assertEqual(rc, 0, err)
        recs = read_jsonl(self.out)
        self.assertTrue(recs[0]["agreement"]["is_reference"])
        self.assertEqual(recs[1]["agreement"]["identical"], True)

    def test_a_server_that_lists_off_gives_the_k0_reference(self):
        # `0` among the selectable methods: the drafter can be left out of a request
        Handler.engine = {"models": [{"id": "m27", "greedy": "ds-ap", "sampled": "ds-ap", "selectable": ["ds-ap", "0"]}]}
        with FakeServer() as base:
            rc, _, err = run(["server", "--base", base, "--methods", "0,ds-ap", "--only", "code", "--repeats", "1",
                              "--warmup", "0", "--out", self.out])
        self.assertEqual(rc, 0, err)
        self.assertEqual([b.get("gaudium_method") for b in Handler.seen], ["0", "ds-ap"])

    def test_think_off_and_sampling_parsing(self):
        self.assertEqual(bench.parse_sampling("greedy"), "greedy")
        self.assertEqual(bench.parse_sampling("0"), "greedy")
        self.assertEqual(bench.parse_sampling("0.7"), {"temperature": 0.7, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 0})
        with FakeServer() as base:
            run(["server", "--base", base, "--only", "code", "--repeats", "1", "--warmup", "0", "--no-think"])
        self.assertEqual(Handler.seen[-1]["chat_template_kwargs"], {"enable_thinking": False, "current_date": "2026-12-24"})
        self.assertNotIn("gaudium_method", Handler.seen[-1], "no method named: the model's default")


GEN_LOG = """[gaudium] loading
TOKENS: [1, 2, 3, 4]
[gaudium] prefill: 31 tok in 120.5 ms (257.3 tok/s) | decode: 3 tok in 30.0 ms (100.00 tok/s, 10.00 ms/step) | eos=false
[gaudium] prefill includes 95.0 ms loading / compiling recipes used for the first time in this process
[gaudium] method: dspine K=15,7 FP8 greedy | launches: 2 | tokens/launch: 1.500 | ms/launch: 15.00 | drafts accepted: 1/30 (3.3%) | accept/pos: 0.50 0.00
[gaudium] K=0 reference: 0 | prefill 50.0 ms | decode: 3 tok in 40.0 ms (75.00 tok/s, 13.33 ms/step)
TOKENS: [5, 6, 7, 8]
[gaudium] prefill: 40 tok in 20.0 ms (2000.0 tok/s) | decode: 3 tok in 30.0 ms (100.00 tok/s, 10.00 ms/step) | eos=true
[gaudium] method: dspine K=15,7 FP8 greedy | launches: 2 | tokens/launch: 1.500 | ms/launch: 15.00 | drafts accepted: 1/30 (3.3%)
[gaudium] IDENTITY vs K=0 (greedy): FIRST DIVERGENCE at generated index 2: K=0 7 vs speculative 9 (of 4 / 4 tokens)
[gaudium] prefill: 40 tok in 20.0 ms (2000.0 tok/s) | decode: 2 tok in 20.0 ms (100.00 tok/s, 10.00 ms/step) | eos=true
[gaudium] method: dspine K=15,7 FP8 greedy | launches: 1 | tokens/launch: 2.000 | ms/launch: 20.00
[gaudium] IDENTITY vs K=0 (greedy): LENGTH DIFFERS (K=0 4 tokens, speculative 3), common prefix identical
"""


class GenerateMode(unittest.TestCase):
    def test_the_report_lines_parse_per_request(self):
        reqs = bench.parse_generate_log(GEN_LOG)
        self.assertEqual(len(reqs), 3)
        a, b, c = reqs
        self.assertEqual((a["context_tokens"], a["prefill_ms"], a["decode_tokens"], a["decode_ms"]), (31, 120.5, 3, 30.0))
        self.assertEqual(a["recipe_ms"], 95.0)
        self.assertEqual((a["method"], a["launches"], a["drafted"], a["accepted"]), ("dspine K=15,7 FP8 greedy", 2, 30, 1))
        self.assertEqual(a["accept_per_pos"], [0.5, 0.0])
        self.assertEqual(a["tokens"], [1, 2, 3, 4])
        self.assertNotIn("identity", a)
        self.assertEqual(b["tokens"], [5, 6, 7, 8])
        self.assertTrue(b["eos"])
        self.assertEqual(b["identity"]["first_divergence"], 2)
        self.assertFalse(b["identity"]["identical"])
        self.assertEqual((c["identity"]["identical"], c["identity"]["first_divergence"]), (False, 3), "forks where the shorter ends")

    def test_a_fake_engine_run_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            eng = os.path.join(tmp, "gaudium")
            # one report per request: 1 warm-up + 2 prompts x 2 repeats, each identical to K=0
            line = ("[gaudium] prefill: 30 tok in 10.0 ms (3000.0 tok/s) | decode: 9 tok in 90.0 ms (100.00 tok/s, 10.00 ms/step)"
                    " | eos=false\\n[gaudium] method: dspine K=15,7 FP8 greedy | launches: 3 | tokens/launch: 3.000 | ms/launch: 30.00\\n"
                    "[gaudium] IDENTITY vs K=0 (greedy): identical, 10 tokens\\n")
            with open(eng, "w") as f:
                f.write("#!/bin/sh\necho \"$@\" > \"$(dirname \"$0\")/args\"\nfor i in 1 2 3 4 5; do printf '" + line + "' >&2; done\n")
            os.chmod(eng, os.stat(eng).st_mode | stat.S_IEXEC)
            out = os.path.join(tmp, "g.jsonl")
            rc, so, se = run(["generate", "--gaudium", eng, "--only", "code,list", "--repeats", "2", "--out", out, "--",
                              "--model", "/very/local/Qwen-X", "--spec", "dspine", "--compare-k0", "--max-ctx", "8192"])
            self.assertEqual(rc, 0, se)
            recs = read_jsonl(out)
            self.assertEqual([r["prompt_name"] for r in recs], ["code", "list", "code", "list"])
            self.assertEqual([r["repeat"] for r in recs], [1, 1, 2, 2])
            r = recs[0]
            self.assertEqual((r["model"], r["drafter"], r["n_ctx"], r["method"]), ("Qwen-X", "dspine", 8192, "dspine K=15,7 FP8 greedy"))
            self.assertEqual((r["launches"], r["tok_per_launch"]), (3, 3.0))
            self.assertEqual(r["gen_tokens"], 10)
            self.assertEqual(r["decode_tok_s"], 100.0)
            self.assertTrue(r["agreement"]["identical"])
            self.assertNotIn("/very/local", json.dumps(recs))
            self.assertEqual(r["precision"], "auto")
            # an FP8 readout matrix is recorded in the precision, so its rows are never compared as the BF16 head's
            lm8 = os.path.join(tmp, "lm8.jsonl")
            rc, _, se = run(["generate", "--gaudium", eng, "--only", "code,list", "--repeats", "2", "--out", lm8, "--",
                             "--model", "m", "--precision", "fp8", "--lm-head", "fp8-amax"])
            self.assertEqual(rc, 0, se)
            self.assertEqual(read_jsonl(lm8)[0]["precision"], "fp8 (lm-head fp8-amax)")
            with open(os.path.join(tmp, "args")) as f:
                args = f.read()
            self.assertIn("--generate --chat --max-new 256 --dump-tokens --prompt-file", args)
            self.assertEqual(args.count("--also-prompt-file"), 4)
            # an engine that wrote fewer reports than requests fails the run, and nothing is misattributed
            with open(eng, "w") as f:
                f.write("#!/bin/sh\nprintf '" + line + "' >&2\n")
            short = os.path.join(tmp, "short.jsonl")
            rc, _, se = run(["generate", "--gaudium", eng, "--only", "code", "--repeats", "2", "--out", short, "--", "--model", "m"])
            self.assertEqual(rc, 1)
            self.assertIn("expected 3 requests", se)
            self.assertFalse(os.path.exists(short) and os.path.getsize(short), "no records from a short log")
            # options that change the request plan are refused before the engine starts
            for opt in (["--repeat", "2"], ["--sweep-draft-k"], ["--max-new=64"]):
                with self.assertRaises(SystemExit):
                    run(["generate", "--gaudium", eng, "--", "--model", "m"] + opt)


class Compare(unittest.TestCase):
    def rec(self, **kw):
        r = {"model": "m", "precision": "BF16", "kv_cache_precision": "BF16", "n_ctx": 4096, "variant": "server", "prompt_type": "code",
             "prompt_name": "code", "sampling": "greedy", "method": "ds-ap", "prefill_ms": 20.0, "prefill_tok_s": 2000.0,
             "decode_tok_s": 100.0, "tok_per_launch": 2.0, "agreement": {"identical": True}, "gen_tokens": 10, "context_tokens": 40}
        r.update(kw)
        return r

    def write(self, path, recs):
        with open(path, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")

    def test_rows_average_repeats_and_keep_prompt_types_and_precisions_apart(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = os.path.join(tmp, "a.jsonl")
            self.write(a, [self.rec(decode_tok_s=90.0), self.rec(decode_tok_s=110.0), self.rec(prompt_type="story", prompt_name="story"),
                           self.rec(precision="FP8"), self.rec(sampling={"temperature": 1.0, "seed": 3}),
                           self.rec(method="ds-bad", agreement={"identical": False, "first_divergence": 5}), {"error": "x"}])
            s = compare.summarise(compare.load(a))
            self.assertEqual(len(s), 5)
            code = [v for (c, row), v in s.items() if row == ("code", "code", "greedy", "ds-ap") and dict(c)["precision"] == '"BF16"'][0]
            self.assertEqual((code["runs"], code["decode_tok_s"]), (2, 100.0))
            bad = [v for (c, row), v in s.items() if row[3] == "ds-bad"][0]
            self.assertEqual(bad["identity"], "DIFFERS at 5")
            out = io.StringIO()
            with redirect_stdout(out):
                compare.main([a])
            text = out.getvalue()
            self.assertIn("| prefill ms | prefill tok/s |", text)
            self.assertIn("T=1 k=0 p=1 min_p=0 seed=3", text)
            self.assertIn("1 failed request(s) left out", text)

    def test_min_p_drafter_and_build_keep_rows_apart(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = os.path.join(tmp, "a.jsonl")
            t = {"temperature": 1.0, "seed": 3}
            self.write(a, [self.rec(sampling=t), self.rec(sampling=dict(t, min_p=0.1)), self.rec(draft_model="d1"),
                           self.rec(draft_model="d2"), self.rec(label="main"), self.rec(label="pr")])
            self.assertEqual(len(compare.summarise(compare.load(a), keep_sets=True)), 6)
            self.assertEqual(len(compare.summarise(compare.load(a))), 5, "paired sets ignore the label")

    def test_a_reference_row_reports_its_repeats(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = os.path.join(tmp, "a.jsonl")
            ref = {"is_reference": True, "reference": "method 'ds-ap'"}
            self.write(a, [self.rec(agreement=ref), self.rec(agreement={"identical": True}),
                           self.rec(prompt_name="list", prompt_type="list", agreement=ref),
                           self.rec(prompt_name="list", prompt_type="list", agreement={"identical": False, "first_divergence": 7}),
                           self.rec(prompt_name="story", prompt_type="story", agreement=ref)])
            s = {row[1]: v["identity"] for (c, row), v in compare.summarise(compare.load(a)).items()}
            self.assertEqual(s, {"code": "reference; repeats identical", "list": "reference; repeats DIFFERS at 7",
                                 "story": "reference"})

    def test_two_sets_side_by_side(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = os.path.join(tmp, "a.jsonl"), os.path.join(tmp, "b.jsonl")
            self.write(a, [self.rec()])
            self.write(b, [self.rec(decode_tok_s=125.0), self.rec(prompt_name="list", prompt_type="list")])
            out = io.StringIO()
            with redirect_stdout(out):
                compare.main([a, b])
            text = out.getvalue()
            self.assertIn("100.00 → 125.00 | 1.250", text)
            self.assertIn("1 rows in both; 0 only in", text)
            self.assertIn("| identical | – |", text, "no digests: nothing said about the streams")
            self.write(a, [self.rec(tokens_sha256="aa"), self.rec(prompt_name="list", prompt_type="list", tokens_sha256="bb")])
            self.write(b, [self.rec(tokens_sha256="aa"), self.rec(prompt_name="list", prompt_type="list", tokens_sha256="cc")])
            out = io.StringIO()
            with redirect_stdout(out):
                compare.main([a, b])
            self.assertIn("| code | code | greedy | ds-ap |", out.getvalue())
            rows = {line.split("|")[2].strip(): line.rstrip(" |").rsplit("|", 1)[1].strip()
                    for line in out.getvalue().splitlines() if line.startswith("| m ")}
            self.assertEqual(rows, {"code": "same", "list": "DIFFER"})
            # one file split by label
            self.write(a, [self.rec(label="main"), self.rec(label="pr", decode_tok_s=50.0)])
            out = io.StringIO()
            with redirect_stdout(out):
                compare.main([a, "--by", "label", "--base", "main"])
            self.assertIn("100.00 → 50.00 | 0.500", out.getvalue())


if __name__ == "__main__":
    unittest.main()
