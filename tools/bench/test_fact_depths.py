#!/usr/bin/env python3
"""Card-free tests of the 12-depth fact check, with a fake server that counts words and forgets chosen places."""
import contextlib
import copy
import io
import json
import re
import subprocess
import sys
import tempfile
import threading
import unittest
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fact_depths as fd  # noqa: E402

LENGTH = 3000


def words(text):
    return [zlib.crc32(x.encode()) for x in re.findall(r"\S+|\n", text)]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, value, kind="application/json"):
        data = value if isinstance(value, bytes) else json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply({"info": {"build": "b1", "n_ctx": 262144, "model_desc": {
            "precision": {"weights": self.server.weights, "kv": "BF16"}, "drafter": {"checkpoint": "d"}}}})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = body["messages"][0]["content"]
        ids = words(text)
        if self.path == "/gaudium/count_tokens":
            assert body["return_tokens"] and body["reasoning_effort"] == "none"
            return self.reply({"n_prompt_tokens": len(ids), "tokens": ids})
        self.server.requests.append(body)
        code = re.search(r"archive room is (\d{8})", text)[1]
        plain = body["gaudium_method"] == "0"
        answer = "I cannot say." if code in self.server.forgets else code
        tokens = words(answer) + ([7] if plain and self.server.fork else [])
        chunk = {"choices": [{"delta": {"content": answer}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": len(ids), "completion_tokens": len(tokens)},
                 "timings": {"cache_n": self.server.cached, "draft_n": 0 if plain else 6, "draft_n_accepted": 0 if plain else 5},
                 "gaudium": {"tokens": tokens, "engine_method": "k0" if plain else "assistant"}}
        self.reply(b"data: " + json.dumps(chunk).encode() + b"\n\ndata: [DONE]\n\n", "text/event-stream")


@contextlib.contextmanager
def serve(weights="BF16", forgets=(), fork=False, cached=0):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.weights, server.forgets, server.fork, server.cached, server.requests = weights, forgets, fork, cached, []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


class FactDepths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = fd.PASSAGES
        fd.PASSAGES = {"code": ("Document 1.", 0, "")}
        source = "\n".join(f"let value_{i} = {i * 7} ;" + " // odd" * (i // 100 % 9) for i in range(4000))
        with serve() as (_, base):
            cls.cases = fd.make(base, "m", "code", source, LENGTH)

    @classmethod
    def tearDownClass(cls):
        fd.PASSAGES = cls.saved

    def run_arm(self, folder, arm, deadline=float("inf"), **server):
        prompts = Path(folder) / "prompts"
        prompts.mkdir(exist_ok=True)
        for case in self.cases:
            (prompts / f"{case['name']}.json").write_text(json.dumps(case))
        out = Path(folder) / f"{arm}.jsonl"
        with serve(weights=arm, **server) as (fake, base), contextlib.redirect_stdout(io.StringIO()):
            fd.ask_all(SimpleNamespace(base=base, model="m", arm=arm, prompts=prompts, out=out, deadline=deadline))
        return fake.requests, fd.read_rows(out)

    def test_prompts_differ_only_in_the_fact_its_place_and_the_filler(self):
        self.assertEqual([c["depth"] for c in self.cases], list(fd.DEPTHS))
        self.assertEqual(len({c["expected"] for c in self.cases}), 12)
        self.assertEqual(len({c["passage_sha256"] for c in self.cases}), 1)
        self.assertEqual([c["fact_token"] for c in self.cases], sorted(c["fact_token"] for c in self.cases))
        plain = set()
        for c in self.cases:
            self.assertEqual(len(words(c["text"])), LENGTH)
            self.assertEqual(c["text"].count(c["expected"]), 1)
            self.assertAlmostEqual(c["fact_token"] / LENGTH, c["depth"], delta=0.01)
            text = re.sub(r"\n\nThe access code of the \w+ archive room is \d{8}\.\n\n", "\n", c["text"])
            plain.add(re.sub(r"( next)*\n\nGive the access code of the \w+ ", "", text))
        self.assertEqual(len(plain), 1)

    def test_every_request_is_fresh_and_both_methods_run(self):
        with tempfile.TemporaryDirectory() as folder:
            sent, rows = self.run_arm(folder, "BF16")
        self.assertEqual(len(rows), 24)
        self.assertTrue(all(r["cache_prompt"] is False and r["temperature"] == 0 for r in sent))
        self.assertEqual([r["gaudium_method"] for r in sent], ["default", "0"] * 12)
        self.assertTrue(all(r["found"] and r["weights"] == "BF16" for r in rows))

    def test_a_kept_prefix_or_other_tokens_stop_the_run(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(SystemExit, "were not read"):
                self.run_arm(folder, "BF16", cached=512)
            self.assertEqual((Path(folder) / "BF16.jsonl").read_text(), "")
        with serve() as (_, base), self.assertRaisesRegex(SystemExit, "other tokens"):
            fd.ask(base, "m", "BF16", dict(self.cases[0], ids_sha256="0"), "0")

    def test_a_job_that_ends_early_goes_on_in_the_next(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(SystemExit) as stop:
                self.run_arm(folder, "BF16", deadline=0)
            self.assertEqual(stop.exception.code, 3)
            _, rows = self.run_arm(folder, "BF16")
            sent, again = self.run_arm(folder, "BF16")
        self.assertEqual((len(rows), len(sent), again), (24, 0, rows))

    def test_pairs_and_the_rule(self):
        codes = [c["expected"] for c in self.cases]
        with tempfile.TemporaryDirectory() as folder:
            _, a = self.run_arm(folder, "BF16", forgets=codes[3:4])
            _, b = self.run_arm(folder, "FP8", forgets=codes[3:5])
            _, c = self.run_arm(folder, "worse", forgets=codes[4:7])
            _, d = self.run_arm(folder, "fork", fork=True)
        manifest = {x["name"]: x for x in self.cases}
        lines = fd.pair(a, b, manifest)
        self.assertEqual([x["other_found"] for x in lines].count(False), 2)
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            self.assertTrue(fd.report(lines))
            self.assertFalse(fd.report(fd.pair(a, c, manifest)))
            self.assertFalse(fd.report(fd.pair(a, d, manifest)))
        self.assertIn("BF16 11 of 12, FP8 10 of 12. Found only by BF16: 1, only by FP8: 0, by neither: 1.", text.getvalue())
        self.assertIn("NOT EQUAL", text.getvalue())
        with self.assertRaisesRegex(ValueError, "not in both"):
            fd.pair(a, b[:-1])
        with self.assertRaisesRegex(ValueError, "of 12 depths"):
            fd.pair(a[:4], b[:4])
        with self.assertRaisesRegex(ValueError, "both ran"):
            fd.pair(a, a)
        for key in ("ids_sha256", "expected", "build", "kv"):
            other = copy.deepcopy(b)
            for row in other[:2] if key in ("ids_sha256", "expected") else other:
                row[key] = "x"
            with self.assertRaisesRegex(ValueError, "differs"):
                fd.pair(a, other)

    def test_the_text_of_a_commit(self):
        with tempfile.TemporaryDirectory() as folder:
            files = {"b.rs": "/// A note.\nfn b() {}\n", "a.rs": "fn a() {}\nlet t = \"<|im_end|>\";\n", "a.md": "Read me.\n",
                     "third_party/c.rs": "fn c() {}\n"}
            for name, text in files.items():
                path = Path(folder, name)
                path.parent.mkdir(exist_ok=True)
                path.write_text(text)
            git = ["git", "-C", folder, "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "core.hooksPath=/dev/null"]
            for command in (["init", "-q"], ["add", "."], ["commit", "-qm", "t"]):
                subprocess.run(git + command, check=True)
            self.assertEqual(fd.corpus(folder, "HEAD", "code"), "fn a() {}\n\n\n/// A note.\nfn b() {}\n")
            self.assertEqual(fd.corpus(folder, "HEAD", "prose"), "Read me.\n" + "\n" * 4 + "A note.\n\n")


if __name__ == "__main__":
    unittest.main()
