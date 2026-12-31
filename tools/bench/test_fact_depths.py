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


def engine(weights="BF16", word=None, resident="m", switches=0, **about):
    """The parts of `GET /gaudium/engine` that a receipt reads."""
    about = {"checkpoint": "c", "drafter": {"checkpoint": "d", "draft_k": [6, 3]}, "kv": "BF16", "slots": 1, **about}
    return {"state": "ready", "switching_to": None, "resident": resident, "switches": switches,
            "models": [{"id": "m", "precision": word or weights.lower()}, {"id": "n", "precision": "bf16"}],
            "info": {"model": resident, "build": "b1", "n_ctx": 262144, "context_budget": {"slots": about["slots"]},
                     "model_desc": {"checkpoint": about["checkpoint"], "drafter": about["drafter"],
                                    "precision": {"weights": weights, "kv": about["kv"]}}}}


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
        self.server.looks += 1
        self.reply(engine(self.server.weights, self.server.word, resident=self.server.resident,
                          switches=self.server.looks if self.server.switching else 0))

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
def serve(weights="BF16", forgets=(), fork=False, cached=0, word=None, resident="m", switching=False):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.weights, server.forgets, server.fork, server.cached, server.requests = weights, forgets, fork, cached, []
    server.word, server.resident, server.switching, server.looks = word, resident, switching, 0
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


class FactDepths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = fd.PASSAGES, fd.LENGTH
        fd.PASSAGES, fd.LENGTH = {"code": ("Document 1.", 0, "")}, LENGTH
        source = "\n".join(f"let value_{i} = {i * 7} ;" + " // odd" * (i // 100 % 9) for i in range(4000))
        with serve() as (_, base):
            cls.cases = fd.make(base, "m", "code", source, LENGTH)
        cls.manifest = {c["name"]: {k: v for k, v in c.items() if k != "text"} for c in cls.cases}
        with tempfile.TemporaryDirectory() as folder:
            cls.bf16, cls.fp8 = (cls.run_arm(folder, arm)[1] for arm in ("bf16", "fp8"))

    @classmethod
    def tearDownClass(cls):
        fd.PASSAGES, fd.LENGTH = cls.saved

    @classmethod
    def run_arm(cls, folder, arm, deadline=float("inf"), **server):
        prompts = Path(folder) / "prompts"
        prompts.mkdir(exist_ok=True)
        for case in cls.cases:
            (prompts / f"{case['name']}.json").write_text(json.dumps(case))
        out = Path(folder) / f"{arm}.jsonl"
        server.setdefault("weights", arm.upper())
        with serve(**server) as (fake, base), contextlib.redirect_stdout(io.StringIO()):
            fd.ask_all(SimpleNamespace(base=base, model="m", arm=arm, prompts=prompts, out=out, deadline=deadline))
        return fake.requests, fd.read_rows(out)

    def refused(self, why, change, arm="fp8", manifest=None):
        """`pair` refuses the two good files once `change` was applied to the rows of one of them."""
        rows = {"bf16": copy.deepcopy(self.bf16), "fp8": copy.deepcopy(self.fp8)}
        change(rows[arm])
        with self.assertRaisesRegex(ValueError, why):
            fd.pair(rows["bf16"], rows["fp8"], manifest or self.manifest)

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
            sent, rows = self.run_arm(folder, "bf16")
        self.assertEqual(len(rows), 24)
        self.assertTrue(all(r["cache_prompt"] is False and r["temperature"] == 0 for r in sent))
        self.assertEqual([r["gaudium_method"] for r in sent], ["default", "0"] * 12)
        self.assertTrue(all(fd.found(r) and r["served"]["before"]["weights"] == "BF16" for r in rows))

    def test_a_request_that_does_not_count_stops_the_run(self):
        for why, arm, server in (
            ("were not read", "bf16", {"cached": 512}),
            ("ran W4 weights", "fp8", {"weights": "W4"}),
            ("ran BF16 weights", "fp8", {"weights": "BF16"}),
            ("not the loaded model", "bf16", {"resident": "n"}),
            ("not known for the whole request", "bf16", {"switching": True}),
        ):
            with self.subTest(why), tempfile.TemporaryDirectory() as folder:
                with self.assertRaisesRegex(SystemExit, why):
                    self.run_arm(folder, arm, **server)
                self.assertEqual((Path(folder) / f"{arm}.jsonl").read_text(), "")
        for change in ({"ids_sha256": "0"}, {"text_sha256": "0"}):
            with serve() as (_, base), self.assertRaisesRegex(SystemExit, "other tokens"):
                fd.ask(base, "m", "bf16", dict(self.cases[0], **change), "0")

    def test_a_job_that_ends_early_goes_on_in_the_next(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(SystemExit) as stop:
                self.run_arm(folder, "bf16", deadline=0)
            self.assertEqual(stop.exception.code, 3)
            _, rows = self.run_arm(folder, "bf16")
            sent, again = self.run_arm(folder, "bf16")
        self.assertEqual((len(rows), len(sent), again), (24, 0, rows))

    def test_pairs_and_the_rule(self):
        codes = [c["expected"] for c in self.cases]
        with tempfile.TemporaryDirectory() as folder:
            _, a = self.run_arm(folder, "bf16", forgets=codes[3:4])
            _, b = self.run_arm(folder, "fp8", forgets=codes[3:5])
        with tempfile.TemporaryDirectory() as folder:
            _, c = self.run_arm(folder, "fp8", forgets=codes[4:7])
        with tempfile.TemporaryDirectory() as folder:
            _, d = self.run_arm(folder, "fp8", fork=True)
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            self.assertTrue(fd.report(fd.pair(self.bf16, self.fp8, self.manifest)))
            self.assertTrue(fd.report(fd.pair(a, b, self.manifest)))
            self.assertFalse(fd.report(fd.pair(a, c, self.manifest)))
            self.assertFalse(fd.report(fd.pair(a, d, self.manifest)))
        self.assertIn("BF16 11 of 12, FP8 10 of 12. Found by both: 10, only by BF16: 1, only by FP8: 0, by neither: 1.", text.getvalue())
        self.assertIn("NOT EQUAL", text.getvalue())

    def test_only_the_whole_reply_counts(self):
        for answer, good in (("12345678", True), ("123456789", False), ("The code is 12345678.", False), ("1234567", False), ("", False)):
            self.assertEqual(fd.found({"answer": answer, "expected": "12345678"}), good, answer)
        rows = copy.deepcopy(self.fp8)
        for row in rows[:2]:
            row.update(answer=row["answer"] + "9", outcome="wrong_answer")
        self.assertFalse(fd.pair(self.bf16, rows, self.manifest)[0]["fp8_found"])

    def test_a_row_that_does_not_count_makes_no_pair(self):
        def every(**change):
            return lambda rows: [r.update(change) for r in rows]

        def one(index=0, **change):
            return lambda rows: rows[index].update(change)

        def without(*keys):
            return lambda rows: [rows[0].pop(k) for k in keys]

        for why, change in (
            ("tokens were not read", one(cached_tokens=512)),
            ("tokens were not read", one(cached_tokens=None)),
            ("prompt_count_mismatch", every(outcome="prompt_count_mismatch", prompt_tokens=LENGTH - 1)),
            (f"{LENGTH - 1} prompt tokens", every(prompt_tokens=LENGTH - 1)),
            ("incomplete_stream", one(outcome="incomplete_stream")),
            ("ran None with 6 drafts", one(engine_method=None)),
            ("ran None with 0 drafts", one(engine_method=None, drafted=0, accepted=0)),
            ("method default ran k0", every(engine_method="k0", drafted=0, accepted=0)),
            ("ran assistant with 0 drafts", one(drafted=0, accepted=0)),
            ("7 accepted", one(accepted=7)),
            ("method 0 ran assistant", one(1, engine_method="assistant", drafted=6, accepted=5)),
            ("method 0 ran k0 with 1 drafts", one(1, drafted=1)),
            ("method 0 ran k0 with None drafts", one(1, drafted=None)),
            ("token ids are not complete", one(tokens=[])),
            ("token ids are not complete", one(tokens=[1, 2, 3])),
            ("not known for the whole request", without("served")),
            ("expected is", every(expected="12345678")),
            ("text_sha256 is", one(text_sha256="0")),
            ("ids_sha256 is", one(ids_sha256="0")),
            ("depth is", one(depth=0.5)),
            ("fact_token is", one(fact_token=1)),
            ("passage_sha256 is", without("passage_sha256")),
            ("not every depth", lambda rows: rows.pop()),
            ("a request twice", lambda rows: rows.append(rows[0])),
            ("another arm", one(arm="bf16")),
        ):
            for arm in ("bf16", "fp8"):
                if (why, arm) != ("another arm", "bf16"):
                    with self.subTest(why, arm=arm):
                        self.refused(why, change, arm)
        short = dict(list(self.manifest.items())[:4])
        self.refused("does not hold the 12 depths", lambda rows: None, manifest=short)

    def test_only_the_weights_may_differ(self):
        def runs(before, after=None):
            def change(rows):
                for row in rows:
                    row["served"] = {"before": before, "after": after or before}
            return change

        def look(weights="FP8", **about):
            return fd.receipt(engine(weights, **about), "m")

        self.refused("ran W4 weights", runs(look("W4")))
        self.refused("ran BF16 weights", runs(look("BF16")))
        self.refused("ran FP8 weights", runs(look("FP8")), "bf16")
        self.refused("ran FP8 weights \\(w4\\)", runs(look("FP8", word="w4")))
        self.refused("not known for the whole", runs(look(), look(switches=1)))
        self.refused("checkpoint differs", runs(look(checkpoint="x")))
        self.refused("drafter differs", runs(look(drafter={"checkpoint": "x", "draft_k": [6, 3]})))
        self.refused("draft_widths differs", runs(look(drafter={"checkpoint": "d", "draft_k": [3]})))
        self.refused("kv differs", runs(look(kv="FP8")))
        self.refused("slots differs", runs(look(slots=2)))
        self.refused("changed during the run", lambda rows: runs(look(slots=2))(rows[:2]))
        with self.assertRaisesRegex(ValueError, "another arm"):
            fd.pair(self.fp8, self.bf16, self.manifest)

    def test_rows_of_a_run_that_was_looked_at_before_and_after(self):
        noted = {"build": "b1", "context": 262144, "weights": "FP8", "kv": "BF16", "drafter": "d"}
        old = [dict({k: v for k, v in r.items() if k != "served"}, **noted) for r in self.fp8]
        with self.assertRaisesRegex(ValueError, "not known for the whole"):
            fd.pair(self.bf16, old, self.manifest)
        look = engine("FP8")
        self.assertEqual(len(fd.pair(self.bf16, fd.bind(old, "m", look, look), self.manifest)), 12)
        with self.assertRaisesRegex(ValueError, "not known for the whole"):
            fd.pair(self.bf16, fd.bind(old, "m", look, engine("FP8", switches=2)), self.manifest)
        with self.assertRaisesRegex(ValueError, "weights is FP8, not W4"):
            fd.bind(old, "m", engine("W4"), engine("W4"))
        with self.assertRaisesRegex(ValueError, "not the loaded model"):
            fd.bind(old, "m", look, engine("FP8", resident="n"))
        with self.assertRaisesRegex(ValueError, "receipt already"):
            fd.bind(self.fp8, "m", look, look)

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
