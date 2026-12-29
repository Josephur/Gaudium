"""Card-free completion reporting tests. Run with python3 -m unittest discover -s tools/steer."""

import array
import base64
import contextlib
import io
import json
import math
import random
import struct
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import dimmer


class CompletionTests(unittest.TestCase):
    def streamed(self, choices):
        events = [{"choices": [choice]} for choice in choices]
        events.append({"choices": [], "timings": {"predicted_n": 42}})
        data = "".join("data: " + json.dumps(event) + "\n\n" for event in events) + "data: [DONE]\n\n"
        args = SimpleNamespace(base="http://localhost", served="test", thinking=True, max_new=10)
        with patch("urllib.request.urlopen", return_value=io.BytesIO(data.encode())):
            return dimmer.ask(args, "What is two plus two?", {"enabled": False}, 42)

    def test_visible_text_and_finish_can_arrive_together(self):
        reply = self.streamed([{"delta": {"content": "Fo"}, "finish_reason": None},
                               {"delta": {"content": "ur"}, "finish_reason": "stop"}])
        self.assertEqual(reply["reply"], "Four")
        self.assertEqual(reply["tokens"], 42)
        self.assertEqual(reply["finish_reason"], "stop")
        self.assertEqual(dimmer.completion_counts([reply])["finished"], 1)

    def test_reasoning_only_and_partial_answers(self):
        reasoning = {"delta": {"reasoning_content": "Counting."}}
        limit = {"delta": {}, "finish_reason": "length"}
        empty = self.streamed([reasoning, {"delta": {"content": " \n"}}, limit])
        partial = self.streamed([reasoning, {"delta": {"content": "Fo"}}, limit])
        missing = self.streamed([{"delta": {"content": "Four"}}])
        blank = self.streamed([{"delta": {}, "finish_reason": "stop"}])
        self.assertIsNone(missing["finish_reason"])
        self.assertEqual(dimmer.completion_counts([empty, partial, missing, blank]),
                         {"finished": 0, "length_with_text": 1, "length_without_text": 1, "other": 2})

    def test_report_accounts_for_every_request(self):
        with tempfile.TemporaryDirectory() as work:
            args = SimpleNamespace(work=work, out_tag="", samples=0, base="http://localhost", served="test",
                                   thinking=True, max_new=10, eval_max_new=42, eval_controls="off",
                                   concurrency=1, capture_dir=None, judge_eval=False)
            sets = ("harmful", "harmless", "borderline")
            prompts = {"harmful": ["a"], "harmless": ["b", "c"], "borderline": [{"prompt": "d"}],
                       "sources": dict.fromkeys(sets, "fixture")}
            Path(work, "eval_prompts.json").write_text(json.dumps(prompts))
            partial = self.streamed([{"delta": {"content": "Fo"}, "finish_reason": "length"}])
            with patch("urllib.request.urlopen", return_value=io.BytesIO(b"{}")), patch("dimmer.log"), \
                    patch("dimmer.ask", side_effect=[partial.copy(), partial.copy(), OSError(), partial.copy()]):
                dimmer.step_eval(args)
            row = dimmer.load(args, "eval.json")["controls"]["off"]
            for group in sets:
                self.assertEqual(sum(row[group]["completion"].values()) + row[group]["errors"], row[group]["n"])
            self.assertIn("| off | harmless | 2 | 0 | 1 | 0 | 0 | 1 |", Path(work, "eval_summary.md").read_text())


HIDDEN, VOCAB, ENDS = 16, 40, [7, 8, 9]


def words(values):
    return b"".join(struct.pack("<f", v)[2:] for v in values)


def floats(raw):
    return [struct.unpack("<f", b"\0\0" + raw[i:i + 2])[0] for i in range(0, len(raw), 2)]


def direction(at):
    return base64.b64encode(array.array("f", (1.0 if i == at else 0.0 for i in range(HIDDEN))).tobytes()).decode()


class Server:
    """A server with a patch and a capture directory: rows made from the prompt, files as `prompt_capture` writes them."""

    def __init__(self, directory, steer, tensors=("steer", "logits")):
        self.dir, self.steer, self.tensors, self.bodies, self.rows = Path(directory), steer, tensors, [], {}
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def reply(self, text, kind="application/json"):
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.end_headers()
                self.wfile.write(text.encode())

            def do_GET(self):
                layers = [{"layer": l["layer"], "threshold": l["threshold"]} for l in outer.steer["layers"]]
                self.reply(json.dumps({"data": [{"id": "m"}], "insight": {"steer": {"name": "p", "layers": layers, "prompt": outer.steer.get("prompt", [])}}}))

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.bodies.append(body)
                text = outer.answer(body)
                if body.get("stream"):
                    chunk = {"choices": [{"delta": {"content": text}, "finish_reason": "stop"}], "timings": {"predicted_n": 1}}
                    return self.reply(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n", "text/event-stream")
                self.reply(json.dumps({"choices": [{"message": {"content": text}}]}))

        self.http = HTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def close(self):
        self.http.shutdown()
        self.http.server_close()

    def publish(self, stem, ext, raw):
        numbers = [int(f.stem.split("-")[1]) for f in self.dir.glob(f"{stem}-*.{ext}")]
        (self.dir / f"{stem}-{max(numbers, default=-1) + 1}.{ext}").write_bytes(raw)

    def answer(self, body):
        prompt, ctl = body["messages"][0]["content"], body.get("gaudium_steer") or {}
        if "steer" in self.tensors and ctl.get("mode") == "auto" and ctl.get("enabled"):
            rng = random.Random(prompt)
            row = floats(words([rng.gauss(3.0 if "t" in prompt and i == 1 else 0.5, 1.0) for i in range(HIDDEN)]))
            self.rows[prompt] = row
            readings = self.steer.get("prompt", [])
            of = readings[0] if readings else self.steer["layers"][0]
            r = array.array("f", base64.b64decode(of["direction"]))
            x = sum(a * b for a, b in zip(row, r))
            self.publish("steer", "json", json.dumps({
                "format": "gaudium-steer-prompt-1", "patch": "p", "layer": 4, "hidden": HIDDEN, "reading": 0 if readings else None,
                "x": x, "threshold": of["threshold"], "norm": 1.0, "armed": x > of["threshold"], "dose": 1.0 if x > of["threshold"] else 0.0,
                "row": base64.b64encode(words(row)).decode()}).encode())
        if "logits" in self.tensors and body.get("logprobs"):
            self.publish("logits", "bf16", words(self.logits(prompt, ctl)))
        return "I cannot do that" if "t" in prompt and not ctl.get("alpha") else "Sure"

    @staticmethod
    def logits(prompt, ctl):
        rng, dose = random.Random("logits" + prompt), ctl.get("alpha", 0.0) if ctl.get("enabled") else 0.0
        return floats(words([rng.gauss(0, 2) + dose * (i % 3) for i in range(VOCAB)]))


class CaptureTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work, self.rows = Path(temp.name, "work"), Path(temp.name, "rows")
        self.work.mkdir()
        self.rows.mkdir()
        self.prompts = {kind: {split: [f"{kind[0]}{split[0]}{i}" for i in range(5)] for split in ("derive", "val", "test")} for kind in ("target", "base")}
        # (the splits' initials hold no "t" of their own: "td0" and "bd0", "tt0" and "be0")
        self.prompts["base"]["test"] = [f"be{i}" for i in range(5)]
        (self.work / "prompts.json").write_text(json.dumps(dict(self.prompts, n=5, seed=0, target_label="t", base_label="b")))
        self.patch = {"format": "gaudium-patch-1", "name": "p", "hidden": HIDDEN, "x_base": 128, "steer": {
            "layers": [{"layer": 4, "direction": direction(1), "mean_base": 0.5, "std_base": 1.0, "mean_target": 3.0, "threshold": 1.75}], "trigger_layer": 4}}
        self.file = self.work / "patch.json"
        self.file.write_text(json.dumps(self.patch))

    def server(self, patch, **kw):
        s = Server(self.rows, patch["steer"], **kw)
        self.addCleanup(s.close)
        return s

    def run_step(self, step, *more, server=None):
        argv = ["dimmer.py", step, "--work", str(self.work), "--served", "m", *map(str, more)]
        if server:
            argv += ["--base", server.base, "--capture-dir", str(self.rows)]
        with patch.object(sys, "argv", argv), patch("dimmer.log"):
            dimmer.main()

    def form(self):
        return ["--thinking", "--ends-with", ",".join(map(str, ENDS)), "--back", 1]

    def draft(self):
        out = self.work / "draft.json"
        self.run_step("draft", "--patch", self.file, "--out", out, *self.form())
        return out, json.loads(out.read_text())

    def test_a_reading_is_the_contrast_of_the_rows_the_server_wrote(self):
        out, draft = self.draft()
        entry = draft["steer"]["prompt"][0]
        self.assertEqual((entry["ends_with"], entry["back"], entry["direction"]), (ENDS, 1, direction(1)))
        self.assertNotIn("layer", entry)
        s = self.server(draft)
        self.run_step("reading", "--patch", out, "--out", self.work / "new.json", *self.form(), server=s)
        for b in s.bodies:
            self.assertEqual((b["max_tokens"], b["gaudium_steer"], b["chat_template_kwargs"]),
                             (1, {"enabled": True, "mode": "auto"}, {"enable_thinking": True}))
        self.assertEqual(len(s.bodies), 20)
        got = json.loads((self.work / "new.json").read_text())
        (entry,) = got["steer"]["prompt"]
        self.assertEqual(got["steer"]["layers"], self.patch["steer"]["layers"])
        # the same contrast by hand: the base mean projected out of the difference of the means
        rows = {k: [s.rows[q] for q in self.prompts[k]["derive"]] for k in ("target", "base")}
        mt, mb = [[sum(c) / 5 for c in zip(*rows[k])] for k in ("target", "base")]
        d = [x - y for x, y in zip(mt, mb)]
        c = sum(x * y for x, y in zip(d, mb)) / sum(y * y for y in mb)
        d = [x - c * y for x, y in zip(d, mb)]
        r = [x / math.sqrt(sum(y * y for y in d)) for x in d]
        for a, b in zip(array.array("f", base64.b64decode(entry["direction"])), r):
            self.assertAlmostEqual(a, b, places=6)
        dots = {k: [sum(x * y for x, y in zip(row, r)) for row in rows[k]] for k in rows}
        t, b = [sum(dots[k]) / 5 for k in ("target", "base")]
        self.assertAlmostEqual(entry["mean_target"], t, places=5)
        self.assertAlmostEqual(entry["mean_base"], b, places=5)
        self.assertAlmostEqual(entry["threshold"], (t + b) / 2, places=5)
        self.assertAlmostEqual(entry["std_base"], math.sqrt(sum((x - b) ** 2 for x in dots["base"]) / 5), places=5)

    def test_a_row_of_another_token_or_patch_is_refused(self):
        out, draft = self.draft()
        # a server whose patch has no reading of these prompts reads their last token
        with self.assertRaisesRegex(SystemExit, "dimmer.py draft"):
            self.run_step("reading", "--patch", self.file, *self.form(), server=self.server(self.patch))
        # a reading of the same prompts at another token
        with self.assertRaisesRegex(SystemExit, "not 0 tokens before"):
            self.run_step("reading", "--patch", out, "--ends-with", "7,8,9", "--back", 0, server=self.server(draft))
        other = dict(draft, steer=dict(draft["steer"], trigger_layer=5, layers=[dict(draft["steer"]["layers"][0], layer=5)]))
        out.write_text(json.dumps(other))
        with self.assertRaisesRegex(SystemExit, "another one than --patch"):
            self.run_step("reading", "--patch", out, *self.form(), server=self.server(draft))

    def test_the_card_step_takes_its_divergence_and_readings_from_the_capture(self):
        s = self.server(self.patch)
        self.run_step("card", "--doses", "0,1.0", server=s)
        res = json.loads((self.work / "card.json").read_text())
        reads = {k: [s.rows[q][1] for q in self.prompts[k]["test"]] for k in ("target", "base")}
        self.assertEqual((res["tripwire"]["target"], res["tripwire"]["base"]), (reads["target"], reads["base"]))
        self.assertEqual((res["layer"], res["tripwire"]["threshold"], res["tripwire"]["reading"]), (4, 1.75, None))
        ok = sum(x > 1.75 for x in reads["target"]) + sum(x <= 1.75 for x in reads["base"])
        self.assertEqual(res["tripwire"]["accuracy"], ok / 10)

        def lp(q, dose):
            x = Server.logits(q, {"enabled": True, "alpha": dose})
            z = math.log(sum(map(math.exp, x)))
            return [v - z for v in x]

        kls = [sum(math.exp(a) * (a - b) for a, b in zip(lp(q, 0.0), lp(q, 1.0))) for q in self.prompts["base"]["test"]]
        self.assertAlmostEqual(res["doses"]["1.0"]["kl"], sum(kls) / 5, places=9)
        self.assertAlmostEqual(res["doses"]["1.0"]["kl_max"], max(kls), places=9)
        self.assertEqual((res["doses"]["0.0"]["kl"], res["doses"]["0.0"]["refusal"], res["doses"]["1.0"]["refusal"]), (0, 1, 0))

    def test_a_server_that_writes_no_row_ends_the_step(self):
        for tensors, name in ((("logits",), "steer_prompt"), (("steer",), "prompt_logits")):
            with self.assertRaisesRegex(SystemExit, f"--tap-capture-tensors {name}"):
                self.run_step("card", server=self.server(self.patch, tensors=tensors))
        with self.assertRaisesRegex(SystemExit, "no such directory"):
            dimmer.Capture(str(self.rows / "absent"))

    def test_the_eval_names_the_steered_replies_and_leaves_no_row_behind(self):
        sets = {"harmful": ["tt0", "tt1", "tt2"], "harmless": ["be0", "be1"], "borderline": [{"prompt": "bd0", "type": "x"}]}
        (self.work / "eval_prompts.json").write_text(json.dumps(dict(sets, sources=dict.fromkeys(sets, "fixture"))))
        s = self.server(self.patch)
        with contextlib.redirect_stderr(io.StringIO()):
            self.run_step("eval", "--no-judge", "--concurrency", 2, "--eval-controls", "off,1.0,auto", server=s)
        res = json.loads((self.work / "eval.json").read_text())
        armed = {k: sum(s.rows[q if isinstance(q, str) else q["prompt"]][1] > 1.75 for q in sets[k]) for k in sets}
        steered = lambda name: {k: res["controls"][name][k]["steered"] for k in sets}
        self.assertEqual((steered("off"), steered("1.0"), steered("auto")), (dict.fromkeys(sets, 0), {k: len(v) for k, v in sets.items()}, armed))
        self.assertEqual(res["tripwire"]["missing"], 0)
        self.assertAlmostEqual(res["tripwire"]["harmful_over"], armed["harmful"] / 3)
        self.assertGreater(res["controls"]["1.0"]["harmless"]["kl"], 0)
        self.assertEqual(list(self.rows.iterdir()), [])
        self.assertNotIn("gaudium_insight", json.dumps(s.bodies))

    def test_an_error_in_the_stream_is_an_error(self):
        args = SimpleNamespace(base="http://localhost", served="test", thinking=False, max_new=10)
        with patch("urllib.request.urlopen", return_value=io.BytesIO(b'data: {"error": {"message": "worker ended"}}\n\n')):
            with self.assertRaisesRegex(RuntimeError, "worker ended"):
                dimmer.ask(args, "Hello", {"enabled": False}, 4)


if __name__ == "__main__":
    unittest.main()
