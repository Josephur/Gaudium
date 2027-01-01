#!/usr/bin/env python3
"""Host tests of check_embeddings.py against a small stand-in server."""

import base64
import contextlib
import io
import json
import os
import struct
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import check_embeddings


class Server(BaseHTTPRequestHandler):
    """Its vector is the sum of a text's ids; `placed`: also of the place of the text in the request."""
    placed = False
    slots, limit, shift = 16, 4096, 0
    # what is changed in the errors for a text that is too long and for a wrong token id, and in their HTTP status
    too_long, wrong_id, status = {}, {}, 400

    def answer(self, status, body):
        data = json.dumps(body).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            pass  # (an abandoned request)

    def do_GET(self):
        budget = dict(total=self.slots * self.limit, slots=self.slots, per_slot=self.limit)
        self.answer(200, dict(data=[dict(id="e", meta=dict(embedding=True, precision="fp8", weights_on_disk="GGUF Q8_0", context_budget=budget))])
                    if self.path == "/v1/models" else
                    dict(info=dict(model="e", build="b", model_desc=dict(precision=dict(weights="FP8"), hbm_gb=dict(weights=1.0)))))

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        longest = max(map(len, body["input"]))
        if any(min(ids) < 0 for ids in body["input"]):
            error = dict(message="'input[1]'[0] token id -1 is out of vocabulary range 0..9", type="invalid_request_error", code=400)
            return self.answer(self.status, dict(error={**error, **self.wrong_id}))
        if longest > self.limit and self.too_long is not None:
            error = dict(code=400, message="too long", type="exceed_context_size_error", n_prompt_tokens=longest, n_ctx=self.limit)
            return self.answer(self.status, dict(error={**error, **self.too_long}))
        at, rows = 0, []
        for i, ids in enumerate(body["input"]):
            value = sum(ids) + self.shift + len(body.get("pooling", "")) + (at if self.placed and len(ids) > 64 else 0)
            rows.append(dict(index=i, embedding=base64.b64encode(struct.pack("<f", value)).decode()))
            at += len(ids)
        self.answer(200, dict(data=rows))

    def log_message(self, *_):
        pass


class Listener(ThreadingHTTPServer):
    request_queue_size = 64  # (16 clients connect at once)


class CheckEmbeddings(unittest.TestCase):
    def run_against(self, placed, *more, **served):
        server = Listener(("127.0.0.1", 0), type("S", (Server,), dict(placed=placed, **served)))
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                status = check_embeddings.main(["--url", f"http://127.0.0.1:{server.server_port}", "--orders", "2", "--clients", "4", *more])
        finally:
            server.shutdown()
            server.server_close()
        return status, out.getvalue()

    def test_vectors_that_do_not_depend_on_the_others_pass(self):
        status, out = self.run_against(False)
        self.assertEqual((status, out.count("all equal"), out.count("DIFFER")), (0, 16, 0), out)

    def test_a_vector_that_depends_on_its_place_is_named_by_its_length(self):
        status, out = self.run_against(True)
        self.assertEqual(status, 1)
        self.assertGreaterEqual(out.count("DIFFER"), 9, out)
        self.assertIn("last, together", out)
        self.assertNotIn("[64", out)

    def test_two_loads_are_compared_and_their_plan_is_checked(self):
        with tempfile.TemporaryDirectory() as d:
            one, many = os.path.join(d, "1.json"), os.path.join(d, "16.json")
            status, out = self.run_against(False, "--slots", "1", "--precision", "fp8", "--long", "2048", "--out", one, slots=1)
            self.assertEqual(status, 0, out)
            status, out = self.run_against(False, "--slots", "16", "--long", "2048", "--rate", "--same-as", one, "--out", many)
            self.assertEqual((status, out.count("against the other load"), out.count("rate:")), (0, 4, 3), out)
            with open(many) as f:
                record = json.load(f)
            self.assertEqual(record["wrong_token"], dict(sent=4, refused=4))
            self.assertEqual((record["passed"], record["plan"]["context"]["slots"], len(record["vectors"]["mean"])), (True, 16, 48))
            # every vector of the other load is another one
            status, out = self.run_against(False, "--same-as", one, shift=1)
            self.assertEqual((status, out.count("DIFFER")), (1, 3), out)

    def test_a_reference_that_lacks_a_vector_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            whole, part = os.path.join(d, "whole.json"), os.path.join(d, "part.json")
            self.assertEqual(self.run_against(False, "--long", "1024,2048", "--out", whole)[0], 0)
            with open(whole) as f:
                text = f.read()

            def refused(change, why, *more):
                record = json.loads(text)
                change(record)
                with open(part, "w") as f:
                    json.dump(record, f)
                status, out = self.run_against(False, "--same-as", part, *more)
                self.assertEqual((status, out.count("WRONG REFERENCE"), out.count("all equal")), (1, 1, 0), out)
                self.assertIn(why, out)

            refused(lambda r: r["vectors"]["mean"].pop("1"), "it lacks mean 1\n")
            refused(lambda r: r["vectors"].pop("cls"), "cls 1100")
            refused(lambda r: None, "it lacks long 4096\n", "--long", "2048,4096")
            refused(lambda r: r["long"]["2048"].pop("vector"), "it lacks long 2048\n", "--long", "2048")
            for passed in (False, "false", "true", 1, None):
                refused(lambda r: r.update(passed=passed), "its own load failed")
            refused(lambda r: r.pop("passed"), "its own load failed")
            refused(lambda r: r.update(seed=12), "it is of other texts")
            # one that holds more than is asked for is enough, and a long text that differs is found
            status, out = self.run_against(False, "--same-as", whole, "--long", "2048", "--pooling", "last", "--max-tokens", "300")
            self.assertEqual((status, out.count("against the other load")), (0, 2), out)
            status, out = self.run_against(False, "--same-as", whole, "--long", "2048", shift=1)
            self.assertIn("long texts, against the other load: 1 vectors, texts of these lengths DIFFER: [2048]", out)
            self.assertEqual(status, 1)

    def test_the_end_of_a_slot_is_read_and_one_token_more_is_refused_for_that_reason(self):
        few = ("--pooling", "last", "--max-tokens", "16", "--long", "2048,4096")
        status, out = self.run_against(False, *few)
        self.assertEqual((status, out.count("4096 tokens are read, 4097 are refused as too long")), (0, 1), out)
        for wrong in (dict(type="invalid_request_error"), dict(n_ctx=8192), dict(n_prompt_tokens=4096), dict(n_ctx=None), dict(n_ctx=4096.0),
                      dict(n_ctx="4096"), dict(n_prompt_tokens=4097.0), dict(code=500), dict(code="400"), dict(code=400.0)):
            status, out = self.run_against(False, *few, too_long=wrong)
            self.assertEqual((status, out.count("WRONG, 4097 tokens were refused for another reason")), (1, 1), out)
        status, out = self.run_against(False, *few, too_long=None)
        self.assertEqual((status, out.count("WRONG, 4097 tokens were NOT refused")), (1, 1), out)
        # without a text of the slot's whole length nothing is said about its end
        status, out = self.run_against(False, *few[:-1], "2048")
        self.assertEqual((status, out.count("NOT CHECKED"), out.count("are refused as too long")), (0, 1, 0), out)
        self.assertIn("no text of 4096", check_embeddings.check_limit(None, 4096, False, 1, 9)[0])

    def test_a_wrong_request_must_be_refused_for_its_token(self):
        few = ("--pooling", "last", "--max-tokens", "16")
        right = "'input[1]'[0] token id -1 is out of vocabulary range 0..9"
        other = [[right], {"why": right}, right.replace("[1]", "[0]"), right.replace("'", ""), right.replace("-1", "-10"), right[:-1], right + " or busy", "no: " + right]
        for wrong in (*(dict(message=m) for m in other), dict(message="the card is busy"), dict(type="worker_error", code=500), dict(type="worker_error"), dict(code=500),
                      dict(code="400"), dict(code=400.0), dict(type=None), dict(message=None)):
            status, out = self.run_against(False, *few, wrong_id=wrong)
            self.assertEqual((status, out.count("a wrong token id: only 0 of 4 requests were refused for it")), (1, 1), (wrong, out))

    def test_an_error_body_with_another_status_is_no_refusal(self):
        status, out = self.run_against(False, "--pooling", "last", "--max-tokens", "16", "--long", "4096", status=500)
        self.assertEqual((status, out.count("only 0 of 4"), out.count("refused for another reason")), (1, 1, 1), out)

    def test_a_measurement_alone_compares_nothing(self):
        with self.assertRaises(SystemExit) as stop, contextlib.redirect_stderr(io.StringIO()) as why:
            check_embeddings.main(["--url", "http://127.0.0.1:1", "--rate-only", "--same-as", "x.json"])
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("--same-as", why.getvalue())

    def test_a_load_with_other_slots_or_another_format_is_no_evidence(self):
        for wrong in (["--slots", "1"], ["--precision", "bf16"]):
            status, out = self.run_against(False, *wrong)
            self.assertEqual((status, out.count("WRONG LOAD"), out.count("all equal")), (1, 1, 0), out)


if __name__ == "__main__":
    unittest.main()
