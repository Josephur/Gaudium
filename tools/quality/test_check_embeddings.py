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
        if any(min(ids) < 0 or len(ids) > self.limit for ids in body["input"]):
            return self.answer(400, dict(error="wrong input"))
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
        threading.Thread(target=server.serve_forever, daemon=True).start()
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
            self.assertIn("4097 tokens: HTTP 400", out)
            status, out = self.run_against(False, "--slots", "16", "--long", "2048", "--rate", "--same-as", one, "--out", many)
            self.assertEqual((status, out.count("against the other load"), out.count("rate:")), (0, 4, 3), out)
            with open(many) as f:
                record = json.load(f)
            self.assertEqual((record["passed"], record["plan"]["context"]["slots"], len(record["vectors"]["mean"])), (True, 16, 48))
            # every vector of the other load is another one
            status, out = self.run_against(False, "--same-as", one, shift=1)
            self.assertEqual((status, out.count("DIFFER")), (1, 3), out)

    def test_a_load_with_other_slots_or_another_format_is_no_evidence(self):
        for wrong in (["--slots", "1"], ["--precision", "bf16"]):
            status, out = self.run_against(False, *wrong)
            self.assertEqual((status, out.count("WRONG LOAD"), out.count("all equal")), (1, 1, 0), out)


if __name__ == "__main__":
    unittest.main()
