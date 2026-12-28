#!/usr/bin/env python3
"""Host tests of check_embeddings.py against a small stand-in server."""

import base64
import contextlib
import io
import json
import struct
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import check_embeddings


class Server(BaseHTTPRequestHandler):
    """Its vector is the sum of a text's ids; `placed`: also of the place of the text in the request."""
    placed = False

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        at, rows = 0, []
        for i, ids in enumerate(body["input"]):
            value = sum(ids) + len(body.get("pooling", "")) + (at if self.placed and len(ids) > 64 else 0)
            rows.append(dict(index=i, embedding=base64.b64encode(struct.pack("<f", value)).decode()))
            at += len(ids)
        data = json.dumps(dict(data=rows)).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass


class CheckEmbeddings(unittest.TestCase):
    def run_against(self, placed):
        server = ThreadingHTTPServer(("127.0.0.1", 0), type("S", (Server,), dict(placed=placed)))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                status = check_embeddings.main(["--url", f"http://127.0.0.1:{server.server_port}", "--orders", "2", "--clients", "4"])
        finally:
            server.shutdown()
            server.server_close()
        return status, out.getvalue()

    def test_vectors_that_do_not_depend_on_the_others_pass(self):
        status, out = self.run_against(False)
        self.assertEqual((status, out.count("all equal"), out.count("DIFFER")), (0, 15, 0), out)

    def test_a_vector_that_depends_on_its_place_is_named_by_its_length(self):
        status, out = self.run_against(True)
        self.assertEqual(status, 1)
        self.assertEqual(out.count("DIFFER"), 9, out)
        self.assertIn("last, together", out)
        self.assertNotIn("[64", out)


if __name__ == "__main__":
    unittest.main()
