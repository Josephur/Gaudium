"""Run the composer and streaming footer together across a real pseudo-terminal."""
import json
import os
import pty
import select
import subprocess
import sys
import tempfile
import termios
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import gaudium_cli


class LayoutIntegrationTest(unittest.TestCase):
    def test_multiline_submission_has_feedback_before_and_during_stream(self):
        received = []
        allow_reasoning = threading.Event()
        allow_answer = threading.Event()

        class Server(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ghost_drafts":{"enabled":true}}')

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append(request["messages"][-1]["content"])
                # Hold even the HTTP headers until the client has painted its waiting footer.
                if not allow_reasoning.wait(8):
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"reasoning_content":"private thought"}}],'
                                 b'"gaudium_ghost":{"draft":{"tokens":["hidden draft"]}}}\n\n')
                self.wfile.flush()
                if allow_answer.wait(8):
                    self.wfile.write(b'data: {"choices":[{"delta":{"content":"First answer line.\\n'
                                     b'Second answer line."},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')

        server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.addCleanup(allow_answer.set)
        self.addCleanup(allow_reasoning.set)
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        # tcsetwinsize was added in Python 3.11, the oldest supported client runtime.
        termios.tcsetwinsize(slave, (24, 120))
        config = tempfile.TemporaryDirectory()
        self.addCleanup(config.cleanup)
        env = {**os.environ, "XDG_CONFIG_HOME": config.name, "TERM": "xterm-256color", "PROMPT_TOOLKIT_NO_CPR": "1",
               "PYTHONPATH": os.path.dirname(os.path.dirname(gaudium_cli.__file__))}
        cmd = [sys.executable, "-m", "gaudium_cli", "--url", f"http://127.0.0.1:{server.server_port}",
               "--ephemeral"]
        with subprocess.Popen(cmd, stdin=slave, stdout=slave, stderr=slave, env=env) as process:
            output = bytearray()
            def read_until(marker, start=0):
                deadline = time.monotonic() + 5
                while marker not in output[start:]:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not select.select([master], [], [], remaining)[0]:
                        self.fail(f"Missing {marker!r}; last terminal bytes: {bytes(output[-512:])!r}")
                    output.extend(os.read(master, 65536))

            try:
                # The editor enables bracketed paste once its terminal input is ready.
                read_until(b"\x1b[?2004h")
                submitted = len(output)
                text = "First line.\nSecond line."
                os.write(master, b"\x1b[200~" + text.encode() + b"\x1b[201~\r")
                read_until(b"Waiting for server", submitted)
                busy = output[submitted:]
                self.assertIn("❯".encode(), busy)
                self.assertIn(b"Reply in progress", busy)
                self.assertGreaterEqual(busy.count(("─" * 90).encode()), 2)
                allow_reasoning.set()
                read_until(b"Thinking (reasoning hidden)")
                self.assertNotIn(b"private thought", output)
                self.assertNotIn(b"hidden draft", output)
                allow_answer.set()
                read_until(b"Second answer line.")
                self.assertIn(b"First answer line.", output)
                self.assertEqual(received, [text])
            finally:
                process.terminate()
                process.wait(timeout=3)
