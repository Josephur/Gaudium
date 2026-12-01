import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

from gaudium_cli.lsp import LspError, LspHub


# A process with its own framing code and an exchange log. It deliberately publishes a
# stale version and an unrelated document before delivering the current diagnostic.
_SERVER = r'''
import json, sys, time
from pathlib import Path
mode = sys.argv[1]
def send(**fields):
    raw = json.dumps(dict(jsonrpc="2.0", **fields)).encode()
    sys.stdout.buffer.write(b"Content-Length: " + str(len(raw)).encode() + b"\r\n\r\n" + raw)
    sys.stdout.buffer.flush()
def report(uri, version, items):
    send(method="textDocument/publishDiagnostics", params={"uri":uri,"version":version,"diagnostics":items})
while True:
    line = sys.stdin.buffer.readline()
    if not line:
        break
    length = int(line.partition(b":")[2])
    assert sys.stdin.buffer.readline() == b"\r\n"
    m = json.loads(sys.stdin.buffer.read(length))
    with Path("events.jsonl").open("a") as output:
        print(json.dumps(m), file=output)
    method, params, key = m.get("method"), m.get("params"), m.get("id")
    if method == "initialize":
        if mode == "slow":
            time.sleep(5)
        cap = {"textDocumentSync":{"openClose":True,"change":2,"save":{"includeText":True}}}
        if mode == "pull":
            cap["diagnosticProvider"] = {"identifier":"lint"}
        send(id=key, result={"capabilities":cap})
    elif method == "initialized":
        send(id=42, method="workspace/configuration", params={"items":[{"section":"lint.level"}]})
    elif method in ["textDocument/didOpen", "textDocument/didChange"]:
        doc = params["textDocument"]
        uri, version = doc["uri"], doc["version"]
        report("file:///other", version, [{"message":"foreign"}])
        report(uri, version - 1, [{"message":"stale"}])
        if mode == "push":
            time.sleep(0.1)
            report(uri, version, [] if version == 2 else [{"message":"current"}])
    elif method == "textDocument/diagnostic":
        assert params["identifier"] == "lint"
        send(id=key, result={"kind":"full", "items":[{"message":"pulled"}]})
    elif method == "shutdown":
        send(id=key, result=None)
    elif method == "exit":
        break
'''


class LspTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.script = self.root / "language server.py"
        self.script.write_text(_SERVER)

    def hub(self, mode, timeout=2):
        command = json.dumps([sys.executable, str(self.script), mode])
        config = self.root / "lsp.toml"
        config.write_text(f'[[server]]\nname="Lint"\ncommand={command}\nsuffixes=[".test"]\n'
                          'language_id="test"\ninitialization_options={opt=2}\nsettings={lint={level=4}}\n')
        hub = LspHub(self.root, config, timeout=timeout)
        self.addCleanup(hub.close)
        return hub

    def test_push_wait_late_report_and_incremental_utf16_edit(self):
        hub = self.hub("push")
        self.assertEqual(hub.status(), ["Lint · idle"])
        self.assertIsNone(hub.check("unmatched.log", "test"))
        self.assertFalse((self.root / "events.jsonl").exists())
        path = self.root / "test file.test"
        self.assertIsNone(hub.check(path, "x\r\n😀", wait=0))
        deadline = time.monotonic() + 2
        while hub.latest(path) is None and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertEqual(hub.latest(path), [{"message": "current"}])
        self.assertEqual(hub.status(), ["Lint · ready"])
        self.assertEqual(hub.check(path, "fixed\n", wait=2), [])
        hub.close()
        events = [json.loads(line) for line in (self.root / "events.jsonl").read_text().splitlines()]
        self.assertEqual(events[0]["params"]["initializationOptions"], {"opt": 2})
        self.assertIn({"id": 42, "jsonrpc": "2.0", "result": [4]}, events)
        methods = {msg["method"]: msg["params"] for msg in events if "method" in msg}
        self.assertEqual(methods["textDocument/didChange"]["contentChanges"], [{
            "range": {"start": {"line": 0, "character": 0}, "end": {"line": 1, "character": 2}},
            "text": "fixed\n",
        }])
        self.assertEqual(methods["textDocument/didSave"]["text"], "fixed\n")
        self.assertEqual(methods["textDocument/didOpen"]["textDocument"]["uri"], path.as_uri())
        self.assertIn("shutdown", methods)
        self.assertIn("exit", methods)

    def test_pull(self):
        hub = self.hub("pull")
        self.assertEqual(hub.check("a.test", "", wait=2), [{"message": "pulled"}])

    def test_timeout_is_bounded_and_unsuited_paths_stay_outside(self):
        hub = self.hub("slow", timeout=0.05)
        with self.assertRaisesRegex(ValueError, "workspace"):
            hub.check("../outside.test", "x")
        start = time.monotonic()
        with self.assertRaisesRegex(LspError, "timed out"):
            hub.check("x.test", "")
        self.assertLess(time.monotonic() - start, 2)
        self.assertFalse(hub.servers)
