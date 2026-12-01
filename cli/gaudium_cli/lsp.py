"""Lazy workspace language servers and versioned push/pull diagnostics over stdio."""

import json
import os
import subprocess
import tomllib
from pathlib import Path
from queue import Full, Queue
from threading import Condition, Thread


class LspError(RuntimeError):
    """A configured language server could not complete an exchange."""


def _packet(stream):
    size = None
    for _ in range(32):
        line = stream.readline(8193)
        if not line:
            raise EOFError("closed its output")
        if len(line) > 8192:
            raise ValueError("oversized header")
        if line in (b"\r\n", b"\n"):
            break
        key, _, value = line.partition(b":")
        if key.lower() == b"content-length":
            size = int(value.strip())
    if size is None or not 0 < size <= 32 * 1024 * 1024:
        raise ValueError("invalid Content-Length")
    raw = stream.read(size)
    if len(raw) != size:
        raise EOFError("incomplete response")
    message = json.loads(raw)
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        raise ValueError("invalid JSON-RPC message")
    return message


def _section(settings, key):
    value = settings
    for part in key.split(".") if key else []:
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def _end_position(text):
    # The client negotiates UTF-16 positions. CRLF and lone CR each end one line.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return {"line": text.count("\n"), "character": len(text.rsplit("\n", 1)[-1].encode("utf-16-le")) // 2}


class _Server:
    def __init__(self, spec, root, timeout):
        self.spec = spec
        self.folder = {"name": root.name, "uri": root.as_uri()}
        self.timeout = timeout
        self.condition = Condition()
        self.dead = None
        self.serial = 0
        self.replies = {}
        self.pulls = {}
        self.documents = {}
        self.reports = {}
        self.outgoing = Queue(maxsize=128)
        self.capabilities = None
        try:
            self.process = subprocess.Popen(spec["command"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=subprocess.DEVNULL, cwd=root)
        except (OSError, ValueError) as exc:
            raise LspError(f"Cannot start {spec['name']}: {exc}") from exc
        self.reader = Thread(target=self._read, daemon=True)
        self.writer = Thread(target=self._write, daemon=True)
        self.reader.start()
        self.writer.start()
        try:
            result = self.request("initialize", {
                "processId": os.getpid(), "rootUri": self.folder["uri"], "workspaceFolders": [self.folder],
                "initializationOptions": spec.get("initialization_options", {}),
                "capabilities": {
                    "general": {"positionEncodings": ["utf-16"]},
                    "workspace": {"configuration": True, "workspaceFolders": True},
                    "textDocument": {
                        "synchronization": {"didSave": True},
                        "publishDiagnostics": {"versionSupport": True},
                        "diagnostic": {"dynamicRegistration": False, "relatedDocumentSupport": False},
                    },
                },
            }, timeout)
            if not isinstance(result, dict) or not isinstance(result.get("capabilities"), dict):
                raise LspError(f"{spec['name']} returned invalid initialization capabilities")
            self.capabilities = result["capabilities"]
            if self.capabilities.get("positionEncoding", "utf-16") != "utf-16":
                raise LspError(f"{spec['name']} selected an unsupported position encoding")
            self.notify("initialized", {})
            if "settings" in spec:
                self.notify("workspace/didChangeConfiguration", {"settings": spec["settings"]})
        except BaseException:
            self.close()
            raise

    def _fail(self, exc):
        with self.condition:
            self.dead = f"{self.spec['name']}: {exc}"
            self.condition.notify_all()

    def _write(self):
        try:
            with self.process.stdin as stream:
                while True:
                    message = self.outgoing.get()
                    if message is None:
                        return
                    stream.write(message)
                    stream.flush()
        except OSError as exc:
            self._fail(exc)

    def _read(self):
        try:
            with self.process.stdout as stream:
                while True:
                    message = _packet(stream)
                    with self.condition:
                        self._receive(message)
                        self.condition.notify_all()
        except (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError, LspError) as exc:
            self._fail(exc)

    def _receive(self, message):
        method = message.get("method")
        params = message.get("params", {})
        key = message.get("id")
        if method is None:
            if key in self.pulls:
                uri, version = self.pulls.pop(key)
                result = message.get("result", {})
                if isinstance(result, dict) and result.get("kind") == "full":
                    self._report(uri, version, result.get("items"))
            elif key in self.replies:
                self.replies[key] = message
        elif key is not None:
            if method == "workspace/configuration":
                items = params["items"]
                reply = {"result": [_section(self.spec.get("settings", {}), item.get("section")) for item in items]}
            elif method == "workspace/workspaceFolders":
                reply = {"result": [self.folder]}
            else:
                reply = {"error": {"code": -32601, "message": f"Unsupported request: {method}"}}
            self.send({"id": key, **reply})
        elif method == "textDocument/publishDiagnostics":
            self._report(params.get("uri"), params.get("version"), params.get("diagnostics"))

    def _report(self, uri, version, diagnostics):
        doc = self.documents.get(uri)
        if not doc or (version is not None and version != doc[0]):
            return
        if isinstance(diagnostics, list) and all(isinstance(d, dict) and isinstance(d.get("message"), str)
                                                  for d in diagnostics):
            self.reports[uri] = diagnostics

    def send(self, message):
        if self.dead is not None:
            raise LspError(self.dead)
        raw = json.dumps({"jsonrpc": "2.0", **message}, ensure_ascii=False, allow_nan=False).encode()
        try:
            self.outgoing.put_nowait(f"Content-Length: {len(raw)}\r\n\r\n".encode() + raw)
        except Full as exc:
            raise LspError(f"{self.spec['name']} stopped reading requests") from exc

    def notify(self, method, params):
        self.send({"method": method, "params": params})

    def request(self, method, params, timeout):
        with self.condition:
            self.serial += 1
            key = self.serial
            self.replies[key] = None
            try:
                self.send({"id": key, "method": method, "params": params})
                self.condition.wait_for(lambda: self.replies[key] is not None or self.dead, timeout)
                message = self.replies[key]
                if message is None:
                    raise LspError(self.dead or f"{self.spec['name']} timed out on {method}")
                if "error" in message:
                    raise LspError(f"{self.spec['name']} rejected {method}: {message['error']}")
                return message.get("result")
            finally:
                del self.replies[key]

    def check(self, uri, text, saved, wait):
        sync = self.capabilities.get("textDocumentSync", 0)
        if isinstance(sync, int):
            sync = {"openClose": sync != 0, "change": sync}
        if not isinstance(sync, dict):
            raise LspError(f"{self.spec['name']} returned an invalid textDocumentSync capability")
        pull = self.capabilities.get("diagnosticProvider")
        with self.condition:
            previous = self.documents.get(uri)
            changed = previous is None or previous[1] != text
            version = (previous[0] if previous else 0) + int(changed)
            if changed:
                self.reports.pop(uri, None)
                self.documents[uri] = (version, text)
                doc = {"uri": uri, "version": version}
                if previous is None and sync.get("openClose"):
                    self.notify("textDocument/didOpen", {"textDocument": {
                        **doc, "languageId": self.spec["language_id"], "text": text}})
                elif previous and sync.get("change"):
                    delta = {"text": text}
                    if sync["change"] == 2:
                        delta["range"] = {"start": {"line": 0, "character": 0}, "end": _end_position(previous[1])}
                    self.notify("textDocument/didChange", {"textDocument": doc, "contentChanges": [delta]})
            if saved and sync.get("save") is not False and sync.get("save") is not None:
                params = {"textDocument": {"uri": uri}}
                if isinstance(sync["save"], dict) and sync["save"].get("includeText"):
                    params["text"] = text
                self.notify("textDocument/didSave", params)
            if isinstance(pull, dict) and (changed or uri not in self.reports):
                self.pulls = {key: target for key, target in self.pulls.items() if target[0] != uri}
                self.serial += 1
                self.pulls[self.serial] = (uri, version)
                params = {"textDocument": {"uri": uri}}
                if "identifier" in pull:
                    params["identifier"] = pull["identifier"]
                self.send({"id": self.serial, "method": "textDocument/diagnostic", "params": params})
            self.condition.wait_for(lambda: uri in self.reports or self.dead, wait)
            if self.dead:
                raise LspError(self.dead)
            return self.reports.get(uri)

    def close(self):
        process = self.process
        if process.poll() is None:
            try:
                if self.capabilities is not None and self.dead is None:
                    self.request("shutdown", None, min(self.timeout, 0.5))
                    self.notify("exit", None)
                    process.wait(timeout=0.5)
            except (LspError, OSError, subprocess.TimeoutExpired):
                pass
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        # Stop a writer idle on the queue. A full queue means it will see the closed pipe.
        try:
            self.outgoing.put_nowait(None)
        except Full:
            pass
        self.reader.join(timeout=0.5)
        self.writer.join(timeout=0.5)


class LspHub:
    def __init__(self, root, config_path=None, *, timeout=5.0):
        self.root = Path(root).resolve()
        self.timeout = timeout
        self.specs = {}
        self.servers = {}
        if config_path is None:
            return
        with Path(config_path).expanduser().open("rb") as file:
            entries = tomllib.load(file).get("server")
        if not isinstance(entries, list) or not entries:
            raise ValueError("LSP configuration requires one or more [[server]] tables")
        names = set()
        for spec in entries:
            if not isinstance(spec, dict):
                raise LspError("Expected an LSP [[server]] table")
            for key in ("name", "language_id"):
                if not isinstance(spec.get(key), str) or not spec[key]:
                    raise ValueError(f"LSP server requires {key}")
            for key in ("command", "suffixes"):
                values = spec.get(key)
                if not isinstance(values, list) or not values or not all(isinstance(v, str) and v for v in values):
                    raise ValueError(f"LSP {key} must be a nonempty array of strings")
            for key in ("settings", "initialization_options"):
                if key in spec and not isinstance(spec[key], dict):
                    raise ValueError(f"LSP {key} must be a table")
            if spec["name"] in names:
                raise ValueError(f"Duplicate LSP server name: {spec['name']}")
            names.add(spec["name"])
            for suffix in spec["suffixes"]:
                if not suffix.startswith(".") or suffix in self.specs:
                    raise ValueError(f"Invalid or duplicate LSP suffix: {suffix}")
                self.specs[suffix] = spec

    def _match(self, path):
        path = (self.root / path).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("LSP document must be in the workspace")
        spec = next((self.specs[s] for s in sorted(self.specs, key=len, reverse=True)
                     if path.name.endswith(s)), None)
        return path.as_uri(), spec

    def check(self, path, text, *, saved=True, wait=0.4):
        uri, spec = self._match(path)
        if spec is None:
            return None
        name = spec["name"]
        if name not in self.servers:
            self.servers[name] = _Server(spec, self.root, self.timeout)
        try:
            return self.servers[name].check(uri, text, saved, wait)
        except LspError:
            self.servers.pop(name).close()
            raise

    def supports(self, path):
        """Whether configuration assigns this document to a language server."""
        _, spec = self._match(path)
        return spec is not None

    def latest(self, path):
        """Last published or pulled report for this document. None means no report yet."""
        return self.wait_latest(path, 0)

    def wait_latest(self, path, timeout):
        """Wait for the last submitted edit's diagnostics without sending another request."""
        uri, spec = self._match(path)
        server = self.servers.get(spec["name"]) if spec else None
        if server is None:
            return None
        with server.condition:
            server.condition.wait_for(lambda: uri in server.reports or server.dead, timeout)
            return server.reports.get(uri)

    def status(self):
        """Configured server names and their current process state."""
        rows = []
        for name in dict.fromkeys(spec["name"] for spec in self.specs.values()):
            server = self.servers.get(name)
            state = "idle" if server is None else "exited" if server.dead else "ready"
            rows.append(f"{name} · {state}")
        return rows

    def close(self):
        for server in self.servers.values():
            server.close()
        self.servers.clear()
