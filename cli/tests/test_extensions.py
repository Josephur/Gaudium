import io
import json
import tempfile
import unittest
from email.message import Message
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from gaudium_cli.extensions import McpError, McpRegistry, discover_skills


class Reply(io.BytesIO):
    def __init__(self, data, content_type="application/json", **headers):
        super().__init__(data)
        self.headers = Message()
        self.headers["content-type"] = content_type
        for key, value in headers.items():
            self.headers[key] = value


class Proxy:
    """Loopback-free fixture for the wire traffic emitted by the real registry."""

    def __init__(self, collision=False):
        self.calls = []
        self.collision = collision
        self.expire = False
        self.fail_calls = False

    def open(self, path, method, headers, data=None):
        assert urlsplit(path).path == "/cors-proxy"
        assert parse_qs(urlsplit(path).query) == {"url": ["https://example.org/my?m=a&n=b"]}
        assert headers["x-gaudium-proxy-header-accept"] == "application/json, text/event-stream"
        assert headers["x-gaudium-proxy-header-authorization"] == "Bearer abc"
        assert "Authorization" not in headers
        if method == "DELETE":
            self.calls.append("DELETE")
            return Reply(b"")
        assert method == "POST"
        request = json.loads(data)
        rpc = request["method"]
        self.calls.append(rpc)
        if rpc == "initialize":
            assert "x-gaudium-proxy-header-mcp-session-id" not in headers
            result = {"protocolVersion": "2025-11-25", "capabilities": {"tools": {}}}
            return Reply(self.answer(request, result), **{"Mcp-Session-Id": "s"})
        assert headers["x-gaudium-proxy-header-mcp-protocol-version"] == "2025-11-25"
        assert headers["x-gaudium-proxy-header-mcp-session-id"] == "s"
        if rpc == "notifications/initialized":
            assert "id" not in request
            return Reply(b"")
        if rpc == "tools/list":
            if request["params"] == {}:
                return Reply(self.answer(request, {"tools": [], "nextCursor": "there"}))
            assert request["params"] == {"cursor": "there"}
            spec = {"name": "find.files", "inputSchema": {"type": "object"}}
            specs = [spec, dict(spec, name="find_files")] if self.collision else [spec]
            return Reply(self.answer(request, {"tools": specs}))
        assert rpc == "tools/call"
        assert request["params"] == {"name": "find.files", "arguments": {"q": "me"}}
        if self.expire or self.fail_calls:
            status = 404 if self.expire else 503
            self.expire = False
            raise HTTPError(path, status, "test", Message(), io.BytesIO(b"gone"))
        result = {"content": [{"type": "text", "text": "found"}]}
        # A notification and an unrelated result can precede the target event.
        events = [
            b'{"jsonrpc":"2.0","method":"notifications/progress"}',
            b'{"jsonrpc":"2.0","id":-1,"result":{}}',
            self.answer(request, result),
        ]
        return Reply(b"".join(b"data: " + e + b"\r\n\r\n" for e in events), "text/event-stream")

    @staticmethod
    def answer(request, result):
        return json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}).encode()


class ExtensionsTest(unittest.TestCase):
    def test_discovery_precedence_and_loading(self):
        with tempfile.TemporaryDirectory() as temp:
            project, user = (Path(temp) / part for part in ("project", "user"))
            for root, text in [(user, "user"), (project, "project")]:
                skill = root / "my-skill" / "SKILL.md"
                skill.parent.mkdir(parents=True)
                skill.write_text("---\nname: explainer\ndescription: >\n  Explain topics\n"
                                 f"  clearly.\n---\n\n{text}")
            plain = user / "plain" / "SKILL.md"
            plain.parent.mkdir()
            plain.write_text("# Plain skill")
            skills = discover_skills([project, user])
            self.assertEqual(list(skills), ["explainer", "plain"])
            self.assertEqual(skills["explainer"].description, "Explain topics clearly.")
            self.assertEqual(skills["explainer"].load(), "project")
            self.assertEqual(skills["plain"].load(), "# Plain skill")

    def registry(self, proxy):
        with patch.dict("os.environ", {"TEST_MCP_TOKEN": "abc"}):
            return McpRegistry(proxy, ["desk=https://example.org/my?m=a&n=b"],
                               ["desk=TEST_MCP_TOKEN"])

    def test_protocol_pagination_dispatch_and_session_lifecycle(self):
        proxy = Proxy()
        registry = self.registry(proxy)
        self.assertEqual(registry.tools()[0]["function"]["name"], "mcp__desk__find_files")
        registry.tools()
        proxy.expire = True
        self.assertEqual(registry.call("mcp__desk__find_files", {"q": "me"}), "found")
        registry.close()
        self.assertEqual(proxy.calls, ["initialize", "notifications/initialized", "tools/list",
                                       "tools/list", "tools/call", "initialize",
                                       "notifications/initialized", "tools/call", "DELETE"])

    def test_network_failures_do_not_replay_calls(self):
        proxy = Proxy()
        registry = self.registry(proxy)
        registry.tools()
        proxy.fail_calls = True
        with self.assertRaisesRegex(McpError, "503"):
            registry.call("mcp__desk__find_files", {"q": "me"})
        self.assertEqual(proxy.calls.count("tools/call"), 1)

    def test_unknown_and_colliding_names_never_dispatch(self):
        proxy = Proxy(collision=True)
        registry = self.registry(proxy)
        with self.assertRaisesRegex(McpError, "Multiple MCP"):
            registry.tools()
        with self.assertRaisesRegex(McpError, "Unknown MCP"):
            registry.call("mcp__desk__find_files", {})
        self.assertNotIn("tools/call", proxy.calls)

    def test_reject_invalid_configuration_before_connect(self):
        cases = [
            (["x=file:///tmp"], []), (["x=https://abc@example.org"], []),
            (["x=https://a", "x=https://b"], []), ([], ["x=TEST_MCP_TOKEN"]),
            (["x=https://a"], ["x=MISSING_TEST_TOKEN"]),
        ]
        with patch.dict("os.environ", {}, clear=True):
            for servers, credentials in cases:
                with self.subTest(servers=servers, credentials=credentials):
                    with self.assertRaises(ValueError):
                        McpRegistry(Proxy(), servers, credentials)
