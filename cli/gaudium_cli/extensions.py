"""Local Markdown skills and Streamable HTTP tools through Gaudium's MCP proxy."""

import json
import os
import re
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit

from .transport import TransportError, sse_data


def default_skill_roots() -> list[Path]:
    config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return [
        Path.cwd() / ".gaudium" / "skills",
        Path.cwd() / ".agents" / "skills",
        Path.cwd() / ".claude" / "skills",
        config / "gaudium" / "skills",
    ]


def _skill_header(file):
    # Only name and description are consumed. Other front matter stays opaque.
    if file.readline().rstrip() != "---":
        file.seek(0)
        return {}
    fields = {}
    key = ""
    for line in file:
        if line.rstrip() == "---":
            return fields
        if line[:1].isspace() and key:
            fields[key] += " " + line.strip()
            continue
        key, _, value = line.partition(":")
        if key in {"name", "description"}:
            value = value.strip()
            fields[key] = "" if value in {">", "|", ">-", "|-"} else value.strip("\"'")
        else:
            key = ""
    file.seek(0)
    return {}


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    path: Path

    def load(self) -> str:
        try:
            with self.path.open(encoding="utf-8-sig") as file:
                _skill_header(file)
                body = file.read().strip()
        except (OSError, UnicodeError) as exc:
            raise ValueError(f"Cannot read skill {self.name}: {exc}") from exc
        if not body:
            raise ValueError(f"Skill {self.name} has no instructions")
        return body


def discover_skills(roots=None) -> dict[str, Skill]:
    """Find immediate SKILL.md packages, with the first root winning a name clash."""
    found = {}
    for root in default_skill_roots() if roots is None else roots:
        for path in sorted(Path(root).expanduser().glob("*/SKILL.md")):
            if not path.is_file():
                continue
            try:
                with path.open(encoding="utf-8-sig") as file:
                    header = _skill_header(file)
            except (OSError, UnicodeError):
                continue
            name = header.get("name", path.parent.name).strip()
            if re.fullmatch(r"[\w.-]+", name, re.ASCII):
                found.setdefault(name, Skill(name, header.get("description", "").strip(), path))
    return found


class McpError(RuntimeError):
    """An MCP exchange could not complete."""


class _ExpiredSession(McpError):
    pass


_PROTOCOL = "2025-06-18"
_PROTOCOLS = {_PROTOCOL, "2025-11-25", "2025-03-26"}
_MAX_REPLY = 8 * 1024 * 1024


def _reply(response, request_id):
    if response.headers.get_content_type() == "text/event-stream":
        messages = (json.loads(data) for data in sse_data(response) if data.strip())
    else:
        raw = response.read(_MAX_REPLY + 1)
        if len(raw) > _MAX_REPLY:
            raise McpError("MCP reply exceeds 8 MiB")
        messages = [json.loads(raw)]
    for message in messages:
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            raise McpError("Malformed MCP reply")
        if type(message.get("id")) is not int or message["id"] != request_id or "method" in message:
            continue
        if "error" in message:
            error = message["error"]
            detail = error.get("message", "RPC error") if isinstance(error, dict) else "RPC error"
            raise McpError(str(detail))
        if not isinstance(message.get("result"), dict):
            raise McpError("MCP reply is missing a result object")
        return message["result"]
    raise McpError("MCP response ended without the requested reply")


class _Session:
    def __init__(self, client, name, target, token):
        self.client = client
        self.name = name
        self.path = "/cors-proxy?" + urlencode({"url": target})
        self.token = token
        self.session_id = None
        self.version = None
        self.has_tools = False
        self.request_id = 0

    def headers(self):
        forwarded = {"accept": "application/json, text/event-stream", "content-type": "application/json"}
        if self.token:
            forwarded["authorization"] = f"Bearer {self.token}"
        if self.version:
            forwarded["mcp-protocol-version"] = self.version
        if self.session_id:
            forwarded["mcp-session-id"] = self.session_id
        headers = {f"x-gaudium-proxy-header-{key}": value for key, value in forwarded.items()}
        headers["Content-Type"] = "application/json"
        return headers

    def exchange(self, method, params=None, *, notify=False):
        body = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            body["params"] = params
        if not notify:
            self.request_id += 1
            body["id"] = self.request_id
        try:
            with self.client.open(self.path, method="POST", data=json.dumps(body).encode(),
                                  headers=self.headers()) as response:
                if notify:
                    return {}
                result = _reply(response, self.request_id)
                if method == "initialize":
                    session_id = response.headers.get("mcp-session-id")
                    if session_id and not re.fullmatch(r"[!-~]+", session_id):
                        raise McpError("Invalid MCP session header")
                    self.session_id = session_id
                return result
        except HTTPError as exc:
            with exc:
                if exc.code == 404 and self.session_id:
                    raise _ExpiredSession("MCP session expired") from exc
                raw = exc.read(2048).decode("utf-8", "replace").strip()
                raise McpError(f"{self.name} {method}: HTTP {exc.code} {raw}") from exc
        except (OSError, ValueError, EOFError, HTTPException, TransportError) as exc:
            raise McpError(f"{self.name} {method}: {exc}") from exc

    def initialize(self):
        self.session_id = self.version = None
        result = self.exchange("initialize", {
            "protocolVersion": _PROTOCOL,
            "capabilities": {},
            "clientInfo": {"name": "gaudium-cli", "version": "1"},
        })
        try:
            version = result.get("protocolVersion")
            if not isinstance(version, str) or version not in _PROTOCOLS:
                raise McpError(f"{self.name} returned an unsupported MCP protocol version")
            self.version = version
            caps = result.get("capabilities")
            self.has_tools = isinstance(caps, dict) and isinstance(caps.get("tools"), dict)
            self.exchange("notifications/initialized", notify=True)
        except (McpError, KeyboardInterrupt):
            self.close()
            raise

    def rpc(self, method, params):
        try:
            return self.exchange(method, params)
        except _ExpiredSession:
            self.initialize()
            return self.exchange(method, params)

    def list_tools(self):
        if self.version is None:
            self.initialize()
        if not self.has_tools:
            return
        params = {}
        cursors = set()
        for _ in range(64):
            page = self.rpc("tools/list", params)
            if not isinstance(page.get("tools"), list):
                raise McpError(f"{self.name} returned an invalid tools list")
            yield from page["tools"]
            cursor = page.get("nextCursor")
            if cursor is None or cursor == "":
                return
            if not isinstance(cursor, str) or cursor in cursors:
                raise McpError(f"{self.name} returned an invalid tools cursor")
            cursors.add(cursor)
            params = {"cursor": cursor}
        raise McpError(f"{self.name} returned more than 64 tool pages")

    def close(self):
        if self.session_id:
            try:
                with self.client.open(self.path, method="DELETE", headers=self.headers()):
                    pass
            except HTTPError as exc:
                exc.close()
            except (OSError, ValueError, HTTPException):
                pass
        self.session_id = self.version = None


def _assignments(entries, label):
    values = {}
    for entry in entries:
        name, sep, value = entry.partition("=")
        if not sep or not value or not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            raise ValueError(f"{label} expects NAME=VALUE")
        if name in values:
            raise ValueError(f"Duplicate {label} for {name}")
        values[name] = value
    return values


class McpRegistry:
    def __init__(self, client, entries, token_envs=()):
        self.sessions = []
        self._routes = {}
        self._definitions = None
        endpoints = _assignments(entries, "MCP server")
        credentials = _assignments(token_envs, "MCP token environment variable")
        if credentials.keys() - endpoints.keys():
            raise ValueError("MCP token environment variable names an unconfigured server")
        for name, target in endpoints.items():
            parsed = urlsplit(target)
            if (parsed.scheme not in {"https", "http"} or not parsed.hostname
                    or parsed.username is not None or parsed.fragment):
                raise ValueError(f"MCP server {name} requires an HTTP(S) URL without userinfo or fragment")
            token = None
            if name in credentials:
                token = os.environ.get(credentials[name])
                if not token or not re.fullmatch(r"[!-~]+", token):
                    raise ValueError(f"MCP token environment variable for {name} is unset or invalid")
            self.sessions.append(_Session(client, name, target, token))

    def tools(self) -> list[dict]:
        if self._definitions is not None:
            return self._definitions
        definitions = []
        routes = {}
        for server in self.sessions:
            for spec in server.list_tools():
                if not isinstance(spec, dict):
                    raise McpError(f"Invalid tool definition from {server.name}")
                name, schema = spec.get("name"), spec.get("inputSchema")
                if not isinstance(name, str) or not name or not isinstance(schema, dict):
                    raise McpError(f"Invalid tool definition from {server.name}")
                alias = "mcp__" + server.name + "__" + re.sub(r"[^a-zA-Z0-9_-]", "_", name)
                if alias in routes:
                    raise McpError(f"Multiple MCP tools map to {alias}")
                routes[alias] = (server, name)
                function = {"name": alias, "parameters": schema}
                if isinstance(spec.get("description"), str):
                    function["description"] = spec["description"]
                definitions.append({"type": "function", "function": function})
        self._definitions = definitions
        self._routes = routes
        return definitions

    def call(self, name, arguments) -> str:
        if name not in self._routes:
            raise McpError(f"Unknown MCP tool {name}")
        if not isinstance(arguments, dict):
            raise McpError("Tool arguments must be a JSON object")
        server, remote_name = self._routes[name]
        result = server.rpc("tools/call", {"name": remote_name, "arguments": arguments})
        parts = []
        content = result.get("content", [])
        if not isinstance(content, list):
            raise McpError("Invalid MCP tool content")
        for item in content:
            if not isinstance(item, dict):
                raise McpError("Invalid MCP tool content")
            if item.get("type") == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif item.get("type") == "resource" and isinstance(item.get("resource"), dict):
                resource = item["resource"]
                parts.append(str(resource.get("text", resource.get("uri", "[resource]"))))
            elif item.get("type") == "resource_link":
                parts.append(str(item.get("uri", "")))
            else:
                parts.append(f"[{item.get('type', 'unknown')} content]")
        if "structuredContent" in result:
            parts.append(json.dumps(result["structuredContent"], ensure_ascii=False))
        body = "\n".join(parts)
        return ("Tool error: " if result.get("isError") else "") + body

    def close(self):
        for session in self.sessions:
            session.close()
        self._definitions = None
        self._routes.clear()
