"""Accumulate one user's chat turn and continue confirmed MCP calls."""

import json
from contextlib import closing
from uuid import uuid4


class TurnError(RuntimeError):
    """The model returned a turn that could not be continued."""


_MAX_TOOL_ROUNDS = 8


class _Round:
    def __init__(self):
        self.content = []
        self.reasoning = []
        self.calls = {}
        self.finish = None

    def add(self, chunk):
        choices = chunk.get("choices", [])
        if not isinstance(choices, list) or len(choices) > 1:
            raise TurnError("Expected at most one choice per chat chunk")
        if not choices:
            return
        choice = choices[0]
        if not isinstance(choice, dict) or choice.get("index", 0) != 0:
            raise TurnError("Invalid chat choice")
        delta = choice.get("delta", {})
        if not isinstance(delta, dict):
            raise TurnError("Invalid chat delta")
        for key, parts in [("content", self.content), ("reasoning_content", self.reasoning)]:
            value = delta.get(key)
            if value is not None:
                if not isinstance(value, str):
                    raise TurnError(f"Invalid {key} delta")
                parts.append(value)
        calls = delta.get("tool_calls", [])
        if not isinstance(calls, list):
            raise TurnError("Invalid tool call delta")
        for call in calls:
            self.add_call(call)
        if choice.get("finish_reason") is not None:
            self.finish = choice["finish_reason"]

    def add_call(self, call):
        if not isinstance(call, dict):
            raise TurnError("Invalid tool call fragment")
        index = call.get("index")
        fn = call.get("function", {})
        if type(index) is not int or index < 0 or not isinstance(fn, dict):
            raise TurnError("Invalid tool call index or function")
        if call.get("type", "function") != "function":
            raise TurnError("Unsupported tool call type")
        current = self.calls.setdefault(index, {"id": "", "name": [], "arguments": []})
        if "id" in call:
            value = call["id"]
            if not isinstance(value, str) or current["id"] and value != current["id"]:
                raise TurnError("Inconsistent tool call ID")
            current["id"] = value
        for key in ("name", "arguments"):
            if key in fn:
                if not isinstance(fn[key], str):
                    raise TurnError(f"Invalid tool call {key}")
                current[key].append(fn[key])

    def assemble(self):
        if self.finish is None:
            raise TurnError("Chat stream ended without a finish reason")
        if self.finish == "cancelled":
            raise TurnError("Generation was cancelled by the server")
        if self.finish not in ("stop", "length", "tool_calls"):
            raise TurnError(f"Unrecognized finish reason: {self.finish}")
        if bool(self.calls) != (self.finish == "tool_calls"):
            raise TurnError(f"Incomplete tool request (finish reason {self.finish})")
        message = {"role": "assistant", "content": "".join(self.content)}
        parsed = []
        if self.calls:
            reasoning = "".join(self.reasoning)
            if reasoning:
                message["reasoning_content"] = reasoning
            message["tool_calls"] = []
            seen = set()
            for index in sorted(self.calls):
                call = self.calls[index]
                name = "".join(call["name"])
                if not call["id"] or call["id"] in seen or not name:
                    raise TurnError("Tool calls require unique IDs and function names")
                seen.add(call["id"])
                raw = "".join(call["arguments"]) or "{}"
                try:
                    arguments = json.loads(raw)
                except ValueError as exc:
                    raise TurnError(f"Malformed arguments for tool {name}") from exc
                if not isinstance(arguments, dict):
                    raise TurnError(f"Expected a JSON object for tool {name}")
                message["tool_calls"].append({
                    "id": call["id"], "type": "function", "function": {"name": name, "arguments": raw},
                })
                parsed.append((call["id"], name, arguments))
        return message, parsed


def _diagnostic_results(messages, reports, assistant):
    # The harness requested these reports automatically on save. Represent their replies
    # with the same tool and role as an explicit workspace_diagnostics call.
    assistant["tool_calls"] = []
    results = []
    for path, report in reports:
        key = "diag_" + uuid4().hex
        assistant["tool_calls"].append({
            "id": key, "type": "function", "function": {
                "name": "workspace_diagnostics", "arguments": json.dumps({"path": path}),
            },
        })
        results.append({"role": "tool", "tool_call_id": key, "content": report})
    messages.extend([assistant, *results])


def run_turn(client, messages, options, registry, confirm, display_factory, *, checkpoint=lambda: None):
    """Append complete rounds to messages. Return the final answer's text."""
    tools = registry.tools() if registry else []
    offered = {tool["function"]["name"] for tool in tools}
    take_diagnostics = getattr(registry, "take_diagnostics", None)
    for round_number in range(_MAX_TOOL_ROUNDS + 1):
        output = _Round()
        display = display_factory()
        completed = False
        try:
            with closing(client.stream(messages, tools=tools, **options)) as chunks:
                for chunk in chunks:
                    output.add(chunk)
                    display.chunk(chunk)
            message, calls = output.assemble()
            if calls and not tools:
                raise TurnError("Model requested a tool with no tools configured")
            if calls and round_number == _MAX_TOOL_ROUNDS:
                raise TurnError(f"Stopped after {_MAX_TOOL_ROUNDS} tool rounds")
            completed = True
        finally:
            display.finish(completed=completed)
        if not calls:
            reports = take_diagnostics(wait=1.0) if take_diagnostics else []
            if not reports:
                messages.append(message)
                checkpoint()
                return message["content"]
            _diagnostic_results(messages, reports, message)
            checkpoint()
            if round_number == _MAX_TOOL_ROUNDS:
                raise TurnError("Late workspace diagnostics arrived at the turn limit. Use /continue to resume.")
            continue

        # Reserve one result per ID before any side effect. If the user interrupts,
        # the next turn can reuse the conversation without an orphaned tool call.
        results = [{"role": "tool", "tool_call_id": call_id, "content": "Tool call was skipped."}
                   for call_id, _, _ in calls]
        messages.extend([message, *results])
        checkpoint()
        for (_, name, arguments), result in zip(calls, results):
            if name not in offered:
                result["content"] = f"Unknown tool: {name}"
            else:
                try:
                    approved = confirm(name, arguments)
                except (ValueError, RuntimeError, OSError) as exc:
                    result["content"] = f"Tool call failed: {exc}"
                else:
                    if approved:
                        # Persist the uncertain outcome before any external side effect.
                        result["content"] = "Tool call interrupted. Its outcome is unknown."
                        checkpoint()
                        try:
                            result["content"] = registry.call(name, arguments)
                        except (ValueError, RuntimeError, OSError) as exc:
                            result["content"] = f"Tool call failed: {exc}"
                    else:
                        result["content"] = "The user declined this tool call."
            checkpoint()
        if take_diagnostics:
            reports = take_diagnostics(wait=0.0)
            if reports:
                _diagnostic_results(messages, reports, {"role": "assistant", "content": ""})
                checkpoint()
