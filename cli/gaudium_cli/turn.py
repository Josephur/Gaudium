"""Accumulate one user's chat turn and continue confirmed MCP calls."""

import json
from contextlib import closing
from uuid import uuid4

from .settings import DEFAULT_TOOL_ROUNDS


class TurnError(RuntimeError):
    """The model returned a turn that could not be continued."""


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


def _pending_review(messages):
    if len(messages) < 2:
        return False
    assistant, result = messages[-2:]
    calls = assistant.get("tool_calls", [])
    return (result.get("_checklist_review") is True and assistant["role"] == "assistant"
            and result["role"] == "tool" and len(calls) == 1
            and calls[0]["function"]["name"] == "todo_list"
            and result["tool_call_id"] == calls[0]["id"])


def _checklist_request(messages, open_ids, checklist, reviewing):
    # Keep the system prompt and saved tool outputs stable. Only the current
    # request receives a reminder beside the tool evidence it refers to.
    ids = ", ".join(str(i) for i in open_ids[:32])
    if len(open_ids) > 32:
        ids += ", … (use todo_list for all IDs)"
    note = (f"Shared checklist: open IDs {ids}. Use todo_check now for each step whose "
            "completion the tool results verify. Leave unrelated, blocked, or unverified work open.")
    content = messages[-1]["content"]
    if reviewing:
        content = checklist.command("list")  # may have changed before /continue
        note += (" The answer has already been displayed. Review it against the tool evidence. "
                 "Return all justified todo_check calls together, or finish without a call.")
    return [*messages[:-1], {**messages[-1], "content": content + "\n\n" + note}]


def _finish_review(messages, checkpoint):
    answer = {"role": "assistant", "content": messages[-2]["content"]}
    history = []
    for call, result in messages[-1].get("_review_checks", []):
        history.append({"role": "assistant", "content": "", "tool_calls": [call]})
        history.append({"role": "tool", "tool_call_id": call["id"], "content": result})
    messages[-2:] = [*history, answer]
    checkpoint()
    return answer["content"]


def _resumed_work(messages):
    # Tools available in the previous exchange can differ from those available
    # now. Look for completed calls in its history, including older checkpoints.
    worked = False
    calls = {}
    for message in messages:
        if message["role"] == "user":
            worked = False
            calls = {}
        elif message["role"] == "assistant":
            calls = {c["id"]: c["function"]["name"] for c in message.get("tool_calls", [])}
        elif message["role"] == "tool":
            name = calls.get(message["tool_call_id"])
            if name and not name.startswith("todo_"):
                content = message["content"]
                skipped = content in ("Tool call was skipped.", "The user declined this tool call.",
                                      "Tool call interrupted. Its outcome is unknown.")
                if not skipped and not content.startswith(("Unknown tool:", "Tool call failed:")):
                    worked = True
    return worked


def run_turn(client, messages, options, registry, confirm, display_factory, *, checkpoint=lambda: None,
             max_tool_rounds=DEFAULT_TOOL_ROUNDS, checklist=None):
    """Append complete rounds to messages. Return the final answer's text."""
    tools = registry.tools() if registry else []
    offered = {tool["function"]["name"] for tool in tools}
    take_diagnostics = getattr(registry, "take_diagnostics", None)
    reviewing = _pending_review(messages)
    worked = checklist is not None and _resumed_work(messages)
    rounds = 0
    while True:
        output = _Round()
        open_ids = checklist.open_ids() if checklist and "todo_check" in offered else []
        if reviewing and not open_ids:
            return _finish_review(messages, checkpoint)
        request = messages
        if open_ids and (worked or reviewing) and messages[-1]["role"] == "tool":
            request = _checklist_request(messages, open_ids, checklist, reviewing)
        # Review checkpoints are local metadata, including old ones in the
        # history if the user sent a new message after an interrupted review.
        request = [{k: v for k, v in m.items() if k not in ("_checklist_review", "_review_checks")}
                   if "_checklist_review" in m else m for m in request]
        selected = [t for t in tools if t["function"]["name"] == "todo_check"] if reviewing else tools
        display = display_factory()
        completed = False
        try:
            if reviewing and hasattr(display, "review_checklist"):
                display.review_checklist()
            with closing(client.stream(request, tools=selected, **options)) as chunks:
                for chunk in chunks:
                    output.add(chunk)
                    # The final answer has already streamed. Account for the
                    # extra request without printing a second answer or ghost.
                    if reviewing:
                        display.chunk({k: chunk[k] for k in ("usage", "timings") if k in chunk})
                    else:
                        display.chunk(chunk)
            message, calls = output.assemble()
            if calls and not tools:
                raise TurnError("Model requested a tool with no tools configured")
            completed = True
        finally:
            display.finish(completed=completed)
        if reviewing:
            # Only an explicit model check can change an open task. Repeating
            # one after interruption is idempotent. Persist each accepted call
            # before removing the pending review and restoring the final answer.
            for tool_call, (_, name, args) in zip(message.get("tool_calls", []), calls):
                if (name == "todo_check" and args.keys() == {"id"}
                        and type(args["id"]) is int and args["id"] in open_ids and confirm(name, args)):
                    result = registry.call(name, args)
                    messages[-1].setdefault("_review_checks", []).append((tool_call, result))
                    checkpoint()
            return _finish_review(messages, checkpoint)
        if not calls:
            reports = take_diagnostics(wait=1.0) if take_diagnostics else []
            if not reports:
                if worked and open_ids:
                    # Checkpoint the harness's real checklist read as a tool
                    # result. /continue can resume this one restricted request.
                    key = "checklist_review_" + uuid4().hex
                    message["tool_calls"] = [{"id": key, "type": "function", "function": {
                        "name": "todo_list", "arguments": "{}",
                    }}]
                    messages.extend([message, {"role": "tool", "tool_call_id": key, "_checklist_review": True,
                                               "content": checklist.command("list")}])
                    checkpoint()
                    reviewing = True
                    continue
                messages.append(message)
                checkpoint()
                return message["content"]
            _diagnostic_results(messages, reports, message)
            checkpoint()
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
                            if not name.startswith("todo_"):
                                worked = True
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
        rounds += 1
        if rounds >= max_tool_rounds:
            raise TurnError(f"Paused after {rounds} tool round{'s' if rounds != 1 else ''}. "
                            "Use /continue to resume, or /settings tool-rounds N to change the limit.")
