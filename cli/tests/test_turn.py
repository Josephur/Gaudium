import copy
import unittest
from unittest.mock import Mock, patch

from gaudium_cli.extensions import McpError
from gaudium_cli.toolbox import Toolbox
from gaudium_cli.transport import TransportError
from gaudium_cli.turn import TurnError, run_turn


def chunk(*, finish=None, **delta):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def header(index, name="get", raw="{}", call_id=None):
    return {"index": index, "id": call_id or f"call{index}", "type": "function",
            "function": {"name": name, "arguments": raw}}


class FakeClient:
    def __init__(self, *rounds):
        self.rounds = iter(rounds)
        self.requests = []

    def stream(self, messages, **options):
        self.requests.append((copy.deepcopy(messages), options))
        for item in next(self.rounds):
            if isinstance(item, BaseException):
                raise item
            yield item


class Tools:
    def __init__(self, *results):
        self.results = iter(results)
        self.called = []

    def tools(self):
        return [{"type": "function", "function": {"name": "get", "parameters": {"type": "object"}}}]

    def call(self, name, arguments):
        self.called.append((name, arguments))
        result = next(self.results)
        if isinstance(result, BaseException):
            raise result
        return result


class Display:
    def chunk(self, value):
        pass

    def finish(self, *, completed):
        self.completed = completed


class TurnTest(unittest.TestCase):
    def setUp(self):
        self.messages = [{"role": "user", "content": "question"}]
        self.display = Display()
        self.tools = None

    def chat(self, client, confirm=lambda *args: True):
        return run_turn(client, self.messages, {"ghost": True}, self.tools,
                        confirm, lambda: self.display)

    def test_two_calls_with_interleaved_fragments_and_continuation(self):
        self.tools = Tools("first result", "second result")
        client = FakeClient([
            chunk(content="Checking. ", reasoning_content="Need evidence."),
            {"gaudium_ghost": {"draft": {"tokens": ["guess"]}}},
            chunk(tool_calls=[header(1, name="g", raw="{"), header(0, raw='{"n":')]),
            chunk(tool_calls=[{"index": 0, "function": {"arguments": "1}"}},
                              {"index": 1, "function": {"name": "et", "arguments": '"n":2}'}}]),
            chunk(finish="tool_calls"),
        ], [chunk(content="Done", finish="stop")])
        self.assertEqual(self.chat(client), "Done")
        self.assertEqual(self.tools.called, [("get", {"n": 1}), ("get", {"n": 2})])
        sent, options = client.requests[1]
        self.assertEqual(options, {"ghost": True, "tools": self.tools.tools()})
        self.assertEqual(sent[1]["content"], "Checking. ")
        self.assertEqual(sent[1]["reasoning_content"], "Need evidence.")
        self.assertEqual(sent[1]["tool_calls"][0]["function"]["arguments"], '{"n":1}')
        self.assertEqual(sent[2:], [
            {"role": "tool", "tool_call_id": "call0", "content": "first result"},
            {"role": "tool", "tool_call_id": "call1", "content": "second result"},
        ])
        self.assertEqual(self.messages[-1], {"role": "assistant", "content": "Done"})

    def test_declined_unknown_and_failed_tools_return_correlated_results(self):
        self.tools = Tools(McpError("server refused"))
        client = FakeClient([chunk(tool_calls=[header(0), header(1, name="other"), header(2)],
                                   finish="tool_calls")], [chunk(content="ok", finish="length")])
        decisions = iter([False, True])
        self.chat(client, lambda *_: next(decisions))
        self.assertEqual(self.tools.called, [("get", {})])
        for message, word in zip(self.messages[2:5], ["declined", "Unknown", "server refused"]):
            self.assertIn(word, message["content"])

    def test_interruption_during_calls_preserves_completed_results(self):
        self.tools = Tools("ok", KeyboardInterrupt())
        client = FakeClient([chunk(tool_calls=[header(i) for i in range(3)], finish="tool_calls")])
        with self.assertRaises(KeyboardInterrupt):
            self.chat(client)
        results = [m["content"] for m in self.messages if m["role"] == "tool"]
        self.assertEqual(results[0], "ok")
        self.assertIn("outcome is unknown", results[1])
        self.assertIn("skipped", results[2])

    def test_bad_or_unfinished_round_does_not_enter_history_or_run_calls(self):
        self.tools = Tools()
        cases = [
            ([chunk(tool_calls=[header(0), header(1, raw="{")], finish="tool_calls")], "Malformed"),
            ([chunk(tool_calls=[header(0), header(1, call_id="call0")], finish="tool_calls")], "unique IDs"),
            ([chunk(tool_calls=[header(0)], finish="length")], "Incomplete tool request"),
            ([chunk(content="cut", finish="cancelled")], "cancelled"),
            ([chunk(content="cut")], "without a finish reason"),
            ([chunk(content="cut"), TransportError("disconnect")], "disconnect"),
        ]
        for items, detail in cases:
            with self.subTest(detail=detail):
                with self.assertRaisesRegex((TransportError, TurnError), detail):
                    self.chat(FakeClient(items))
                self.assertEqual(len(self.messages), 1)
                self.assertFalse(self.tools.called)
                self.assertFalse(self.display.completed)

    @patch("gaudium_cli.turn._MAX_TOOL_ROUNDS", 1)
    def test_round_limit_preserves_prior_tool_result(self):
        self.tools = Tools("ok")
        calls = [chunk(tool_calls=[header(0)], finish="tool_calls")]
        with self.assertRaisesRegex(TurnError, "Stopped after 1 tool rounds"):
            self.chat(FakeClient(calls, calls))
        self.assertEqual(self.tools.called, [("get", {})])
        self.assertEqual(self.messages[-1], {"role": "tool", "content": "ok", "tool_call_id": "call0"})

    def test_late_diagnostic_visible_in_ui_and_followup_as_a_tool_result(self):
        chat = Mock()
        chat.tasks.tools.return_value = []
        chat.workspace.tools.return_value = [
            {"type": "function", "function": {"name": "workspace_diagnostics"}},
        ]
        chat.registry = None
        chat.workspace.take_diagnostics.side_effect = [
            [("main.py", "undefined name on line 3")], [],
        ]
        self.tools = Toolbox(chat, interactive=True)
        client = FakeClient([chunk(content="Saved", finish="stop")],
                            [chunk(content="That edit still has a diagnostic", finish="stop")])
        self.assertEqual(self.chat(client), "That edit still has a diagnostic")
        notes, _ = client.requests[1]
        self.assertEqual(notes[-2]["content"], "Saved")
        call = notes[-2]["tool_calls"][0]
        self.assertEqual(call["function"], {
            "name": "workspace_diagnostics", "arguments": '{"path": "main.py"}',
        })
        self.assertEqual(notes[-1], {
            "role": "tool", "tool_call_id": call["id"], "content": "undefined name on line 3",
        })
        chat.notice.assert_called_once_with("Language server · main.py\nundefined name on line 3")

    @patch("gaudium_cli.turn._MAX_TOOL_ROUNDS", 0)
    def test_late_diagnostic_at_limit_can_be_resumed(self):
        self.tools = Tools()
        self.tools.take_diagnostics = lambda wait: [("example.py", "undefined name")]
        with self.assertRaisesRegex(TurnError, "Use /continue"):
            self.chat(FakeClient([chunk(content="Saved", finish="stop")]))
        self.assertEqual(self.messages[-1]["role"], "tool")
        self.assertEqual(self.messages[-1]["content"], "undefined name")
