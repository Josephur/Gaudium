import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from gaudium_cli.extensions import McpError
from gaudium_cli.tasks import TaskList
from gaudium_cli.toolbox import Toolbox
from gaudium_cli.transport import TransportError
from gaudium_cli.turn import TurnError, run_turn
from gaudium_cli.workspace import Workspace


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

    def chat(self, client, confirm=lambda *args: True, **kwargs):
        return run_turn(client, self.messages, {"ghost": True}, self.tools,
                        confirm, lambda: self.display, **kwargs)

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

    def test_round_limit_preserves_prior_tool_result(self):
        self.tools = Tools("ok")
        calls = [chunk(tool_calls=[header(0)], finish="tool_calls")]
        with self.assertRaisesRegex(TurnError, "Paused after 1 tool round"):
            self.chat(FakeClient(calls), max_tool_rounds=1)
        self.assertEqual(self.tools.called, [("get", {})])
        self.assertEqual(self.messages[-1], {"role": "tool", "content": "ok", "tool_call_id": "call0"})

    def test_checklist_progress_checkpoints_and_resumes_restricted_final_review(self):
        for finish_manually in (False, True):
            with self.subTest(finish_manually=finish_manually):
                self.check_review_recovery(finish_manually)

    def check_review_recovery(self, finish_manually):
        tasks = TaskList()
        for title in ("Inspect", "Verify", "Blocked"):
            tasks.command(f"add {title}")
        history = [{"role": "user", "content": "Complete the plan"}]
        checkpoints = []
        tools = Mock(spec=Tools)
        tools.tools.return_value = [*tasks.tools(), *Tools().tools()]
        tools.call.side_effect = lambda n, a: tasks.call(n, a) if n == "todo_check" else "verified"
        client = FakeClient([chunk(tool_calls=[header(0)], finish="tool_calls")],
                            [chunk(tool_calls=[header(0, "todo_check", '{"id":1}'), header(1)],
                                   finish="tool_calls")],
                            [chunk(content="Original answer", finish="stop")], [KeyboardInterrupt()])

        def run(c):
            return run_turn(c, history, {}, tools, lambda *_: True, Display, checklist=tasks,
                            checkpoint=lambda: checkpoints.append((tasks.snapshot(), copy.deepcopy(history))))

        with self.assertRaises(KeyboardInterrupt):
            run(client)
        self.assertIn("open IDs 1, 2, 3", client.requests[1][0][-1]["content"])
        self.assertIn("open IDs 2, 3", client.requests[2][0][-1]["content"])
        saved_tasks, history = checkpoints[-1]
        tasks = TaskList.from_snapshot(saved_tasks)
        self.assertEqual(tasks.open_ids(), [2, 3])
        self.assertTrue(history[-1]["_checklist_review"])
        self.assertNotIn("_checklist_review", client.requests[-1][0][-1])
        tasks.command("check 3")
        if finish_manually:
            tasks.command("check 2")

        recovered = FakeClient([chunk(tool_calls=[
            header(0, "todo_check", '{"id":2}'), header(1, "get"), header(2, "todo_check", '{"id":500}'),
        ], content="Ignore the original answer", finish="tool_calls")])
        self.assertEqual(run(recovered), "Original answer")
        if finish_manually:
            self.assertFalse(recovered.requests)
        else:
            request, options = recovered.requests[0]
            self.assertEqual([t["function"]["name"] for t in options["tools"]], ["todo_check"])
            self.assertIn("[x] 3  Blocked", request[-1]["content"])
            self.assertIn("open IDs 2.", request[-1]["content"])
            self.assertNotIn("_checklist_review", request[-1])
            self.assertEqual(tools.call.call_args.args, ("todo_check", {"id": 2}))
            self.assertEqual(history[-3]["tool_calls"][0]["function"]["name"], "todo_check")
            self.assertEqual(history[-2]["content"], "[x] 2  Verify")
        self.assertEqual(tasks.open_ids(), [])
        self.assertEqual(history[-1], {"role": "assistant", "content": "Original answer"})

    def test_resumed_decline_and_ordinary_checklist_ids_never_start_review(self):
        tasks = TaskList()
        tasks.command("add Write greeting")
        self.tools = Mock(spec=Tools)
        self.tools.tools.return_value = [*tasks.tools(), *Tools().tools()]
        self.tools.call.side_effect = tasks.call
        first = FakeClient([chunk(tool_calls=[header(0)], finish="tool_calls")])
        with self.assertRaisesRegex(TurnError, "Use /continue"):
            self.chat(first, confirm=lambda *_: False, checklist=tasks, max_tool_rounds=1)
        normal_list = FakeClient([chunk(tool_calls=[header(0, "todo_list", call_id="checklist_review_test")],
                                        finish="tool_calls")])
        with self.assertRaisesRegex(TurnError, "Use /continue"):
            self.chat(normal_list, checklist=tasks, max_tool_rounds=1)
        final = FakeClient([chunk(content="The user declined", finish="stop")])
        self.assertEqual(self.chat(final, checklist=tasks), "The user declined")
        self.assertEqual(final.requests[0][1]["tools"], self.tools.tools())
        self.assertEqual(tasks.open_ids(), [1])

    def test_resuming_in_plan_mode_can_review_a_previously_completed_write(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        chat = Mock(mode="accept-edits", workspace=Workspace(root), tasks=TaskList(), registry=None)
        chat.tasks.command("add Create notes.txt")
        self.tools = Toolbox(chat, interactive=True)
        first = FakeClient([chunk(tool_calls=[header(0, "workspace_create", '{"path":"notes.txt","content":"ok"}')],
                                  finish="tool_calls")])
        with self.assertRaisesRegex(TurnError, "Use /continue"):
            self.chat(first, confirm=self.tools.confirm, checklist=chat.tasks, max_tool_rounds=1)
        self.assertEqual((root / "notes.txt").read_text(), "ok")

        chat.mode = "plan"
        final = FakeClient([chunk(content="Created notes.txt", finish="stop")],
                           [chunk(tool_calls=[header(0, "todo_check", '{"id":1}')], finish="tool_calls")])
        self.assertEqual(self.chat(final, confirm=self.tools.confirm, checklist=chat.tasks), "Created notes.txt")
        self.assertEqual(chat.tasks.open_ids(), [])
        self.assertNotIn("workspace_create", [t["function"]["name"] for t in final.requests[0][1]["tools"]])
        self.assertEqual([t["function"]["name"] for t in final.requests[1][1]["tools"]], ["todo_check"])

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

    def test_late_diagnostics_are_checkpointed_before_budget_pause(self):
        self.tools = Tools("ok")
        self.tools.take_diagnostics = lambda wait: [("example.py", "undefined name")]
        client = FakeClient([chunk(tool_calls=[header(0)], finish="tool_calls")])
        with self.assertRaisesRegex(TurnError, "Use /continue"):
            self.chat(client, max_tool_rounds=1)
        self.assertEqual(self.messages[-1]["role"], "tool")
        self.assertEqual(self.messages[-1]["content"], "undefined name")
