import io
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from gaudium_cli.app import Chat, parser
from gaudium_cli.sessions import SessionStore
from gaudium_cli.toolbox import Toolbox


class ModesTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.client = Mock()
        self.client.props.return_value = {}
        self.chat = Chat(parser().parse_args(["--workspace", root.name]), self.client)
        self.chat.notice = Mock()
        self.chat.ask = Mock(return_value="no")
        self.chat.registry = Mock()
        self.mcp = "mcp__local__run"
        self.chat.registry.tools.return_value = [{"type": "function", "function": {"name": self.mcp}}]

    def test_plan_filters_tools_and_rejects_dispatch_without_writing(self):
        self.chat.command("/mode plan")
        box = Toolbox(self.chat, True)
        names = [t["function"]["name"] for t in box.tools()]
        self.assertIn("workspace_read", names)
        self.assertIn("todo_add", names)
        self.assertNotIn("workspace_create", names)
        self.assertNotIn(self.mcp, names)
        self.chat.registry.tools.assert_not_called()
        path = self.root / "notes.txt"
        create = {"path": path.name, "content": "hello"}
        for name, args in [("workspace_create", create), (self.mcp, {})]:
            self.assertFalse(box.confirm(name, args))
            with self.assertRaisesRegex(ValueError, "unavailable in plan"):
                box.call(name, args)
        self.assertFalse(path.exists())
        self.assertTrue(box.confirm("todo_add", {"text":"Check notes"}))
        self.assertIn("Check notes", box.call("todo_add", {"text":"Check notes"}))
        path.write_text("read me")
        self.assertTrue(box.confirm("workspace_read", {"path":path.name}))
        self.assertEqual(box.call("workspace_read", {"path":path.name}), "read me")
        self.chat.ask.assert_not_called()

    def test_accept_edits_applies_checked_workspace_proposal_and_reviews_mcp(self):
        self.chat.command("/mode accept-edits")
        box = Toolbox(self.chat, True)
        args = {"path":"note.txt", "content":"hello\n"}
        self.assertTrue(box.confirm("workspace_create", args))
        self.chat.ask.assert_not_called()
        self.assertIn("+hello", self.chat.notice.call_args.args[0])
        self.assertFalse((self.root / "note.txt").exists())
        self.assertIn("Saved note.txt", box.call("workspace_create", args))
        self.assertEqual((self.root / "note.txt").read_text(), "hello\n")
        self.assertFalse(box.confirm(self.mcp, {}))
        self.chat.ask.assert_called_once()
        self.chat.registry.call.assert_not_called()

    def test_noninteractive_mode_selection(self):
        args = {"path":"note.txt", "content":"hello"}
        for mode, edit_ok, mcp_ok in [("default", False, False), ("plan", False, False),
                                      ("accept-edits", True, False), ("auto", True, True)]:
            with self.subTest(mode=mode):
                self.chat.command("/mode " + mode)
                box = Toolbox(self.chat, False)
                self.assertEqual(box.confirm("workspace_create", args), edit_ok)
                self.assertEqual(box.confirm(self.mcp, {}), mcp_ok)
        self.assertEqual(box.call(self.mcp, {}), self.chat.registry.call.return_value)
        self.chat.ask.assert_not_called()

    def test_plan_instructions_and_temporary_mode(self):
        store = SessionStore(self.root / "state")
        with closing(store.open("notes")) as handle:
            chat = Chat(parser().parse_args(["--workspace", str(self.root), "--mode", "plan"]), self.client, handle)
            def stream(messages, **options):
                yield {"choices": [{"index": 0, "delta": {"content": "Plan ready"}, "finish_reason": "stop"}]}
            self.client.stream.side_effect = stream
            with redirect_stdout(io.StringIO()), patch.object(chat, "notice") as notice:
                chat.command("/status")
                self.assertIn("Mode  plan", notice.call_args.args[0])
                chat.send("Plan our next step")
            messages = self.client.stream.call_args.args[0]
            self.assertEqual(messages[0]["role"], "system")
            self.assertIn("Plan mode is active", messages[0]["content"])
            with self.assertRaisesRegex(ValueError, "Choose a mode"):
                chat.command("/mode anything")
            self.assertEqual(chat.mode, "plan")
            with patch.object(chat, "notice"):
                chat.command("/mode auto")
            chat.save()
        with closing(store.open("notes", resume=True)) as handle:
            resumed = Chat(parser().parse_args(["--workspace", str(self.root)]), self.client, handle)
            self.assertEqual(resumed.mode, "default")


if __name__ == "__main__":
    unittest.main()
