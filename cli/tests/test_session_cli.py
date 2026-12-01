import io
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from gaudium_cli.app import main
from gaudium_cli.sessions import SessionStore


class Client:
    def props(self, model):
        return {}

    def stream(self, messages, **opts):
        self.history = list(messages)
        text = messages[-1]["content"]
        if text == "plan":
            yield {"choices": [{"delta": {"tool_calls": [
                {"id": "item", "index": 0, "function": {"name": "todo_add", "arguments": '{"text":"Review"}'}},
                {"id": "done", "index": 1, "function": {"name": "todo_check", "arguments": '{"id":1}'}},
            ]}, "finish_reason": "tool_calls"}]}
        else:
            yield {"choices": [{"delta": {"content": "ready"}, "finish_reason": "stop"}]}


class SessionCliTests(unittest.TestCase):
    def test_interactive_autosave_and_resume_latest_with_finished_checklist(self):
        client = Client()
        with (tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", XDG_STATE_HOME=directory),
              patch("gaudium_cli.app.Client", return_value=client), patch.object(sys.stdin, "isatty", return_value=True),
              patch("gaudium_cli.app.composer") as composer, redirect_stdout(io.StringIO()),
              redirect_stderr(io.StringIO()) as transcript):
            composer.return_value.prompt.side_effect = ["plan", "/fork second", "/quit"]
            self.assertEqual(main(["--no-panel"]), 0)
            name, title = SessionStore().list()[0]
            self.assertEqual(title, "plan")
            composer.return_value.prompt.side_effect = ["/todos", "follow up", "/quit"]
            self.assertEqual(main(["--no-panel", "--resume"]), 0)
            self.assertIn("Assistant  ready", transcript.getvalue())
            self.assertIn("[x] 1  Review", transcript.getvalue())
            self.assertEqual([m["content"] for m in client.history if m["role"] == "user"], ["plan", "follow up"])
            with closing(SessionStore().open(name, resume=True)) as session:
                self.assertEqual(session.state["branch"], "second")
                self.assertEqual(len(session.state["branches"]["main"]), 5)
                self.assertEqual(len(session.state["branches"]["second"]), 7)

    def test_ephemeral_invocations_and_offline_list(self):
        with (tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", XDG_STATE_HOME=directory),
              patch("gaudium_cli.app.Client", return_value=Client()) as client,
              patch.object(sys.stdin, "isatty", return_value=True), patch("gaudium_cli.app.composer") as composer,
              redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO())):
            composer.return_value.prompt.side_effect = ["/todo add temporary", "/quit"]
            self.assertEqual(main(["--no-panel", "--ephemeral"]), 0)
            self.assertEqual(main(["one shot"]), 0)
            self.assertFalse(list(Path(directory).iterdir()))
            self.assertEqual(main(["--session", "saved", "one shot"]), 0)
            client.reset_mock()
            self.assertEqual(main(["--sessions"]), 0)
            self.assertIn("saved  one shot", out.getvalue())
            client.assert_not_called()
