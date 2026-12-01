import io
import json
import os
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from gaudium_cli.app import Chat, parser
from gaudium_cli.sessions import SessionStore
from gaudium_cli.turn import TurnError


class RoundBudgetTest(unittest.TestCase):
    def test_default_and_configured_cutoffs_resume_after_last_completed_round(self):
        observed = []

        def stream(messages, **options):
            saved = [m for m in messages if m.get("content") == "Saved journal.txt"]
            observed.append(len(saved))
            if len(saved) == 109:
                yield {"choices": [{"delta": {"content": "Finished"}, "finish_reason": "stop"}]}
                return
            number = len(saved) + 1
            calls = [
                ("workspace_edit", {"path": "journal.txt", "old": "END", "new": f"{number}\nEND"}),
                ("todo_list", {}),
            ]
            delta = {"tool_calls": [
                {"index": index, "id": f"{name}_{number}", "type": "function",
                 "function": {"name": name, "arguments": json.dumps(arguments)}}
                for index, (name, arguments) in enumerate(calls)
            ]}
            yield {"choices": [{"delta": delta, "finish_reason": "tool_calls"}]}

        client = Mock()
        client.props.return_value = {}
        client.stream.side_effect = stream
        with (tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"XDG_CONFIG_HOME": tmp}),
              redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
            journal = Path(tmp) / "journal.txt"
            journal.write_text("END\n")
            store = SessionStore(Path(tmp) / "sessions")
            args = ["--workspace", tmp, "--mode", "accept-edits"]
            with closing(store.open("journal")) as session:
                chat = Chat(parser().parse_args(args), client, session)
                with self.assertRaisesRegex(TurnError, "Paused after 100 tool rounds"):
                    chat.send("Record the next entries", interactive=True)
                self.assertEqual(observed, list(range(100)))
                self.assertEqual(journal.read_text().splitlines(), [*map(str, range(1, 101)), "END"])
                chat.command("/settings tool-rounds 9")

            with closing(store.open("journal", resume=True)) as session:
                chat = Chat(parser().parse_args([*args, "--resume", "journal"]), client, session)
                with self.assertRaisesRegex(TurnError, "Paused after 9 tool rounds"):
                    chat.command("/continue")
                self.assertEqual(observed, list(range(109)))
                chat.command("/continue")
                self.assertEqual(observed, list(range(110)))
                self.assertEqual(journal.read_text().splitlines(), [*map(str, range(1, 110)), "END"])
                self.assertEqual(chat.branches["main"][-1], {"role": "assistant", "content": "Finished"})
