import base64
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from gaudium_cli.app import Chat, parser
from gaudium_cli.composer import Drop, composer
from gaudium_cli.images import drop_paths, user_message, load_image


class AppTests(unittest.TestCase):
    def test_bracketed_file_drop_preserves_draft_and_original_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "it's a picture.png"
            Image.new("RGB", (680, 453)).save(path)
            self.assertEqual(drop_paths(str(path)), [path])
            with create_pipe_input() as pipe:
                editor = composer(input=pipe, output=DummyOutput())
                pipe.send_text("describe " + "\x1b[200~" + path.as_uri() + "\x1b[201~")
                event = editor.prompt()
            self.assertIsInstance(event, Drop)
            self.assertEqual(event.draft.text, "describe ")
            self.assertEqual(event.paths, [path])
            attachment = load_image(path)
            content = user_message("describe", [attachment])["content"]
            self.assertEqual(base64.b64decode(content[0]["image_url"]["url"].split(",")[1]), path.read_bytes())
            with Image.open(io.BytesIO(attachment.preview)) as thumb:
                self.assertLessEqual(thumb.width, 240)
                self.assertLessEqual(thumb.height, 144)
            self.assertEqual(content[1], {"type": "text", "text": "describe"})

    def test_reviewed_edit_returns_real_diff_and_task_to_model(self):
        class Client:
            def props(self, model):
                return {}

            def stream(self, messages, **opts):
                self.messages = list(messages)
                if messages[-1]["role"] == "user":
                    calls = [
                        ("todo_add", '{"text":"Write greeting"}'),
                        ("workspace_create", '{"path":"greet.txt","content":"hello"}'),
                    ]
                    delta = {"tool_calls": [{"id": f"call{i}", "index": i, "type": "function",
                              "function": {"name": n, "arguments": a}} for i, (n, a) in enumerate(calls)]}
                    yield {"choices": [{"delta": delta, "finish_reason": "tool_calls"}]}
                else:
                    yield {"choices": [{"delta": {"content": "ready"}, "finish_reason": "stop"}]}

        with tempfile.TemporaryDirectory() as tmp:
            client = Client()
            chat = Chat(parser().parse_args(["--workspace", tmp]), client)
            with patch.object(chat, "notice") as notice, patch.object(chat, "ask", return_value="yes"), redirect_stdout(io.StringIO()):
                chat.send("Make a greeting", interactive=True)
                chat.command("/fork variant")
            self.assertIn("+hello", notice.call_args_list[0].args[0])
            self.assertEqual((Path(tmp) / "greet.txt").read_text(), "hello")
            self.assertEqual(chat.tasks.command(""), "[ ] 1  Write greeting")
            self.assertEqual(client.messages[-1]["role"], "tool")
            self.assertEqual(chat.branches["variant"], chat.branches["main"])
            self.assertIsNot(chat.branches["variant"], chat.branches["main"])
