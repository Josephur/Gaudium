import base64
import io
import tempfile
import unittest
from contextlib import chdir, closing, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from gaudium_cli.app import Chat, parser
from gaudium_cli.composer import Drop, composer
from gaudium_cli.images import drop_paths, load_image, user_message
from gaudium_cli.sessions import SessionStore
from PIL import Image
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput


class AppTests(unittest.TestCase):
    def test_model_gets_checklist_guidance_and_can_read_manual_edits(self):
        requests = []

        def stream(messages, **options):
            requests.append(list(messages))
            if messages[-1] == {"role": "user", "content": "Continue the plan"}:
                delta = {"tool_calls": [{"index": 0, "id": "list1", "type": "function",
                                        "function": {"name": "todo_list", "arguments": "{}"}}]}
                yield {"choices": [{"delta": delta, "finish_reason": "tool_calls"}]}
            else:
                yield {"choices": [{"delta": {"content": "ready"}, "finish_reason": "stop"}]}

        client = Mock()
        client.props.return_value = {}
        client.stream.side_effect = stream
        chat = Chat(parser().parse_args([]), client)
        chat.active["style"] = "Use concise answers."
        with redirect_stdout(io.StringIO()), patch.object(chat, "notice"):
            chat.send("Hello", interactive=True)
            chat.command("/todo add Check the generated report")
            chat.send("Continue the plan", interactive=True)

        self.assertEqual(len(requests), 3)
        for messages in requests:
            self.assertEqual([m["role"] for m in messages].count("system"), 1)
            instructions = messages[0]["content"]
            self.assertEqual(messages[0]["role"], "system")
            self.assertIn("Use concise answers.", instructions)
            for tool in ("todo_list", "todo_add", "todo_check", "todo_reopen"):
                self.assertIn(tool, instructions)
            self.assertNotIn("Check the generated report", instructions)
        self.assertNotEqual(requests[0][0]["content"], requests[1][0]["content"])
        self.assertEqual(requests[2][-1], {"role": "tool", "tool_call_id": "list1",
                                           "content": "[ ] 1  Check the generated report"})
        self.assertNotIn("system", [m["role"] for m in chat.branches["main"]])

    def test_no_workspace_one_shot_preserves_skill_only_prompt(self):
        client = Mock()
        client.props.return_value = {}
        def stream(messages, **options):
            yield {"choices": [{"delta": {"content": "ready"}, "finish_reason": "stop"}]}

        client.stream.side_effect = stream
        for skills in ({}, {"style": "Use concise answers."}):
            with self.subTest(skills=skills), redirect_stdout(io.StringIO()):
                chat = Chat(parser().parse_args(["--no-workspace"]), client)
                chat.active.update(skills)
                chat.send("Hello")
                request = client.stream.call_args
                self.assertFalse(request.kwargs["tools"])
                self.assertEqual([m["content"] for m in request.args[0] if m["role"] == "system"],
                                 list(skills.values()))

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
            def __init__(self):
                self.offers = []

            def props(self, model):
                return {}

            def stream(self, messages, **opts):
                self.messages = list(messages)
                self.offers.append({tool["function"]["name"] for tool in opts["tools"]})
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

        for override in (False, True):
            with self.subTest(override=override), tempfile.TemporaryDirectory() as tmp, chdir(tmp):
                launch_dir = Path.cwd()
                target = launch_dir / "other" if override else launch_dir
                if override:
                    target.mkdir()
                client = Client()
                chat = Chat(parser().parse_args(["--workspace", str(target)] if override else []), client)
                with (patch.object(chat, "notice") as notice, patch.object(chat, "ask", return_value="yes") as ask,
                      redirect_stdout(io.StringIO())):
                    chat.send("Make a greeting", interactive=True)
                    chat.command("/fork variant")
                ask.assert_called_once()
                self.assertTrue({"workspace_read", "workspace_list", "workspace_edit", "workspace_create"} <= client.offers[0])
                self.assertEqual(client.offers[-1], {"todo_check"})
                self.assertIn("+hello", notice.call_args_list[0].args[0])
                self.assertEqual((target / "greet.txt").read_text(), "hello")
                if override:
                    self.assertFalse((launch_dir / "greet.txt").exists())
                self.assertEqual(chat.tasks.command(""), "[ ] 1  Write greeting")
                self.assertEqual(client.messages[-1]["role"], "tool")
                self.assertEqual(chat.branches["variant"], chat.branches["main"])
                self.assertIsNot(chat.branches["variant"], chat.branches["main"])

    def test_resuming_uses_current_working_directory(self):
        client = Mock()
        client.props.return_value = {}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old, new = root / "old", root / "new"
            old.mkdir()
            new.mkdir()
            (new / "marker.txt").write_text("current workspace")
            store = SessionStore(root / "sessions")
            with chdir(old), closing(store.open("work")) as session:
                previous = Chat(parser().parse_args([]), client, session)
                previous.tasks.command("add Read marker")
                previous.save()
            with chdir(new), closing(store.open("work", resume=True)) as session:
                resumed = Chat(parser().parse_args(["--resume", "work"]), client, session)
                self.assertEqual(resumed.tasks.command(""), "[ ] 1  Read marker")
                self.assertEqual(resumed.workspace.prepare("workspace_read", {"path": "marker.txt"}).run(),
                                 "current workspace")
