import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from gaudium_cli.images import load_image, user_message
from gaudium_cli.session_state import restore, snapshot
from gaudium_cli.tasks import TaskList
from PIL import Image


def conversation():
    return SimpleNamespace(
        branch="main", branches={"main": []}, subjects={}, usage={}, tasks=TaskList(),
        images=[], active={}, client=object(), workspace=object(),
    )


class SessionStateTests(unittest.TestCase):
    def test_restores_tools_images_skills_and_stable_shared_task_ids(self):
        chat = conversation()
        chat.tasks.call("todo_add", {"text": "inspect trace"})
        chat.tasks.command("add mark peak")
        chat.tasks.command("check 1")
        chat.active = {"trace-reader": "Report the peak."}
        chat.subjects = {"main": "Read the trace"}
        chat.usage = {"main": {"prompt_tokens": 124, "completion_tokens": 12}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.png"
            Image.new("RGB", (10, 10), "orange").save(path)
            image = load_image(path)
        chat.images = [image]
        messages = [
            user_message("Read this trace", [image]),
            {"role": "assistant", "content": "", "reasoning_content": "Use the task list.", "tool_calls": [
                {"id": "call1", "type": "function", "function": {"name": "todo_list", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "call1", "content": chat.tasks.command("")},
        ]
        chat.branches = {"main": messages, "alternative": messages[:1]}
        chat.branch = "alternative"
        chat.subjects["alternative"] = "Compare another trace"
        state = snapshot(chat)
        restored = conversation()
        client, workspace = restored.client, restored.workspace
        restore(restored, json.loads(json.dumps(state)))
        self.assertEqual(snapshot(restored), state)
        self.assertEqual(state["title"], "Compare another trace")
        self.assertIs(restored.client, client)
        self.assertIs(restored.workspace, workspace)
        self.assertEqual(restored.tasks.command("reopen 1"), "[ ] 1  inspect trace")
        self.assertEqual(restored.tasks.call("todo_add", {"text": "verify peak"}), "[ ] 3  verify peak")
        self.assertEqual(image, restored.images[0])
        with Image.open(io.BytesIO(restored.images[0].preview)) as png:
            self.assertEqual(png.format, "PNG")
        restored.images.clear()
        restored.branches["main"][-1]["content"] = "updated"
        self.assertEqual(state["branches"]["main"][-1]["content"], chat.tasks.command(""))

    def test_invalid_checkpoint_cannot_partially_replace_current_session(self):
        original = conversation()
        original.tasks.command("add keep me")
        original.branches["main"].append(user_message("existing message", []))
        before = snapshot(original)
        invalid = [
            {"branches": {"other": []}},
            {"branches": {"main": [None]}},
            {"branches": {"main": [{"role": "user", "content": [{"type": "text", "text": None}]}]}},
            {"branches": {"main": [{"role": "assistant", "content": "", "tool_calls": [None]}]}},
            {"tasks": [{"title": "This must be a boolean", "done": "false"}]},
            {"subjects": {"unknown": "orphan"}},
            {"usage": {"main": {"cache": False}}},
            {"skills": {"skill": 123}},
            {"images": [{"name": "bad.png", "preview": "<not base64>", "url": "data:image/png;base64,AAA="}]},
        ]
        for changes in invalid:
            with self.subTest(fields=list(changes)), self.assertRaisesRegex(ValueError, "Invalid saved"):
                restore(original, {**snapshot(conversation()), **changes})
            self.assertEqual(snapshot(original), before)
