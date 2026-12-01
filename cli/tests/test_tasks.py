import unittest

from gaudium_cli.tasks import TaskList


class TaskTests(unittest.TestCase):
    def test_model_and_human_share_ids(self):
        tasks = TaskList()
        self.assertEqual(tasks.call("todo_list", {}), "No tasks yet.")
        self.assertEqual(tasks.command("add   Run tests"), "[ ] 1  Run tests")
        self.assertEqual(tasks.call("todo_add", {"text": "Check logs"}), "[ ] 2  Check logs")
        tasks.call("todo_check", {"id": 1})
        tasks.call("todo_check", {"id": 1})
        self.assertEqual(tasks.command("list"), "[x] 1  Run tests\n[ ] 2  Check logs")
        tasks.command("reopen 1")
        self.assertEqual(tasks.call("todo_list", {}), "[ ] 1  Run tests\n[ ] 2  Check logs")

    def test_schema_and_malformed_calls(self):
        tasks = TaskList()
        tools = {t["function"]["name"]: t["function"]["parameters"] for t in tasks.tools()}
        self.assertEqual(set(tools), {"todo_add", "todo_list", "todo_check", "todo_reopen"})
        self.assertEqual(tools["todo_add"]["required"], ["text"])
        for action, args in [("todo_add", {"text": "\x1b\n"}), ("todo_check", {"id": True}),
                             ("todo_reopen", {"id": 2}), ("todo_add", {"text": "x", "id": 2})]:
            self.assertTrue(tasks.call(action, args).startswith("Checklist error:"))
        self.assertEqual(tasks.command(""), "No tasks yet.")
        with self.assertRaisesRegex(ValueError, "integer"):
            tasks.command("check foo")
