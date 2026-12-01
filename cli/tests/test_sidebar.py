import io
import os
import unittest
from unittest.mock import patch

from prompt_toolkit import PromptSession
from prompt_toolkit.input import DummyInput
from prompt_toolkit.output import DummyOutput

from gaudium_cli.display import Display
from gaudium_cli.sidebar import Sidebar


class Terminal(io.StringIO):
    def isatty(self):
        return True

    def fileno(self):
        return 23


@patch.dict(os.environ, {"TERM": "xterm-kitty"}, clear=True)
class SidebarTests(unittest.TestCase):
    def test_wide_terminal_wraps_output_and_keeps_prompt_in_left_pane(self):
        out = Terminal()
        rows = [("Tasks", ["[ ] one", "[ ] two"])]
        bar = Sidebar(lambda: rows, out)
        editor = PromptSession(input=DummyInput(), output=DummyOutput())
        original = editor.app.output.get_size()
        with patch("os.get_terminal_size", return_value=os.terminal_size((120, 25))):
            bar.start()
            bar.bind(editor)
            self.assertTrue(bar.active)
            self.assertEqual(editor.app.output.get_size().columns, 79)
            self.assertTrue(out.getvalue().startswith("\r\n" * 25 + "\x1b[H"))
            self.assertIn("\x1b[1;81H", out.getvalue())
            bar.notice("x" * 82)
            self.assertIn("x" * 79 + "\nxxx\n", out.getvalue())
            display = Display(bar.out)
            display.chunk({"choices": [{"delta": {"content": "A" * 81}}]})
            self.assertIn("A" * 79 + "\nAA", out.getvalue())
            rows.clear()
            bar.refresh()
            self.assertEqual(bar.painted, ())
            bar.close()
        self.assertEqual(editor.app.output.get_size(), original)

    def test_many_tasks_keep_other_sections_visible(self):
        rows = [("Tasks", [f"Task {i}" for i in range(100)]),
                ("MCP", ["docs"]), ("LSP", ["ruff"]), ("Modified", ["file.py"])]
        out = Terminal()
        bar = Sidebar(lambda: rows, out)
        with patch("os.get_terminal_size", return_value=os.terminal_size((100, 12))):
            bar.start()
            self.assertIn("Tasks (+", out.getvalue())
            self.assertIn("file.py", out.getvalue())
            self.assertLessEqual(len(bar.painted), 12)
            bar.close()

    def test_resize_and_redirect(self):
        out = Terminal()
        bar = Sidebar(lambda: [("Tasks", ["draft"])], out)
        with patch("os.get_terminal_size", return_value=os.terminal_size((60, 12))):
            bar.start()
            bar.notice("first")
            self.assertEqual(out.getvalue(), "first\n")
        with patch("os.get_terminal_size", return_value=os.terminal_size((110, 24))):
            bar.refresh()
            self.assertTrue(bar.active)
        with patch("os.get_terminal_size", return_value=os.terminal_size((75, 24))):
            self.assertEqual(bar.out.columns, 75)
            self.assertFalse(bar.active)
            bar.close()
        pipe = io.StringIO()
        bar = Sidebar(lambda: [("Unused", [])], pipe)
        bar.start()
        bar.notice("hello")
        bar.close()
        self.assertEqual(pipe.getvalue(), "hello\n")
