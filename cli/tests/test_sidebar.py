import io
import os
import re
import unittest
from unittest.mock import patch

from gaudium_cli.composer import composer
from gaudium_cli.display import Display
from gaudium_cli.sidebar import Sidebar
from prompt_toolkit import PromptSession
from prompt_toolkit.input import DummyInput, create_pipe_input
from prompt_toolkit.output import DummyOutput
from prompt_toolkit.output.vt100 import Vt100_Output


class Terminal(io.StringIO):
    def isatty(self):
        return True

    def fileno(self):
        return 23


@patch.dict(os.environ, {"TERM": "xterm-kitty"}, clear=True)
class SidebarTests(unittest.TestCase):
    def test_wide_terminal_wraps_transcript_and_uses_full_width_composer(self):
        out = Terminal()
        rows = [("Tasks", ["[ ] one", "[ ] two"])]
        bar = Sidebar(lambda: rows, out)
        editor = PromptSession(input=DummyInput(), output=DummyOutput())
        original = editor.app.output.get_size()
        with patch("os.get_terminal_size", return_value=os.terminal_size((120, 25))):
            bar.start()
            bar.bind(editor)
            self.assertTrue(bar.active)
            self.assertEqual(editor.app.output.get_size().columns, 119)
            self.assertIn("\x1b[1;17r", out.getvalue())
            self.assertEqual(editor.app.output.get_size().rows, 5)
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
        with patch("os.get_terminal_size", return_value=os.terminal_size((100, 14))):
            bar.start()
            self.assertIn("Tasks (+", out.getvalue())
            self.assertIn("file.py", out.getvalue())
            self.assertLessEqual(len(bar.painted), bar.transcript_end)
            bar.close()

    def test_pinned_editor_grows_upwards_and_submits_all_pasted_lines(self):
        out = Terminal()
        bar = Sidebar(list, out, show_sidebar=False, footer=lambda: "model · workspace")
        text = "line one\nline two\nline three"
        with (patch("os.get_terminal_size", return_value=os.terminal_size((80, 25))),
              create_pipe_input() as pipe):
            output = Vt100_Output.from_pty(out)
            editor = composer(input=pipe, output=output)
            origins = []
            bar.start()
            bar.bind(editor)

            def drive(app):
                if app.is_done:
                    return
                origins.append(bar.editor_top)
                if len(origins) == 1:
                    pipe.send_text("\x1b[200~" + text + "\x1b[201~")
                elif app.current_buffer.text == text:
                    pipe.send_text("\r")

            editor.app.after_render += drive
            try:
                self.assertEqual(bar.prompt(editor, "❯ "), text)
                self.assertEqual(origins[0], 23)
                self.assertIn(21, origins)
                self.assertFalse(bar.active)
                start = out.tell()
                bar.set_activity("Waiting for first token")
                frame = re.sub(r"\x1b\[[\d;]*m", "", out.getvalue()[start:])
                rule = "─" * 79
                self.assertIn(f"\x1b[22;1H{rule}", frame)
                self.assertIn("\x1b[23;1H\x1b[2K❯ Reply in progress", frame)
                self.assertIn(f"\x1b[24;1H{rule}", frame)
                self.assertIn("\x1b[25;1H\x1b[2KWaiting for first token", frame)
                start = out.tell()
                bar.set_activity("")
                idle = re.sub(r"\x1b\[[\d;]*m", "", out.getvalue()[start:])
                self.assertIn("\x1b[23;1H\x1b[2K❯ ", idle)
                self.assertIn("model · workspace", idle)
            finally:
                bar.close()
            self.assertTrue(out.getvalue().endswith("\x1b[r\x1b[18;1H\x1b[J"))

    def test_ghosts_stay_in_the_footer_while_confirmed_content_streams(self):
        out = Terminal()
        bar = Sidebar(list, out, show_sidebar=False)
        with patch("os.get_terminal_size", return_value=os.terminal_size((110, 22))):
            bar.start()
            display = Display(bar.out)
            bar.set_activity("Receiving answer")
            display.chunk({"choices": [{"delta": {"content": "Confirmed prefix"}}],
                           "gaudium_ghost": {"draft": {"tokens": ["only a draft"]}}})
            self.assertIn("Confirmed prefix", out.getvalue())
            self.assertIn("\x1b[18;1H\x1b[2K\x1b[2mDraft › only a draft", out.getvalue())
            first_revision = bar.out.layout_revision
        with patch("os.get_terminal_size", return_value=os.terminal_size((80, 18))):
            self.assertGreater(bar.out.layout_revision, first_revision)
            self.assertEqual(bar.draft, "")
            self.assertIn("\x1b[1;12r\x1b[13;1H\x1b[J", out.getvalue())
            display.chunk({"choices": [{"delta": {"content": " suffix"}}],
                           "gaudium_ghost": {"settle": {"solid": 0, "faded": 1}}})
            display.finish()
            bar.close()
            self.assertIn(" suffix", out.getvalue())
            self.assertEqual(out.getvalue().count("only a draft"), 1)

    def test_resize_and_redirect(self):
        out = Terminal()
        bar = Sidebar(lambda: [("Tasks", ["draft"])], out)
        with patch("os.get_terminal_size", return_value=os.terminal_size((60, 12))):
            bar.start()
            bar.notice("first")
            self.assertTrue(bar.pinned)
            self.assertFalse(bar.active)
            self.assertIn("first\n", out.getvalue())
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
