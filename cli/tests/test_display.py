import base64
import io
import os
import re
import unittest
from unittest.mock import patch

from gaudium_cli.display import Display, preview_image, safe_text


class Tty(io.StringIO):
    def isatty(self):
        return True


def chunk(content, ghost=None, **other):
    return {"choices": [{"delta": {"content": content}}], "gaudium_ghost": ghost, **other}


class DisplayTests(unittest.TestCase):
    @patch.dict(os.environ, {"TERM": "xterm-kitty"}, clear=True)
    def test_draft_retracted_before_confirmed_delta(self):
        out = Tty()
        d = Display(out)
        d.chunk(chunk("The", {"draft": {"tokens": [" cat", " sleeps"]}}))
        self.assertIn("\x1b[2m cat sleeps", out.getvalue())
        d.chunk(chunk(" cat sat", {"settle": {"solid": 1, "faded": 1}}))
        self.assertIn("\x1b[K cat sat", out.getvalue())
        d.finish()
        self.assertIn("1 kept", out.getvalue())
        self.assertIn("1 faded", out.getvalue())

    @patch.dict(os.environ, {"TERM": "xterm"}, clear=True)
    def test_interrupted_preview_erased_without_totals(self):
        out = Tty()
        d = Display(out)
        d.chunk(chunk("One", {"draft": {"tokens": ["\x1b[2J", "\x9b6n"]}}))
        self.assertNotIn("\x1b[2J", out.getvalue())
        self.assertNotIn("\x9b", out.getvalue())
        d.finish(completed=False)
        self.assertTrue(out.getvalue().endswith("\x1b[K\n"))
        self.assertNotIn("kept", out.getvalue())

    @patch.dict(os.environ, {"TERM": "xterm"}, clear=True)
    def test_ghosts_follow_visible_content_channel(self):
        out = Tty()
        display = Display(out)
        ghost = {"draft": {"tokens": ["hidden draft"]}}
        display.chunk({"choices": [], "gaudium_ghost": ghost})
        display.chunk({"choices": [{"delta": {"reasoning_content": "thinking"}}], "gaudium_ghost": ghost})
        display.chunk({"choices": [], "gaudium_ghost": ghost})
        self.assertEqual(out.getvalue(), "")
        display.chunk(chunk("Here", {"settle": {"solid": 0, "faded": 1}, "draft": {"tokens": [" is"]}}))
        self.assertIn("Here", out.getvalue())
        self.assertIn("\x1b[2m is", out.getvalue())
        display.chunk(chunk(" is an answer", {"settle": {"solid": 1, "faded": 0}}))
        display.finish()
        self.assertIn("1 kept", out.getvalue())
        self.assertIn("1 faded", out.getvalue())

    @patch.dict(os.environ, {"TERM": "xterm"}, clear=True)
    def test_resize_does_not_erase_a_settled_line(self):
        out = Tty()
        out.columns = 20
        out.layout_revision = 1
        display = Display(out)
        display.chunk(chunk("a" * 15, {"draft": {"tokens": ["soon"]}}))
        before = out.tell()
        out.columns = 12
        out.layout_revision += 1
        display.chunk(chunk("next", {"settle": {"solid": 0, "faded": 1}}))
        self.assertEqual(out.getvalue()[before:], "next")
        self.assertEqual(display.cells, 4)

    @patch.dict(os.environ, {"TERM": "xterm"}, clear=True)
    def test_managed_draft_never_enters_transcript(self):
        out = Tty()
        drafts = []
        def set_draft(value):
            drafts.append(value)
            return True
        out.set_draft = set_draft
        display = Display(out)
        display.chunk(chunk("Confirmed", {"draft": {"tokens": ["guess"]}}))
        display.chunk(chunk(" answer", {"settle": {"solid": 0, "faded": 1}}))
        display.finish()
        self.assertEqual(drafts, ["guess", "", ""])
        self.assertTrue(out.getvalue().startswith("Confirmed answer"))
        self.assertNotIn("guess", out.getvalue())

    def test_unsafe_controls_across_chunks_and_pipe(self):
        out = io.StringIO()
        d = Display(out, graphics="kitty", reasoning=True)
        d.chunk({"choices": [{"delta": {"reasoning_content": "unconfirmed"}}]})
        d.chunk(chunk("\x1b", {"draft": {"tokens": ["draft"]}}))
        d.chunk(chunk("[2Jhé\x00\r\n\u202e\x9b7m", gaudium_insight={"radar": {"n": 1, "heat": "/w=="}}))
        d.finish()
        self.assertEqual(out.getvalue(), "[2Jhé\n7m")
        self.assertEqual(safe_text("👩‍🔬\t\ud800"), "👩‍🔬\t")

    @patch.dict(os.environ, {"TERM_PROGRAM": "ghostty"}, clear=True)
    def test_preview_is_quiet_chunked_direct_data(self):
        png = bytes(range(256)) * 25
        out = Tty()
        preview_image(png, "hi\nkitty\x1b[31m", out=out)
        packets = re.findall(r"\x1b_G([^;]+);([^\x1b]+)\x1b\\", out.getvalue())
        self.assertGreater(len(packets), 1)
        self.assertIn("a=T,t=d,f=100", packets[0][0])
        self.assertEqual(packets[-1][0], "q=2,m=0")
        self.assertTrue(all(len(payload) <= 4096 for _, payload in packets))
        self.assertEqual(base64.b64decode("".join(data for _, data in packets)), png)
        self.assertTrue(out.getvalue().startswith("Image  hi kitty[31m\n"))

    @patch.dict(os.environ, {"TERM": "screen-256color", "TERM_PROGRAM": "ghostty"}, clear=True)
    def test_preview_falls_back_in_multiplexer_and_pipe(self):
        for out in (Tty(), io.StringIO()):
            preview_image(b"pixels", "cat.png", out=out)
            self.assertEqual(out.getvalue(), "Image  cat.png\n")

    @patch.dict(os.environ, {"TERM": "xterm-kitty"}, clear=True)
    def test_radar_heat_and_probe_scores(self):
        props = {"insight": {"mind_reader": {"probes": [{"title": "code"}]}}}
        for mode in ["kitty", "text"]:
            out = Tty()
            d = Display(out, graphics=mode, props=props, radar=True, probes=True)
            d.chunk({"gaudium_insight": {"radar": {"n": 3, "heat": "AH//"},
                                         "probes": [{"from": 5, "v": [[0.5], [-0.02]]}]}})
            # A stale reading cannot displace the more recent token's scores.
            d.chunk({"gaudium_insight": {"radar": {"n": 1, "heat": "%%%"},
                                         "probes": [{"from": 1, "v": [[9]]}]}})
            d.finish()
            text = out.getvalue()
            self.assertIn("3 chunks", text)
            self.assertIn("token 7  ·  code -0.02", text)
            if mode == "kitty":
                self.assertIn("\x1b[48;2;26;44;60m \x1b[48;2;137;115;70m \x1b[48;2;250;188;81m \x1b[0m", text)
                self.assertNotIn("\x1b_G", text)
            else:
                self.assertIn(" =@", text)
                self.assertNotIn("\x1b_G", text)
