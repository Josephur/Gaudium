import io
import os
import tempfile
import unittest
from unittest.mock import patch

from gaudium_cli.app import Chat, parser
from gaudium_cli.settings import Settings


class Terminal(io.StringIO):
    def isatty(self):
        return True


class Client:
    def props(self, model):
        return {"insight": {"radar": {"enabled": True}, "mind_reader": {"enabled": True}}}

    def stream(self, messages, **options):
        self.insight = options["insight"]
        yield {"choices": [{"delta": {"content": "OK"}, "finish_reason": "stop"}],
               "gaudium_insight": {"radar": {"heat": "/w==", "n": 1},
                                   "probes": [{"from": 0, "v": [[1]]}]}}


class SettingsTest(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"XDG_CONFIG_HOME": tmp, "TERM": "xterm-kitty"}))

    def test_fresh_session_and_independent_changes(self):
        a, b = Settings(), Settings()
        self.assertEqual((a.radar, a.tool_rounds), (False, 100))
        self.assertFalse(a.path.exists())
        a.set("radar", "on")
        b.set("tool-rounds", "12")
        invalid = [("radar", "true"), ("tool-rounds", "0"), ("tool-rounds", "-6"), ("tool-rounds", "1.5")]
        for key, value in invalid:
            with self.assertRaises(ValueError):
                b.set(key, value)
        reloaded = Settings()
        self.assertEqual((reloaded.radar, reloaded.tool_rounds), (True, 12))

    def test_saved_radar_flag_and_unsolicited_heat(self):
        client = Client()

        def run(args, command=None):
            chat = Chat(parser().parse_args(["--no-workspace", *args]), client)
            if command:
                with patch.object(chat, "notice"):
                    chat.command(command)
            with patch("sys.stdout", Terminal()) as out:
                chat.send("Hello")
            return client.insight, "Context radar" in out.getvalue(), "Probe scores" in out.getvalue()

        self.assertEqual(run([]), (False, False, False))
        self.assertEqual(run([], "/settings radar on"), (True, True, False))
        self.assertEqual(run(["--no-insight"]), (False, False, False))
        self.assertEqual(run([]), (True, True, False))
        self.assertEqual(run([], "/settings radar off"), (False, False, False))
        self.assertEqual(run(["--insight"]), (True, True, True))
        self.assertEqual(run([]), (False, False, False))
