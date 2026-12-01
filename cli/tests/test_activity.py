import threading
import unittest
from unittest.mock import Mock, patch

from gaudium_cli.activity import ActivityDisplay


class ActivityTests(unittest.TestCase):
    def test_silent_wait_renders_immediately_and_ticks_until_closed(self):
        labels = []
        ticked = threading.Event()

        def paint(label):
            labels.append(label)
            if label.endswith("1s"):
                ticked.set()

        with patch("gaudium_cli.activity.time.monotonic", side_effect=[2.0, 3.0]):
            target = Mock()
            display = ActivityDisplay(target, paint)
            try:
                self.assertEqual(labels[0], "Waiting for server · 0s")
                self.assertTrue(ticked.wait(timeout=3))
            finally:
                display.finish(completed=False)
            self.assertFalse(display.heartbeat.is_alive())
            self.assertEqual(labels[-1], "")
            target.finish.assert_called_once_with(completed=False)

    def test_real_wire_phases_and_counts(self):
        labels = []
        display = ActivityDisplay(Mock(), labels.append)
        try:
            display.chunk({"choices": [{"delta": {"role": "assistant"}}]})
            self.assertTrue(labels[-1].startswith("Waiting for output"))
            display.chunk({"choices": [], "prompt_progress": {"total": 713, "processed": 600, "cache": 120}})
            self.assertIn("Processing prompt · 600/713 tokens (120 reused)", labels[-1])
            display.chunk({"choices": [{"delta": {"reasoning_content": "private"}}], "timings": {"predicted_n": 6051}})
            self.assertIn("Thinking (reasoning hidden) · 6,051 generated tokens", labels[-1])
            self.assertNotIn("private", labels[-1])
            display.chunk({"choices": [], "timings": {"predicted_n": 4}})
            self.assertEqual(display.generated, 6051)
            display.chunk({"choices": [{"delta": {"content": "confirmed"}}]})
            self.assertTrue(labels[-1].startswith("Receiving answer"))
            display.chunk({"choices": [{"delta": {"tool_calls": [{"index": 0}]}}]})
            self.assertTrue(labels[-1].startswith("Receiving tool call"))
        finally:
            display.finish()

    def test_telemetry_only_frames_do_not_hide_an_active_phase(self):
        labels = []
        display = ActivityDisplay(Mock(), labels.append, reasoning=True)
        try:
            display.chunk({"choices": [], "timings": {"predicted_n": 4}})
            self.assertTrue(labels[-1].startswith("Generating · 4 generated tokens"))
            display.chunk({"choices": [{"delta": {"reasoning_content": "x"}}]})
            self.assertTrue(labels[-1].startswith("Thinking ·"))
            display.chunk({"choices": [], "gaudium_insight": {}})
            display.chunk({"choices": [], "prompt_progress": {}})
            self.assertTrue(labels[-1].startswith("Thinking ·"))
        finally:
            display.finish()
