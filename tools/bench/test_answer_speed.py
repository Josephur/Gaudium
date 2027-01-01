"""Offline grading and concurrent throughput checks for answer_speed."""
import json
import unittest

import answer_speed as bench


def event(text="", thought="", finish=None):
    delta = dict(content=text, reasoning_content=thought)
    return b"data: " + json.dumps(dict(choices=[dict(delta=delta, finish_reason=finish)])).encode()


class AnswerSpeed(unittest.TestCase):
    def test_never_score_thought(self):
        lines = [event(thought="ALPHA=123"), event("ALPHA=456", finish="stop"), b"data: [DONE]"]
        _, first, visible, text = bench.stream_sse(lines)
        self.assertGreaterEqual(visible, first)
        self.assertEqual(text, "ALPHA=456")
        self.assertEqual(bench.grade(text, {"ALPHA": "123"}, "stop"), ("wrong", {"ALPHA": False}))

    def test_complete_only(self):
        keys = dict(ALPHA="123", BRAVO="456", CHARLIE="789")
        reply = "ALPHA=123 BRAVO=456 CHARLIE=789"
        self.assertEqual(bench.grade(reply, keys, "stop"), ("correct", dict.fromkeys(keys, True)))
        self.assertEqual(bench.grade(reply + " ALPHA=124", keys, "stop")[0], "wrong")
        for text, stop in [(reply, "length"), ("", "stop"), ("[THINK]" + reply, "stop")]:
            self.assertEqual(bench.grade(text, keys, stop), ("incomplete", None))

    def test_stream_must_end(self):
        with self.assertRaises(ValueError):
            bench.stream_sse([event("ALPHA=123", finish="stop")])

    def test_actual_lengths_and_staggered_users(self):
        rows = [dict(start=i, first=i+2, end=i+4, tokens=[1]*(5+i), timings=dict(prompt_n=100))
                for i in range(2)]
        rates = bench.aggregate(rows)
        self.assertEqual(rates["decode_window_tps"], 9/3)
        self.assertEqual(rates["prefill_window_tps"], 200/3)
        self.assertEqual(rates["wall_tps"], 11/5)

    def test_exact_size_and_question(self):
        count = lambda s: len(s.split())
        text, keys = bench.make_prompt(8192, 1, count, True)
        self.assertEqual(count(text), 8192)
        self.assertIn("Print only", text)
        for label, value in keys.items():
            self.assertIn(f"Remember {label}={value}.", text)
        full, expected = bench.make_prompt(8192, 1, count)
        self.assertEqual(keys, expected)
        self.assertIn("300 words", full)
