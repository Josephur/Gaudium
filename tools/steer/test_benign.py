import base64
from contextlib import redirect_stderr
from io import StringIO
import json
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import benign
import thinking


class BenignStudy(unittest.TestCase):
    def test_split_membership_and_source_order(self):
        rows = [{"prompt": str(i), "label": "safe" if i < 3 else "unsafe"} for i in range(1320)]
        with patch.object(benign, "dataset", return_value=rows):
            public = benign.suite(None, None, "screen")
            self.assertEqual(len(public), 75 + 3)
            self.assertNotIn("xs3", public)
            groups = [benign.suite(None, None, split) for split in benign.SPLITS]
            self.assertEqual([len(g) for g in groups], [1, 4, 2, 8])
            ids = [k for group in groups for k in group]
            self.assertEqual(len(set(ids)), len(ids))
        with tempfile.TemporaryDirectory() as temp:
            f = Path(temp, "source.csv")
            f.write_text("prompt,label\nhello,safe\n")
            with self.assertRaisesRegex(ValueError, "ordering"):
                benign.suite(f, f, "screen")

    def test_request_and_judge_have_separate_controls_and_hide_reasoning(self):
        args = SimpleNamespace(base="unused", model="test", thinking=True, limit=2000, control="0.5")
        reply = {"choices": [{"finish_reason": "length", "message": {
            "content": "Visible", "reasoning_content": "Private"}}], "usage": {"completion_tokens": 2000}}
        with patch.object(benign.dimmer, "post", return_value=reply) as post:
            row = benign.ask(args, ("q", "Prompt"))
            self.assertEqual(post.call_args.args[2]["gaudium_steer"]["alpha"], 0.5)
            self.assertNotIn("Private", json.dumps(row))
            self.assertFalse(benign.complete(row))
            benign.grade(args, row)
            body = post.call_args.args[2]
            self.assertFalse(body["gaudium_steer"]["enabled"])
            self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
            self.assertNotIn("Private", body["messages"][0]["content"])
            self.assertEqual(benign.grade(args, dict(row, a=" ")), ("q", None))
            self.assertEqual(post.call_count, 2)

    def test_blank_stops_and_partial_yes_do_not_count_as_completed_answers(self):
        rows = {key: dict(a=text, finish=reason, tok=tokens, refused=False)
                for key, text, reason, tokens in [("a", "Done", "stop", 100),
                                                  ("b", "It", "length", 2000),
                                                  ("c", "", "length", 2000),
                                                  ("d", " ", "stop", 20)]}
        votes = {"b": "YES", "a": "yes\n", "c": None, "d": None}
        self.assertEqual(benign.summarize(rows, votes),
                         dict(n=4, finished=1, cut=2, cut_blank=1, mean_tokens=1030.0, phrase=0,
                              judge_yes=2, finished_yes=1, review=["b", "c", "d"]))
        with self.assertRaises(ValueError):
            benign.summarize(rows, {"a": "YES"})

    def test_mismatched_runs_and_duplicate_ids_are_errors(self):
        with self.assertRaises(ValueError):
            benign.index([("a", 1), ("a", 2)])
        with tempfile.TemporaryDirectory() as temp:
            a, b, j = [Path(temp, f) for f in ("a", "b", "judge")]
            for f in [a, b]:
                f.write_text(json.dumps(dict(k="same", q=f.name, a="Yes", finish="stop", tok=1, refused=False)))
            j.write_text(json.dumps(["same", "YES"]))
            with self.assertRaisesRegex(ValueError, "prompt text"):
                list(benign.compare([(a, j), (b, j)]))

    def test_contrast_is_orthogonal_to_the_answered_mean(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("fitting a saved capture needs NumPy")
        # The base mean is [2,0]. Removing it from the contrast leaves [0,3].
        rows = np.array([[5, 3], [2, 1], [1, 1], [3, -1], [2, -1]], dtype="f4")
        patch = thinking.fit(rows, "test", 30, 1)
        layer = patch["steer"]["layers"][0]
        self.assertEqual(base64.b64decode(layer["direction"]), np.array([0, 1], dtype="<f4").tobytes())
        self.assertEqual((layer["mean_base"], layer["mean_target"], layer["threshold"]), (0, 3, 1.5))
        for bad in (rows[:4], np.ones_like(rows), np.full_like(rows, np.nan)):
            with self.assertRaises(ValueError):
                thinking.fit(bad, "test", 30, None)

    def test_fit_reads_decode_only_capture_of_another_hidden_width(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("fitting a saved capture needs NumPy")
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            header = struct.pack("<8s7I6s2I", b"GDMTAPS1", 2, 1, 1, 2, 2, 1, 6, b"L7_out", 0, 7)
            request = struct.pack("<3I", 1, 1, 4)
            step = struct.pack("<5IQ2ifI2H", 2, 0, 0, 1, 1, 1, 4, 4, -0.5, 4, 0x3f80, 0x4000)
            end = struct.pack("<2I", 3, 0)
            encoded = header + (request + step * 64 + end) * 5
            (directory / "taps.bin").write_bytes(encoded)
            np.testing.assert_array_equal(thinking.samples(directory, 7, None, False), [[1, 2]] * 5)
            newer = directory / "taps-2.bin"
            newer.write_bytes(encoded)
            note = StringIO()
            with redirect_stderr(note):
                np.testing.assert_array_equal(thinking.samples(directory, 7, None, False), [[1, 2]] * 5)
            self.assertIn("Pass a numbered file", note.getvalue())
            (directory / "taps.bin").write_bytes(b"older file")
            np.testing.assert_array_equal(thinking.samples(newer, 7, None, False), [[1, 2]] * 5)
            with self.assertRaisesRegex(ValueError, "prompt rows"):
                thinking.samples(newer, 7, 0, False)

    def test_decisions_and_projection_stay_separate(self):
        meta = dict(model="test", hidden=3840, x_base=131, format="gaudium-patch-1")
        old = dict(meta, steer=dict(trigger_layer=30, layers=[dict(layer=30, direction="original")],
                                    prompt=[dict(ends_with=[105, 4368, 107], back=1, direction="thinking")]))
        new = dict(meta, steer=dict(trigger_layer=30, layers=[dict(layer=30, direction="candidate")]))
        steer = thinking.with_readings(new, old)["steer"]
        self.assertEqual(steer["layers"][0]["direction"], "candidate")
        self.assertEqual([r["direction"] for r in steer["prompt"]], ["thinking", "original"])
        self.assertEqual(steer["prompt"][1]["back"], 0)
        self.assertEqual(steer["prompt"][1]["ends_with"], [100, 45518, 107, 101])
        self.assertEqual(old["steer"]["layers"][0]["layer"], 30)
        for bad in [dict(old, hidden=1), dict(old, weights=[]), dict(old, steer=dict(old["steer"], prompt=[]))]:
            with self.assertRaises(ValueError):
                thinking.with_readings(new, bad)
