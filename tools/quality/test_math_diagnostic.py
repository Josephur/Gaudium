"""Host checks for the cap diagnostic, independent of any serving process."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from copy import deepcopy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chat_screen
import math_diagnostic as diag


def reply(text, ids, finish="stop"):
    return {"choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 30, "completion_tokens": len(ids), "total_tokens": 30 + len(ids)},
            "gaudium": {"tokens": ids}}


class Diagnostic(unittest.TestCase):
    def test_inputs(self):
        original = [(n, b, v) for n, b, v in chat_screen.cases() if n.startswith("math-")]
        self.assertEqual([v for _, _, v in original], [0, 65500, 196, 0, 1125, 23])
        for cap in (256, 1024):
            new = list(diag.cases(cap))
            self.assertEqual(new, [(n, dict(b, max_tokens=cap, gaudium_return_tokens=True), v) for n, b, v in original])
        self.assertTrue(all(b["max_tokens"] == 256 for _, b, _ in original))

    def test_independent_fields(self):
        for text, literal, strict, numeric in [
            ("ANSWER=23", True, True, True), ("ANSWER = 23", False, True, True),
            ("ANSWER=24", True, False, False), ("The solution to the equation is x = 23.", False, False, True),
            ("The remainder is 12.", False, False, False), ("Try 20 + 3 = 23", False, False, None),
            (r"\[ 25 - 2 = \boxed{23} \]", False, False, True),
            (r"$\boxed{99}$", False, False, False),
            (r"\boxed{23} or \boxed{42}", False, False, None),
            (r"\boxed{23} + 1", False, False, None),
            ("The result is 23.5.", False, False, None), ("The result is 23 or 42.", False, False, None),
        ]:
            got = diag.grade(reply(text, [1])["choices"][0], 23)
            self.assertEqual((got["literal_format"], got["strict"], got["numeric"]), (literal, strict, numeric))

    def test_truncation_is_not_a_numeric_error(self):
        control = reply("Sum = 1125", list(range(256)), "length")
        old = deepcopy(control)
        del old["gaudium"]["tokens"]
        long = reply("Sum = 1125\nANSWER=1125", list(range(260)))
        got = diag.verify(old, control, long, 1125)
        self.assertTrue(got["original"]["truncated"])
        self.assertIsNone(got["original"]["numeric"])
        self.assertTrue(got["extended"]["strict"])
        self.assertEqual(got["matched_tokens"], 256)
        self.assertNotIn("tokens", old["gaudium"])
        for bad in [reply("nonmatch", list(range(260))),
                    reply("Sum = 1125", [42] * 256), reply("Sum = 1125", list(range(260)), "length")]:
            with self.assertRaises(ValueError):
                diag.verify(old, control, bad, 1125)

    def test_a_stop_must_repeat_exactly(self):
        old = reply("ANSWER=0", [1, 2])
        self.assertTrue(diag.verify(old, old, old, 0)["extended"]["numeric"])
        for bad in [reply("ANSWER=00", [1, 2, 3]), reply("ANSWER=1", [1, 3])]:
            with self.assertRaises(ValueError):
                diag.verify(old, old, bad, 0)
            with self.assertRaises(ValueError):
                diag.verify(old, bad, old, 0)

    def test_end_to_end_archives_are_separate(self):
        def post(base, body, timeout):
            result = reply("ANSWER=0", [1, 2])
            result["model"] = body["model"]
            result["gaudium"].update(method="0", sampling={"greedy": True})
            result["usage"]["prompt_tokens_details"] = {"cached_tokens": 0}
            return result

        with tempfile.TemporaryDirectory() as tmp, patch.object(chat_screen.bar, "post_chat", side_effect=post), \
                patch("builtins.print"):
            old = {m: Path(tmp) / m for m in ("ref", "other")}
            new = {m: Path(tmp) / (m + "-diagnostic") for m in old}
            for mode in old:
                chat_screen.run("unused", "m", old[mode], requests=(
                    case for case in chat_screen.cases() if case[0].startswith("math-")))
                diag.run("unused", "m", new[mode])
            scores = diag.compare("m", old, new)
            self.assertEqual(len(scores["ref"]), 6)
            self.assertTrue(scores["ref"]["math-0"]["extended"]["numeric"])
            self.assertFalse(scores["other"]["math-1"]["extended"]["numeric"])
            path = new["other"] / "1024" / "math-1.json"
            record = json.loads(path.read_text())
            record["request"]["max_tokens"] = 256
            path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                diag.compare("m", old, new)

    def test_mismatched_archives(self):
        for folders in [{"a": "x"}, {"a": "x", "b": "z"}, {"a": "x", "c": "w"}]:
            with self.assertRaises(ValueError):
                diag.compare("m", {"a": "z", "b": "y"}, folders)
