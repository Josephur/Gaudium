"""No model, network or device needed."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chat_screen as screen  # noqa: E402


def choice(content, reason="stop", calls=None):
    return {"message": {"role": "assistant", "content": content, "tool_calls": calls},
            "finish_reason": reason}


class ChatScreen(unittest.TestCase):
    def test_deterministic_requests(self):
        cases = list(screen.cases())
        self.assertEqual(cases, list(screen.cases()))
        self.assertEqual(len({name for name, _, _ in cases}), 23)
        self.assertEqual(sum(f["max_tokens"] for _, f, _ in cases), 4496)
        for name, fields, want in cases:
            self.assertFalse(fields["cache_prompt"])
            if name.startswith("json-"):
                fmt = fields["response_format"]
                self.assertEqual(fmt["type"], "json_schema")
                self.assertTrue(fmt["json_schema"]["strict"])
                self.assertFalse(fmt["json_schema"]["schema"]["additionalProperties"])
            if name.startswith("tool-"):
                self.assertEqual(fields["tool_choice"], "required")
                self.assertEqual(len(fields["tools"]), 4)
            if name.startswith("retrieval-"):
                s = fields["messages"][0]["content"]
                self.assertAlmostEqual(s.index(want) / len(s), int(name.split("-")[1]) / 100, delta=.02)

    def test_schema_is_structural_and_grade_checks_values_and_types(self):
        want = {"items": [{"id": 1, "done": True}]}
        self.assertEqual(screen.schema(want)["properties"]["items"]["items"]["properties"],
                         {"id": {"type": "integer"}, "done": {"type": "boolean"}})
        good = json.dumps(want)
        self.assertTrue(screen.passed("json-2", want, choice(good)))
        for wrong in [good.replace("true", "1"), good.replace("1", "1.0"),
                      good.replace('"id": 1', '"id": 2, "id": 1'), good + " trailing"]:
            self.assertFalse(screen.passed("json-2", want, choice(wrong)))
        self.assertFalse(screen.passed("json-2", want, choice(good, "length")))

    def test_require_one_real_tool_call_with_typed_arguments(self):
        want = ("track_parcel", {"code": "007", "history": False})
        def grade(args, copies=1, name=want[0]):
            calls = [{"type": "function", "function": {"name": name, "arguments": json.dumps(args)}}] * copies
            return screen.passed("tool-1", want, choice(None, "tool_calls", calls))
        self.assertTrue(grade(want[1]))
        self.assertFalse(grade(want[1], 2))
        self.assertFalse(grade(want[1], name="book_room"))
        self.assertFalse(grade(dict(want[1], history=0)))
        self.assertFalse(grade(dict(want[1], code=7)))
        self.assertFalse(screen.passed("tool-1", want, choice(json.dumps(want))))

    def test_coding_uses_the_sandbox_grader(self):
        with patch.object(screen.bar, "good", return_value=True) as grade:
            self.assertTrue(screen.passed("code-foo", ("foo", "f(1)==3"), choice("code")))
            grade.assert_called_once_with(("program", ("", "f = foo\nassert f(1)==3")), {"content": "code"})

    def test_answers(self):
        self.assertTrue(screen.passed("math-1", 65500, choice("work\nANSWER=65,500")))
        self.assertFalse(screen.passed("math-1", 65500, choice("ANSWER=65500.8")))
        self.assertFalse(screen.passed("retrieval-5", "1234567", choice("1234567 or 7654321")))

    def test_compare_checks_pairing_and_tracks_losses(self):
        case = next(screen.cases())
        def reply(text):
            return {"model": "m", "choices": [choice(text)], "gaudium": {"method": "0", "sampling": {"greedy": True}},
                    "usage": {"prompt_tokens": 9, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 0}}}
        with tempfile.TemporaryDirectory() as tmp, patch.object(screen, "cases", return_value=[case]), \
                patch.object(screen.bar, "check_sandbox"), patch.object(screen.bar, "post_chat") as post:
            paths = {m: Path(tmp) / m for m in ("base", "candidate")}
            for path, text in zip(paths.values(), (case[2], "wrong")):
                post.return_value = reply(text)
                screen.run("unused", "m", path)
            self.assertEqual(screen.compare("m", paths)["results"]["candidate"]["lost"], [case[0]])
            p = paths["candidate"] / (case[0] + ".json")
            original = p.read_text()
            for key, changes in [("request", {"temperature": 1}), ("reply", {"model": "other"}),
                                 ("usage", {"prompt_tokens": 8}), ("gaudium", {"method": "7"}), ("gaudium", {"ignored": ["response_format"]}),
                                 ("prompt_tokens_details", {"cached_tokens": 1})]:
                record = json.loads(original)
                target = record if key in record else record["reply"]
                if key == "prompt_tokens_details":
                    target = target["usage"]
                target[key].update(changes)
                p.write_text(json.dumps(record))
                with self.assertRaises(ValueError):
                    screen.compare("m", paths)
            p.unlink()
            with self.assertRaises(FileNotFoundError):
                screen.compare("m", paths)
