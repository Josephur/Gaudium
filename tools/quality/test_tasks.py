#!/usr/bin/env python3
"""Host tests of the graders of tasks.py: a right reply passes, a wrong one does not."""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tasks  # noqa: E402


class Graders(unittest.TestCase):
    def test_the_set_is_fixed_and_its_names_are_unique(self):
        a, b = tasks.all_tasks(), tasks.all_tasks()
        self.assertEqual(a, b)
        self.assertEqual(len({t[0] for t in a}), 120)

    def test_code_runs_against_the_asserts(self):
        want = ("code", ("twice", "f(2)==4"))
        self.assertTrue(tasks.passed(*want, "```python\ndef twice(x):\n    return 2 * x\n```"))
        self.assertFalse(tasks.passed(*want, "```python\ndef twice(x):\n    return x\n```"))
        self.assertFalse(tasks.passed(*want, "no code"))

    def test_the_last_answer_counts(self):
        self.assertTrue(tasks.passed("answer", 1234, "ANSWER = 7, no: ANSWER = 1,234"))
        self.assertFalse(tasks.passed("answer", 1234, "1234"))

    def test_json_must_be_equal(self):
        self.assertTrue(tasks.passed("json", {"red": 1}, '```json\n{"red": 1}\n```'))
        self.assertFalse(tasks.passed("json", {"red": 1}, '{"red": 1, "blue": 0}'))
        # the token that ends a turn is no part of the answer, other text is
        self.assertTrue(tasks.passed("json", {"red": 1}, '{"red": 1}<|im_end|>\n'))
        self.assertFalse(tasks.passed("json", {"red": 1}, '{"red": 1} as asked<|im_end|>\n'))

    def test_a_tool_call_in_either_form(self):
        want = ("tool", ("convert", {"amount": 20, "source": "EUR"}))
        tags = "<tool_call>\n<function=convert>\n<parameter=amount>\n20\n</parameter>\n<parameter=source>\nEUR\n</parameter>\n</function>\n</tool_call>"
        self.assertTrue(tasks.passed(*want, tags))
        call = json.dumps({"name": "convert", "arguments": {"amount": 20, "source": "USD"}})
        self.assertFalse(tasks.passed(*want, f"<tool_call>{call}</tool_call>"))
        self.assertFalse(tasks.passed(*want, tags + tags))


if __name__ == "__main__":
    unittest.main()
