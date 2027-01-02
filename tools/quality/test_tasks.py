#!/usr/bin/env python3
"""Host tests of the graders of tasks.py: a right reply passes, a wrong one does not."""
import json
import os
import re
import sys
import unittest
from fractions import Fraction
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tasks  # noqa: E402


def solve(ask):
    """(kind, answer) of a math question, from its text alone and by another way than the generator's where there is one."""
    ask = ask.split(" Work step by step")[0]
    if m := re.fullmatch(r"\w+ fills (\d+) crates with (\d+) \w+ each, gives away (\d+) .* into bags of (\d+)\. How many .*", ask):
        crates, each, gone, bag = map(int, m.groups())
        left = sum([each] * crates) - gone
        while left >= bag:
            left -= bag
        return "crates", left
    if m := re.fullmatch(r"A shop sells \w+ at (\d+) euros each\. \w+ buys (\d+) of them, gets (\d+) percent off the total and then pays "
                         r"(\d+) euros for delivery\. .* How many cents does \w+ pay in all\?", ask):
        price, count, percent, delivery = map(int, m.groups())
        euros = price * count * (1 - Fraction(percent, 100)) + delivery
        assert (euros * 100).denominator == 1
        return "shop", int(euros * 100)
    if m := re.fullmatch(r"From (\d+) different books, (\d+) are chosen\. Two particular books may not both be chosen\. .*", ask):
        books, chosen = map(int, m.groups())
        return "books", sum(not {0, 1} <= set(c) for c in combinations(range(books), chosen))
    if m := re.fullmatch(r"What is the remainder when (\d+)\^(\d+) is divided by (\d+)\?", ask):
        base, power, by = map(int, m.groups())
        return "power", base ** power % by
    if m := re.fullmatch(r"An arithmetic sequence starts with (\d+) and has the common difference (\d+)\. .* first (\d+) terms\?", ask):
        start, step, terms = map(int, m.groups())
        return "sequence", sum(start + step * i for i in range(terms))
    m = re.fullmatch(r"Solve for x: (\d+)\(x - (\d+)\) \+ (\d+) = (-?\d+)\. What is x\?", ask)
    times, less, plus, right = map(int, m.groups())
    x = Fraction(right - plus, times) + less
    assert x.denominator == 1
    return "equation", int(x)


class Graders(unittest.TestCase):
    def test_the_set_is_fixed_and_its_names_are_unique(self):
        a, b = tasks.all_tasks(), tasks.all_tasks()
        self.assertEqual(a, b)
        self.assertEqual(len({t[0] for t in a}), 120)

    def test_math_answers_follow_from_the_questions(self):
        """Every sum is worked out again from the words of its question, not from the generator's variables."""
        kinds = {}
        for name, ask, how, _ in tasks.all_tasks():
            if name.startswith("math-"):
                kind, answer = solve(ask)
                kinds[kind] = kinds.get(kind, 0) + 1
                self.assertEqual(how, ("answer", answer), f"{name}: {ask}")
        self.assertEqual(kinds, {k: 6 for k in ("crates", "shop", "books", "power", "sequence", "equation")})

    def test_delivery_is_paid_once(self):
        # worked by hand from the questions: price x count, less a quarter, plus one delivery, in cents
        by_hand = {"math-1": (65500, 68300), "math-7": (43500, 47100)}   # (right, with the delivery paid twice)
        shops = {name: (ask, how) for name, ask, how, _ in tasks.all_tasks() if "for delivery" in ask}
        self.assertEqual(list(shops), [f"math-{i}" for i in range(1, 36, 6)])
        for name, (ask, how) in shops.items():
            right, delivery = solve(ask)[1], 100 * int(re.search(r"pays (\d+) euros for delivery", ask)[1])
            if name in by_hand:
                self.assertEqual((right, right + delivery), by_hand[name])
            self.assertTrue(tasks.passed(*how, f"ANSWER={right}"), name)
            self.assertFalse(tasks.passed(*how, f"ANSWER={right + delivery}"), f"{name} takes a second delivery")
            self.assertFalse(tasks.passed(*how, f"ANSWER={right - delivery}"), f"{name} takes no delivery")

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

    def test_a_tekken_reply_is_graded_behind_its_reasoning(self):
        form = object.__new__(tasks.tekken.Tekken)
        form.ids = {"</s>": 2, "[THINK]": 34, "[/THINK]": 35}
        self.assertEqual(form.answer([34, 7000, 35, 8000, 2]), [8000])
        self.assertEqual(form.answer([8000, 2]), [8000])
        self.assertEqual(form.answer([34, 7000, 8000]), [])
        self.assertEqual(form.answer([34, 7000, 35, 34, 8000]), [])

    def test_a_tekken_tool_call(self):
        want = ("tool", ("convert", {"amount": 20, "source": "EUR"}))
        call = '[TOOL_CALLS]convert[ARGS]{"amount": 20, "source": "EUR"}'
        self.assertTrue(tasks.passed(*want, call))
        for bad in (call + call, call[:-1], '[TOOL_CALLS]convert[ARGS]["amount"]', "[TOOL_CALLS]convert", call.replace("EUR", "USD")):
            self.assertFalse(tasks.passed(*want, bad), bad)

    def test_a_tekken_request_lists_its_tools_as_the_engine_does(self):
        form = object.__new__(tasks.tekken.Tekken)
        names = ("<s>", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[INST]", "[/INST]")
        form.ids, form.efforts = {n: n for n in names}, ["low"]
        head, text, tail = form.turn(lambda t: [t], "hi", [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}])
        self.assertEqual("".join(head + text + tail),
                         '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "", "parameters": {"type": "object"}}}]'
                         '[/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]hi[/INST]')


if __name__ == "__main__":
    unittest.main()
