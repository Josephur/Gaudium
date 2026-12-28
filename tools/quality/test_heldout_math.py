"""Verify every held-out key by calculation or enumeration before collecting replies."""
import math
import unittest
from itertools import combinations, product
from unittest.mock import patch

import heldout_math as screen
import tasks


class HeldOut(unittest.TestCase):
    def test_keys(self):
        def unique(values):
            result, = values
            return result

        keys = {
            "bells": math.lcm(18, 24),
            "beads": unique(b for b in range(100) if (b - 16) * 5 == b * 3),
            "tank": unique(t for t in range(100) if 11 + t * 7 - t * 3 == 95),
            "tickets": unique(a for a in range(37) if 9 * a + 5 * (36 - a) == 268),
            "pages": "".join(map(str, range(1, 138))).count("1"),
            "digits": sum(len(set(str(i))) == 3 and set(str(i)) <= set("123456") for i in range(100, 1000, 2)),
            "paths": sum(p.count("E") == 4 and p[:3].count("E") != 2 for p in product("EN", repeat=7)),
            "rectangles": sum(b - a != d - c for a, b in combinations(range(4), 2)
                              for c, d in combinations(range(6), 2)),
            "paint": sum(sum(i in (0, 5) for i in cube) == 2 for cube in product(range(6), repeat=3)),
            "triangle": 14 + 48 + math.isqrt(14**2 + 48**2),
            "border": sum(min(x, 23 - x, y, 16 - y) < 2 for x in range(24) for y in range(17)),
            "train": unique(t for t in range(100) if 180 * t == (435 + 180) * 12),
            "mean": unique(x for x in range(-100, 101) if (8 * 23 - x + 49) / 8 == 26),
            "temperature": sum([-6, 13, -16]),
            "multiples": sum((i % 4 == 0) != (i % 6 == 0) for i in range(1, 211)),
            "stairs": sum(sum(p) == 9 for n in range(1, 10) for p in product((1, 2), repeat=n)),
        }
        self.assertEqual({n: v for n, _, v in screen.PROBLEMS}, keys)

    def test_fixed_disjoint_requests(self):
        cases = list(screen.cases())
        old = {ask for _, ask, (kind, _), _ in tasks.all_tasks() if kind == "answer"}
        prompts = {b["messages"][0]["content"] for _, b, _ in cases}
        self.assertEqual((len(cases), len(prompts), len({n for n, _, _ in cases})), (16, 16, 16))
        self.assertTrue(old and old.isdisjoint(prompts))
        self.assertTrue(all(q.endswith(screen.INSTRUCTION) for q in old | prompts))
        for _, b, _ in cases:
            self.assertEqual((b["temperature"], b["gaudium_method"], b["max_tokens"]), (0, "0", 1024))
            self.assertFalse(b["cache_prompt"] or b["chat_template_kwargs"]["enable_thinking"])
            self.assertTrue(b["gaudium_return_tokens"])
        with patch("chat_screen.run") as run:
            screen.run("base", "alias", "dir")
            self.assertEqual(list(run.call_args.kwargs["requests"]), cases)

    def test_grading(self):
        for text, literal, strict, numeric in [
            ("ANSWER=23", True, True, True), ("ANSWER=12", True, False, False),
            ("ANSWER = 23", False, True, True), ("23", False, False, True),
            ("There are **23 blue beads**.", False, False, True),
            (r"\[ x = \boxed{23} \]", False, False, True),
            ("\\[\n\\boxed{ 23 }\n\\]", False, False, True),
            (r"\boxed{-23}", False, False, False), ("x = 23.", False, False, True),
            (r"\boxed{23} or \boxed{42}", False, False, None),
            ("23 or 42", False, False, None), ("23.5", False, False, None),
            ("ANSWER=23\nUnclear", False, False, None),
        ]:
            choice = {"message": {"content": text}, "finish_reason": "stop"}
            result = screen.score(choice, 23)
            self.assertEqual((result["literal_format"], result["strict"], result["numeric"], result["exact"]),
                             (literal, strict, numeric, literal and strict), text)
            cut = screen.score(dict(choice, finish_reason="length"), 23)
            self.assertIsNone(cut["numeric"])
            self.assertTrue(cut["truncated"] and not cut["exact"])

    def test_paired_format(self):
        yes = dict(truncated=False, literal_format=True)
        no = dict(truncated=False, literal_format=False)
        rows = {i: dict(reference=yes, candidate=no) for i in range(6)}
        rows[6] = dict(reference=yes, candidate=dict(no, truncated=True))
        rows[7] = dict(reference=no, candidate=no)
        self.assertEqual(screen.format_pairs(rows),
                         dict(lost=list(range(6)), gained=[], excluded=[6], two_sided_p=2 / 64))
        rows[8] = dict(reference=no, candidate=yes)
        self.assertEqual(screen.format_pairs(rows)["two_sided_p"], 16 / 128)
        self.assertEqual(screen.format_pairs({7: rows[7]})["two_sided_p"], 1)
