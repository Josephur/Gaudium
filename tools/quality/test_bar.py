#!/usr/bin/env python3
"""bar.py: the statistics, the sandbox and that a known right answer passes and a wrong one does not. No card, no server."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bar  # noqa: E402


def sandbox():
    try:
        bar.check_sandbox()
    except (SystemExit, OSError):
        return False
    return True


class Bar(unittest.TestCase):
    def test_a_set_decides_only_when_its_interval_is_on_one_side(self):
        same = bar.paired([True] * 900 + [False] * 100, [True] * 900 + [False] * 100)
        self.assertEqual(same[:3] + same[4:], (0.9, 0.9, 0.0, 0, 0))
        self.assertEqual(bar.verdict(0.9, *same[2:4]), "passed")
        few = bar.paired([True] * 27 + [False] * 3, [True] * 27 + [False] * 3)
        self.assertEqual(bar.verdict(0.9, *few[2:4]), "no difference shown")
        b, o, d, s, lost, gained = bar.paired([True] * 1000, [False] * 100 + [True] * 900)
        self.assertEqual((b, o, lost, gained), (1.0, 0.9, 100, 0))
        self.assertEqual(bar.verdict(b, d, s), "below the bar")

    def test_answers(self):
        say = lambda text: {"content": text, "calls": []}
        self.assertTrue(bar.good(("number", "1,250"), say("so 5*250\nANSWER=$1250.00")))
        self.assertTrue(bar.good(("number", "18"), say("ANSWER=17 no\n**ANSWER = 18.**")))
        self.assertFalse(bar.good(("number", "18"), say("18")))
        self.assertTrue(bar.good(("digits", "123456"), say("123456.")))
        call = {"content": "", "calls": [{"name": "convert", "arguments": json.dumps({"amount": 20, "source": "EUR"})}]}
        self.assertTrue(bar.good(("tool", ("convert", {"amount": 20, "source": "EUR"})), call))
        self.assertFalse(bar.good(("tool", ("convert", {"amount": 21, "source": "EUR"})), call))

    @unittest.skipUnless(sandbox(), "this machine allows no sandbox")
    def test_programs_run_closed_in(self):
        want = ('def f(x):\n    """twice"""\n', "assert f(2) == 4\n")
        say = lambda code: {"content": f"Here:\n```python\n{code}\n```", "calls": []}
        self.assertTrue(bar.good(("program", want), say("def f(x):\n    return 2 * x")))
        for wrong in ("def f(x):\n    return x", "raise SystemExit(0)", "def f(x):\n    while True: pass", "import os; os.listdir('/home')\ndef f(x):\n    return 2 * x"):
            self.assertFalse(bar.good(("program", want), say(wrong)), wrong)

    def test_the_questions_do_not_change(self):
        with tempfile.TemporaryDirectory() as d:
            made = ["math", "json", "tool", "needle"]
            q = bar.questions(d, made, 2, 2000)
            self.assertEqual(q, bar.questions(d, made, 2, 2000))
            self.assertEqual(len(q), 2 * (36 + 30 + 24) + 48)
            self.assertEqual(len({x[0] for x in q}), len(q))
            some = bar.questions(d, made, 2, 2000, needles=6, every=5)
            self.assertEqual(some[:36], q[:180:5])
            self.assertEqual(len(some), 38)

    def test_the_same_replies_are_told_from_others(self):
        with tempfile.TemporaryDirectory() as d:
            def file(name, *rows):
                path = os.path.join(d, name)
                with open(path, "w", encoding="utf-8") as f:
                    f.writelines(json.dumps({"name": n, "content": c, "calls": [], "finish": "stop", "tokens": 3}) + "\n" for n, c in rows)
                return path
            run = lambda a, b: subprocess.run([sys.executable, "-B", bar.__file__, "same", a, b], capture_output=True, text=True)
            all_, part = file("all", ("a-1", "x"), ("a-2", "y")), file("part", ("a-2", "y"))
            self.assertEqual((run(all_, part).returncode, run(all_, part).stdout), (0, "1 of 1 replies are the same\n"))
            self.assertIn("others: a-2", run(all_, file("other", ("a-2", "z"))).stdout)
            self.assertEqual(run(all_, file("none", ("b-1", "y"))).returncode, 1)


if __name__ == "__main__":
    unittest.main()
