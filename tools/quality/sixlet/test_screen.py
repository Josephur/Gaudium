"""Offline tests. Pass --host and --model to include tokenizer and parser replay."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest

import screen
import tasks

HOST = MODEL = None
NEEDLE = ("bare", "wrapped", "retrieved")
EXPRESSION = "(a and not b and not c) or (b and not a and not c) or (c and not a and not b)"
STATIONS = '{"stations":["Alder","Birch","Delta"],"total":31}'


def parcel(history="True"):
    return ("<tool_call>\n<function=track_parcel>\n<parameter=tracking>\n001052\n</parameter>\n"
            f"<parameter=history>\n{history}\n</parameter>\n</function>\n</tool_call>")


def answer(tag, text):
    return tasks.answer(tag, dict(content=text, calls=[], repaired=False))


class Screen(unittest.TestCase):
    def test_needle_requires_one_whole_answer(self):
        for mark in ("", "*", "**", "_", "__", "`"):
            hit = screen.retrieval(mark + "12345" + mark, "12345")
            self.assertTrue(hit["retrieved"])
            self.assertEqual((hit["bare"], hit["wrapped"]), (not mark, bool(mark)))
        for s in ("123450", "012345", "-12345", "12345.0", "12345\n12345", "not 12345",
                  "12345 or 54321", "**12345*", "12345.", "foo12345", "[12345](54321)", "１２３４５"):
            self.assertFalse(screen.retrieval(s, "12345")["retrieved"], s)

    def test_stop_integrity_is_independent(self):
        def score(ids, stopped):
            return screen.score(lambda op, ids: "12345", dict(id="case", prompt_ids=[1], max_new=4),
                                dict(key="12345", first_key_token=1), ids, stopped)
        complete = score([1, 248046], True)
        self.assertTrue(complete["protocol_ok"])
        extra = score([1, 248046, 2, 248044], True)
        self.assertTrue(extra["bare"])
        self.assertEqual(extra["trailing_ids_after_eos"], [2, 248044])
        for row in (extra, score([1, 248046], False), score([1] * 4, False)):
            self.assertFalse(screen.outcome([row], None, NEEDLE)["passed"])
        for bad in ([], [1], [True, 248044], [-1, 248044], [248320, 248044], [1] * 5):
            with self.assertRaises(ValueError):
                score(bad, False)

    def test_truth_table_and_structured_answers(self):
        self.assertEqual(answer("code-exactly-one", "ANSWER=" + EXPRESSION), (True, True))
        for expr in ("a or b or c", "a ^ b ^ c", "a and b", "print(a)", EXPRESSION + " # ignored"):
            with self.assertRaises(ValueError):
                answer("code-exactly-one", "ANSWER=" + expr)
        self.assertEqual(answer("json-stations", STATIONS), (True, True))
        self.assertEqual(answer("json-stations", "```json\n" + STATIONS + "\n```"), (False, True))
        for bad in (STATIONS.replace("31", "31.0"), STATIONS.replace("31", "true"),
                    STATIONS.replace("stations", "report"), STATIONS.replace("Alder", "Maple")):
            self.assertEqual(answer("json-stations", bad), (False, False))
        for bad in ('{"a":1,"a":1}', '{"a":Infinity}', '{"a":NaN}'):
            with self.assertRaises(ValueError):
                tasks.read_json(bad)
        self.assertEqual(answer("code-rotate", "Work\nANSWER=[4,5,-2]"), (False, True))
        self.assertEqual(answer("math-boxes", "ANSWER=25"), (True, True))
        self.assertEqual(answer("math-pairs", "ANSWER=135"), (True, True))
        for bad in ("ANSWER=25\nANSWER=26", "ANSWER=25\nno", "ANSWER=25\nANSWER=25"):
            with self.assertRaises(ValueError):
                answer("math-boxes", bad)

    def test_no_netting_and_optional_identity(self):
        def row(tag, ok, token):
            return dict(id=tag, strict=ok, content=ok, protocol_ok=True, generated_ids=[token])
        base = [row("a", True, 1), row("b", False, 2)]
        test = [row("a", False, 3), row("b", True, 4)]
        result = screen.outcome(test, base, ("strict", "content"))
        self.assertFalse(result["passed"])
        self.assertEqual(result["regressions"]["content"], ["a"])
        test[0] = row("a", True, 3)
        self.assertTrue(screen.outcome(test, base, ("strict", "content"))["passed"])
        self.assertFalse(screen.outcome(test, base, ("strict", "content"), exact=True)["passed"])

    def test_reject_bad_evidence(self):
        requests = [dict(id="one", prompt_ids=[4], max_new=32)]
        log = ("Direct-SCAL\n--max-new 32\n[gaudium] request 0: prompt_tokens=1 sampling: greedy\n"
               "PROMPT_IDS: [4]\nTOKENS: [8, 248046]\n")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "output"
            path.write_text(log)
            self.assertEqual(screen.replies(path, requests, False)["one"][0], [8, 248046])
            for bad in (log + log, log.replace("[4]", "[5]"), log.replace("32", "24"),
                        log.replace("greedy", "sampled"), log + "teacher-forced", log + "Exit status: 5"):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    screen.replies(path, requests, False)
            line = json.dumps(dict(id="one", prompt_tokens=1, generated_ids=[8, 248046], stopped_by_eos=True))
            for bad in ("", line + "\n" + line, line.replace("one", "other"), line.replace("true", "1")):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    screen.replies(path, requests, True)

    def test_batch_against_cli_recreates_all_prompt_ids(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        req = dict(id="one", prompt_ids=[4], max_new=32)
        record = dict(key="12345", first_key_token=0)
        log = ("Direct-SCAL\n--max-new 32\n[gaudium] request 0: prompt_tokens=1 sampling: greedy\n"
               "PROMPT_IDS: [4]\nTOKENS: [8, 248046]\n")
        with tempfile.TemporaryDirectory() as tmp, patch.object(screen, "expected", return_value=[(req, record)]):
            args = SimpleNamespace(command="niah", length=8192, prompts=Path(tmp)/"prompts",
                                   batch=Path(tmp)/"answers", reference_cli=Path(tmp)/"control",
                                   reference=None, require_identical=True)
            args.prompts.write_text(json.dumps(req))
            args.reference_cli.write_text(log)
            for token in (8, 9):
                args.batch.write_text(json.dumps(dict(id="one", prompt_tokens=1, stopped_by_eos=True,
                                                      generated_ids=[token, 248046])))
                result = screen.grade(lambda op, ids: "12345", args)
                self.assertEqual(result["passed"], token == 8)
                self.assertEqual(result["reference_format"], "cli")
            args.reference_cli.write_text(log.replace("[4]", "[3]"))
            with self.assertRaisesRegex(ValueError, "prompt ID mismatch"):
                screen.grade(lambda op, ids: "12345", args)

    def test_production_replay(self):
        if HOST is None:
            self.skipTest("pass --host and --model for the Qwen4 tokenizer integration test")
        with tempfile.TemporaryDirectory() as tmp, screen.host(HOST, MODEL) as tok:
            out = Path(tmp) / "prompts"
            screen.prepare(tok, out, [8192, 32768])
            # Compact JSONL checksums bind the exact IDs, role delimiters, case order and reserves.
            for name, expected in (
                ("v2/tasks.jsonl", "ef744c98daac51c584f97433126155e1fb40ce70a6f0509aa7b38a253f6bbba2"),
                ("niah-8192.jsonl", "0c0fc564efd8fb2823e71a48dfed48cbdc6492221a60e826dd24ffe0f1dbe32f"),
                ("niah-32768.jsonl", "866f3eccdcd978df9b1c79a9f69acde116509c1439603ea54309c2f64a348232"),
            ):
                self.assertEqual(screen.digest((out / name).read_text()), expected)
            req = tasks.request("tool-parcel")
            def replay(text):
                ids = tok("special", text=text) + [248046]
                return screen.score(tok, dict(id="tool-parcel", prompt_ids=[1], max_new=tasks.RESERVE),
                                    req, ids, True)
            self.assertTrue(replay(parcel())["strict"])
            for bad in (parcel("1"), parcel("false"), parcel() * 2, "OK " + parcel(),
                        parcel().replace("001052", "1052"), parcel().split("</function>")[0]):
                self.assertFalse(replay(bad)["content"], bad)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args, rest = parser.parse_known_args()
    HOST, MODEL = args.host, args.model
    unittest.main(argv=[sys.argv[0], *rest])
