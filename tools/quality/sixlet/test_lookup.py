"""Synthetic saved-run checks and optional exact Qwen4 fixture regeneration."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import lookup as lu

HOST = MODEL = None
TARGETS = {name: "[1, 2, 3]" if name == "series" else name * 2 for name in lu.NAMES}
PROMPTS = {name: [i, 10, 20] for i, name in enumerate(lu.NAMES)}


def tiny_cases(tok):
    for name, target in TARGETS.items():
        ids = list(map(ord, target))
        yield name, dict(reserve=20, target=target, target_ids_sha256=lu.digest(lu.compact(ids))), PROMPTS[name]


def logged(layout, echoed=False):
    out = []
    if echoed:
        cmd = ("--generate --model target --kernels kernels --precision bf16 "
               "--temperature 0 --max-new 320 --max-ctx 4096")
        out.append(cmd if layout == "k0" else cmd + " --spec dflash2 --draft-model draft")
    plan = lu.schedule(layout)
    out.extend("PROMPT_IDS: " + json.dumps(PROMPTS[name]) for name, _ in plan)
    for i, (name, mode) in enumerate(plan):
        answer = list(map(ord, TARGETS[name])) + [248046]
        n = len(answer) - 1
        steps = n if mode == "k0" else (n+2)//3
        ms = 5 if mode == "lookup" else 10
        accepted, drafted = n-steps, 7*steps
        data = (f" | drafts accepted: {accepted}/{drafted} ({100*accepted/drafted:.1f}%)"
                if mode != "k0" else "")
        out += [
            f"[gaudium] request {i}: prompt_tokens=3 sampling: greedy",
            "TOKENS: " + json.dumps(answer),
            "[gaudium] prefill: 3 tok in 3.0 ms (1000.0 tok/s) | "
            f"decode: {n} tok in {ms*steps:.1f} ms ({1000*n/(ms*steps):.2f} tok/s, {ms:.2f} ms/step) | eos=true",
            f"[gaudium] method: {lu.MODES[mode]} | launches: {steps} | "
            f"tokens/launch: {n/steps:.3f} | ms/launch: {ms:.2f}{data}"
        ]
    return "\n".join(out + ["Exit status: 0"])


def compare(**overrides):
    logs = {"k0": logged("k0")} if "paired" in overrides else {m: logged(m) for m in lu.MODES}
    with patch.object(lu, "fixtures", tiny_cases):
        return lu.compare(lambda op, ids: "".join(map(chr, ids)), {**logs, **overrides})


class Lookup(unittest.TestCase):
    def test_schedules(self):
        block = ["ledger", "passage", "edit", "forks", "series"]
        for layout, warm, extra, tail in (("initial", 1, [], ["edge"]),
                                          ("revised", 2, ["edge", "series"], [])):
            rows = lu.schedule(layout)
            names = block + extra
            expected = ["warm"] * warm + (names + names[::-1]) * 2 + tail
            self.assertEqual([name for name, _ in rows], [n for n in expected for _ in range(2)])
            self.assertEqual([mode for _, mode in rows], ["draft", "lookup", "lookup", "draft"]*(len(rows)//4))

    def test_three_way_and_paired_totals(self):
        for layout, n, copies, series, edge in (("separate", 21, 4, 1, 1),
                                                ("initial", 51, 16, 4, 1),
                                                ("revised", 67, 16, 8, 4)):
            result = compare() if layout == "separate" else compare(paired=logged(layout))
            self.assertTrue(result["passed"])
            self.assertEqual(result["layout"], layout)
            self.assertEqual(len(result["rows"]), n)
            for scope, size in (("copy_edit", copies), ("noncopy", series),
                                ("core", copies+series), ("edge", edge)):
                stats = result["summary"][scope]
                self.assertEqual(stats["latency_ratios"], [2]*size)
                self.assertEqual(stats["wins"], size)
                self.assertTrue(1 < stats["e2e_median"] < 2)
                self.assertEqual(stats["k0"]["al"], 1)
                arm = stats["lookup"]
                self.assertEqual(arm["al"], arm["decode_tokens"]/arm["steps"])
                self.assertEqual(arm["ms_step"], 5)
                self.assertEqual(arm["decode_tps"], 2*stats["draft"]["decode_tps"])

    def test_all_arms_wrong(self):
        result = compare(**{m: logged(m).replace("TOKENS: [119,", "TOKENS: [120,") for m in lu.MODES})
        self.assertTrue(result["lossless"])
        self.assertFalse(result["all_goals_met"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["summary"], {})

    def test_token_stop_and_late_repeat_changes(self):
        raw = logged("revised")
        for before, after in (("TOKENS: [119,", "TOKENS: [120,"), ("248046]", "248044]"),
                              ("248046]", "11]"), ("eos=true", "eos=false"),
                              ("TOKENS: [119,", "TOKENS: [248044,")):
            head, found, tail = raw.rpartition(before)
            self.assertTrue(found)
            result = compare(paired=head + after + tail)
            self.assertFalse(result["lossless"])
            self.assertFalse(result["passed"])
            self.assertEqual(result["summary"], {})
            self.assertEqual(sum(not (r["token_exact"] and r["eos_exact"]) for r in result["rows"]), 1)
        self.assertEqual(lu.difference([1, 2], [1]), 1)

    def test_shared_incomplete_stops(self):
        result = compare(**{m: logged(m).replace("eos=true", "eos=false") for m in lu.MODES})
        self.assertTrue(all(r["token_exact"] and r["eos_exact"] for r in result["rows"]))
        self.assertFalse(result["passed"])
        self.assertEqual(result["summary"], {})

    def test_failed_or_misaligned_logs(self):
        raw = logged("initial")
        for before, after in (("request 1:", "request 0:"), ("prompt_tokens=3", "prompt_tokens=4"),
                              ("[0, 10, 20]", "[1, 10, 20]"), ("[0, 10, 20]", "[false, 10, 20]"),
                              ("TOKENS: [119,", "TOKENS: [248320,"), ("TOKENS:", "TOKENS: [1]\nTOKENS:"),
                              ("dflash2+lookup", "dflash2"), ("K=1,3,7", "K=3"), ("greedy", "sampled"),
                              ("launches: 3", "launches: 4"), ("3.0 ms", "8.0 ms"),
                              ("Exit status: 0", "Exit status: 1")):
            with self.subTest(before=before), self.assertRaises(ValueError):
                compare(paired=raw.replace(before, after, 1))
        with self.assertRaises(ValueError):
            compare(paired=raw.rsplit("[gaudium] method:", 1)[0])
        with self.assertRaises(ValueError):
            compare(paired=logged("lookup"))
        with self.assertRaises(ValueError):
            compare(paired=raw + "\nteacher-forced 1 positions")
        with self.assertRaises(ValueError):
            compare(paired=raw.replace("23.8%", "88.8%", 1))

    def test_optional_command_evidence(self):
        logs = {m: logged(m, echoed=True) for m in lu.MODES}
        self.assertTrue(compare(**logs)["command_echoes_checked"])
        for before, after in (("target", "different"), ("kernels kernels", "kernels other"),
                              ("--draft-model draft", "--draft-model other"), ("bf16", "fp8"),
                              ("--max-new 320", "--max-new 128"), ("--generate", "--generate --no-eos")):
            with self.assertRaises(ValueError):
                compare(**{**logs, "lookup": logs["lookup"].replace(before, after)})
        with self.assertRaises(ValueError):
            compare(k0=logs["k0"])

    def test_real_task_goals(self):
        for name, (_, target) in lu.ingredients().items():
            self.assertTrue(lu.goal(name, target, target + "\n"))
            self.assertFalse(lu.goal(name, target, target[:-1]))
        edit = lu.ingredients()["edit"][1]
        for wrong in (edit.replace("closed", "open"), edit.replace("901", "190"), edit + "\n\n"):
            self.assertFalse(lu.goal("edit", edit, wrong))
        for wrong in ("[1.0,2]", "[true,2]", "[2,1]", "[1,2,3]", "[1,2] extra"):
            self.assertFalse(lu.goal("series", "[1, 2]", wrong))

    def test_regenerated_input_bytes(self):
        if HOST is None:
            self.skipTest("pass --host and --model for Qwen4 fixture regeneration")
        with tempfile.TemporaryDirectory() as tmp, lu.host(HOST, MODEL) as tok:
            out = Path(tmp) / "lookup"
            lu.prepare(tok, out)
            text = (out / "manifest.json").read_text(encoding="utf-8")
            self.assertEqual(lu.digest(text), "db9553d90552b3445aa0a7e86897e2e4a4d1b1757bcb3a4322d5858d4d2bf6f2")
            cases = json.loads(text)["cases"]
            for name, row in cases.items():
                ids = (out / f"{name}.ids").read_text().strip()
                self.assertEqual(lu.digest("[" + ids + "]"), row["ids_sha256"])
            self.assertEqual(cases["edge"]["prompt_tokens"], 3917)
            self.assertEqual(cases["edge"]["reserve"], cases["edge"]["target_tokens"]+4)
            with self.assertRaises(FileExistsError):
                lu.prepare(tok, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args, rest = parser.parse_known_args()
    HOST, MODEL = args.host, args.model
    unittest.main(argv=[sys.argv[0], *rest])
