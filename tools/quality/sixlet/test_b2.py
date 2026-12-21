"""Synthetic two-lane records and optional exact tokenizer fixture regeneration."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import b2

HOST = MODEL = None
REQUESTS = [dict(id=str(i), prompt_ids=[9, 8, 7, i], max_new=4) for i in range(4)]
OUTPUTS = [dict(id=str(i), prompt_tokens=4, generated_ids=[10+i, 20, 30, 248046], stopped_by_eos=True)
           for i in range(4)]


def lines(rows):
    return "".join(json.dumps(row) + "\n" for row in rows)


def log(spec, old=False):
    cmd = ("--q4-direct-batch --model model --kernels kernels --lanes 2 --max-ctx 4096 "
           "--max-new 768 --temperature 0 --prompts input --out answers")
    if spec:
        cmd += " --draft-model drafter --draft-k 3"
        marker = "[q4-batch-spec] "
        rows = ["layout ready: lanes=2 max_ctx=4096 draft_k=3 HBM=1.00 GiB"]
        for i in (1, 0, 2, 3):  # The second lane finishes first in the first pair.
            tag = str(i) if old else json.dumps(str(i))
            inline = " generated_ids=" + json.dumps(OUTPUTS[i]["generated_ids"]) if old else ""
            rows.append(f"pair={i//2} lane={i%2} id={tag} prompt=4 generated=4 ttft_ms=4.000 "
                        "prefill_tok_s=1000.00 decode_ms=3.000 decode_tok_s=1000.00 decode_cycles=1 "
                        "ms_per_cycle=3.000 al=3.000 draft_acc=2/3 target_ms=4.000 draft_ms=2.000 "
                        f"eos=true{inline}")
        rows.append("DONE: completed=4 pairs=2 cycles=4 (verify4=4 single1=0) ms_per_cycle=4.000 "
                    "avg_ttft_ms=4.000 (min=4.000 max=4.000) al=3.000 draft_acc=8/12 "
                    "target_ms=8.000 (2.000 ms/cycle) draft_ms=4.000 (1.000 ms/call calls=2 ctx=2) "
                    "prompt_tok=16 gen_tok=16 wall_ms=16.00 gen_tps=1000.00 total_tps=2000.00")
    else:
        marker = "[q4-batch] "
        rows = ["layout ready: lanes=2 (width=2) max_ctx=4096 (nch=1)"]
        rows.extend(f"lane={i%2} prompt=4 generated=4 ttft_ms=4.000 prefill_tok_s=1000.000 "
                    "decode_ms=6.000 decode_tok_s=500.000" for i in range(4))
        rows.append("DONE: completed=4 steps=12 (2.00 ms/step) prompt_tok=16 gen_tok=16 "
                    "wall=24.0ms gen_tps=666.7 tok/s total_tps=1333.3 tok/s")
    return cmd + "\n" + "".join(marker + row + "\n" for row in rows) + "Exit status: 0\n"


def compare(**overrides):
    args = dict(requests=REQUESTS, suite="short", prompts=lines(REQUESTS), k0=lines(OUTPUTS),
                candidate=lines(reversed(OUTPUTS)), k0_log=log(False), candidate_log=log(True))
    return b2.compare(**{**args, **overrides})


class Batch(unittest.TestCase):
    def test_weighted_latency_and_legacy_ids(self):
        report = compare()
        self.assertTrue(report["passed"])
        self.assertEqual(report["candidate_tokens"], 16)
        self.assertEqual(report, compare(candidate_log=log(True, old=True)))
        self.assertEqual(report["timing"]["wall_speedup"], 1.5)
        timing = report["timing"]["candidate"]
        self.assertEqual([p["ids"] for p in timing["pairs"]], [["0", "1"], ["2", "3"]])
        self.assertEqual((timing["pair_active_ms"], timing["outside_pairs_ms"]), (14, 2))
        self.assertEqual(timing["lane_decode_tps"], 1000)
        self.assertEqual(timing["al"], 3)
        self.assertEqual(compare(k0_log=None, candidate_log=None)["timing"], {})
        self.assertNotIn("wall_speedup", compare(k0_log=None)["timing"])

    def test_mismatches_suppress_timing(self):
        for patch in (dict(generated_ids=[10, 21, 30, 248046]), dict(generated_ids=[10, 20, 30, 248044]),
                      dict(generated_ids=[10, 20, 248046]), dict(stopped_by_eos=False)):
            actual = [dict(OUTPUTS[0], **patch), *OUTPUTS[1:]]
            result = compare(candidate=lines(actual))
            self.assertFalse(result["passed"])
            self.assertEqual(result["exact_requests"], 3)
            self.assertEqual(result["timing"], {})
        shared = lines([dict(OUTPUTS[0], stopped_by_eos=False), *OUTPUTS[1:]])
        self.assertFalse(compare(k0=shared, candidate=shared)["passed"])

    def test_all_context_caps(self):
        for length in range(4092, 4097):
            req = dict(id="x", prompt_ids=[10]*length, max_new=15)
            cap = 4097 - length
            for n in (cap-1, cap, cap+1):
                answer = dict(generated_ids=[10]*n, stopped_by_eos=False)
                row = b2.check(req, answer, answer, False)
                self.assertEqual(row["cap"], cap)
                self.assertEqual(row["passed"], n == cap)

    def test_stop_rules(self):
        for ids, flag, normal, fixed in (([1, 248046], True, True, False), ([1, 248046], False, False, False),
                                         ([1, 248046, 3, 4], False, False, True),
                                         ([1, 248046, 3, 248044], True, False, False),
                                         ([1, 2, 3, 248044], True, True, False),
                                         ([1, 2, 3, 4], False, True, True)):
            answer = dict(generated_ids=ids, stopped_by_eos=flag)
            self.assertEqual(b2.stop(answer, 4, False), normal)
            self.assertEqual(b2.stop(answer, 4, True), fixed)

    def test_input_evidence(self):
        for rows in (REQUESTS[:-1], REQUESTS[::-1], [dict(REQUESTS[0], id="99"), *REQUESTS[1:]],
                     [dict(REQUESTS[0], prompt_ids=[9, 8, 7, False]), *REQUESTS[1:]],
                     [dict(REQUESTS[0], max_new=5), *REQUESTS[1:]]):
            for key in ("prompts", "k0_prompts"):
                with self.assertRaises(ValueError):
                    compare(**{key: lines(rows)})

    def test_reject_malformed_answers(self):
        for patch in (dict(id="1"), dict(id="missing"), dict(id=0), dict(prompt_tokens=4.0),
                      dict(prompt_tokens=5), dict(stopped_by_eos=1), dict(generated_ids=[]),
                      dict(generated_ids=[True]), dict(generated_ids=[248320]), dict(extra=0)):
            with self.assertRaises(ValueError):
                compare(candidate=lines([dict(OUTPUTS[0], **patch), *OUTPUTS[1:]]))
        for text in (lines(OUTPUTS[:3]), lines(OUTPUTS*2), lines(OUTPUTS).replace('{"id"', '{"id":"0","id"'),
                     "[]\n", "\n", "{"):
            with self.assertRaises(ValueError):
                compare(k0=text)

    def test_reject_inconsistent_logs(self):
        raw = log(True, old=True)
        for old, new in (("id=1", "id=0"), ("pair=0", "pair=1"), ("lane=1", "lane=0"),
                         ("draft_k=3", "draft_k=1"), ("generated_ids=[11,", "generated_ids=[12,"),
                         ("eos=true", "eos=false"), ("al=3.000", "al=2.000"), ("draft_acc=8/12", "draft_acc=6/9"),
                         ("completed=4", "completed=2"), ("gen_tok=16", "gen_tok=15"), ("pairs=2", "pairs=3"),
                         ("verify4=4", "verify4=3"), ("total_tps=2000.00", "total_tps=1000.00"),
                         ("wall_ms=16.00", "wall_ms=10.00"), ("Exit status: 0", "Exit status: 1"),
                         ("--model model", "--model other"), ("--temperature 0", "--temperature 1"),
                         ("--max-new 768", "--max-new 768 --no-eos")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                compare(candidate_log=raw.replace(old, new, 1))
        for bad in (raw.split("DONE:")[0], raw+raw, "", log(False)):
            with self.assertRaises(ValueError):
                compare(candidate_log=bad)
        for old, new in (("steps=12", "steps=10"), ("completed=4", "completed=5"), ("prompt=4", "prompt=3")):
            with self.assertRaises(ValueError):
                compare(k0_log=log(False).replace(old, new, 1))

    def test_qwen4_input_bytes(self):
        if HOST is None:
            self.skipTest("pass --host and --model for Qwen4 integration")
        hashes = {
            "fixed": "aad8579bc81bf14cb1ab913214771cd21f4a4210cddb8242937a5bbbaeaf9367",
            "short": "a7e015d1d771ce1809a5c191d80478b610bc06c14dcfc0c12cdff04f98965fb7",
            "edges": "67eb21c883e8f369161fe34e3b0dbfa3f5be369ae620ba6c076d84e048fecb2f",
        }
        with tempfile.TemporaryDirectory() as tmp, b2.host(HOST, MODEL) as tok:
            out = Path(tmp) / "prompts"
            b2.prepare(tok, out)
            for suite, digest in hashes.items():
                data = (out / f"{suite}.jsonl").read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
            with self.assertRaises(FileExistsError):
                b2.prepare(tok, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args, rest = parser.parse_known_args()
    HOST, MODEL = args.host, args.model
    unittest.main(argv=[sys.argv[0], *rest])
