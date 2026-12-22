"""Offline mutation tests for K=0 lane recycling and completion identity."""
import hashlib
import json
import unittest

import lanes


def jsonl(rows):
    return "".join(json.dumps(r) + "\n" for r in rows)


ROWS = [dict(id=key, prompt_ids=list(range(1, n+1)), max_new=m)
        for key, n, m in (("A", 2, 2), ("B", 3, 2), ("C", 1, 2), ("D", 1, 1))]
PROMPTS = jsonl(ROWS).encode()
DIGEST = hashlib.sha256(PROMPTS).hexdigest()


def example(b):
    # A and B own the first two lanes. With four lanes, D finishes first.
    # With two, C and D replace A and B and both finish on step five.
    order = {2: [(0, 0), (1, 1), (0, 2), (1, 3)], 4: [(3, 3), (2, 2), (0, 0), (1, 1)]}[b]
    steps = {2: 5, 4: 4}[b]
    lines = [f"{DIGEST}  requests.jsonl", "requests.jsonl: OK",
             f"--q4-direct-batch --model q4 --kernels k --lanes {b} --max-ctx 4096 --max-new 4 "
             "--seed 8842 --temperature 0.7 --top-k 32 --top-p .9 --prompts requests.jsonl --out answers.jsonl",
             f"{lanes.BATCH}layout ready: lanes={b} (width={b}) max_ctx=4096 (nch=1) HBM=66.00 GiB "
             "(weights=65.00 GiB, kv=0.25 GiB, recurrent=0.50 GiB, scratch=256.0 MiB)",
             f"{lanes.BATCH}T{b} 40-layer Compact-MME DAGs ready (sections=1, free_pages=10)"]
    answers = []
    for slot, index in order:
        q = ROWS[index]
        n, m = len(q["prompt_ids"]), q["max_new"]
        ids = [7, 248046] if not index else [10+index]*m
        answers.append(dict(id=q["id"], prompt_tokens=n, generated_ids=ids, stopped_by_eos=index == 0))
        lines.append(f"{lanes.BATCH}lane={slot} prompt={n} generated={m} ttft_ms={10*n}.000 "
                     f"prefill_tok_s=100.000 decode_ms={10*(m-1)}.000 decode_tok_s={100*(m-1)}.000")
    lines.append(f"{lanes.BATCH}DONE: completed=4 steps={steps} (10.00 ms/step) prompt_tok=7 gen_tok=7 "
                 f"wall={steps*10}.0ms gen_tps={700/steps:.1f} tok/s total_tps={1400/steps:.1f} tok/s")
    lines.append("Exit status: 0")
    return "\n".join(lines), jsonl(answers)


class Lanes(unittest.TestCase):
    def test_refill(self):
        report = lanes.compare(PROMPTS, [example(2), example(4)])
        self.assertTrue(report["identical"])
        two, four = report["runs"]
        self.assertEqual((two["refills"], two["steps"], two["eos"]), (2, 5, 1))
        self.assertEqual((four["refills"], four["steps"], four["eos"]), (0, 4, 1))
        self.assertEqual((two["lane_decode_tps"], four["lane_decode_tps"]), (100, 100))
        self.assertEqual((two["output_tps"], four["output_tps"]), (140, 175))
        self.assertEqual((two["admitted_p50_ms"], four["admitted_p95_ms"]), (15, 30))

    def test_input_and_cli(self):
        log, out = example(4)
        for old, new in [(DIGEST, "0"*64), ("OK", "FAILED"), ("--seed 8842", "--seed 0"),
                         ("--temperature 0.7", "--temperature 0"), ("--max-new 4", "--max-new 3"),
                         ("--top-p .9", "--top-p nan"), ("--kernels k", "--kernels u"),
                         ("--max-ctx 4096", "--max-ctx 8192"), ("--lanes 4", "--lanes 4 --lanes 4"),
                         ("--model q4", "--model q4 --draft-k 3"), ("Exit status: 0", "Exit status: 5")]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                lanes.compare(PROMPTS, [example(2), (log.replace(old, new), out)])
        with self.assertRaises(ValueError):
            lanes.compare(PROMPTS, [example(2), example(2)])

    def test_completion(self):
        log, out = example(4)
        for corrupted in [out.replace("248046", "31"), out.replace("[11, 11]", "[12, 11]"),
                          out.replace("true", "false"), out.replace("[11, 11]", "[248044, 11]"),
                          out.replace("[13]", "[true]"), out.replace('"C"', '"D"'),
                          out.replace("[13]", "[248320]"), out + out, "\n".join(reversed(out.splitlines()))]:
            with self.subTest(corrupted=corrupted), self.assertRaises(ValueError):
                lanes.compare(PROMPTS, [example(2), (log, corrupted)])

    def test_clocks(self):
        log, out = example(4)
        for old, new in [("lane=3", "lane=1"), ("T4 40-layer", "T2 40-layer"),
                         ("steps=4", "steps=5"), ("175.0", "177.0"), ("10.000", "11.000"),
                         ("prompt_tok=7", "prompt_tok=5"), ("40.0ms", "30.0ms")]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                lanes.measure(PROMPTS, log.replace(old, new), out)

    def test_duplicated_prompt(self):
        # Two different IDs with the very same prompt and limit.
        raw = jsonl([ROWS[0], ROWS[1], dict(ROWS[2], prompt_ids=ROWS[0]["prompt_ids"]), ROWS[3]]).encode()
        log, out = example(4)
        answers = lanes.b2.jsonl(out)
        answers[1]["prompt_tokens"] = 2
        log = log.replace(DIGEST, hashlib.sha256(raw).hexdigest())
        greedy = log.replace("--temperature 0.7", "--temperature 0")
        with self.assertRaisesRegex(ValueError, "identical greedy prompt"):
            lanes.measure(raw, greedy, jsonl(answers))
        # The engine seeds each sampled request with seed ^ (index << 16),
        # so a sampled duplicate may differ and is not compared.
        with self.assertRaises(ValueError) as caught:
            lanes.measure(raw, log, jsonl(answers))
        self.assertNotIn("identical", str(caught.exception))

    def test_batch_clock(self):
        two, four = lanes.compare(PROMPTS, [example(2), example(4)], queue_clock=True)["runs"]
        # At 10 ms/step the predictions occur on steps 2, 3, 4 and 5 vs 1, 1, 2 and 3.
        # Admission timestamps alone do not determine the queue wait.
        self.assertEqual(two["admitted_p50_ms"], four["admitted_p50_ms"])
        self.assertEqual(two["batch_first_p50_ms"], [34.99925, 35.05075])
        self.assertEqual(two["batch_first_p95_ms"], [49.9985, 50.05])
        self.assertEqual(four["batch_first_p50_ms"], [14.9995, 20.05125])
        self.assertEqual(four["batch_first_p95_ms"], [29.9995, 30.0505])
        log, text = example(2)
        for malformed in (log.replace("10.000 ", "10.00 "), log.replace("50.0ms", "50ms")):
            with self.assertRaisesRegex(ValueError, "timer precision"):
                lanes.measure(PROMPTS, malformed, text, queue_clock=True)

    def test_impossible_timestamps(self):
        # Both prompts predict on the same step. The later admission cannot
        # have a larger elapsed time to the shared timestamp.
        order = [(1, 0, "x"), (1, 1, "y")]
        rows = [dict(lane=i, prompt=1, generated=1, decode_ms=0, ttft_ms=t)
                for i, t in enumerate((5, 7))]
        with self.assertRaisesRegex(ValueError, "inconsistent lane clocks"):
            lanes.lane_clock.bounds(order, rows, 10)
        rows[0]["ttft_ms"] = 8
        with self.assertRaisesRegex(ValueError, "exceed batch wall"):
            lanes.lane_clock.bounds(order, rows, 6)
        d = lanes.lane_clock.bounds(order, rows, 10)
        self.assertEqual(d["batch_first_p50_ms"], d["batch_first_p95_ms"])
        self.assertEqual(d["batch_first_p50_ms"], [7.9995, 10.05])

    def test_invocation_and_batch_record_order(self):
        log, out = example(4)
        lines = log.splitlines()
        digest, checked, command, layout, panel, *rest = lines
        answer_rows, done, status = rest[:-2], rest[-2], rest[-1]
        wrong = "0"*64 + "  requests.jsonl"
        solo = panel.replace("T4 ", "solo lane-0 T4 ")
        for bad in [lines[2:] + lines[:2], [wrong] + lines, [wrong.replace("  ", " *")] + lines,
                    lines + ["requests.jsonl: FAILED"], [checked, digest] + lines[2:],
                    [digest, checked, layout, command, panel] + rest,
                    lines[:5] + [solo] + rest, lines[:4] + [panel + " extra"] + rest,
                    lines[:3] + [layout + " mixed_slot_ctxs=[4096]"] + lines[4:],
                    lines[:5] + [done] + answer_rows + [status], lines[:-2] + [status, done]]:
            with self.subTest(lines=bad), self.assertRaises(ValueError):
                lanes.measure(PROMPTS, "\n".join(bad), out, queue_clock=True)

    def test_sampler_argument_ranges(self):
        log, out = example(4)
        lanes.measure(PROMPTS, log.replace("--top-p .9", "--top-p 0"), out)
        for old, new in [("8842", "8_842"), ("8842", str(2**64)), ("0.7", "1e40"),
                         ("0.7", "1e-40"), ("0.7", ".5_7"), ("--max-new 4", "--max-new 0"),
                         ("--top-p .9", "--top-p 1.1"), ("--top-k 32", "--top-k -1")]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                lanes.measure(PROMPTS, log.replace(old, new), out)

    def test_context_and_eos(self):
        q = [dict(id="full", prompt_ids=[1]*4096, max_new=8)]
        y = {"full": dict(generated_ids=[248044], stopped_by_eos=False)}
        self.assertEqual(lanes.replay(q, y, 2, True), [(4096, 0, "full")])
        with self.assertRaises(ValueError):
            lanes.replay(q, y, 2, False)
        y["full"]["generated_ids"].append(4)
        with self.assertRaises(ValueError):
            lanes.replay(q, y, 2, True)

    def test_malformed_prompts(self):
        for rows in [[], ROWS*2, [dict(ROWS[0], max_new=True)], [dict(ROWS[0], prompt_ids=[-1])],
                     [dict(ROWS[0], prompt_ids=[1]*4097)]]:
            with self.assertRaises(ValueError):
                lanes.inputs(jsonl(rows).encode())


if __name__ == "__main__":
    unittest.main()
