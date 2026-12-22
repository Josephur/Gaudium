import hashlib
import json
import unittest

import prefill


def jsonl(rows):
    return "".join(json.dumps(row) + "\n" for row in rows)


LENGTHS = [265, 17, 9]
OUTPUTS = [[21, 248046], [1, 2, 3], [248044]]
PROMPTS = jsonl(dict(id=str(i), prompt_ids=[i]*n, max_new=3) for i, n in enumerate(LENGTHS)).encode()
DIGEST = hashlib.sha256(PROMPTS).hexdigest()


def run(width, ctx=4096, *, split=False, reset=False, prefill_ms=10):
    option = "" if width == 8 else f"--q4-prompt-{width} "
    batch = "[q4-batch] "
    log = [DIGEST + "  p", "p: OK", f"--q4-direct-batch --model m --kernels k {option}--lanes 1 "
           f"--max-ctx {ctx} --temperature 0 --seed 42 --max-new 3 --prompts p --out o",
           batch + f"layout ready: lanes=1 (width=1) max_ctx={ctx} (nch={ctx // 4096}) HBM=67.00 GiB "
           "(weights=65.00 GiB, kv=0.25 GiB, recurrent=0.50 GiB, scratch=256.0 MiB)"]
    for rows in ([1] if split else [1, 8]) + ([width] if width > 8 else []):
        sections = (20 if split else 10) if rows == 256 else 1
        log.append(batch + f"T{rows} 40-layer Compact-MME DAGs ready (sections={sections}, free_pages={9999-rows})")
    if reset:
        log.append(batch + "prompt and reset programs ready (free_pages=9700)")
    log.append(batch + "weights uploaded in 90.00s")
    # With T8 the final two prompts take 3 and 2 steps. Without T8
    # each of the 9 + 17 + 9 remaining positions uses a separate step.
    first = {8: 34, 128: 4, 256: 3}[width]
    counts = [10, 17, 9] if split else [first, 3, 2]
    answers = []
    for i, (n, ids, tiles) in enumerate(zip(LENGTHS, OUTPUTS, counts, strict=True)):
        answers.append(dict(id=str(i), prompt_tokens=n, generated_ids=ids, stopped_by_eos=i != 1))
        ms = tiles * prefill_ms
        log.append(batch + f"lane=0 prompt={n} generated={len(ids)} ttft_ms={ms}.000 "
                   f"prefill_tok_s={1000*n/ms:.3f} decode_ms={(len(ids)-1)*10}.000 "
                   f"decode_tok_s={100 if len(ids)>1 else 0}.000")
    steps = sum(counts) + 3
    wall = sum(counts) * prefill_ms + 30
    log.append(batch + f"DONE: completed=3 steps={steps} ({wall/steps:.2f} ms/step) prompt_tok=291 gen_tok=6 "
               f"wall={wall}.0ms gen_tps={6000/wall:.1f} tok/s total_tps={297000/wall:.1f} tok/s")
    log.append("Exit status: 0")
    return "\n".join(log), jsonl(answers)


class Prefill(unittest.TestCase):
    def test_output_rate_below_summary_precision(self):
        log, out = run(256)
        zero = log.replace("gen_tps=54.5", "gen_tps=0.0")
        with self.assertRaisesRegex(ValueError, "rounded zero"):
            prefill.measure(PROMPTS, zero, out)
        slow, out = run(256, prefill_ms=20_000)
        self.assertIn("gen_tps=0.0 ", slow)
        _, _, report = prefill.measure(PROMPTS, slow, out)
        self.assertAlmostEqual(report["scheduler_output_tps"], 6 / 160.030)

    def test_reset_and_single_row_tail(self):
        for ctx in (303_104, 307_200, 1_048_576):
            with self.subTest(ctx=ctx):
                control = run(128, ctx)
                split = ctx > 303_104
                probe = run(256, ctx, split=split, reset=True)
                a, b = prefill.compare(PROMPTS, [control, probe])["runs"]
                self.assertIsNone(a["reset_free_pages"])
                self.assertEqual(b["reset_free_pages"], 9700)
                self.assertEqual(b["prompt_steps"], {1: 35, 256: 1} if split else {1: 3, 8: 4, 256: 1})
                self.assertEqual(b["steps"], 39 if split else 11)

    def test_split_requires_matching_reset_and_schedule(self):
        for bad in [run(256, 303_104, split=True, reset=True), run(256, 307_200, reset=True),
                    run(256, 307_200, split=True), run(128, 307_200, reset=True)]:
            with self.assertRaises(ValueError):
                prefill.measure(PROMPTS, *bad)
        log, out = run(256, 307_200, split=True, reset=True)
        reset = "[q4-batch] prompt and reset programs ready (free_pages=9700)"
        for a, b in [("sections=20", "sections=10"), ("free_pages=9700", "free_pages=9743"),
                     ("free_pages=9700", "free_pages=0"), ("steps=39", "steps=11"),
                     (reset, reset + "\n" + reset), ("T256 ", "T8 ")]:
            with self.subTest(a=a), self.assertRaises(ValueError):
                prefill.measure(PROMPTS, log.replace(a, b), out)

    def test_mixed_lengths(self):
        comparison = prefill.compare(PROMPTS, [run(8), run(128), run(256)])
        self.assertTrue(comparison["identical_outputs"])
        base, half, full = comparison["runs"]
        self.assertEqual([x["steps"] for x in [base, half, full]], [42, 12, 11])
        self.assertEqual(full["prompt_steps"], {1: 3, 8: 4, 256: 1})
        self.assertEqual(full["longest_requests"]["median_ttft_ms"], 30)
        self.assertEqual(half["longest_requests"]["prefill_tps"], 6625)
        self.assertEqual(full["shorter_requests"]["decode_tps"], 100)
        self.assertEqual(full["all_requests"]["decode_steps"], 3)
        self.assertEqual(full["scheduler_ms"], 110)
        self.assertAlmostEqual(full["scheduler_output_tps"], 6000/110)
        self.assertEqual(full["upload_s"], 90)

    def test_configuration(self):
        log, out = run(256)
        for a, b in [("--max-ctx 4096", "--max-ctx 8192"), ("--lanes 1", "--lanes 2"),
                     ("--q4-prompt-256", "--q4-prompt-128"), ("--temperature 0", "--temperature 0.7"),
                     ("--seed 42", "--seed 41"), ("--model m", "--model other"),
                     ("--q4-prompt-256", "--q4-prompt-128 --q4-prompt-256"), ("--out o", "--out o --no-eos"),
                     ("p: OK", "p: OK\np: FAILED"), ("Exit status: 0", "Exit status: 0\nExit status: 1")]:
            with self.subTest(a=a), self.assertRaises(ValueError):
                prefill.compare(PROMPTS, [run(128), (log.replace(a, b), out)])

    def test_separate_kernel_bundles(self):
        log, out = run(256)
        both = [run(128), (log.replace("--kernels k", "--kernels k2"), out)]
        with self.assertRaisesRegex(ValueError, "kernel paths"):
            prefill.compare(PROMPTS, both)
        report = prefill.compare(PROMPTS, both, allow_kernel_change=True)
        self.assertEqual([x["kernels"] for x in report["runs"]], ["k", "k2"])

    def test_invalid_programs_and_totals(self):
        log, out = run(256)
        for a, b in [("steps=11", "steps=12"), ("T8 ", "T1 "), ("nch=1", "nch=2"),
                     ("T256 ", "T128 "), ("sections=1,", "sections=0,"), ("free_pages=9998", "free_pages=16384"),
                     ("free_pages=9991", "free_pages=9999"),
                     ("67.00 GiB", "64.00 GiB"), ("ttft_ms=30", "ttft_ms=31"), ("prompt_tok=291", "prompt_tok=300"),
                     ("wall=110.0", "wall=11.0"), ("lane=0 prompt=", "lane=1 prompt="),
                     ("[q4-batch] weights uploaded in 90.00s\n", "")]:
            with self.subTest(a=a), self.assertRaises(ValueError):
                prefill.measure(PROMPTS, log.replace(a, b), out)

    def test_answers(self):
        log, out = run(256)
        for bad in [out.replace("21,", "22,"), out.replace("248046", "22"),
                    out.replace("248044", "false"), out.replace("true", "false"),
                    "\n".join(reversed(out.splitlines())), out + out]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                prefill.compare(PROMPTS, [run(128), (log, bad)])


if __name__ == "__main__":
    unittest.main()
