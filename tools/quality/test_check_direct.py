"""Regression checks for the offline decode comparison."""
import unittest
from check_direct import compare

CARD = "[gaudium] Direct-SCAL ready, no libSynapse.so\n"
TOKENS = "TOKENS: [1, 2]\n"
SAVE = "[gaudium] saved private prefill for 3 tokens (200 state bytes)\n"
RESTORE = "[gaudium] restored 3 prompt tokens from 200 private state bytes\n"
HOST = "[gaudium] sample-check: 2 rows sampled again on the host, 0 mismatches\n"
FORCE = ("[gaudium] teacher-forced 2 positions: 1 disagree with greedy K=0\n"
         "[gaudium] teacher-forced NLL: 1.0 | PPL: 2.718 (2 tokens, top-1 agree: 50.00%)\n")
ROWS = "".join(f"[gaudium] qwen4 row sha256 @{i}: {str(i)*64}\n" for i in (0, 1))


class TestComparison(unittest.TestCase):
    def test_fresh_prefill_checks_commands_inputs_state_and_predictions(self):
        prompt = "PROMPT_IDS: [11, 12, 13]\n[gaudium] request 0: prompt_tokens=3 sampling: greedy\n"
        fingerprint = "[gaudium] qwen4 prefill sha256: " + "e" * 64 + "\n"
        step = "[gaudium] qwen4 step prefill: 3 prompt rows, 3 K=0 launches\n"
        log = prompt + SAVE + fingerprint + TOKENS + HOST
        wave, direct = step + log, CARD + log
        self.assertIn("200 state bytes and 2 greedy", compare(wave, direct, fresh=1))
        for bad in (wave + FORCE, wave + RESTORE, wave + SAVE, wave.replace(SAVE, ""),
                    wave.replace("3 K=0", "2 K=0"), wave.replace("3 prompt", "4 prompt"),
                    wave.replace("11, 12", "12, 11"), wave.replace("greedy", "sampled"),
                    wave.replace(HOST, ""), wave.replace("200", "199"), wave.replace(step, ""),
                    wave.replace(fingerprint, ""), wave.replace("e" * 64, "d" * 64)):
            with self.subTest(wave=bad), self.assertRaises(ValueError):
                compare(bad, direct, fresh=1)
        for bad in (direct + RESTORE, direct + step, direct.replace(HOST, ""),
                    direct.replace("1, 2]", "2, 1]"), direct.replace("0 mismatches", "1 mismatches")):
            with self.subTest(direct=bad), self.assertRaises(ValueError):
                compare(wave, bad, fresh=1)
        with self.assertRaises(ValueError):
            compare(wave * 2, direct * 2, fresh=2)
        with self.assertRaises(ValueError):
            compare(wave, direct, fresh=1, prompts=1)
        restored = direct.replace(SAVE, RESTORE)
        self.assertIn("prefill transfer", compare(wave, restored, prompts=1))
        with self.assertRaises(ValueError):
            compare(wave, restored.replace("e" * 64, "c" * 64), prompts=1)

    def test_forcing_checks_full_vocabulary_and_coverage(self):
        ref = ROWS + TOKENS + FORCE
        candidate = CARD + ref + HOST
        self.assertIn("2 full", compare(ref, candidate, rows=2))
        with self.assertRaises(ValueError):
            compare("PROMPT_IDS: [7]\n" + ref, "PROMPT_IDS: [8]\n" + candidate, rows=2)
        for log in [candidate.replace("1"*64, "a"*64), candidate.replace("@0", "@1"),
                    candidate.replace(ROWS, ""), candidate.replace("0 mismatches", "1 mismatches"),
                    candidate.replace(HOST, ""), candidate.replace("2.718", "3.0")]:
            with self.assertRaises(ValueError):
                compare(ref, log, rows=2)
        with self.assertRaises(ValueError):
            compare(SAVE + ref, RESTORE + candidate, prompts=1)

    def test_independent_prompts_align_at_the_first_completion_row(self):
        prefix = "PROMPT_IDS: [42]\nTOKENS: [7, 8, 1, 2]\n"
        ref = (prefix + FORCE.replace("2 positions", "4 positions")
               + "FORK @1: engine 18 (logit 1) vs forced 8 (logit 0) gap 1\n"
               + "".join(f"[gaudium] qwen4 row sha256 @{i}: {h*64}\n"
                         for i, h in enumerate("ab01")))
        direct = (CARD + HOST + "PROMPT_IDS: [42, 7, 8]\n" + TOKENS + ROWS
                  + FORCE.replace("1 disagree", "0 disagree"))
        self.assertIn("2 full BF16 completion", compare(ref, direct, completion_rows=2))
        for bad in (ref.replace("[42]", "[41]"), ref.replace("7, 8", "8, 7"),
                    ref.replace("FORK @1", "FORK @2"), ref.replace("@0:", "@1:"),
                    ref.replace("0"*64, "a"*64), ref.replace("1 disagree", "2 disagree"), SAVE + ref):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compare(bad, direct, completion_rows=2)
        for bad in (direct.replace(HOST, ""), direct.replace("1, 2", "1, 3"),
                    direct.replace("PROMPT_IDS", "missing"), direct.replace("0 disagree", "1 disagree"),
                    direct.replace("1"*64, "c"*64), RESTORE + direct):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compare(ref, bad, completion_rows=2)
        with self.assertRaises(ValueError):
            compare(ref, direct, completion_rows=1)

    def test_greedy_rejects_truncation_and_unmatched_state(self):
        ref = SAVE + TOKENS
        candidate = CARD + RESTORE + TOKENS
        self.assertIn("2 greedy", compare(ref, candidate, prompts=1))
        for log in [candidate.replace("1, 2", "1"), candidate.replace("1, 2", "1, 3"),
                    candidate.replace(RESTORE, ""), candidate.replace("200", "199"), ref]:
            with self.assertRaises(ValueError):
                compare(ref, log, prompts=1)
        with self.assertRaises(ValueError):
            compare(ref, candidate, prompts=2)

    def test_transfers_in_both_directions_bind_prompts_and_rescoring(self):
        prompt = "PROMPT_IDS: [11, 12, 13]\n[gaudium] request 0: prompt_tokens=3 sampling: greedy\n"
        for wave_action, direct_action in [(SAVE, RESTORE), (RESTORE, SAVE)]:
            wave = wave_action + prompt + TOKENS + HOST
            direct = CARD + direct_action + prompt + TOKENS + HOST
            self.assertIn("2 greedy", compare(wave, direct, prompts=1))
            for bad in [wave + direct_action, wave.replace("11, 12", "12, 11"),
                        wave.replace("PROMPT_IDS", "skipped"), wave.replace("greedy", "T=0.7"),
                        wave.replace("tokens=3", "tokens=4"), wave.replace("0 mismatches", "1 mismatches")]:
                with self.subTest(log=bad), self.assertRaises(ValueError):
                    compare(bad, direct, prompts=1)
            with self.assertRaises(ValueError):
                compare(wave, direct + wave_action, prompts=1)

    def test_independent_scores_reject_archives_on_either_side(self):
        ref = ROWS + TOKENS + FORCE
        direct = CARD + ref + HOST
        for marker in [SAVE, RESTORE]:
            with self.assertRaises(ValueError):
                compare(marker + ref, direct, rows=2)
            with self.assertRaises(ValueError):
                compare(ref, marker + direct, rows=2)

    def test_incomplete_multi_prompt_dumps_are_rejected(self):
        first, second = "PROMPT_IDS: [1, 2, 3]\n", "PROMPT_IDS: [4, 5, 6]\n"
        wave, direct = (SAVE + TOKENS) * 2, CARD + (RESTORE + TOKENS) * 2
        self.assertIn("4 greedy", compare(first + second + wave, first + second + direct, prompts=2))
        for inputs in [first, second + first, first + first]:
            with self.assertRaises(ValueError):
                compare(first + second + wave, inputs + direct, prompts=2)
        with self.assertRaises(ValueError):
            compare(first + wave, first + direct, prompts=2)


if __name__ == "__main__":
    unittest.main()
