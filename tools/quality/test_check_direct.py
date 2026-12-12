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
    def test_forcing_checks_full_vocabulary_and_coverage(self):
        ref = ROWS + TOKENS + FORCE
        candidate = CARD + ref + HOST
        self.assertIn("2 full", compare(ref, candidate, rows=2))
        for log in [candidate.replace("1"*64, "a"*64), candidate.replace("@0", "@1"),
                    candidate.replace(ROWS, ""), candidate.replace("0 mismatches", "1 mismatches"),
                    candidate.replace(HOST, ""), candidate.replace("2.718", "3.0")]:
            with self.assertRaises(ValueError):
                compare(ref, log, rows=2)
        with self.assertRaises(ValueError):
            compare(SAVE + ref, RESTORE + candidate, prompts=1)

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


if __name__ == "__main__":
    unittest.main()
