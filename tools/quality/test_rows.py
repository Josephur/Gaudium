#!/usr/bin/env python3
"""Host tests of rows.py on small rows with known answers."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rows  # noqa: E402


def bits(x):
    return (np.asarray(x, dtype=np.float32).view(np.uint32) >> 16).astype("<u2")


class Rows(unittest.TestCase):
    def test_equal_rows_have_no_divergence(self):
        a = bits([[0, 1, 2, 3], [4, 0, 0, 0]])
        s = rows.summary(rows.compare(a, a, [3, 1]), 0.25)
        self.assertEqual((s["same_top"], s["differ"], s["kl_mean"], s["ppl_ratio"]), (1.0, 0, 0.0, 1.0))
        self.assertIsNone(s["kl_stderr"])
        self.assertIn("0.0000 (one stretch)", rows.table({"all": s}))

    def test_divergence_ties_and_nll_match_the_formula(self):
        a, b = [[2, 1.75, 0, 0], [8, 0, 0, 0], [1, 0, 0, 0]], [[1.75, 2, 0, 0], [0, 8, 0, 0], [1, 0, 0, 0]]
        r = rows.compare(bits(a), bits(b), [0, 0, 0], batch=2)
        p, q = (np.exp(x) / np.exp(x).sum(axis=1, keepdims=True) for x in (np.array(a), np.array(b)))
        np.testing.assert_allclose(r["kl"], (p * np.log(p / q)).sum(axis=1), atol=1e-12)
        s = rows.summary(r, 0.25)
        # the first difference is a near tie of the reference, the second is not
        self.assertEqual((s["differ"], s["ties"], s["above_1"]), (2, 1, 1))
        self.assertAlmostEqual(s["delta_nll"], float(np.log(p[:, 0] / q[:, 0]).mean()))

    def test_the_error_is_that_between_stretches(self):
        rng = np.random.default_rng(3)
        d = np.repeat(rng.normal(0, 1, 50), 40)     # 50 stretches whose 40 tokens err alike
        self.assertAlmostEqual(rows.block_error(d, np.arange(2000) // 40), d[::40].std(ddof=1) / 50 ** .5, places=12)
        self.assertAlmostEqual(rows.block_error(d, np.arange(2000)), d.std(ddof=1) / 2000 ** .5, places=12)
        self.assertIsNone(rows.block_error(d, np.zeros(2000)))

    def test_nll_is_that_of_compare(self):
        a = bits(np.random.default_rng(1).normal(0, 2, (70, 9)))
        f = np.arange(70) % 9
        np.testing.assert_array_equal(rows.nll(a, f), rows.compare(a, a, f)["nll_a"])

    def test_files_of_other_shapes_are_refused(self):
        a = bits([[0, 1, 2, 3]])
        with self.assertRaises(SystemExit):
            rows.compare(a, bits([[0, 1, 2, 3]] * 2))
        with self.assertRaises(SystemExit):
            rows.compare(a, a, [1, 2])


if __name__ == "__main__":
    unittest.main()
