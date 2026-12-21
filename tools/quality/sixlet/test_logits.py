#!/usr/bin/env python3
"""Offline numerical and provenance tests. Only temporary synthetic BF16 files are created."""
from decimal import Decimal as D, localcontext
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import unittest

from compare_logits import compare

HERE = Path(__file__).resolve().parent


def to_bf16(values):
    return b"".join(struct.pack("<f", x)[2:] for x in values)


def from_bf16(blob):
    return [struct.unpack("<f", b"\0\0" + blob[i:i + 2])[0] for i in range(0, len(blob), 2)]


def oracle(x, y, label):
    with localcontext() as ctx:
        ctx.prec = 160
        def softmax(values):
            masses = [(D(v) - D(max(values))).exp() for v in values]
            return [v / sum(masses) for v in masses]
        a, b = softmax(x), softmax(y)
        def kl(p, q):
            return float(sum(u * (u / v).ln() for u, v in zip(p, q)))
        return [float(-a[label].ln()), float(-b[label].ln()), kl(a, b), kl(b, a)]


class Logits(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for name in ("ref", "test", "labels", "rows", "prefix", "log"):
            setattr(self, name, Path(self.tmp.name) / name)
        self.prefix.write_text("1,0\n")

    def files(self, left, right, labels):
        self.ref.write_bytes(to_bf16([x for row in left for x in row]))
        self.test.write_bytes(to_bf16([x for row in right for x in row]))
        self.labels.write_text(",".join(map(str, labels)) + "\n")

    def run_pair(self, vocab=2, **kwargs):
        return compare(self.ref, self.test, self.labels, vocab=vocab, **kwargs)

    def test_known_uniform_and_shift(self):
        self.files([[1, 1], [-2, 2], [0, 0]], [[1, 1], [1, 5], [0, 0]], [0, 1, 0])
        z = self.run_pair()
        self.assertEqual(z["identical_rows"], 2)
        self.assertEqual(z["first_difference"], dict(row=1, vocab_id=0))
        self.assertEqual(z["differing_logits"], 2)
        self.assertEqual(z["kl_reference_to_candidate"]["mean"], 0)
        self.assertEqual(z["kl_candidate_to_reference"]["mean"], 0)
        self.assertEqual(z["reference"]["top1_correct"], 3)
        self.assertAlmostEqual(z["reference"]["nll"], (2 * math.log(2) + math.log1p(math.exp(-4))) / 3, 15)
        self.assertEqual(z["ppl_ratio"], 1)
        self.assertEqual(z["alignment"], "unverified_raw_rows")

    def test_decimal_oracle_and_reverse(self):
        rng = random.Random(19)
        pairs = [([0, 0, 0], [0, 1, 2]), ([1024, 0, -1024], [0, 0, 0]), ([-80, 0, -73], [0, 80, 6]),
               ([1, 0, 1.1], [1, 0, 1.1015625]), ([0, 0, 0], [0, 2.0**-133, 0]),
                 ([1, 0, 0], [1, 2**-30, 0]), ([1, 0, 0], [1, 2**-133, 0])]
        for _ in range(9):
            row = [rng.uniform(-35, 35) for i in range(3)]
            pairs.append((row, [rng.uniform(-35, 35) for i in range(3)]))
        labels = [i % 3 for i in range(len(pairs))]
        self.files(*zip(*pairs), labels)
        z = self.run_pair(3, rows_out=self.rows)
        obs = [json.loads(line) for line in self.rows.read_text().splitlines()]
        self.assertEqual(len(obs), len(pairs))
        for (left, right), label, row in zip(pairs, labels, obs):
            wanted = oracle(from_bf16(to_bf16(left)), from_bf16(to_bf16(right)), label)
            for field, value in zip(("reference_nll", "candidate_nll", "forward_kl", "reverse_kl"), wanted):
                self.assertTrue(math.isclose(row[field], value, rel_tol=4.e-12, abs_tol=1e-110),
                                (field, left, right, row[field], value))
        other = compare(self.test, self.ref, self.labels, vocab=3)
        self.assertAlmostEqual(other["kl_reference_to_candidate"]["mean"], z["kl_candidate_to_reference"]["mean"], 15)
        self.assertAlmostEqual(other["delta_nll"], -z["delta_nll"], 15)
        self.assertAlmostEqual(other["ppl_ratio"] * z["ppl_ratio"], 1, 14)

    def test_finite_extremes(self):
        # Opposing maxima saturate ordinary probability ratios. KL and NLL remain finite.
        mx = struct.unpack("<f", bytes.fromhex("00007f7f"))[0]
        self.files([[mx, -mx]], [[-mx, mx]], [0])
        z = self.run_pair()
        self.assertEqual(z["reference"]["nll"], 0)
        self.assertEqual(z["candidate"]["nll"], 2 * mx)
        self.assertEqual(z["kl_reference_to_candidate"]["mean"], 2 * mx)
        self.assertEqual(z["kl_candidate_to_reference"]["mean"], 2 * mx)
        self.assertIsNone(z["ppl_ratio"])
        self.assertIsNone(z["candidate"]["ppl"])
        json.dumps(z, allow_nan=False)

    def test_bit_equality_and_exit_status(self):
        self.files([[0, 0]], [[0, -0.0]], [0])
        cmd = [sys.executable, str(HERE / "compare_logits.py"), str(self.ref), str(self.test), "--vocab", "2",
             "--labels", str(self.labels), "--require-identical", "--raw"]
        self.assertEqual(subprocess.run(cmd[:-1], capture_output=True).returncode, 2)
        result = subprocess.run(cmd, text=True, capture_output=True)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(json.loads(result.stdout)["differing_logits"], 1)
        self.test.write_bytes(self.ref.read_bytes())
        self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
        self.test.write_bytes(b"")
        self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)

    def test_shapes_finiteness_and_bad_ids(self):
        self.files([[0, 0]], [[0, 0]], [1])
        for blob in (b"", b"\0" * 3, b"\0" * 5, b"\0" * 8,
                     to_bf16([math.nan, 0]), to_bf16([0, math.inf]), to_bf16([-math.inf, 0])):
            self.test.write_bytes(blob)
            with self.assertRaises(ValueError):
                self.run_pair()
        self.test.write_bytes(self.ref.read_bytes())
        for text in ("", ",0", "0,", "-1", "2", "1,,0", "one", "0.0", "0x1"):
            self.labels.write_text(text)
            with self.assertRaises(ValueError):
                self.run_pair()
        self.labels.write_text("0")
        with self.assertRaises(ValueError):
            self.run_pair(0)
        with self.assertRaises(FileExistsError):
            self.run_pair(rows_out=self.ref)

    def test_log_provenance(self):
        self.files([[1, 0], [0, 1]], [[1, 0], [0, 1]], [0, 1])
        trace = "Direct-SCAL\nPROMPT_IDS: [1, 0]\nTOKENS: [0, 1]\n"
        for i, row in enumerate(([1, 0], [0, 1])):
            trace += f"[gaudium] qwen4 row sha256 @{i}: {hashlib.sha256(to_bf16(row)).hexdigest()}\n"
        trace += "[gaudium] sample-check: 2 rows sampled again on the host, 0 mismatches\n"
        trace += "[gaudium] teacher-forced 2 positions: 0 disagree with greedy K=0\n"
        trace += "[gaudium] teacher-forced NLL: 0.313262 | PPL: 1.367879 (2 tokens, top-1 agree: 100.00%)\n"
        trace += "Exit status: 0\n"
        kwargs = dict(reference_log=self.log, candidate_log=self.log, prefix_path=self.prefix)
        self.log.write_text(trace)
        z = self.run_pair(**kwargs)
        self.assertEqual(z["reference"]["verified_row_hashes"], 2)
        for before, after in (("PROMPT_IDS: [1", "PROMPT_IDS: [0"), ("TOKENS: [0, 1]", "TOKENS: [1, 0]"),
                             ("@1", "@2"), ("0 mismatches", "1 mismatches"), ("Exit status: 0", "Exit status: 9"),
                             ("NLL: 0.313", "NLL: 0.314"), ("2 positions", "3 positions")):
            self.log.write_text(trace.replace(before, after))
            with self.assertRaises(ValueError):
                self.run_pair(**kwargs)
        self.log.write_text(trace)
        self.test.write_bytes(to_bf16([0, 1, 1, 0]))
        with self.assertRaisesRegex(ValueError, "SHA256"):
            self.run_pair(**kwargs)
        with self.assertRaises(ValueError):
            self.run_pair(reference_log=self.log)

    def test_real_vocab(self):
        v = 248320
        self.ref.write_bytes(b"\0\0" * v)
        self.test.write_bytes(b"\0\0" * (v - 1) + to_bf16([1.0]))
        self.labels.write_text(str(v - 1))
        z = self.run_pair(v)
        self.assertEqual(z["candidate"]["top1_correct"], 1)
        self.assertEqual(z["first_difference"]["vocab_id"], v - 1)
        self.assertAlmostEqual(z["reference"]["nll"], math.log(v), 14)
        self.assertAlmostEqual(z["candidate"]["nll"], math.log(v - 1 + math.e) - 1, 14)
        self.assertAlmostEqual(z["kl_reference_to_candidate"]["mean"], math.log1p((math.e - 1) / v) - 1 / v, 15)

if __name__ == "__main__":
    unittest.main()
