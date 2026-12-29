"""Unit tests for tools/nic_insight/taps.py GDMTAPS1 reader completeness checks (#1086)."""
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import warnings

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / "nic_insight"))

import taps  # noqa: E402


def build_capture(requests, *, include_end=None, hidden=4, nkv=1, gq=2, dh=4, elem=2, layer=0):
    """Build a synthetic GDMTAPS1 capture buffer.

    `include_end`: optional list of booleans per request controlling whether tag 3 (0 key dumps)
    is written after that request's steps (defaults to True for every request).
    Each step entry is `(cursor, tin, tout)` (defaulting `lp` to `-0.25`) or
    `(cursor, tin, tout, lp)` for explicit per-row log-probabilities (including `float("nan")`).
    """
    if include_end is None:
        include_end = [True] * len(requests)
    buf = bytearray()
    buf += b"GDMTAPS1"
    buf += struct.pack("<6I", hidden, nkv, gq, dh, elem, 1)
    name = f"L{layer}_out".encode()
    buf += struct.pack("<I", len(name)) + name + struct.pack("<2I", 0, layer)
    for req_steps, end_mark in zip(requests, include_end):
        buf += struct.pack("<II", 1, 2) + struct.pack("<2i", 10, 11)
        for step in req_steps:
            cursor, tin, tout = step[:3]
            lp = step[3] if len(step) > 3 else -0.25
            buf += struct.pack("<5IQ", 2, 0, 0, 1, 1, cursor)
            buf += struct.pack("<iif", tin, tout, lp)
            raw = np.full((1, hidden), 0x3F80, dtype="<u2").tobytes()
            buf += struct.pack("<I", len(raw)) + raw
        if end_mark:
            buf += struct.pack("<II", 3, 0)
    return bytes(buf)


class TestTapsReader(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def check_direct_capture(self, family, layer):
        path = self.root / f"{family}.bin"
        complete = build_capture([[(2, 11, 12)]], layer=layer)
        path.write_bytes(complete)
        capture = taps.Capture(path)
        self.assertTrue(capture.requests[0]["finished"])
        self.assertEqual(capture.tensors, [(f"L{layer}_out", 0, layer)])
        self.assertEqual(len(capture.requests[0]["steps"]), 1)

        path.write_bytes(complete[:-8])
        with self.assertRaisesRegex(ValueError, "missing tag-3 end record"):
            taps.Capture(path)

    def test_finished_qwen3_direct_capture_reads_and_cut_capture_is_refused(self):
        self.check_direct_capture("qwen3", 30)

    def test_finished_gemma4_direct_capture_reads_and_cut_capture_is_refused(self):
        self.check_direct_capture("gemma4", 47)

    def test_unmasked_finite_and_masked_nan_logprobs_are_distinguished_by_probe_training(self):
        import train_probes  # noqa: E402

        path = self.root / "gemma4-lp.bin"
        path.write_bytes(
            build_capture(
                [[(2, 11, 12, -0.1), (3, 12, 13, -1.5), (4, 13, 14, float("nan"))]],
                layer=47,
            )
        )
        cap = taps.Capture(path)
        lps = [float(st["rows"]["lp"][0]) for st in cap.requests[0]["steps"]]
        self.assertAlmostEqual(lps[0], -0.1, places=5)
        self.assertAlmostEqual(lps[1], -1.5, places=5)
        self.assertTrue(np.isnan(lps[2]))

        class FakeTok:
            id_of = {}

            def bytes_of(self, _tid):
                return b"word"

        rows = train_probes.rows_of(cap, FakeTok(), ["00_en_test.txt"], False, unsure_below=0.5)
        self.assertEqual(rows[0]["labels"]["uncertain"], 0)
        self.assertEqual(rows[1]["labels"]["uncertain"], 1)
        self.assertNotIn("uncertain", rows[2]["labels"])

    def test_complete_capture_with_zero_key_dumps_reads_cleanly(self):
        path = self.root / "complete.bin"
        path.write_bytes(build_capture([[(2, 11, 12), (3, 12, 13)], [(2, 11, 14)]]))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cap = taps.Capture(path)
        self.assertEqual(caught, [])
        self.assertEqual(len(cap.requests), 2)
        self.assertTrue(all(r["finished"] for r in cap.requests))
        self.assertEqual(cap.unfinished_requests, [])
        self.assertIsNone(cap.completeness_note)
        self.assertEqual(len(cap.requests[0]["steps"]), 2)
        self.assertEqual(len(cap.requests[1]["steps"]), 1)

    def test_cut_between_records_is_refused_by_default_and_mixed_even_with_legacy(self):
        # Single request cut before tag 3.
        cut_single = self.root / "cut-single.bin"
        cut_single.write_bytes(build_capture([[(2, 11, 12)]], include_end=[False]))
        with self.assertRaisesRegex(ValueError, "not finished.*cannot be checked for completeness"):
            taps.Capture(cut_single)

        # Two requests: first ended with tag 3, second cut before tag 3 -> always refused.
        cut_mixed = self.root / "cut-mixed.bin"
        cut_mixed.write_bytes(
            build_capture([[(2, 11, 12)], [(2, 11, 14)]], include_end=[True, False])
        )
        for allow_legacy in (False, True):
            with self.assertRaisesRegex(ValueError, "cut GDMTAPS1 capture.*not finished"):
                taps.Capture(cut_mixed, allow_legacy=allow_legacy)

    def test_truncated_mid_record_is_always_refused(self):
        full = build_capture([[(2, 11, 12)]], include_end=[False])
        for cut_at in (12, 36, len(full) - 3):
            path = self.root / f"trunc-{cut_at}.bin"
            path.write_bytes(full[:cut_at])
            for allow_legacy in (False, True):
                with self.assertRaisesRegex(ValueError, "truncated|not a tap capture"):
                    taps.Capture(path, allow_legacy=allow_legacy)

    def test_old_file_without_end_records_reads_with_allow_legacy_and_clear_warning(self):
        old_path = self.root / "old.bin"
        old_path.write_bytes(
            build_capture([[(2, 11, 12)], [(2, 11, 14)]], include_end=[False, False])
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cap = taps.Capture(old_path, allow_legacy=True)
        self.assertEqual(len(cap.requests), 2)
        self.assertTrue(all(not r["finished"] for r in cap.requests))
        self.assertEqual(cap.unfinished_requests, [0, 1])
        self.assertIsNotNone(cap.completeness_note)
        self.assertIn("cannot be checked for completeness", cap.completeness_note)
        self.assertEqual(len(caught), 1)
        self.assertIn("cannot be checked for completeness", str(caught[0].message))


if __name__ == "__main__":
    unittest.main()
