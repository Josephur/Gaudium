"""Card-free checks for the before and after Qwen4 decode trace formats."""

import csv
from io import StringIO
import unittest

from q4_direct_profile import CHECKS, FIELDS, interval, summarize


def trace(programs=3, readback=False, **bad):
    stream = StringIO()
    fields = FIELDS + (CHECKS if programs == 3 else [])
    if readback:
        fields.append("mme_readback_ns")
    writer = csv.DictWriter(stream, fields, delimiter="\t")
    writer.writeheader()
    for row in (5, 6):
        for i in range(programs):
            start = row * 10000000 + i * 75000
            record = dict.fromkeys(fields, 0)
            record.update(row=row, program=i, start_tick=start, end_tick=start + 50000,
                          span_ticks=50000, gap_ticks=25000 if i else 0, credits=80,
                          patched=640 // (programs - 1) if i < programs - 1 else 0,
                          check_ns=100000)
            if programs == 3:
                record.update(sob_check_ns=10000, sob_clear_ns=5000, mme_check_ns=85000)
            if readback:
                record.update(mme_readback_ns=80000 if i < programs - 1 else 0)
            if row == 6 and i == 1:
                record.update(bad)
            writer.writerow(record)
    stream.seek(0)
    return stream


class DecodeProfile(unittest.TestCase):
    def test_same_units_for_both_schedules(self):
        for count in (3, 41):
            s = summarize(trace(count), 2)
            self.assertEqual(s["programs"], count)
            self.assertEqual(s["credits"], count * 80)
            self.assertEqual(s["within_ms"], count)
            self.assertEqual(s["gaps_ms"], (count - 1) / 2)
            self.assertEqual(s["span_ms"] + s["between_rows_ms"], 200)
            self.assertAlmostEqual(s["check_ms"], count / 10)
            if count == 3:
                self.assertAlmostEqual(s["mme_check_ms"], 0.255)
            else:
                self.assertNotIn("mme_check_ms", s)

    def test_readback_is_included_in_mme_check(self):
        earlier = summarize(trace(), 2)
        current = summarize(trace(readback=True), 2)
        self.assertAlmostEqual(current.pop("mme_readback_ms"), 0.16)
        self.assertEqual(current, earlier)
        with self.assertRaisesRegex(ValueError, "readback exceeds MME check"):
            summarize(trace(readback=True, mme_readback_ns=85001), 2)

    def test_torn_rows_and_bad_counters(self):
        for bad in (dict(patched=319), dict(credits=0), dict(program=0), dict(row=7),
                    dict(end_tick=0), dict(start_tick=-1), dict(span_ticks=49999),
                    dict(gap_ticks=25001), dict(check_ns=99999), dict(mme_check_ns="")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                summarize(trace(**bad), 2)
        with self.assertRaises(ValueError):
            summarize(trace(), 3)
        with self.assertRaises(ValueError):
            summarize(StringIO("\n".join(trace().read().splitlines()[:-1])), 2)

    def test_wrapping_clock(self):
        self.assertEqual(interval((1 << 64) - 2, 5), 7)
        with self.assertRaises(ValueError):
            interval(90, 89)
