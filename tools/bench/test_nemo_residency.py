"""Tests for the NemoChonk command pool report."""

import unittest

from nemo_residency import analyze


LOAD = """[stage 0] session=compact-mme-reports (v2_compact=true, v2_compact_128=true)
[PROFILE prewarm_prefill stage 0] lane=0 T=1024 ctx_bucket=2048 built=true cmd_pages=30 free_pages=64
[PROFILE expert_build stage 0] warm=true block=13 T=1024 class=Reading slot_rows=64 waves=332 live=7168 routed=true dags=4 pages=12 free=52 total=100 table_free=30 table_extent=16
[PROFILE cache_close stage 0] wide=80/1/0 prefill=99/1/0 decode=4/1/1 mtp=0/0/0 (hits/misses/evictions)
[stage 0] v2_moe_prefill: compiled_routed=1 executed_routed=80 executed_static_wide=0 executed_static_short=1
[PROFILE command_pool stage 0] event=close used=60 free=40 total=100 windows=15 table_free=24 table_total=80 table_extent=20
[PROFILE residency stage 0] packed=7/2/1 pages packed=4 decode=7 mtp=2 wide=12 prefill=29
[PROFILE command_pool stage 0] event=released used=6 free=94 total=100 windows=15 table_free=80 table_total=80 table_extent=80
"""


class Residency(unittest.TestCase):
    def test_shared_owners_and_staged_windows(self):
        row, = analyze(LOAD.splitlines(), 1, "compact", True)
        self.assertEqual(row["problems"], [])
        self.assertEqual(row["cache_total"], 54)
        self.assertEqual(row["min_observed_extent"], 16)
        self.assertEqual(row["min_observed_free"], 40)
        self.assertEqual(row["expert_builds"][0]["pages"], 12)

    def test_routed_read_only_needs_its_own_scope_and_executed_counters(self):
        wide = LOAD.replace("v2_compact=true", "v2_compact=false, v2_compact_scope=auto_wide_read")
        narrow = wide.replace("auto_wide_read", "auto_narrow_read, v2_narrow_h64=true")
        both = narrow.replace("auto_narrow_read", "auto_wide_read")
        for data in (wide.replace("T=1024", "T=4096"), narrow, both, both.replace("T=1024", "T=4096")):
            row, = analyze(data.splitlines(), 1, "compact", require_pool=True)
            self.assertFalse(row["problems"])
            mixed = data.replace("executed_static_wide=0", "executed_static_wide=24")
            row, = analyze(mixed.splitlines(), 1, "mixed")
            self.assertFalse(row["problems"])
            row, = analyze(mixed.splitlines(), 1, "compact")
            self.assertTrue(row["problems"])

    def test_refuse_inconsistent_automatic_read_logs(self):
        auto = LOAD.replace("v2_compact=true", "v2_compact=false, v2_compact_scope=auto_narrow_read, v2_narrow_h64=true")
        for src, dst in [("slot_rows=64", "slot_rows=32"), ("T=1024", "T=4096"), ("Reading", "Writing"),
                         ("v2_compact_128=true", "v2_compact_128=false"), ("v2_narrow_h64=true", ""),
                         ("auto_narrow_read", "auto_static"), ("v2_compact=false", "v2_compact=true"),
                         ("routed=true", "routed=false"), ("executed_routed=80", "executed_routed=0")]:
            with self.subTest(src=src):
                row, = analyze(auto.replace(src, dst).splitlines(), 1, "compact")
                self.assertTrue(row["problems"])

    def test_missing_capability_and_rebuilds_are_independent(self):
        data = LOAD.replace("true, v2_compact_128=true", "false, v2_compact_128=false")
        data = data.replace("executed_routed=80 executed_static_wide=0", "executed_routed=0 executed_static_wide=80")
        data = data.replace("99/1/0", "99/161/150").replace("routed=true", "routed=false")
        compact, = analyze(data.splitlines(), 1, "compact")
        self.assertEqual(len(compact["problems"]), 2)
        static, = analyze(data.splitlines(), 1, "static")
        self.assertEqual(static["problems"], ["prompt or expert eviction"])

    def test_partial_or_ambiguous_load_is_refused(self):
        for data in (LOAD + LOAD, LOAD.replace("stage 0", "stage 1"), LOAD.replace("free=40", "free=41"),
                     LOAD.replace("table_extent=20", "table_extent=25"), LOAD.replace("event=close", "event=unknown")):
            with self.assertRaises(ValueError):
                analyze(data.splitlines(), 1)
        row, = analyze(LOAD.replace("prefill=29", "prefill=28").splitlines(), 1)
        self.assertEqual(row["unaccounted_pages"], 1)
        self.assertTrue(row["problems"])

    def test_build_uses_its_own_capacity_before_kernel_staging(self):
        early = LOAD.replace("free=52 total=100", "free=101 total=114")
        row, = analyze(early.splitlines(), 1, require_pool=True)
        self.assertFalse(row["problems"])
        self.assertEqual(row["expert_builds"][0]["total"], 114)
        self.assertEqual(row["pools"]["close"]["total"], 100)

    def test_failed_prewarm_and_replacement_peak(self):
        build = next(s for s in LOAD.splitlines() if "expert_build" in s)
        data = LOAD.replace(build, build+"\n"+build.replace("free=52", "free=9").replace("warm=true", "warm=false"))
        data = data.replace("built=true", "built=false")
        row, = analyze(data.splitlines(), 1)
        self.assertIn("failed prompt prewarm", row["problems"])
        self.assertEqual(row["warm_keys"], 0)
        self.assertEqual(row["min_observed_free"], 9)
        self.assertEqual(row["pages"]["wide"], 12)
        self.assertEqual(len(row["expert_builds"]), 2)
        self.assertFalse(row["expert_builds"][1]["warm"])

    def test_missing_records_and_inconsistent_geometry(self):
        for src, dst in [("slot_rows=64", "slot_rows=0"), ("live=7168", "live=-1"),
                         ("table_extent=16", "table_extent=31"), ("free=52", "free=94"),
                         ("event=released", "event=close"), ("routed=true", "routed=maybe")]:
            with self.subTest(dst=dst), self.assertRaises(ValueError):
                analyze(LOAD.replace(src, dst).splitlines(), 1)
        row, = analyze(LOAD.replace("v2_compact_128=true", "v2_compact_128=false").splitlines(), 1)
        self.assertTrue(row["problems"])
        data = [line for line in LOAD.splitlines() if "expert_build" not in line]
        row, = analyze(data, 1, require_pool=True)
        self.assertIn("missing builds for resident experts", row["problems"])

    def test_no_invented_capacity_for_old_logs(self):
        legacy = [s for s in LOAD.splitlines() if "command_pool" not in s]
        row, = analyze(legacy, 1)
        self.assertIsNone(row["unaccounted_pages"])
        self.assertFalse(row["problems"])
        row, = analyze(legacy, 1, require_pool=True)
        self.assertTrue(row["problems"])


if __name__ == "__main__":
    unittest.main()
