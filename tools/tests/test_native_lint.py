"""The OpenRattle lint runner: what it plans, how it turns warnings into failures, and what it refuses. Needs no compiler."""

import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rattle"))
import identity  # noqa: E402
import native_lint as lint  # noqa: E402

COMPILER = """#!/usr/bin/env python3
import os
from pathlib import Path
import sys

args = sys.argv[1:]
assert args[0] == "lint", args
crate = args[args.index("--crate-name") + 1]
out = Path(args[args.index("--output") + 1])
entry = Path(args[-1])
assert entry.is_file(), f"missing staged entry {entry}"
mode = os.environ.get("FAKE_LINT_MODE", "")
if not mode:
    marker = Path(__file__).with_name("mode")
    mode = marker.read_text().strip() if marker.is_file() else "clean"
if mode == "warn" and crate == "gaudium_files" and "--tests" not in args:
    msg = "warning: unused variable: `x` [unused_variables]\\n --> ./gaudium/files/src/lib.rs:1:1\\n\\nfound 1 warning\\n"
    sys.stderr.write(msg)
    out.write_text(msg, encoding="utf-8")
    raise SystemExit(0)
if mode == "error" and crate == "gaudium_files":
    sys.stderr.write("error: denied lint [dead_code]\\n")
    raise SystemExit(1)
out.write_text("", encoding="utf-8")
"""


class PlanningTests(unittest.TestCase):
    def test_default_plan_covers_inner_crates_engine_features_binaries_and_contracts(self):
        passes = lint.plan_passes(lint.TARGETS, include_tests=True)
        self.assertEqual({item.target for item in passes}, set(lint.TARGETS))
        engine_passes = [item for item in passes if item.target == "engine"]
        # Three feature sets (release, rapid-stage, rapid-family), each with and without --tests.
        self.assertEqual(len(engine_passes), 6)
        self.assertTrue(all("openrattle-native" in item.features for item in engine_passes))
        self.assertTrue(any("rapid-stage" in item.features and item.tests for item in engine_passes))
        self.assertTrue(any("rapid-family" in item.features and not item.tests for item in engine_passes))
        # Contracts run without --tests so #[cfg(not(test))] fn main() is checked.
        contract_passes = [item for item in passes if item.target == "contracts"]
        self.assertTrue(all(not item.tests for item in contract_passes))
        self.assertIn("test-support",
                      next(item.features for item in contract_passes if item.label == "gaudium_both (test-support)"))

    def test_no_tests_skips_test_passes_only(self):
        with_tests = lint.plan_passes(("files", "engine", "bins", "contracts"), include_tests=True)
        without_tests = lint.plan_passes(("files", "engine", "bins", "contracts"), include_tests=False)
        self.assertTrue(any(item.tests for item in with_tests))
        self.assertFalse(any(item.tests for item in without_tests))
        self.assertEqual([item for item in with_tests if not item.tests], without_tests)

    def test_staging_keeps_test_fixtures_out_of_production_passes(self):
        passes = lint.plan_passes(("engine",), include_tests=True)
        _, staged = lint.snapshot_passes(passes)
        prod_files = staged[("gaudium", "src/lib.rs", False)]
        test_files = staged[("gaudium", "src/lib.rs", True)]
        self.assertNotIn(Path("gaudium/tests/support/source_literals.rs"), prod_files)
        self.assertIn(Path("gaudium/tests/support/source_literals.rs"), test_files)


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.compiler = self.root / "rattle"
        self.compiler.write_text(COMPILER, encoding="utf-8")
        self.compiler.chmod(0o755)
        self.mode_file = self.root / "mode"
        self.tool = {
            "RATTLE_COMPILER": str(self.compiler),
            "RATTLE_SOURCE_COMMIT": "3d2219393",
            "RATTLE_COMPILER_SHA256": "deadbeef",
        }
        self.report = {"source": {"commit": "3d2219393"}, "compiler": {"sha256": "deadbeef"}}

    def run_main(self, *argv, mode="clean", inspect_side_effect=None, snapshot_side_effect=None):
        self.mode_file.write_text(mode, encoding="utf-8")
        stdout, stderr = io.StringIO(), io.StringIO()
        inspect_mock = (patch.object(identity, "inspect_toolchain", side_effect=inspect_side_effect)
                        if inspect_side_effect else
                        patch.object(identity, "inspect_toolchain", return_value=(self.report, self.tool)))
        snap_ctx = (patch.object(lint, "snapshot_passes", side_effect=snapshot_side_effect)
                    if snapshot_side_effect else contextlib.nullcontext())
        with inspect_mock, snap_ctx, \
                patch.dict(os.environ, {"CARGO_TARGET_DIR": str(self.root / "target")}), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                lint.main(list(argv))
                code = 0
            except SystemExit as exc:
                code = exc.code
        return code, stdout.getvalue(), stderr.getvalue()

    def test_clean_lint_passes_and_verifies_in_prove_mode(self):
        calls = []

        def fake_inspect(*, mode):
            calls.append(mode)
            return self.report, self.tool

        code, out, err = self.run_main("files", "decisions", "--jobs", "2", inspect_side_effect=fake_inspect)
        self.assertEqual(code, 0, f"{code}: {out}\n{err}")
        self.assertEqual(calls, ["prove", "prove"])
        self.assertIn("Native OpenRattle lint passed: 4 checks across files, decisions", out)

    def test_exit_zero_with_warning_output_fails_closed(self):
        code, _, _ = self.run_main("files", "--no-tests", mode="warn")
        self.assertIsInstance(code, str)
        self.assertIn("Native OpenRattle lint FAILED", code)
        self.assertIn("unused variable: `x`", code)

    def test_compiler_error_exit_fails_closed(self):
        code, _, _ = self.run_main("files", "--no-tests", mode="error")
        self.assertIsInstance(code, str)
        self.assertIn("gaudium_files: rattle lint failed", code)
        self.assertIn("denied lint", code)

    def test_detects_toolchain_change_during_lint(self):
        changed = ({"source": {"commit": "other"}, "compiler": {"sha256": "deadbeef"}}, self.tool)
        with self.assertRaisesRegex(identity.IdentityError, "OpenRattle inputs changed during lint"):
            self.run_main("files", "--no-tests", inspect_side_effect=[(self.report, self.tool), changed])

    def test_detects_source_change_during_lint(self):
        passes = lint.plan_passes(("files",), include_tests=False)
        real_sources, real_staged = lint.snapshot_passes(passes)
        tampered = ({**real_sources, Path("gaudium/files/src/lib.rs"): "0" * 64}, real_staged)
        code, _, _ = self.run_main("files", "--no-tests",
                                   snapshot_side_effect=[(real_sources, real_staged), tampered])
        self.assertEqual(code, "source changed during lint, retry the check")

    def test_rejects_invalid_cli_arguments_and_dispatches_from_native(self):
        code, _, err = self.run_main("no-such-crate")
        self.assertEqual(code, 2)
        self.assertIn("unknown target no-such-crate", err)
        code, _, err = self.run_main("files", "--jobs", "0")
        self.assertEqual(code, 2)
        self.assertIn("--jobs takes a positive number", err)

        native_driver = Path(__file__).resolve().parents[1] / "rattle" / "native"
        help_run = subprocess.run([sys.executable, "-B", native_driver, "lint", "--help"],
                                  capture_output=True, text=True, timeout=10)
        self.assertEqual(help_run.returncode, 0, help_run.stderr)
        self.assertIn("usage: tools/rattle/native lint", help_run.stdout)


if __name__ == "__main__":
    unittest.main()
