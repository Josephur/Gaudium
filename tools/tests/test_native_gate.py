"""Exercise the public check-native command with stand-in native programs."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


TOOLS = Path(__file__).resolve().parents[1]
RECORDER = """#!/usr/bin/env python3
import json
import os
from pathlib import Path
import sys

name = Path(__file__).name
args = sys.argv[1:]
with open(os.environ["CHECK_TRACE"], "a") as trace:
    trace.write(json.dumps([name, args, os.environ.get("GAUDIUM_OPENRATTLE_COMMIT")]) + "\\n")
if os.environ.get("CHECK_FAILURE") == name:
    raise SystemExit(7)
if name == "native":
    path = Path(os.environ["CARGO_TARGET_DIR"]) / args[0]
    path.parent.mkdir(parents=True, exist_ok=True)
    code = Path(__file__).read_text()
    if os.environ.get("CHECK_MISMATCH") and "--no-cache" in args:
        code += "\\n# different binary\\n"
    path.write_text(code)
    path.chmod(0o755)
    print(path)
elif name == "rapid-stage" and args == ["kernels"]:
    print("add_norm_gaudi2.o\\t" + "0" * 96)
"""


class NativeGateTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.tools = self.root / "tools"
        self.rattle = self.tools / "rattle"
        self.rattle.mkdir(parents=True)
        for relative in ("check-native", "rattle/native_source.py"):
            shutil.copyfile(TOOLS / relative, self.tools / relative)
        for name in ("identity.py", "native", "check-checkpoint"):
            path = self.rattle / name
            path.write_text(RECORDER, encoding="utf-8")
            path.chmod(0o755)
        self.env = {**os.environ, "CHECK_TRACE": str(self.root / "trace"),
                    "RATTLE_HOME": str(self.root / "prebuilt toolchain"),
                    "GAUDIUM_OPENRATTLE_COMMIT": "override"}

    def run_gate(self, *args, **env):
        return subprocess.run([sys.executable, "-B", self.tools / "check-native", *args],
                              cwd=self.root.parent, env={**self.env, **env},
                              capture_output=True, text=True, timeout=10)

    def native(self, *args, **env):
        return self.run_gate("--sdk", self.root / "prebuilt sdk", "--target-dir",
                             self.root / "target", *args, **env)

    def trace(self):
        return [json.loads(row) for row in (self.root / "trace").read_text().splitlines()]

    def test_source_only_fails_on_a_production_import_of_command_ext(self):
        source = self.root / "gaudium/src/calibrate.rs"
        source.parent.mkdir(parents=True)
        source.write_text("use std::os::unix::process::CommandExt;\n")
        result = self.run_gate("--source-only", RATTLE_HOME="")
        self.assertEqual(result.returncode, 1)
        self.assertIn("gaudium/src/calibrate.rs:1: CommandExt", result.stderr)
        self.assertFalse((self.root / "trace").exists())

    def test_refuses_a_missing_toolchain_before_doing_any_build(self):
        result = self.native(RATTLE_HOME="")
        self.assertEqual(result.returncode, 1)
        self.assertIn("set RATTLE_HOME to the prebuilt pinned checkout", result.stderr)
        self.assertFalse((self.root / "trace").exists())

    def test_build_and_run_all_native_contracts_with_an_explicit_cache(self):
        result = self.native("--cache", self.root / "trusted cache")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("match byte for byte", result.stdout)
        trace = self.trace()
        self.assertEqual(trace[0], ["identity.py", ["--mode", "build"], None])
        self.assertTrue(all(override is None for _, _, override in trace))
        builds = [args for name, args, _ in trace if name == "native"]
        self.assertEqual([args[0] for args in builds],
                         ["gaudium", "gaudium", "host-check", "environment-check", "process-check",
                          "panic-check", "checkpoint", "decoder-check"])
        self.assertIn("--cache", builds[0])
        self.assertIn("--no-cache", builds[1])
        self.assertEqual([name for name, _, _ in trace if name not in {"native", "identity.py"}],
                         ["gaudium", "host-check", "environment-check", "process-check",
                          "panic-check", "check-checkpoint", "decoder-check",
                          "decoder-check"])
        self.assertEqual(trace[-1][1], ["--engine", str(self.root / "target/gaudium")])

    def test_mismatch_stops_the_gate_before_running_binaries(self):
        result = self.native("--cache", self.root / "cache", CHECK_MISMATCH="1")
        self.assertEqual(result.returncode, 1)
        self.assertIn("cached and uncached gaudium executables differ", result.stderr)
        self.assertEqual([name for name, _, _ in self.trace()], ["identity.py", "native", "native"])

    def test_a_contract_failure_fails_the_gate_without_implicit_caching(self):
        result = self.native(CHECK_FAILURE="process-check")
        self.assertEqual(result.returncode, 1)
        self.assertIn("Run process-check failed", result.stderr)
        trace = self.trace()
        self.assertEqual(trace[-1][0], "process-check")
        self.assertTrue(all("--no-cache" in args for name, args, _ in trace if name == "native"))

    def test_lint_runs_only_when_asked_for(self):
        self.assertEqual(self.run_gate("--source-only", "--lint", RATTLE_HOME="").returncode, 2)
        self.native()
        self.assertFalse([args for name, args, _ in self.trace() if name == "native" and args[0] == "lint"])
        result = self.native("--lint")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("OpenRattle lint", result.stdout)
        self.assertEqual(self.trace()[-1][:2], ["native", ["lint"]])

    def test_the_unit_tests_run_only_when_asked_for(self):
        self.assertEqual(self.run_gate("--source-only", "--unit-tests", RATTLE_HOME="").returncode, 2)
        self.native()
        self.assertFalse([args for name, args, _ in self.trace() if name == "native" and args[0] == "test"])
        result = self.native("--unit-tests")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("unit tests of the inner crates", result.stdout)
        self.assertEqual(self.trace()[-1][:2], ["native", ["test", "--sdk", str(self.root / "prebuilt sdk")]])

    def test_rapid_flag_builds_and_smoke_checks_both_rapid_binaries(self):
        bad = self.run_gate("--source-only", "--rapid", RATTLE_HOME="")
        self.assertEqual(bad.returncode, 2)
        result = self.native("--rapid")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("engine and Rapid smoke checks", result.stdout)
        trace = self.trace()
        builds = [args for name, args, _ in trace if name == "native"]
        self.assertEqual([args[0] for args in builds][-2:], ["rapid-stage", "rapid-family"])
        for args in builds[-2:]:
            self.assertIn("--sdk", args)
            self.assertIn("--no-cache", args)
        rapid_runs = [(name, args) for name, args, _ in trace if name in {"rapid-stage", "rapid-family"}]
        self.assertEqual(rapid_runs, [
            ("rapid-stage", ["--version"]),
            ("rapid-stage", ["--help"]),
            ("rapid-stage", ["kernels"]),
            ("rapid-family", ["--version"]),
            ("rapid-family", ["--help"]),
        ])
