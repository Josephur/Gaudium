"""The choice between the Cargo and the native release executable, and the way back. Stand-ins for the
executables, no compiler, no card, no network."""

import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "packaging/engine.py"
spec = importlib.util.spec_from_file_location("engine", TOOL)
engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(engine)

COMMIT = "0123456789ab"
V3 = " ".join(sorted(engine.PROCESSOR_FLAGS["x86-64-v3"]))


class Building(unittest.TestCase):
    def ask(self, *args):
        return subprocess.run([sys.executable, "-B", TOOL, *args], capture_output=True, text=True, timeout=60)

    def test_cargo_stays_the_default_until_the_card_qualification(self):
        """Change this test in the pull request that holds the results of issue #974."""
        self.assertEqual(self.ask("builder").stdout, "cargo\n")
        self.assertEqual(self.ask("command").stdout, "cargo build --release --locked --features release\n")

    def test_the_native_builder_is_the_driver_with_its_options(self):
        done = self.ask("command", "--builder", "native", "--sdk", "SDK", "--no-cache")
        self.assertEqual(done.stdout, f"{ROOT}/tools/rattle/native gaudium --sdk SDK --no-cache\n")
        done = self.ask("command", "--sdk", "SDK")
        self.assertEqual(done.returncode, 1)
        self.assertIn("only the native builder", done.stderr)

    def test_build_prints_only_the_path_and_passes_a_failure_on(self):
        for builder, folder in (("cargo", "release"), ("native", "openrattle")):
            for code in (0, 3):
                script = f"import sys; print('noise'); sys.exit({code})"
                with self.subTest(builder=builder, code=code), \
                     patch.dict(engine.os.environ, {"CARGO_TARGET_DIR": "/target"}), \
                     patch.object(engine, "build_command", return_value=[sys.executable, "-c", script]), \
                     open(engine.os.devnull, "w") as null, \
                     redirect_stdout(io.StringIO()) as out, redirect_stderr(null):
                    if code:
                        with self.assertRaises(subprocess.CalledProcessError):
                            engine.build(builder, [])
                        self.assertEqual(out.getvalue(), "")
                    else:
                        engine.build(builder, [])
                        self.assertEqual(out.getvalue(), f"/target/{folder}/gaudium\n")


class Staging(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.release = self.root / "release"
        self.release.mkdir()
        (self.release / "kernels").mkdir()
        (self.release / "kernels/a.o").write_text("kernel")
        self.cpu = self.root / "cpuinfo"
        self.cpu.write_text(f"processor : 0\nflags\t\t: fpu {V3}\n")
        real = engine.check_processor
        mocked = patch.object(engine, "check_processor", lambda level: real(level, self.cpu))
        mocked.start()
        self.addCleanup(mocked.stop)
        self.cargo = self.program("cargo", f"0.0.3 ({COMMIT})")
        self.native = self.program("native", f"0.0.3 ({COMMIT}, OpenRattle, unproved link)")

    def program(self, name, version, code=0):
        path = self.root / name / "gaudium"
        path.parent.mkdir(exist_ok=True)
        path.write_text(f"#!/bin/sh\n# {name}\necho 'gaudium {version}'\nexit {code}\n")
        path.chmod(0o755)
        if name == "native":
            self.record(path)
        return path

    def record(self, path, **changes):
        path.with_name("gaudium.json").write_text(json.dumps({
            "program": "gaudium", "link": engine.LINK, "processor": "x86-64-v3",
            "binary_sha256": engine.identity.sha256_file(path), **changes}))

    def run_tool(self, *args):
        with patch.object(sys, "argv", ["engine.py", *map(str, args)]), \
             redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
            engine.main()
        return out.getvalue()

    def stage(self, use="native"):
        return self.run_tool("stage", self.release, "--cargo", self.cargo, "--native", self.native, "--use", use)

    def files(self):
        return {path.relative_to(self.release).as_posix(): path.read_bytes()
                for path in self.release.rglob("*") if path.is_file()}

    def active(self):
        return (self.release / "gaudium").read_bytes()

    def refuse(self, reason, *args):
        """The tool refuses, and nothing in the release folder changes."""
        before = self.files()
        with self.assertRaisesRegex((engine.Refused, OSError), reason):
            self.run_tool(*args) if args else self.stage()
        self.assertEqual(self.files(), before)

    def test_native_and_back_to_cargo(self):
        told = self.stage()
        self.assertEqual(self.active(), self.native.read_bytes())
        for text in ("engine: native 0.0.3", COMMIT, "UNPROVED", "x86-64-v3", f"use {self.release} cargo"):
            self.assertIn(text, told)
        staged = self.files()
        told = self.run_tool("use", self.release, "cargo")
        self.assertTrue(told.startswith("engine: cargo 0.0.3"), told)
        self.assertEqual(self.active(), self.cargo.read_bytes())
        self.assertEqual((self.release / "gaudium").stat().st_mode & 0o777, 0o755)
        # Only the executable and the state differ. Kernels and the staged executables stay.
        changed = {name for name, data in self.files().items() if staged.get(name) != data}
        self.assertEqual(changed, {"gaudium", "engine.json"})
        self.assertEqual(set(staged), set(self.files()))
        self.run_tool("use", self.release, "native")
        self.assertEqual(self.files(), staged)

    def test_the_way_back_works_without_the_native_files_and_on_an_older_processor(self):
        self.stage()
        self.cpu.write_text("flags : fpu sse4_2\n")
        (self.release / "engine/native/gaudium").unlink()
        (self.release / "gaudium").write_text("damaged")
        self.run_tool("use", self.release, "cargo")
        self.assertEqual(self.active(), self.cargo.read_bytes())

    def test_cargo_is_what_stage_chooses_by_itself(self):
        self.run_tool("stage", self.release, "--cargo", self.cargo, "--native", self.native)
        self.assertEqual(self.active(), self.cargo.read_bytes())

    def test_a_native_executable_needs_the_cargo_one_of_its_commit(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_tool("stage", self.release, "--native", self.native)
        self.cargo = self.program("cargo", "0.0.3 (ba9876543210)")
        self.refuse("different commits")
        self.run_tool("stage", self.release, "--cargo", self.cargo)
        self.refuse("no native executable is staged", "use", self.release, "native")

    def test_a_processor_below_the_level_is_refused_before_the_program_runs(self):
        marker = self.root / "ran"
        self.native.write_text(self.native.read_text().replace("echo", f"touch {marker}; echo", 1))
        self.record(self.native)
        for missing in ("avx2", "abm", "movbe"):
            self.cpu.write_text(f"flags : {V3} \n".replace(f"{missing} ", " ", 1))
            self.refuse(f"below x86-64-v3, it lacks {missing}")
        self.cpu.write_text("nothing\n")
        self.refuse("below x86-64-v3")
        self.assertFalse(marker.exists())

    def test_executables_that_are_not_what_they_are_given_as_are_refused(self):
        original = self.native.read_bytes()
        self.native.write_bytes(original + b"#")
        self.refuse("describes another executable")
        self.native.write_bytes(original)
        for changes, reason in (({"link": "proved"}, "not the record"), ({"program": "checkpoint"}, "not the record"),
                                ({"processor": "x86-64-v9"}, "unknown processor")):
            self.record(self.native, **changes)
            self.refuse(reason)
        self.native.with_name("gaudium.json").unlink()
        self.refuse("expected the build record")
        self.record(self.native)
        good, self.cargo = self.cargo, self.native
        self.refuse("not a cargo build")
        self.cargo = good
        for version, code, reason in ((f"0.0.3 ({COMMIT})", 0, "not a native build"), ("0.0.3 (OpenRattle, unproved link)", 0, "names no commit"),
                                      (f"0.0.3 ({COMMIT}, OpenRattle, unproved link)", 1, "does not start")):
            self.native = self.program("native", version, code)
            self.refuse(reason)

    def test_a_damaged_way_back_stops_the_change_to_native(self):
        self.stage(use="cargo")
        (self.release / "engine/cargo/gaudium").write_text("#!/bin/sh\nexit 1\n")
        self.refuse("cargo", "use", self.release, "native")

    def test_status_finds_an_interrupted_or_foreign_change(self):
        self.stage(use="cargo")
        with patch.object(engine, "save", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.run_tool("use", self.release, "native")
        self.refuse("is not the cargo executable .* again", "status", self.release)
        self.run_tool("use", self.release, "cargo")
        self.assertIn("engine: cargo", self.run_tool("status", self.release))
        self.refuse("already has a choice", "stage", self.release, "--cargo", self.cargo)
        self.refuse("No such file", "status", self.root / "cargo")


if __name__ == "__main__":
    unittest.main()
