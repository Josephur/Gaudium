"""The choice between the Cargo and the native release executable, and the way back. Stand-ins for the
executables, no compiler, no card, no network."""

import importlib.util
import io
import json
import shlex
import shutil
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
V3 = " ".join(sorted(engine.identity.PROCESSOR_FLAGS["x86-64-v3"]))


class Building(unittest.TestCase):
    def ask(self, *args):
        return subprocess.run([sys.executable, "-B", TOOL, *args], capture_output=True, text=True, timeout=60)

    def test_native_is_the_default_and_cargo_one_option_away(self):
        self.assertEqual(self.ask("builder").stdout, "native\n")
        self.assertEqual(shlex.split(self.ask("command").stdout), [str(ROOT / "tools/rattle/native"), "gaudium"])
        self.assertEqual(self.ask("command", "--builder", "cargo").stdout,
                         "cargo build --release --locked --features release\n")

    def test_a_plain_build_without_the_compiler_names_the_other_build(self):
        for home, options, missing in ((None, [], "RATTLE_HOME and --sdk"), ("", ["--sdk", "S"], "RATTLE_HOME"),
                                       ("/rattle", ["--no-cache"], "--sdk")):
            env = {k: v for k, v in engine.os.environ.items() if k != "RATTLE_HOME"}
            if home is not None:
                env["RATTLE_HOME"] = home
            with self.subTest(missing=missing), patch.dict(engine.os.environ, env, clear=True):
                done = self.ask("build", *options)
                self.assertEqual((done.returncode, done.stdout), (1, ""))
                self.assertIn(f"needs {missing}: ", done.stderr)
                self.assertIn("build --builder cargo", done.stderr)
        with patch.dict(engine.os.environ, {"RATTLE_HOME": "/rattle"}):
            for options in (["--sdk", "S"], ["--sdk=S"]):
                engine.check_inputs(options)

    def test_the_native_builder_is_the_driver_with_its_options(self):
        with tempfile.TemporaryDirectory(prefix="check out ") as folder:
            root = Path(folder).resolve()
            for name in ("packaging/engine.py", "tools/rattle/identity.py"):
                (root / name).parent.mkdir(parents=True)
                shutil.copy(ROOT / name, root / name)
            for tool, driver in ((TOOL, ROOT), (root / "packaging/engine.py", root)):
                done = subprocess.run([sys.executable, "-B", tool, "command", "--builder", "native", "--sdk", "S D",
                                       "--no-cache"], capture_output=True, text=True, timeout=60)
                self.assertEqual(shlex.split(done.stdout), [
                    str(driver / "tools/rattle/native"), "gaudium", "--sdk", "S D", "--no-cache"], done.stderr)
        done = self.ask("command", "--builder", "cargo", "--sdk", "SDK")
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


    def test_a_relative_target_folder_is_the_one_of_the_caller(self):
        script = "import os, pathlib; t = pathlib.Path(os.environ['CARGO_TARGET_DIR']); (t / 'made').touch()"
        with tempfile.TemporaryDirectory() as folder, open(engine.os.devnull, "w") as null, \
             patch.dict(engine.os.environ, {"CARGO_TARGET_DIR": "target of mine"}), \
             redirect_stdout(io.StringIO()) as out, redirect_stderr(null):
            self.addCleanup(engine.os.chdir, engine.os.getcwd())
            engine.os.chdir(folder)
            Path("target of mine").mkdir()
            for builder, name in (("cargo", "release"), ("native", "openrattle")):
                with patch.object(engine, "build_command", return_value=[sys.executable, "-c", script]):
                    engine.build(builder, [])
                Path("target of mine/made").unlink()  # it is there, and not below gaudium/
                self.assertEqual(out.getvalue().splitlines()[-1], f"{Path.cwd()}/target of mine/{name}/gaudium")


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
            "program": "gaudium", "link": engine.identity.NATIVE_LINK, "processor": "x86-64-v3",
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

    def test_native_is_what_stage_chooses_by_itself(self):
        self.refuse("no native executable was given.*--use cargo", "stage", self.release, "--cargo", self.cargo)
        self.run_tool("stage", self.release, "--cargo", self.cargo, "--native", self.native)
        self.assertEqual(self.active(), self.native.read_bytes())

    def test_a_system_with_an_older_glibc_is_named(self):
        for name in ("native", "cargo"):
            with self.subTest(name):
                good = getattr(self, name)
                path = self.program(name, "")
                path.write_text("#!/bin/sh\nfor v in 2.4 2.38 2.34; do echo \"$0: /lib/libc.so.6: version "
                                "\\`GLIBC_$v' not found (required by $0)\" >&2; done\n"
                                "echo \"$0: /lib/libc.so.6: weak version \\`GLIBC_2.39' not found (required by $0)\" >&2\nexit 1\n")
                if name == "native":
                    self.record(path)
                self.refuse(rf"the {name} executable needs glibc 2\.38 or later, and this system has glibc \d")
                self.assertEqual(path, good)
                self.program(name, f"0.0.3 ({COMMIT}{', OpenRattle, unproved link' if name == 'native' else ''})")
        # A weak version is a warning of the loader, and the program runs.
        self.cargo.write_text(self.cargo.read_text().replace("echo", "echo \"$0: libc.so.6: weak version \\`GLIBC_2.39' not found\" >&2\necho", 1))
        self.stage(use="cargo")
        self.assertEqual(self.active(), self.cargo.read_bytes())

    def test_a_native_executable_needs_the_cargo_one_of_its_commit(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_tool("stage", self.release, "--native", self.native)
        self.cargo = self.program("cargo", "0.0.3 (ba9876543210)")
        self.refuse("different commits")
        self.run_tool("stage", self.release, "--cargo", self.cargo, "--use", "cargo")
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
        self.refuse("already has a choice", "stage", self.release, "--cargo", self.cargo, "--use", "cargo")
        self.refuse("lost or damaged", "status", self.root / "cargo")

    def test_a_first_stage_that_is_killed_leaves_a_way_back(self):
        real = engine.replace
        targets = ("engine/cargo/gaudium", "engine/native/gaudium", "engine/native/gaudium.json", "engine.json", "gaudium")
        for number, last in enumerate(targets):
            with self.subTest(killed_after=last):
                shutil.rmtree(self.release)
                self.release.mkdir()
                done = []

                def replace(target, write):
                    real(target, write)
                    done.append(target.relative_to(self.release).as_posix())
                    if len(done) == number + 1:
                        raise KeyboardInterrupt

                with patch.object(engine, "replace", replace), self.assertRaises(KeyboardInterrupt):
                    self.stage()
                self.assertEqual(done, list(targets[:number + 1]))
                with self.assertRaises(engine.Refused):
                    self.run_tool("status", self.release)
                if (self.release / "gaudium").exists():
                    self.assertTrue((self.release / "engine.json").exists())
                self.run_tool("use", self.release, "cargo")
                self.assertEqual(self.active(), self.cargo.read_bytes())
                self.assertIn("engine: cargo", self.run_tool("status", self.release))

    def test_the_way_back_works_without_a_usable_state(self):
        state = self.release / "engine.json"
        self.stage()
        good = json.loads(state.read_text())
        for damage in (None, "", "{", "[]", "null", "3", '"cargo"', "{}", '{"active": "cargo", "executables": []}',
                       json.dumps({**good, "active": ["native"]}), json.dumps({**good, "active": "other"}),
                       json.dumps({**good, "executables": {"native": good["executables"]["native"]}}),
                       json.dumps({**good, "executables": {**good["executables"], "cargo": "x"}}), "\udcff"):
            with self.subTest(damage=damage):
                shutil.rmtree(self.release)
                self.release.mkdir()
                self.stage()
                state.unlink()
                if damage is not None:
                    state.write_bytes(damage.encode(errors="surrogateescape"))
                for command in (("status", self.release), ("use", self.release, "native")):
                    self.refuse(f"engine.json is lost or damaged .*engine/cargo/gaudium to {self.release}/gaudium", *command)
                self.run_tool("use", self.release, "cargo")
                self.assertEqual(self.active(), self.cargo.read_bytes())
                self.assertIn("engine: cargo", self.run_tool("status", self.release))
        # Without a state only the executable itself can say what it is.
        state.unlink()
        shutil.copy(self.native, self.release / "engine/cargo/gaudium")
        self.refuse("not a cargo build", "use", self.release, "cargo")

    def test_status_finds_a_damaged_way_back(self):
        self.stage()
        back = self.release / "engine/cargo/gaudium"
        back.write_bytes(back.read_bytes() + b"#")
        self.refuse("the way back is damaged", "status", self.release)
        back.unlink()
        self.refuse("the way back is damaged", "status", self.release)


if __name__ == "__main__":
    unittest.main()
