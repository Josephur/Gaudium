"""CPU-only tests of native client inputs, compile options and SDK checks."""

import ast
import fcntl
import hashlib
import importlib.machinery
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1] / "rattle"
sys.path.insert(0, str(TOOLS))
import identity  # noqa: E402
import native_cache as cache  # noqa: E402
import native_features  # noqa: E402
import native_sdk as sdk  # noqa: E402

loader = importlib.machinery.SourceFileLoader("native", str(TOOLS / "native"))
native = types.ModuleType(loader.name)
native.__file__ = loader.path
loader.exec_module(native)


C_TOOLS = {"compiler": {"version": "cc 1", "sha256": "c"}}


def crate_of(command):
    return command[command.index("--crate-name") + 1]


class DriverCli(unittest.TestCase):
    PROGRAMS = {
        "gaudium": ["--sdk", "sdk"],
        "rapid-stage": ["--sdk", "sdk"],
        "rapid-family": ["--sdk", "sdk"],
        "checkpoint": [],
        "host-check": [],
        "environment-check": [],
        "process-check": [],
        "panic-check": [],
        "stream-check": [],
        "decoder-check": [],
    }

    def setUp(self):
        self.processor = identity.load_pin()["default_processor"]

    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-B", native.__file__, *args],
                              env={**os.environ, "RATTLE_HOME": ""},
                              capture_output=True, text=True, timeout=10)

    def test_help_shows_runtime_requirement_without_a_toolchain(self):
        result = self.run_cli("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        help_text = " ".join(result.stdout.split())
        self.assertIn(f"Linux {self.processor} with the full CPU feature level", help_text)
        self.assertIn("OS support for AVX/YMM state", help_text)

    def test_each_target_shows_requirement_before_toolchain_failure(self):
        self.assertEqual(set(self.PROGRAMS), set(native.PROGRAMS))
        for program, options in self.PROGRAMS.items():
            for cache_options in ([], ["--no-cache"]):
                with self.subTest(program=program, cache_options=cache_options):
                    result = self.run_cli(program, *options, *cache_options)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertEqual(result.stdout, "")
                    requirement, error = result.stderr.splitlines()
                    self.assertIn(f"Linux {self.processor}", requirement)
                    self.assertIn("RATTLE_HOME is not set", error)

    def test_each_target_records_the_processor_and_prints_only_the_path(self):
        report = dict(source="s", compiler="c", stdlib="l")
        tool = dict(RATTLE_DEFAULT_PROCESSOR=self.processor)
        sources = {Path("gaudium") / path: "digest"
                   for leaves in native.ASSEMBLY.values() for path in leaves}

        def compile_stub(crates, tool, work, binary, *unused):
            binary.write_bytes(b"linked")

        with tempfile.TemporaryDirectory() as folder, \
             patch.dict(os.environ, {"CARGO_TARGET_DIR": folder}), \
             patch.object(identity, "inspect_toolchain", return_value=(report, tool)), \
             patch.object(native, "toolchain_stamp"), \
             patch.object(native, "c_toolchain", return_value=C_TOOLS), \
             patch.object(native, "source_snapshot", return_value=(sources, {})), \
             patch.object(native, "compile_program", side_effect=compile_stub), \
             patch.object(sdk, "stage", return_value=Path(folder)):
            (Path(folder) / sdk.ADAPTER).write_bytes(b"adapter")
            for program, options in self.PROGRAMS.items():
                with self.subTest(program=program), \
                     patch.object(sys, "argv", ["native", program, *options, "--no-cache"]), \
                     redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
                    native.main()
                    is_engine = program in native.ENGINE_PROGRAMS
                    name = program if is_engine else f"gaudium-{program}"
                    binary = Path(folder) / "openrattle" / name
                    self.assertEqual(out.getvalue(), f"{binary}\n")
                    self.assertIn(f"Linux {self.processor}", err.getvalue())
                    manifest = json.loads(binary.with_suffix(".json").read_text())
                    self.assertEqual(manifest["program"], program)
                    self.assertEqual(manifest["processor"], self.processor)
                    features = (native_features.resolve(native.ENGINE, native.ENGINE_PROGRAMS[program])
                                if is_engine else None)
                    self.assertEqual(manifest.get("features"), features)
                    self.assertEqual(manifest["c_toolchain"], C_TOOLS)
                    self.assertEqual(manifest.get("sdk", {}).get("commit"),
                                     sdk.COMMIT if is_engine else None)
                    self.assertEqual(manifest.get("sdk", {}).get("adapter_sha256"),
                                     hashlib.sha256(b"adapter").hexdigest() if is_engine else None)


class ReleaseFeatures(unittest.TestCase):
    """The native build takes the features of the ordinary release, all of them or none."""

    def test_cargo_enables_the_same_features_in_every_package(self):
        if not shutil.which("cargo") and not os.environ.get("CI"):
            self.skipTest("needs cargo")

        def enabled(features):
            tree = subprocess.run(
                ["cargo", "tree", "--locked", "--offline", "-e", "normal", "--features", features,
                 "--prefix", "none", "-f", "{p}|{f}|"],
                cwd=native.ENGINE, env={**os.environ, "CARGO_TERM_COLOR": "never"},
                check=True, capture_output=True, text=True).stdout
            found = {}
            for line in filter(None, tree.splitlines()):
                package, features, _ = line.split("|")
                found[package.split()[0]] = sorted(filter(None, features.split(",")))
            return found

        cargo = enabled(native_features.RELEASE)
        # A build that names the features one by one is the same: Cargo gives a name to every package that has it.
        by_name = enabled(",".join(native_features.read_manifest(
            native.ENGINE / "Cargo.toml")["features"][native_features.RELEASE]))
        by_name["gaudium"] = sorted([*by_name["gaudium"], native_features.RELEASE])
        self.assertEqual(by_name, cargo)
        native_set = native_features.resolve(native.ENGINE)
        self.assertIn("q4-direct-single", native_set["gaudium"])
        # The SDK libraries come prebuilt and have no features to choose.
        for crate in sdk.CRATES:
            self.assertEqual(cargo.pop(crate.replace("_", "-")), [])
        self.assertEqual(native_set, cargo)
        for rapid_feature in ("rapid-stage", "rapid-family"):
            with self.subTest(feature=rapid_feature):
                rapid_cargo = enabled(rapid_feature)
                for crate in sdk.CRATES:
                    self.assertEqual(rapid_cargo.pop(crate.replace("_", "-")), [])
                self.assertEqual(native_features.resolve(native.ENGINE, (rapid_feature,)), rapid_cargo)

    def test_every_crate_of_the_engine_is_compiled_with_its_features(self):
        features = {package: [f"{package}-only"] for package in native_features.resolve(native.ENGINE)}
        crates = native.PROGRAMS["gaudium"]
        with tempfile.TemporaryDirectory() as folder:
            work, seen = Path(folder), {}

            def record(command, **unused):
                if command[1] == "bodies":
                    name = crate_of(command)
                    seen[name] = {command[i + 1] for i, word in enumerate(command) if word == "--feature"}

            _, inputs = native.source_snapshot(crates)
            tool = {"RATTLE_COMPILER": "frontend", "RATTLE_STD_CRATES": "std", "RATTLE_LIBRARY": "lib",
                    "RATTLE_DEFAULT_PROCESSOR": "cpu-of-the-pin"}
            with patch.object(subprocess, "run", side_effect=record):
                native.compile_program(crates, tool, work, work / "gaudium", inputs, work / "sdk",
                                       features=features)
        self.assertEqual(set(seen), {name for name, _ in crates})
        for name, given in seen.items():
            package = "gaudium" if name == native.CLI else name.replace("_", "-")
            given.discard(f"{name}/openrattle-native")
            self.assertEqual(given, {f"{name}/{package}-only"})

    def resolve(self, **features):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "part").mkdir()
            table = "".join(f"{json.dumps(k)} = {json.dumps(v)}\n" for k, v in features.items())
            (root / "Cargo.toml").write_text(
                '[package]\nname = "gaudium"\n[dependencies]\n'
                'part = { path = "part", features = ["always"] }\n'
                'extra = { path = "extra", optional = true }\nsdk = { git = "x" }\n'
                "[features]\n" + table)
            (root / "part/Cargo.toml").write_text(
                '[package]\nname = "part"\n[features]\nfast = ["deep"]\ndeep = []\nalways = []\n')
            return native_features.resolve(root)

    def test_features_reach_the_packages_they_name(self):
        found = self.resolve(release=["one", "part/fast", "extra?/quick"], one=["two"], two=[], other=[])
        self.assertEqual(found, {"gaudium": ["one", "release", "two"], "part": ["always", "deep", "fast"]})

    def test_a_feature_the_native_build_cannot_take_is_refused_by_name(self):
        for release, table, reason in [
            (["mixed"], {"mixed": ["dep:extra"]}, "feature mixed of the release: it needs the package extra"),
            (["outer"], {"outer": ["mixed"], "mixed": ["extra/quick"]}, "feature outer .* package extra"),
            (["sdk/fast"], {}, "feature sdk/fast .* package sdk"),
            (["gone"], {}, "feature gone .* gaudium has no feature gone"),
            (["part/gone"], {}, "feature part/gone .* part has no feature gone"),
        ]:
            with self.subTest(release=release), self.assertRaisesRegex(identity.IdentityError, reason):
                self.resolve(release=release, **table)
        with self.assertRaisesRegex(identity.IdentityError, "gaudium has no feature release"):
            self.resolve()


class SdkInputs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.release = self.root / "public"
        self.release.mkdir()
        for item in sdk.INPUTS:
            (self.release / item).write_bytes(item.name.encode())
        self.pin = identity.sha256_tree(self.release, list(sdk.MODULES))
        self.adapters = {identity.sha256_file(self.release / sdk.ADAPTER): "one compiler"}
        self.tool = dict(RATTLE_SOURCE_COMMIT="fork", RATTLE_COMPILER_SHA256="compiler",
                         RATTLE_STDLIB_SHA256="std")
        self.record = dict(source_sha256=sdk.SOURCE, compiler_sha256="compiler",
                           revision="fork", standard_library_sha256="std", link="unproved")
        self.save()

    def save(self):
        self.record["artifacts"] = {
            item.name: identity.sha256_file(self.release / item) for item in sdk.INPUTS
        }
        (self.release / "sdk.json").write_text(json.dumps(self.record))

    def stage(self):
        with patch.object(sdk, "ARTIFACTS", self.pin), patch.object(sdk, "ADAPTERS", self.adapters):
            return sdk.stage(self.release, self.tool, self.root)

    def test_only_the_pinned_inputs_reach_the_compiler(self):
        (self.release / "unrelated.rto").write_text("ignored")
        build = self.stage()
        self.assertEqual(set(p.name for p in build.iterdir()), {p.name for p in sdk.INPUTS})
        (self.release / sdk.ADAPTER).write_bytes(b"replacement")
        self.assertEqual((build / sdk.ADAPTER).read_bytes(), sdk.ADAPTER.encode())
        self.assertEqual(identity.sha256_tree(build, list(sdk.MODULES)), self.pin)

    def test_the_adapter_of_another_known_compiler_is_taken_and_no_other(self):
        adapter = self.release / sdk.ADAPTER
        adapter.write_bytes(b"of another compiler")
        self.save()
        with self.assertRaisesRegex(identity.IdentityError, "host adapter .* add that digest"):
            self.stage()
        shutil.rmtree(self.root / "sdk")
        self.adapters[identity.sha256_file(adapter)] = "another"
        self.stage()
        shutil.rmtree(self.root / "sdk")
        # what OpenRattle compiled has one digest for all of them
        (self.release / sdk.MODULES[0]).write_bytes(b"other")
        self.save()
        with self.assertRaisesRegex(identity.IdentityError, "objects or build options"):
            self.stage()

    def test_missing_or_wrong_provenance_is_refused(self):
        manifest = self.release / "sdk.json"
        for field in ("revision", "compiler_sha256", "standard_library_sha256",
                      "link", "source_sha256", "artifacts"):
            with self.subTest(field=field):
                manifest.write_text(json.dumps({**self.record, field: "wrong"}))
                with self.assertRaises(identity.IdentityError):
                    self.stage()
        for raw in (b"{", b"[]", b"null", b"\\xff"):
            manifest.write_bytes(raw)
            with self.assertRaises(identity.IdentityError):
                self.stage()

    def test_a_linked_or_missing_manifest_is_refused(self):
        manifest = self.release / "sdk.json"
        manifest.rename(self.root / "elsewhere.json")
        with self.assertRaisesRegex(identity.IdentityError, "regular G2CFirm sdk.json"):
            self.stage()
        manifest.symlink_to(self.root / "elsewhere.json")
        with self.assertRaisesRegex(identity.IdentityError, "regular G2CFirm sdk.json"):
            self.stage()

    def test_cargo_takes_the_sdk_commit_that_is_pinned(self):
        manifest = native_features.read_manifest(native.ENGINE / "Cargo.toml")
        sdk.check_commit(manifest)
        for name in ("g2cf-proto", "g2cf-mme-desc", "g2cf-exec"):
            for change in ({"rev": "0" * 40}, {"git": "https://example.org/fork"}, {"rev": None}):
                with self.subTest(name=name, change=change):
                    changed = json.loads(json.dumps(manifest))
                    changed["workspace"]["dependencies"][name].update(change)
                    with self.assertRaisesRegex(identity.IdentityError, f"take {name} .*{sdk.COMMIT}"):
                        sdk.check_commit(changed)
        with self.assertRaises(identity.IdentityError):
            sdk.check_commit({})

    @unittest.skipUnless(shutil.which("cargo") or os.environ.get("CI"), "needs cargo")
    def test_the_source_digest_is_that_of_the_pinned_commit(self):
        packages = json.loads(subprocess.run(
            ["cargo", "metadata", "--locked", "--offline", "--format-version", "1"],
            cwd=native.ENGINE, check=True, capture_output=True, text=True).stdout)["packages"]
        package, = (p for p in packages if p["name"] == "g2cf-exec")
        self.assertIn(sdk.COMMIT, package["source"])
        scripts = Path(package["manifest_path"]).parents[2] / "scripts"
        digest = subprocess.run(
            [sys.executable, "-B", "-c", "import openrattle_sdk; print(openrattle_sdk.source_digest())"],
            env={**os.environ, "PYTHONPATH": str(scripts)},
            check=True, capture_output=True, text=True).stdout.strip()
        self.assertEqual(digest, sdk.SOURCE)

    def test_changed_adapter_is_detected_before_link(self):
        (self.release / sdk.ADAPTER).write_bytes(b"changed")
        with self.assertRaisesRegex(identity.IdentityError, "manifest mismatch"):
            self.stage()

    def test_rehashing_a_different_interface_does_not_bypass_the_pin(self):
        (self.release / "g2cf_exec.rtc").write_bytes(b"other options")
        self.save()
        with self.assertRaisesRegex(identity.IdentityError, "unrecognized"):
            self.stage()

    def test_missing_and_linked_inputs_are_refused(self):
        first = sdk.INPUTS[0]
        (self.release / first).unlink()
        with self.assertRaisesRegex(identity.IdentityError, "regular"):
            self.stage()
        (self.root / "sdk").rmdir()
        (self.release / first).symlink_to(self.release / sdk.INPUTS[1])
        with self.assertRaisesRegex(identity.IdentityError, "regular"):
            self.stage()


class ClientBuild(unittest.TestCase):
    def test_product_uses_native_adapters_and_no_decoder_trial(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            calls = []
            tool = {"RATTLE_COMPILER": "frontend", "RATTLE_STD_CRATES": "std",
                    "RATTLE_LIBRARY": str(work / "lib"),
                    "RATTLE_DEFAULT_PROCESSOR": "cpu-of-the-pin"}

            def record(command, **options):
                calls.append(list(map(str, command)))
                self.assertTrue(options["check"])

            _, inputs = native.source_snapshot(native.PROGRAMS["gaudium"])
            with patch.object(subprocess, "run", side_effect=record):
                native.compile_program(native.PROGRAMS["gaudium"], tool, work,
                                       work / "gaudium", inputs, work / "sdk")
            steps = [cmd for cmd in calls if cmd[1] == "bodies"]
            self.assertEqual([crate_of(cmd) for cmd in steps][-2:], ["gaudium", "gaudium_cli"])
            for command in steps:
                name = crate_of(command)
                self.assertNotIn(name + "/test-support", command)
                if name in {"gaudium", "gaudium_cli", "gaudium_both", "gaudium_video", "gaudium_card", "gaudium_base"}:
                    self.assertIn(name + "/openrattle-native", command)
                self.assertFalse(Path(command[-1]).is_absolute())
            guard = next(cmd for cmd in calls if "-c" in cmd and any(a.endswith(".c") for a in cmd))
            self.assertIn("-march=x86-64", guard)
            self.assertIn("-std=c11", guard)
            self.assertIn("-fPIE", guard)
            self.assertIn(f"gaudium/{native.PROCESSOR_CHECK}", guard)
            guard_obj = guard[guard.index("-o") + 1]
            host = next(cmd for cmd in calls if "-pie" in cmd)
            asm_leaves = [arg for arg in host if arg.endswith((".S", ".s")) and arg.startswith("gaudium/")]
            self.assertEqual(len(asm_leaves), 9)
            self.assertIn(guard_obj, host)
            self.assertEqual(sorted([*asm_leaves, f"gaudium/{native.PROCESSOR_CHECK}"]), sorted({
                "gaudium/" + leaf for group in native.ASSEMBLY.values() for leaf in group}))
            self.assertIn(str(work / "sdk" / sdk.ADAPTER), host)
            # Every compiler step names the processor instead of relying on a default.
            for command in calls:
                if command[0] == "frontend":
                    self.assertEqual(command[command.index("--processor") + 1], "cpu-of-the-pin")
            link = calls[-1]
            self.assertEqual(link[1], "link")
            self.assertIn("--unproved", link)
            self.assertEqual(link[link.index("--table-space") + 1], str(16 << 20))
            for crate in sdk.CRATES:
                self.assertIn(str(work / "sdk" / (crate + ".rto")), link)

    def test_host_contracts_link_and_record_only_the_required_leaves(self):
        report = dict(source="s", compiler="c", stdlib="l")
        tool = {"RATTLE_COMPILER": "frontend", "RATTLE_STD_CRATES": "std",
                "RATTLE_LIBRARY": "lib",
                "RATTLE_DEFAULT_PROCESSOR": identity.load_pin()["default_processor"]}
        leaves = dict.fromkeys(
            ("environment-check", "process-check", "panic-check", "host-check", "decoder-check"),
            [native.PROCESS_ASM, native.PANIC_PARK_ASM],
        )
        leaves |= {"stream-check": [native.STREAM_ASM], "checkpoint": []}
        self.assertEqual(set(leaves), set(native.PROGRAMS) - set(native.ENGINE_PROGRAMS))
        for program, required in leaves.items():
            with self.subTest(program=program), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                hosts = []

                def record(command, **options):
                    if "-pie" in command:
                        hosts.append(list(map(str, command)))
                    if command[1] == "link":
                        Path(command[command.index("--output") + 1]).write_bytes(b"image")

                with patch.object(subprocess, "run", side_effect=record), \
                     patch.object(identity, "inspect_toolchain", return_value=(report, tool)), \
                     patch.object(native, "toolchain_stamp"), \
                     patch.object(native, "c_toolchain", return_value=C_TOOLS), \
                     patch.dict(os.environ, {"CARGO_TARGET_DIR": folder}), \
                     patch.object(sys, "argv", ["native", program, "--no-cache"]):
                    native.main()
                self.assertEqual(len(hosts), 1)
                expected = {leaf: identity.sha256_file(native.ENGINE / leaf) for leaf in required}
                manifest = root / "openrattle" / f"gaudium-{program}.json"
                self.assertEqual(json.loads(manifest.read_text()).get("assembly", {}), expected)
                self.assertEqual([arg for arg in hosts[0] if arg.endswith((".S", ".s"))],
                                 ["gaudium/" + name for name in expected])

    def test_data_and_assembly_are_part_of_the_source_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            engine = root / "gaudium"
            files = [
                "gaudium/Cargo.toml", "gaudium/src/lib.rs", "gaudium/src/server/a2ui_prompt.md",
                "third_party/gguf-iq-grids/grids.rs", "ui/observatory/replay.json",
                *["gaudium/" + leaf for leaf in native.ASSEMBLY[native.ENGINE_LIB]],
            ]
            for name in files:
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_bytes(b"original")
            with patch.object(native, "ENGINE", engine):
                crates = [(native.ENGINE_LIB, "src/lib.rs")]
                digest, _ = native.source_snapshot(crates)
                self.assertEqual(identity.sha256_records(digest.items()),
                                 identity.sha256_tree(root, [Path(f) for f in files]))
                for name in files:
                    with self.subTest(name=name):
                        (root / name).write_bytes(b"changed")
                        self.assertNotEqual(digest, native.source_snapshot(crates)[0])
                        (root / name).write_bytes(b"original")

    def test_stream_contract_hashes_only_its_module_test_and_leaf(self):
        files = {path.relative_to(native.ENGINE.parent).as_posix()
                 for crate in native.PROGRAMS["stream-check"] for path in native.crate_files(*crate)}
        self.assertEqual(files, {
            "gaudium/card/src/synapse/xfer/stream.rs", "gaudium/card/tests/stream_contract.rs",
            "gaudium/" + native.STREAM_ASM})

    def test_every_leaf_beside_an_engine_source_is_linked(self):
        crates = native.PROGRAMS["gaudium"]
        found = {path.relative_to(native.ENGINE).as_posix()
                 for _, entry in crates for path in native.module_files((native.ENGINE / entry).parent)
                 if path.suffix in {".S", ".s", ".c"}}
        linked = native.assembly_inputs(crates)
        self.assertIn(native.PROCESSOR_CHECK, found)
        self.assertIn(native.PROCESS_ASM, found)
        self.assertIn(native.PANIC_PARK_ASM, found)
        self.assertIn(native.STREAM_ASM, found)
        self.assertLessEqual(found, set(linked))
        self.assertEqual(len(linked), len(set(linked)))

    def test_an_older_processor_gets_a_message_before_main(self):
        """The check as the driver compiles it, with real and faked CPUID/XGETBV answers across compilers."""
        source = native.ENGINE / native.PROCESSOR_CHECK
        needs = re.findall(r'NEED\([^,]+,\s*"([^"]+)"\)', source.read_text())
        names = {"cx16": "cmpxchg16b", "pni": "sse3", "sse4_1": "sse4.1", "sse4_2": "sse4.2",
                 "bmi1": "bmi", "abm": "lzcnt", "xsave": "osxsave"}
        self.assertEqual(sorted(needs), sorted(names.get(flag, flag) for flag in identity.PROCESSOR_FLAGS["x86-64-v3"]))
        compilers = ["cc"]
        for extra in ("clang-19", "clang"):
            if shutil.which(extra) and extra not in compilers:
                compilers.append(extra)
                break
        ready = identity.PROCESSOR_FLAGS["x86-64-v3"] <= set(
            Path("/proc/cpuinfo").read_text().partition("flags")[2].split("\n")[0].split())
        full_l1 = ((1 << 0) | (1 << 9) | (1 << 12) | (1 << 13) | (1 << 19) | (1 << 20)
                   | (1 << 22) | (1 << 23) | (1 << 26) | (1 << 27) | (1 << 28) | (1 << 29))
        full_l7 = (1 << 3) | (1 << 5) | (1 << 8)
        full_ext1 = (1 << 0) | (1 << 5)
        feature_bits = {
            "cmpxchg16b": ("l1", 1 << 13), "lahf_lm": ("ext1", 1 << 0), "popcnt": ("l1", 1 << 23),
            "sse3": ("l1", 1 << 0), "sse4.1": ("l1", 1 << 19), "sse4.2": ("l1", 1 << 20),
            "ssse3": ("l1", 1 << 9), "avx": ("l1", 1 << 28), "avx2": ("l7", 1 << 5),
            "bmi": ("l7", 1 << 3), "bmi2": ("l7", 1 << 8), "f16c": ("l1", 1 << 29),
            "fma": ("l1", 1 << 12), "lzcnt": ("ext1", 1 << 5), "movbe": ("l1", 1 << 22),
            "osxsave": ("l1", 1 << 27),
        }
        self.assertEqual(set(feature_bits), set(needs))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            main = root / "main.c"
            main.write_text('#include <stdio.h>\nint main(void) { puts("started"); }\n')
            stub = root / "stub.h"
            stub.write_text("""\
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>
static uint32_t env_u32(const char *name, uint32_t fallback) {
    const char *v = getenv(name);
    return v ? (uint32_t)strtoul(v, NULL, 0) : fallback;
}
static void fake_cpuid(uint32_t leaf, uint32_t subleaf,
                       uint32_t *eax, uint32_t *ebx, uint32_t *ecx, uint32_t *edx) {
    (void)subleaf;
    *eax = *ebx = *ecx = *edx = 0;
    if (leaf == 0u) { *eax = env_u32("FAKE_MAX_LEAF", 7u); }
    else if (leaf == 1u) { *ecx = env_u32("FAKE_L1_ECX", 0u); }
    else if (leaf == 7u) { *ebx = env_u32("FAKE_L7_EBX", 0u); }
    else if (leaf == 0x80000000u) { *eax = env_u32("FAKE_MAX_EXT", 0x80000001u); }
    else if (leaf == 0x80000001u) { *ecx = env_u32("FAKE_EXT1_ECX", 0u); }
}
static uint64_t fake_xgetbv(uint32_t xcr) {
    (void)xcr;
    if (getenv("FAKE_FORBID_XGETBV")) _exit(99);
    return env_u32("FAKE_XCR0", 0u);
}
""")
            for cc in compilers:
                with self.subTest(cc=cc):
                    real_obj = root / f"{cc}-real.o"
                    real_prog = root / f"{cc}-real"
                    subprocess.run([cc, "-std=c11", "-march=x86-64", "-O2", "-Wall", "-Wextra", "-Werror",
                                    "-fPIE", "-c", source, "-o", real_obj], check=True)
                    subprocess.run([cc, "-fPIE", "-pie", main, real_obj, "-o", real_prog], check=True)
                    done = subprocess.run([real_prog], capture_output=True, text=True, timeout=60)
                    self.assertEqual(done.returncode, 0 if ready else 2, done.stderr)
                    if ready:
                        self.assertEqual(done.stdout, "started\n")

                    fake_obj = root / f"{cc}-fake.o"
                    fake_prog = root / f"{cc}-fake"
                    subprocess.run([cc, "-std=c11", "-march=x86-64", "-O2", "-Wall", "-Wextra", "-Werror",
                                    "-fPIE", "-include", stub, "-DCPUID_QUERY=fake_cpuid",
                                    "-DXGETBV_QUERY=fake_xgetbv", "-c", source, "-o", fake_obj], check=True)
                    subprocess.run([cc, "-fPIE", "-pie", main, fake_obj, "-o", fake_prog], check=True)

                    def run_fake(l1=full_l1, l7=full_l7, ext1=full_ext1, xcr0=0x6,
                                 max_leaf=7, max_ext=0x80000001, forbid_xgetbv=False):
                        env = {**os.environ, "FAKE_L1_ECX": hex(l1), "FAKE_L7_EBX": hex(l7),
                               "FAKE_EXT1_ECX": hex(ext1), "FAKE_XCR0": hex(xcr0),
                               "FAKE_MAX_LEAF": hex(max_leaf), "FAKE_MAX_EXT": hex(max_ext)}
                        if forbid_xgetbv:
                            env["FAKE_FORBID_XGETBV"] = "1"
                        return subprocess.run([fake_prog], env=env, capture_output=True, text=True, timeout=60)

                    ok = run_fake()
                    self.assertEqual((ok.returncode, ok.stdout), (0, "started\n"), ok.stderr)
                    # Low max leaves report all 16 features and must never execute xgetbv.
                    old = run_fake(max_leaf=0, max_ext=0, forbid_xgetbv=True)
                    self.assertEqual((old.returncode, old.stdout), (2, ""))
                    self.assertIn(f"missing here: {' '.join(needs)}. Nothing was started.\n", old.stderr)
                    self.assertIn("x86-64-v3", old.stderr)
                    self.assertIn("Cargo build", old.stderr)
                    # Each individual feature missing alone is reported by name.
                    for need in needs:
                        reg, bit = feature_bits[need]
                        kwargs = {"l1": full_l1, "l7": full_l7, "ext1": full_ext1,
                                  "forbid_xgetbv": need == "osxsave"}
                        kwargs[reg] &= ~bit
                        done = run_fake(**kwargs)
                        self.assertEqual((done.returncode, done.stdout), (2, ""), done.stderr)
                        self.assertIn(f"missing here: {need}. Nothing was started.\n", done.stderr)
                    # OSXSAVE set without OS saving both XMM (bit 1) and YMM (bit 2) state fails closed.
                    for xcr0 in (0x0, 0x2, 0x4):
                        done = run_fake(xcr0=xcr0)
                        self.assertEqual((done.returncode, done.stdout), (2, ""), done.stderr)
                        self.assertIn("missing here: avx-state. Nothing was started.\n", done.stderr)

    def test_unreadable_or_linked_sources_are_never_silently_omitted(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "gaudium/src"
            source.mkdir(parents=True)
            file = source / "lib.rs"
            file.write_text("data")
            with patch.object(Path, "iterdir", side_effect=PermissionError("unreadable")):
                with self.assertRaises(PermissionError):
                    list(native.module_files(source))
            link = source / "first_scales"
            link.symlink_to(root, target_is_directory=True)
            with self.assertRaisesRegex(identity.IdentityError, "unsupported source"):
                list(native.module_files(source))
            with self.assertRaisesRegex(identity.IdentityError, "expected input directory"):
                native.snapshot(root, [link / "gaudium/src/lib.rs"])
            link.unlink()
            link.symlink_to(file)
            with self.assertRaisesRegex(identity.IdentityError, "expected input file"):
                native.snapshot(root, [link])
            link.unlink()
            os.mkfifo(link)
            with self.assertRaisesRegex(identity.IdentityError, "unsupported source"):
                list(native.module_files(source))

    def test_assembly_report_uses_the_validated_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            engine = root / "gaudium"
            source = engine / "src"
            source.mkdir(parents=True)
            leaf = source / "leaf.S"
            leaf.write_bytes(b"original")
            (root / sdk.ADAPTER).write_bytes(b"adapter")
            expected = identity.sha256_file(leaf)
            original_hash = identity.sha256_file
            report = dict(source="s", compiler="c", stdlib="l")

            def late_edit(path):
                if path.name == "gaudium":
                    leaf.write_bytes(b"next build")
                return original_hash(path)

            def compile_stub(crates, tool, work, binary, *unused):
                binary.write_bytes(b"linked")

            with patch.object(native, "ENGINE", engine), \
                 patch.object(native_features, "resolve", return_value={}), \
                 patch.object(native_features, "read_manifest"), \
                 patch.object(sdk, "check_commit"), \
                 patch.object(native, "c_toolchain", return_value=C_TOOLS), \
                 patch.object(native, "ASSEMBLY", {"sample": ["src/leaf.S"]}), \
                 patch.dict(native.PROGRAMS, {"gaudium": [("sample", "src/leaf.S")]}), \
                 patch.object(native, "compile_program", side_effect=compile_stub), \
                 patch.object(sdk, "stage", return_value=root), \
                 patch.object(identity, "inspect_toolchain", return_value=(report, {
                     "RATTLE_DEFAULT_PROCESSOR": identity.load_pin()["default_processor"],
                 })), \
                 patch.object(native, "toolchain_stamp"), \
                 patch.object(identity, "sha256_file", side_effect=late_edit), \
                 patch.dict(os.environ, {"CARGO_TARGET_DIR": str(root)}), \
                 patch.object(sys, "argv", ["native", "gaudium", "--sdk", str(root), "--no-cache"]):
                native.main()
            self.assertEqual(leaf.read_bytes(), b"next build")
            manifest = json.loads((root / "openrattle/gaudium.json").read_text())
            self.assertEqual(manifest["assembly"], {"src/leaf.S": expected})
            self.assertEqual(manifest["source_sha256"], identity.sha256_records([
                (Path("gaudium/src/leaf.S"), expected)]))


class HostCompiler(unittest.TestCase):
    def test_the_record_names_each_program_without_its_path(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, line in (("my-as", "assembler 7"), ("my-ld", "linker 8")):
                (root / name).write_text(f"#!/bin/sh\necho {line}\necho more\n")
            (root / "my-cc").write_text(
                "#!/bin/sh\ncase $1 in --version) echo compiler 6 $LC_ALL;; -dumpmachine) echo x86_64-test;;\n"
                f"-print-prog-name=*) echo {root}/my-${{1#*=}};; esac\n")
            for path in root.iterdir():
                path.chmod(0o755)
            (root / "cc").symlink_to("my-cc")
            record = native.c_toolchain(str(root / "cc"))
            digests = {name: identity.sha256_file(root / f"my-{name}") for name in ("cc", "as", "ld")}
            self.assertEqual(record, {
                "compiler": {"version": "compiler 6 C", "sha256": digests["cc"]}, "target": "x86_64-test",
                "assembler": {"version": "assembler 7", "sha256": digests["as"]},
                "linker": {"version": "linker 8", "sha256": digests["ld"]}})
            self.assertNotIn(folder, json.dumps(record))
            with self.assertRaisesRegex(identity.IdentityError, "cannot find the C toolchain program"):
                native.c_toolchain(str(root / "gone"))
            (root / "my-ld").write_text("#!/bin/sh\n")
            with self.assertRaisesRegex(identity.IdentityError, "my-ld names no version"):
                native.c_toolchain(str(root / "cc"))


class OneDefinition(unittest.TestCase):
    """Facts that several tools need are written once, and the driver's digest covers all of the driver."""

    def test_the_processor_level_is_spelled_out(self):
        # The x86-64-v3 level of the x86-64 psABI beyond the baseline, in the names of /proc/cpuinfo.
        # OSXSAVE has no name there: `xsave` and the AVX flags stand for it.
        self.assertEqual(identity.PROCESSOR_FLAGS, {"x86-64-v3": {
            "cx16", "lahf_lm", "popcnt", "pni", "sse4_1", "sse4_2", "ssse3", "avx", "avx2",
            "bmi1", "bmi2", "f16c", "fma", "abm", "movbe", "xsave"}})

    def test_the_link_name_is_written_once(self):
        self.assertEqual(identity.NATIVE_LINK, "openrattle-native-unproved")
        root = TOOLS.parents[1]
        found = {path.relative_to(root).as_posix() for folder in (TOOLS, root / "packaging")
                 for path in folder.rglob("*") if path.is_file() and "__pycache__" not in path.parts
                 and identity.NATIVE_LINK.encode() in path.read_bytes()}
        self.assertEqual(found, {"tools/rattle/identity.py"})

    def test_the_driver_digest_covers_every_module_of_the_driver(self):
        wanted, open_files = {"openrattle.pin"}, ["native"]
        while open_files:
            name = open_files.pop()
            wanted.add(name)
            for node in ast.walk(ast.parse((TOOLS / name).read_text())):
                modules = [alias.name for alias in node.names] if isinstance(node, ast.Import) else \
                    [node.module or ""] if isinstance(node, ast.ImportFrom) else []
                files = {f"{module.partition('.')[0]}.py" for module in modules}
                open_files += [file for file in files - wanted if (TOOLS / file).is_file()]
        self.assertGreater(len(wanted), 4)
        self.assertEqual({path.as_posix() for path in native.driver_snapshot()}, wanted)


class CheckedCache(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.target = Path(temp.name)
        self.tool = dict(RATTLE_SOURCE_COMMIT="rev", RATTLE_STD_CRATES="one two",
                         RATTLE_COMPILER_SHA256="compiler", RATTLE_STDLIB_SHA256="lib",
                         RATTLE_DEFAULT_PROCESSOR=identity.load_pin()["default_processor"])

    def build(self, *, tool=None, recipe="recipe", sdk=None, first="a", final="b",
              flags=("native",), publish=True):
        with tempfile.TemporaryDirectory(dir=self.target) as path:
            work = Path(path)
            store = cache.CrateCache(self.target, work, tool or self.tool, recipe)
            hits = []
            for name, source, options, libraries in [
                ("engine", first, ["engine"], sdk), ("cli", final, flags, sdk),
            ]:
                hit = store.restore(name, source, options, libraries)
                hits.append(hit)
                for output in cache.outputs(name):
                    path = work / output
                    if hit:
                        self.assertEqual(path.read_text(), source)
                        # A builder must not mutate a cached file by alias.
                        path.write_text("private")
                    else:
                        self.assertFalse(path.exists())
                        path.write_text(source)
            if publish:
                store.publish()
            return tuple(hits)

    def test_publish_only_after_success_and_reuse_across_source_roots(self):
        self.assertEqual(self.build(publish=False), (False, False))
        self.assertEqual(self.build(), (False, False))
        self.assertEqual(self.build(), (True, True))
        self.assertEqual(self.build(), (True, True))
        self.assertEqual(self.build(final="change"), (True, False))
        self.assertEqual(self.build(flags=["native", "test-support"]), (True, False))
        self.assertEqual(self.build(first="change"), (False, False))

    def test_different_compiler_library_recipe_and_sdk_keys(self):
        self.build()
        for field in self.tool:
            with self.subTest(field=field):
                changed = {**self.tool, field: "changed"}
                self.assertEqual(self.build(tool=changed, publish=False), (False, False))
        self.assertEqual(self.build(recipe="other"), (False, False))
        self.assertEqual(self.build(sdk=("src", "artifacts")), (False, False))
        self.assertEqual(self.build(sdk=("src", "different")), (False, False))

    def test_damaged_incomplete_and_symlinked_entries_rebuild(self):
        self.build()
        entry = next((self.target / "crates-v1" / "cli").iterdir())
        for name in ["artifacts.json", *cache.outputs("cli")]:
            with self.subTest(name=name):
                path = entry / name
                path.write_bytes(b"damaged")
                self.assertEqual(self.build(), (True, False))
                path.unlink()
                self.assertEqual(self.build(), (True, False))
                path.unlink()
                path.symlink_to(entry / "cli.rti")
                self.assertEqual(self.build(), (True, False))
                self.assertEqual(self.build(), (True, True))
        moved = entry.rename(self.target / "old")
        entry.symlink_to(moved, target_is_directory=True)
        self.assertEqual(self.build(), (True, False))
        self.assertTrue(moved.is_dir())
        self.assertFalse(entry.is_symlink())

    def test_storage_is_bounded_and_private(self):
        for idx in range(7):
            self.build(final=str(idx))
        root = self.target / "crates-v1"
        self.assertEqual(len(list((root / "cli").iterdir())), 4)
        self.assertEqual(self.build(final="6"), (True, True))
        self.assertEqual(self.build(final="0"), (True, False))
        root.chmod(0o755)
        with self.assertRaises(PermissionError):
            self.build()

    def entries(self, crate="cli"):
        return {path.name for path in (self.target / "crates-v1" / crate).iterdir()}

    def test_eviction_keeps_the_entries_used_last(self):
        self.build(final="0")
        first = self.entries()
        for idx in range(1, 4):
            self.build(final=str(idx))
        self.assertEqual(self.build(final="0"), (True, True))
        self.build(final="4")
        self.assertLessEqual(first, self.entries())
        self.assertEqual(self.build(final="1", publish=False), (True, False))

    def test_total_size_is_bounded_across_crates(self):
        self.build(first="a", final="0")
        root = self.target / "crates-v1"
        size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
        (root / "renamed-crate").mkdir()
        (root / "renamed-crate" / ("0" * 64)).mkdir()
        os.utime(root / "renamed-crate" / ("0" * 64), (0, 0))
        (root / "renamed-crate" / ("0" * 64) / "x").write_bytes(b"x" * size)
        with patch.object(cache, "MAX_BYTES", size + 8):
            self.build(first="b", final="1")
            self.assertEqual(self.build(first="b", final="1"), (True, True))
            self.assertEqual(self.build(first="a", final="0", publish=False), (False, False))
        self.assertFalse((root / "renamed-crate").exists())

    def test_leftovers_of_a_killed_publication_are_removed(self):
        self.build()
        root = self.target / "crates-v1"
        (root / ".new-dead" / "new").mkdir(parents=True)
        (root / ".new-dead" / "new" / "cli.rto").write_text("partial")
        (root / "cli" / "unknown").write_text("partial")
        (root / ".new-empty").mkdir()
        self.assertEqual(self.build(), (True, True))
        self.assertEqual({path.name for path in root.iterdir()}, {"engine", "cli"})
        self.assertEqual(len(self.entries()), 1)

    def test_eviction_waits_for_a_build_that_copies_an_entry(self):
        self.build(final="0")
        copying, done, order = threading.Event(), threading.Event(), []
        original = cache.CrateCache._copy

        def slow_copy(store, entry, name):
            if threading.current_thread() is reader and name == "cli":
                copying.set()
                # The writer must still be waiting when this copy goes on.
                self.assertFalse(done.wait(0.2))
                order.append("copied")
            return original(store, entry, name)

        hits = []
        reader = threading.Thread(target=lambda: hits.append(self.build(final="0")))
        with patch.object(cache.CrateCache, "_copy", slow_copy), \
             patch.object(cache, "VARIANTS", 1):
            reader.start()
            self.assertTrue(copying.wait(10))
            self.build(final="1")
            done.set()
            order.append("published")
            reader.join(10)
        self.assertEqual(hits, [(True, True)])
        self.assertEqual(order[0], "copied")

    def test_parallel_builds_leave_whole_entries(self):
        failures = []

        def builder(seed):
            try:
                for idx in range(12):
                    self.build(final=str((seed + idx) % 6))
            except BaseException as error:  # noqa: BLE001
                failures.append(error)

        threads = [threading.Thread(target=builder, args=(seed,)) for seed in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(60)
        self.assertEqual(failures, [])
        self.assertLessEqual(len(self.entries()), cache.VARIANTS)
        for entry in (self.target / "crates-v1" / "cli").iterdir():
            self.assertEqual((entry / cache.RECORD).read_bytes(),
                             cache.CrateCache._record(entry, entry.name, "cli"))

    def test_workspace_removes_folders_of_killed_builds_only(self):
        root = self.target / "work-v1"
        with cache.workspace(self.target) as live:
            (live / "object").write_text("live")
            dead = root / "dead"
            dead.mkdir(mode=0o700)
            (dead / "object").write_text("dead")
            with cache.workspace(self.target) as other:
                self.assertNotEqual(live, other)
                self.assertFalse(dead.exists())
                self.assertEqual((live / "object").read_text(), "live")
        self.assertEqual(list(root.iterdir()), [])

    def test_leftovers_of_any_kind_do_not_stop_a_workspace(self):
        root = self.target / "work-v1"
        root.mkdir(mode=0o700)
        (root / "file").write_text("dead")
        (root / "link").symlink_to(self.target)
        for name, mode in [("open", 0o755), ("closed", 0)]:
            (root / name).mkdir()
            (root / name / "object").write_text("dead")
            (root / name).chmod(mode)
        with cache.workspace(self.target) as work:
            self.assertEqual(list(root.iterdir()), [work])
        self.assertTrue(self.target.is_dir())

    def test_a_workspace_is_removed_under_the_lock_of_the_root(self):
        root = self.target / "work-v1"
        remove = cache.shutil.rmtree

        def check(path, *args, **kwargs):
            fd = os.open(root, os.O_DIRECTORY)
            try:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(fd)
            remove(path, *args, **kwargs)

        with patch.object(cache.shutil, "rmtree", side_effect=check) as removed:
            with cache.workspace(self.target):
                pass
        removed.assert_called_once()

    def test_unreadable_or_misplaced_cache_folders_are_replaced(self):
        self.build()
        crate = self.target / "crates-v1" / "cli"
        shutil.rmtree(crate)
        crate.write_text("not a folder")
        self.assertEqual(self.build(), (True, False))
        self.assertEqual(self.build(), (True, True))
        entry = next(crate.iterdir())
        for folder in (entry, crate):
            with self.subTest(folder=folder.name):
                folder.chmod(0)
                self.assertEqual(self.build(), (True, False))
                self.assertEqual(self.build(), (True, True))
        # An unreadable set that this build does not use must not stop it either.
        self.build(final="other")
        entry.chmod(0)
        self.assertEqual(self.build(final="other"), (True, True))

    def test_a_cache_that_cannot_be_written_does_not_discard_the_program(self):
        report = dict(source="s", compiler="c", stdlib="l")
        errors = io.StringIO()
        with patch.object(identity, "inspect_toolchain", return_value=(report, self.tool)), \
             patch.object(native, "toolchain_stamp", return_value="same"), \
             patch.object(native, "compile_program",
                          side_effect=lambda *args: args[3].write_bytes(b"image")), \
             patch.object(cache.CrateCache, "publish", side_effect=OSError("disk full")), \
             patch.dict(os.environ, {"CARGO_TARGET_DIR": str(self.target)}), \
             patch.object(sys, "argv", ["native", "checkpoint"]), \
             redirect_stderr(errors):
            native.main()
        self.assertIn("warning: the crate cache was not updated: disk full", errors.getvalue())
        self.assertEqual((self.target / "openrattle" / "gaudium-checkpoint").read_bytes(), b"image")

    def test_main_bypasses_cache_and_rejects_changed_inputs(self):
        report = dict(source="s", compiler="c", stdlib="l")
        argv = ["native", "checkpoint"]
        stamps = iter(["same", "same", "same", "same", "before", "after"])
        def fake_compile(crates, tool, work, binary, inputs, sdk, store, features, cc):
            binary.write_bytes(b"image")
            for name, _ in crates:
                if store:
                    self.assertFalse(store.restore(name, "source", [], None))
                    for output in cache.outputs(name):
                        (work / output).write_bytes(b"partial")

        with patch.object(identity, "inspect_toolchain", return_value=(report, self.tool)), \
             patch.object(native, "toolchain_stamp", side_effect=lambda tool: next(stamps)), \
             patch.object(native, "c_toolchain", return_value=C_TOOLS), \
             patch.object(native, "compile_program", side_effect=fake_compile), \
             patch.dict(os.environ, {"CARGO_TARGET_DIR": str(self.target)}):
            root = self.target / "openrattle"
            with patch.object(sys, "argv", argv + ["--no-cache"]):
                native.main()
                self.assertFalse((root / "crates-v1").exists())
            with patch.object(sys, "argv", argv), \
                 patch.object(native, "driver_snapshot", side_effect=[{Path("native"): "before"}, {}]):
                with self.assertRaisesRegex(SystemExit, "changed during compilation"):
                    native.main()
                self.assertEqual(list(root.rglob("artifacts.json")), [])
            # The digests match, but a library was replaced and put back.
            with patch.object(sys, "argv", argv), \
                 self.assertRaisesRegex(identity.IdentityError, "inputs changed"):
                native.main()
            self.assertEqual(list(root.rglob("artifacts.json")), [])
            with patch.object(sys, "argv", argv), patch.object(native, "toolchain_stamp"), \
                 patch.object(native, "c_toolchain", side_effect=[C_TOOLS, {}]), \
                 self.assertRaisesRegex(identity.IdentityError, "C toolchain changed"):
                native.main()
            self.assertEqual(list(root.rglob("artifacts.json")), [])
            self.assertEqual(list((root / "work-v1").iterdir()), [])

    def test_compiler_sees_only_hashed_inputs_and_no_caller_environment(self):
        engine = self.target / "gaudium"
        crates = [("gaudium_files", "files/src/lib.rs"), ("gaudium_text", "text/src/lib.rs")]
        for _, entry in crates:
            (engine / entry).parent.mkdir(parents=True)
            (engine / entry).write_text("v1")
        (engine / "undeclared.txt").write_text("v1")
        tool = {"RATTLE_COMPILER": "frontend", "RATTLE_STD_CRATES": "std", "RATTLE_LIBRARY": "lib",
                    "RATTLE_DEFAULT_PROCESSOR": "cpu-of-the-pin"}
        seen = []

        def record(command, *, cwd, env, check):
            if command[0] == "frontend":
                self.assertEqual(env, {})
            if command[1] == "interface":
                seen.append(sorted(p.relative_to(cwd).as_posix()
                                   for p in cwd.rglob("*") if p.is_file()))

        def compile(folder, inputs):
            work = self.target / folder
            work.mkdir()
            native.compile_program(crates, tool, work, work / "program", inputs)

        with patch.object(native, "ENGINE", engine), \
             patch.object(subprocess, "run", side_effect=record):
            _, inputs = native.source_snapshot(crates)
            compile("one", inputs)
            self.assertEqual(seen, [["gaudium/files/src/lib.rs"],
                                    ["gaudium/files/src/lib.rs", "gaudium/text/src/lib.rs"]])
            (engine / "text/src/lib.rs").write_text("v2")
            with self.assertRaisesRegex(identity.IdentityError, "text/src/lib.rs changed"):
                compile("two", inputs)

    def test_toolchain_stamp_detects_a_replaced_and_restored_library(self):
        library = self.target / "std"
        library.mkdir()
        compiler = self.target / "rattle"
        for path in [compiler, *(library / f"std.{ext}" for ext in identity.STD_EXTENSIONS)]:
            path.write_text("v1")
        tool = {"RATTLE_COMPILER": str(compiler), "RATTLE_STD_CRATES": "std",
                "RATTLE_LIBRARY": str(self.target)}
        before = native.toolchain_stamp(tool)
        self.assertEqual(native.toolchain_stamp(tool), before)
        os.rename(library / "std.rto", library / "kept")
        (library / "std.rto").write_text("v1")
        self.assertNotEqual(native.toolchain_stamp(tool), before)

    def test_shared_folder_serves_builds_with_other_targets(self):
        shared = self.target / "shared"
        report = dict(source="s", compiler="c", stdlib="l")
        hits = []

        def fake_compile(crates, tool, work, binary, inputs, sdk, store, features, cc):
            binary.write_bytes(b"image")
            for name, _ in crates:
                hits.append(store.restore(name, "source", [], None))
                for output in cache.outputs(name):
                    (work / output).write_text(name)

        with patch.object(identity, "inspect_toolchain", return_value=(report, self.tool)), \
             patch.object(native, "toolchain_stamp"), \
             patch.object(native, "c_toolchain", return_value=C_TOOLS), \
             patch.object(native, "compile_program", side_effect=fake_compile), \
             patch.object(sys, "argv", ["native", "checkpoint", "--cache", str(shared)]):
            for checkout in ("one", "two"):
                with patch.dict(os.environ, {"CARGO_TARGET_DIR": str(self.target / checkout)}):
                    native.main()
                self.assertFalse((self.target / checkout / "openrattle/crates-v1").exists())
        crates = len(native.PROGRAMS["checkpoint"])
        self.assertEqual(hits, [False] * crates + [True] * crates)

    def test_rapid_targets_compile_with_own_features_and_entry_points(self):
        for program, crate, feature in (
            ("rapid-stage", native.RAPID_STAGE, "rapid-stage"),
            ("rapid-family", native.RAPID_FAMILY, "rapid-family"),
        ):
            with self.subTest(program=program), tempfile.TemporaryDirectory() as folder:
                work = Path(folder)
                calls = []
                tool = {"RATTLE_COMPILER": "frontend", "RATTLE_STD_CRATES": "std",
                        "RATTLE_LIBRARY": str(work / "lib"),
                        "RATTLE_DEFAULT_PROCESSOR": "cpu-of-the-pin"}

                def record(command, **options):
                    calls.append(list(map(str, command)))
                    self.assertTrue(options["check"])

                crates = native.PROGRAMS[program]
                features = native_features.resolve(native.ENGINE, native.ENGINE_PROGRAMS[program])
                _, inputs = native.source_snapshot(crates)
                with patch.object(subprocess, "run", side_effect=record):
                    native.compile_program(crates, tool, work, work / program, inputs, work / "sdk",
                                           features=features)
                steps = [cmd for cmd in calls if cmd[1] == "bodies"]
                self.assertEqual([crate_of(cmd) for cmd in steps][-2:], [native.ENGINE_LIB, crate])
                for command in steps[-2:]:
                    name = crate_of(command)
                    self.assertIn(f"{name}/openrattle-native", command)
                    self.assertIn(f"{name}/{feature}", command)
                    self.assertNotIn(f"{name}/release", command)
                guard = next(cmd for cmd in calls if "-c" in cmd and any(a.endswith(".c") for a in cmd))
                self.assertIn("-march=x86-64", guard)
                self.assertIn("-std=c11", guard)
                self.assertIn("-fPIE", guard)
                self.assertIn(f"gaudium/{native.PROCESSOR_CHECK}", guard)
                guard_obj = guard[guard.index("-o") + 1]
                host = next(cmd for cmd in calls if "-pie" in cmd)
                self.assertIn(guard_obj, host)
                link = calls[-1]
                self.assertEqual(link[1], "link")
                self.assertEqual(link[link.index("--table-space") + 1], str(16 << 20))

    def test_cli_tree_is_separate_from_engine_and_nested_cli_modules(self):
        engine = self.target / "gaudium"
        library, cli = native.PROGRAMS["gaudium"][-2:]
        stage = native.PROGRAMS["rapid-stage"][-1]
        family = native.PROGRAMS["rapid-family"][-1]
        files = ["gaudium/Cargo.toml", "gaudium/src/lib.rs", "gaudium/src/main.rs",
                 "gaudium/src/cli/serve.rs", "gaudium/src/vision/cli/mod.rs",
                 "gaudium/src/bin/rapid-stage.rs", "gaudium/src/bin/rapid-family.rs",
                 "third_party/gguf-iq-grids/grids.rs", "ui/observatory/replay.json",
                 *["gaudium/" + leaf for crate in (library, cli) for leaf in native.ASSEMBLY[crate[0]]]]
        for name in files:
            (self.target / name).parent.mkdir(parents=True, exist_ok=True)
            (self.target / name).write_text("v1")
        with patch.object(native, "ENGINE", engine):
            before = native.source_snapshot([library])[1]
            previous = native.source_snapshot([cli])[1]
            stage_before = native.source_snapshot([stage])[1]
            family_before = native.source_snapshot([family])[1]
            for module in ["src/cli/serve.rs", "src/main.rs"]:
                (engine / module).write_text("v2")
                self.assertEqual(native.source_snapshot([library])[1], before)
                self.assertEqual(native.source_snapshot([stage])[1], stage_before)
                self.assertEqual(native.source_snapshot([family])[1], family_before)
                self.assertNotEqual(native.source_snapshot([cli])[1], previous)
                previous = native.source_snapshot([cli])[1]
            (engine / "src/bin/rapid-stage.rs").write_text("v2")
            self.assertEqual(native.source_snapshot([library])[1], before)
            self.assertEqual(native.source_snapshot([cli])[1], previous)
            self.assertEqual(native.source_snapshot([family])[1], family_before)
            self.assertNotEqual(native.source_snapshot([stage])[1], stage_before)
            (engine / "src/vision/cli/mod.rs").write_text("v2")
            self.assertNotEqual(native.source_snapshot([library])[1], before)


if __name__ == "__main__":
    unittest.main()
