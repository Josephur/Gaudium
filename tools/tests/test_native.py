"""CPU-only tests of native client inputs, compile options and SDK checks."""

import importlib.machinery
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1] / "rattle"
sys.path.insert(0, str(TOOLS))
import identity  # noqa: E402
import native_sdk as sdk  # noqa: E402

loader = importlib.machinery.SourceFileLoader("native", str(TOOLS / "native"))
native = types.ModuleType(loader.name)
native.__file__ = loader.path
loader.exec_module(native)


class SdkInputs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.release = self.root / "public"
        self.release.mkdir()
        for item in sdk.INPUTS:
            (self.release / item).write_bytes(item.name.encode())
        self.pin = identity.sha256_tree(self.release, list(sdk.INPUTS))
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
        with patch.object(sdk, "ARTIFACTS", self.pin):
            return sdk.stage(self.release, self.tool, self.root)

    def test_only_the_pinned_inputs_reach_the_compiler(self):
        (self.release / "unrelated.rto").write_text("ignored")
        build = self.stage()
        self.assertEqual(set(p.name for p in build.iterdir()), {p.name for p in sdk.INPUTS})
        (self.release / sdk.ADAPTER).write_bytes(b"replacement")
        self.assertEqual(identity.sha256_tree(build, list(sdk.INPUTS)), self.pin)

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
                    "RATTLE_LIBRARY": str(work / "lib")}

            def record(command, **options):
                calls.append(list(map(str, command)))
                self.assertTrue(options["check"])

            with patch.object(subprocess, "run", side_effect=record):
                native.compile_program(native.PROGRAMS["gaudium"], tool, work,
                                       work / "gaudium", work / "sdk")
            steps = [cmd for cmd in calls if cmd[1] == "bodies"]
            self.assertEqual([cmd[3] for cmd in steps][-2:], ["gaudium", "gaudium_cli"])
            for command in steps:
                name = command[3]
                self.assertNotIn(name + "/test-support", command)
                if name in {"gaudium", "gaudium_cli", "gaudium_both", "gaudium_video", "gaudium_card", "gaudium_base"}:
                    self.assertIn(name + "/openrattle-native", command)
                self.assertFalse(Path(command[-1]).is_absolute())
            host = next(cmd for cmd in calls if "-pie" in cmd)
            leaves = [arg for arg in host if arg.endswith((".S", ".s"))]
            self.assertEqual(sorted(leaves), sorted({
                "gaudium/" + leaf for group in native.ASSEMBLY.values() for leaf in group}))
            self.assertIn(str(work / "sdk" / sdk.ADAPTER), host)
            link = calls[-1]
            self.assertEqual(link[1], "link")
            self.assertIn("--unproved", link)
            self.assertEqual(link[link.index("--table-space") + 1], str(16 << 20))
            for crate in sdk.CRATES:
                self.assertIn(str(work / "sdk" / (crate + ".rto")), link)

    def test_host_contracts_link_and_record_only_the_required_leaves(self):
        report = dict(source="s", compiler="c", stdlib="l")
        tool = {"RATTLE_COMPILER": "frontend", "RATTLE_STD_CRATES": "std",
                "RATTLE_LIBRARY": "lib"}
        leaves = dict.fromkeys(
            ("process-check", "panic-check", "host-check", "decoder-check"),
            [native.PROCESS_ASM, native.PANIC_PARK_ASM],
        )
        leaves |= {"stream-check": [native.STREAM_ASM], "checkpoint": []}
        self.assertEqual(set(leaves), set(native.PROGRAMS) - {"gaudium"})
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
                     patch.dict(os.environ, {"CARGO_TARGET_DIR": folder}), \
                     patch.object(sys, "argv", ["native", program]):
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
                digest = native.source_snapshot(crates)
                self.assertEqual(identity.sha256_records(digest.items()),
                                 identity.sha256_tree(root, [Path(f) for f in files]))
                for name in files:
                    with self.subTest(name=name):
                        (root / name).write_bytes(b"changed")
                        self.assertNotEqual(digest, native.source_snapshot(crates))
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
                 if path.suffix in {".S", ".s"}}
        linked = native.assembly_inputs(crates)
        self.assertIn(native.PROCESS_ASM, found)
        self.assertIn(native.PANIC_PARK_ASM, found)
        self.assertIn(native.STREAM_ASM, found)
        self.assertLessEqual(found, set(linked))
        self.assertEqual(len(linked), len(set(linked)))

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
                 patch.object(native, "ASSEMBLY", {"sample": ["src/leaf.S"]}), \
                 patch.dict(native.PROGRAMS, {"gaudium": [("sample", "src/leaf.S")]}), \
                 patch.object(native, "compile_program", side_effect=compile_stub), \
                 patch.object(sdk, "stage", return_value=root), \
                 patch.object(identity, "inspect_toolchain", return_value=(report, {})), \
                 patch.object(identity, "sha256_file", side_effect=late_edit), \
                 patch.dict(os.environ, {"CARGO_TARGET_DIR": str(root)}), \
                 patch.object(sys, "argv", ["native", "gaudium", "--sdk", str(root)]):
                native.main()
            self.assertEqual(leaf.read_bytes(), b"next build")
            manifest = json.loads((root / "openrattle/gaudium.json").read_text())
            self.assertEqual(manifest["assembly"], {"src/leaf.S": expected})
            self.assertEqual(manifest["source_sha256"], identity.sha256_records([
                (Path("gaudium/src/leaf.S"), expected)]))


if __name__ == "__main__":
    unittest.main()
