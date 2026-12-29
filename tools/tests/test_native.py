"""CPU-only tests of native client inputs, compile options and SDK checks."""

import importlib.machinery
import json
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
                if name in {"gaudium", "gaudium_cli", "gaudium_both", "gaudium_card", "gaudium_base"}:
                    self.assertIn(name + "/openrattle-native", command)
                self.assertFalse(Path(command[-1]).is_absolute())
            host = next(cmd for cmd in calls if "-pie" in cmd)
            for leaf in native.ASSEMBLY:
                self.assertEqual(host.count("gaudium/" + leaf), 1)
            self.assertIn(str(work / "sdk" / sdk.ADAPTER), host)
            link = calls[-1]
            self.assertEqual(link[1], "link")
            self.assertIn("--unproved", link)
            self.assertEqual(link[link.index("--table-space") + 1], str(16 << 20))
            for crate in sdk.CRATES:
                self.assertIn(str(work / "sdk" / (crate + ".rto")), link)

    def test_data_and_assembly_are_part_of_the_source_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            engine = root / "gaudium"
            files = [
                "gaudium/Cargo.toml", "gaudium/src/lib.rs", "gaudium/src/server/a2ui_prompt.md",
                "third_party/gguf-iq-grids/grids.rs", "ui/observatory/replay.json",
                *["gaudium/" + leaf for leaf in native.ASSEMBLY],
            ]
            for name in files:
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_bytes(b"original")
            with patch.object(native, "ENGINE", engine):
                crates = [(native.ENGINE_LIB, "src/lib.rs")]
                digest = native.source_hash(crates)
                for name in files:
                    with self.subTest(name=name):
                        (root / name).write_bytes(b"changed")
                        self.assertNotEqual(digest, native.source_hash(crates))
                        (root / name).write_bytes(b"original")


if __name__ == "__main__":
    unittest.main()
