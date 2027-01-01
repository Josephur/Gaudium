"""The release archive of both builders, made by the packaging script from this checkout with a stand-in for the
executable. No compiler, no card, no network."""

import datetime
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
# Git tells a hook, and what it starts, which repository to use. The tests make repositories of their own.
for name in subprocess.check_output(["git", "rev-parse", "--local-env-vars"], text=True).split():
    os.environ.pop(name, None)
sys.path.insert(0, str(ROOT / "tools/rattle"))
import identity  # noqa: E402
import native_features  # noqa: E402
import native_sdk  # noqa: E402

spec = importlib.util.spec_from_file_location("native_record", ROOT / "packaging/native-record.py")
native_record = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native_record)

VERSION = subprocess.run([ROOT / "packaging/crate-version.sh"], check=True, capture_output=True, text=True).stdout.strip()
NAME = f"gaudium-{VERSION}-linux-x86_64"
ORDINARY_ONLY = {"rustc"}


def build_record(binary, commit):
    """What tools/rattle/native writes for this checkout, without compiling anything."""
    driver, pin = native_record.load_driver(), identity.load_pin()
    sources, _ = driver.source_snapshot(driver.PROGRAMS["gaudium"])
    tool = {"version": "tool 1", "sha256": "0" * 64}
    return {
        "program": "gaudium", "link": identity.NATIVE_LINK, "processor": pin["default_processor"],
        "build_commit": commit[:12], "binary_sha256": identity.sha256_file(binary),
        "source_sha256": identity.sha256_records(sources.items()),
        "recipe_sha256": identity.sha256_records(driver.driver_snapshot().items()),
        "features": native_features.resolve(driver.ENGINE),
        "sdk": {"commit": native_sdk.COMMIT, "source_sha256": native_sdk.SOURCE,
                "artifacts_sha256": native_sdk.ARTIFACTS, "adapter_sha256": next(iter(native_sdk.ADAPTERS))},
        "toolchain": {"source": {"commit": pin["source_commit"], "git_dirty": False},
                      "compiler": {"sha256": pin["compiler_sha256"]},
                      "stdlib": {"stdlib_sha256": pin["stdlib_sha256"]}},
        "c_toolchain": {"compiler": tool, "assembler": tool, "linker": tool, "target": "x86_64-linux-gnu"},
    }


def git(folder, *args):
    return subprocess.run(["git", "-C", folder, "-c", "user.name=t", "-c", "user.email=t@example.org", *args],
                          check=True, capture_output=True, text=True).stdout


class Packaging(unittest.TestCase):
    """Packs a clone of this checkout. Changes that are not committed here yet are committed there."""

    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.checkout = Path(temporary.name) / "checkout"
        git(ROOT, "clone", "-q", "--shared", "--no-checkout", ROOT, cls.checkout)
        git(cls.checkout, "checkout", "-q", git(ROOT, "rev-parse", "HEAD").strip())
        git(ROOT, "diff", "--binary", "HEAD", f"--output={temporary.name}/changes")
        if Path(temporary.name, "changes").stat().st_size:
            git(cls.checkout, "apply", f"{temporary.name}/changes")
        for name in filter(None, git(ROOT, "ls-files", "-o", "--exclude-standard", "-z").split("\0")):
            (cls.checkout / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, cls.checkout / name)
        cls.adapt()
        cls.head = cls.commit_all()

    @classmethod
    def adapt(cls):
        pass

    @classmethod
    def commit_all(cls):
        git(cls.checkout, "add", "-A")
        git(cls.checkout, "commit", "-q", "--allow-empty", "-m", "test")
        return git(cls.checkout, "rev-parse", "HEAD").strip()

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def binary(self, version, folder="built"):
        path = self.root / folder / "gaudium"
        path.parent.mkdir(exist_ok=True)
        path.write_text(f"#!/bin/sh\necho 'gaudium {VERSION}{version}'\n")
        path.chmod(0o755)
        return path

    def package(self, *options, builder="cargo", **env):
        out = self.root / "out"
        done = subprocess.run([self.checkout / "packaging/package-release.sh", "--sdk-version", "1.24.2-481", "--out", out,
                               *(["--builder", builder] if builder else []), *options],
                              env={**os.environ, **env}, capture_output=True, text=True, timeout=120)
        return done, out / f"{NAME}-cargo.tar.gz"

    @staticmethod
    def contents(archive):
        with tarfile.open(archive) as tar:
            return {m.name.partition("/")[2]: tar.extractfile(m).read() for m in tar if m.isfile()}


class Service(unittest.TestCase):
    def test_the_service_takes_the_card_by_itself_and_a_setting_can_switch_that_off(self):
        linux = ROOT / "packaging/linux"
        unit = (linux / "gaudium.service").read_text().splitlines()
        self.assertIn("Environment=GAUDIUM_CARD_LOCK=--own-card-lock", unit)
        # an unquoted variable that is empty is no argument at all (systemd.service(5))
        self.assertIn("ExecStart=/usr/bin/gaudium $GAUDIUM_CARD_LOCK --serve $GAUDIUM_SERVE_ARGS", unit)
        settings = [line for line in (linux / "gaudium.env").read_text().splitlines() if not line.startswith("#")]
        self.assertIn("GAUDIUM_H6=auto", settings)
        self.assertFalse([line for line in settings if line.startswith("GAUDIUM_CARD_LOCK")])
        self.assertFalse([line for line in settings if line.startswith("GAUDIUM_ACCEPT_THUNK_SHA256")])
        self.assertIn("#GAUDIUM_ACCEPT_THUNK_SHA256=", (linux / "gaudium.env").read_text().splitlines())


class CargoArchive(Packaging):
    def test_the_cargo_archive_says_what_it_is_and_holds_every_licence_it_names(self):
        done, archive = self.package("--bin", self.binary(f" ({self.head[:12]})"))
        self.assertEqual(done.returncode, 0, done.stderr)
        files = self.contents(archive)
        self.assertIn("kernels/tpc/add_norm_gaudi2.c", files)
        self.assertFalse(any(name.startswith(("kernels/glue/", "kernels/sim/")) for name in files))
        with tarfile.open(archive) as tar:  # whatever umask made this checkout
            self.assertEqual({oct(m.mode) for m in tar if m.isdir() or m.mode & 0o100}, {"0o755"})
            self.assertEqual({oct(m.mode) for m in tar if m.isfile() and not m.mode & 0o100}, {"0o644"})
        info = files["BUILD-INFO.txt"].decode()
        self.assertRegex(info, r"(?m)^builder +cargo: Built with Cargo and Rust\.$")
        self.assertRegex(info, r"(?m)^processor +any x86-64 ")
        self.assertLessEqual(ORDINARY_ONLY, {line.split()[0] for line in info.splitlines() if line})
        for word in ("unproved", "x86-64-v3"):
            self.assertNotIn(word, info.lower())
        install = files["INSTALL.md"].decode()
        self.assertIn("This archive is: Built with Cargo and Rust.", install)
        self.assertIn("- Any x86-64 processor.", install)
        self.assertIn(f"tar -xzf {NAME}-cargo.tar.gz", install)
        self.assertNotIn("BUILD-RECORD.json", files)
        self.assertFalse([name for name in files if name.startswith("third_party/openrattle")])
        notices = files["THIRD_PARTY_NOTICES.md"].decode()
        named = set(re.findall(r"`((?:third_party|ui)/[^`]*LICENSE[^`]*)`", notices))
        self.assertGreater(len(named), 10)
        self.assertLessEqual(named, set(files))
        for library in ("G2CFirm SDK", "Rust standard library", "OpenRattle"):
            self.assertIn(f"[{library}]", notices)

    def test_the_packages_do_not_depend_on_when_the_archive_was_written(self):
        """A stand-in for nfpm writes down every date that it is given, and one for rpm lists the files from that."""
        tools = self.root / "tools"
        tools.mkdir()
        readelf_body = """cat <<'EOF'
Version needs section '.gnu.version_r' contains 1 entry:
  000000: Version: 1  File: libc.so.6  Cnt: 1
  0x0010:   Name: GLIBC_2.34  Flags: none  Version: 2
EOF"""
        for name, body in (("readelf", readelf_body), ("nfpm", """
            while [ $# -gt 0 ]; do case $1 in --config) config=$2 ;; --target) target=$2 ;; esac; shift; done
            { echo "$SOURCE_DATE_EPOCH"; find "${config%/*}/stage" -printf '%T@ /%P\\n' | sort; } > "$target/package.rpm" """),
                           ("rpm", """sed -n 's|^[^ ]* /|/|p' "$2" """)):
            (tools / name).write_text(f"#!/bin/sh\n{body}\n")
            (tools / name).chmod(0o755)
        path = f"{tools}:{os.environ['PATH']}"
        done, archive = self.package("--bin", self.binary(f" ({self.head[:12]})"), PATH=path)
        self.assertEqual(done.returncode, 0, done.stderr)
        commit = git(self.checkout, "log", "-1", "--format=%ct").strip()
        for written in (1_000_000_000, 1_500_000_000):
            os.utime(archive, (written, written))
            done = subprocess.run([self.checkout / "packaging/build-packages.sh", "--archive", archive, "--formats", "rpm", "--nfpm", tools / "nfpm"],
                                  env={**os.environ, "PATH": path}, capture_output=True, text=True, timeout=120)
            self.assertEqual(done.returncode, 0, done.stderr)
            epoch, *files = (archive.parent / "package.rpm").read_text().splitlines()
            self.assertEqual(epoch, commit)
            self.assertGreater(len(files), 100)
            self.assertEqual({float(line.split()[0]) for line in files}, {float(commit)})
        (tools / "rpm").write_text("#!/bin/sh\necho not an rpm package >&2\nexit 254\n")
        done = subprocess.run([self.checkout / "packaging/build-packages.sh", "--archive", archive, "--formats", "rpm", "--nfpm", tools / "nfpm"],
                              env={**os.environ, "PATH": path}, capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 1)
        self.assertIn("not an rpm package\nbuild-packages: rpm cannot read package.rpm", done.stderr)

    def test_the_packages_of_the_two_builds_have_names_of_their_own(self):
        """A stand-in for nfpm names its file as nfpm does: an Arch release is a plain number there."""
        tools = self.root / "tools"
        tools.mkdir()
        readelf_body = """cat <<'EOF'
Version needs section '.gnu.version_r' contains 1 entry:
  000000: Version: 1  File: libc.so.6  Cnt: 2
  0x0010:   Name: GLIBC_2.39  Flags: WEAK  Version: 3
  0x0020:   Name: GLIBC_2.35  Flags: none  Version: 2
EOF"""
        for name, body in (("readelf", readelf_body), ("nfpm", """
            while [ $# -gt 0 ]; do case $1 in --config) config=$2 ;; --target) target=$2 ;; esac; shift; done
            release=$(sed -n 's/^release: "\\(.*\\)"$/\\1/p' "$config"); [ "$release" = 1.cargo ] || exit 3
            cd "${config%/*}/stage" && tar --zstd -cf "$target/gaudium-0-1-x86_64.pkg.tar.zst" etc usr """)):
            (tools / name).write_text(f"#!/bin/sh\n{body}\n")
            (tools / name).chmod(0o755)
        env = {**os.environ, "PATH": f"{tools}:{os.environ['PATH']}"}
        done, archive = self.package("--bin", self.binary(f" ({self.head[:12]})"), PATH=env["PATH"])
        self.assertEqual(done.returncode, 0, done.stderr)

        def build(path):
            return subprocess.run([self.checkout / "packaging/build-packages.sh", "--archive", path, "--formats", "archlinux"],
                                  env=env, capture_output=True, text=True, timeout=120)

        # A WEAK VERNEED entry only warns at load and does not raise the required glibc floor.
        self.assertIn("needs glibc 2.35 or later", self.contents(archive)["BUILD-INFO.txt"].decode())
        done = build(archive)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue((archive.parent / "gaudium-0-1.cargo-x86_64.pkg.tar.zst").is_file())
        # The archive of one build under the name of the other.
        with tarfile.open(archive) as tar:
            tar.extractall(self.root / "renamed", filter="data")
        (self.root / "renamed" / f"{NAME}-cargo").rename(self.root / "renamed" / NAME)
        with tarfile.open(self.root / f"{NAME}.tar.gz", "w:gz") as tar:
            tar.add(self.root / "renamed" / NAME, NAME)
        done = build(self.root / f"{NAME}.tar.gz")
        self.assertEqual(done.returncode, 1)
        self.assertIn("name does not fit its builder, cargo", done.stderr)

    def test_glibc_floor_follows_non_weak_verneed_entries(self):
        """Flags: none in VERNEED is a hard load requirement even when a symbol is weak; Flags: WEAK is not."""
        cases = [
            ("weak_verneed_ignored", """\
Version symbols section '.gnu.version' contains 2 entries:
  000:   0 (*local*)       3 (GLIBC_2.99)

Version needs section '.gnu.version_r' contains 2 entries:
  000000: Version: 1  File: libm.so.6  Cnt: 1
  0x0010:   Name: GLIBC_2.35  Flags: none  Version: 4
  0x0020: Version: 1  File: libc.so.6  Cnt: 3
  0x0030:   Name: GLIBC_2.39  Flags: WEAK  Version: 3
  0x0040:   Name: GLIBC_2.34  Flags: none  Version: 2
  0x0050:   Name: GLIBC_PRIVATE  Flags: none  Version: 5
""", "2.35"),
            ("non_weak_verneed_kept", """\
Version definition section '.gnu.version_d' contains 1 entry:
  0x0010:   Name: GLIBC_2.99  Flags: none  Version: 9

Version needs section '.gnu.version_r' contains 1 entry:
  000000: Version: 1  File: libc.so.6  Cnt: 2
  0x0010:   Name: GLIBC_2.39  Flags: none  Version: 3
  0x0020:   Name: GLIBC_2.34  Flags: none  Version: 2
""", "2.39"),
        ]
        for label, verinfo, expected in cases:
            with self.subTest(label=label):
                tools = self.root / f"tools-{label}"
                tools.mkdir()
                (tools / "readelf").write_text(f"#!/bin/sh\ncat <<'EOF'\n{verinfo}EOF\n")
                (tools / "readelf").chmod(0o755)
                done, archive = self.package("--bin", self.binary(f" ({self.head[:12]})", f"bin-{label}"),
                                             PATH=f"{tools}:{os.environ['PATH']}")
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertIn(f"needs glibc {expected} or later", self.contents(archive)["BUILD-INFO.txt"].decode())
        # Real ELF linked with GNU ld for a weak symbol: if ld emits Flags: none for GLIBC_2.39, it must be kept.
        if shutil.which("cc") and shutil.which("readelf"):
            src = self.root / "weak.c"
            prog = self.root / "weak-bin"
            src.write_text(f'#include <stdio.h>\nextern int pidfd_getpid(int) __attribute__((weak));\n'
                           f'int main(void) {{ puts("gaudium {VERSION} ({self.head[:12]})");'
                           f' return pidfd_getpid ? (pidfd_getpid(0) < 0 ? 0 : 0) : 0; }}\n')
            built = subprocess.run(["cc", src, "-o", prog], capture_output=True, text=True)
            if built.returncode == 0:
                info = subprocess.run(["readelf", "-W", "--version-info", prog],
                                      env={**os.environ, "LC_ALL": "C"}, capture_output=True, text=True, check=True).stdout
                if re.search(r"Name:\s+GLIBC_2\.39\s+Flags:\s+none\b", info):
                    done, archive = self.package("--bin", prog)
                    self.assertEqual(done.returncode, 0, done.stderr)
                    self.assertIn("needs glibc 2.39 or later", self.contents(archive)["BUILD-INFO.txt"].decode())

    def test_a_native_binary_is_not_packed_as_an_ordinary_one(self):
        done, archive = self.package("--bin", self.binary(f" ({self.head[:12]})"), builder=None)
        self.assertEqual(done.returncode, 1)
        self.assertIn("which is a cargo build, not the native build asked for", done.stderr)
        done, archive = self.package("--bin", self.binary(" (OpenRattle, unproved link)"))
        self.assertEqual(done.returncode, 1)
        self.assertIn("which is a native build, not the cargo build asked for", done.stderr)
        self.assertFalse(archive.exists())

    def test_the_archive_is_the_commit_that_it_names(self):
        good = self.binary(f" ({self.head[:12]})")

        def append(name):
            with (self.checkout / name).open("a") as file:
                file.write("edited\n")

        changed = {
            "kernels/Makefile": append, "ui/index.html": append, "THIRD_PARTY_NOTICES.md": append,
            "gaudium/src/main.rs": lambda name: (self.checkout / name).unlink(),
            "gaudium/src/untracked.rs": append, "docs/untracked.md": append,
            "packaging/build-packages.sh": lambda name: (self.checkout / name).chmod(0o644),
        }
        for name, change in changed.items():
            with self.subTest(name):
                change(name)
                done, archive = self.package("--bin", good)
                git(self.checkout, "reset", "-q", "--hard")
                git(self.checkout, "clean", "-q", "-f")
                self.assertEqual(done.returncode, 1, done.stderr)
                self.assertIn("these files are not as in it", done.stderr)
                self.assertIn(name, done.stderr)
                self.assertFalse(archive.exists())
        for version in ("", " (deadbeefdead)", f" ({self.head[:7]})", f" ({self.head[:12]}-dirty)"):
            with self.subTest(version=version):
                done, archive = self.package("--bin", self.binary(version, "other"))
                self.assertEqual(done.returncode, 1)
                self.assertIn(f"the checkout is at {self.head}", done.stderr)
                self.assertFalse(archive.exists())
        done, archive = self.package("--bin", good, SOURCE_DATE_EPOCH="1000000000")
        self.assertEqual(done.returncode, 0, done.stderr)
        committed = int(git(self.checkout, "log", "-1", "--format=%ct"))
        date = datetime.datetime.fromtimestamp(committed, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        info = self.contents(archive)["BUILD-INFO.txt"].decode()
        self.assertRegex(info, rf"(?m)^commit +{self.head}$")
        self.assertRegex(info, rf"(?m)^commit date +{date}$")

    def test_an_unknown_builder_is_refused(self):
        done, _ = self.package(builder="other")
        self.assertIn("--builder is cargo or native", done.stderr)


@unittest.skipIf(sys.version_info < (3, 11), "a native build needs Python 3.11")
class NativeArchive(Packaging):
    """The pinned checkout is replaced by a small repository, whose commit takes the place of the pinned one.
    As in OpenRattle's repository, the toolchain is a subfolder."""

    @classmethod
    def adapt(cls):
        cls.home = cls.checkout.parent / "fork/rattle"
        for name in ("LICENSE", "NOTICE", "library/third_party/one/LICENSE-MIT", "third_party/two/COPYING",
                     "library/core/src/copying.rt", "library/core/proofs/Copying.antt", "docs/LICENSE", "library/core/src/lib.rt"):
            (cls.home / name).parent.mkdir(parents=True, exist_ok=True)
            (cls.home / name).write_text(f"{name} of the pin\n")
        for name in ("LICENSE", "NOTICE"):
            (cls.home.parent / name).write_text(f"{name} of the whole repository\n")
        git(cls.checkout, "init", "-q", cls.home.parent)
        git(cls.home.parent, "add", "-A")
        git(cls.home.parent, "commit", "-q", "-m", "pin")
        cls.pinned = git(cls.home, "rev-parse", "HEAD").strip()
        pin = cls.checkout / "tools/rattle/openrattle.pin"
        pin.write_text(re.sub(r"(?m)^source_commit=.*$", f"source_commit={cls.pinned}", pin.read_text()))

    def setUp(self):
        super().setUp()
        self.engine = self.binary(f" ({self.head[:12]}, OpenRattle, unproved link)")

    def test_the_licences_are_those_of_the_pinned_commit(self):
        (self.home / "LICENSE").write_text("edited later")
        stage = self.root / "stage"
        native_record.pack_licences(self.home, self.pinned, stage)
        packed = {path.relative_to(stage).as_posix(): path.read_text() for path in stage.rglob("*") if path.is_file()}
        self.assertEqual(packed, {"NOTICE.repository": "NOTICE of the whole repository\n", **{
            name: f"{name} of the pin\n" for name in (
                "LICENSE", "NOTICE", "library/third_party/one/LICENSE-MIT", "third_party/two/COPYING")}})

    def test_a_record_of_anything_else_is_refused(self):
        record = build_record(self.engine, self.head)
        native_record.check(record, self.engine, self.head)
        other = {
            "program": "host-check", "link": "proved", "binary_sha256": "0" * 64, "build_commit": "0" * 12,
            "source_sha256": "0" * 64, "recipe_sha256": "0" * 64, "sdk": {}, "processor": "x86-64",
            "features": {**record["features"], "gaudium": ["default"]},
            "toolchain": {**record["toolchain"], "source": {**record["toolchain"]["source"], "git_dirty": True}},
        }
        for key, value in [*other.items(), ("build_commit", None), ("build_commit", self.head[:7]),
                           ("sdk", {**record["sdk"], "adapter_sha256": "0" * 64})]:
            with self.subTest(key=key, value=value), \
                 self.assertRaisesRegex(identity.IdentityError, "does not fit this checkout"):
                native_record.check({**record, key: value}, self.engine, self.head)
            with self.subTest(missing=key), self.assertRaises(identity.IdentityError):
                native_record.check({k: v for k, v in record.items() if k != key}, self.engine, self.head)

    def test_the_native_archive_has_the_ordinary_layout_and_its_record(self):
        # The record is made by the copy's own driver, whose pin is part of its digest.
        with patch.object(native_record, "ROOT", self.checkout):
            record = build_record(self.engine, self.head)
        record["toolchain"]["source"]["commit"] = self.pinned
        manifest = self.engine.with_suffix(".json")
        command = [self.checkout / "packaging/package-release.sh", "--bin", self.engine, "--sdk-version", "1.24.2-481"]
        env = {**os.environ, "RATTLE_HOME": str(self.home)}

        def package(out):
            return subprocess.run([*command, "--out", self.root / out], env=env, capture_output=True, text=True, timeout=120)

        done = package("none")
        self.assertEqual(done.returncode, 1)
        self.assertIn("the native build is not packed", done.stderr)
        self.assertFalse((self.root / "none" / f"{NAME}.tar.gz").exists())
        manifest.write_text(json.dumps(record))
        for out in ("one", "two"):
            done = package(out)
            self.assertEqual(done.returncode, 0, done.stderr)
        one, two = ((self.root / out / f"{NAME}.tar.gz") for out in ("one", "two"))
        self.assertEqual(one.read_bytes(), two.read_bytes())
        files = self.contents(one)
        self.assertEqual(files["BUILD-RECORD.json"], manifest.read_bytes())
        self.assertEqual(files["third_party/openrattle/NOTICE"], b"NOTICE of the pin\n")
        info, install = files["BUILD-INFO.txt"].decode(), files["INSTALL.md"].decode()
        self.assertRegex(info, r"(?m)^builder +native: Built with OpenRattle .* unproved\.$")
        self.assertRegex(info, r"(?m)^processor +x86-64-v3 ")
        self.assertRegex(info, r"(?m)^link +UNPROVED: ")
        self.assertIn(self.pinned, info)
        self.assertIn("q4-direct-single", info)
        self.assertNotIn(str(self.root), info)
        self.assertFalse(ORDINARY_ONLY & {line.split()[0] for line in info.splitlines() if line})
        for text in (install, (self.root / "one/RELEASE_NOTES.md").read_text()):
            self.assertRegex(text, r"\*\*x86-64-v3\*\* processor")
            self.assertIn("unproved", text)
        # The same script and layout: only these files are added to those of the ordinary archive.
        self.engine.write_text(self.engine.read_text().replace(", OpenRattle, unproved link", ""))
        command += ["--builder", "cargo"]
        self.assertEqual(package("ordinary").returncode, 0)
        ordinary = self.contents(self.root / "ordinary" / f"{NAME}-cargo.tar.gz")
        # One release carries both, under one text.
        self.assertEqual(*((self.root / out / "RELEASE_NOTES.md").read_text() for out in ("one", "ordinary")))
        self.assertEqual({name for name in files if name not in ordinary},
                         {"BUILD-RECORD.json"} | {f"third_party/openrattle/{name}" for name in (
                             "LICENSE", "NOTICE", "NOTICE.repository", "library/third_party/one/LICENSE-MIT",
                             "third_party/two/COPYING")})
        self.assertLessEqual(set(ordinary), set(files))


if __name__ == "__main__":
    unittest.main()
