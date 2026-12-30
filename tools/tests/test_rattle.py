"""Offline unit tests for tools/rattle toolchain guards, wrappers, and proof/link verification.

Runs without an OpenRattle installation (including in hosted CI) by constructing
minimal synthetic checkouts, real tiny ELF files via system cc, and structured
Bazel BEP events in temporary directories.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RATTLE_TOOLS = REPO_ROOT / "tools" / "rattle"
# Git tells a hook, and what it starts, which repository to use. The tests make repositories of their own.
for name in subprocess.check_output(["git", "rev-parse", "--local-env-vars"], text=True).split():
    os.environ.pop(name, None)
sys.path.insert(0, str(RATTLE_TOOLS))

import identity  # noqa: E402
import theorem as theorem_mod  # noqa: E402


def load_verify_module():
    loader = importlib.machinery.SourceFileLoader("rattle_verify", str(RATTLE_TOOLS / "verify"))
    spec = importlib.util.spec_from_loader("rattle_verify", loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


verify_mod = load_verify_module()

FAKE_STD_CRATES = ("core", "os", "access", "heap", "global", "alloc", "std")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_fake_checkout(
    base: Path,
    *,
    dir_name: str = "checkout",
    is_openrattle: bool = True,
    with_stdlib: bool = True,
    stale_stdlib: bool = False,
    dirty_tracked: bool = False,
    compiler_targets: tuple[str, ...] = ("x86_64-linux", "x86_64-windows"),
    stdlib_pin_override: str | None = None,
    extra_compiler_script: str = "",
) -> dict[str, object]:
    """Create a minimal git checkout matching (or violating) OpenRattle identity checks."""
    repo = base / dir_name
    rattle_dir = repo / "rattle"
    (rattle_dir / "build").mkdir(parents=True)

    (rattle_dir / "MODULE.bazel").write_text('module(name = "rattle")\n', encoding="utf-8")
    if is_openrattle:
        (repo / "NOTICE").write_text(
            "Open Rattle\nMaintained at https://github.com/openrattleorg/rattle\n",
            encoding="utf-8",
        )
        (repo / "FORK-CHANGES.yaml").write_text("changes: []\n", encoding="utf-8")
        (rattle_dir / "README.md").write_text(
            "# Rattle\n\n*Open Rattle community fork.*\n",
            encoding="utf-8",
        )
    else:
        (repo / "NOTICE").write_text("Upstream Rattle\n", encoding="utf-8")
        (rattle_dir / "README.md").write_text("# Rattle\nUpstream preview.\n", encoding="utf-8")

    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test User",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test User",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True, env=git_env)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, env=git_env)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True, env=git_env)
    commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, env=git_env
    ).strip()

    if dirty_tracked:
        (rattle_dir / "MODULE.bazel").write_text(
            'module(name = "rattle")\n# local edit\n', encoding="utf-8"
        )

    compiler = rattle_dir / "build" / "rattle"
    target_lines = "\n".join(compiler_targets)
    compiler.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--print" ] && [ "$2" = "target-list" ]; then\n'
        "  cat <<'EOF'\n"
        f"{target_lines}\n"
        "EOF\n"
        "  exit 0\n"
        "fi\n"
        f"{extra_compiler_script}\n"
        "exit 0\n",
        encoding="utf-8",
    )
    compiler.chmod(compiler.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    compiler_sha = hashlib.sha256(compiler.read_bytes()).hexdigest()

    compiler_mtime = 1_700_000_100
    os.utime(compiler, (compiler_mtime, compiler_mtime))

    agg = hashlib.sha256()
    if with_stdlib:
        lib_dir = rattle_dir / "bazel-bin" / "library"
        lib_mtime = compiler_mtime - 60 if stale_stdlib else compiler_mtime + 60
        for crate in FAKE_STD_CRATES:
            cdir = lib_dir / crate
            cdir.mkdir(parents=True)
            for ext in identity.STD_EXTENSIONS:
                art = cdir / f"{crate}.{ext}"
                content = f"{crate}.{ext}:fake-artifact\n".encode("utf-8")
                art.write_bytes(content)
                os.utime(art, (lib_mtime, lib_mtime))
                digest = sha256_bytes(content)
                agg.update(f"{digest}  {crate}/{crate}.{ext}\n".encode("utf-8"))
    stdlib_sha = agg.hexdigest() if with_stdlib else "0" * 64

    pin_file = base / "openrattle.pin"
    pin_stdlib = stdlib_pin_override if stdlib_pin_override is not None else stdlib_sha
    pin_file.write_text(
        textwrap.dedent(
            f"""\
            fork_repo=https://github.com/openrattleorg/rattle
            source_commit={commit}
            compiler_sha256={compiler_sha}
            compiler_stamp={PROOF_STAMP}
            stdlib_sha256={pin_stdlib}
            std_crates={",".join(FAKE_STD_CRATES)}
            default_processor=x86-64-v3
            """
        ),
        encoding="utf-8",
    )

    return {
        "repo": repo,
        "rattle_home": rattle_dir,
        "compiler": compiler,
        "commit": commit,
        "compiler_sha": compiler_sha,
        "stdlib_sha": stdlib_sha,
        "pin_file": pin_file,
    }


PROOF_STAMP = "6748f09237550c7e"
PROOF_LOGIC = b"std 00aa Lib.antt\nnative 11bb Lib.antt\n"

# A file that the pinned compiler wrote for `tools/rattle/asm_fixture/src/lib.rt`
# (`asm_probe_lib.rti`, after its header and logic list): a payload and the eight bytes that end it.
AUTHENTIC_PAYLOAD_AND_CHECKSUM = bytes.fromhex(
    "0d61736d5f70726f62655f6c6962010000018a89113481c9aeb80c73756d5f626961735f75333201018bbc90a3313ae2"
    "5a000001fb1cc1886c6d87e10000010d61736d5f70726f62655f6c696200000000000800000000000000000000000000"
    "000000000000000000000000000000000000000000000000080000000000000000000000000000000000000000000000"
    "000000000000000000000000000008000000000000000000000000000000000000000000000000000000000000000000"
    "00010d61736d5f70726f62655f6c6962018bbc90a3313ae25a1b61736d5f70726f62655f6c69623a3a73756d5f626961"
    "735f75333200000201020200000000050000000300000300000000000000000000000000000003000001000000000300"
    "000000010000000000010000080000008bbc90a3313ae25a080000000000000001000000010000000008000000000000"
    "0000000000100000000000000000000000000000000000000000000000001c39120d9940fd65"
)
# The same from `asm_probe_lib.rtc`, which is shorter than one block of the checksum.
AUTHENTIC_SHORT_PAYLOAD_AND_CHECKSUM = bytes.fromhex(
    "0000000008000000000000000000000000000000000000000800000000000000000000000000000000000000"
    "877f4ab7ad26dd3b"
)


# The link versions of every proof file that the pinned compiler wrote: none, and their checksum.
AUTHENTIC_NO_LINK_VERSIONS = bytes.fromhex("000000f8fb9540c651931e")

# The parsers, told to expect the stamp of the files that the helpers below make.
parse_theorem = functools.partial(verify_mod.parse_theorem, expected_stamp=PROOF_STAMP)
parse_checked_library_proof = functools.partial(
    theorem_mod.parse_checked_library_proof, expected_stamp=PROOF_STAMP
)
validate_proof_envelope = functools.partial(
    theorem_mod.validate_proof_envelope, expected_stamp=PROOF_STAMP
)


def make_interface(body: bytes, table: bytes = b"none 0 probe Rattle probe contracts\n\0") -> bytes:
    """An interface as the pinned compiler lays it out: checksum, table length, table, body, hash."""
    checksum = hashlib.sha256(table + body).hexdigest()[:16].encode("ascii")
    return (
        checksum
        + f"{len(table):016x}".encode("ascii")
        + table
        + body
        + theorem_mod.interface_hash(table, body)
    )


def make_proof_file(
    layers: bytes,
    interface: bytes,
    *,
    stamp: str = PROOF_STAMP,
    logic: bytes = PROOF_LOGIC,
    versions: bytes = AUTHENTIC_NO_LINK_VERSIONS,
) -> bytes:
    """A file of kind `proof`: header, versions, logic list, checked payload, interface, footer."""
    payload = layers + bytes([16]) + interface[:16]
    return (
        f"rattle {stamp} proof\n".encode("ascii")
        + struct.pack("<Q", len(versions))
        + versions
        + logic
        + b"\0"
        + payload
        + theorem_mod.head_checksum(payload)
        + interface
        + struct.pack("<Q", len(interface))
    )


def json_line(value: dict) -> bytes:
    return json.dumps(value, separators=(",", ":")).encode("utf-8") + b"\n"


def make_library_artifact(
    crate: str,
    count: int,
    *,
    kind: str,
    axiom: bool = False,
    sealed: bool = True,
    salt: bytes = b"",
    body_extra: bytes = b"",
    stamp: str = PROOF_STAMP,
    logic: bytes = PROOF_LOGIC,
    versions: bytes = AUTHENTIC_NO_LINK_VERSIONS,
    link_wrote: str | None = None,
    typing_read: str | None = None,
    extra_records: tuple[dict, ...] = (),
) -> bytes:
    """A `.theorem` (kind `theorem`) or `.typing` (kind `typing`) of a library with `count` claims."""
    prefix = f"Rattle-{crate}-crate-link"
    body = b"--@ module " + prefix.encode() + b"\n--@ holes []\n--@ axioms []\n"
    if sealed:
        body += json_line(
            {"axiom": False, "kernel": {"sealed": prefix + ".theorem"}, "kind": "def", "name": "theorem"}
        )
    for i in range(count):
        body += json_line(
            {"axiom": axiom, "kernel": {"def": prefix + f"-claims.m{i}"}, "kind": "def", "name": f"fn_{i}"}
        )
    interface = make_interface(body + salt + body_extra)
    wrote = interface[-32:].hex()
    records = [
        {
            "checked": [prefix, prefix + "-claims"],
            "lines": {},
            "read": [],
            "root": f"Rattle.{crate}.crate.link",
            "wrote": wrote if link_wrote is None else link_wrote,
        },
        *extra_records,
    ]
    if kind == "typing":
        records.append(
            {
                "checked": [f"Rattle-{crate}-crate-typing"],
                "lines": {},
                "read": [wrote if typing_read is None else typing_read],
                "root": f"Rattle.{crate}.crate.typing",
                "wrote": "5a" * 32,
            }
        )
    layers = b"\x02\x00opaque encoded layers\xff\x00" + b"".join(json_line(r) for r in records)
    return make_proof_file(layers, interface, stamp=stamp, logic=logic, versions=versions)


def write_bep(path: Path, events: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(ev) for ev in events) + "\n", encoding="utf-8")


class OpenRattleIdentityTests(unittest.TestCase):
    def test_pin_file_identifies_source_compiler_and_standard_library(self) -> None:
        pin = identity.load_pin()
        self.assertEqual(pin["source_commit"], "3d22193931f0e99a0a9a245365735cbd0e3807e6")
        self.assertEqual(
            pin["compiler_sha256"],
            "56431b9348f10d2917dfc0c80005c7b9ef1e30dbfaa1401a9e655662d837ad07",
        )
        self.assertEqual(pin["compiler_stamp"], PROOF_STAMP)
        self.assertEqual(pin["stdlib_sha256"], "fb672be57440f920e3402428d3b071bf1eba957669a773c091933094309678cf")

    def test_rejects_unset_rattle_home_even_with_rattle_on_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_bin = Path(tmp) / "bin"
            fake_bin.mkdir()
            fake_rattle = fake_bin / "rattle"
            fake_rattle.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_rattle.chmod(0o755)

            env = {k: v for k, v in os.environ.items() if not k.startswith("RATTLE_")}
            env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"

            with self.assertRaises(identity.IdentityError) as ctx:
                identity.inspect_toolchain(mode="build", env=env)
            self.assertIn("RATTLE_HOME is not set", str(ctx.exception))
            self.assertIn("no fallback to PATH", str(ctx.exception))

            for wrapper in ("cargo", "prove"):
                res = subprocess.run(
                    [str(RATTLE_TOOLS / wrapper), "check"] if wrapper == "cargo" else [str(RATTLE_TOOLS / wrapper)],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(res.returncode, 0)
                self.assertIn("RATTLE_HOME is not set", res.stderr)

    def test_accepts_valid_pinned_openrattle_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            info = make_fake_checkout(Path(tmp))
            report, local_paths = identity.inspect_toolchain(
                mode="build",
                rattle_home_raw=str(info["rattle_home"]),
                env={"PATH": os.environ.get("PATH", "")},
                pin_path=info["pin_file"],  # type: ignore[arg-type]
            )
            self.assertTrue(report["fork"]["verified_openrattle_markers"])
            self.assertFalse(report["fork"]["implicit_path_fallback"])
            self.assertEqual(report["source"]["commit"], info["commit"])
            self.assertEqual(report["compiler"]["sha256"], info["compiler_sha"])
            self.assertEqual(report["stdlib"]["stdlib_sha256"], info["stdlib_sha"])
            self.assertNotIn("local_paths_private", report)
            self.assertEqual(local_paths["RATTLE_STDLIB_SHA256"], info["stdlib_sha"])
            self.assertEqual(local_paths["RATTLE_COMPILER_STAMP"], PROOF_STAMP)
            self.assertEqual(report["compiler"]["header_stamp"], PROOF_STAMP)
            self.assertFalse(report["compiler"]["header_stamp_override_used"])

    def test_compiler_stamp_is_pinned_and_a_candidate_names_its_own(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            info = make_fake_checkout(Path(tmp))
            pin_file: Path = info["pin_file"]  # type: ignore[assignment]

            def inspect(**extra_env: str):
                return identity.inspect_toolchain(
                    mode="build",
                    rattle_home_raw=str(info["rattle_home"]),
                    env={"PATH": os.environ.get("PATH", ""), **extra_env},
                    pin_path=pin_file,
                )

            report, local_paths = inspect(GAUDIUM_OPENRATTLE_COMPILER_STAMP="0123456789ABCDEF")
            self.assertEqual(local_paths["RATTLE_COMPILER_STAMP"], "0123456789abcdef")
            self.assertTrue(report["compiler"]["header_stamp_override_used"])
            for bad, message in (
                ("", "is set but empty"),
                ("0123", "invalid 16-hex compiler stamp"),
                (f"{PROOF_STAMP},0123456789abcdef", "takes exactly one compiler stamp"),
            ):
                with self.assertRaises(identity.IdentityError) as ctx:
                    inspect(GAUDIUM_OPENRATTLE_COMPILER_STAMP=bad)
                self.assertIn(message, str(ctx.exception))

            pinned = pin_file.read_text(encoding="utf-8")
            pin_file.write_text(pinned.replace(f"compiler_stamp={PROOF_STAMP}\n", ""), encoding="utf-8")
            with self.assertRaises(identity.IdentityError) as missing_ctx:
                inspect()
            self.assertIn("missing compiler_stamp", str(missing_ctx.exception))
            pin_file.write_text(pinned.replace(PROOF_STAMP, PROOF_STAMP[:-1]), encoding="utf-8")
            with self.assertRaises(identity.IdentityError) as short_ctx:
                inspect()
            self.assertIn("invalid pinned compiler_stamp", str(short_ctx.exception))

    def test_rejects_non_openrattle_upstream_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            info = make_fake_checkout(Path(tmp), is_openrattle=False)
            with self.assertRaises(identity.IdentityError) as ctx:
                identity.inspect_toolchain(
                    mode="build",
                    rattle_home_raw=str(info["rattle_home"]),
                    env={"PATH": os.environ.get("PATH", "")},
                    pin_path=info["pin_file"],  # type: ignore[arg-type]
                )
            self.assertIn("OpenRattle", str(ctx.exception))

    def test_rejects_wrong_commit_legacy_commit_and_accepts_explicit_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            info = make_fake_checkout(Path(tmp))
            bad_pin = Path(tmp) / "other.pin"
            bad_pin.write_text(
                info["pin_file"].read_text(encoding="utf-8").replace(  # type: ignore[union-attr]
                    str(info["commit"]), "a" * 40
                ),
                encoding="utf-8",
            )
            with self.assertRaises(identity.IdentityError) as ctx:
                identity.inspect_toolchain(
                    mode="prove",
                    rattle_home_raw=str(info["rattle_home"]),
                    env={"PATH": os.environ.get("PATH", "")},
                    pin_path=bad_pin,
                )
            self.assertIn("source commit mismatch", str(ctx.exception))

            report, _ = identity.inspect_toolchain(
                mode="prove",
                rattle_home_raw=str(info["rattle_home"]),
                env={
                    "PATH": os.environ.get("PATH", ""),
                    "GAUDIUM_OPENRATTLE_COMMIT": str(info["commit"]),
                },
                pin_path=bad_pin,
            )
            self.assertTrue(report["source"]["override_used"])

            with self.assertRaises(identity.IdentityError) as legacy_ctx:
                identity.inspect_toolchain(
                    mode="prove",
                    rattle_home_raw=str(info["rattle_home"]),
                    env={
                        "PATH": os.environ.get("PATH", ""),
                        "GAUDIUM_OPENRATTLE_COMMIT": "3237c1496" + "0" * 31,
                    },
                    pin_path=bad_pin,
                )
            self.assertIn("legacy non-OpenRattle", str(legacy_ctx.exception))

    def test_rejects_wrong_compiler_sha256_and_accepts_explicit_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            info = make_fake_checkout(Path(tmp))
            bad_pin = Path(tmp) / "other.pin"
            bad_pin.write_text(
                info["pin_file"].read_text(encoding="utf-8").replace(  # type: ignore[union-attr]
                    str(info["compiler_sha"]), "b" * 64
                ),
                encoding="utf-8",
            )
            with self.assertRaises(identity.IdentityError) as ctx:
                identity.inspect_toolchain(
                    mode="build",
                    rattle_home_raw=str(info["rattle_home"]),
                    env={"PATH": os.environ.get("PATH", "")},
                    pin_path=bad_pin,
                )
            self.assertIn("compiler SHA-256 mismatch", str(ctx.exception))

            report, _ = identity.inspect_toolchain(
                mode="build",
                rattle_home_raw=str(info["rattle_home"]),
                env={
                    "PATH": os.environ.get("PATH", ""),
                    "GAUDIUM_OPENRATTLE_COMPILER_SHA256": str(info["compiler_sha"]),
                },
                pin_path=bad_pin,
            )
            self.assertTrue(report["compiler"]["override_used"])

    def test_rejects_dirty_worktree_unless_acknowledged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            info = make_fake_checkout(Path(tmp), dirty_tracked=True)
            with self.assertRaises(identity.IdentityError) as ctx:
                identity.inspect_toolchain(
                    mode="prove",
                    rattle_home_raw=str(info["rattle_home"]),
                    env={"PATH": os.environ.get("PATH", "")},
                    pin_path=info["pin_file"],  # type: ignore[arg-type]
                )
            self.assertIn("modified tracked files", str(ctx.exception))

            report, _ = identity.inspect_toolchain(
                mode="prove",
                rattle_home_raw=str(info["rattle_home"]),
                env={
                    "PATH": os.environ.get("PATH", ""),
                    "GAUDIUM_OPENRATTLE_ALLOW_DIRTY": "1",
                },
                pin_path=info["pin_file"],  # type: ignore[arg-type]
            )
            self.assertTrue(report["source"]["git_dirty"])

    def test_rejects_stale_missing_pending_and_swapped_fresh_stdlib(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            stale = make_fake_checkout(t / "s", stale_stdlib=True)
            with self.assertRaises(identity.IdentityError) as ctx:
                identity.inspect_toolchain(
                    mode="build",
                    rattle_home_raw=str(stale["rattle_home"]),
                    env={"PATH": os.environ.get("PATH", "")},
                    pin_path=stale["pin_file"],  # type: ignore[arg-type]
                )
            self.assertIn("stale OpenRattle standard library", str(ctx.exception))

            missing = make_fake_checkout(t / "m", with_stdlib=False)
            with self.assertRaises(identity.IdentityError) as ctx2:
                identity.inspect_toolchain(
                    mode="build",
                    rattle_home_raw=str(missing["rattle_home"]),
                    env={"PATH": os.environ.get("PATH", "")},
                    pin_path=missing["pin_file"],  # type: ignore[arg-type]
                )
            self.assertIn("missing built OpenRattle standard library", str(ctx2.exception))

            # Swapped stdlib with NEWER timestamps must fail closed on digest mismatch!
            swapped = make_fake_checkout(t / "swap", with_stdlib=True)
            std_rto = Path(str(swapped["rattle_home"])) / "bazel-bin" / "library" / "std" / "std.rto"
            std_rto.write_bytes(b"different-package-std-rto\n")
            os.utime(std_rto, (1_700_009_999, 1_700_009_999))
            with self.assertRaises(identity.IdentityError) as swap_ctx:
                identity.inspect_toolchain(
                    mode="build",
                    rattle_home_raw=str(swapped["rattle_home"]),
                    env={"PATH": os.environ.get("PATH", "")},
                    pin_path=swapped["pin_file"],  # type: ignore[arg-type]
                )
            self.assertIn("standard library SHA-256 mismatch", str(swap_ctx.exception))

            # Pending stdlib fails closed in build mode, passes prove mode, accepts explicit override.
            pending = make_fake_checkout(t / "pend", with_stdlib=True, stdlib_pin_override="pending")
            with self.assertRaises(identity.IdentityError) as pend_ctx:
                identity.inspect_toolchain(
                    mode="build",
                    rattle_home_raw=str(pending["rattle_home"]),
                    env={"PATH": os.environ.get("PATH", "")},
                    pin_path=pending["pin_file"],  # type: ignore[arg-type]
                )
            self.assertIn("is 'pending'", str(pend_ctx.exception))
            self.assertIn(str(pending["stdlib_sha"]), str(pend_ctx.exception))

            ok_prove, _ = identity.inspect_toolchain(
                mode="prove",
                rattle_home_raw=str(pending["rattle_home"]),
                env={"PATH": os.environ.get("PATH", "")},
                pin_path=pending["pin_file"],  # type: ignore[arg-type]
            )
            self.assertEqual(ok_prove["stdlib"]["pinned_stdlib_sha256"], "pending")

            ok_override, _ = identity.inspect_toolchain(
                mode="build",
                rattle_home_raw=str(pending["rattle_home"]),
                env={
                    "PATH": os.environ.get("PATH", ""),
                    "GAUDIUM_OPENRATTLE_STDLIB_SHA256": str(pending["stdlib_sha"]),
                },
                pin_path=pending["pin_file"],  # type: ignore[arg-type]
            )
            self.assertTrue(ok_override["stdlib"]["override_used"])


class JoinCcAndCargoTests(unittest.TestCase):
    def test_production_readelf_paths_with_spaces_response_file_and_corrupt_elf(self) -> None:
        if not shutil.which("cc") or not shutil.which("readelf"):
            self.skipTest("requires cc and readelf")

        with tempfile.TemporaryDirectory(prefix="rattle join test ") as tmp:
            t = Path(tmp)
            # Spaces in ALL three roots: compiler/objects dir, out_dir, and target binary dir.
            rattle_root = t / "open rattle home"
            out_dir = t / "cargo out dir"
            bin_dir = t / "bin target dir"
            for d in (rattle_root, out_dir, bin_dir):
                d.mkdir(parents=True)

            obj1 = rattle_root / "core lib.rto"
            obj2 = out_dir / "gaudium rt.rto"
            obj1.write_bytes(b"core-rto-bytes")
            obj2.write_bytes(b"gaudium-rto-bytes")
            manifest = out_dir / "objects.manifest"
            manifest.write_text(f"{obj1}\n{obj2}\n", encoding="utf-8")

            link_args_log = out_dir / "link_argv.json"
            fake_rattle = rattle_root / "fake rattle"
            fake_rattle.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, shutil, sys\n"
                "from pathlib import Path\n"
                f"Path({str(link_args_log)!r}).write_text(json.dumps(sys.argv[1:]))\n"
                'if os.environ.get("FAIL_JOIN") == "1":\n'
                '    sys.stderr.write("simulated join error\\n")\n'
                "    sys.exit(9)\n"
                'img = sys.argv[sys.argv.index("--image") + 1]\n'
                'dst = sys.argv[sys.argv.index("--output") + 1]\n'
                "shutil.copyfile(img, dst)\n"
                'with open(dst, "ab") as fh: fh.write(b"\\nJOINED_MARKER")\n',
                encoding="utf-8",
            )
            fake_rattle.chmod(0o755)

            # Real C sources: one defines a real `.rattle.imports` ELF section, one does not.
            src_with_imports = t / "with_imports.c"
            src_with_imports.write_text(
                '__attribute__((section(".rattle.imports"), used)) static const char imp[8] = "rattle";\n'
                "int main(void) { return imp[0] == 0; }\n",
                encoding="utf-8",
            )
            src_plain = t / "plain.c"
            src_plain.write_text("int main(void) { return 0; }\n", encoding="utf-8")

            env = {
                **os.environ,
                "RATTLE_COMPILER": str(fake_rattle),
                "RATTLE_OBJECTS_FILE": str(manifest),
                "GAUDIUM_RATTLE_OUT": str(out_dir),
                "RATTLE_TABLE_SPACE": "8388608",
                "RATTLE_SOURCE_COMMIT": "3d22193931f0e99a0a9a245365735cbd0e3807e6",
                "RATTLE_STDLIB_SHA256": "c" * 64,
            }

            # 1. Real ELF WITH `.rattle.imports`, linked via non-first @response_file and spaces in path!
            prog_joined = bin_dir / "my joined app"
            resp = t / "link args.rsp"
            resp.write_text(f'"{src_with_imports}" "-o" "{prog_joined}"\n', encoding="utf-8")
            res = subprocess.run(
                [str(RATTLE_TOOLS / "join-cc"), "-O0", f"@{resp}"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue(prog_joined.is_file())
            self.assertTrue(Path(f"{prog_joined}.unjoined").is_file())
            # Verify exact unsplit object arguments were passed to the compiler!
            argv_seen = json.loads(link_args_log.read_text(encoding="utf-8"))
            self.assertIn(str(obj1), argv_seen)
            self.assertIn(str(obj2), argv_seen)
            self.assertIn("8388608", argv_seen)
            # Verify per-executable provenance JSON matches the exact joined binary digest!
            prov_path = Path(f"{prog_joined}.rattle-link.json")
            self.assertTrue(prov_path.is_file())
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            self.assertEqual(prov["output_sha256"], verify_mod.sha256_file(prog_joined))
            self.assertEqual(prov["table_space_bytes"], 8388608)
            self.assertEqual(prov["link_mode"], "rattle link --unproved --image")

            # 1b. `--again` reuses the host image only while it, the program and the link record
            # of the previous join agree.
            unjoined_path = Path(f"{prog_joined}.unjoined")

            def again(table_space: str) -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    [str(RATTLE_TOOLS / "join-cc"), "--again", str(prog_joined)],
                    env={**env, "RATTLE_TABLE_SPACE": table_space},
                    capture_output=True,
                    text=True,
                    check=False,
                )

            res_again = again("16777216")
            self.assertEqual(res_again.returncode, 0, res_again.stderr)
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            self.assertEqual(prov["table_space_bytes"], 16777216)
            self.assertEqual(prov["output_sha256"], verify_mod.sha256_file(prog_joined))
            self.assertEqual(prov["unjoined_sha256"], verify_mod.sha256_file(unjoined_path))

            good = {path: path.read_bytes() for path in (unjoined_path, prog_joined, prov_path)}

            def refused(message: str) -> None:
                before = {path: path.read_bytes() if path.exists() else None for path in good}
                res = again("8388608")
                self.assertEqual(res.returncode, 3, res.stderr)
                self.assertIn("not re-joining, link the program again", res.stderr)
                self.assertIn(message, res.stderr)
                after = {path: path.read_bytes() if path.exists() else None for path in good}
                self.assertEqual(after, before, "a refused re-join must change nothing")
                for path, content in good.items():
                    path.write_bytes(content)

            # Review repro: a host image changed after its join. Joining it again with another
            # table size would write a record that vouches for the changed bytes.
            unjoined_path.write_bytes(good[unjoined_path].replace(b"rattle", b"Rattle"))
            self.assertNotEqual(unjoined_path.read_bytes(), good[unjoined_path])
            refused(f"host image {unjoined_path} has sha256")
            prog_joined.write_bytes(good[prog_joined] + b"x")
            refused(f"joined program {prog_joined} has sha256")
            prov_path.unlink()
            refused(f"link record {prov_path} is missing")
            prov_path.write_text("[]", encoding="utf-8")
            refused("is not a JSON object")
            prov_path.write_text("{", encoding="utf-8")
            refused("is unreadable")
            prov_path.write_text(
                json.dumps({**prov, "link_mode": "rattle verdict"}), encoding="utf-8"
            )
            refused("is not from a mixed-host join")
            unjoined_path.unlink()
            refused(f"host image {unjoined_path} is missing")
            self.assertEqual(again("8388608").returncode, 0)
            self.assertEqual(
                json.loads(prov_path.read_text(encoding="utf-8"))["table_space_bytes"], 8388608
            )

            # 2. Real ELF WITHOUT `.rattle.imports` passes through untouched.
            prog_plain = bin_dir / "plain app"
            res_plain = subprocess.run(
                [str(RATTLE_TOOLS / "join-cc"), str(src_plain), "-o", str(prog_plain)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_plain.returncode, 0, res_plain.stderr)
            self.assertTrue(prog_plain.is_file())
            self.assertFalse(Path(f"{prog_plain}.unjoined").exists())
            self.assertFalse(Path(f"{prog_plain}.rattle-link.json").exists())

            # 3. Corrupt ELF (`\x7fELF` + garbage) -> readelf fails -> join-cc MUST fail closed!
            fake_corrupt_cc = t / "corrupt_cc.py"
            fake_corrupt_cc.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "from pathlib import Path\n"
                'out = sys.argv[sys.argv.index("-o") + 1]\n'
                'Path(out).write_bytes(b"\\x7fELFnot-a-valid-elf")\n',
                encoding="utf-8",
            )
            fake_corrupt_cc.chmod(0o755)
            corrupt_out = bin_dir / "corrupt_elf"
            res_corrupt = subprocess.run(
                [str(RATTLE_TOOLS / "join-cc"), "-o", str(corrupt_out)],
                env={**env, "RATTLE_CC": str(fake_corrupt_cc)},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res_corrupt.returncode, 0)
            self.assertIn("readelf failed", res_corrupt.stderr)

            # 4. Simulated link failure leaves NO unjoined executable at target path.
            prog_fail = bin_dir / "fail app"
            res_fail = subprocess.run(
                [str(RATTLE_TOOLS / "join-cc"), str(src_with_imports), "-o", str(prog_fail)],
                env={**env, "FAIL_JOIN": "1"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res_fail.returncode, 0)
            self.assertFalse(prog_fail.exists())

    def test_cargo_wrapper_cache_digest_table_space_and_stale_image_relink(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rattle cargo test ") as tmp:
            t = Path(tmp)
            compile_log = t / "compile_calls.log"
            compiler_body = textwrap.dedent(
                f"""\
                step="$1"; shift
                out=""
                while [ $# -gt 0 ]; do
                  if [ "$1" = "--output" ]; then out="$2"; shift 2; continue; fi
                  shift
                done
                if [ "$step" = "bodies" ] || [ "$step" = "object" ] || [ "$step" = "imports" ]; then
                  echo "$step:$out" >> "{compile_log}"
                  printf '%s:%s\\n' "$step" "stable-content" > "$out"
                elif [ "$step" = "link" ]; then
                  echo "link:$out" >> "{compile_log}"
                  printf 'rejoined:%s\\n' "${{RATTLE_TABLE_SPACE:-default}}" > "$out"
                fi
                """
            )
            info = make_fake_checkout(
                t, dir_name="open rattle repo", extra_compiler_script=compiler_body
            )
            fake_cargo = t / "fake_cargo.sh"
            fake_cargo.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_cargo.chmod(0o755)

            target_dir = t / "target with spaces"
            base_env = {
                **os.environ,
                "RATTLE_HOME": str(info["rattle_home"]),
                "GAUDIUM_OPENRATTLE_COMMIT": str(info["commit"]),
                "GAUDIUM_OPENRATTLE_COMPILER_SHA256": str(info["compiler_sha"]),
                "GAUDIUM_OPENRATTLE_STDLIB_SHA256": str(info["stdlib_sha"]),
                "CARGO_TARGET_DIR": str(target_dir),
                "RATTLE_CARGO": str(fake_cargo),
            }

            # Run 1: cold build compiles gaudium_rt.
            r1 = subprocess.run(
                [str(RATTLE_TOOLS / "cargo"), "check"],
                env=base_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)
            out_rattle = target_dir / "rattle"
            self.assertTrue((out_rattle / "state.json").is_file())
            self.assertEqual(compile_log.read_text().count("object:"), 1)

            # Run 2: warm cache hit does NOT recompile.
            r2 = subprocess.run(
                [str(RATTLE_TOOLS / "cargo"), "check"],
                env=base_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertEqual(compile_log.read_text().count("object:"), 1)

            # Run 3: corrupt cached gaudium_rt.rto -> digest check MUST trigger rebuild!
            (out_rattle / "gaudium_rt.rto").write_bytes(b"corrupted-object-bytes")
            r3 = subprocess.run(
                [str(RATTLE_TOOLS / "cargo"), "check"],
                env=base_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r3.returncode, 0, r3.stderr)
            self.assertEqual(compile_log.read_text().count("object:"), 2)

            # Run 4: seed recorded binaries, then change RATTLE_TABLE_SPACE -> must invalidate the
            # cache and re-join the one whose host image still matches the record of its join.
            # The others must be REMOVED with their siblings, so that cargo links them again:
            # one without `.unjoined`, one without a link record, and (review repro) one whose
            # `.unjoined` changed after its join, which a re-join would have given a new record.
            def seed(name: str, *, unjoined: bytes | None, record: bool) -> Path:
                binary = t / name
                binary.write_bytes(f"old-joined:{name}".encode())
                if unjoined is not None:
                    Path(f"{binary}.unjoined").write_bytes(unjoined)
                if record:
                    Path(f"{binary}.rattle-link.json").write_text(
                        json.dumps(
                            {
                                "link_mode": "rattle link --unproved --image",
                                "output_sha256": verify_mod.sha256_file(binary),
                                "unjoined_sha256": sha256_bytes(b"host prints zero"),
                            }
                        ),
                        encoding="utf-8",
                    )
                return binary

            bin_ok = seed("bin ok", unjoined=b"host prints zero", record=True)
            stale = [
                seed("bin missing unjoined", unjoined=None, record=True),
                seed("bin missing record", unjoined=b"host prints zero", record=False),
                seed("bin changed unjoined", unjoined=b"host prints Zero", record=True),
            ]
            (out_rattle / "programs").write_text(
                "".join(f"{binary}\n" for binary in (bin_ok, *stale)), encoding="utf-8"
            )
            imports_o = out_rattle / "imports.o"
            os.utime(imports_o, (1_600_000_000, 1_600_000_000))

            r4 = subprocess.run(
                [str(RATTLE_TOOLS / "cargo"), "check"],
                env={**base_env, "RATTLE_TABLE_SPACE": "16777216"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r4.returncode, 0, r4.stderr)
            self.assertEqual(compile_log.read_text().count("object:"), 3)
            self.assertEqual(bin_ok.read_bytes(), b"rejoined:16777216\n")
            self.assertEqual(Path(f"{bin_ok}.unjoined").read_bytes(), b"host prints zero")
            for binary in stale:
                for path in (binary, Path(f"{binary}.unjoined"), Path(f"{binary}.rattle-link.json")):
                    self.assertFalse(path.exists(), path)
            for binary in stale:
                self.assertIn(f"removing stale binary to force relink: {binary}", r4.stderr)
            self.assertIn(f"host image {stale[0]}.unjoined is missing", r4.stderr)
            self.assertIn(f"link record {stale[1]}.rattle-link.json is missing", r4.stderr)
            self.assertIn(f"host image {stale[2]}.unjoined has sha256", r4.stderr)
            self.assertEqual((out_rattle / "programs").read_text(encoding="utf-8"), f"{bin_ok}\n")
            # Cargo's build script watches imports.o: a new time makes it link the removed ones.
            self.assertGreater(imports_o.stat().st_mtime, 1_600_000_000)

            ident = json.loads((out_rattle / "build-identity.json").read_text(encoding="utf-8"))
            self.assertEqual(ident["library_build"]["table_space_bytes"], 16777216)
            ok_prov = json.loads(Path(f"{bin_ok}.rattle-link.json").read_text(encoding="utf-8"))
            self.assertEqual(ok_prov["table_space_bytes"], 16777216)
            self.assertEqual(ok_prov["output_sha256"], verify_mod.sha256_file(bin_ok))


class ProveWrapperTests(unittest.TestCase):
    def test_prove_help_explains_partial_results_and_preserves_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "previous.json"
            report.write_text("existing report", encoding="utf-8")
            result = subprocess.run(
                [str(RATTLE_TOOLS / "prove"), "--mode", "program", "--help"],
                env={**os.environ, "RATTLE_PROVE_REPORT": str(report)},
                capture_output=True, text=True, check=True,
            )
            self.assertIn("partial result", result.stdout)
            self.assertIn('status "passed"', result.stdout)
            self.assertIn("verified_proof_kind", result.stdout)
            self.assertIn("unproved mixed-host binary", result.stdout)
            self.assertNotIn("set -uo pipefail", result.stdout)
            self.assertEqual(report.read_text(encoding="utf-8"), "existing report")

    @unittest.skipUnless(Path("/dev/full").exists(), "requires /dev/full")
    def test_prove_help_propagates_output_errors(self) -> None:
        with Path("/dev/full").open("wb") as sink:
            result = subprocess.run(
                [str(RATTLE_TOOLS / "prove"), "--help"],
                stdout=sink, stderr=subprocess.PIPE, text=True,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(result.stderr)

    def _run_prove_with_bep(
        self,
        base: Path,
        bep_events: list[dict],
        *,
        stdout_lines: list[str] | None = None,
        bazel_rc: int = 0,
        extra_env: dict[str, str] | None = None,
        extra_args: list[str] | None = None,
        argv_log: Path | None = None,
        log_args: tuple[str, ...] = (),
        after_output: str = "",
    ) -> tuple[subprocess.CompletedProcess[str], Path]:
        info = make_fake_checkout(base / "tc", with_stdlib=False)
        bep_src = base / "bep_template.json"
        write_bep(bep_src, bep_events)

        fake_bazel = base / "fake_bazel.py"
        out_text = "\n".join(stdout_lines or [])
        argv_dump = (
            f"Path({str(argv_log)!r}).write_text(json.dumps(sys.argv[1:]), encoding='utf-8')\n"
            if argv_log is not None
            else ""
        )
        fake_bazel.write_text(
            "#!/usr/bin/env python3\n"
            "import json, shutil, sys\n"
            "from pathlib import Path\n"
            "Path(__file__).with_suffix('.args').write_text('\\n'.join(sys.argv[1:]))\n"
            f"{argv_dump}"
            "for a in sys.argv[1:]:\n"
            '    if a.startswith("--build_event_json_file="):\n'
            f'        shutil.copyfile({str(bep_src)!r}, a.split("=", 1)[1])\n'
            f"print({out_text!r}, flush=True)\n"
            f"{after_output}\n"
            f"sys.exit({bazel_rc})\n",
            encoding="utf-8",
        )
        fake_bazel.chmod(0o755)

        proofs_dir = base / "proofs"
        report_file = base / "report.json"
        env = {
            **os.environ,
            "RATTLE_HOME": str(info["rattle_home"]),
            "GAUDIUM_OPENRATTLE_COMMIT": str(info["commit"]),
            "GAUDIUM_OPENRATTLE_COMPILER_SHA256": str(info["compiler_sha"]),
            "RATTLE_PROOFS": str(proofs_dir),
            "BAZEL": str(fake_bazel),
            "RATTLE_PROVE_REPORT": str(report_file),
            "JOBS": "2",
            **(extra_env or {}),
        }
        proc = subprocess.run(
            [str(RATTLE_TOOLS / "prove"), *(extra_args or []), *log_args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc, report_file

    def _write_logic_hashes(self, bin_root: Path, logic: bytes = PROOF_LOGIC) -> Path:
        path = bin_root / "external" / "rattle+" / "bazel" / "logic.hashes"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(logic)
        return path

    def _write_proved_program_fixture(
        self,
        bin_root: Path,
        *,
        pkg: str = "",
        target_name: str = "direct_planner.program",
        crate: str = "direct_planner",
        claims: int = 80,
        stamp: str = PROOF_STAMP,
        logic: bytes = PROOF_LOGIC,
        axiom: bool = False,
        sealed: bool = True,
        body_extra: bytes = b"",
    ) -> dict[str, Path]:
        pkg_dir = bin_root / pkg if pkg else bin_root
        pkg_dir.mkdir(parents=True, exist_ok=True)
        binary = pkg_dir / target_name
        verdict = pkg_dir / f"{target_name}.verdict"
        theorem = pkg_dir / f"{target_name}.theorem"
        payload = f"\x7fELF-proved-{target_name}".encode("utf-8")
        binary.write_bytes(payload)
        verdict.write_bytes(payload)
        theorem.write_bytes(
            make_library_artifact(
                crate,
                claims,
                kind="theorem",
                axiom=axiom,
                sealed=sealed,
                body_extra=body_extra,
                stamp=stamp,
                logic=logic,
            )
        )
        logic_file = self._write_logic_hashes(bin_root, logic)
        return {
            "binary": binary,
            "verdict": verdict,
            "theorem": theorem,
            "logic_hashes": logic_file,
        }

    def _bep_file(self, path: Path, *, include_digest: bool = True, include_length: bool = True) -> dict[str, str]:
        entry: dict[str, str] = {"name": path.name, "uri": path.as_uri()}
        if include_digest:
            entry["digest"] = verify_mod.sha256_file(path)
        if include_length:
            entry["length"] = str(path.stat().st_size)
        return entry

    def _bep_cmdline_event(
        self, compiler_label: str | None = "@rattle//:bootstrapped", extra_args: tuple[str, ...] = ()
    ) -> dict:
        args = ["build", "--override_module=rattle=/path/to/rattle"]
        if compiler_label is not None:
            args.append(f"--@rattle//bazel:rattle={compiler_label}")
        args.extend(extra_args)
        return {"id": {"unstructuredCommandLine": {}}, "unstructuredCommandLine": {"args": args}}

    def _write_proved_test_fixture(
        self,
        base: Path,
        *,
        pkg: str = "",
        target_name: str = "direct_planner_test",
        crate: str = "direct_planner",
        passed_tests: tuple[str, ...] = (
            "direct_planner::a::test_one",
            "direct_planner::b::test_two",
            "direct_planner::c::test_three",
        ),
        ignored_tests: tuple[str, ...] = (),
        with_io_tests: bool = False,
        stamp: str = PROOF_STAMP,
        logic: bytes = PROOF_LOGIC,
        test_log_override: str | None = None,
        cached_locally: bool = False,
        cached_remotely: bool = False,
        overall_status: str = "PASSED",
        result_status: str = "PASSED",
        test_log_digest: str | None = None,
        compiler_label: str | None = "@rattle//:bootstrapped",
        bind_all_artifacts: bool = True,
        include_script_digest: bool = True,
    ) -> tuple[dict[str, Path], list[dict], list[str]]:
        bin_root = base / "bazel-out" / "k8-fastbuild" / "bin"
        pkg_dir = bin_root / pkg if pkg else bin_root
        pkg_dir.mkdir(parents=True, exist_ok=True)
        target_label = f"//{pkg}:{target_name}"
        ident = target_name.replace(".", "_")
        prefix = f"{pkg}/" if pkg else ""

        harness_name = f"{ident}_harness"
        io_harness_name = f"{ident}_io_harness"
        test_list_name = f"{crate}.tests.test-list"
        linked_theorem_name = f"{crate}.tests.linked-theorem"

        harness = pkg_dir / harness_name
        harness_verdict = pkg_dir / f"{harness_name}.verdict"
        harness_theorem = pkg_dir / f"{harness_name}.theorem"
        harness_bytes = f"\x7fELF-harness-{harness_name}".encode("utf-8")
        harness.write_bytes(harness_bytes)
        harness_verdict.write_bytes(harness_bytes)
        harness_theorem.write_bytes(
            make_library_artifact(harness_name, 1, kind="theorem", stamp=stamp, logic=logic)
        )

        io_harness = pkg_dir / io_harness_name
        io_verdict = pkg_dir / f"{io_harness_name}.verdict"
        io_theorem = pkg_dir / f"{io_harness_name}.theorem"
        if with_io_tests:
            io_bytes = f"\x7fELF-io-harness-{io_harness_name}".encode("utf-8")
            io_harness.write_bytes(io_bytes)
            io_verdict.write_bytes(io_bytes)
            io_theorem.write_bytes(
                make_library_artifact(io_harness_name, 1, kind="theorem", stamp=stamp, logic=logic)
            )
        else:
            io_harness.write_bytes(b"")
            io_verdict.write_bytes(b"")
            io_theorem.write_bytes(b"")

        test_list = pkg_dir / test_list_name
        list_lines = [f"{i + 1:016x} {name}" for i, name in enumerate(passed_tests)]
        list_lines.extend(
            f"{i + 100:016x} {name} ignored" for i, name in enumerate(ignored_tests)
        )
        test_list.write_text("\n".join(list_lines) + "\n", encoding="utf-8")

        linked_theorem = pkg_dir / linked_theorem_name
        linked_theorem.write_bytes(
            make_library_artifact(crate, 144, kind="theorem", stamp=stamp, logic=logic)
        )

        script = pkg_dir / f"{target_name}.sh"
        script.write_text(
            "#!/bin/sh\n"
            f"exec ../rattle+/bazel/run_tests.sh {prefix}{harness_name} "
            f'{prefix}{io_harness_name} {prefix}{test_list_name} "$@"\n',
            encoding="utf-8",
        )
        script.chmod(0o755)
        manifest = pkg_dir / f"{target_name}.sh.runfiles_manifest"
        manifest.write_text(
            "\n".join(
                [
                    f"_main/{prefix}{test_list_name} {test_list}",
                    f"_main/{prefix}{target_name}.sh {script}",
                    f"_main/{prefix}{harness_name} {harness}",
                    f"_main/{prefix}{io_harness_name} {io_harness}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        logic_file = self._write_logic_hashes(bin_root, logic)

        testlogs_dir = base / "bazel-out" / "k8-fastbuild" / "testlogs" / (
            Path(pkg) / target_name if pkg else Path(target_name)
        )
        testlogs_dir.mkdir(parents=True, exist_ok=True)
        test_log = testlogs_dir / "test.log"
        if test_log_override is not None:
            test_log.write_text(test_log_override, encoding="utf-8")
            body_lines = test_log_override.splitlines()
        else:
            body_lines = [
                *[f"ok      {name}" for name in passed_tests],
                *[f"ignored {name}" for name in ignored_tests],
                f"{len(passed_tests)} passed, 0 failed",
            ]
            log_lines = [
                'exec ${PAGER:-/usr/bin/less} "$0" || exit 1',
                f"Executing tests from {target_label}",
                "-----------------------------------------------------------------------------",
                *body_lines,
            ]
            test_log.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

        stdout_lines = [
            f"INFO: From Testing {target_label}:",
            f"==================== Test output for {target_label}:",
            *body_lines,
            "=" * 80,
        ]
        test_log_output: dict[str, str] = {"name": "test.log", "uri": test_log.as_uri()}
        if test_log_digest is not None:
            test_log_output["digest"] = test_log_digest
        events = [
            self._bep_cmdline_event(
                compiler_label=compiler_label,
                extra_args=("--nocache_test_results", "--test_output=all"),
            ),
            {
                "id": {"optionsParsed": {}},
                "optionsParsed": {"cmdLine": ["--cache_test_results=0", "--test_output=all"]},
            },
            {
                "id": {"targetConfigured": {"label": target_label}},
                "configured": {"targetKind": "_crate_test rule"},
            },
            {
                "id": {"targetCompleted": {"label": target_label}},
                "completed": {
                    "success": True,
                    "importantOutput": [
                        self._bep_file(
                            script,
                            include_digest=include_script_digest,
                            include_length=include_script_digest,
                        )
                    ],
                },
            },
            *(
                [
                    {
                        "id": {"namedSet": {"id": "all_test_artifacts"}},
                        "namedSetOfFiles": {
                            "files": [
                                self._bep_file(test_list),
                                self._bep_file(harness),
                                self._bep_file(harness_verdict),
                                self._bep_file(harness_theorem),
                                self._bep_file(io_harness),
                                *(
                                    [self._bep_file(io_verdict), self._bep_file(io_theorem)]
                                    if with_io_tests
                                    else []
                                ),
                                self._bep_file(linked_theorem),
                                self._bep_file(logic_file),
                            ]
                        },
                    }
                ]
                if bind_all_artifacts
                else []
            ),
            {
                "id": {"testResult": {"label": target_label, "run": 1, "shard": 1, "attempt": 1}},
                "testResult": {
                    "status": result_status,
                    "cachedLocally": cached_locally,
                    "executionInfo": {"cachedRemotely": cached_remotely},
                    "testActionOutput": [test_log_output],
                },
            },
            {
                "id": {"testSummary": {"label": target_label}},
                "testSummary": {
                    "overallStatus": overall_status,
                    "totalRunCount": 1,
                    "runCount": 1,
                    "attemptCount": 1,
                    "passed": [{"uri": test_log.as_uri()}] if overall_status == "PASSED" else [],
                    "failed": [] if overall_status == "PASSED" else [{"uri": test_log.as_uri()}],
                },
            },
        ]
        paths = {
            "bin_root": bin_root,
            "script": script,
            "manifest": manifest,
            "harness": harness,
            "harness_verdict": harness_verdict,
            "harness_theorem": harness_theorem,
            "io_harness": io_harness,
            "io_verdict": io_verdict,
            "io_theorem": io_theorem,
            "test_list": test_list,
            "linked_theorem": linked_theorem,
            "logic_hashes": logic_file,
            "test_log": test_log,
        }
        return paths, events, stdout_lines

    def test_overlapping_proofs_keep_their_own_goals_and_clean_up_events(self) -> None:
        # Run the clean checkout after the first Bazel has logged its open goal
        # but before the first verifier reads it. A shared log would pass both.
        for explicit in (False, True):
            with self.subTest(explicit=explicit), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                first, second = base / "first", base / "second"
                first.mkdir()
                second.mkdir()
                out = base / "bin"
                out.mkdir()
                typing, _ = self._write_bound_pair(out, "gaudium_rt", 1)
                events = [
                    self._bep_cmdline_event(),
                    {
                        "id": {"targetCompleted": {"label": "//:gaudium_rt"}},
                        "completed": {"success": True, "importantOutput": [self._bep_file(typing)]},
                    },
                ]
                destination = base / "shared logs" / "result.log"
                args = (str(destination),) if explicit else ()
                clean_report = base / "clean.json"
                clean_stdout = base / "clean.stdout"
                overlap = textwrap.dedent(f"""\
                    import os, subprocess
                    if Path.cwd() == Path({str(first)!r}):
                        print("  goal first only", flush=True)
                        os.environ["RATTLE_PROVE_DIR"] = {str(second)!r}
                        os.environ["RATTLE_PROVE_REPORT"] = {str(clean_report)!r}
                        child = subprocess.run(
                            {[str(RATTLE_TOOLS / "prove"), *args]!r},
                            capture_output=True, text=True, check=True, timeout=20,
                        )
                        Path({str(clean_stdout)!r}).write_text(child.stdout)
                    else:
                        print("clean second checkout")
                """)
                proc, report = self._run_prove_with_bep(
                    base, events, log_args=args, after_output=overlap,
                    extra_env={"RATTLE_PROVE_DIR": str(first)},
                )
                self.assertEqual(proc.returncode, 1, proc.stderr)
                self.assertEqual(json.loads(report.read_text())["open_goals"], 1)
                self.assertEqual(json.loads(clean_report.read_text())["status"], "passed")
                root = base / "proofs"
                logs = list((root / "logs").glob("*.log"))
                self.assertEqual(len(logs), 2)
                for log in logs:
                    if "goal first only" in log.read_text():
                        self.assertIn(str(log), proc.stdout)
                        if explicit:
                            self.assertEqual(destination.read_bytes(), log.read_bytes())
                    else:
                        self.assertIn(str(log), clean_stdout.read_text())
                        self.assertIn("clean second checkout", log.read_text())
                self.assertFalse((root / "last.log").exists())
                self.assertEqual(list((root / "tmp").glob("prove-bep.*")), [])

    def test_proof_cache_shared_across_workspaces_still_requires_build_events(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "proof root"
            repo_cache = base / "repository cache"
            rc = RATTLE_TOOLS / "proof-cache.bazelrc"
            settings = rc.read_text().splitlines()
            self.assertIn("build --experimental_disk_cache_gc_max_size=12G", settings)
            self.assertIn("build --remote_download_outputs=all", settings)
            self.assertIn("build --build_event_publish_all_actions", settings)

            def check_args(workspace: Path, bazel_cmd: str = "build") -> None:
                args = (workspace / "fake_bazel.args").read_text().splitlines()
                self.assertIn(f"--bazelrc={rc}", args[:args.index(bazel_cmd)])
                self.assertIn(f"--disk_cache={root / 'proof-actions'}", args)
                self.assertIn(f"--repository_cache={repo_cache}", args)
                if bazel_cmd == "test":
                    self.assertIn("--nocache_test_results", args)

            for name in ("first", "second"):
                workspace = base / name
                workspace.mkdir()
                proc, report = self._run_prove_with_bep(
                    workspace,
                    [],
                    stdout_lines=["INFO: 62 disk cache hit"],
                    extra_env={
                        "RATTLE_PROVE_DIR": str(workspace),
                        "RATTLE_PROOFS": os.path.relpath(root),
                        "RATTLE_REPO_CACHE": str(repo_cache),
                    },
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("BEP did not record successful completion", proc.stderr)
                self.assertEqual(json.loads(report.read_text())["status"], "failed")
                check_args(workspace, "build")

            # Verify shared action cache also applies to program (build) and test (test + --nocache_test_results).
            for mode_name, bazel_cmd in (("program", "build"), ("test", "test")):
                workspace = base / f"cache_{mode_name}"
                workspace.mkdir()
                proc, _ = self._run_prove_with_bep(
                    workspace,
                    [],
                    extra_args=["--mode", mode_name],
                    extra_env={
                        "RATTLE_PROVE_DIR": str(workspace),
                        "RATTLE_PROOFS": os.path.relpath(root),
                        "RATTLE_REPO_CACHE": str(repo_cache),
                    },
                )
                self.assertNotEqual(proc.returncode, 0)
                check_args(workspace, bazel_cmd)

            fixture = base / "first"
            (fixture / "fake_bazel.args").unlink()
            _, _, bep = verify_mod.run_bazel_build(
                bazel_bin=str(fixture / "fake_bazel.py"),
                workspace_dir=fixture,
                output_user_root=root,
                rattle_home=fixture / "tc" / "checkout" / "rattle",
                target="//:asm_probe_lib",
                jobs=1,
                mem_mb=16000,
                repo_cache=repo_cache,
            )
            check_args(fixture, "build")
            self.assertFalse(bep["target_success"])

    def _write_bound_pair(
        self,
        directory: Path,
        crate: str,
        count: int,
        *,
        axiom: bool = False,
        body_extra: bytes = b"",
    ) -> tuple[Path, Path]:
        typing_f = directory / f"{crate}.typing"
        theorem_f = directory / f"{crate}.theorem"
        for path, kind in ((theorem_f, "theorem"), (typing_f, "typing")):
            path.write_bytes(
                make_library_artifact(crate, count, kind=kind, axiom=axiom, body_extra=body_extra)
            )
        return typing_f, theorem_f

    def test_head_checksum_matches_files_that_the_pinned_compiler_wrote(self) -> None:
        for vector in (
            AUTHENTIC_PAYLOAD_AND_CHECKSUM,
            AUTHENTIC_SHORT_PAYLOAD_AND_CHECKSUM,
            AUTHENTIC_NO_LINK_VERSIONS,
        ):
            self.assertEqual(theorem_mod.head_checksum(vector[:-8]), vector[-8:])
            damaged = bytearray(vector[:-8])
            damaged[len(damaged) // 2] ^= 1
            self.assertNotEqual(theorem_mod.head_checksum(bytes(damaged)), vector[-8:])
        # The length is part of the sum, so zero padding can't be added or dropped.
        self.assertNotEqual(theorem_mod.head_checksum(b""), theorem_mod.head_checksum(b"\0"))
        self.assertNotEqual(theorem_mod.head_checksum(b"\0" * 32), theorem_mod.head_checksum(b"\0" * 33))

    def test_sealed_library_envelope_truncation_and_typing_binding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            typing_f, theorem = self._write_bound_pair(t, "probe", 0)
            report = parse_theorem(theorem, "probe")
            self.assertTrue(report["sealed_link_theorem"])
            self.assertTrue(report["envelope_complete"])
            self.assertTrue(report["head_checksum_valid"])
            self.assertTrue(report["interface_hash_valid"])
            self.assertEqual(report["proved_claims"], 0)
            self.assertFalse(parse_theorem(theorem, "dependency")["sealed_link_theorem"])

            bound = parse_checked_library_proof(theorem, typing_f, "probe")
            self.assertTrue(bound["typing_bound_to_theorem"])
            self.assertTrue(bound["typing_module_checked"])
            self.assertTrue(bound["theorem_and_typing_distinct"])

            # Truncating 1,000 bytes (or even 1 byte) from theorem MUST fail closed!
            full_bytes = theorem.read_bytes()
            for drop in (1000, 1):
                trunc = t / f"trunc_{drop}.theorem"
                trunc.write_bytes(full_bytes[:-drop])
                with self.assertRaises(ValueError):
                    parse_theorem(trunc, "probe")

            # Unbound typing (different interface tail, missing typing module, or dummy text) MUST fail!
            dummy_typing = t / "dummy.typing"
            dummy_typing.write_text("checked\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                parse_checked_library_proof(theorem, dummy_typing, "probe")

            other_tail_typing = t / "other_tail.typing"
            other_tail_typing.write_bytes(
                make_library_artifact("probe", 0, kind="typing", salt=b"another interface")
            )
            with self.assertRaises(ValueError) as tail_ctx:
                parse_checked_library_proof(theorem, other_tail_typing, "probe")
            self.assertIn("interface tail mismatch", str(tail_ctx.exception))

            # Theorem itself passed as typing (lacks Rattle-probe-crate-typing) MUST fail!
            with self.assertRaises(ValueError) as mod_ctx:
                parse_checked_library_proof(theorem, theorem, "probe")
            self.assertIn("Rattle-probe-crate-typing", str(mod_ctx.exception))

            # A missing link record or an unsealed theorem still fails sealed_link_theorem.
            theorem.write_bytes(make_library_artifact("probe", 0, kind="theorem", sealed=False))
            self.assertFalse(parse_theorem(theorem, "probe")["sealed_link_theorem"])
            theorem.write_bytes(
                make_proof_file(b"no records", make_interface(b"--@ holes []\n"))
            )
            self.assertFalse(parse_theorem(theorem, "probe")["sealed_link_theorem"])

            # The pinned compiler splits a large library's claims into pieces.
            split_body = b"".join(
                json_line({"axiom": False, "kernel": kernel, "kind": "def", "name": name})
                for name, kernel in (
                    ("theorem", {"sealed": "Rattle-probe-crate-link.theorem"}),
                    ("fn_0", {"def": "Rattle-probe-crate-link-claims-'.piece'0_0_0_1.start-0176744fec745275"}),
                    ("fn_other", {"def": "Rattle-probe_extra-crate-link-claims.m0"}),
                )
            )
            split_interface = make_interface(split_body)
            theorem.write_bytes(
                make_proof_file(
                    json_line(
                        {
                            "checked": ["Rattle-probe-crate-link", "Rattle-probe-crate-link-claims"],
                            "read": [],
                            "wrote": split_interface[-32:].hex(),
                        }
                    ),
                    split_interface,
                )
            )
            report = parse_theorem(theorem, "probe")
            self.assertEqual((report["proved_claims"], report["other_crate_claims"]), (1, 1))

            # Axioms and holes inside valid envelope are detected.
            theorem.write_bytes(
                make_library_artifact(
                    "probe", 1, kind="theorem", axiom=True, body_extra=b"\n--@ holes [open]\n"
                )
            )
            report = parse_theorem(theorem, "probe")
            self.assertEqual((report["axioms_count"], report["hole_lists"]), (1, 1))
            self.assertEqual(report["proved_claims"], 0)

    def test_damage_anywhere_in_a_proof_file_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            good = make_library_artifact("probe", 3, kind="theorem", salt=b"s" * 5000)
            path = t / "probe.theorem"
            path.write_bytes(good)
            env = validate_proof_envelope(good, "probe.theorem")
            self.assertEqual(parse_theorem(path, "probe")["proved_claims"], 3)

            head_len, size = env["head_len"], len(good)
            payload_at = good.index(b"opaque encoded layers")
            versions_at = len(f"rattle {PROOF_STAMP} proof\n") + 8
            self.assertEqual(
                good[versions_at : versions_at + len(AUTHENTIC_NO_LINK_VERSIONS)], AUTHENTIC_NO_LINK_VERSIONS
            )
            places = {
                # Review repro: the first character of the stamp, changed to another hex digit.
                "compiler stamp": (7, "is not the accepted compiler's"),
                # Review repro: the link versions and their own checksum (byte 45 of a real file).
                "link versions": (versions_at, "link version checksum mismatch"),
                "stored version checksum": (45, "link version checksum mismatch"),
                "length of the link versions": (versions_at - 8, "link version checksum mismatch"),
                # A byte of the payload that the old check never read: only the 8-byte sum covers it.
                "payload": (payload_at, "head checksum mismatch"),
                "link record": (good.index(b'"checked"'), "head checksum mismatch"),
                "stored head checksum": (head_len - 1, "head checksum mismatch"),
                "logic list": (good.index(b"native 11bb"), None),
                "interface table": (head_len + 40, "interface hash mismatch"),
                "interface body": (head_len + 2000, "interface hash mismatch"),
                "interface claim": (good.index(b"-claims.m1", head_len), "interface hash mismatch"),
                "interface hash": (size - 9, "interface hash mismatch"),
                # A wrong length moves the boundary, so the head no longer ends with its sum.
                "footer": (size - 8, "mismatch"),
            }
            for name, (at, message) in places.items():
                damaged = bytearray(good)
                damaged[at] ^= 0x01
                path.write_bytes(bytes(damaged))
                if message is None:
                    # The logic list is compared between the two artifacts, not summed.
                    self.assertNotEqual(
                        parse_theorem(path, "probe")["logic_sha256"], env["logic_sha256"]
                    )
                    continue
                with self.assertRaises(ValueError, msg=name) as ctx:
                    parse_theorem(path, "probe")
                self.assertIn(message, str(ctx.exception), name)

            # A payload with its tie to the interface intact, but with zeros for its checksum,
            # is what the previous check accepted.
            unsummed = bytearray(good)
            unsummed[head_len - 8 : head_len] = bytes(8)
            path.write_bytes(bytes(unsummed))
            with self.assertRaises(ValueError) as zero_ctx:
                parse_theorem(path, "probe")
            self.assertIn("head checksum mismatch", str(zero_ctx.exception))

            # Link versions that are too short to hold a checksum, or reach past the head.
            for versions in (b"", b"\0\0\0"):
                path.write_bytes(make_library_artifact("probe", 3, kind="theorem", versions=versions))
                with self.assertRaises(ValueError, msg=versions) as short_ctx:
                    parse_theorem(path, "probe")
                self.assertIn("link versions do not fit the head", str(short_ctx.exception))
            beyond = bytearray(good)
            struct.pack_into("<Q", beyond, versions_at - 8, len(good))
            path.write_bytes(bytes(beyond))
            with self.assertRaises(ValueError) as beyond_ctx:
                parse_theorem(path, "probe")
            self.assertIn("link versions do not fit the head", str(beyond_ctx.exception))
            # Other versions with a right checksum are intact, and no concern of a proof.
            other_versions = b"\x01\x00\x02"
            path.write_bytes(
                make_library_artifact(
                    "probe",
                    3,
                    kind="theorem",
                    versions=other_versions + theorem_mod.head_checksum(other_versions),
                )
            )
            self.assertEqual(parse_theorem(path, "probe")["proved_claims"], 3)

            # The stamp of another compiler is refused, whatever the file holds.
            path.write_bytes(good)
            with self.assertRaises(ValueError) as stamp_ctx:
                verify_mod.parse_theorem(path, "probe", expected_stamp="0123456789abcdef")
            self.assertIn(
                f"compiler stamp {PROOF_STAMP} is not the accepted compiler's 0123456789abcdef",
                str(stamp_ctx.exception),
            )

            # An interface from another file, spliced under a head that doesn't name it.
            other = make_library_artifact("probe", 3, kind="theorem", salt=b"t" * 5000)
            other_env = validate_proof_envelope(other, "other")
            path.write_bytes(good[:head_len] + other[other_env["head_len"] :])
            with self.assertRaises(ValueError) as splice_ctx:
                parse_theorem(path, "probe")
            self.assertIn("head-to-tail checksum mismatch", str(splice_ctx.exception))

    def test_theorem_and_typing_cannot_stand_in_for_each_other(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            typing_f, theorem_f = self._write_bound_pair(t, "probe", 740)
            check = parse_checked_library_proof
            self.assertEqual(check(theorem_f, typing_f, "probe")["proved_claims"], 740)

            # The real `.typing` given for both files carries every claim, and was accepted before.
            with self.assertRaises(ValueError) as both_ctx:
                check(typing_f, typing_f, "probe")
            self.assertIn("is a typing artifact", str(both_ctx.exception))
            self.assertIn("not an untyped link theorem", str(both_ctx.exception))
            with self.assertRaises(ValueError):
                check(typing_f, theorem_f, "probe")
            with self.assertRaises(ValueError) as thm_ctx:
                check(theorem_f, theorem_f, "probe")
            self.assertIn("does not record checked typing module", str(thm_ctx.exception))
            with self.assertRaises(ValueError):
                parse_theorem(typing_f, "probe")
            with self.assertRaises(ValueError):
                parse_theorem(theorem_f, "probe", kind="typing")
            self.assertTrue(parse_theorem(typing_f, "probe", kind="typing")["typing_module_checked"])

            # A typing artifact of another crate is still no theorem.
            foreign = t / "foreign.theorem"
            foreign.write_bytes(make_library_artifact("core", 5, kind="typing"))
            with self.assertRaises(ValueError) as foreign_ctx:
                parse_theorem(foreign, "probe")
            self.assertIn("Rattle-core-crate-typing", str(foreign_ctx.exception))

            other = t / "other.typing"
            cases = {
                "link record names another interface": (
                    dict(link_wrote="00" * 32),
                    "wrote interface",
                ),
                "typing check read another interface": (
                    dict(typing_read="11" * 32),
                    "did not read the link interface",
                ),
                "made by another compiler": (
                    dict(stamp="0123456789abcdef"),
                    "is not the accepted compiler's",
                ),
                "made in another logic": (dict(logic=b"std 00aa Lib.antt\n"), "logic list mismatch"),
            }
            for name, (changes, message) in cases.items():
                other.write_bytes(make_library_artifact("probe", 740, kind="typing", **changes))
                with self.assertRaises(ValueError, msg=name) as ctx:
                    check(theorem_f, other, "probe")
                self.assertIn(message, str(ctx.exception), name)

            # An axiom that the logic list of both files accepts counts too.
            with_axiom = PROOF_LOGIC + b"axiom: Prim.Axiom.lem\n"
            for path_, kind in ((theorem_f, "theorem"), (typing_f, "typing")):
                path_.write_bytes(make_library_artifact("probe", 740, kind=kind, logic=with_axiom))
            accepted = check(theorem_f, typing_f, "probe")
            self.assertEqual(accepted["logic_axioms"], ["Prim.Axiom.lem"])
            self.assertEqual(accepted["axioms_count"], 1)
            self._write_bound_pair(t, "probe", 740)

            # A theorem with a record that the typing file doesn't repeat was not its input.
            extra = {"checked": ["Rattle-probe-descriptions"], "read": [], "root": "x", "wrote": "22" * 32}
            theorem_f.write_bytes(make_library_artifact("probe", 740, kind="theorem", extra_records=(extra,)))
            with self.assertRaises(ValueError) as rec_ctx:
                check(theorem_f, typing_f, "probe")
            self.assertIn("does not repeat the link records", str(rec_ctx.exception))

            # An axiom that only the typing step's own module declares still counts.
            self._write_bound_pair(t, "probe", 2)
            env = validate_proof_envelope(typing_f.read_bytes(), "probe.typing")
            layers = env["payload"][:-17] + b"\n--@ axioms [Prim.Axiom.lem]\n"
            typing_f.write_bytes(make_proof_file(layers, env["tail"]))
            self.assertEqual(check(theorem_f, typing_f, "probe")["axioms_count"], 1)
            # And a hole there leaves the typing check incomplete.
            typing_f.write_bytes(make_proof_file(layers + b"--@ holes [open]\n", env["tail"]))
            with self.assertRaises(ValueError) as hole_ctx:
                check(theorem_f, typing_f, "probe")
            self.assertIn("incomplete checked link theorem", str(hole_ctx.exception))

    def test_dependency_first_bep_validates_exact_target_not_core(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            core_dir = t / "bazel-out" / "k8-fastbuild" / "bin" / "external" / "rattle+" / "library" / "core"
            bin_dir = t / "bazel-out" / "k8-fastbuild" / "bin"
            core_dir.mkdir(parents=True)
            bin_dir.mkdir(parents=True, exist_ok=True)

            core_typing, _core_theorem = self._write_bound_pair(core_dir, "core", 575)
            gaudium_typing, gaudium_theorem = self._write_bound_pair(bin_dir, "gaudium_rt", 740)

            events = [
                {
                    "id": {"optionsParsed": {}},
                    "optionsParsed": {"cmdLine": ["--@rattle//bazel:rattle=@rattle//:bootstrapped"]},
                },
                {
                    "id": {"namedSet": {"id": "0"}},
                    "namedSetOfFiles": {
                        "files": [
                            self._bep_file(core_typing),
                            self._bep_file(gaudium_typing),
                        ]
                    },
                },
                {
                    "id": {"targetCompleted": {"label": "//:gaudium_rt"}},
                    "completed": {
                        "success": True,
                        "outputGroup": [{"name": "default", "fileSets": [{"id": "0"}]}],
                    },
                },
            ]
            proc, report_path = self._run_prove_with_bep(
                t, events, stdout_lines=[f"  {core_typing}", f"  {gaudium_typing}"]
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("0 open goals", proc.stdout)
            self.assertIn("claims=740", proc.stdout)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["theorem"]["proved_claims"], 740)
            self.assertTrue(report["theorem"]["typing_bound_to_theorem"])
            self.assertTrue(report["is_default_gaudium_rt_target"])
            self.assertEqual(report["typing_sha256"], verify_mod.sha256_file(gaudium_typing))
            self.assertEqual(report["theorem_sha256"], verify_mod.sha256_file(gaudium_theorem))
            self.assertIsNotNone(report["workspace_sources_sha256"])

    def test_rejects_missing_target_typing_when_only_dependency_typing_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            core_dir = t / "bazel-out" / "k8-fastbuild" / "bin" / "external" / "rattle+" / "library" / "core"
            bin_dir = t / "bazel-out" / "k8-fastbuild" / "bin"
            core_dir.mkdir(parents=True)
            bin_dir.mkdir(parents=True, exist_ok=True)
            core_typing, _ = self._write_bound_pair(core_dir, "core", 10)
            # Even if gaudium_rt.theorem exists, missing gaudium_rt.typing MUST fail!
            (bin_dir / "gaudium_rt.theorem").write_bytes(
                make_library_artifact("gaudium_rt", 10, kind="theorem")
            )

            events = [
                self._bep_cmdline_event(),
                {
                    "id": {"namedSet": {"id": "0"}},
                    "namedSetOfFiles": {"files": [{"uri": core_typing.as_uri()}]},
                },
                {
                    "id": {"targetCompleted": {"label": "//:gaudium_rt"}},
                    "completed": {
                        "success": True,
                        "outputGroup": [{"name": "default", "fileSets": [{"id": "0"}]}],
                    },
                },
            ]
            proc, report_path = self._run_prove_with_bep(t, events)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("no non-external gaudium_rt.typing", proc.stderr)
            self.assertEqual(json.loads(report_path.read_text())["status"], "failed")

    def test_rejects_wrong_crate_truncated_unbound_substitution_and_axioms(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            bin_dir = t / "bazel-out" / "k8-fastbuild" / "bin"
            bin_dir.mkdir(parents=True)
            typing_f = bin_dir / "gaudium_rt.typing"
            theorem_f = bin_dir / "gaudium_rt.theorem"
            events = [
                {
                    "id": {"optionsParsed": {}},
                    "optionsParsed": {"cmdLine": ["--@rattle//bazel:rattle=@rattle//:bootstrapped"]},
                },
                {
                    "id": {"targetCompleted": {"label": "//:gaudium_rt"}},
                    "completed": {
                        "success": True,
                        "importantOutput": [{"uri": typing_f.as_uri()}],
                    },
                },
            ]

            # 1. Wrong crate claims inside gaudium_rt.theorem + typing -> must fail closed!
            theorem_f.write_bytes(make_library_artifact("core", 50, kind="theorem"))
            typing_f.write_bytes(make_library_artifact("core", 50, kind="typing"))
            p_wrong_crate, _ = self._run_prove_with_bep(t / "wc", events)
            self.assertNotEqual(p_wrong_crate.returncode, 0)
            self.assertIn("Rattle-gaudium_rt-crate-typing", p_wrong_crate.stderr)

            # 2. Truncated gaudium_rt.theorem (-1000 bytes) -> must fail closed!
            self._write_bound_pair(bin_dir, "gaudium_rt", 5)
            full_thm = theorem_f.read_bytes()
            theorem_f.write_bytes(full_thm[:-1000])
            p_trunc, _ = self._run_prove_with_bep(t / "trunc", events)
            self.assertNotEqual(p_trunc.returncode, 0)
            self.assertIn("invalid or unbound proof artifacts", p_trunc.stderr)

            # 3. Unbound dummy typing ("checked\n") beside valid theorem -> must fail closed!
            theorem_f.write_bytes(full_thm)
            typing_f.write_text("checked\n", encoding="utf-8")
            p_unbound, _ = self._run_prove_with_bep(t / "unbound", events)
            self.assertNotEqual(p_unbound.returncode, 0)
            self.assertIn("invalid or unbound proof artifacts", p_unbound.stderr)

            # 4. Compiler substitution in BEP -> must fail closed!
            self._write_bound_pair(bin_dir, "gaudium_rt", 5)
            events_sub = [
                {
                    "id": {"optionsParsed": {}},
                    "optionsParsed": {"cmdLine": ["--@rattle//bazel:rattle=//evil:fake"]},
                },
                events[1],
            ]
            p_sub, _ = self._run_prove_with_bep(t / "sub", events_sub)
            self.assertNotEqual(p_sub.returncode, 0)
            self.assertIn("compiler label substituted", p_sub.stderr)

            # 5. Axioms present -> must fail closed!
            self._write_bound_pair(
                bin_dir, "gaudium_rt", 3, body_extra=b"\n--@ axioms [Prim.Axiom.lem]\n"
            )
            p_ax, _ = self._run_prove_with_bep(t / "ax", events)
            self.assertNotEqual(p_ax.returncode, 0)
            self.assertIn("unexpected axioms", p_ax.stderr)

            # 6. The typing file copied over the theorem carries all 740 claims -> must fail closed!
            self._write_bound_pair(bin_dir, "gaudium_rt", 740)
            shutil.copyfile(typing_f, theorem_f)
            p_same, same_report = self._run_prove_with_bep(t / "same", events)
            self.assertNotEqual(p_same.returncode, 0)
            self.assertIn("is a typing artifact", p_same.stderr)
            self.assertNotIn("claims=", p_same.stdout)
            self.assertIsNone(json.loads(same_report.read_text(encoding="utf-8"))["theorem"])

            # 7. One changed byte in the theorem's payload, under an intact header and tie -> fail closed!
            self._write_bound_pair(bin_dir, "gaudium_rt", 740)
            damaged = bytearray(theorem_f.read_bytes())
            damaged[damaged.index(b"opaque encoded layers")] ^= 0x01
            theorem_f.write_bytes(bytes(damaged))
            p_sum, _ = self._run_prove_with_bep(t / "sum", events)
            self.assertNotEqual(p_sum.returncode, 0)
            self.assertIn("head checksum mismatch", p_sum.stderr)
            self.assertNotIn("claims=", p_sum.stdout)

            # 8. Review repro: one bit of the link versions' checksum (byte 45) -> fail closed!
            self._write_bound_pair(bin_dir, "gaudium_rt", 740)
            damaged = bytearray(theorem_f.read_bytes())
            damaged[45] ^= 0x01
            theorem_f.write_bytes(bytes(damaged))
            p_versions, _ = self._run_prove_with_bep(t / "versions", events)
            self.assertNotEqual(p_versions.returncode, 0)
            self.assertIn("link version checksum mismatch", p_versions.stderr)
            self.assertNotIn("claims=", p_versions.stdout)

            # 9. Intact files with the stamp of another compiler -> fail closed, unless that
            # compiler is the one named as accepted.
            other_stamp = "7748f09237550c7e"
            for path, kind in ((theorem_f, "theorem"), (typing_f, "typing")):
                path.write_bytes(make_library_artifact("gaudium_rt", 740, kind=kind, stamp=other_stamp))
            p_stamp, _ = self._run_prove_with_bep(t / "stamp", events)
            self.assertNotEqual(p_stamp.returncode, 0)
            self.assertIn(
                f"compiler stamp {other_stamp} is not the accepted compiler's {PROOF_STAMP}",
                p_stamp.stderr,
            )
            self.assertNotIn("claims=", p_stamp.stdout)
            p_candidate, candidate_report = self._run_prove_with_bep(
                t / "candidate",
                [
                    events[0],
                    {
                        "id": {"targetCompleted": {"label": "//:gaudium_rt"}},
                        "completed": {
                            "success": True,
                            "importantOutput": [self._bep_file(typing_f)],
                        },
                    },
                ],
                extra_env={"GAUDIUM_OPENRATTLE_COMPILER_STAMP": other_stamp},
            )
            self.assertEqual(p_candidate.returncode, 0, p_candidate.stderr)
            self.assertIn("claims=740 axioms=0", p_candidate.stdout)
            self.assertEqual(
                json.loads(candidate_report.read_text(encoding="utf-8"))["compiler_stamp"], other_stamp
            )

    def test_standalone_theorem_is_bound_to_the_stamp_and_logic_of_the_checked_library(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            typing_f, theorem_f = self._write_bound_pair(t, "asm_probe_lib", 2)
            library = {
                "target": "//:asm_probe_lib",
                "logic_sha256": parse_checked_library_proof(theorem_f, typing_f, "asm_probe_lib")[
                    "logic_sha256"
                ],
            }
            standalone = t / "asm_probe_proved.theorem"

            def check(**changes):
                standalone.write_bytes(
                    make_library_artifact("asm_probe_proved", 6, kind="theorem", **changes)
                )
                return verify_mod.check_standalone_theorem(
                    standalone,
                    "asm_probe_proved",
                    "//:asm_probe_proved",
                    expected_stamp=PROOF_STAMP,
                    checked_library=library,
                )

            accepted = check()
            self.assertEqual(accepted["proved_claims"], 6)
            self.assertEqual(accepted["header_stamp"], PROOF_STAMP)
            self.assertEqual(accepted["logic_sha256"], library["logic_sha256"])

            damaged_versions = bytearray(AUTHENTIC_NO_LINK_VERSIONS)
            damaged_versions[-4] ^= 0x01
            cases = {
                # Review repro: byte 7 of the file, the first character of the stamp.
                "stamp": (dict(stamp="7" + PROOF_STAMP[1:]), "is not the accepted compiler's"),
                "link versions": (dict(versions=bytes(damaged_versions)), "link version checksum mismatch"),
                # No checksum of the file covers its logic list: the checked library's does.
                "library of the logic changed": (
                    dict(logic=PROOF_LOGIC.replace(b"11bb", b"11bc")),
                    "is not the one of the checked library //:asm_probe_lib",
                ),
                "library of the logic dropped": (
                    dict(logic=b"std 00aa Lib.antt\n"),
                    "is not the one of the checked library //:asm_probe_lib",
                ),
                "axiom accepted by the logic": (
                    dict(logic=PROOF_LOGIC + b"axiom: Prim.Axiom.lem\n"),
                    "unexpectedly contains axioms: ['Prim.Axiom.lem']",
                ),
                "axiom declared": (dict(axiom=True), "unexpectedly contains axioms"),
                "not sealed": (dict(sealed=False), "lacks a complete crate link theorem"),
            }
            for name, (changes, message) in cases.items():
                with self.assertRaises(RuntimeError, msg=name) as ctx:
                    check(**changes)
                self.assertIn(message, str(ctx.exception), name)
                self.assertIn("//:asm_probe_proved", str(ctx.exception), name)

            standalone.unlink()
            with self.assertRaises(RuntimeError) as missing_ctx:
                verify_mod.check_standalone_theorem(
                    standalone,
                    "asm_probe_proved",
                    "//:asm_probe_proved",
                    expected_stamp=PROOF_STAMP,
                    checked_library=library,
                )
            self.assertIn("missing non-empty .theorem", str(missing_ctx.exception))

    def test_prove_mode_separation_and_program_mode_verdict_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # Unsupported mode fails closed immediately with exit 2 before running Bazel.
            bad_mode, _ = self._run_prove_with_bep(t / "bad_mode", [], extra_args=["--mode", "bogus"])
            self.assertEqual(bad_mode.returncode, 2)
            self.assertIn("unsupported mode", bad_mode.stderr)
            bad_env, _ = self._run_prove_with_bep(
                t / "bad_env", [], extra_env={"RATTLE_PROVE_MODE": "bogus"}
            )
            self.assertEqual(bad_env.returncode, 2)
            self.assertIn("unsupported mode", bad_env.stderr)

            # Proved program with dotted target name (`//:direct_planner.program`, crate `direct_planner`).
            bin_root = t / "prog_ok" / "bazel-out" / "k8-fastbuild" / "bin"
            fx = self._write_proved_program_fixture(
                bin_root, target_name="direct_planner.program", crate="direct_planner", claims=91
            )
            target = "//:direct_planner.program"
            prog_events = [
                {
                    "id": {"optionsParsed": {}},
                    "optionsParsed": {"cmdLine": ["--@rattle//bazel:rattle=@rattle//:bootstrapped"]},
                },
                {
                    "id": {"targetConfigured": {"label": target}},
                    "configured": {"targetKind": "_binary rule"},
                },
                {
                    "id": {"namedSet": {"id": "prog_all"}},
                    "namedSetOfFiles": {
                        "files": [
                            self._bep_file(fx["binary"]),
                            self._bep_file(fx["theorem"]),
                            self._bep_file(fx["logic_hashes"]),
                        ]
                    },
                },
                {
                    "id": {"targetCompleted": {"label": target}},
                    "completed": {
                        "success": True,
                        "importantOutput": [self._bep_file(fx["binary"])],
                    },
                },
            ]
            argv_log = t / "prog_argv.json"
            proc, report_path = self._run_prove_with_bep(
                t / "run_ok",
                prog_events,
                extra_env={"RATTLE_PROVE_TARGET": target, "RATTLE_PROVE_MODE": "library"},
                extra_args=["--mode", "program"],
                argv_log=argv_log,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            bazel_argv = json.loads(argv_log.read_text(encoding="utf-8"))
            self.assertIn("build", bazel_argv)
            self.assertNotIn("test", bazel_argv)
            want_bin_sha = verify_mod.sha256_file(fx["binary"])
            want_thm_sha = verify_mod.sha256_file(fx["theorem"])
            want_logic_sha = verify_mod.sha256_file(fx["logic_hashes"])
            self.assertIn("proof_kind=proved_verdict_binary", proc.stdout)
            self.assertIn(f"binary_sha256={want_bin_sha}", proc.stdout)
            self.assertIn("claims=91 axioms=0", proc.stdout)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["mode"], "program")
            self.assertEqual(report["bazel_command"], "build")
            self.assertEqual(report["proof_kind"], "proved_verdict_binary")
            self.assertTrue(report["produces_executable"])
            self.assertFalse(report["certifies_unproved_mixed_host_binary"])
            self.assertFalse(report["is_default_gaudium_rt_target"])
            self.assertEqual(report["crate_name"], "direct_planner")
            self.assertEqual(report["binary_sha256"], want_bin_sha)
            self.assertEqual(report["verdict_sha256"], want_bin_sha)
            self.assertEqual(report["theorem_sha256"], want_thm_sha)
            self.assertEqual(report["logic_hashes_sha256"], want_logic_sha)
            self.assertEqual(report["theorem"]["proved_claims"], 91)
            self.assertEqual(report["theorem"]["axioms_count"], 0)
            self.assertNotIn("typing_sha256", report)

            # Empty whitespace `.verdict.axioms` is accepted; non-empty `.verdict.axioms` fails closed.
            axioms_file = fx["binary"].with_name(f"{fx['binary'].name}.verdict.axioms")
            axioms_file.write_text(" \n", encoding="utf-8")
            p_empty_ax, _ = self._run_prove_with_bep(
                t / "run_empty_ax",
                prog_events,
                extra_env={"RATTLE_PROVE_TARGET": target, "RATTLE_PROVE_MODE": "program"},
            )
            self.assertEqual(p_empty_ax.returncode, 0, p_empty_ax.stderr)
            axioms_file.write_text("Prim.Axiom.lem\n", encoding="utf-8")
            p_nonempty_ax, r_nonempty_ax = self._run_prove_with_bep(
                t / "run_nonempty_ax",
                prog_events,
                extra_env={"RATTLE_PROVE_TARGET": target, "RATTLE_PROVE_MODE": "program"},
            )
            self.assertNotEqual(p_nonempty_ax.returncode, 0)
            self.assertIn("lists axioms", p_nonempty_ax.stderr)
            self.assertEqual(json.loads(r_nonempty_ax.read_text())["status"], "failed")
            axioms_file.unlink()

            # Subpackage program resolves `bin_root` and `logic.hashes` cleanly.
            sub_bin = t / "sub_prog" / "bazel-out" / "k8-fastbuild" / "bin"
            sub_fx = self._write_proved_program_fixture(
                sub_bin, pkg="sub/pkg", target_name="app", crate="app", claims=4
            )
            sub_target = "//sub/pkg:app"
            sub_events = [
                {
                    "id": {"optionsParsed": {}},
                    "optionsParsed": {"cmdLine": ["--@rattle//bazel:rattle=@rattle//:bootstrapped"]},
                },
                {
                    "id": {"targetConfigured": {"label": sub_target}},
                    "configured": {"targetKind": "_binary rule"},
                },
                {
                    "id": {"namedSet": {"id": "sub_all"}},
                    "namedSetOfFiles": {
                        "files": [
                            self._bep_file(sub_fx["binary"]),
                            self._bep_file(sub_fx["theorem"]),
                            self._bep_file(sub_fx["logic_hashes"]),
                        ]
                    },
                },
                {
                    "id": {"targetCompleted": {"label": sub_target}},
                    "completed": {
                        "success": True,
                        "importantOutput": [self._bep_file(sub_fx["binary"])],
                    },
                },
            ]
            p_sub, _ = self._run_prove_with_bep(
                t / "run_sub",
                sub_events,
                extra_env={"RATTLE_PROVE_TARGET": sub_target, "RATTLE_PROVE_MODE": "program"},
            )
            self.assertEqual(p_sub.returncode, 0, p_sub.stderr)

            # Mode mismatches fail closed: library mode refuses _binary rule; program mode refuses
            # _library, _crate_test, _hosted_binary, and _conditional_binary rules.
            p_lib_on_prog, _ = self._run_prove_with_bep(
                t / "lib_on_prog",
                prog_events,
                extra_env={"RATTLE_PROVE_TARGET": target, "RATTLE_PROVE_MODE": "library"},
            )
            self.assertNotEqual(p_lib_on_prog.returncode, 0)
            self.assertIn("incompatible with mode='library'", p_lib_on_prog.stderr)

            for bad_kind in ("_library rule", "_crate_test rule", "_hosted_binary rule", "_conditional_binary rule"):
                bad_events = [
                    prog_events[0],
                    {"id": {"targetConfigured": {"label": target}}, "configured": {"targetKind": bad_kind}},
                    prog_events[2],
                ]
                p_bad_kind, _ = self._run_prove_with_bep(
                    t / f"prog_on_{bad_kind.split()[0]}",
                    bad_events,
                    extra_env={"RATTLE_PROVE_TARGET": target, "RATTLE_PROVE_MODE": "program"},
                )
                self.assertNotEqual(p_bad_kind.returncode, 0, bad_kind)
                self.assertIn("incompatible with mode='program'", p_bad_kind.stderr, bad_kind)

    def test_program_mode_negative_fixtures_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            target = "//:direct_planner.program"

            def run_case(name: str, mutate, expect_err: str, *, extra_env: dict[str, str] | None = None) -> None:
                case_dir = t / name
                bin_root = case_dir / "bazel-out" / "k8-fastbuild" / "bin"
                fx = self._write_proved_program_fixture(
                    bin_root, target_name="direct_planner.program", crate="direct_planner", claims=12
                )
                events = [
                    {
                        "id": {"optionsParsed": {}},
                        "optionsParsed": {"cmdLine": ["--@rattle//bazel:rattle=@rattle//:bootstrapped"]},
                    },
                    {
                        "id": {"targetConfigured": {"label": target}},
                        "configured": {"targetKind": "_binary rule"},
                    },
                    {
                        "id": {"targetCompleted": {"label": target}},
                        "completed": {
                            "success": True,
                            "importantOutput": [{"uri": fx["binary"].as_uri()}],
                        },
                    },
                ]
                mutate(fx, events)
                proc, report_path = self._run_prove_with_bep(
                    case_dir / "run",
                    events,
                    extra_env={"RATTLE_PROVE_TARGET": target, "RATTLE_PROVE_MODE": "program", **(extra_env or {})},
                )
                self.assertNotEqual(proc.returncode, 0, f"{name} unexpectedly passed")
                self.assertIn(expect_err, proc.stderr, f"{name}: {proc.stderr}")
                rep = json.loads(report_path.read_text(encoding="utf-8"))
                self.assertEqual(rep["status"], "failed", name)
                self.assertFalse(rep["certifies_unproved_mixed_host_binary"], name)

            # 1. Skipped-proof binary (`.unproved` sibling, no `.verdict`).
            def skipped_unproved(fx, _ev):
                fx["verdict"].unlink()
                shutil.copyfile(fx["binary"], fx["binary"].with_name(f"{fx['binary'].name}.unproved"))

            run_case("skipped_unproved", skipped_unproved, "contradicts the matching sibling")

            # 2. Missing `.verdict`.
            run_case("missing_verdict", lambda fx, _ev: fx["verdict"].unlink(), ".verdict is missing")

            # 3. Altered `.verdict` bytes.
            run_case(
                "verdict_mismatch",
                lambda fx, _ev: fx["verdict"].write_bytes(fx["binary"].read_bytes() + b"\0"),
                "digest does not match",
            )

            # 4. Contradictory `.unproved` beside `.verdict`, and contradictory `.unjoined` beside `.verdict`.
            run_case(
                "unproved_beside_verdict",
                lambda fx, _ev: shutil.copyfile(fx["binary"], fx["binary"].with_name(f"{fx['binary'].name}.unproved")),
                "contradicts",
            )
            run_case(
                "unjoined_beside_verdict",
                lambda fx, _ev: fx["binary"].with_name(f"{fx['binary'].name}.unjoined").write_bytes(b"host"),
                "contradicts",
            )

            # 5. Missing `.theorem`, `.typing` standing in for `.theorem`, wrong crate, wrong stamp.
            run_case("missing_theorem", lambda fx, _ev: fx["theorem"].unlink(), "missing non-empty .theorem")
            run_case(
                "typing_as_theorem",
                lambda fx, _ev: fx["theorem"].write_bytes(
                    make_library_artifact("direct_planner", 12, kind="typing")
                ),
                "is a typing artifact",
            )
            run_case(
                "wrong_crate",
                lambda fx, _ev: fx["theorem"].write_bytes(
                    make_library_artifact("other_crate", 12, kind="theorem")
                ),
                "lacks a complete crate link theorem",
            )
            run_case(
                "wrong_stamp",
                lambda fx, _ev: fx["theorem"].write_bytes(
                    make_library_artifact("direct_planner", 12, kind="theorem", stamp="0123456789abcdef")
                ),
                "is not the accepted compiler's",
            )

            # 6. Axioms in theorem or in logic.hashes, missing logic.hashes, mismatched logic list.
            run_case(
                "item_axiom",
                lambda fx, _ev: fx["theorem"].write_bytes(
                    make_library_artifact("direct_planner", 12, kind="theorem", axiom=True)
                ),
                "unexpectedly contains axioms",
            )
            run_case(
                "listed_axiom",
                lambda fx, _ev: fx["theorem"].write_bytes(
                    make_library_artifact(
                        "direct_planner", 12, kind="theorem", body_extra=b"\n--@ axioms [Prim.Axiom.lem]\n"
                    )
                ),
                "unexpectedly contains axioms",
            )
            run_case(
                "missing_logic_hashes",
                lambda fx, _ev: fx["logic_hashes"].unlink(),
                "missing or empty checked logic list",
            )
            run_case(
                "logic_mismatch",
                lambda fx, _ev: fx["logic_hashes"].write_bytes(PROOF_LOGIC.replace(b"11bb", b"11bc")),
                "is not the one of the @rattle//bazel:logic.hashes",
            )
            run_case(
                "logic_hashes_axiom",
                lambda fx, _ev: fx["logic_hashes"].write_bytes(PROOF_LOGIC + b"axiom: Prim.Axiom.lem\n"),
                "unexpectedly accepts axioms",
            )

            # 7. Damaged payload checksum inside `.theorem`.
            def damage_payload(fx, _ev):
                raw = bytearray(fx["theorem"].read_bytes())
                raw[raw.index(b"opaque encoded layers")] ^= 0x01
                fx["theorem"].write_bytes(bytes(raw))

            run_case("damaged_theorem", damage_payload, "head checksum mismatch")

            # 8. Compiler substitution and `--output_groups=code`.
            run_case(
                "compiler_sub",
                lambda _fx, ev: ev[0]["optionsParsed"]["cmdLine"].append("--@rattle//bazel:rattle=//evil:fake"),
                "compiler label substituted",
            )
            run_case(
                "output_groups_code",
                lambda _fx, ev: ev[0]["optionsParsed"]["cmdLine"].append("--output_groups=code"),
                "output_groups=code",
            )

    def test_test_mode_proved_harness_and_real_counts_with_negative_fixtures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # 1. Valid proved rattle_test (empty io_harness, 3 passed, 1 ignored).
            target = "//:direct_planner_test"
            paths, events, test_stdout = self._write_proved_test_fixture(
                t / "ok",
                target_name="direct_planner_test",
                crate="direct_planner",
                passed_tests=(
                    "direct_planner::order::t1",
                    "direct_planner::prompt::t2",
                    "direct_planner::priority::t3",
                ),
                ignored_tests=("direct_planner::slow::t_ignored",),
            )
            argv_log = t / "test_argv.json"
            proc, report_path = self._run_prove_with_bep(
                t / "run_ok",
                events,
                stdout_lines=test_stdout,
                extra_env={"RATTLE_PROVE_TARGET": target, "RATTLE_PROVE_MODE": "test"},
                argv_log=argv_log,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            bazel_argv = json.loads(argv_log.read_text(encoding="utf-8"))
            self.assertIn("test", bazel_argv)
            self.assertIn("--nocache_test_results", bazel_argv)
            self.assertIn("--test_output=all", bazel_argv)
            want_harness_sha = verify_mod.sha256_file(paths["harness"])
            self.assertIn("proof_kind=proved_test_verdict", proc.stdout)
            self.assertIn("passed=3 failed=0 ignored=1", proc.stdout)
            self.assertIn(f"harness_sha256={want_harness_sha}", proc.stdout)
            rep = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(rep["status"], "passed")
            self.assertEqual(rep["mode"], "test")
            self.assertEqual(rep["bazel_command"], "test")
            self.assertEqual(rep["proof_kind"], "proved_test_verdict")
            self.assertEqual(rep["verified_proof_kind"], "proved_test_verdict")
            self.assertFalse(rep["produces_executable"])
            self.assertFalse(rep["certifies_unproved_mixed_host_binary"])
            self.assertEqual(rep["crate_name"], "direct_planner")
            self.assertEqual(rep["harness"]["binary_sha256"], want_harness_sha)
            self.assertEqual(rep["harness"]["verdict_sha256"], want_harness_sha)
            self.assertEqual(
                rep["harness"]["theorem_sha256"], verify_mod.sha256_file(paths["harness_theorem"])
            )
            self.assertEqual(rep["io_harness"]["status"], "empty_no_io_tests")
            self.assertEqual(
                rep["tested_crate_theorem_sha256"], verify_mod.sha256_file(paths["linked_theorem"])
            )
            self.assertEqual(rep["tested_crate_theorem"]["proved_claims"], 144)
            self.assertEqual(rep["tests"]["passed_count"], 3)
            self.assertEqual(rep["tests"]["failed_count"], 0)
            self.assertEqual(rep["tests"]["ignored_count"], 1)
            self.assertEqual(rep["tests"]["test_log_sha256"], verify_mod.sha256_file(paths["test_log"]))
            self.assertEqual(rep["tests"]["test_list_sha256"], verify_mod.sha256_file(paths["test_list"]))
            self.assertFalse(rep["tests"]["cached_locally"])
            self.assertFalse(rep["tests"]["cached_remotely"])
            self.assertTrue(rep["tests"]["test_log_bound_to_invocation"])
            self.assertTrue(rep["evidence_scope"]["fresh_test_execution_established"])
            self.assertFalse(rep["evidence_scope"]["fresh_action_execution_established"])

            # 2. Valid proved rattle_test in a subpackage with dotted target name and non-empty io_harness.
            sub_target = "//sub/pkg:planner.test"
            sub_paths, sub_events, sub_stdout = self._write_proved_test_fixture(
                t / "ok_io",
                pkg="sub/pkg",
                target_name="planner.test",
                crate="planner",
                passed_tests=("planner::t1", "planner::t2"),
                with_io_tests=True,
            )
            p_io, r_io = self._run_prove_with_bep(
                t / "run_io",
                sub_events,
                stdout_lines=sub_stdout,
                extra_env={"RATTLE_PROVE_TARGET": sub_target},
                extra_args=["--mode=test"],
            )
            self.assertEqual(p_io.returncode, 0, p_io.stderr)
            io_rep = json.loads(r_io.read_text(encoding="utf-8"))
            self.assertEqual(io_rep["io_harness"]["status"], "proved_verdict_binary")
            self.assertEqual(
                io_rep["io_harness"]["binary_sha256"], verify_mod.sha256_file(sub_paths["io_harness"])
            )
            self.assertEqual(io_rep["tests"]["passed_count"], 2)

            # 3. Negative fixtures for test mode: every single one MUST fail closed!
            def run_neg(
                name: str,
                mutate,
                expect_err: str,
                *,
                bazel_rc: int = 0,
                stdout_override: list[str] | None = None,
                **fx_kwargs,
            ) -> None:
                case_dir = t / f"neg_{name}"
                p, ev, st_lines = self._write_proved_test_fixture(
                    case_dir / "ws", target_name="direct_planner_test", crate="direct_planner", **fx_kwargs
                )
                mutate(p, ev)
                res, rep_p = self._run_prove_with_bep(
                    case_dir / "run",
                    ev,
                    stdout_lines=st_lines if stdout_override is None else stdout_override,
                    bazel_rc=bazel_rc,
                    extra_env={"RATTLE_PROVE_TARGET": target, "RATTLE_PROVE_MODE": "test"},
                )
                self.assertNotEqual(res.returncode, 0, f"{name} unexpectedly passed")
                self.assertIn(expect_err, res.stderr, f"{name}: {res.stderr}")
                self.assertEqual(json.loads(rep_p.read_text(encoding="utf-8"))["status"], "failed", name)

            # Unproved test harness (`rattle_test(..., proved = False)`).
            def unproved_harness(p, _ev):
                p["harness_verdict"].unlink()
                p["harness_theorem"].unlink()
                shutil.copyfile(p["harness"], p["harness"].with_name(f"{p['harness'].name}.unproved"))

            run_neg("unproved_harness", unproved_harness, "contradicts the matching sibling")

            # Cached test result (`cachedLocally: true`) and remote/disk cached (`executionInfo.cachedRemotely: true`).
            run_neg(
                "cached_test",
                lambda _p, _ev: None,
                "served from local cache",
                cached_locally=True,
            )
            run_neg(
                "cached_remotely_test",
                lambda _p, _ev: None,
                "cachedRemotely=true",
                cached_remotely=True,
            )
            # Post-exit mutation of on-disk test.log disagrees with invocation-private Bazel test output.
            run_neg(
                "mutated_post_exit_test_log",
                lambda p, _ev: p["test_log"].write_text(
                    p["test_log"].read_text(encoding="utf-8").replace("test_three", "test_tampered"),
                    encoding="utf-8",
                ),
                "do not match test-list non-ignored tests",
            )
            run_neg(
                "extra_line_in_post_exit_test_log",
                lambda p, _ev: p["test_log"].write_text(
                    p["test_log"].read_text(encoding="utf-8") + "\n",
                    encoding="utf-8",
                ),
                "does not match invocation-private Bazel test output",
            )
            # Missing invocation-private `--test_output=all` block in Bazel log fails closed.
            run_neg(
                "missing_invocation_test_output",
                lambda _p, _ev: None,
                "lacks '--test_output=all' block",
                stdout_override=["INFO: Test passed without output"],
            )
            # Mismatched BEP testActionOutput digest fails closed.
            run_neg(
                "mismatched_test_log_digest",
                lambda _p, _ev: None,
                "does not match BEP testActionOutput digest",
                test_log_digest="0" * 64,
            )

            # Missing testSummary (e.g. build-only BEP).
            run_neg(
                "no_test_summary",
                lambda _p, ev: ev.pop(),
                "BEP recorded no testSummary",
            )

            # Failing Bazel test exit 3.
            run_neg(
                "bazel_test_failed",
                lambda _p, _ev: None,
                "bazel exited with status 3",
                bazel_rc=3,
                overall_status="FAILED",
                result_status="FAILED",
            )

            # Zero passed tests (all ignored).
            run_neg(
                "zero_passed_all_ignored",
                lambda _p, _ev: None,
                "reported 0 passed tests",
                passed_tests=(),
                ignored_tests=("direct_planner::a::only_ignored",),
            )

            # Forged summary count disagreeing with `ok` lines.
            run_neg(
                "forged_summary",
                lambda _p, _ev: None,
                "summary reports 9 passed, but observed 1 'ok' lines",
                test_log_override="ok      direct_planner::a::test_one\n9 passed, 0 failed\n",
            )

            # Truncated test.log missing a test listed in `.tests.test-list`.
            run_neg(
                "missing_test_from_log",
                lambda _p, _ev: None,
                "do not match test-list non-ignored tests",
                test_log_override="ok      direct_planner::a::test_one\n1 passed, 0 failed\n",
            )

            # Non-rattle_test shell script spoofing output.
            run_neg(
                "spoofed_sh_test",
                lambda p, _ev: p["script"].write_text("#!/bin/sh\necho '3 passed, 0 failed'\n", encoding="utf-8"),
                "unexpected rattle_test runner command",
            )

            # Empty io_harness paired with non-empty io_harness.theorem.
            run_neg(
                "inconsistent_io_harness",
                lambda p, _ev: p["io_theorem"].write_bytes(b"stray"),
                "must have an empty sibling",
            )

            # Tampered harness `.theorem` stamp and logic list.
            run_neg(
                "harness_wrong_stamp",
                lambda p, _ev: p["harness_theorem"].write_bytes(
                    make_library_artifact("direct_planner_test_harness", 1, kind="theorem", stamp="0123456789abcdef")
                ),
                "is not the accepted compiler's",
            )
            run_neg(
                "linked_theorem_axiom",
                lambda p, _ev: p["linked_theorem"].write_bytes(
                    make_library_artifact("direct_planner", 144, kind="theorem", axiom=True)
                ),
                "unexpectedly contains axioms",
            )
            run_neg(
                "linked_theorem_missing",
                lambda p, _ev: p["linked_theorem"].unlink(),
                "missing non-empty .theorem",
            )
            run_neg(
                "manifest_mismatch",
                lambda p, _ev: p["manifest"].write_text(
                    "_main/direct_planner_test_harness /tmp/other\n", encoding="utf-8"
                ),
                "runfiles manifest harness path does not match",
            )

            # Library mode also enforces logic.hashes match when logic.hashes is present.
            lib_dir = t / "lib_logic_mismatch"
            lib_bin = lib_dir / "bazel-out" / "k8-fastbuild" / "bin"
            lib_bin.mkdir(parents=True)
            typing_f, _ = self._write_bound_pair(lib_bin, "gaudium_rt", 5)
            self._write_logic_hashes(lib_bin, PROOF_LOGIC.replace(b"11bb", b"11bc"))
            lib_events = [
                self._bep_cmdline_event(),
                {
                    "id": {"targetCompleted": {"label": "//:gaudium_rt"}},
                    "completed": {"success": True, "importantOutput": [self._bep_file(typing_f)]},
                },
            ]
            p_lib_logic, _ = self._run_prove_with_bep(lib_dir / "run", lib_events)
            self.assertNotEqual(p_lib_logic.returncode, 0)
            self.assertIn("does not match @rattle//bazel:logic.hashes", p_lib_logic.stderr)

    def test_prove_asks_for_the_files_behind_a_program_or_test(self) -> None:
        """Bazel gives a digest only for files that were asked for."""
        asked = {
            f"--inject_repository=gaudium_proof_files={RATTLE_TOOLS / 'proof_files'}",
            "--aspects=@gaudium_proof_files//:proof_files.bzl%proof_files",
            "--output_groups=+proof_files",
        }
        for mode in ("library", "program", "test"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                t = Path(tmp)
                self._run_prove_with_bep(t, [], extra_args=["--mode", mode], argv_log=t / "argv.json")
                argv = set(json.loads((t / "argv.json").read_text(encoding="utf-8")))
                self.assertEqual(asked & argv, set() if mode == "library" else asked)
        for name in ("MODULE.bazel", "BUILD.bazel", "proof_files.bzl"):
            self.assertTrue((RATTLE_TOOLS / "proof_files" / name).is_file(), name)

    def test_the_events_of_an_aspect_are_not_the_targets_own(self) -> None:
        """An aspect over the target reports under the target's label. Its events must neither stand in for
        the target's nor hide that the target failed."""
        target = "//:direct_planner_test"
        aspect = "@@+gaudium_proof_files//:proof_files.bzl%proof_files"
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            _, events, stdout = self._write_proved_test_fixture(t / "fx")

            def of_aspect(event: dict) -> dict:
                key = next(k for k in ("targetConfigured", "targetCompleted") if k in event["id"])
                return {**event, "id": {key: {"label": target, "aspect": aspect}}}

            configured = next(e for e in events if "targetConfigured" in e["id"])
            completed = next(e for e in events if "targetCompleted" in e["id"])
            others = [e for e in events if e is not completed]
            failed = {**completed, "completed": {"success": False}}
            foreign = {**configured, "configured": {"targetKind": "other rule"}}
            for name, run, want in (
                # Both the target and its aspect, as Bazel writes them, in either order.
                ("both", [*events, of_aspect(foreign), of_aspect(completed)], "passed"),
                ("aspect_first", [of_aspect(foreign), of_aspect(completed), *events], "passed"),
                ("aspect_alone", [*others, of_aspect(completed)], "failed"),
                ("target_failed", [*others, failed, of_aspect(completed)], "failed"),
            ):
                with self.subTest(run=name):
                    proc, report = self._run_prove_with_bep(
                        t / name,
                        run,
                        stdout_lines=stdout,
                        extra_env={"RATTLE_PROVE_TARGET": target, "RATTLE_PROVE_MODE": "test"},
                    )
                    self.assertEqual(proc.returncode == 0, want == "passed", proc.stderr)
                    self.assertEqual(json.loads(report.read_text(encoding="utf-8"))["status"], want)

    def test_a_test_whose_files_have_no_digest_stays_partial(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            paths, events, stdout = self._write_proved_test_fixture(t / "fx")
            named = next(e for e in events if "namedSet" in e["id"])["namedSetOfFiles"]["files"]
            # (the harness's verdict needs none: it is byte for byte the harness)
            essential = {
                "harness": "harness",
                "harness_theorem": "harness_theorem",
                "io_harness": "io_harness",
                "linked_theorem": "tested_crate_theorem",
                "test_list": "test_list",
                "logic_hashes": "logic_hashes",
            }
            for file, artifact in essential.items():
                with self.subTest(without=artifact):
                    kept = [f for f in named if f["uri"] != paths[file].as_uri()]
                    self.assertEqual(len(kept), len(named) - 1)
                    run = [
                        {**e, "namedSetOfFiles": {"files": kept}} if "namedSet" in e["id"] else e for e in events
                    ]
                    proc, report = self._run_prove_with_bep(
                        t / artifact,
                        run,
                        stdout_lines=stdout,
                        extra_env={"RATTLE_PROVE_TARGET": "//:direct_planner_test", "RATTLE_PROVE_MODE": "test"},
                    )
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    rep = json.loads(report.read_text(encoding="utf-8"))
                    self.assertEqual(rep["status"], "partial")
                    self.assertIsNone(rep["verified_proof_kind"])
                    self.assertEqual(rep["evidence_scope"]["unbound_essential_artifacts"], [artifact])

    def test_prove_cleans_up_bep_file_and_prevents_stale_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)

            # 1. BEP file is cleaned up on success AND on failure across library, program, and test modes.
            lib_bin = t / "lib_ws" / "bazel-out" / "k8-fastbuild" / "bin"
            lib_bin.mkdir(parents=True)
            typing_f, _ = self._write_bound_pair(lib_bin, "gaudium_rt", 5)
            lib_events = [
                self._bep_cmdline_event(),
                {
                    "id": {"targetCompleted": {"label": "//:gaudium_rt"}},
                    "completed": {"success": True, "importantOutput": [self._bep_file(typing_f)]},
                },
            ]
            p_lib_ok, _ = self._run_prove_with_bep(t / "bep_lib_ok", lib_events)
            self.assertEqual(p_lib_ok.returncode, 0, p_lib_ok.stderr)
            self.assertEqual(list((t / "bep_lib_ok" / "proofs" / "tmp").glob("prove-bep*")), [])

            p_lib_bazel_fail, _ = self._run_prove_with_bep(
                t / "bep_lib_bazel_fail", lib_events, bazel_rc=1
            )
            self.assertEqual(p_lib_bazel_fail.returncode, 1)
            self.assertEqual(list((t / "bep_lib_bazel_fail" / "proofs" / "tmp").glob("prove-bep*")), [])

            prog_bin = t / "prog_ws" / "bazel-out" / "k8-fastbuild" / "bin"
            prog_fx = self._write_proved_program_fixture(
                prog_bin, target_name="app", crate="app", claims=4
            )
            prog_events = [
                self._bep_cmdline_event(),
                {
                    "id": {"optionsParsed": {}},
                    "optionsParsed": {"cmdLine": ["--override_module=rattle=/path/to/rattle"]},
                },
                {
                    "id": {"targetConfigured": {"label": "//:app"}},
                    "configured": {"targetKind": "_binary rule"},
                },
                {
                    "id": {"namedSet": {"id": "prog_full"}},
                    "namedSetOfFiles": {
                        "files": [
                            self._bep_file(prog_fx["binary"]),
                            self._bep_file(prog_fx["theorem"]),
                            self._bep_file(prog_fx["logic_hashes"]),
                        ]
                    },
                },
                {
                    "id": {"targetCompleted": {"label": "//:app"}},
                    "completed": {
                        "success": True,
                        "importantOutput": [self._bep_file(prog_fx["binary"])],
                    },
                },
            ]
            p_prog_ok, r_prog_ok = self._run_prove_with_bep(
                t / "bep_prog_ok",
                prog_events,
                extra_env={"RATTLE_PROVE_TARGET": "//:app", "RATTLE_PROVE_MODE": "program"},
            )
            self.assertEqual(p_prog_ok.returncode, 0, p_prog_ok.stderr)
            rep_prog_ok = json.loads(r_prog_ok.read_text(encoding="utf-8"))
            self.assertEqual(rep_prog_ok["status"], "passed")
            self.assertEqual(rep_prog_ok["proof_kind"], "proved_verdict_binary")
            self.assertEqual(rep_prog_ok["verified_proof_kind"], "proved_verdict_binary")
            self.assertEqual(list((t / "bep_prog_ok" / "proofs" / "tmp").glob("prove-bep*")), [])

            # Verdict rejection (non-zero exit from verdict.py) also deletes the BEP file.
            p_prog_reject, _ = self._run_prove_with_bep(
                t / "bep_prog_reject",
                prog_events,
                extra_env={"RATTLE_PROVE_TARGET": "//:app", "RATTLE_PROVE_MODE": "library"},
            )
            self.assertNotEqual(p_prog_reject.returncode, 0)
            self.assertEqual(list((t / "bep_prog_reject" / "proofs" / "tmp").glob("prove-bep*")), [])

            # Test mode: BEP cleanup on success AND on failure, plus zero partial evidence on failure.
            tst_paths, tst_events, tst_stdout = self._write_proved_test_fixture(
                t / "tst_ws", target_name="app_test", crate="app"
            )
            p_tst_ok, _ = self._run_prove_with_bep(
                t / "bep_tst_ok",
                tst_events,
                stdout_lines=tst_stdout,
                extra_env={"RATTLE_PROVE_TARGET": "//:app_test", "RATTLE_PROVE_MODE": "test"},
            )
            self.assertEqual(p_tst_ok.returncode, 0, p_tst_ok.stderr)
            self.assertEqual(list((t / "bep_tst_ok" / "proofs" / "tmp").glob("prove-bep*")), [])

            tst_fail_paths, tst_fail_events, tst_fail_stdout = self._write_proved_test_fixture(
                t / "tst_fail_ws", target_name="app_test", crate="app", cached_locally=True
            )
            self.assertTrue(tst_fail_paths["harness"].is_file())
            p_tst_fail, rep_tst_fail = self._run_prove_with_bep(
                t / "bep_tst_fail",
                tst_fail_events,
                stdout_lines=tst_fail_stdout,
                extra_env={"RATTLE_PROVE_TARGET": "//:app_test", "RATTLE_PROVE_MODE": "test"},
            )
            self.assertNotEqual(p_tst_fail.returncode, 0)
            self.assertEqual(list((t / "bep_tst_fail" / "proofs" / "tmp").glob("prove-bep*")), [])
            failed_tst_rep = json.loads(rep_tst_fail.read_text(encoding="utf-8"))
            self.assertEqual(failed_tst_rep["status"], "failed")
            self.assertIsNone(failed_tst_rep["harness"])
            self.assertIsNone(failed_tst_rep["io_harness"])
            self.assertIsNone(failed_tst_rep["tested_crate_theorem"])
            self.assertIsNone(failed_tst_rep["tested_crate_theorem_sha256"])
            self.assertIsNone(failed_tst_rep["tests"])
            self.assertIsNone(failed_tst_rep["logic_hashes_sha256"])

            # Library failure after parse_checked_library_proof (e.g. axioms) also clears verified fields.
            ax_bin = t / "ax_ws" / "bazel-out" / "k8-fastbuild" / "bin"
            ax_bin.mkdir(parents=True)
            ax_typ, _ = self._write_bound_pair(
                ax_bin, "gaudium_rt", 3, body_extra=b"\n--@ axioms [Prim.Axiom.lem]\n"
            )
            ax_events = [
                self._bep_cmdline_event(),
                {
                    "id": {"targetCompleted": {"label": "//:gaudium_rt"}},
                    "completed": {"success": True, "importantOutput": [{"uri": ax_typ.as_uri()}]},
                },
            ]
            p_ax, rep_ax = self._run_prove_with_bep(t / "bep_ax", ax_events)
            self.assertNotEqual(p_ax.returncode, 0)
            ax_rep = json.loads(rep_ax.read_text(encoding="utf-8"))
            self.assertEqual(ax_rep["status"], "failed")
            self.assertIsNone(ax_rep["theorem"])
            self.assertIsNone(ax_rep["typing_sha256"])
            self.assertIsNone(ax_rep["theorem_sha256"])

            # 2. Stale passing RATTLE_PROVE_REPORT is removed if a subsequent run fails before verdict.py.
            stale_report = t / "shared_report.json"
            for label, extra_args, extra_env in (
                ("bad_mode", ["--mode", "bogus"], {}),
                ("bad_identity", [], {"GAUDIUM_OPENRATTLE_COMMIT": "0" * 40}),
                ("missing_proofs", [], {"RATTLE_PROOFS": ""}),
            ):
                stale_report.write_text('{"status": "passed", "stale": true}\n', encoding="utf-8")
                proc_stale, _ = self._run_prove_with_bep(
                    t / f"stale_{label}",
                    lib_events,
                    extra_args=extra_args,
                    extra_env={"RATTLE_PROVE_REPORT": str(stale_report), **extra_env},
                )
                self.assertNotEqual(proc_stale.returncode, 0, label)
                self.assertFalse(
                    stale_report.exists(),
                    f"stale passing report survived pre-Bazel failure ({label})",
                )

            # 3. Genuine Bazel unstructuredCommandLine compiler substitution & missing compiler flag
            #    (including Gson `\u003d`-escaped `=` as Bazel 9.4.0 emits in raw BEP JSON, even
            #    when optionsParsed has NO compiler flag).
            raw_gson_bep = t / "gson_sub.bep.json"
            raw_gson_bep.write_text(
                '{"id":{"unstructuredCommandLine":{}},"unstructuredCommandLine":'
                '{"args":["build","--@rattle//bazel:rattle\\u003d//evil:fake_compiler"]}}\n',
                encoding="utf-8",
            )
            gson_parsed = verify_mod.parse_bep_file(raw_gson_bep, "//:app")
            self.assertEqual(gson_parsed["compiler_flags"], ["//evil:fake_compiler"])
            unstructured_sub_events = [
                self._bep_cmdline_event(compiler_label="//evil:fake_compiler"),
                prog_events[1],
                prog_events[2],
                prog_events[3],
            ]
            p_unstruct_sub, rep_unstruct_sub = self._run_prove_with_bep(
                t / "bep_unstruct_sub",
                unstructured_sub_events,
                extra_env={"RATTLE_PROVE_TARGET": "//:app", "RATTLE_PROVE_MODE": "program"},
            )
            self.assertNotEqual(p_unstruct_sub.returncode, 0)
            self.assertIn("compiler label substituted", p_unstruct_sub.stderr)
            self.assertTrue(json.loads(rep_unstruct_sub.read_text(encoding="utf-8"))["compiler_substituted"])

            missing_compiler_events = [
                self._bep_cmdline_event(compiler_label=None),
                prog_events[1],
                prog_events[2],
                prog_events[3],
            ]
            p_no_comp, _ = self._run_prove_with_bep(
                t / "bep_no_comp",
                missing_compiler_events,
                extra_env={"RATTLE_PROVE_TARGET": "//:app", "RATTLE_PROVE_MODE": "program"},
            )
            self.assertNotEqual(p_no_comp.returncode, 0)
            self.assertIn("BEP did not record --@rattle//bazel:rattle=", p_no_comp.stderr)

            # 4. Log publication failure exits nonzero WITHOUT publishing a passing report.
            bad_log_dest = t / "not_a_file_dir"
            bad_log_dest.mkdir()
            pub_fail_report = t / "pub_fail_report.json"
            pub_fail_report.write_text('{"status": "passed", "stale": true}\n', encoding="utf-8")
            p_log_fail, _ = self._run_prove_with_bep(
                t / "bep_log_fail",
                lib_events,
                log_args=(str(bad_log_dest),),
                extra_env={"RATTLE_PROVE_REPORT": str(pub_fail_report)},
            )
            self.assertEqual(p_log_fail.returncode, 2)
            self.assertFalse(
                pub_fail_report.exists(),
                "passing report must not be published when optional log publication fails",
            )
            self.assertEqual(list((t / "bep_log_fail" / "proofs" / "tmp").glob("prove-*")), [])

            # 5. Unavailable Bazel (exit 127) in program mode reports produces_executable=False,
            #    verified_proof_kind=None, open_goals=None (never misleading True / 0).
            p_127, rep_127 = self._run_prove_with_bep(
                t / "bep_127",
                [],
                extra_env={
                    "BAZEL": str(t / "no_such_bazel_binary"),
                    "RATTLE_PROVE_TARGET": "//:app",
                    "RATTLE_PROVE_MODE": "program",
                },
            )
            self.assertEqual(p_127.returncode, 127)
            r127 = json.loads(rep_127.read_text(encoding="utf-8"))
            self.assertEqual(r127["status"], "failed")
            self.assertEqual(r127["requested_mode"], "program")
            self.assertIsNone(r127["verified_proof_kind"])
            self.assertFalse(r127["produces_executable"])
            self.assertIsNone(r127["open_goals"])
            self.assertEqual(r127["evidence_scope"]["artifact_validation"], "failed")

            # 6. Disk-cache hit metrics separate artifact validation from fresh prover execution.
            cached_metrics_events = [
                *lib_events,
                {
                    "id": {"buildMetrics": {}},
                    "buildMetrics": {
                        "actionSummary": {
                            "runnerCount": [
                                {"name": "total", "count": 70},
                                {"name": "disk cache hit", "count": 62},
                            ]
                        }
                    },
                },
            ]
            p_cached, rep_cached = self._run_prove_with_bep(t / "bep_cached_metrics", cached_metrics_events)
            self.assertEqual(p_cached.returncode, 0, p_cached.stderr)
            rcached = json.loads(rep_cached.read_text(encoding="utf-8"))
            self.assertEqual(rcached["evidence_scope"]["artifact_validation"], "passed")
            self.assertFalse(rcached["evidence_scope"]["fresh_action_execution_established"])
            self.assertEqual(rcached["evidence_scope"]["disk_cache_hits_observed"], 62)

            # 7. verify --json-out removes a seeded passing report when verify fails.
            verify_out = t / "verify_report.json"
            verify_out.write_text('{"status": "passed", "stale": true}\n', encoding="utf-8")
            v_fail = subprocess.run(
                [
                    str(RATTLE_TOOLS / "verify"),
                    "--inspect-binary",
                    str(t / "missing_binary"),
                    "--json-out",
                    str(verify_out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(v_fail.returncode, 1)
            self.assertFalse(
                verify_out.exists(),
                "verify --json-out must not leave a stale passing report on failure",
            )

            # 8. Anti-stale-artifact BEP guards: --nobuild, failed_actions, buildFinished=false,
            #    earlier targetCompleted failure, and dangling .unproved symlink.
            nobuild_events = [
                self._bep_cmdline_event(extra_args=("--nobuild",)),
                prog_events[1],
                prog_events[2],
                prog_events[3],
            ]
            p_nobuild, _ = self._run_prove_with_bep(
                t / "bep_nobuild",
                nobuild_events,
                extra_env={"RATTLE_PROVE_TARGET": "//:app", "RATTLE_PROVE_MODE": "program"},
            )
            self.assertNotEqual(p_nobuild.returncode, 0)
            self.assertIn("refused --nobuild", p_nobuild.stderr)

            failed_act_events = [
                *prog_events,
                {
                    "id": {"action": {}},
                    "action": {
                        "type": "RattleTheorem",
                        "label": "//:app",
                        "success": False,
                        "exitCode": 1,
                    },
                },
            ]
            p_fail_act, _ = self._run_prove_with_bep(
                t / "bep_fail_act",
                failed_act_events,
                extra_env={"RATTLE_PROVE_TARGET": "//:app", "RATTLE_PROVE_MODE": "program"},
            )
            self.assertNotEqual(p_fail_act.returncode, 0)
            self.assertIn("failed action", p_fail_act.stderr)

            unfinished_events = [
                *prog_events,
                {
                    "id": {"buildFinished": {}},
                    "finished": {"overallSuccess": False, "exitCode": {"code": 1}},
                },
            ]
            p_unfin, _ = self._run_prove_with_bep(
                t / "bep_unfin",
                unfinished_events,
                extra_env={"RATTLE_PROVE_TARGET": "//:app", "RATTLE_PROVE_MODE": "program"},
            )
            self.assertNotEqual(p_unfin.returncode, 0)
            self.assertIn("buildFinished reported unsuccessful", p_unfin.stderr)

            split_completed_events = [
                prog_events[0],
                prog_events[1],
                prog_events[2],
                {
                    "id": {"targetCompleted": {"label": "//:app"}},
                    "completed": {"success": False},
                },
                prog_events[3],
            ]
            p_split, _ = self._run_prove_with_bep(
                t / "bep_split",
                split_completed_events,
                extra_env={"RATTLE_PROVE_TARGET": "//:app", "RATTLE_PROVE_MODE": "program"},
            )
            self.assertNotEqual(p_split.returncode, 0)
            self.assertIn("did not record successful completion", p_split.stderr)

            # Dangling `.unproved` symlink beside proved binary must fail closed.
            dangling = prog_fx["binary"].with_name("app.unproved")
            dangling.symlink_to(t / "does_not_exist")
            try:
                p_dangle, _ = self._run_prove_with_bep(
                    t / "bep_dangle",
                    prog_events,
                    extra_env={"RATTLE_PROVE_TARGET": "//:app", "RATTLE_PROVE_MODE": "program"},
                )
                self.assertNotEqual(p_dangle.returncode, 0)
                self.assertIn("contradicts", p_dangle.stderr)
            finally:
                dangling.unlink(missing_ok=True)

    def test_bep_digest_length_binding_and_workspace_stability_reject_post_exit_drift(self) -> None:
        def bep_file(path: Path, *, include_digest: bool = True) -> dict[str, str]:
            entry: dict[str, str] = {"name": path.name, "uri": path.as_uri()}
            if include_digest:
                entry["digest"] = verify_mod.sha256_file(path)
                entry["length"] = str(path.stat().st_size)
            return entry

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            ws = t / "ws"
            (ws / "src").mkdir(parents=True)
            (ws / "BUILD.bazel").write_text("# fixture\n", encoding="utf-8")
            (ws / "src" / "lib.rs").write_text("pub fn f() -> u32 { 1 }\n", encoding="utf-8")

            # 1. Program mode: BEP carries digests + lengths for binary, verdict, theorem, logic.hashes.
            prog_bin = t / "prog_out" / "bazel-out" / "k8-fastbuild" / "bin"
            fx = self._write_proved_program_fixture(
                prog_bin, target_name="direct_planner.program", crate="direct_planner", claims=17
            )
            target = "//:direct_planner.program"
            prog_events = [
                self._bep_cmdline_event(),
                {
                    "id": {"targetConfigured": {"label": target}},
                    "configured": {"targetKind": "_binary rule"},
                },
                {
                    "id": {"action": {}},
                    "action": {
                        "type": "RattleVerdict",
                        "label": target,
                        "success": True,
                        "primaryOutput": bep_file(fx["verdict"]),
                    },
                },
                {
                    "id": {"action": {}},
                    "action": {
                        "type": "RattleTheorem",
                        "label": target,
                        "success": True,
                        "primaryOutput": bep_file(fx["theorem"]),
                    },
                },
                {
                    "id": {"namedSet": {"id": "0"}},
                    "namedSetOfFiles": {
                        "files": [
                            bep_file(fx["binary"]),
                            bep_file(fx["logic_hashes"]),
                        ]
                    },
                },
                {
                    "id": {"targetCompleted": {"label": target}},
                    "completed": {
                        "success": True,
                        "importantOutput": [bep_file(fx["binary"])],
                        "outputGroup": [{"name": "default", "fileSets": [{"id": "0"}]}],
                    },
                },
            ]
            p_ok, r_ok = self._run_prove_with_bep(
                t / "prog_ok",
                prog_events,
                extra_env={
                    "RATTLE_PROVE_DIR": str(ws),
                    "RATTLE_PROVE_TARGET": target,
                    "RATTLE_PROVE_MODE": "program",
                },
            )
            self.assertEqual(p_ok.returncode, 0, p_ok.stderr)
            rep_ok = json.loads(r_ok.read_text(encoding="utf-8"))
            self.assertTrue(rep_ok["workspace_sources_stable"])
            self.assertEqual(rep_ok["workspace_sources_before_sha256"], rep_ok["workspace_sources_sha256"])
            self.assertTrue(rep_ok["evidence_scope"]["all_checked_artifacts_bep_digest_bound"])
            self.assertEqual(rep_ok["evidence_scope"]["artifacts_without_bep_digest"], [])
            for key in ("binary", "verdict", "theorem", "logic_hashes"):
                self.assertEqual(
                    rep_ok["evidence_scope"]["bep_artifact_bindings"][key],
                    {
                        "bep_digest_verified": True,
                        "bep_length_verified": True,
                        "invocation_bound": True,
                        "binding_mechanism": "bep_digest",
                    },
                )

            # Review repro: replace BOTH executable and `.verdict` with `/bin/true` (different
            # length) after BEP was emitted, leaving `.theorem` and BEP intact -> MUST fail closed!
            orig_bin_bytes = fx["binary"].read_bytes()
            replacement_bytes = Path("/bin/true").read_bytes() if Path("/bin/true").is_file() else b"\x7fELF-replacement-binary" * 8
            fx["binary"].write_bytes(replacement_bytes)
            fx["verdict"].write_bytes(replacement_bytes)
            p_sub_len, r_sub_len = self._run_prove_with_bep(
                t / "prog_sub_len",
                prog_events,
                extra_env={
                    "RATTLE_PROVE_DIR": str(ws),
                    "RATTLE_PROVE_TARGET": target,
                    "RATTLE_PROVE_MODE": "program",
                },
            )
            self.assertNotEqual(p_sub_len.returncode, 0)
            self.assertIn("does not match BEP length", p_sub_len.stderr)
            rep_sub_len = json.loads(r_sub_len.read_text(encoding="utf-8"))
            self.assertEqual(rep_sub_len["status"], "failed")
            self.assertIsNone(rep_sub_len["binary_sha256"])
            self.assertIsNone(rep_sub_len["verified_proof_kind"])
            self.assertIsNone(rep_sub_len["evidence_scope"]["bep_artifact_bindings"])

            # Same-length 1-byte substitution in BOTH executable and `.verdict` -> caught by digest!
            same_len = bytearray(orig_bin_bytes)
            same_len[-1] ^= 0xFF
            fx["binary"].write_bytes(bytes(same_len))
            fx["verdict"].write_bytes(bytes(same_len))
            p_sub_sha, _ = self._run_prove_with_bep(
                t / "prog_sub_sha",
                prog_events,
                extra_env={
                    "RATTLE_PROVE_DIR": str(ws),
                    "RATTLE_PROVE_TARGET": target,
                    "RATTLE_PROVE_MODE": "program",
                },
            )
            self.assertNotEqual(p_sub_sha.returncode, 0)
            self.assertIn("does not match BEP digest", p_sub_sha.stderr)
            fx["binary"].write_bytes(orig_bin_bytes)
            fx["verdict"].write_bytes(orig_bin_bytes)

            # Conflicting BEP digests for the same artifact fail closed.
            conflict_events = [
                *prog_events,
                {
                    "id": {"namedSet": {"id": "conflict"}},
                    "namedSetOfFiles": {
                        "files": [
                            {
                                "name": fx["binary"].name,
                                "uri": fx["binary"].as_uri(),
                                "digest": "0" * 64,
                                "length": str(len(orig_bin_bytes)),
                            }
                        ]
                    },
                },
            ]
            p_conflict, _ = self._run_prove_with_bep(
                t / "prog_conflict",
                conflict_events,
                extra_env={
                    "RATTLE_PROVE_DIR": str(ws),
                    "RATTLE_PROVE_TARGET": target,
                    "RATTLE_PROVE_MODE": "program",
                },
            )
            self.assertNotEqual(p_conflict.returncode, 0)
            self.assertIn("conflicting BEP digests", p_conflict.stderr)

            # Partial BEP digest coverage on secondary sibling (logic.hashes lacks BEP digest,
            # while primary binary + byte-identical verdict are bound): MUST emit status='partial',
            # verified_proof_kind=None, produces_executable=False (NEVER status='passed'!).
            partial_events = [
                prog_events[0],
                prog_events[1],
                prog_events[2],
                prog_events[3],
                {
                    "id": {"namedSet": {"id": "0"}},
                    "namedSetOfFiles": {
                        "files": [
                            bep_file(fx["binary"]),
                            bep_file(fx["logic_hashes"], include_digest=False),
                        ]
                    },
                },
                prog_events[5],
            ]
            p_partial, r_partial = self._run_prove_with_bep(
                t / "prog_partial",
                partial_events,
                stdout_lines=["error: previous run proof_kind=proved_verdict_binary"],
                extra_env={
                    "RATTLE_PROVE_DIR": str(ws),
                    "RATTLE_PROVE_TARGET": target,
                    "RATTLE_PROVE_MODE": "program",
                },
            )
            self.assertEqual(p_partial.returncode, 0, p_partial.stderr)
            self.assertNotIn("proof_kind=proved_verdict_binary", p_partial.stdout)
            self.assertIn("proof_kind=partial_proved_verdict_binary", p_partial.stdout.split())
            self.assertIn("previous run proof_kind=proved_verdict_binary", p_partial.stderr)
            self.assertIn("status=partial", p_partial.stdout)
            self.assertIn("verified_proof_kind=none", p_partial.stdout)
            self.assertIn("PARTIAL:", p_partial.stderr)
            rep_partial = json.loads(r_partial.read_text(encoding="utf-8"))
            self.assertEqual(rep_partial["status"], "partial")
            self.assertEqual(rep_partial["proof_kind"], "partial_proved_verdict_binary")
            self.assertEqual(rep_partial["requested_proof_kind"], "proved_verdict_binary")
            self.assertEqual(rep_partial["verification_level"], "partial_unbound_artifacts")
            self.assertIsNone(rep_partial["verified_proof_kind"])
            self.assertFalse(rep_partial["produces_executable"])
            self.assertFalse(rep_partial["evidence_scope"]["all_essential_artifacts_invocation_bound"])
            self.assertEqual(rep_partial["evidence_scope"]["unbound_essential_artifacts"], ["logic_hashes"])
            self.assertEqual(
                rep_partial["evidence_scope"]["invocation_bound_artifacts"],
                ["binary", "theorem", "verdict"],
            )
            self.assertFalse(rep_partial["evidence_scope"]["all_checked_artifacts_bep_digest_bound"])
            self.assertEqual(rep_partial["evidence_scope"]["artifacts_without_bep_digest"], ["logic_hashes"])

            # Missing BEP digest OR length on primary target output MUST FAIL CLOSED (exit 1,
            # status='failed', verified_proof_kind=None) across library, program, and test modes!
            no_digest_prog_events = [
                prog_events[0],
                prog_events[1],
                {
                    "id": {"targetCompleted": {"label": target}},
                    "completed": {
                        "success": True,
                        "importantOutput": [self._bep_file(fx["binary"], include_digest=False)],
                    },
                },
            ]
            p_nodig_prog, r_nodig_prog = self._run_prove_with_bep(
                t / "prog_no_digest",
                no_digest_prog_events,
                extra_env={
                    "RATTLE_PROVE_DIR": str(ws),
                    "RATTLE_PROVE_TARGET": target,
                    "RATTLE_PROVE_MODE": "program",
                },
            )
            self.assertEqual(p_nodig_prog.returncode, 1)
            self.assertIn("BEP did not record required digest and length", p_nodig_prog.stderr)
            rep_nodig_prog = json.loads(r_nodig_prog.read_text(encoding="utf-8"))
            self.assertEqual(rep_nodig_prog["status"], "failed")
            self.assertIsNone(rep_nodig_prog["proof_kind"])
            self.assertIsNone(rep_nodig_prog["verified_proof_kind"])

            # 2. Test mode: BEP binds script, test-list, harness, verdict, theorem, linked-theorem,
            #    logic.hashes; testResult.testActionOutput omits digest (matching real Bazel 9.4.0).
            test_target = "//:direct_planner_test"
            t_paths, t_events_bound, t_stdout = self._write_proved_test_fixture(
                t / "tst_bind", target_name="direct_planner_test", crate="direct_planner"
            )
            p_tok, r_tok = self._run_prove_with_bep(
                t / "tst_bind_ok",
                t_events_bound,
                stdout_lines=t_stdout,
                extra_env={
                    "RATTLE_PROVE_DIR": str(ws),
                    "RATTLE_PROVE_TARGET": test_target,
                    "RATTLE_PROVE_MODE": "test",
                },
            )
            self.assertEqual(p_tok.returncode, 0, p_tok.stderr)
            rep_tok = json.loads(r_tok.read_text(encoding="utf-8"))
            self.assertEqual(rep_tok["status"], "passed")
            self.assertEqual(rep_tok["verified_proof_kind"], "proved_test_verdict")
            self.assertTrue(rep_tok["evidence_scope"]["all_essential_artifacts_invocation_bound"])
            self.assertEqual(rep_tok["evidence_scope"]["unbound_essential_artifacts"], [])
            self.assertFalse(rep_tok["evidence_scope"]["all_checked_artifacts_bep_digest_bound"])
            self.assertEqual(rep_tok["evidence_scope"]["artifacts_without_bep_digest"], ["test_log"])
            self.assertEqual(
                rep_tok["evidence_scope"]["bep_artifact_bindings"]["test_log"]["binding_mechanism"],
                "invocation_private_test_output",
            )
            self.assertTrue(rep_tok["evidence_scope"]["bep_artifact_bindings"]["harness"]["bep_digest_verified"])
            self.assertTrue(rep_tok["evidence_scope"]["bep_artifact_bindings"]["test_script"]["bep_digest_verified"])

            # Test mode when BEP omits runfile digests (real Bazel 9.4.0 behavior): reports partial
            # without a verified verdict; omitting primary script digest fails closed completely.
            _, t_partial_ev, t_partial_out = self._write_proved_test_fixture(
                t / "tst_partial",
                target_name="direct_planner_test",
                crate="direct_planner",
                bind_all_artifacts=False,
            )
            p_tpart, r_tpart = self._run_prove_with_bep(
                t / "tst_partial_run",
                t_partial_ev,
                stdout_lines=t_partial_out,
                extra_env={
                    "RATTLE_PROVE_DIR": str(ws),
                    "RATTLE_PROVE_TARGET": test_target,
                    "RATTLE_PROVE_MODE": "test",
                },
            )
            self.assertEqual(p_tpart.returncode, 0, p_tpart.stderr)
            self.assertNotIn("proof_kind=proved_test_verdict", p_tpart.stdout)
            self.assertIn("proof_kind=partial_proved_test_verdict", p_tpart.stdout.split())
            rep_tpart = json.loads(r_tpart.read_text(encoding="utf-8"))
            self.assertEqual(rep_tpart["status"], "partial")
            self.assertEqual(rep_tpart["proof_kind"], "partial_proved_test_verdict")
            self.assertEqual(rep_tpart["requested_proof_kind"], "proved_test_verdict")
            self.assertIsNone(rep_tpart["verified_proof_kind"])
            self.assertEqual(
                rep_tpart["evidence_scope"]["invocation_bound_artifacts"],
                ["test_log", "test_script"],
            )
            self.assertIn("harness", rep_tpart["evidence_scope"]["unbound_essential_artifacts"])

            _, t_nodig_ev, t_nodig_out = self._write_proved_test_fixture(
                t / "tst_nodig",
                target_name="direct_planner_test",
                crate="direct_planner",
                bind_all_artifacts=False,
                include_script_digest=False,
            )
            p_tnodig, r_tnodig = self._run_prove_with_bep(
                t / "tst_nodig_run",
                t_nodig_ev,
                stdout_lines=t_nodig_out,
                extra_env={
                    "RATTLE_PROVE_DIR": str(ws),
                    "RATTLE_PROVE_TARGET": test_target,
                    "RATTLE_PROVE_MODE": "test",
                },
            )
            self.assertEqual(p_tnodig.returncode, 1)
            self.assertIn("BEP did not record required digest and length", p_tnodig.stderr)
            self.assertEqual(json.loads(r_tnodig.read_text(encoding="utf-8"))["status"], "failed")

            # Replacing runner script after BEP emission with a syntactically valid 2-line script
            # fails closed via BEP digest/length binding.
            orig_script = t_paths["script"].read_text(encoding="utf-8")
            t_paths["script"].write_text(orig_script.replace("exec ", "exec  ", 1), encoding="utf-8")
            p_tscript, _ = self._run_prove_with_bep(
                t / "tst_bind_script_drift",
                t_events_bound,
                stdout_lines=t_stdout,
                extra_env={
                    "RATTLE_PROVE_DIR": str(ws),
                    "RATTLE_PROVE_TARGET": test_target,
                    "RATTLE_PROVE_MODE": "test",
                },
            )
            self.assertNotEqual(p_tscript.returncode, 0)
            self.assertIn("does not match BEP", p_tscript.stderr)
            t_paths["script"].write_text(orig_script, encoding="utf-8")

            # Replacing BOTH test harness and harness.verdict after BEP emission fails closed.
            orig_harness = t_paths["harness"].read_bytes()
            t_paths["harness"].write_bytes(orig_harness + b"X")
            t_paths["harness_verdict"].write_bytes(orig_harness + b"X")
            p_tharness, _ = self._run_prove_with_bep(
                t / "tst_bind_harness_drift",
                t_events_bound,
                stdout_lines=t_stdout,
                extra_env={
                    "RATTLE_PROVE_DIR": str(ws),
                    "RATTLE_PROVE_TARGET": test_target,
                    "RATTLE_PROVE_MODE": "test",
                },
            )
            self.assertNotEqual(p_tharness.returncode, 0)
            self.assertIn("does not match BEP", p_tharness.stderr)
            t_paths["harness"].write_bytes(orig_harness)
            t_paths["harness_verdict"].write_bytes(orig_harness)

            # 3. Concurrent workspace source edit during Bazel run fails closed in all 3 modes.
            lib_bin = t / "lib_drift" / "bazel-out" / "k8-fastbuild" / "bin"
            lib_bin.mkdir(parents=True)
            lib_typ, _ = self._write_bound_pair(lib_bin, "gaudium_rt", 5)
            lib_events = [
                self._bep_cmdline_event(),
                {
                    "id": {"targetCompleted": {"label": "//:gaudium_rt"}},
                    "completed": {"success": True, "importantOutput": [bep_file(lib_typ)]},
                },
            ]
            for mode_name, mode_target, mode_events, mode_stdout in (
                ("library", "//:gaudium_rt", lib_events, []),
                ("program", target, prog_events, []),
                ("test", test_target, t_events_bound, t_stdout),
            ):
                ws_mut = t / f"ws_mut_{mode_name}"
                (ws_mut / "src").mkdir(parents=True)
                src_file = ws_mut / "src" / "lib.rs"
                src_file.write_text("pub fn f() -> u32 { 1 }\n", encoding="utf-8")
                mutate_hook = (
                    f"Path({str(src_file)!r}).write_text('pub fn f() -> u32 {{ 2 }}\\n', encoding='utf-8')\n"
                )
                p_mut, r_mut = self._run_prove_with_bep(
                    t / f"run_mut_{mode_name}",
                    mode_events,
                    stdout_lines=mode_stdout,
                    after_output=mutate_hook,
                    extra_env={
                        "RATTLE_PROVE_DIR": str(ws_mut),
                        "RATTLE_PROVE_TARGET": mode_target,
                        "RATTLE_PROVE_MODE": mode_name,
                    },
                )
                self.assertNotEqual(p_mut.returncode, 0, mode_name)
                self.assertIn("workspace sources changed during proof run", p_mut.stderr, mode_name)
                rep_mut = json.loads(r_mut.read_text(encoding="utf-8"))
                self.assertEqual(rep_mut["status"], "failed", mode_name)
                self.assertFalse(rep_mut["workspace_sources_stable"], mode_name)
                self.assertNotEqual(
                    rep_mut["workspace_sources_before_sha256"],
                    rep_mut["workspace_sources_sha256"],
                    mode_name,
                )
                self.assertIsNone(rep_mut["verified_proof_kind"], mode_name)
                self.assertIsNone(rep_mut["evidence_scope"]["bep_artifact_bindings"], mode_name)

            # Library mode with BEP digest ONLY on typing binds theorem interface/records + logic.hashes
            # (passes fully), whereas omitting typing's BEP digest fails closed. Also verify `.bzl`
            # build-definition drift fails closed while workspace-root `bazel-out` convenience symlinks
            # do not cause false drift.
            self._write_logic_hashes(lib_bin, PROOF_LOGIC)
            ws_bzl = t / "ws_bzl"
            ws_bzl.mkdir()
            bzl_file = ws_bzl / "defs.bzl"
            bzl_file.write_text("X = 1\n", encoding="utf-8")
            ext_out = t / "external_bazel_out"
            ext_out.mkdir()
            (ext_out / "ignored.bzl").write_text("Z = 1\n", encoding="utf-8")
            bazel_out_hook = (
                f"link = Path({str(ws_bzl)!r}) / 'bazel-out'\n"
                f"if not link.exists() and not link.is_symlink(): link.symlink_to({str(ext_out)!r})\n"
            )
            p_lib_crypt, r_lib_crypt = self._run_prove_with_bep(
                t / "lib_crypt_ok",
                lib_events,
                after_output=bazel_out_hook,
                extra_env={"RATTLE_PROVE_DIR": str(ws_bzl)},
            )
            self.assertEqual(p_lib_crypt.returncode, 0, p_lib_crypt.stderr)
            rep_lc = json.loads(r_lib_crypt.read_text(encoding="utf-8"))
            self.assertEqual(rep_lc["status"], "passed")
            self.assertEqual(rep_lc["verified_proof_kind"], "library_theorem_only")
            self.assertTrue(rep_lc["workspace_sources_stable"])
            self.assertTrue(rep_lc["evidence_scope"]["all_essential_artifacts_invocation_bound"])
            self.assertEqual(
                rep_lc["evidence_scope"]["bep_artifact_bindings"]["theorem"]["binding_mechanism"],
                "interface_and_records_bound_to_bep_typing",
            )
            self.assertEqual(
                rep_lc["evidence_scope"]["bep_artifact_bindings"]["logic_hashes"]["binding_mechanism"],
                "cryptographically_bound_to_bep_typing",
            )

            bzl_mut_hook = f"Path({str(bzl_file)!r}).write_text('X = 2\\n', encoding='utf-8')\n"
            p_bzl_mut, r_bzl_mut = self._run_prove_with_bep(
                t / "lib_bzl_mut",
                lib_events,
                after_output=bzl_mut_hook,
                extra_env={"RATTLE_PROVE_DIR": str(ws_bzl)},
            )
            self.assertEqual(p_bzl_mut.returncode, 1)
            self.assertIn("workspace sources changed during proof run", p_bzl_mut.stderr)
            self.assertFalse(json.loads(r_bzl_mut.read_text(encoding="utf-8"))["workspace_sources_stable"])

            lib_no_dig = [
                self._bep_cmdline_event(),
                {
                    "id": {"targetCompleted": {"label": "//:gaudium_rt"}},
                    "completed": {
                        "success": True,
                        "importantOutput": [self._bep_file(lib_typ, include_digest=False)],
                    },
                },
            ]
            p_lib_nodig, r_lib_nodig = self._run_prove_with_bep(
                t / "lib_no_digest", lib_no_dig, extra_env={"RATTLE_PROVE_DIR": str(ws_bzl)}
            )
            self.assertEqual(p_lib_nodig.returncode, 1)
            self.assertIn("BEP did not record required digest and length", p_lib_nodig.stderr)
            self.assertEqual(json.loads(r_lib_nodig.read_text(encoding="utf-8"))["status"], "failed")

    def test_evidence_attribution_regressions_claim_inflation_toctou_axioms_fixture_bzl(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            ws = t / "ws"
            ws.mkdir()

            # 1. Library claim inflation: BEP covers only `.typing`; inject an extra link-claim
            #    declaration into sibling `.theorem` payload and regenerate its envelope.
            #    Typing digest is unchanged, yet prove MUST fail closed and NEVER report 6 claims!
            lib_bin = t / "lib_inf" / "bazel-out" / "k8-fastbuild" / "bin"
            lib_bin.mkdir(parents=True)
            typing_f, theorem_f = self._write_bound_pair(lib_bin, "gaudium_rt", 5)
            lib_events = [
                self._bep_cmdline_event(),
                {
                    "id": {"targetCompleted": {"label": "//:gaudium_rt"}},
                    "completed": {"success": True, "importantOutput": [self._bep_file(typing_f)]},
                },
            ]
            thm_env = validate_proof_envelope(theorem_f.read_bytes(), "gaudium_rt.theorem")
            extra_claim = json_line(
                {
                    "axiom": False,
                    "kernel": {"def": "Rattle-gaudium_rt-crate-link-claims.inflated"},
                    "kind": "def",
                    "name": "inflated",
                }
            )
            inflated_layers = thm_env["payload"][:-17] + extra_claim
            theorem_f.write_bytes(make_proof_file(inflated_layers, thm_env["tail"]))
            # parse_theorem alone counts interface claims only (5, never 6) and flags payload claim.
            parsed_inf = parse_theorem(theorem_f, "gaudium_rt")
            self.assertEqual(parsed_inf["proved_claims"], 5)
            self.assertEqual(parsed_inf["payload_link_claims"], 1)
            p_inf, r_inf = self._run_prove_with_bep(
                t / "run_inf", lib_events, extra_env={"RATTLE_PROVE_DIR": str(ws)}
            )
            self.assertEqual(p_inf.returncode, 1)
            self.assertIn("unexpected link-claim declaration", p_inf.stderr)
            rep_inf = json.loads(r_inf.read_text(encoding="utf-8"))
            self.assertEqual(rep_inf["status"], "failed")
            self.assertIsNone(rep_inf["theorem"])

            # 2. Fixture promotion in verify.run_fixture_suite: executable-only BEP metadata MUST NOT
            #    promote asm_probe_proved to proved_verdict_binary with all summary flags true.
            fx_root = t / "verify_fx"
            fx_bin = fx_root / "bazel-out" / "k8-fastbuild" / "bin"
            fx_bin.mkdir(parents=True)
            lib_typ, lib_thm = self._write_bound_pair(fx_bin, "asm_probe_lib", 2)
            _ = lib_thm
            neg_dir = fx_bin / "negative" / "control"
            neg_dir.mkdir(parents=True)
            neg_typ, _ = self._write_bound_pair(neg_dir, "neg_control", 2)
            proved_fx = self._write_proved_program_fixture(
                fx_bin, target_name="asm_probe_proved", crate="asm_probe_proved", claims=6
            )
            unproved_bin = fx_bin / "asm_probe_unproved"
            unproved_bin.write_bytes(b"\x7fELF-unproved")
            shutil.copyfile(unproved_bin, fx_bin / "asm_probe_unproved.unproved")

            def make_mock_bep(target_label: str, files: list[dict[str, str]]) -> dict:
                bep_f = t / f"mock_{target_label.replace('/', '_').replace(':', '_')}.bep.json"
                write_bep(
                    bep_f,
                    [
                        self._bep_cmdline_event(),
                        {
                            "id": {"targetCompleted": {"label": target_label}},
                            "completed": {"success": True, "importantOutput": files},
                        },
                    ],
                )
                return verify_mod.parse_bep_file(bep_f, target_label)

            def fake_run_bazel_build(*, target: str, include_proved_thm_digest: bool = False, **_kw):
                if target == "//:asm_probe_lib":
                    return 0, "", make_mock_bep(target, [self._bep_file(lib_typ)])
                if target == "//:asm_probe_proved":
                    outs = [self._bep_file(proved_fx["binary"])]
                    if include_proved_thm_digest:
                        outs.append(self._bep_file(proved_fx["theorem"]))
                    return 0, "", make_mock_bep(target, outs)
                if target == "//:asm_probe_unproved":
                    return 0, "", make_mock_bep(target, [self._bep_file(unproved_bin)])
                if target == "//negative/control:neg_control":
                    return 0, "", make_mock_bep(target, [self._bep_file(neg_typ)])
                return 1, "", {"compiler_flags": ["@rattle//:bootstrapped"], "failed_actions": []}

            def fake_proved_check(proved_bin_arg, target_arg, scratch_arg, *, expected_stamp, checked_library, bep_info=None):
                _ = scratch_arg, expected_stamp, checked_library, bep_info
                b_raw = proved_bin_arg.read_bytes()
                t_raw = proved_fx["theorem"].read_bytes()
                return {
                    "proof_kind": "proved_verdict_binary",
                    "produces_executable": True,
                    "target": target_arg,
                    "binary_sha256": sha256_bytes(b_raw),
                    "binary_size": len(b_raw),
                    "verdict_sha256": sha256_bytes(b_raw),
                    "theorem_sha256": sha256_bytes(t_raw),
                    "theorem_size": len(t_raw),
                    "asm_evidence": {"status": "verified_x86_64_v3_asm"},
                }

            def fake_skipped_check(unproved_bin_arg, target_arg, scratch_arg, *, bep_info=None):
                _ = scratch_arg, bep_info
                b_raw = unproved_bin_arg.read_bytes()
                return {
                    "proof_kind": "skipped_proof_binary",
                    "produces_executable": True,
                    "target": target_arg,
                    "binary_sha256": sha256_bytes(b_raw),
                    "binary_size": len(b_raw),
                    "unproved_artifact_sha256": sha256_bytes(b_raw),
                    "asm_evidence": {"status": "reference"},
                }

            fake_tc = (
                {"schema_version": 2},
                {"RATTLE_HOME": str(t), "RATTLE_COMPILER_STAMP": PROOF_STAMP},
            )
            for include_thm_dig in (False, True):
                import contextlib, io

                err_buf = io.StringIO()
                with (
                    contextlib.redirect_stderr(err_buf),
                    mock.patch.object(verify_mod.identity, "inspect_toolchain", return_value=fake_tc),
                    mock.patch.object(verify_mod, "resolve_bazel", return_value="/bin/true"),
                    mock.patch.object(
                        verify_mod,
                        "run_bazel_build",
                        side_effect=lambda **kw: fake_run_bazel_build(
                            include_proved_thm_digest=include_thm_dig, **kw
                        ),
                    ),
                    mock.patch.object(verify_mod, "check_proved_verdict_binary", side_effect=fake_proved_check),
                    mock.patch.object(verify_mod, "check_skipped_proof_binary", side_effect=fake_skipped_check),
                    mock.patch.object(
                        verify_mod,
                        "build_and_check_mixed_host",
                        return_value={"proof_kind": "unproved_mixed_host_link"},
                    ),
                    mock.patch.object(
                        verify_mod,
                        "diagnose_negative_failure",
                        return_value={"rejected_as_expected": True, "diagnosis_failures": []},
                    ),
                ):
                    suite_rep = verify_mod.run_fixture_suite(
                        bazel_root=t / f"vroot_{include_thm_dig}",
                        repo_cache=None,
                        jobs=1,
                        mem_mb=16000,
                        work_dir=t,
                        prove_gaudium_rt=False,
                    )
                pv = suite_rep["distinct_results"]["proved_verdict_binary"]
                if not include_thm_dig:
                    self.assertEqual(pv["proof_kind"], "partial_proved_verdict_binary")
                    self.assertIsNone(pv["verified_proof_kind"])
                    self.assertFalse(pv["produces_executable"])
                    self.assertEqual(pv["verification_level"], "partial_unbound_artifacts")
                    self.assertFalse(pv["all_essential_artifacts_invocation_bound"])
                    self.assertEqual(pv["unbound_essential_artifacts"], ["theorem"])
                    self.assertIn("PARTIAL:", err_buf.getvalue())
                    self.assertFalse(suite_rep["summary"]["proved_verdict_fully_verified"])
                    self.assertFalse(suite_rep["summary"]["proved_verdict_all_artifacts_invocation_bound"])
                    self.assertFalse(suite_rep["summary"]["proved_verdict_theorem_invocation_bound"])
                else:
                    self.assertEqual(pv["proof_kind"], "proved_verdict_binary")
                    self.assertEqual(pv["verified_proof_kind"], "proved_verdict_binary")
                    self.assertTrue(pv["produces_executable"])
                    self.assertEqual(pv["verification_level"], "verified")
                    self.assertTrue(pv["all_essential_artifacts_invocation_bound"])
                    self.assertEqual(err_buf.getvalue(), "")
                    self.assertTrue(suite_rep["summary"]["proved_verdict_fully_verified"])

            # 3. Mutation between parsing and hashing (TOCTOU): restore BEP-bound 4-claim theorem
            #    immediately after parsing a 9-claim sibling -> single-read binding MUST fail closed!
            import verdict as verdict_mod

            toctou_bin = t / "toctou" / "bazel-out" / "k8-fastbuild" / "bin"
            toctou_fx = self._write_proved_program_fixture(
                toctou_bin, target_name="app", crate="app", claims=4
            )
            four_claim_bytes = toctou_fx["theorem"].read_bytes()
            nine_claim_bytes = make_library_artifact("app", 9, kind="theorem")
            toctou_bep = t / "toctou.bep.json"
            write_bep(
                toctou_bep,
                [
                    self._bep_cmdline_event(),
                    {"id": {"targetConfigured": {"label": "//:app"}}, "configured": {"targetKind": "_binary rule"}},
                    {
                        "id": {"namedSet": {"id": "0"}},
                        "namedSetOfFiles": {
                            "files": [
                                self._bep_file(toctou_fx["binary"]),
                                self._bep_file(toctou_fx["theorem"]),
                                self._bep_file(toctou_fx["logic_hashes"]),
                            ]
                        },
                    },
                    {
                        "id": {"targetCompleted": {"label": "//:app"}},
                        "completed": {"success": True, "importantOutput": [self._bep_file(toctou_fx["binary"])]},
                    },
                ],
            )
            toctou_log = t / "toctou.log"
            toctou_log.write_text("INFO: Build completed successfully\n", encoding="utf-8")
            toctou_fx["theorem"].write_bytes(nine_claim_bytes)
            orig_check_standalone = verdict_mod.check_standalone_theorem

            def swap_after_parse(*args, **kwargs):
                res = orig_check_standalone(*args, **kwargs)
                toctou_fx["theorem"].write_bytes(four_claim_bytes)
                return res

            with mock.patch.object(verdict_mod, "check_standalone_theorem", side_effect=swap_after_parse):
                rep_toctou, _, _ = verdict_mod.evaluate_prove_run(
                    mode="program",
                    log_path=toctou_log,
                    bep_path=toctou_bep,
                    rc=0,
                    target="//:app",
                    prove_dir=ws,
                    repo_root=REPO_ROOT,
                    commit="a" * 40,
                    compiler_sha="b" * 64,
                    expected_compiler_label="@rattle//:bootstrapped",
                    compiler_stamp=PROOF_STAMP,
                    workspace_sources_before=verdict_mod.sha256_workspace_inputs(ws),
                )
            self.assertEqual(rep_toctou["status"], "failed")
            self.assertTrue(
                any("does not match BEP" in r for r in rep_toctou["failure_reasons"]),
                rep_toctou["failure_reasons"],
            )

            # 4. Missing axiom evidence: record non-empty `.verdict.axioms` in BEP, then (a) delete
            #    it or (b) truncate it to empty -> MUST fail closed in both cases!
            ax_bin = t / "ax_ev" / "bazel-out" / "k8-fastbuild" / "bin"
            ax_fx = self._write_proved_program_fixture(
                ax_bin, target_name="app", crate="app", claims=4
            )
            ax_file = ax_fx["binary"].with_name("app.verdict.axioms")
            ax_file.write_text("Prim.Axiom.lem\n", encoding="utf-8")
            ax_events = [
                self._bep_cmdline_event(),
                {"id": {"targetConfigured": {"label": "//:app"}}, "configured": {"targetKind": "_binary rule"}},
                {
                    "id": {"namedSet": {"id": "0"}},
                    "namedSetOfFiles": {
                        "files": [
                            self._bep_file(ax_fx["binary"]),
                            self._bep_file(ax_fx["theorem"]),
                            self._bep_file(ax_fx["logic_hashes"]),
                            self._bep_file(ax_file),
                        ]
                    },
                },
                {
                    "id": {"targetCompleted": {"label": "//:app"}},
                    "completed": {
                        "success": True,
                        "importantOutput": [self._bep_file(ax_fx["binary"]), self._bep_file(ax_file)],
                    },
                },
            ]
            # (a) Delete `.verdict.axioms` after BEP recorded it -> fails closed!
            ax_file.unlink()
            p_ax_del, r_ax_del = self._run_prove_with_bep(
                t / "run_ax_del",
                ax_events,
                extra_env={"RATTLE_PROVE_DIR": str(ws), "RATTLE_PROVE_TARGET": "//:app", "RATTLE_PROVE_MODE": "program"},
            )
            self.assertEqual(p_ax_del.returncode, 1)
            self.assertIn("BEP recorded app.verdict.axioms which is missing on disk", p_ax_del.stderr)
            self.assertEqual(json.loads(r_ax_del.read_text(encoding="utf-8"))["status"], "failed")

            # (b) Replace `.verdict.axioms` with empty bytes -> fails closed via BEP binding!
            ax_file.write_text("", encoding="utf-8")
            p_ax_emp, r_ax_emp = self._run_prove_with_bep(
                t / "run_ax_emp",
                ax_events,
                extra_env={"RATTLE_PROVE_DIR": str(ws), "RATTLE_PROVE_TARGET": "//:app", "RATTLE_PROVE_MODE": "program"},
            )
            self.assertEqual(p_ax_emp.returncode, 1)
            self.assertIn("does not match BEP", p_ax_emp.stderr)
            self.assertEqual(json.loads(r_ax_emp.read_text(encoding="utf-8"))["status"], "failed")

            # 5. Real `bazel-tools/defs.bzl` directory edit between fingerprints MUST fail closed!
            ws_btools = t / "ws_btools"
            (ws_btools / "bazel-tools").mkdir(parents=True)
            btools_bzl = ws_btools / "bazel-tools" / "defs.bzl"
            btools_bzl.write_text("TOOL = 1\n", encoding="utf-8")
            # Restore clean theorem for lib_events check.
            lib_typ2, _ = self._write_bound_pair(lib_bin, "gaudium_rt", 5)
            lib_events2 = [
                self._bep_cmdline_event(),
                {
                    "id": {"targetCompleted": {"label": "//:gaudium_rt"}},
                    "completed": {"success": True, "importantOutput": [self._bep_file(lib_typ2)]},
                },
            ]
            btools_mut = f"Path({str(btools_bzl)!r}).write_text('TOOL = 2\\n', encoding='utf-8')\n"
            p_bt, r_bt = self._run_prove_with_bep(
                t / "run_btools",
                lib_events2,
                after_output=btools_mut,
                extra_env={"RATTLE_PROVE_DIR": str(ws_btools)},
            )
            self.assertEqual(p_bt.returncode, 1)
            self.assertIn("workspace sources changed during proof run", p_bt.stderr)
            self.assertFalse(json.loads(r_bt.read_text(encoding="utf-8"))["workspace_sources_stable"])

            # 6. Forbidden sibling recorded in BEP (e.g., `app.unproved` from RattleBuild) MUST fail
            #    closed even when deleted on disk while `app.verdict` matches `app`.
            forb_bin = t / "forb_bep" / "bazel-out" / "k8-fastbuild" / "bin"
            forb_fx = self._write_proved_program_fixture(
                forb_bin, target_name="app", crate="app", claims=4
            )
            forb_unproved = forb_fx["binary"].with_name("app.unproved")
            forb_events = [
                self._bep_cmdline_event(),
                {"id": {"targetConfigured": {"label": "//:app"}}, "configured": {"targetKind": "_binary rule"}},
                {
                    "id": {"action": {}},
                    "action": {
                        "type": "RattleBuild",
                        "label": "//:app",
                        "success": True,
                        "primaryOutput": {"uri": forb_unproved.as_uri()},
                    },
                },
                {
                    "id": {"namedSet": {"id": "0"}},
                    "namedSetOfFiles": {
                        "files": [
                            self._bep_file(forb_fx["binary"]),
                            self._bep_file(forb_fx["theorem"]),
                            self._bep_file(forb_fx["logic_hashes"]),
                        ]
                    },
                },
                {
                    "id": {"targetCompleted": {"label": "//:app"}},
                    "completed": {"success": True, "importantOutput": [self._bep_file(forb_fx["binary"])]},
                },
            ]
            self.assertFalse(forb_unproved.exists())
            p_forb, r_forb = self._run_prove_with_bep(
                t / "run_forb_bep",
                forb_events,
                extra_env={"RATTLE_PROVE_DIR": str(ws), "RATTLE_PROVE_TARGET": "//:app", "RATTLE_PROVE_MODE": "program"},
            )
            self.assertEqual(p_forb.returncode, 1)
            self.assertIn("contradicts BEP-recorded sibling app.unproved", p_forb.stderr)
            rep_forb = json.loads(r_forb.read_text(encoding="utf-8"))
            self.assertEqual(rep_forb["status"], "failed")
            self.assertIsNone(rep_forb["proof_kind"])
            self.assertIsNone(rep_forb["verified_proof_kind"])

            # 7. Digestless `.verdict.axioms` recorded in BEP with empty file on disk MUST fail closed!
            ax_nodig_bin = t / "ax_nodig" / "bazel-out" / "k8-fastbuild" / "bin"
            ax_nodig_fx = self._write_proved_program_fixture(
                ax_nodig_bin, target_name="app", crate="app", claims=4
            )
            ax_nodig_file = ax_nodig_fx["binary"].with_name("app.verdict.axioms")
            ax_nodig_file.write_text("", encoding="utf-8")
            ax_nodig_events = [
                self._bep_cmdline_event(),
                {"id": {"targetConfigured": {"label": "//:app"}}, "configured": {"targetKind": "_binary rule"}},
                {
                    "id": {"namedSet": {"id": "0"}},
                    "namedSetOfFiles": {
                        "files": [
                            self._bep_file(ax_nodig_fx["binary"]),
                            self._bep_file(ax_nodig_fx["theorem"]),
                            self._bep_file(ax_nodig_fx["logic_hashes"]),
                            {"name": "app.verdict.axioms", "uri": ax_nodig_file.as_uri()},
                        ]
                    },
                },
                {
                    "id": {"targetCompleted": {"label": "//:app"}},
                    "completed": {"success": True, "importantOutput": [self._bep_file(ax_nodig_fx["binary"])]},
                },
            ]
            p_ax_nodig, r_ax_nodig = self._run_prove_with_bep(
                t / "run_ax_nodig",
                ax_nodig_events,
                extra_env={"RATTLE_PROVE_DIR": str(ws), "RATTLE_PROVE_TARGET": "//:app", "RATTLE_PROVE_MODE": "program"},
            )
            self.assertEqual(p_ax_nodig.returncode, 1)
            self.assertIn("BEP did not record required digest and length for app.verdict.axioms", p_ax_nodig.stderr)
            self.assertEqual(json.loads(r_ax_nodig.read_text(encoding="utf-8"))["status"], "failed")

            # 8. verify._verify_library_target MUST reject wrong targetKind, failed_actions,
            #    failed buildFinished, and open goals in Bazel log.
            for bad_case, extra_ev, bad_log, expect_msg in (
                (
                    "wrong_kind",
                    [{"id": {"targetConfigured": {"label": "//:asm_probe_lib"}}, "configured": {"targetKind": "_binary rule"}}],
                    "",
                    "Bazel rule kind '_binary rule'",
                ),
                (
                    "failed_action",
                    [{"id": {"action": {}}, "action": {"type": "RattleTheorem", "label": "//:asm_probe_lib", "success": False, "exitCode": 1}}],
                    "",
                    "failed action",
                ),
                (
                    "build_finished_false",
                    [{"id": {"buildFinished": {}}, "finished": {"overallSuccess": False, "exitCode": {"code": 1}}}],
                    "",
                    "buildFinished reported unsuccessful",
                ),
                (
                    "open_goal_in_log",
                    [],
                    "  goal open_goal_here\n",
                    "open goal",
                ),
            ):
                bad_bep_f = t / f"vlib_{bad_case}.bep.json"
                write_bep(
                    bad_bep_f,
                    [
                        self._bep_cmdline_event(),
                        *extra_ev,
                        {
                            "id": {"targetCompleted": {"label": "//:asm_probe_lib"}},
                            "completed": {"success": True, "importantOutput": [self._bep_file(lib_typ)]},
                        },
                    ],
                )
                parsed_bad_bep = verify_mod.parse_bep_file(bad_bep_f, "//:asm_probe_lib")
                with mock.patch.object(
                    verify_mod, "run_bazel_build", return_value=(0, bad_log, parsed_bad_bep)
                ):
                    with self.assertRaises(RuntimeError, msg=bad_case) as vlib_ctx:
                        verify_mod._verify_library_target(
                            bazel_bin="/bin/true",
                            fixture_dir=ws,
                            fixture_bazel_root=t,
                            rattle_home=t,
                            target="//:asm_probe_lib",
                            jobs=1,
                            mem_mb=16000,
                            repo_cache=None,
                            expected_stamp=PROOF_STAMP,
                        )
                    self.assertIn(expect_msg, str(vlib_ctx.exception), bad_case)

            # 9. optionsParsed cmdLine compiler override MUST NOT be masked by explicitCmdLine.
            masked_bep_f = t / "masked_opts.bep.json"
            write_bep(
                masked_bep_f,
                [
                    {
                        "id": {"optionsParsed": {}},
                        "optionsParsed": {
                            "cmdLine": [
                                "--@rattle//bazel:rattle=@rattle//:bootstrapped",
                                "--@rattle//bazel:rattle=//evil:fake",
                            ],
                            "explicitCmdLine": [
                                "--@rattle//bazel:rattle=@rattle//:bootstrapped",
                            ],
                        },
                    }
                ],
            )
            masked_parsed = verify_mod.parse_bep_file(masked_bep_f, "//:app")
            sub_flag, sub_reasons = verdict_mod.check_bep_compiler_selection(masked_parsed, "//:app")
            self.assertTrue(sub_flag, masked_parsed["compiler_flags"])
            self.assertTrue(any("compiler label substituted" in r for r in sub_reasons), sub_reasons)

    def test_verify_and_prove_clear_stale_reports_on_bad_argv_and_closed_stdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            verify_bin = str(RATTLE_TOOLS / "verify")

            # 1. Seeded --json-out is removed on malformed argv, unknown options, early parse errors
            #    even when `--help` appears later, and missing required flags.
            for label, argv_tail in (
                ("bad_jobs_type", ["--json-out", "{out}", "--jobs", "oops"]),
                ("bad_jobs_before_help", ["--jobs", "oops", "--help", "--json-out", "{out}"]),
                ("bad_mem_before_help", ["--memory-mb", "oops", "--help", "--json-out={out}"]),
                ("unknown_opt_eq", ["--json-out={out}", "--no-such-flag"]),
                ("missing_bazel_root", ["--json-out", "{out}"]),
                ("abbrev_rejected", ["--json-out", "{out}", "--jobs", "2", "--bazel-ro", str(t)]),
            ):
                out_file = t / f"stale_{label}.json"
                out_file.write_text('{"status": "passed", "stale": true}\n', encoding="utf-8")
                argv = [verify_bin, *(tok.format(out=str(out_file)) for tok in argv_tail)]
                proc = subprocess.run(argv, capture_output=True, text=True, check=False)
                self.assertEqual(proc.returncode, 2, f"{label}: {proc.stderr}")
                self.assertFalse(
                    out_file.exists(),
                    f"seeded --json-out survived malformed argv ({label})",
                )

            # `--help` exits 0 and does not delete an existing file named after `--json-out`.
            help_keep = t / "keep_on_help.json"
            help_keep.write_text('{"keep": true}\n', encoding="utf-8")
            p_help = subprocess.run(
                [verify_bin, "--help", "--json-out", str(help_keep)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_help.returncode, 0)
            self.assertTrue(help_keep.is_file())

            # 2. Closed stdout (`1>&-`) on `verify --inspect-binary` fails without publishing --json-out.
            target_bin = "/bin/true" if Path("/bin/true").is_file() else sys.executable
            if shutil.which("readelf"):
                closed_out = t / "closed_stdout_verify.json"
                closed_out.write_text('{"status": "passed", "stale": true}\n', encoding="utf-8")
                p_closed = subprocess.run(
                    [
                        "sh",
                        "-c",
                        '"$1" --inspect-binary "$2" --json-out "$3" 1>&-',
                        "sh",
                        verify_bin,
                        target_bin,
                        str(closed_out),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(p_closed.returncode, 0)
                self.assertFalse(
                    closed_out.exists(),
                    "verify must not leave or publish --json-out when stdout fails",
                )

            # 3. Closed stdout (`1>&-`) on `prove` fails without publishing RATTLE_PROVE_REPORT or leaking tmp.
            lib_bin = t / "closed_prove_out" / "bazel-out" / "k8-fastbuild" / "bin"
            lib_bin.mkdir(parents=True)
            typing_f, _ = self._write_bound_pair(lib_bin, "gaudium_rt", 3)
            events = [
                self._bep_cmdline_event(),
                {
                    "id": {"targetCompleted": {"label": "//:gaudium_rt"}},
                    "completed": {"success": True, "importantOutput": [{"uri": typing_f.as_uri()}]},
                },
            ]
            run_dir = t / "closed_prove_run"
            run_dir.mkdir()
            info = make_fake_checkout(run_dir / "tc", with_stdlib=False)
            bep_src = run_dir / "bep_template.json"
            write_bep(bep_src, events)
            fake_bazel = run_dir / "fake_bazel.py"
            fake_bazel.write_text(
                "#!/usr/bin/env python3\n"
                "import shutil, sys\n"
                "for a in sys.argv[1:]:\n"
                '    if a.startswith("--build_event_json_file="):\n'
                f'        shutil.copyfile({str(bep_src)!r}, a.split("=", 1)[1])\n'
                "sys.exit(0)\n",
                encoding="utf-8",
            )
            fake_bazel.chmod(0o755)
            prove_report = t / "closed_stdout_prove.json"
            prove_report.write_text('{"status": "passed", "stale": true}\n', encoding="utf-8")
            env = {
                **os.environ,
                "RATTLE_HOME": str(info["rattle_home"]),
                "GAUDIUM_OPENRATTLE_COMMIT": str(info["commit"]),
                "GAUDIUM_OPENRATTLE_COMPILER_SHA256": str(info["compiler_sha"]),
                "RATTLE_PROOFS": str(run_dir / "proofs"),
                "BAZEL": str(fake_bazel),
                "RATTLE_PROVE_REPORT": str(prove_report),
                "JOBS": "2",
            }
            p_prove_closed = subprocess.run(
                ["sh", "-c", '"$1" 1>&-', "sh", str(RATTLE_TOOLS / "prove")],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(p_prove_closed.returncode, 0)
            self.assertFalse(
                prove_report.exists(),
                "prove must not leave or publish report when stdout fails",
            )
            self.assertEqual(list((run_dir / "proofs" / "tmp").glob("prove-*")), [])

            # 4. Direct `verdict.py` invocation with closed stdout (`1>&-`) does not write report file.
            bep_file = t / "direct.bep.json"
            bep_file.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
            log_file = t / "direct.log"
            log_file.write_text("INFO: Build completed successfully\n", encoding="utf-8")
            direct_rep = t / "direct_closed_report.json"
            ws_dir = t / "direct_ws"
            ws_dir.mkdir()
            ws_sha = verify_mod.sha256_workspace_inputs(ws_dir)
            p_verdict_closed = subprocess.run(
                [
                    "sh",
                    "-c",
                    'python3 "$1" library "$2" "$3" 0 //:gaudium_rt "$4" "$5" "$6" "$7" '
                    '"@rattle//:bootstrapped" "$8" "$9" "${10}" 1>&-',
                    "sh",
                    str(RATTLE_TOOLS / "verdict.py"),
                    str(log_file),
                    str(bep_file),
                    str(ws_dir),
                    str(REPO_ROOT),
                    "a" * 40,
                    "b" * 64,
                    str(direct_rep),
                    PROOF_STAMP,
                    ws_sha,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(p_verdict_closed.returncode, 0)
            self.assertFalse(
                direct_rep.exists(),
                "verdict.py must not write staged report when stdout fails",
            )


class DisassemblyNegativeAndElfTests(unittest.TestCase):
    AVX2_BODY = textwrap.dedent(
        """\
        0000000000013950 <asm_probe_lib::sum_bias_u32::asm-code>:
           13950:	b9 68 24 57 13       	mov    $0x13572468,%ecx
           13955:	c5 f9 6e c7          	vmovd  %edi,%xmm0
           13959:	c5 f9 6e ce          	vmovd  %esi,%xmm1
           1395d:	c5 f9 6e d1          	vmovd  %ecx,%xmm2
           13961:	c5 fd fe c1          	vpaddd %ymm1,%ymm0,%ymm0
           13965:	c5 fd fe c2          	vpaddd %ymm2,%ymm0,%ymm0
           13969:	c5 f9 7e c0          	vmovd  %xmm0,%eax
           1396d:	c5 f8 77             	vzeroupper
           13970:	c3                   	ret
           13971:	cc                   	int3
        """
    )
    SCALAR_BODY = textwrap.dedent(
        """\
        00000000000103a0 <asm_probe_lib::sum_bias_u32>:
           103a0:	8d 84 37 68 24 57 13 	lea    0x13572468(%rdi,%rsi,1),%eax
           103a7:	c3                   	ret
           103a8:	cc                   	int3
        """
    )

    def _classify(self, disassembly: str) -> str:
        sites = verify_mod.find_bias_sites(verify_mod.parse_objdump_functions(disassembly))
        self.assertEqual(len(sites), 1, disassembly)
        return verify_mod.classify_bias_body(sites[0]["function"], sites[0]["index"])[0]

    def test_body_shape_is_exactly_the_spec_or_a_scalar_reference(self) -> None:
        self.assertEqual(self._classify(self.AVX2_BODY), "verified_x86_64_v3_asm")
        self.assertEqual(self._classify(self.SCALAR_BODY), "reference")
        add_form = self.SCALAR_BODY.replace(
            "8d 84 37 68 24 57 13 \tlea    0x13572468(%rdi,%rsi,1),%eax",
            "05 68 24 57 13       \tadd    $0x13572468,%eax",
        )
        self.assertEqual(self._classify(add_form), "reference")

        lines = self.AVX2_BODY.splitlines(keepends=True)
        changed = {
            "an instruction more": lines[:5] + ["   1395f:\t90                   \tnop\n"] + lines[5:],
            "an instruction less": lines[:6] + lines[7:],
            "two swapped": lines[:2] + [lines[3], lines[2]] + lines[4:],
            "a branch inside": lines[:5] + ["   1395f:\t74 02                \tje     13963 <x+0x13>\n"] + lines[5:],
            "a call inside": lines[:5] + ["   1395f:\te8 00 00 00 00       \tcall   13964 <other>\n"] + lines[5:],
            "no return": lines[:9] + lines[10:],
            "128-bit adds": [line.replace("%ymm", "%xmm") for line in lines],
        }
        for name, body in changed.items():
            self.assertEqual(self._classify("".join(body)), "unknown_body_shape", name)

        # A scalar function is no reference if the spec's vector code is anywhere in it,
        # or if the constant is past its first return.
        scalar = self.SCALAR_BODY.splitlines(keepends=True)
        vector_after = scalar + ["   103a9:\tc5 f8 77             \tvzeroupper\n"]
        self.assertEqual(self._classify("".join(vector_after)), "unknown_body_shape")
        after_return = [scalar[0], scalar[2], scalar[1], scalar[2]]
        self.assertEqual(self._classify("".join(after_return)), "unknown_body_shape")
        branchy = [scalar[0], "   1039e:\t75 01                \tjne    103a1 <x+0x1>\n"] + scalar[1:]
        self.assertEqual(self._classify("".join(branchy)), "unknown_body_shape")

        # Prefix words are no mnemonic, and a symbol that starts with `j` is no jump.
        self.assertEqual(verify_mod._mnemonic("notrack jmp *%rax"), "jmp")
        self.assertEqual(verify_mod._mnemonic("bnd ret"), "ret")
        self.assertIsNone(verify_mod.CONTROL_TRANSFER_RE.match(verify_mod._mnemonic("lea 0x1(%rip),%rax # <jump>")))

        # The same symbol name in two sections gives two functions, and so two sites.
        twice = self.SCALAR_BODY + "\nDisassembly of section .rattle.text:\n\n" + self.SCALAR_BODY
        self.assertEqual(
            len(verify_mod.find_bias_sites(verify_mod.parse_objdump_functions(twice))), 2
        )

    # The fixture's four calls, as `src/main.rt` and `mixed/host.c` make them.
    HOST_MAIN = textwrap.dedent(
        """\
        #include <stdint.h>
        #include <stdio.h>
        uint32_t sum_bias_u32(uint32_t lhs, uint32_t rhs);
        int main(int argc, char **argv) {
            (void)argv;
            uint32_t z = (uint32_t)(argc - 1);
            printf("zero: %u\\n", sum_bias_u32(z, z));
            printf("small: %u\\n", sum_bias_u32(z + 1u, z + 2u));
            printf("wrap1: %u\\n", sum_bias_u32(z + 0xfffffff0u, z + 0x25u));
            printf("wrap2: %u\\n", sum_bias_u32(z + 0xffffffffu, z + 0xffffffffu));
            return 0;
        }
        """
    )
    # The spec's body, and the reference body as the pinned compiler emits it.
    ASM_BODY_C = textwrap.dedent(
        """\
        __asm__(".text\\n.type asm_code,@function\\nasm_code:\\n"
                "mov $0x13572468,%ecx\\nvmovd %edi,%xmm0\\nvmovd %esi,%xmm1\\nvmovd %ecx,%xmm2\\n"
                "vpaddd %ymm1,%ymm0,%ymm0\\nvpaddd %ymm2,%ymm0,%ymm0\\nvmovd %xmm0,%eax\\n"
                "vzeroupper\\nret\\n.size asm_code,.-asm_code\\n");
        uint32_t asm_code(uint32_t lhs, uint32_t rhs);
        """
    )
    SCALAR_BODY_C = textwrap.dedent(
        """\
        __asm__(".text\\n.type scalar_code,@function\\nscalar_code:\\n"
                "lea 0x13572468(%rdi,%rsi,1),%eax\\nret\\n.size scalar_code,.-scalar_code\\n");
        uint32_t scalar_code(uint32_t lhs, uint32_t rhs);
        """
    )
    # The same sum with the constant in two halves, so that no instruction or datum holds it.
    SPLIT_SUM_C = textwrap.dedent(
        """\
        static volatile uint32_t high = 0x13570000u, low = 0x2468u;
        __attribute__((noinline)) static uint32_t split_sum(uint32_t lhs, uint32_t rhs) {
            return lhs + rhs + high + low;
        }
        """
    )

    def _build_and_attribute(self, tmp: Path, name: str, dispatch: str) -> dict:
        source = tmp / f"{name}.c"
        source.write_text(
            "#include <stdint.h>\n" + dispatch + self.HOST_MAIN, encoding="utf-8"
        )
        binary = tmp / name
        subprocess.run(["cc", "-O1", "-o", str(binary), str(source)], check=True)
        return verify_mod.attribute_bias_execution(binary, tmp)

    def test_executed_body_needs_runtime_evidence_for_every_fixture_vector(self) -> None:
        if not shutil.which("cc") or not shutil.which("objdump"):
            self.skipTest("requires cc and objdump")
        cpuinfo = Path("/proc/cpuinfo")
        if not cpuinfo.is_file() or " avx2" not in cpuinfo.read_text(errors="replace"):
            self.skipTest("requires a processor with AVX2")
        names = ["zero", "small", "wrap1", "wrap2"]
        define = "__attribute__((noinline)) uint32_t sum_bias_u32(uint32_t lhs, uint32_t rhs)"
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = Path(raw_tmp)

            # Every call enters the spec's body: the only accepted evidence of selected assembly.
            direct = self._build_and_attribute(
                tmp, "direct", self.ASM_BODY_C + define + " { return asm_code(lhs, rhs); }\n"
            )
            self.assertEqual(direct["status"], "verified_x86_64_v3_asm", direct)
            self.assertTrue(direct["asm_selected"])
            self.assertEqual(direct["runtime_evidence"]["vectors_through_body"], names)
            self.assertEqual(direct["bias_sites"][0]["symbol"], "asm_code")
            verify_mod.require_executed_body(direct, "verified_x86_64_v3_asm", "direct")
            with self.assertRaises(RuntimeError):
                verify_mod.require_executed_body(direct, "reference", "direct")

            reference = self._build_and_attribute(
                tmp, "reference", self.SCALAR_BODY_C + define + " { return scalar_code(lhs, rhs); }\n"
            )
            self.assertEqual(reference["status"], "reference", reference)
            self.assertFalse(reference["asm_selected"])
            self.assertEqual(reference["runtime_evidence"]["vectors_through_body"], names)

            # Review repro: a wrapper reaches the spec's body only for lhs == 42, which no fixture
            # vector passes. The body is whole and reachable, the outputs are right, and it never ran.
            never = self._build_and_attribute(
                tmp,
                "only_for_42",
                self.ASM_BODY_C
                + self.SPLIT_SUM_C
                + define
                + " { return lhs == 42u ? asm_code(lhs, rhs) : split_sum(lhs, rhs); }\n",
            )
            self.assertEqual(never["bias_constant_file_occurrences"], 1)
            self.assertEqual(len(never["bias_sites"]), 1)
            only_site = verify_mod.find_bias_sites(verify_mod.disassemble_binary(tmp / "only_for_42"))[0]
            self.assertEqual(
                verify_mod.classify_bias_body(only_site["function"], only_site["index"])[0],
                "verified_x86_64_v3_asm",
            )
            self.assertEqual(never["status"], "unknown_body_not_executed", never)
            self.assertFalse(never["asm_selected"])
            self.assertEqual(never["runtime_evidence"]["vectors_through_body"], [])
            self.assertEqual(never["runtime_evidence"]["vectors_bypassing_body"], names)
            with self.assertRaises(RuntimeError) as never_ctx:
                verify_mod.require_executed_body(never, "verified_x86_64_v3_asm", "//:asm_probe_proved")
            self.assertIn("unknown_body_not_executed", str(never_ctx.exception))

            # A wrapper that enters it for one fixture vector only is an ambiguous flow.
            some = self._build_and_attribute(
                tmp,
                "only_for_1",
                self.ASM_BODY_C
                + self.SPLIT_SUM_C
                + define
                + " { return lhs == 1u ? asm_code(lhs, rhs) : split_sum(lhs, rhs); }\n",
            )
            self.assertEqual(some["status"], "unknown_ambiguous_dispatch", some)
            self.assertEqual(some["runtime_evidence"]["vectors_through_body"], ["small"])
            self.assertEqual(
                some["runtime_evidence"]["vectors_bypassing_body"], ["zero", "wrap1", "wrap2"]
            )

            # Both bodies in one binary: whichever runs, the flow is ambiguous without a probe.
            both = self._build_and_attribute(
                tmp,
                "both_bodies",
                self.ASM_BODY_C
                + self.SCALAR_BODY_C
                + define
                + " { return lhs == 42u ? asm_code(lhs, rhs) : scalar_code(lhs, rhs); }\n",
            )
            self.assertEqual(both["status"], "unknown_ambiguous_bias_sites", both)
            self.assertEqual(len(both["bias_sites"]), 2)
            self.assertNotIn("runtime_evidence", both)

            # The constant also as data: the instruction is no longer its only source.
            data_copy = self._build_and_attribute(
                tmp,
                "data_copy",
                self.ASM_BODY_C
                + "__attribute__((used)) static const uint32_t bias_copy = 0x13572468u;\n"
                + define
                + " { return asm_code(lhs, rhs); }\n",
            )
            self.assertEqual(data_copy["status"], "unknown_ambiguous_bias_sites", data_copy)
            self.assertEqual(data_copy["bias_constant_file_occurrences"], 2)

            # No constant in code at all, and a body with an instruction more than the spec.
            none = self._build_and_attribute(
                tmp, "no_site", self.SPLIT_SUM_C + define + " { return split_sum(lhs, rhs); }\n"
            )
            self.assertEqual(none["status"], "unknown_no_bias_site", none)
            padded = self._build_and_attribute(
                tmp,
                "padded",
                self.ASM_BODY_C.replace("vzeroupper\\n", "vzeroupper\\nnop\\n")
                + define
                + " { return asm_code(lhs, rhs); }\n",
            )
            self.assertEqual(padded["status"], "unknown_body_shape", padded)

            # A binary whose own output is wrong is no evidence for either body.
            wrong = self._build_and_attribute(
                tmp,
                "wrong_output",
                self.SCALAR_BODY_C + define + " { return scalar_code(lhs, rhs) + 1u; }\n",
            )
            self.assertEqual(wrong["status"], "unknown_output_mismatch", wrong)

            # The probe ran in private copies: nothing was left beside the binaries.
            self.assertEqual(
                sorted(p.name for p in tmp.iterdir() if p.is_dir()), [], "probe copies must be removed"
            )

    def test_elf_observation_and_strict_provenance_binding(self) -> None:
        self.assertEqual(
            verify_mod.observe_elf_layout([".text", ".rattle.imports", ".rattle.text"]),
            "joined_rattle_image",
        )
        self.assertEqual(
            verify_mod.observe_elf_layout([".text", ".rattle.imports"]),
            "unjoined_rattle_imports_only",
        )
        self.assertEqual(
            verify_mod.observe_elf_layout([".text", ".rodata"]),
            "no_rattle_sections",
        )

        if not shutil.which("cc") or not shutil.which("readelf"):
            self.skipTest("requires cc and readelf")
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # Standalone binary (no .rattle.* sections).
            src_plain = t / "p.c"
            src_plain.write_text("int main(void) { return 0; }\n", encoding="utf-8")
            prog = t / "prog"
            subprocess.run(["cc", str(src_plain), "-o", str(prog)], check=True)

            # Joined mixed-host binary (has .rattle.imports + .rattle.text) + matching .unjoined sibling.
            src_joined = t / "joined.c"
            src_joined.write_text(
                '__attribute__((section(".rattle.imports"), used)) static const char imp[8] = "rattle";\n'
                '__attribute__((section(".rattle.text"), used)) static const char txt[8] = "joined";\n'
                "int main(void) { return imp[0] == 0 || txt[0] == 0; }\n",
                encoding="utf-8",
            )
            src_unjoined = t / "unjoined.c"
            src_unjoined.write_text(
                '__attribute__((section(".rattle.imports"), used)) static const char imp[8] = "rattle";\n'
                "int main(void) { return imp[0] == 0; }\n",
                encoding="utf-8",
            )
            joined_bin = t / "mixed_app"
            unjoined_bin = Path(f"{joined_bin}.unjoined")
            subprocess.run(["cc", str(src_joined), "-o", str(joined_bin)], check=True)
            subprocess.run(["cc", str(src_unjoined), "-o", str(unjoined_bin)], check=True)
            joined_sha = verify_mod.sha256_file(joined_bin)
            unjoined_sha = verify_mod.sha256_file(unjoined_bin)

            # Without provenance: reports observed layout without claiming link mode.
            unverified = verify_mod.inspect_linked_binary(prog)
            self.assertEqual(unverified["observed_elf"]["observed_layout"], "no_rattle_sections")
            self.assertEqual(unverified["provenance"]["status"], "unverified_no_provenance_supplied")
            self.assertIsNone(unverified["provenance"]["verified_link_mode"])

            # Requested missing provenance file MUST fail closed!
            with self.assertRaises(FileNotFoundError):
                verify_mod.inspect_linked_binary(prog, provenance_path=t / "does_not_exist.json")

            # Unrelated metadata JSON (lacking output_sha256) MUST fail closed!
            unrelated = t / "build-identity.json"
            unrelated.write_text(json.dumps({"schema_version": 2}), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                verify_mod.inspect_linked_binary(prog, provenance_path=unrelated)

            # Mismatched output_sha256 MUST fail closed!
            wrong_sha = t / "wrong.json"
            wrong_sha.write_text(
                json.dumps(
                    {
                        "output_sha256": "0" * 64,
                        "unjoined_sha256": unjoined_sha,
                        "table_space_bytes": 16777216,
                        "link_mode": "rattle link --unproved --image",
                        "proof_status": "unproved_mixed_host_link",
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                verify_mod.inspect_linked_binary(joined_bin, provenance_path=wrong_sha)

            # Finding 1 repro: mixed-host sidecar mutated to proof_status=proved_verdict_binary
            # and wrong unjoined_sha256 MUST fail closed!
            contradictory = t / "contradictory.json"
            contradictory.write_text(
                json.dumps(
                    {
                        "output_sha256": joined_sha,
                        "unjoined_sha256": "0" * 64,
                        "table_space_bytes": 16777216,
                        "link_mode": "rattle link --unproved --image",
                        "proof_status": "proved_verdict_binary",
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError) as contra_ctx:
                verify_mod.inspect_linked_binary(joined_bin, provenance_path=contradictory)
            self.assertIn("contradictory", str(contra_ctx.exception))

            # Finding 1 repro: valid mode/status pair but WRONG unjoined_sha256 MUST fail closed!
            wrong_unjoined = t / "wrong_unjoined.json"
            wrong_unjoined.write_text(
                json.dumps(
                    {
                        "output_sha256": joined_sha,
                        "unjoined_sha256": "f" * 64,
                        "table_space_bytes": 16777216,
                        "link_mode": "rattle link --unproved --image",
                        "proof_status": "unproved_mixed_host_link",
                        "asm_selection": "reference_body_only",
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError) as unj_ctx:
                verify_mod.inspect_linked_binary(joined_bin, provenance_path=wrong_unjoined)
            self.assertIn("unjoined sibling digest mismatch", str(unj_ctx.exception))

            # Claiming mixed-host link mode on a binary with NO rattle sections MUST fail closed!
            wrong_layout = t / "wrong_layout.json"
            wrong_layout.write_text(
                json.dumps(
                    {
                        "output_sha256": verify_mod.sha256_file(prog),
                        "unjoined_sha256": "a" * 64,
                        "table_space_bytes": 16777216,
                        "link_mode": "rattle link --unproved --image",
                        "proof_status": "unproved_mixed_host_link",
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError) as layout_ctx:
                verify_mod.inspect_linked_binary(prog, provenance_path=wrong_layout)
            self.assertIn("contradicts observed ELF layout", str(layout_ctx.exception))

            # Exact matching mixed-host provenance with matching .unjoined sibling passes!
            good_mixed = t / "good_mixed.json"
            good_mixed.write_text(
                json.dumps(
                    {
                        "output_sha256": joined_sha,
                        "unjoined_sha256": unjoined_sha,
                        "table_space_bytes": 16777216,
                        "link_mode": "rattle link --unproved --image",
                        "proof_status": "unproved_mixed_host_link",
                        "asm_selection": "reference_body_only",
                    }
                ),
                encoding="utf-8",
            )
            verified_mixed = verify_mod.inspect_linked_binary(joined_bin, provenance_path=good_mixed)
            self.assertEqual(verified_mixed["provenance"]["status"], "verified_matching_provenance")
            self.assertEqual(
                verified_mixed["provenance"]["verified_link_mode"], "rattle link --unproved --image"
            )

            # A record states more than the files show, so the result says what was checked.
            self.assertIn("mixed_app.unjoined matches unjoined_sha256", verified_mixed["provenance"]["evidence"])
            self.assertIn("unchecked", verified_mixed["provenance"]["scope"])

            def claim(binary: Path, mode: str, status: str, **more: object) -> Path:
                sidecar = t / f"claim-{len(list(t.glob('claim-*.json')))}.json"
                sidecar.write_text(
                    json.dumps(
                        {
                            "output_sha256": verify_mod.sha256_file(binary),
                            "link_mode": mode,
                            "proof_status": status,
                            **more,
                        }
                    ),
                    encoding="utf-8",
                )
                return sidecar

            def refused(binary: Path, sidecar: Path, message: str) -> None:
                with self.assertRaises(RuntimeError) as ctx:
                    verify_mod.inspect_linked_binary(binary, provenance_path=sidecar)
                self.assertIn(message, str(ctx.exception))

            proved = claim(prog, "rattle verdict", "proved_verdict_binary", asm_selection="verified_x86_64_v3_asm")
            skipped = claim(prog, "rattle build --unproved", "skipped_proof_binary")
            verdict, unproved = t / "prog.verdict", t / "prog.unproved"
            axioms = t / "prog.verdict.axioms"

            # Review repro: a sidecar alone, with no `.verdict` beside the binary, proves nothing.
            refused(prog, proved, "its evidence prog.verdict is missing")
            refused(prog, skipped, "its evidence prog.unproved is missing")

            # Review repro: the build's own `.unproved` copy says the proof was skipped.
            shutil.copyfile(prog, unproved)
            refused(prog, proved, "contradicts the matching sibling prog.unproved")
            ok_skipped = verify_mod.inspect_linked_binary(prog, provenance_path=skipped)
            self.assertEqual(ok_skipped["provenance"]["verified_proof_status"], "skipped_proof_binary")
            self.assertIn("prog.unproved is byte-identical to prog", ok_skipped["provenance"]["evidence"])
            self.assertIn("no prog.verdict", ok_skipped["provenance"]["evidence"])

            # Both files beside one binary contradict either claim.
            shutil.copyfile(prog, verdict)
            refused(prog, proved, "contradicts the matching sibling prog.unproved")
            refused(prog, skipped, "contradicts the matching sibling prog.verdict")

            # Review repro: the wrong proof claim for a binary that has its verdict.
            unproved.unlink()
            refused(prog, skipped, "contradicts the matching sibling prog.verdict")
            ok_proved = verify_mod.inspect_linked_binary(prog, provenance_path=proved)
            self.assertEqual(ok_proved["provenance"]["status"], "verified_matching_provenance")
            self.assertEqual(ok_proved["provenance"]["verified_proof_status"], "proved_verdict_binary")
            self.assertEqual(
                ok_proved["provenance"]["evidence"][2:],
                [
                    "prog.verdict is byte-identical to prog",
                    "prog.verdict.axioms lists no axioms",
                    "no prog.unproved",
                    "no prog.unjoined",
                ],
            )

            # A verdict of other bytes, or one that rests on axioms, is no evidence for this claim.
            verdict.write_bytes(prog.read_bytes() + b"\0")
            refused(prog, proved, "sibling prog.verdict digest does not match prog")
            shutil.copyfile(prog, verdict)
            axioms.write_text("Prim.Axiom.lem\n", encoding="utf-8")
            refused(prog, proved, "prog.verdict.axioms lists axioms")
            axioms.write_text("\n", encoding="utf-8")
            verify_mod.inspect_linked_binary(prog, provenance_path=proved)
            axioms.unlink()

            # A joined host image has no verdict, and proof files beside it contradict its record.
            refused(
                prog,
                claim(prog, "rattle verdict", "proved_verdict_binary", unjoined_sha256=unjoined_sha),
                "must not specify unjoined_sha256",
            )
            shutil.copyfile(unjoined_bin, Path(f"{prog}.unjoined"))
            refused(prog, proved, "contradicts the existing sibling prog.unjoined")
            Path(f"{prog}.unjoined").unlink()
            shutil.copyfile(joined_bin, Path(f"{joined_bin}.verdict"))
            refused(joined_bin, good_mixed, "contradicts the matching sibling mixed_app.verdict")
            Path(f"{joined_bin}.verdict").unlink()
            Path(f"{joined_bin}.unproved").write_text("x", encoding="utf-8")
            refused(joined_bin, good_mixed, "contradicts the existing sibling mixed_app.unproved")
            Path(f"{joined_bin}.unproved").unlink()
            verify_mod.inspect_linked_binary(joined_bin, provenance_path=good_mixed)

            # Claims with no evidence that this tool can check are unknown, never accepted.
            for mode, status in (
                ("rattle verdict --image", "proved_verdict_with_axioms"),
                ("rattle verdict", "skipped_proof_binary"),
                ("rattle build --unproved", "proved_verdict_binary"),
                ("rattle verdict", ["proved_verdict_binary"]),
            ):
                refused(prog, claim(prog, mode, status), "contradictory or unknown provenance")
            not_an_object = t / "list.json"
            not_an_object.write_text("[]", encoding="utf-8")
            refused(prog, not_an_object, "not a JSON object")

    def test_fixture_binary_checks_hold_proof_claims_to_sibling_evidence(self) -> None:
        if not shutil.which("cc") or not shutil.which("readelf") or not shutil.which("objdump"):
            self.skipTest("requires cc, readelf and objdump")
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = Path(raw_tmp)
            binary = tmp / "asm_probe_unproved"
            source = tmp / "reference.c"
            source.write_text(
                "#include <stdint.h>\n"
                + self.SCALAR_BODY_C
                + "__attribute__((noinline)) uint32_t sum_bias_u32(uint32_t lhs, uint32_t rhs)"
                + " { return scalar_code(lhs, rhs); }\n"
                + self.HOST_MAIN,
                encoding="utf-8",
            )
            subprocess.run(["cc", "-O1", "-o", str(binary), str(source)], check=True)
            scratch = tmp / "scratch"
            scratch.mkdir()
            target = "//:asm_probe_unproved"
            checked = dict(
                expected_stamp=PROOF_STAMP,
                checked_library={"target": "//:asm_probe_lib", "logic_sha256": "0" * 64},
            )

            with self.assertRaises(RuntimeError) as missing_ctx:
                verify_mod.check_skipped_proof_binary(binary, target, scratch)
            self.assertIn("its evidence asm_probe_unproved.unproved is missing", str(missing_ctx.exception))

            shutil.copyfile(binary, tmp / "asm_probe_unproved.unproved")
            record = verify_mod.check_skipped_proof_binary(binary, target, scratch)
            self.assertEqual(record["proof_kind"], "skipped_proof_binary")
            self.assertEqual(record["asm_evidence"]["status"], "reference")
            self.assertEqual(record["unproved_artifact_sha256"], record["binary_sha256"])

            # The same binary can't be published as proved: its sibling says otherwise, and with a
            # verdict file forged beside it the body that runs is still not the spec's.
            with self.assertRaises(RuntimeError) as contra_ctx:
                verify_mod.check_proved_verdict_binary(binary, target, scratch, **checked)
            self.assertIn("contradicts the matching sibling", str(contra_ctx.exception))
            (tmp / "asm_probe_unproved.unproved").rename(tmp / "asm_probe_unproved.verdict")
            with self.assertRaises(RuntimeError) as body_ctx:
                verify_mod.check_proved_verdict_binary(binary, target, scratch, **checked)
            self.assertIn("no run-time evidence", str(body_ctx.exception))
            self.assertIn("observed reference", str(body_ctx.exception))
            with self.assertRaises(RuntimeError) as verdict_ctx:
                verify_mod.check_skipped_proof_binary(binary, target, scratch)
            self.assertIn("contradicts the matching sibling asm_probe_unproved.verdict", str(verdict_ctx.exception))

    def test_negative_failure_diagnosis_rejects_infra_signals_ice_and_missing_control(self) -> None:
        target = "//negative/mismatch:neg_mismatch"
        real_mismatch_stderr = textwrap.dedent(
            """\
            error: expected type `◌≡◌ {A = ℕ} 324478057 324478056`, but this has type `◌≡◌ {A = ℕ} 324478057 324478057`
              --> negative/mismatch/proofs/Lib.antt:16:44
               |
               = note: computed as far as they go, the two types are `Path ℕ 324478057 324478056` (expected) and `Path ℕ 324478057 324478057` (found)
            found 1 error
            """
        )

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            good_stderr_f = t / "stderr-good"
            good_stderr_f.write_text(real_mismatch_stderr, encoding="utf-8")
            ice_stderr_f = t / "stderr-ice"
            ice_stderr_f.write_text(
                "debug: 324478057 324478056\ninternal compiler error: unexpected panic\n",
                encoding="utf-8",
            )

            theorem_bep = {
                "compiler_flags": ["@rattle//:bootstrapped"],
                "failed_actions": [
                    {
                        "type": "RattleTheorem",
                        "label": target,
                        "success": False,
                        "exit_code": 1,
                        "stderr_uri": good_stderr_f.as_uri(),
                    }
                ],
            }

            # Authentic theorem obligation failure with passing control -> accepted!
            good = verify_mod.diagnose_negative_failure(
                bazel_rc=1,
                bep_info=theorem_bep,
                log_text="ERROR: Build did NOT complete successfully\n",
                expected_target=target,
                control_passed=True,
            )
            self.assertTrue(good["rejected_as_expected"], good["diagnosis_failures"])

            # Missing action-owned stderr MUST fail even when combined log has the mismatch text!
            no_action_stderr = verify_mod.diagnose_negative_failure(
                bazel_rc=1,
                bep_info={
                    "compiler_flags": ["@rattle//:bootstrapped"],
                    "failed_actions": [
                        {
                            "type": "RattleTheorem",
                            "label": target,
                            "success": False,
                            "exit_code": 1,
                        }
                    ],
                },
                log_text=real_mismatch_stderr,
                expected_target=target,
                control_passed=True,
            )
            self.assertFalse(no_action_stderr["rejected_as_expected"])
            self.assertTrue(
                any("action-owned stderr" in r for r in no_action_stderr["diagnosis_failures"]),
                no_action_stderr["diagnosis_failures"],
            )

            # Negative fixture with substituted or missing compiler selection MUST fail!
            for bad_flags in ([], ["//evil:fake"]):
                bad_comp = verify_mod.diagnose_negative_failure(
                    bazel_rc=1,
                    bep_info={**theorem_bep, "compiler_flags": bad_flags},
                    log_text="ERROR: Build did NOT complete successfully\n",
                    expected_target=target,
                    control_passed=True,
                )
                self.assertFalse(bad_comp["rejected_as_expected"], bad_flags)

            # Finding 3 repro: RattleTheorem action exit 137 with bazel_rc=1 MUST fail!
            sigkill_action = verify_mod.diagnose_negative_failure(
                bazel_rc=1,
                bep_info={
                    "failed_actions": [
                        {
                            "type": "RattleTheorem",
                            "label": target,
                            "success": False,
                            "exit_code": 137,
                            "stderr_uri": good_stderr_f.as_uri(),
                        }
                    ]
                },
                log_text="ERROR: Build did NOT complete successfully\n",
                expected_target=target,
                control_passed=True,
            )
            self.assertFalse(sigkill_action["rejected_as_expected"])

            # Finding 3 repro: Bazel return code -9 (SIGKILL) MUST fail!
            neg_signal = verify_mod.diagnose_negative_failure(
                bazel_rc=-9,
                bep_info=theorem_bep,
                log_text=real_mismatch_stderr,
                expected_target=target,
                control_passed=True,
            )
            self.assertFalse(neg_signal["rejected_as_expected"])

            # Finding 3 repro: debug constants + internal compiler error MUST fail!
            ice_failure = verify_mod.diagnose_negative_failure(
                bazel_rc=1,
                bep_info={
                    "failed_actions": [
                        {
                            "type": "RattleTheorem",
                            "label": target,
                            "success": False,
                            "exit_code": 1,
                            "stderr_uri": ice_stderr_f.as_uri(),
                        }
                    ]
                },
                log_text=real_mismatch_stderr,  # even if stale log has mismatch text, action stderr is ICE!
                expected_target=target,
                control_passed=True,
            )
            self.assertFalse(ice_failure["rejected_as_expected"])

            # Missing import / syntax error MUST NOT qualify as expected proof rejection!
            bad_import = verify_mod.diagnose_negative_failure(
                bazel_rc=1,
                bep_info={
                    "failed_actions": [
                        {"type": "RattleTheorem", "label": target, "success": False, "exit_code": 1}
                    ]
                },
                log_text="error: `foo` is not in scope\n",
                expected_target=target,
                control_passed=True,
            )
            self.assertFalse(bad_import["rejected_as_expected"])

            # RattleContracts failure (wrong stage) MUST NOT qualify!
            wrong_stage = verify_mod.diagnose_negative_failure(
                bazel_rc=1,
                bep_info={
                    "failed_actions": [
                        {
                            "type": "RattleContracts",
                            "label": target,
                            "success": False,
                            "exit_code": 1,
                            "stderr_uri": good_stderr_f.as_uri(),
                        }
                    ]
                },
                log_text=real_mismatch_stderr,
                expected_target=target,
                control_passed=True,
            )
            self.assertFalse(wrong_stage["rejected_as_expected"])

            # OOM / signal exit 137 MUST NOT qualify!
            oom = verify_mod.diagnose_negative_failure(
                bazel_rc=137,
                bep_info={"failed_actions": []},
                log_text="Killed\n",
                expected_target=target,
                control_passed=True,
            )
            self.assertFalse(oom["rejected_as_expected"])

            # Empty diagnostic MUST NOT qualify!
            empty = verify_mod.diagnose_negative_failure(
                bazel_rc=1,
                bep_info={
                    "failed_actions": [
                        {"type": "RattleTheorem", "label": target, "success": False, "exit_code": 1}
                    ]
                },
                log_text="",
                expected_target=target,
                control_passed=True,
            )
            self.assertFalse(empty["rejected_as_expected"])

            # Failed positive control MUST NOT qualify!
            no_control = verify_mod.diagnose_negative_failure(
                bazel_rc=1,
                bep_info=theorem_bep,
                log_text=real_mismatch_stderr,
                expected_target=target,
                control_passed=False,
            )
            self.assertFalse(no_control["rejected_as_expected"])

    def test_verify_never_deletes_caller_owned_work_dir_contents(self) -> None:
        source = (RATTLE_TOOLS / "verify").read_text(encoding="utf-8")
        self.assertNotIn("rmtree", source)
        self.assertIn("mkdtemp", source)


if __name__ == "__main__":
    unittest.main()
