"""Offline unit tests for tools/rattle toolchain guards, wrappers, and proof/link verification.

Runs without an OpenRattle installation (including in hosted CI) by constructing
minimal synthetic checkouts, real tiny ELF files via system cc, and structured
Bazel BEP events in temporary directories.
"""

from __future__ import annotations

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

    def test_cargo_wrapper_cache_digest_table_space_and_missing_unjoined_relink(self) -> None:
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

            # Run 4: seed two recorded binaries — one WITH `.unjoined`, one MISSING `.unjoined` —
            # then change RATTLE_TABLE_SPACE -> must invalidate cache, rejoin the first with the
            # new table space, and REMOVE the stale second binary (never silently skipping it!).
            bin_ok = t / "bin ok"
            bin_stale = t / "bin missing unjoined"
            bin_ok.write_bytes(b"old-joined-ok")
            Path(f"{bin_ok}.unjoined").write_bytes(b"unjoined-ok")
            bin_stale.write_bytes(b"stale-joined")
            (out_rattle / "programs").write_text(f"{bin_ok}\n{bin_stale}\n", encoding="utf-8")

            r4 = subprocess.run(
                [str(RATTLE_TOOLS / "cargo"), "check"],
                env={**base_env, "RATTLE_TABLE_SPACE": "16777216"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r4.returncode, 0, r4.stderr)
            self.assertEqual(compile_log.read_text().count("object:"), 3)
            self.assertTrue(bin_ok.is_file())
            self.assertFalse(bin_stale.exists())
            self.assertIn("removing stale binary missing .unjoined sibling", r4.stderr)

            ident = json.loads((out_rattle / "build-identity.json").read_text(encoding="utf-8"))
            self.assertEqual(ident["library_build"]["table_space_bytes"], 16777216)
            ok_prov = json.loads(Path(f"{bin_ok}.rattle-link.json").read_text(encoding="utf-8"))
            self.assertEqual(ok_prov["table_space_bytes"], 16777216)
            self.assertEqual(ok_prov["output_sha256"], verify_mod.sha256_file(bin_ok))


class ProveWrapperTests(unittest.TestCase):
    def _run_prove_with_bep(
        self,
        base: Path,
        bep_events: list[dict],
        *,
        stdout_lines: list[str] | None = None,
        bazel_rc: int = 0,
    ) -> tuple[subprocess.CompletedProcess[str], Path]:
        info = make_fake_checkout(base / "tc", with_stdlib=False)
        bep_src = base / "bep_template.json"
        write_bep(bep_src, bep_events)

        fake_bazel = base / "fake_bazel.py"
        out_text = "\n".join(stdout_lines or [])
        fake_bazel.write_text(
            "#!/usr/bin/env python3\n"
            "import shutil, sys\n"
            "from pathlib import Path\n"
            "for a in sys.argv[1:]:\n"
            '    if a.startswith("--build_event_json_file="):\n'
            f'        shutil.copyfile({str(bep_src)!r}, a.split("=", 1)[1])\n'
            f"print({out_text!r})\n"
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
        }
        proc = subprocess.run(
            [str(RATTLE_TOOLS / "prove"), str(proofs_dir / "test.log")],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc, report_file

    def _make_proof_envelope(
        self,
        head_payload: bytes,
        tail_payload: bytes,
        *,
        stamp: str = "6748f09237550c7e",
    ) -> bytes:
        assert len(tail_payload) >= 16
        header = f"rattle {stamp} proof\n".encode("ascii")
        head_trailer = bytes([16]) + tail_payload[:16] + b"\x00" * 8
        head = header + head_payload + head_trailer
        return head + tail_payload + struct.pack("<Q", len(tail_payload))

    def _make_claim_bytes(
        self,
        crate: str,
        count: int,
        axiom: bool = False,
        *,
        include_typing_checked: bool = False,
        tail_salt: bytes = b"shared-interface-tail-checksum-bytes-0123456789",
        extra_tail: bytes = b"",
        stamp: str = "6748f09237550c7e",
    ) -> bytes:
        prefix = f"Rattle-{crate}-crate-link"
        checked_mods = [prefix, prefix + "-claims"]
        if include_typing_checked:
            checked_mods.append(f"Rattle-{crate}-crate-typing")
        head_lines = [
            json.dumps({"checked": checked_mods, "read": []}, separators=(",", ":")),
            json.dumps(
                {"axiom": False, "kernel": {"sealed": prefix + ".theorem"}, "kind": "def", "name": "theorem"},
                separators=(",", ":"),
            ),
            "--@ holes []",
            "--@ axioms []",
        ]
        for i in range(count):
            head_lines.append(
                json.dumps(
                    {"axiom": axiom, "kernel": {"def": prefix + f"-claims.m{i}"}, "kind": "def", "name": f"fn_{i}"},
                    separators=(",", ":"),
                )
            )
        head_payload = ("\n".join(head_lines) + "\n").encode("utf-8")
        tail_payload = tail_salt + extra_tail
        return self._make_proof_envelope(head_payload, tail_payload, stamp=stamp)

    def _write_bound_pair(
        self,
        directory: Path,
        crate: str,
        count: int,
        *,
        axiom: bool = False,
        extra_head_tail: bytes = b"",
    ) -> tuple[Path, Path]:
        salt = f"tail-{crate}-{count:04d}-0123456789abcdef".encode("utf-8") + (b"x" * 1200)
        typing_f = directory / f"{crate}.typing"
        theorem_f = directory / f"{crate}.theorem"
        theorem_f.write_bytes(
            self._make_claim_bytes(
                crate, count, axiom=axiom, include_typing_checked=False, tail_salt=salt, extra_tail=extra_head_tail
            )
        )
        typing_f.write_bytes(
            self._make_claim_bytes(
                crate, count, axiom=axiom, include_typing_checked=True, tail_salt=salt, extra_tail=extra_head_tail
            )
        )
        return typing_f, theorem_f

    def test_sealed_library_envelope_truncation_and_typing_binding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            typing_f, theorem = self._write_bound_pair(t, "probe", 0)
            report = verify_mod.parse_theorem(theorem, "probe")
            self.assertTrue(report["sealed_link_theorem"])
            self.assertTrue(report["envelope_complete"])
            self.assertEqual(report["proved_claims"], 0)
            self.assertFalse(verify_mod.parse_theorem(theorem, "dependency")["sealed_link_theorem"])

            bound = theorem_mod.parse_checked_library_proof(theorem, typing_f, "probe")
            self.assertTrue(bound["typing_bound_to_theorem"])
            self.assertTrue(bound["typing_module_checked"])

            # Truncating 1,000 bytes (or even 1 byte) from theorem MUST fail closed!
            full_bytes = theorem.read_bytes()
            for drop in (1000, 1):
                trunc = t / f"trunc_{drop}.theorem"
                trunc.write_bytes(full_bytes[:-drop])
                with self.assertRaises(ValueError):
                    verify_mod.parse_theorem(trunc, "probe")

            # Unbound typing (different interface tail, missing typing module, or dummy text) MUST fail!
            dummy_typing = t / "dummy.typing"
            dummy_typing.write_text("checked\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                theorem_mod.parse_checked_library_proof(theorem, dummy_typing, "probe")

            other_tail_typing = t / "other_tail.typing"
            other_tail_typing.write_bytes(
                self._make_claim_bytes(
                    "probe",
                    0,
                    include_typing_checked=True,
                    tail_salt=b"DIFFERENT-TAIL-0123456789abcdef" + b"y" * 64,
                )
            )
            with self.assertRaises(ValueError) as tail_ctx:
                theorem_mod.parse_checked_library_proof(theorem, other_tail_typing, "probe")
            self.assertIn("interface tail mismatch", str(tail_ctx.exception))

            # Theorem itself passed as typing (lacks Rattle-probe-crate-typing) MUST fail!
            with self.assertRaises(ValueError) as mod_ctx:
                theorem_mod.parse_checked_library_proof(theorem, theorem, "probe")
            self.assertIn("Rattle-probe-crate-typing", str(mod_ctx.exception))

            # Missing checked line or unsealed def still fails sealed_link_theorem.
            raw_head = (
                json.dumps(
                    {"axiom": False, "kernel": {"def": "Rattle-probe-crate-link.theorem"}, "kind": "def", "name": "theorem"},
                    separators=(",", ":"),
                )
                + "\n"
            ).encode()
            unsealed = self._make_proof_envelope(raw_head, b"0123456789abcdef" * 2)
            theorem.write_bytes(unsealed)
            self.assertFalse(verify_mod.parse_theorem(theorem, "probe")["sealed_link_theorem"])

            # The pinned compiler splits a large library's claims into pieces.
            split_head = (
                json.dumps({"checked": ["Rattle-probe-crate-link", "Rattle-probe-crate-link-claims"], "read": []}, separators=(",", ":"))
                + "\n"
                + json.dumps({"axiom": False, "kernel": {"sealed": "Rattle-probe-crate-link.theorem"}, "kind": "def", "name": "theorem"}, separators=(",", ":"))
                + "\n"
                + json.dumps({"axiom": False, "kernel": {"def": "Rattle-probe-crate-link-claims-'.piece'0_0_0_1.start-0176744fec745275"}, "kind": "def", "name": "fn_0"}, separators=(",", ":"))
                + "\n"
                + json.dumps({"axiom": False, "kernel": {"def": "Rattle-probe_extra-crate-link-claims.m0"}, "kind": "def", "name": "fn_other"}, separators=(",", ":"))
                + "\n"
            ).encode()
            theorem.write_bytes(self._make_proof_envelope(split_head, b"0123456789abcdef" * 2))
            report = verify_mod.parse_theorem(theorem, "probe")
            self.assertEqual((report["proved_claims"], report["other_crate_claims"]), (1, 1))

            # Axioms and holes inside valid envelope are detected.
            ax_hole_thm = self._make_claim_bytes("probe", 1, axiom=True, extra_tail=b"\n--@ holes [open]\n")
            theorem.write_bytes(ax_hole_thm)
            report = verify_mod.parse_theorem(theorem, "probe")
            self.assertEqual((report["axioms_count"], report["hole_lists"]), (1, 1))
            self.assertEqual(report["proved_claims"], 0)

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
                            {"uri": core_typing.as_uri()},
                            {"uri": gaudium_typing.as_uri()},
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
            (bin_dir / "gaudium_rt.theorem").write_bytes(self._make_claim_bytes("gaudium_rt", 10))

            events = [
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
            salt = b"wrong-crate-salt-0123456789abcdef" * 4
            theorem_f.write_bytes(self._make_claim_bytes("core", 50, tail_salt=salt))
            typing_f.write_bytes(
                self._make_claim_bytes("core", 50, include_typing_checked=True, tail_salt=salt)
            )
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
                bin_dir, "gaudium_rt", 3, extra_head_tail=b"\n--@ axioms [Prim.Axiom.lem]\n"
            )
            p_ax, _ = self._run_prove_with_bep(t / "ax", events)
            self.assertNotEqual(p_ax.returncode, 0)
            self.assertIn("unexpected axioms", p_ax.stderr)


class DisassemblyNegativeAndElfTests(unittest.TestCase):
    def test_reachable_ordered_disassembly_rejects_dead_inline_asm_wrappers_and_split(self) -> None:
        good_avx2 = textwrap.dedent(
            """\
            0000000000401000 <asm_probe_proved::main>:
              401000: e8 fb 00 00 00       call   401100 <asm_probe_lib::sum_bias_u32>
              401005: c3                   ret
            0000000000401100 <asm_probe_lib::sum_bias_u32>:
              401100: b9 68 24 57 13       mov    $0x13572468,%ecx
              401105: c5 f9 6e c7          vmovd  %edi,%xmm0
              401109: c5 f9 6e ce          vmovd  %esi,%xmm1
              40110d: c5 f9 6e d1          vmovd  %ecx,%xmm2
              401111: c5 fd fe c1          vpaddd %ymm1,%ymm0,%ymm0
              401115: c5 fd fe c2          vpaddd %ymm2,%ymm0,%ymm0
              401119: c5 f9 7e c0          vmovd  %xmm0,%eax
              40111d: c5 f8 77             vzeroupper
              401120: c3                   ret
            """
        )
        res_asm = verify_mod.classify_reachable_implementation(
            verify_mod.parse_objdump_functions(good_avx2),
            entry_symbols=("asm_probe_proved::main",),
            impl_substrings=("sum_bias_u32",),
        )
        self.assertEqual(res_asm["status"], "verified_x86_64_v3_asm")
        self.assertTrue(res_asm["asm_selected"])

        # Caller using vector instructions (e.g., formatting output) does not taint impl check.
        caller = verify_mod.parse_objdump_functions(good_avx2)
        caller["funcs"][0]["insns"].insert(
            0, {"addr": 0x400FFD, "bytes": b"\xc5\xf8\x77", "text": "vzeroupper"}
        )
        self.assertTrue(
            verify_mod.classify_reachable_implementation(
                caller,
                entry_symbols=("asm_probe_proved::main",),
                impl_substrings=("sum_bias_u32",),
            )["asm_selected"]
        )

        # Finding 2 repro: real AVX2 body prefixed with scalar `lea` + `ret` MUST NOT certify AVX2!
        scalar_prefix_dead_avx2 = textwrap.dedent(
            """\
            0000000000401000 <asm_probe_proved::main>:
              401000: e8 fb 00 00 00       call   401100 <asm_probe_lib::sum_bias_u32>
              401005: c3                   ret
            0000000000401100 <asm_probe_lib::sum_bias_u32>:
              401100: 8d 84 37 68 24 57 13 lea    0x13572468(%rdi,%rsi,1),%eax
              401107: c3                   ret
              401108: b9 68 24 57 13       mov    $0x13572468,%ecx
              40110d: c5 f9 6e c7          vmovd  %edi,%xmm0
              401111: c5 f9 6e ce          vmovd  %esi,%xmm1
              401115: c5 f9 6e d1          vmovd  %ecx,%xmm2
              401119: c5 fd fe c1          vpaddd %ymm1,%ymm0,%ymm0
              40111d: c5 fd fe c2          vpaddd %ymm2,%ymm0,%ymm0
              401121: c5 f9 7e c0          vmovd  %xmm0,%eax
              401125: c5 f8 77             vzeroupper
              401128: c3                   ret
            """
        )
        res_dead_inline = verify_mod.classify_reachable_implementation(
            verify_mod.parse_objdump_functions(scalar_prefix_dead_avx2),
            entry_symbols=("asm_probe_proved::main",),
            impl_substrings=("sum_bias_u32",),
        )
        self.assertEqual(res_dead_inline["status"], "reference")
        self.assertFalse(res_dead_inline["asm_selected"])

        # Early `xor %eax,%eax; ret` before dead AVX2 MUST fail closed as unknown!
        early_ret_dead_avx2 = textwrap.dedent(
            """\
            0000000000401000 <asm_probe_proved::main>:
              401000: e8 fb 00 00 00       call   401100 <asm_probe_lib::sum_bias_u32>
              401005: c3                   ret
            0000000000401100 <asm_probe_lib::sum_bias_u32>:
              401100: 31 c0                xor    %eax,%eax
              401102: c3                   ret
              401103: b9 68 24 57 13       mov    $0x13572468,%ecx
              401108: c5 f9 6e c7          vmovd  %edi,%xmm0
              40110c: c5 f9 6e ce          vmovd  %esi,%xmm1
              401110: c5 f9 6e d1          vmovd  %ecx,%xmm2
              401114: c5 fd fe c1          vpaddd %ymm1,%ymm0,%ymm0
              401118: c5 fd fe c2          vpaddd %ymm2,%ymm0,%ymm0
              40111c: c5 f9 7e c0          vmovd  %xmm0,%eax
              401120: c5 f8 77             vzeroupper
              401123: c3                   ret
            """
        )
        res_early_ret = verify_mod.classify_reachable_implementation(
            verify_mod.parse_objdump_functions(early_ret_dead_avx2),
            entry_symbols=("asm_probe_proved::main",),
            impl_substrings=("sum_bias_u32",),
        )
        self.assertEqual(res_early_ret["status"], "unknown_no_positive_evidence")
        self.assertFalse(res_early_ret["asm_selected"])

        # Conditional bypass around AVX2 to scalar reference MUST fail closed as ambiguous!
        cond_bypass = textwrap.dedent(
            """\
            0000000000401000 <asm_probe_proved::main>:
              401000: e8 fb 00 00 00       call   401100 <asm_probe_lib::sum_bias_u32>
              401005: c3                   ret
            0000000000401100 <asm_probe_lib::sum_bias_u32>:
              401100: 85 ff                test   %edi,%edi
              401102: 74 21                je     401125 <asm_probe_lib::sum_bias_u32+0x25>
              401104: b9 68 24 57 13       mov    $0x13572468,%ecx
              401109: c5 f9 6e c7          vmovd  %edi,%xmm0
              40110d: c5 f9 6e ce          vmovd  %esi,%xmm1
              401111: c5 f9 6e d1          vmovd  %ecx,%xmm2
              401115: c5 fd fe c1          vpaddd %ymm1,%ymm0,%ymm0
              401119: c5 fd fe c2          vpaddd %ymm2,%ymm0,%ymm0
              40111d: c5 f9 7e c0          vmovd  %xmm0,%eax
              401121: c5 f8 77             vzeroupper
              401124: c3                   ret
              401125: 8d 84 37 68 24 57 13 lea    0x13572468(%rdi,%rsi,1),%eax
              40112c: c3                   ret
            """
        )
        res_cond = verify_mod.classify_reachable_implementation(
            verify_mod.parse_objdump_functions(cond_bypass),
            entry_symbols=("asm_probe_proved::main",),
            impl_substrings=("sum_bias_u32",),
        )
        self.assertEqual(res_cond["status"], "unknown_ambiguous")
        self.assertFalse(res_cond["asm_selected"])

        # Finding 2 repro: real mixed-host call chain starting strictly from `main` through
        # `.rattle.imports` PC-relative trampoline and `_enter` continuation.
        # Slot at 0x11f1 holds int64_t 0x805f -> 0x11f1 + 0x805f = 0x9250.
        slot_bytes = struct.pack("<q", 0x9250 - 0x11F1)
        slot_hex = " ".join(f"{b:02x}" for b in slot_bytes)
        mixed_host_real_chain = textwrap.dedent(
            f"""\
            0000000000001050 <main>:
              1050: e8 90 01 00 00       call   11e5 <gaudium_asm_probe_sum_bias>
              1055: c3                   ret
            00000000000011e5 <gaudium_asm_probe_sum_bias>:
              11e5: 48 8d 05 05 00 00 00 lea    0x5(%rip),%rax        # 11f1 <gaudium_asm_probe_sum_bias+0xc>
              11ec: 48 03 00             add    (%rax),%rax
              11ef: ff e0                jmp    *%rax
              11f1: {slot_hex}           .byte  0x0
            0000000000009050 <asm_probe_lib::sum_bias_u32>:
              9050: 8d 84 37 68 24 57 13 lea    0x13572468(%rdi,%rsi,1),%eax
              9057: c3                   ret
            0000000000009060 <asm_probe_mixed::gaudium_asm_probe_sum_bias>:
              9060: e9 eb ff ff ff       jmp    9050 <asm_probe_lib::sum_bias_u32>
            00000000000090c0 <asm_probe_mixed::gaudium_asm_probe_sum_bias::adapter>:
              90c0: 4c 8d 1d 05 00 00 00 lea    0x5(%rip),%r11        # 90cc <asm_probe_mixed::gaudium_asm_probe_sum_bias::adapter+0xc>
              90c7: e9 34 00 00 00       jmp    9100 <_enter>
              90cc: e8 8f ff ff ff       call   9060 <asm_probe_mixed::gaudium_asm_probe_sum_bias>
              90d1: c3                   ret
            0000000000009100 <_enter>:
              9100: 41 ff e3             jmp    *%r11
            0000000000009250 <export gaudium_asm_probe_sum_bias>:
              9250: e9 6b fe ff ff       jmp    90c0 <asm_probe_mixed::gaudium_asm_probe_sum_bias::adapter>
            """
        )
        res_mixed = verify_mod.classify_reachable_implementation(
            verify_mod.parse_objdump_functions(mixed_host_real_chain),
            entry_symbols=("main",),
            impl_substrings=("sum_bias_u32", "gaudium_asm_probe_sum_bias"),
        )
        self.assertEqual(res_mixed["status"], "reference")
        self.assertFalse(res_mixed["asm_selected"])
        self.assertEqual(res_mixed["entry_symbols"], ["main"])

        # Unresolved C dispatch from `main` MUST fail closed even when `sum_bias_u32` exists elsewhere!
        broken_c_dispatch = textwrap.dedent(
            """\
            0000000000001050 <main>:
              1050: ff d0                call   *%rax
              1052: c3                   ret
            0000000000009050 <asm_probe_lib::sum_bias_u32>:
              9050: 8d 84 37 68 24 57 13 lea    0x13572468(%rdi,%rsi,1),%eax
              9057: c3                   ret
            0000000000009250 <export gaudium_asm_probe_sum_bias>:
              9250: e9 fb fd ff ff       jmp    9050 <asm_probe_lib::sum_bias_u32>
            """
        )
        res_broken_c = verify_mod.classify_reachable_implementation(
            verify_mod.parse_objdump_functions(broken_c_dispatch),
            entry_symbols=("main",),
            impl_substrings=("sum_bias_u32", "gaudium_asm_probe_sum_bias"),
        )
        self.assertEqual(res_broken_c["status"], "unknown_unresolved_wrapper")
        self.assertFalse(res_broken_c["asm_selected"])

        # Wrapper-only jump to unresolved target MUST be unknown (not reference!).
        wrapper_only = textwrap.dedent(
            """\
            0000000000401000 <gaudium_asm_probe_sum_bias>:
              401000: ff e0                jmp    *%rax
            """
        )
        res_wrap = verify_mod.classify_reachable_implementation(
            verify_mod.parse_objdump_functions(wrapper_only),
            entry_symbols=("gaudium_asm_probe_sum_bias",),
            impl_substrings=("sum_bias_u32", "gaudium_asm_probe_sum_bias"),
        )
        self.assertEqual(res_wrap["status"], "unknown_unresolved_wrapper")

        # Split signature spread across two functions MUST fail closed!
        split_sig = textwrap.dedent(
            """\
            0000000000401000 <asm_probe_proved::main>:
              401000: e8 fb 00 00 00       call   401100 <asm_probe_lib::sum_bias_u32_a>
              401005: e8 06 01 00 00       call   401110 <asm_probe_lib::sum_bias_u32_b>
              40100a: c3                   ret
            0000000000401100 <asm_probe_lib::sum_bias_u32_a>:
              401100: c5 f9 6e c7          vmovd  %edi,%xmm0
              401104: c5 fd fe c1          vpaddd %ymm1,%ymm0,%ymm0
              401108: c3                   ret
            0000000000401110 <asm_probe_lib::sum_bias_u32_b>:
              401110: c5 f8 77             vzeroupper
              401113: c3                   ret
            """
        )
        res_split = verify_mod.classify_reachable_implementation(
            verify_mod.parse_objdump_functions(split_sig),
            entry_symbols=("asm_probe_proved::main",),
            impl_substrings=("sum_bias_u32",),
        )
        self.assertEqual(res_split["status"], "unknown_partial_asm_signature")
        self.assertFalse(res_split["asm_selected"])

        # Dead/unreachable AVX2 function not called from main MUST NOT certify asm!
        dead_code = textwrap.dedent(
            """\
            0000000000401000 <asm_probe_proved::main>:
              401000: 31 c0                xor    %eax,%eax
              401002: c3                   ret
            0000000000401100 <asm_probe_lib::sum_bias_u32>:
              401100: b9 68 24 57 13       mov    $0x13572468,%ecx
              401105: c5 f9 6e c7          vmovd  %edi,%xmm0
              401109: c5 f9 6e ce          vmovd  %esi,%xmm1
              40110d: c5 f9 6e d1          vmovd  %ecx,%xmm2
              401111: c5 fd fe c1          vpaddd %ymm1,%ymm0,%ymm0
              401115: c5 fd fe c2          vpaddd %ymm2,%ymm0,%ymm0
              401119: c5 f9 7e c0          vmovd  %xmm0,%eax
              40111d: c5 f8 77             vzeroupper
              401120: c3                   ret
            """
        )
        res_dead = verify_mod.classify_reachable_implementation(
            verify_mod.parse_objdump_functions(dead_code),
            entry_symbols=("asm_probe_proved::main",),
            impl_substrings=("sum_bias_u32",),
        )
        self.assertEqual(res_dead["status"], "unknown_unreachable_only")
        self.assertFalse(res_dead["asm_selected"])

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

            # Exact matching standalone verdict provenance on plain `.text` binary passes!
            good_verdict = t / "good_verdict.json"
            good_verdict.write_text(
                json.dumps(
                    {
                        "output_sha256": verify_mod.sha256_file(prog),
                        "link_mode": "rattle verdict",
                        "proof_status": "proved_verdict_binary",
                        "asm_selection": "verified_x86_64_v3_asm",
                    }
                ),
                encoding="utf-8",
            )
            verified_verdict = verify_mod.inspect_linked_binary(prog, provenance_path=good_verdict)
            self.assertEqual(verified_verdict["provenance"]["status"], "verified_matching_provenance")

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
                "failed_actions": [
                    {
                        "type": "RattleTheorem",
                        "label": target,
                        "success": False,
                        "exit_code": 1,
                        "stderr_uri": good_stderr_f.as_uri(),
                    }
                ]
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
