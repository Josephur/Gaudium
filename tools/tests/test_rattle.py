"""Offline unit tests for tools/rattle toolchain guards, wrappers, and proof/link classification.

Runs without an OpenRattle installation (including in hosted CI) by constructing
minimal synthetic OpenRattle and non-OpenRattle checkouts in temporary directories.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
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
import importlib.machinery
import importlib.util


def load_verify_module():
    loader = importlib.machinery.SourceFileLoader("rattle_verify", str(RATTLE_TOOLS / "verify"))
    spec = importlib.util.spec_from_loader("rattle_verify", loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


verify_mod = load_verify_module()

FAKE_STD_CRATES = ("core", "os", "access", "heap", "global", "alloc", "std")


def make_fake_checkout(
    base: Path,
    *,
    is_openrattle: bool = True,
    with_stdlib: bool = True,
    stale_stdlib: bool = False,
    dirty_tracked: bool = False,
    compiler_targets: tuple[str, ...] = ("x86_64-linux", "x86_64-windows"),
) -> dict[str, object]:
    """Create a minimal git checkout matching (or violating) OpenRattle identity checks."""
    repo = base / "checkout"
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

    # Initialize git repo and commit the tracked markers.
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
        "exit 0\n",
        encoding="utf-8",
    )
    compiler.chmod(compiler.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    compiler_sha = hashlib.sha256(compiler.read_bytes()).hexdigest()

    # Ensure deterministic mtimes to test stale stdlib detection reliably.
    compiler_mtime = 1_700_000_100
    os.utime(compiler, (compiler_mtime, compiler_mtime))

    if with_stdlib:
        lib_dir = rattle_dir / "bazel-bin" / "library"
        lib_mtime = compiler_mtime - 60 if stale_stdlib else compiler_mtime + 60
        for crate in FAKE_STD_CRATES:
            cdir = lib_dir / crate
            cdir.mkdir(parents=True)
            for ext in identity.STD_EXTENSIONS:
                art = cdir / f"{crate}.{ext}"
                art.write_bytes(f"{crate}.{ext}:fake-artifact\n".encode("utf-8"))
                os.utime(art, (lib_mtime, lib_mtime))

    pin_file = base / "openrattle.pin"
    pin_file.write_text(
        textwrap.dedent(
            f"""\
            fork_repo=https://github.com/openrattleorg/rattle
            source_commit={commit}
            compiler_sha256={compiler_sha}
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
        "pin_file": pin_file,
    }


class OpenRattleIdentityTests(unittest.TestCase):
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

            # Verify both wrapper scripts fail closed too.
            cargo_res = subprocess.run(
                [str(RATTLE_TOOLS / "cargo"), "check"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(cargo_res.returncode, 0)
            self.assertIn("RATTLE_HOME is not set", cargo_res.stderr)

            prove_res = subprocess.run(
                [str(RATTLE_TOOLS / "prove")],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(prove_res.returncode, 0)
            self.assertIn("RATTLE_HOME is not set", prove_res.stderr)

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
            self.assertFalse(report["source"]["override_used"])
            self.assertEqual(report["compiler"]["sha256"], info["compiler_sha"])
            self.assertTrue(report["stdlib"]["present"])
            self.assertNotIn("local_paths_private", report)
            self.assertEqual(local_paths["RATTLE_SOURCE_COMMIT"], info["commit"])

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

    def test_rejects_wrong_commit_and_accepts_explicit_commit_override(self) -> None:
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

            # Legacy Rattle commit prefix must fail closed even when passed via override.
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

    def test_rejects_stale_and_missing_stdlib_in_build_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stale = make_fake_checkout(Path(tmp) / "s", stale_stdlib=True)
            with self.assertRaises(identity.IdentityError) as ctx:
                identity.inspect_toolchain(
                    mode="build",
                    rattle_home_raw=str(stale["rattle_home"]),
                    env={"PATH": os.environ.get("PATH", "")},
                    pin_path=stale["pin_file"],  # type: ignore[arg-type]
                )
            self.assertIn("stale OpenRattle standard library", str(ctx.exception))

            missing = make_fake_checkout(Path(tmp) / "m", with_stdlib=False)
            with self.assertRaises(identity.IdentityError) as ctx2:
                identity.inspect_toolchain(
                    mode="build",
                    rattle_home_raw=str(missing["rattle_home"]),
                    env={"PATH": os.environ.get("PATH", "")},
                    pin_path=missing["pin_file"],  # type: ignore[arg-type]
                )
            self.assertIn("missing built OpenRattle standard library", str(ctx2.exception))

            # Prove mode does not require prebuilt bazel-bin/library artifacts.
            report, _ = identity.inspect_toolchain(
                mode="prove",
                rattle_home_raw=str(missing["rattle_home"]),
                env={"PATH": os.environ.get("PATH", "")},
                pin_path=missing["pin_file"],  # type: ignore[arg-type]
            )
            self.assertFalse(report["stdlib"]["present"])


class JoinCcWrapperTests(unittest.TestCase):
    def test_handles_non_first_response_file_and_fails_closed_on_join_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            out_dir = t / "rattle_out"
            out_dir.mkdir()
            target_bin = t / "demo_prog"

            # Fake cc that creates an output containing `.rattle.imports` when given `-o`.
            fake_cc = t / "fake_cc.py"
            fake_cc.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env python3
                    import shlex, sys
                    from pathlib import Path
                    tokens = []
                    for a in sys.argv[1:]:
                        if a.startswith("@"):
                            tokens.extend(shlex.split(Path(a[1:]).read_text()))
                        else:
                            tokens.append(a)
                    out = None
                    for i, tok in enumerate(tokens):
                        if tok == "-o" and i + 1 < len(tokens):
                            out = tokens[i + 1]
                    assert out is not None
                    Path(out).write_bytes(b"ELF_STUB .rattle.imports STUB")
                    """
                ),
                encoding="utf-8",
            )
            fake_cc.chmod(0o755)

            # Fake rattle compiler that records link args and writes joined binary (or fails).
            fake_rattle = t / "fake_rattle.py"
            fake_rattle.write_text(
                textwrap.dedent(
                    """\
                    #!/usr/bin/env python3
                    import os, sys
                    from pathlib import Path
                    if os.environ.get("FAIL_JOIN") == "1":
                        sys.stderr.write("simulated join failure\\n")
                        sys.exit(9)
                    out = sys.argv[sys.argv.index("--output") + 1]
                    Path(out).write_bytes(b"JOINED_BINARY:" + " ".join(sys.argv[1:]).encode())
                    """
                ),
                encoding="utf-8",
            )
            fake_rattle.chmod(0o755)

            resp = t / "linker.rsp"
            resp.write_text(f'"-o" "{target_bin}" "foo.o"\n', encoding="utf-8")

            # Use a PATH without readelf so join-cc falls back to grep on our tiny stub.
            minimal_bin = t / "minbin"
            minimal_bin.mkdir()
            for tool in ("python3", "grep", "mv", "rm", "mkdir", "flock", "dirname", "readlink", "cat", "sh"):
                found = subprocess.run(["which", tool], capture_output=True, text=True, check=False).stdout.strip()
                if found:
                    os.symlink(found, minimal_bin / tool)

            env = {
                "PATH": str(minimal_bin),
                "RATTLE_CC": str(fake_cc),
                "RATTLE_COMPILER": str(fake_rattle),
                "RATTLE_OBJECTS": "core.rto gaudium_rt.rto",
                "GAUDIUM_RATTLE_OUT": str(out_dir),
            }

            # Response file is the SECOND argument (after `-m64`).
            ok = subprocess.run(
                [str(RATTLE_TOOLS / "join-cc"), "-m64", f"@{resp}"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertTrue(target_bin.is_file())
            self.assertTrue(Path(f"{target_bin}.unjoined").is_file())
            content = target_bin.read_text(encoding="utf-8")
            self.assertIn("link --unproved", content)
            self.assertIn(str(target_bin), (out_dir / "programs").read_text(encoding="utf-8"))

            # Now simulate join failure: must fail closed and NOT leave an unjoined target_bin.
            target_bin2 = t / "demo_fail"
            resp2 = t / "linker2.rsp"
            resp2.write_text(f'"-o" "{target_bin2}"\n', encoding="utf-8")
            fail = subprocess.run(
                [str(RATTLE_TOOLS / "join-cc"), "-m64", f"@{resp2}"],
                env={**env, "FAIL_JOIN": "1"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(fail.returncode, 0)
            self.assertIn("link --unproved --image", fail.stderr)
            self.assertFalse(target_bin2.exists())


class DisassemblyAndTheoremTests(unittest.TestCase):
    def test_distinguishes_verified_avx2_asm_from_scalar_reference(self) -> None:
        proved_disasm = textwrap.dedent(
            """\
            0000000000401200 <asm_probe_lib::add_delta_u32>:
              401200: c5 f9 6e ca          vmovd  %edx,%xmm1
              401204: c4 e2 7d 58 c9       vpbroadcastd %xmm1,%ymm1
              401209: c5 f5 fe 04 87       vpaddd (%rdi,%rax,4),%ymm1,%ymm0
              40120e: c5 f8 77             vzeroupper
              401211: c3                   ret
            """
        )
        unproved_disasm = textwrap.dedent(
            """\
            0000000000401200 <asm_probe_lib::add_delta_u32>:
              401200: 01 14 87             add    %edx,(%rdi,%rax,4)
              401203: 48 ff c0             inc    %rax
              401206: c3                   ret
            """
        )
        proved = verify_mod.classify_disassembly(
            verify_mod.parse_objdump_functions(proved_disasm), ("add_delta_u32",)
        )
        unproved = verify_mod.classify_disassembly(
            verify_mod.parse_objdump_functions(unproved_disasm), ("add_delta_u32",)
        )
        self.assertTrue(proved["asm_selected"])
        self.assertEqual(proved["executed_body"], "verified_x86_64_v3_asm")
        self.assertGreater(proved["inspected_instruction_count"], 0)
        self.assertFalse(unproved["asm_selected"])
        self.assertEqual(unproved["executed_body"], "reference")
        self.assertGreater(unproved["inspected_instruction_count"], 0)

        # Missing symbols must never masquerade as a verified reference check.
        empty = verify_mod.classify_disassembly(
            verify_mod.parse_objdump_functions(unproved_disasm), ("nonexistent_symbol",)
        )
        self.assertEqual(empty["inspected_instruction_count"], 0)
        self.assertEqual(empty["executed_body"], "uninspected_no_matching_symbols")

    def test_elf_link_mode_classification_keeps_modes_distinct(self) -> None:
        self.assertEqual(
            verify_mod.classify_elf_link_mode([".text", ".rattle.imports", ".rattle.text"]),
            ("rattle link --unproved --image", "unproved_mixed_host_link"),
        )
        self.assertEqual(
            verify_mod.classify_elf_link_mode([".text", ".rattle.imports"]),
            ("unjoined_rattle_imports_only", "unjoined_invalid"),
        )
        self.assertEqual(
            verify_mod.classify_elf_link_mode([".text", ".rattle.text"]),
            ("rattle_standalone_binary", "requires_external_verdict_provenance"),
        )
        self.assertEqual(
            verify_mod.classify_elf_link_mode([".text", ".rodata"]),
            ("plain_host_no_rattle", "not_rattle"),
        )

    def test_theorem_parser_counts_claims_and_flags_axioms(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            thm = Path(tmp) / "sample.theorem"
            thm.write_bytes(
                b'{"axiom":false,"determined":true,"kernel":{"mod":"Rattle.demo.crate-link-claims.foo"},"kind":"def","name":"add_delta_u32"}\n'
                b'{"axiom":true,"determined":false,"kernel":{"mod":"Rattle.demo.crate-link-claims.bar"},"kind":"axiom","name":"sneaky_axiom"}\n'
                b"--@ axioms [Prim.Axiom.lem]\n"
            )
            parsed = verify_mod.parse_theorem(thm)
            self.assertEqual(parsed["proved_claims"], 2)
            self.assertEqual(len(parsed["item_axioms"]), 1)
            self.assertEqual(parsed["listed_axioms"], ["Prim.Axiom.lem"])


class ProveWrapperTests(unittest.TestCase):
    def _run_prove(self, base: Path, bazel_script: str) -> tuple[subprocess.CompletedProcess[str], Path]:
        info = make_fake_checkout(base / "tc", with_stdlib=False)
        fake_bazel = base / "fake_bazel.sh"
        fake_bazel.write_text(bazel_script, encoding="utf-8")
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

    def test_prove_rejects_skipped_build_without_theorem_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc, report_file = self._run_prove(
                Path(tmp),
                "#!/bin/sh\necho 'INFO: Build completed successfully, 1 total action'\nexit 0\n",
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("no non-empty .theorem artifact", proc.stderr)
            report = json.loads(report_file.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["proof_kind"], "library_theorem_only")
            self.assertFalse(report["produces_executable"])

    def test_prove_rejects_theorem_with_axioms_and_accepts_clean_library_theorem(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            out_dir = t / "out"
            out_dir.mkdir()
            typing_f = out_dir / "gaudium_rt.typing"
            theorem_f = out_dir / "gaudium_rt.theorem"
            typing_f.write_text("checked\n", encoding="utf-8")
            theorem_f.write_bytes(
                b'{"axiom":false,"determined":true,"kernel":{"mod":"Rattle.gaudium_rt.crate-link-claims.a"},"kind":"def","name":"ok"}\n'
                b"--@ axioms [Prim.Axiom.lem]\n"
            )
            script = f"#!/bin/sh\necho '  {typing_f}'\nexit 0\n"
            bad_proc, bad_report_path = self._run_prove(t / "bad", script)
            self.assertNotEqual(bad_proc.returncode, 0)
            self.assertIn("unexpected axioms", bad_proc.stderr)
            bad_report = json.loads(bad_report_path.read_text(encoding="utf-8"))
            self.assertEqual(bad_report["status"], "failed")

            theorem_f.write_bytes(
                b'{"axiom":false,"determined":true,"kernel":{"mod":"Rattle.gaudium_rt.crate-link-claims.a"},"kind":"def","name":"ok"}\n'
            )
            good_proc, good_report_path = self._run_prove(t / "good", script)
            self.assertEqual(good_proc.returncode, 0, good_proc.stderr)
            self.assertIn("0 open goals", good_proc.stdout)
            self.assertIn("proof_kind=library_theorem_only", good_proc.stdout)
            good_report = json.loads(good_report_path.read_text(encoding="utf-8"))
            self.assertEqual(good_report["status"], "passed")
            self.assertEqual(good_report["proof_kind"], "library_theorem_only")
            self.assertFalse(good_report["produces_executable"])
            self.assertFalse(good_report["certifies_unproved_mixed_host_binary"])
            self.assertEqual(good_report["theorem"]["proved_claims"], 1)


if __name__ == "__main__":
    unittest.main()
