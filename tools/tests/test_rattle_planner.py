"""Offline unit tests for tools/rattle/planner, the builds and checks of the Direct planner program.

They run without an OpenRattle installation: the synthetic checkout of test_rattle stands in for
the pinned one, with a compiler that records how it was called.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

from test_rattle import RATTLE_TOOLS, REPO_ROOT, make_fake_checkout, verify_mod

PLANNER = RATTLE_TOOLS / "planner"
CRATE = REPO_ROOT / "gaudium" / "rattle" / "planner"
ENGINE = REPO_ROOT / "gaudium" / "src" / "engine"
LINKS = {
    "direct_prompt.rs": ENGINE / "direct_prompt.rs",
    "direct_order.rs": ENGINE / "direct_order.rs",
    "priority.rs": ENGINE / "direct_schedule" / "priority.rs",
}
TEST_NAME = "the_native_planner_answers_as_rust_does"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkout_env(info: dict[str, object], **more: str) -> dict[str, str]:
    return {
        **os.environ,
        "RATTLE_HOME": str(info["rattle_home"]),
        "GAUDIUM_OPENRATTLE_COMMIT": str(info["commit"]),
        "GAUDIUM_OPENRATTLE_COMPILER_SHA256": str(info["compiler_sha"]),
        "GAUDIUM_OPENRATTLE_STDLIB_SHA256": str(info["stdlib_sha"]),
        **more,
    }


def run(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(PLANNER), *args], env=env, capture_output=True, text=True, check=False)


def recording_compiler(calls: Path) -> str:
    """A `build` step that writes its words and working directory, and an output file."""
    return textwrap.dedent(
        f"""\
        if [ "$1" = "build" ]; then
          pwd > "{calls}"
          printf '%s\\n' "$@" >> "{calls}"
          while [ $# -gt 0 ]; do
            if [ "$1" = "--output" ]; then printf 'program\\n' > "$2"; chmod +x "$2"; fi
            shift
          done
        fi
        """
    )


def fake_cargo(path: Path, lines: list[str], seen: Path) -> Path:
    body = "\n".join(f"echo '{line}'" for line in lines)
    path.write_text(
        f'#!/bin/sh\nprintf \'%s\\n\' "$GAUDIUM_DIRECT_PLANNER" "$@" > "{seen}"\n{body}\n',
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


class PlannerSourceTests(unittest.TestCase):
    def test_the_planner_files_are_links_to_the_engines_own(self) -> None:
        # One implementation: a copy in place of a link would be a second planner.
        for name, engine_file in LINKS.items():
            link = CRATE / "src" / name
            self.assertTrue(link.is_symlink(), f"{name} must be a link, not a copy")
            self.assertFalse(Path(os.readlink(link)).is_absolute(), f"{name} must be a relative link")
            self.assertEqual(link.resolve(), engine_file.resolve())

    def test_the_bazel_targets_and_the_tool_build_one_crate(self) -> None:
        build = (CRATE / "BUILD.bazel").read_text(encoding="utf-8")
        tool = PLANNER.read_text(encoding="utf-8")
        self.assertEqual(build.count('crate_features = ["proved-bounds"]'), 2)
        self.assertEqual(build.count('crate_edition = "2021"'), 2)
        self.assertEqual(build.count('root = "src/main.rs"'), 2)
        self.assertIn("feature=proved-bounds", tool)
        self.assertIn('--edition "$name/2021"', tool)
        self.assertIn("RATTLE_PROVE_TARGET=//:$name", tool)


class PlannerToolTests(unittest.TestCase):
    def test_build_names_the_pinned_library_and_records_a_skipped_proof(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rattle planner test ") as tmp:
            t = Path(tmp)
            calls = t / "calls.log"
            info = make_fake_checkout(t, dir_name="open rattle repo", extra_compiler_script=recording_compiler(calls))
            out = t / "out dir" / "direct_planner"

            r = run(["build", str(out)], checkout_env(info))
            self.assertEqual(r.returncode, 0, r.stderr)

            cwd, *words = calls.read_text(encoding="utf-8").splitlines()
            library = Path(str(info["rattle_home"])) / "bazel-bin" / "library"
            self.assertEqual(Path(cwd), CRATE)
            self.assertEqual(words[:2], ["build", "--unproved"])
            for pair in (("--crate-name", "direct_planner"), ("--edition", "direct_planner/2021"),
                         ("--feature", "direct_planner/proved-bounds"),
                         ("--library-crates", "core,os,access,heap,global,alloc,std")):
                at = words.index(pair[0])
                self.assertEqual(words[at + 1], pair[1])
            self.assertIn(f"core={library}/core/core.rti", words)
            self.assertIn(f"os={library}/os/os.rti,core", words)
            self.assertIn(f"std={library}/std/std.rti,core,os,access,heap,global,alloc", words)
            self.assertEqual(words[-1], "direct_planner=src/main.rs,core,std")

            record_text = (t / "out dir" / "direct_planner.rattle-link.json").read_text(encoding="utf-8")
            record = json.loads(record_text)
            self.assertEqual(record["proof_status"], "skipped_proof_binary")
            self.assertEqual(record["link_mode"], "rattle build --unproved")
            # The claim in the form that tools/rattle/verify holds a skipped-proof binary to.
            self.assertIn((record["link_mode"], record["proof_status"]), verify_mod.PROVENANCE_RULES)
            self.assertEqual(
                verify_mod.check_proof_siblings(out, sha256_file(out), record["link_mode"], record["proof_status"])[0],
                "direct_planner.unproved is byte-identical to direct_planner",
            )
            self.assertEqual(record["crate_features"], ["proved-bounds"])
            self.assertEqual(record["output_sha256"], sha256_file(out))
            self.assertEqual(record["compiler_sha256"], info["compiler_sha"])
            self.assertEqual(record["source_commit"], info["commit"])
            self.assertEqual(record["stdlib_sha256"], info["stdlib_sha"])
            sources = {item["name"]: item["sha256"] for item in record["sources"]}
            self.assertEqual(sorted(sources), ["bounds.rt", "direct_order.rs", "direct_prompt.rs", "main.rs", "priority.rs", "protocol.rs"])
            for name, engine_file in LINKS.items():
                self.assertEqual(sources[name], sha256_file(engine_file))
            # A record goes into reports: it names no place of the machine that wrote it.
            self.assertNotIn(str(t), record_text)
            self.assertNotIn(str(REPO_ROOT), record_text)

    def test_build_fails_closed_without_a_verified_checkout_or_a_compiled_program(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rattle planner test ") as tmp:
            t = Path(tmp)
            out = t / "direct_planner"
            env = {k: v for k, v in os.environ.items() if k != "RATTLE_HOME"}
            r = run(["build", str(out)], env)
            self.assertNotEqual(r.returncode, 0)
            self.assertFalse(out.exists())

            # A wrong compiler digest is refused before anything is compiled.
            calls = t / "calls.log"
            info = make_fake_checkout(t, extra_compiler_script=recording_compiler(calls))
            r = run(["build", str(out)], checkout_env(info, GAUDIUM_OPENRATTLE_COMPILER_SHA256="0" * 64))
            self.assertNotEqual(r.returncode, 0)
            self.assertFalse(calls.exists())
            self.assertFalse(out.exists())

            # A compiler that fails leaves neither a program nor a record.
            failing = make_fake_checkout(t, dir_name="failing", extra_compiler_script='[ "$1" = "build" ] && exit 1')
            r = run(["build", str(out)], checkout_env(failing))
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn("rattle build --unproved failed", r.stderr)
            self.assertFalse(out.exists())
            self.assertFalse(Path(f"{out}.unproved").exists())
            self.assertFalse(Path(f"{out}.rattle-link.json").exists())

    def test_check_takes_exactly_the_one_passing_comparison(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rattle planner test ") as tmp:
            t = Path(tmp)
            program = t / "a program"
            program.write_text("#!/bin/sh\n", encoding="utf-8")
            program.chmod(0o755)
            seen = t / "seen.log"
            env = {k: v for k, v in os.environ.items() if k != "RATTLE_HOME"}

            passed = fake_cargo(t / "cargo_ok.sh", [f"test {TEST_NAME} ... ok", "test result: ok. 1 passed; 0 failed; 0 ignored"], seen)
            r = run(["check", str(program)], {**env, "RATTLE_CARGO": str(passed)})
            self.assertEqual(r.returncode, 0, r.stderr)
            program_seen, *words = seen.read_text(encoding="utf-8").splitlines()
            self.assertEqual(program_seen, str(program))
            self.assertEqual(words, ["test", "--locked", "--test", "direct_planner", "--", "--ignored", "--exact", TEST_NAME, "--nocapture"])

            # A filter that matched nothing, a failure and a second test are no evidence.
            for lines in (["running 0 tests", "test result: ok. 0 passed; 0 failed; 0 ignored"],
                          [f"test {TEST_NAME} ... FAILED", "test result: FAILED. 0 passed; 1 failed; 0 ignored"],
                          [f"test {TEST_NAME} ... ok", "test result: ok. 2 passed; 0 failed; 0 ignored"]):
                cargo = fake_cargo(t / "cargo_no.sh", lines, seen)
                r = run(["check", str(program)], {**env, "RATTLE_CARGO": str(cargo)})
                self.assertEqual(r.returncode, 2, lines)

            r = run(["check", str(t / "missing")], {**env, "RATTLE_CARGO": str(passed)})
            self.assertEqual(r.returncode, 2)
            self.assertIn("not a program", r.stderr)

    def test_prove_gives_the_planner_library_to_the_proof_tool(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rattle planner test ") as tmp:
            t = Path(tmp)
            info = make_fake_checkout(t)
            calls = t / "bazel.log"
            bazel = t / "bazel.sh"
            bazel.write_text(f'#!/bin/sh\npwd > "{calls}"\nprintf \'%s\\n\' "$@" >> "{calls}"\nexit 1\n', encoding="utf-8")
            bazel.chmod(0o755)

            r = run(["prove", str(t / "proof.log")], checkout_env(info, RATTLE_PROOFS=str(t / "proofs"), BAZEL=str(bazel)))
            # The stand-in for Bazel fails, so the proof tool has to fail, on the planner's own target.
            self.assertEqual(r.returncode, 1, r.stderr)
            cwd, *words = calls.read_text(encoding="utf-8").splitlines()
            self.assertEqual(Path(cwd), CRATE)
            self.assertEqual(words[-1], "//:direct_planner")
            self.assertIn("--@rattle//bazel:rattle=@rattle//:bootstrapped", words)

    def test_usage_errors(self) -> None:
        env = dict(os.environ)
        for args in ([], ["nope"], ["build"], ["build", "a", "b"], ["check", "a", "b"], ["prove", "a", "b"]):
            r = run(args, env)
            self.assertEqual(r.returncode, 2, args)
            self.assertIn("usage", r.stderr)


if __name__ == "__main__":
    unittest.main()
