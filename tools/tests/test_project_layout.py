"""The project layout in AGENTS.md, the code map made from it, and the tool that makes it (tools/code-map)."""

import importlib.machinery
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Git tells a hook, and what it starts, which repository to use. The tests make repositories of their own.
for name in subprocess.check_output(["git", "rev-parse", "--local-env-vars"], text=True).split():
    os.environ.pop(name, None)
sys.dont_write_bytecode = True
LOADER = importlib.machinery.SourceFileLoader("code_map", str(ROOT / "tools/code-map"))
code_map = importlib.util.module_from_spec(importlib.util.spec_from_loader("code_map", LOADER))
LOADER.exec_module(code_map)


class ProjectLayout(unittest.TestCase):
    def test_the_map_is_up_to_date_and_every_named_path_exists(self):
        result = subprocess.run([ROOT / "tools/code-map", "--check"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertGreater(len(code_map.paths(code_map.layout())), 60)
        self.assertIn(f"({code_map.MAP})", (ROOT / "AGENTS.md").read_text())

    def test_every_crate_is_named(self):
        with open(ROOT / "gaudium/Cargo.toml", "rb") as f:
            members = tomllib.load(f)["workspace"]["members"]
        for member in members:
            if member != ".":
                self.assertIn(f"`gaudium/{member}/`", code_map.layout())


class Reading(unittest.TestCase):
    def test_paths_cover_folders_files_and_patterns(self):
        covers = code_map.covers
        self.assertTrue(covers("ui/js/", "ui/js/lib/a.js"))
        self.assertFalse(covers("ui/js/", "ui/json.js"))
        self.assertTrue(covers("gaudium/src/engine/direct_*", "gaudium/src/engine/direct_lanes/mod.rs"))
        self.assertTrue(covers("tools/*.py", "tools/a.py"))
        self.assertFalse(covers("tools/*.py", "tools/bench/a.py"))
        self.assertEqual(code_map.paths("`ui/{a,b}/` and `lib.rs`"), ["ui/a/", "ui/b/"])

    def test_a_line_is_the_first_sentence_of_the_opening_comment(self):
        def line(name, text):
            return code_map.sentence(code_map.opening(name, text))
        self.assertEqual(line("a.rs", "// @generated\n//! Reads [`Foo`], e.g. a file. It\n//! writes.\n"), "Reads `Foo`, e.g. a file")
        self.assertEqual(line("a.rs", "//! One line\n//! and a half.\n//!\n//! More.\n"), "One line and a half")
        self.assertEqual(line("a.rs", "use a;\n//! Late.\n"), "")
        self.assertEqual(line("a.py", '"""Counts.\n\nMore."""\n'), "Counts")
        self.assertEqual(line("a.js", "/* Draws. */\nlet x;\n"), "Draws")
        self.assertEqual(line("a.c", '#include "b.h"  // shapes\n// a.c: sums rows. in0 x\n'), "sums rows")
        self.assertEqual(line("a.sh", "#!/bin/sh\n# Runs it.\n"), "Runs it")
        self.assertLessEqual(len(line("a.rs", "//! " + "word " * 90)), code_map.WIDTH + 2)

    def test_a_new_file_without_a_line_or_a_place_is_named(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            subprocess.run(["git", "init", "-q", root], check=True)
            (root / "gaudium/src").mkdir(parents=True)
            (root / "tools").mkdir()
            (root / "AGENTS.md").write_text("## Project layout\n| Work on | Where |\n|---|---|\n| All | `gaudium/src/` |\n\n## 1. Next\n")
            (root / "gaudium/src/a.rs").write_text("//! Says so.\n")
            (root / "gaudium/src/b.rs").write_text("use a;\n")
            (root / "tools/c.py").write_text('"""Lost."""\n')
            (root / "gaudium/src/long.py").write_text('"""Is long."""\n' + "a = [1]\n" * 20_000)
            body, problems = code_map.survey(root)
            self.assertIn("- `a.rs`: Says so", body)
            self.assertIn("- `long.py`: Is long", body)
            self.assertEqual(len(problems), 2)
            self.assertIn("gaudium/src/b.rs has no opening", problems[0])
            self.assertIn("covers tools/c.py", problems[1])
            self.assertEqual(code_map.missing("`gaudium/src/z.rs` `gaudium/src/`", code_map.files(root)), ["gaudium/src/z.rs"])


class CallersRepository(unittest.TestCase):
    """What Git tells a hook about the caller's repository must not reach the repositories that tests make."""

    def outer(self, folder):
        """A throwaway repository, the variables that point to it, and all it holds as {name: bytes}."""
        root = Path(folder) / "outer"
        subprocess.run(["git", "init", "-q", root], check=True)
        env = {**os.environ, "GIT_DIR": str(root / ".git"), "GIT_WORK_TREE": str(root), "GIT_INDEX_FILE": str(root / ".git/index")}
        return env, lambda: {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    def test_a_repository_that_a_test_makes_leaves_the_callers_alone(self):
        with tempfile.TemporaryDirectory() as folder:
            env, held = self.outer(folder)
            before = held()
            self.assertIn(".git/config", before)
            name = "Reading.test_a_new_file_without_a_line_or_a_place_is_named"
            result = subprocess.run([sys.executable, "-B", __file__, name], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(held(), before)

    def test_the_map_is_that_of_its_own_checkout(self):
        with tempfile.TemporaryDirectory() as folder:
            env, held = self.outer(folder)
            before = held()
            result = subprocess.run([ROOT / "tools/code-map", "--check"], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(held(), before)

    def test_every_test_file_that_makes_a_repository_forgets_the_callers(self):
        here = Path(__file__).parent
        makers = [p.stem for p in sorted(here.glob("test_*.py")) if re.search(r"""["']init["'], ?["']-q["']|["']git["'].*["']init["']""", p.read_text())]
        self.assertGreater(len(makers), 3)
        for name in makers:
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                env, _ = self.outer(folder)
                code = f"import os, {name}; print([v for v in ('GIT_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE') if v in os.environ])"
                left = subprocess.run([sys.executable, "-B", "-c", code], cwd=here, env=env, capture_output=True, text=True)
                self.assertEqual(left.stdout.strip(), "[]", left.stderr)


if __name__ == "__main__":
    unittest.main()
