"""The project layout in AGENTS.md names files and folders that exist, and every crate of the workspace."""

import re
import subprocess
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def alternatives(name):
    """The paths of a name with one `{a,b}` group, or the name itself."""
    group = re.search(r"\{([^}]*)\}", name)
    if not group:
        return [name]
    return [name[:group.start()] + part + name[group.end():] for part in group[1].split(",")]


class ProjectLayout(unittest.TestCase):
    def setUp(self):
        text = (ROOT / "AGENTS.md").read_text()
        self.section = re.search(r"^## Project layout\n(.*?)^## ", text, re.M | re.S)[1]
        listed = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
        self.files = listed.stdout.split("\n")

    def test_every_named_path_is_tracked(self):
        names = re.findall(r"`((?:gaudium|kernels|ui|cli|tools|packaging|rusty-bends-build)/[^`\s]*)`", self.section)
        self.assertGreater(len(names), 40)
        for name in names:
            for path in alternatives(name):
                found = any(f == path or f.startswith(path.rstrip("*") if path[-1] in "/*" else path + "/") for f in self.files)
                self.assertTrue(found, f"AGENTS.md names {path}, which is not in the repository")

    def test_every_crate_is_named(self):
        with open(ROOT / "gaudium/Cargo.toml", "rb") as f:
            members = tomllib.load(f)["workspace"]["members"]
        for member in members:
            if member != ".":
                self.assertIn(f"`gaudium/{member}/`", self.section)


if __name__ == "__main__":
    unittest.main()
