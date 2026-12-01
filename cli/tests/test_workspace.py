import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from gaudium_cli.workspace import Workspace, WorkspaceError


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "project"
        self.root.mkdir()
        self.lsp = Mock()
        self.lsp.check.return_value = [{"message": "unused variable", "severity": 2}]
        self.space = Workspace(self.root, self.lsp)

    def prepare(self, action, path, **args):
        return self.space.prepare("workspace_" + action, {"path": path, **args})

    def test_edit_review_then_apply_once(self):
        path = self.root / "hello.py"
        path.write_bytes(b"hello\r\nworld")
        path.chmod(0o755)
        edit = self.prepare("edit", "hello.py", old="world", new="planet")
        self.assertIn("-world\n", edit.summary)
        self.assertIn("+planet\n", edit.summary)
        self.assertIn("No newline at end of file", edit.summary)
        self.assertEqual(path.read_bytes(), b"hello\r\nworld")
        self.lsp.check.assert_not_called()
        self.assertIn("unused variable", edit.run())
        self.assertEqual(path.read_bytes(), b"hello\r\nplanet")
        self.assertEqual(self.space.changes, {"hello.py": (1, 1)})
        self.assertEqual(self.space.diagnostic_counts, {"hello.py": 1})
        self.assertEqual(path.stat().st_mode & 0o777, 0o755)
        self.lsp.check.assert_called_once_with(path, "hello\r\nplanet", saved=True)
        with self.assertRaisesRegex(WorkspaceError, "changed after proposal"):
            edit.run()

    def test_failed_diagnostics_preserve_committed_result(self):
        self.lsp.check.side_effect = OSError("stopped")
        result = self.prepare("create", "notes", content="today").run()
        self.assertIn("Saved notes", result)
        self.assertIn("check failed", result)
        self.assertIn("today", self.prepare("read", "notes").run())

    def test_created_by_someone_else(self):
        proposal = self.prepare("create", "notes", content="one")
        self.assertIn("/dev/null", self.space.diff())
        path = self.root / "notes"
        path.write_text("two")
        with self.assertRaises(WorkspaceError):
            proposal.run()
        self.assertEqual(path.read_text(), "two")
        self.lsp.check.assert_not_called()
        self.assertEqual(list(self.root.glob(".gaudium-edit-*")), [])

    def test_reject_stale_changes_including_replacement_inode(self):
        path = self.root / "notes"
        path.write_text("old")
        for mode in ("inplace", "replaced"):
            with self.subTest(mode=mode):
                path.write_text("old")
                p = self.prepare("edit", "notes", old="old", new="new")
                if mode == "replaced":
                    other = self.root / "other"
                    other.write_text("old")
                    other.replace(path)
                else:
                    path.write_text("changed")
                with self.assertRaises(WorkspaceError):
                    p.run()
                self.assertNotEqual(path.read_text(), "new")

    def test_refuse_traversal_symlinks_and_special_files(self):
        outside = self.root.parent / "outside"
        outside.write_text("private")
        (self.root / "link").symlink_to(outside)
        (self.root / "linkdir").symlink_to(self.root.parent, target_is_directory=True)
        os.mkfifo(self.root / "pipe")
        for name in ("../outside", str(outside), "link", "linkdir/outside", "pipe", ".git/config"):
            with self.subTest(name=name), self.assertRaises(WorkspaceError):
                self.prepare("read", name).run()
        inside = self.root / "dir"
        inside.mkdir()
        proposal = self.prepare("create", "dir/new", content="test")
        inside.rmdir()
        inside.symlink_to(self.root.parent, target_is_directory=True)
        with self.assertRaises(WorkspaceError):
            proposal.run()
        self.assertFalse((self.root.parent / "new").exists())

    def test_late_diagnostics_lookup(self):
        self.lsp.check.return_value = None
        self.prepare("create", "a.py", content="x").run()
        self.assertNotIn("a.py", self.space.diagnostic_counts)
        self.lsp.check.return_value = []
        self.assertIn("0 total", self.prepare("diagnostics", "a.py").run())
        self.assertEqual(self.space.diagnostic_counts, {"a.py": 0})
        self.lsp.check.assert_called_with(self.root / "a.py", "x", saved=False)

    def test_directory_listing_stays_scoped_and_bounded(self):
        (self.root / "items").mkdir()
        (self.root / ".git").mkdir()
        (self.root / "shortcut").symlink_to(self.root.parent, target_is_directory=True)
        self.assertEqual(self.prepare("list", ".").run().splitlines(), ["items/", "shortcut@"])
        with self.assertRaises(WorkspaceError):
            self.prepare("list", "shortcut").run()
        for i in range(205):
            (self.root / "items" / f"{i:03d}").touch()
        rows = self.prepare("list", "items").run().splitlines()
        self.assertEqual(len(rows), 201)
        self.assertEqual(rows[-2], "199")
        self.assertIn("more", rows[-1])

    def test_late_diagnostic_delivered_once_or_dropped_if_file_changed(self):
        self.lsp.check.return_value = None
        for filename in ("a.py", "b.py"):
            self.prepare("create", filename, content="42").run()
        (self.root / "b.py").write_text("edit outside this session")
        self.lsp.wait_latest.return_value = [{"message": "unused"}]
        reports = self.space.take_diagnostics()
        self.assertEqual(len(reports), 1)
        self.assertEqual(reports[0][0], "a.py")
        self.assertIn("unused", reports[0][1])
        self.assertEqual(self.space.take_diagnostics(), [])

    def test_refuse_ambiguous_replacement(self):
        (self.root / "a").write_text("aaa")
        for old in ("", "a", "aa", "missing"):
            with self.subTest(old=old), self.assertRaises(WorkspaceError):
                self.prepare("edit", "a", old=old, new="test")

    def test_untracked_proposal_and_tracked_diff(self):
        def git(*args):
            subprocess.run(["git", "-C", str(self.root), *args], check=True, capture_output=True)
        git("init", "-q")
        path = self.root / "tracked"
        path.write_text("first\n")
        git("add", "tracked")
        path.write_text("tracked edit\n")
        self.prepare("create", "untracked", content="new file\n").run()
        diff = self.space.diff()
        self.assertIn("+tracked edit", diff)
        self.assertIn("b/untracked", diff)
        self.assertIn("+new file", diff)


if __name__ == "__main__":
    unittest.main()
