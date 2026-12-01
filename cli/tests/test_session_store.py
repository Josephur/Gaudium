import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from gaudium_cli.sessions import SessionStore


class StoreTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.store = SessionStore(Path(scratch.name) / "sessions")

    def test_save_resume_by_id_or_latest_and_list_titles(self):
        self.assertEqual(self.store.list(), [])
        self.assertFalse(self.store.directory.exists())
        states = [{"title": "Two lines\nhere", "tasks": [{"done": True}]},
                  {"title": "Second", "images": ["z" * 12000]}]
        with closing(self.store.open("reviews")) as first:
            first.save(states[0])
        with closing(self.store.open()) as second:
            self.assertIsNone(second.state)
            second.save(states[1])
        self.assertEqual(self.store.list(), [(second.name, "Second"), ("reviews", "Two lines\nhere")])
        with closing(self.store.open(resume=True)) as last:
            self.assertEqual(last.name, second.name)
            self.assertEqual(last.state, states[1])
        with closing(self.store.open("reviews", resume=True)) as first:
            self.assertEqual(first.state, states[0])
            first.save({"title": "Revisited"})
        self.assertEqual(self.store.list()[0], ("reviews", "Revisited"))
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.store.open("reviews")

    def test_failed_checkpoint_preserves_last_committed_state(self):
        with closing(self.store.open("test")) as session:
            session.save({"title": "Committed", "message": "hello"})
            with self.assertRaises(ValueError):
                session.save({"title": "Oops", "usage": float("nan")})
            # Fail inside the SQLite transaction too.
            with closing(sqlite3.connect(self.store.database)) as db:
                db.execute("CREATE TRIGGER reject BEFORE UPDATE ON sessions "
                           "BEGIN SELECT RAISE(ABORT, 'write failed'); END")
            with self.assertRaisesRegex(RuntimeError, "write failed"):
                session.save({"title": "Uncommitted"})
        with closing(self.store.open("test", resume=True)) as restored:
            self.assertEqual(restored.state, {"title": "Committed", "message": "hello"})

    def test_unknown_invalid_and_abandoned_names(self):
        for name in ("", "../secret", "a/b", "-invalid", "a" * 65):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.store.open(name)
        with self.assertRaisesRegex(ValueError, "No saved sessions"):
            self.store.open(resume=True)
        with self.assertRaisesRegex(ValueError, "No saved session named"):
            self.store.open("missing", resume=True)
        with closing(self.store.open("unused")):
            pass
        self.assertEqual(self.store.list(), [])

    def test_private_files_and_interprocess_exclusion(self):
        old_umask = os.umask(0)
        try:
            with closing(self.store.open("busy")) as handle:
                handle.save({"title": "Original"})
                probe = ("from gaudium_cli.sessions import SessionStore; import sys; "
                         "SessionStore(sys.argv[1]).open('busy', resume=True)")
                child = subprocess.run(
                    [sys.executable, "-c", probe, str(self.store.directory)],
                    capture_output=True, text=True, check=False,
                )
                self.assertNotEqual(child.returncode, 0)
                self.assertIn("already open", child.stderr)
                with closing(self.store.open("other")) as other:
                    other.save({"title": "Second"})
        finally:
            os.umask(old_umask)
        self.assertEqual(self.store.directory.stat().st_mode & 0o777, 0o700)
        for file in self.store.directory.iterdir():
            self.assertEqual(file.stat().st_mode & 0o777, 0o600)
        with closing(self.store.open("busy", resume=True)) as handle:
            self.assertEqual(handle.state["title"], "Original")
        with self.assertRaisesRegex(RuntimeError, "closed session"):
            handle.save({})

    def test_unreadable_session_survives_load_and_listing(self):
        with closing(self.store.open("damaged")) as handle:
            handle.save({"title": "Draft"})
        for version, payload, error in [(2, "{}", "unsupported format"), (1, "not json", "invalid JSON"),
                                        (1, json.dumps([]), "state object")]:
            with self.subTest(version=version, payload=payload):
                with closing(sqlite3.connect(self.store.database)) as db, db:
                    db.execute("UPDATE sessions SET version = ?, state = ?", (version, payload))
                self.assertEqual(self.store.list(), [("damaged", "Draft")])
                with self.assertRaisesRegex(ValueError, error):
                    self.store.open(resume=True)
                with closing(sqlite3.connect(self.store.database)) as db:
                    self.assertEqual(db.execute("SELECT version, state FROM sessions").fetchone(), (version, payload))

    def test_default_location_obeys_xdg(self):
        with patch.dict(os.environ, {"XDG_STATE_HOME": str(self.store.directory)}):
            self.assertEqual(SessionStore().directory, self.store.directory / "gaudium" / "sessions")
        with patch.dict(os.environ, {"XDG_STATE_HOME": ""}):
            self.assertEqual(SessionStore().directory, Path.home() / ".local/state/gaudium/sessions")
