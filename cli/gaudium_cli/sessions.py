"""Private local chat sessions. Each checkpoint is a single SQLite transaction."""

import fcntl
import json
import os
import re
import sqlite3
import time
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4

_VERSION = 1
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_NEWEST = "ORDER BY updated DESC, name"


class SessionStore:
    def __init__(self, directory=None):
        state = os.environ.get("XDG_STATE_HOME")
        home = Path(state) if state and Path(state).is_absolute() else Path.home() / ".local" / "state"
        self.directory = Path(directory) if directory is not None else home / "gaudium" / "sessions"
        self.database = self.directory / "sessions.sqlite3"

    @contextmanager
    def _connect(self):
        try:
            with closing(sqlite3.connect(self.database)) as db, db:
                db.execute("""
                    CREATE TABLE IF NOT EXISTS sessions (
                        name TEXT PRIMARY KEY, version INTEGER NOT NULL, title TEXT NOT NULL,
                        updated INTEGER NOT NULL, state TEXT NOT NULL
                    )
                """)
                yield db
        except sqlite3.Error as err:
            raise RuntimeError(f"Cannot access session database {self.database}: {err}") from err

    def list(self):
        """Most recently saved first. Read only display metadata, even for large histories."""
        if not self.database.exists():
            return []
        with self._connect() as db:
            return db.execute(f"SELECT name, title FROM sessions {_NEWEST}").fetchall()

    def open(self, name=None, *, resume=False):
        if resume and name is None:
            rows = self.list()
            if not rows:
                raise ValueError("No saved sessions to resume")
            name = rows[0][0]
        elif name is None:
            name = uuid4().hex
        if not _NAME.fullmatch(name):
            raise ValueError("Session IDs must be 1–64 letters, digits, dots, dashes or underscores, "
                             "starting with a letter or digit")

        if resume and not self.database.exists():
            raise ValueError(f"No saved session named {name!r}")
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        # Create the database privately even when the caller has a permissive umask.
        os.close(os.open(self.database, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600))
        lock = os.open(self.directory / f"{name}.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as err:
                raise ValueError(f"Session {name!r} is already open in another client") from err
            state = None
            with self._connect() as db:
                if resume:
                    row = db.execute("SELECT version, state FROM sessions WHERE name = ?", (name,)).fetchone()
                    if row is None:
                        raise ValueError(f"No saved session named {name!r}")
                    if row[0] != _VERSION:
                        raise ValueError(f"Session {name!r} uses unsupported format version {row[0]}")
                    try:
                        state = json.loads(row[1])
                    except (TypeError, ValueError, RecursionError) as err:
                        raise ValueError(f"Session {name!r} contains invalid JSON") from err
                    if not isinstance(state, dict):
                        raise ValueError(f"Session {name!r} does not contain a saved state object")
                elif db.execute("SELECT 1 FROM sessions WHERE name = ?", (name,)).fetchone():
                    raise ValueError(f"Session {name!r} already exists. Use --resume {name} to open it.")
            return Session(self, name, state, lock)
        except BaseException:
            os.close(lock)
            raise


class Session:
    def __init__(self, store, name, state, lock):
        self._store = store
        self.name = name
        self.state = state
        self._lock = lock

    def save(self, state):
        if self._lock is None:
            raise RuntimeError("Cannot save a closed session")
        if not isinstance(state, dict):
            raise TypeError("A session checkpoint must be a state object")
        payload = json.dumps(state, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        title = state.get("title") or ""
        with self._store._connect() as db:
            if self.state is None:
                db.execute("INSERT INTO sessions (name, version, title, updated, state) VALUES (?, ?, ?, ?, ?)",
                           (self.name, _VERSION, title, time.time_ns(), payload))
            else:
                updated = db.execute("UPDATE sessions SET title = ?, updated = ?, state = ? "
                                     "WHERE name = ? AND version = ?",
                                     (title, time.time_ns(), payload, self.name, _VERSION))
                if updated.rowcount != 1:
                    raise RuntimeError(f"Cannot update session {self.name!r}: missing or incompatible record")
        self.state = state

    def close(self):
        if self._lock is not None:
            # Leave the inode in place so a competing opener always locks the same file.
            os.close(self._lock)
            self._lock = None
