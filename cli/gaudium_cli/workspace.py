"""Review local UTF-8 file changes before applying them to the selected workspace."""

import difflib
import fcntl
import heapq
import json
import os
import secrets
import stat
import subprocess
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

_MAX_BYTES = 1024 * 1024
_READ_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
_DIR_FLAGS = _READ_FLAGS | os.O_DIRECTORY


class WorkspaceError(RuntimeError):
    pass


@dataclass(frozen=True)
class Proposal:
    summary: str
    run: Callable[[], str]


@dataclass(frozen=True)
class _File:
    text: str
    identity: tuple
    mode: int


def _load(parent, name):
    try:
        fd = os.open(name, _READ_FLAGS, dir_fd=parent)
    except FileNotFoundError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise WorkspaceError("Choose a regular text file")
        if st.st_size > _MAX_BYTES:
            raise WorkspaceError("File exceeds the 1 MiB editing limit")
        with os.fdopen(fd, "rb", closefd=False) as src:
            data = src.read(_MAX_BYTES + 1)
        if len(data) > _MAX_BYTES or b"\0" in data:
            raise WorkspaceError("Choose a UTF-8 text file up to 1 MiB")
        text = data.decode("utf-8")
        return _File(text, (st.st_dev, st.st_ino, st.st_ctime_ns), stat.S_IMODE(st.st_mode))
    finally:
        os.close(fd)


def _diff(path, before, after):
    lines = difflib.unified_diff(
        (before or "").splitlines(keepends=True), after.splitlines(keepends=True),
        fromfile="/dev/null" if before is None else f"a/{path}",
        tofile=f"b/{path}", lineterm="\n",
    )
    return "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
                   for line in lines) or f"Create empty file {path}\n"


def _tool(name, description, **fields):
    return {"type": "function", "function": {
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": {
            key: {"type": "string", "description": value} for key, value in fields.items()
        }, "required": list(fields), "additionalProperties": False},
    }}


class Workspace:
    def __init__(self, root, lsp=None):
        self.root = Path(root).expanduser().resolve(strict=True)
        if not self.root.is_dir():
            raise WorkspaceError("Workspace root must be a directory")
        st = self.root.stat()
        self._root_identity = (st.st_dev, st.st_ino)
        self.lsp = lsp
        self.last_diff = ""
        self.changes = {}
        self.diagnostic_counts = {}
        self._originals = {}
        self._pending = {}

    def tools(self):
        path = "Relative UTF-8 file path in the workspace"
        return [
            _tool("workspace_list", "List up to 200 entries in a workspace directory.", path="Relative directory, or . for the root"),
            _tool("workspace_read", "Read a workspace text file.", path=path),
            _tool("workspace_edit", "Propose one exact, unique text replacement.", path=path,
                  old="Exact nonempty text to replace, including whitespace", new="Replacement text"),
            _tool("workspace_create", "Propose creating a file in an existing directory.", path=path,
                  content="Full contents of the new file"),
            _tool("workspace_diagnostics", "Check the latest language-server report for a file.", path=path),
        ]

    @contextmanager
    def _directory(self, parts):
        # Walk each component with openat and retain the final directory descriptor
        # for both reading and publishing. No symlink is followed on the walk.
        fd = None
        try:
            fd = os.open(self.root, _DIR_FLAGS)
            st = os.fstat(fd)
            if (st.st_dev, st.st_ino) != self._root_identity:
                raise WorkspaceError("Workspace directory has been replaced")
            for directory in parts:
                child = os.open(directory, _DIR_FLAGS, dir_fd=fd)
                os.close(fd)
                fd = child
            yield fd
        except (OSError, ValueError) as exc:
            raise WorkspaceError(f"Cannot access {'/'.join(parts)}: {exc}") from exc
        finally:
            if fd is not None:
                os.close(fd)

    @staticmethod
    def _parts(path):
        parts = path.split("/")
        if (any(part in {"", ".", "..", ".git"} for part in parts)
                or any(not c.isprintable() for c in path)):
            raise WorkspaceError("Choose a relative file path within the workspace")
        return parts

    def _format_diagnostics(self, path, diagnostics):
        self.diagnostic_counts[path] = len(diagnostics)
        return f"Diagnostics ({len(diagnostics)} total): " + json.dumps(
            diagnostics[:50], ensure_ascii=False)

    def _source(self, parts):
        with self._directory(parts[:-1]) as parent:
            source = _load(parent, parts[-1])
        if source is None:
            raise WorkspaceError("File does not exist: " + "/".join(parts))
        return source.text

    def diagnostics(self, path):
        text = self._source(self._parts(path))
        if self.lsp is None or not self.lsp.supports(self.root / path):
            return f"No language server configured for {path}"
        report = self.lsp.check(self.root / path, text, saved=False)
        if report is None:
            return f"No language-server report for {path} yet"
        self._pending.pop(path, None)
        return self._format_diagnostics(path, report)

    def take_diagnostics(self, wait=0.0):
        """Collect delayed reports for files that still match the approved edit."""
        deadline = time.monotonic() + wait
        messages = []
        for path, text in list(self._pending.items()):
            remaining = max(0.0, deadline - time.monotonic())
            try:
                report = self.lsp.wait_latest(self.root / path, remaining)
                if report is None:
                    continue
                if self._source(self._parts(path)) == text:
                    summary = self._format_diagnostics(path, report)
                    if report:
                        messages.append((path, summary))
            except (RuntimeError, OSError, ValueError):
                # A changed file or a closed server has no report for this edit.
                pass
            self._pending.pop(path, None)
        return messages

    def _list(self, parts):
        with self._directory(parts) as fd, os.scandir(fd) as entries:
            names = (entry.name + ("/" if entry.is_dir(follow_symlinks=False) else
                                   "@" if entry.is_symlink() else "")
                     for entry in entries if entry.name != ".git" and entry.name.isprintable())
            rows = heapq.nsmallest(201, names)
        if len(rows) > 200:
            rows[-1] = "… more entries"
        return "\n".join(rows) or "Empty directory"

    def prepare(self, name, arguments):
        fields = {
            "workspace_read": {"path"}, "workspace_list": {"path"}, "workspace_diagnostics": {"path"},
            "workspace_edit": {"path", "old", "new"}, "workspace_create": {"path", "content"},
        }
        if (name not in fields or not isinstance(arguments, dict) or set(arguments) != fields[name]
                or any(not isinstance(value, str) for value in arguments.values())):
            raise WorkspaceError("Invalid arguments for workspace tool")
        path = arguments["path"]
        if name == "workspace_list":
            parts = [] if path == "." else self._parts(path)
            return Proposal(f"List {path}", lambda: self._list(parts))
        parts = self._parts(path)
        if name == "workspace_diagnostics":
            return Proposal(f"Check diagnostics for {path}", lambda: self.diagnostics(path))
        if name == "workspace_read":
            def read():
                text = self._source(parts)
                if self.lsp is not None and self.lsp.supports(self.root / path):
                    try:
                        report = self.lsp.check(self.root / path, text, saved=False, wait=0.0)
                    except (RuntimeError, OSError, ValueError) as exc:
                        return f"Language server check failed: {exc}\n\n{text}"
                    if report is not None:
                        self.diagnostic_counts[path] = len(report)
                return text

            return Proposal(f"Read {path}", read)

        with self._directory(parts[:-1]) as parent:
            source = _load(parent, parts[-1])
        if name == "workspace_create":
            if source is not None:
                raise WorkspaceError(f"File already exists: {path}")
            updated = arguments["content"]
        else:
            if source is None:
                raise WorkspaceError(f"File does not exist: {path}")
            old, new = arguments["old"], arguments["new"]
            first = source.text.find(old)
            if not old or first < 0 or source.text.find(old, first + 1) >= 0:
                raise WorkspaceError("Expected exactly one occurrence of the original text")
            if old == new:
                raise WorkspaceError("Replacement makes no change")
            updated = source.text[:first] + new + source.text[first + len(old):]
        try:
            data = updated.encode()
        except UnicodeError as exc:
            raise WorkspaceError("New contents must be UTF-8") from exc
        if len(data) > _MAX_BYTES or b"\0" in data:
            raise WorkspaceError("New contents must be UTF-8 text up to 1 MiB")
        diff = _diff(path, source.text if source is not None else None, updated)
        self.last_diff = diff

        def apply():
            self._write(parts, source, data)
            original = self._originals.setdefault(path, source.text if source else None)
            if original == updated:
                self.changes.pop(path, None)
            else:
                delta = difflib.unified_diff((original or "").splitlines(keepends=True),
                                             updated.splitlines(keepends=True), n=0)
                next(delta, None)
                next(delta, None)
                added = removed = 0
                for line in delta:
                    added += line.startswith("+")
                    removed += line.startswith("-")
                self.changes[path] = (added, removed)
            self.diagnostic_counts.pop(path, None)
            self._pending.pop(path, None)
            result = f"Saved {path}"
            if self.lsp is not None:
                # A diagnostic failure after publication must not suggest a failed edit.
                try:
                    diagnostics = self.lsp.check(self.root / path, updated, saved=True)
                except (OSError, ValueError, RuntimeError) as exc:
                    return f"{result}\nLanguage server check failed: {exc}"
                if diagnostics is not None:
                    result += "\n" + self._format_diagnostics(path, diagnostics)
                elif self.lsp.supports(self.root / path):
                    self._pending[path] = updated
            return result

        return Proposal(diff, apply)

    def _write(self, parts, expected, data):
        name = parts[-1]
        with self._directory(parts[:-1]) as parent:
            tmp = ".gaudium-edit-" + secrets.token_hex(12)
            mode = expected.mode & 0o777 if expected else 0o666
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode, dir_fd=parent)
            try:
                with os.fdopen(fd, "wb") as out:
                    if expected:
                        os.fchmod(out.fileno(), mode)
                    out.write(data)
                    out.flush()
                    os.fsync(out.fileno())
                # Serialize the compare-and-publish step across harness instances.
                # The lock is released by closing the directory descriptor.
                fcntl.flock(parent, fcntl.LOCK_EX)
                if _load(parent, name) != expected:
                    raise WorkspaceError("File changed after proposal. Request a fresh diff.")
                if expected is None:
                    # linkat fails if another writer wins the create race.
                    os.link(tmp, name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
                else:
                    os.replace(tmp, name, src_dir_fd=parent, dst_dir_fd=parent)
            finally:
                try:
                    os.unlink(tmp, dir_fd=parent)
                except FileNotFoundError:
                    pass

    def diff(self):
        # Include staged and unstaged changes in this workspace. A separate proposal
        # also covers new untracked files and proposed changes awaiting approval.
        args = ["git", "-C", str(self.root), "-c", "core.fsmonitor=false", "--no-pager",
                "diff", "--no-ext-diff", "--no-textconv", "--relative", "--no-color"]
        try:
            def git_diff(revisions):
                return subprocess.run(args + revisions + ["--", "."], capture_output=True, timeout=5, check=False)

            changes = git_diff(["HEAD"])
            if changes.returncode:
                # Before the first commit there is no HEAD. Include both index and worktree.
                staged = git_diff(["--cached"])
                unstaged = git_diff([])
                raw = staged.stdout + unstaged.stdout if staged.returncode == unstaged.returncode == 0 else b""
            else:
                raw = changes.stdout
            diff = raw.decode(errors="replace").rstrip()
        except (OSError, subprocess.TimeoutExpired):
            diff = ""
        sections = []
        if diff:
            sections.append("Git diff\n" + diff)
        if self.last_diff:
            sections.append("Last proposal\n" + self.last_diff.rstrip("\n"))
        return "\n\n".join(sections) or "No tracked changes or file proposals."
