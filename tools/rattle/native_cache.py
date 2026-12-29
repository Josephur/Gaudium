"""Local, checked OpenRattle intermediates. Never reuse the host link."""

from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile

import identity

RECORD = "artifacts.json"
VARIANTS = 4  # of one crate
MAX_BYTES = 2 << 30  # of the whole cache


def digest(*inputs):
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def outputs(name):
    # The bodies (.rtb) only feed this crate's own object, so no later crate or link reads them.
    return [Path(f"{name}.{ext}") for ext in identity.STD_EXTENSIONS if ext != "rtb"]


def is_folder(path):
    try:
        return stat.S_ISDIR(path.lstat().st_mode)
    except FileNotFoundError:
        return False


def discard(path):
    if is_folder(path):
        path.chmod(0o700)
        shutil.rmtree(path)
    else:
        path.unlink()


@contextmanager
def locked(path, mode=fcntl.LOCK_EX):
    """Hold the lock of a folder that only this user can enter."""
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise PermissionError(f"expected a private folder at {path}")
        fcntl.flock(fd, mode)
        yield
    finally:
        os.close(fd)


def clear(path):
    """Remove what a killed build left at a path, unless a running build has it locked."""
    try:
        if not is_folder(path):
            path.unlink()
            return
        path.chmod(0o700)
        fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            shutil.rmtree(path)
        finally:
            os.close(fd)
    except OSError:
        pass  # in use, or not removable: this build has a folder of its own


@contextmanager
def workspace(target):
    """A private build folder, locked while its build lives.

    A killed build cannot remove its folder. The next build does, and leaves
    the folders of running builds alone.
    """
    root = target / "work-v1"
    with locked(root):
        for path in root.iterdir():
            clear(path)
        work = Path(tempfile.mkdtemp(dir=root))
        fd = os.open(work, os.O_DIRECTORY)
        fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        yield work
    finally:
        # Under the lock of the root, so that no other build looks at a folder that disappears.
        with locked(root):
            shutil.rmtree(work)
            os.close(fd)


class CrateCache:
    """Crate outputs by key, for every checkout that names the same folder.

    One lock covers the cache. Builders copy entries out under a shared lock,
    and only an exclusive lock replaces or evicts them.
    """

    def __init__(self, folder, work, tool, recipe):
        self.root = folder / "crates-v1"
        with locked(self.root):
            pass
        self.work = work
        self.pending = []
        self.chain = digest(recipe, tool["RATTLE_SOURCE_COMMIT"],
                            tool["RATTLE_COMPILER_SHA256"], tool["RATTLE_STDLIB_SHA256"],
                            tool["RATTLE_STD_CRATES"], tool["RATTLE_DEFAULT_PROCESSOR"], "-O3")

    def restore(self, name, source, flags, sdk):
        # Every preceding crate is passed to this invocation, including its
        # codegen exports. Include their keys even if the public ABI is stable.
        self.chain = digest(self.chain, name, source, flags, sdk)
        entry = self.root / name / self.chain
        with locked(self.root, fcntl.LOCK_SH):
            try:
                if is_folder(entry.parent) and is_folder(entry) and self._copy(entry, name):
                    os.utime(entry)  # eviction removes the entries used longest ago
                    return True
            except (OSError, identity.IdentityError):
                # A partial or corrupt entry is a miss. Nothing from it has
                # been passed to the compiler.
                pass
        self.pending.append((entry, name))
        return False

    @staticmethod
    def _record(folder, key, name):
        return json.dumps({"key": key, "sha256": identity.sha256_tree(folder, outputs(name))}).encode()

    def _copy(self, entry, name):
        with tempfile.TemporaryDirectory(dir=self.work) as temp:
            stage = Path(temp)
            for path in [RECORD, *outputs(name)]:
                if not stat.S_ISREG((entry / path).lstat().st_mode):
                    return False
                shutil.copyfile(entry / path, stage / path)
            # Check the private copy, which is what the compiler reads.
            if (stage / RECORD).read_bytes() != self._record(stage, entry.name, name):
                return False
            for path in outputs(name):
                (stage / path).replace(self.work / path)
        return True

    def publish(self):
        """Consume intermediates only after linking and input revalidation."""
        with locked(self.root):
            for entry, name in self.pending:
                with tempfile.TemporaryDirectory(dir=self.root, prefix=".new-") as temp:
                    stage = Path(temp) / "new"
                    stage.mkdir()
                    for path in outputs(name):
                        shutil.move(self.work / path, stage / path)
                    (stage / RECORD).write_bytes(self._record(stage, entry.name, name))
                    if os.path.lexists(entry.parent) and not is_folder(entry.parent):
                        entry.parent.unlink()
                    entry.parent.mkdir(exist_ok=True)
                    entry.parent.chmod(0o700)
                    if os.path.lexists(entry):
                        discard(entry)
                    stage.replace(entry)
            self._evict()
        self.pending.clear()

    def _evict(self):
        """Keep the entries used last, within both limits, and nothing else."""
        crates = [path for path in self.root.iterdir() if is_folder(path)]
        for crate in crates:
            crate.chmod(0o700)
        entries = [entry for crate in crates for entry in crate.iterdir()]
        entries.sort(key=lambda path: path.lstat().st_mtime_ns, reverse=True)
        kept, total = Counter(), 0
        for entry in entries:
            size = MAX_BYTES + 1
            if is_folder(entry) and identity.HEX64_RE.fullmatch(entry.name):
                entry.chmod(0o700)
                size = sum(path.lstat().st_size for path in entry.iterdir())
            if kept[entry.parent] == VARIANTS or total + size > MAX_BYTES:
                discard(entry)
            else:
                kept[entry.parent] += 1
                total += size
        # No other build holds the lock, so a stage left here has no owner.
        for crate in self.root.iterdir():
            if crate not in kept:
                discard(crate)
