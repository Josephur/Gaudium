"""Local, checked OpenRattle intermediates. Never reuse the host link."""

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


def digest(*inputs):
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def outputs(name):
    return [Path(f"{name}.{ext}") for ext in identity.STD_EXTENSIONS]


@contextmanager
def locked(path):
    """Serialize restores, replacements and eviction for one crate."""
    path.mkdir(mode=0o700, exist_ok=True)
    fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise PermissionError(f"expected a private cache directory at {path}")
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def regular(path):
    return stat.S_ISREG(path.lstat().st_mode)


class CrateCache:
    """Keep four variants of each crate in the builder's own target tree."""

    def __init__(self, target, work, tool, recipe):
        self.root = target / "crates-v1"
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
        parent = self.root / name
        entry = parent / self.chain
        with locked(parent):
            try:
                if stat.S_ISDIR(entry.lstat().st_mode) and self._copy(entry, name):
                    return True
            except (OSError, ValueError, identity.IdentityError):
                # A partial or corrupt entry is a miss. Nothing from it has
                # been passed to the compiler.
                pass
        self.pending.append((entry, name))
        return False

    def _copy(self, entry, name):
        record = entry / "artifacts.json"
        if not regular(record) or record.stat().st_size > 4096:
            return False
        manifest = json.loads(record.read_bytes())
        if not isinstance(manifest, dict) or manifest.get("key") != entry.name:
            return False
        files = outputs(name)
        with tempfile.TemporaryDirectory(dir=self.work) as temp:
            stage = Path(temp)
            for path in files:
                if not regular(entry / path):
                    return False
                shutil.copyfile(entry / path, stage / path)
            if identity.sha256_tree(stage, files) != manifest.get("sha256"):
                return False
            for path in files:
                (stage / path).replace(self.work / path)
        return True

    def publish(self):
        """Consume intermediates only after linking and input revalidation."""
        for entry, name in self.pending:
            parent = entry.parent
            with locked(parent), tempfile.TemporaryDirectory(dir=parent) as temp:
                stage = Path(temp) / "new"
                stage.mkdir()
                files = outputs(name)
                for path in files:
                    (self.work / path).replace(stage / path)
                record = {"key": entry.name, "sha256": identity.sha256_tree(stage, files)}
                (stage / "artifacts.json").write_text(json.dumps(record))
                if entry.exists() or entry.is_symlink():
                    entry.replace(Path(temp) / "previous")
                stage.replace(entry)
                variants = [p for p in parent.iterdir() if p != entry
                            and identity.HEX64_RE.fullmatch(p.name)
                            and stat.S_ISDIR(p.lstat().st_mode)]
                for stale in sorted(variants, key=lambda p: p.stat().st_mtime_ns, reverse=True)[3:]:
                    shutil.rmtree(stale)
        self.pending.clear()
