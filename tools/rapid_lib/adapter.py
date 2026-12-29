"""Build the NemoChonk runner of a committed engine, in a private export of that commit."""
import fcntl
import hashlib
import json
import sys
import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
RUST = ROOT / "gaudium/src/engine/rapid"
# The runner is part of the engine: the files below, compiled behind this Cargo feature.
RUNNER = Path("gaudium/src/engine/rapid")
MANIFEST = Path("gaudium/Cargo.toml")
FEATURE = "rapid-stage"


def git(tree, *args):
    return subprocess.check_output(["git", "-C", str(tree), *args], stderr=subprocess.PIPE)


def revision(tree, ref):
    try:
        return git(tree, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode().strip()
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"cannot find engine revision {ref!r} in {tree}. Use --engine COMMIT") from exc


def compatible(tree, rev):
    """An engine carries its own runner. This client must be the one that belongs to it."""
    try:
        manifest = git(tree, "show", f"{rev}:{MANIFEST}").decode()
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"{rev[:12]} has no {MANIFEST}. Select a Gaudium engine with --engine COMMIT") from exc
    if not re.search(rf"^{FEATURE}\s*=", manifest, re.M):
        raise ValueError(f"{rev[:12]} is older than this tool: its engine has no feature {FEATURE}. "
                         "Select a newer engine with --engine COMMIT, or use the tools/rapid of that commit")
    theirs = {}
    for line in git(tree, "ls-tree", rev, f"{RUNNER}/").decode().splitlines():
        meta, name = line.split("\t")
        theirs[Path(name).name] = meta.split()[2]
    mine = sorted(RUST.glob("*.rs"))
    ours = dict(zip((path.name for path in mine), git(tree, "hash-object", "--no-filters", "--", *mine).decode().split()))
    differ = sorted(name for name in theirs.keys() | ours.keys() if theirs.get(name) != ours.get(name))
    if differ:
        raise ValueError(f"the runner of {rev[:12]} is not the one of this tool ({', '.join(differ)}). "
                         "Commit a change to the runner first, or use the tools/rapid of that commit")


def export(tree, rev, target):
    compatible(tree, rev)
    with subprocess.Popen(["git", "-C", str(tree), "archive", rev], stdout=subprocess.PIPE) as archive:
        subprocess.run(["tar", "-xf", "-", "-C", str(target)], stdin=archive.stdout, check=True)
        if archive.wait():
            raise ValueError("engine export failed")


def build(tree, rev, dest):
    """Check runner compatibility on every build request, including cache hits."""
    compatible(tree, rev)
    dest = Path(dest).resolve()
    dest.mkdir(exist_ok=True, parents=True)
    with (dest/".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _build(tree, rev, dest)


def _build(tree, rev, dest):
    compiler = subprocess.check_output(["rustc", "-vV"])
    # (the commit names the runner too)
    digest = hashlib.sha256(rev.encode() + compiler + Path(__file__).read_bytes())
    for key in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_TARGET"):
        digest.update(f"{key}={os.environ.get(key, '')}\n".encode())
    cache = dest / digest.hexdigest()
    result = cache / "rapid-stage"
    if result.is_file() and (cache / "sha256").is_file() and (cache / "sha256").read_text().strip() == hashlib.sha256(result.read_bytes()).hexdigest():
        return result
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        target = Path(tmp)
        export(tree, rev, target)
        # Use Cargo's reported executable, including when a site supplies a shared target directory.
        cmd = ["cargo", "build", "--locked", "--release", "-p", "gaudium", "--features", FEATURE, "--bin", "rapid-stage", "--message-format=json"]
        built = None
        with subprocess.Popen(cmd, cwd=target / "gaudium", stdout=subprocess.PIPE, text=True) as proc:
            for line in proc.stdout:
                item = json.loads(line)
                if item.get("reason") == "compiler-message":
                    message = item["message"]
                    detail = message.get("rendered", "")
                    if message["level"] == "error" or "engine/rapid/" in detail:
                        print(detail, file=sys.stderr)
                if item.get("target", {}).get("name") == "rapid-stage" and item.get("executable"):
                    built = Path(item["executable"])
        if proc.returncode or not built:
            raise ValueError("engine build failed. No card requested")
        cache.mkdir(exist_ok=True)
        saved = target / "rapid-stage"
        shutil.copy2(built, saved)
        (target / "sha256").write_text(hashlib.sha256(saved.read_bytes()).hexdigest())
        saved.replace(result)
        (target / "sha256").replace(cache / "sha256")
        return result
