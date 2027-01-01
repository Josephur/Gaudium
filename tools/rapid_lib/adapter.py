"""Build a Rapid runner of a committed engine, in a private export of that commit."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
RUST = ROOT / "gaudium/src/engine/rapid"
# The NemoChonk runner is part of the engine: the files below, compiled behind this Cargo feature.
RUNNER = Path("gaudium/src/engine/rapid")
FAMILY_RUNNER = Path("gaudium/src/engine/rapid_family.rs")
FAMILY_SHARED = ("group.rs", "live_wire.rs", "overlay.rs", "plan.rs")
MANIFEST = Path("gaudium/Cargo.toml")
FEATURE = "rapid-stage"
TARGETS = ("rapid-stage", "rapid-family")
BUILDERS = ("auto", "native", "cargo")
SDK_ENV = "GAUDIUM_RAPID_SDK"
NATIVE_CACHE_ENV = "GAUDIUM_RAPID_NATIVE_CACHE"
NATIVE_DRIVER = Path("tools/rattle/native")


def git(tree, *args):
    return subprocess.check_output(["git", "-C", str(tree), *args], stderr=subprocess.PIPE)


def revision(tree, ref):
    try:
        return git(tree, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode().strip()
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"cannot find engine revision {ref!r} in {tree}. Use --engine COMMIT") from exc


def _check_target(target):
    if target not in TARGETS:
        raise ValueError(f"unknown Rapid runner target {target!r}. Expected one of {', '.join(TARGETS)}")


def _check_builder(builder):
    if builder not in BUILDERS:
        raise ValueError(f"unknown Rapid builder {builder!r}. Expected one of {', '.join(BUILDERS)}")


def compatible(tree, rev, target="rapid-stage"):
    """An engine carries its own runner. This client must be the one that belongs to it."""
    _check_target(target)
    try:
        manifest = git(tree, "show", f"{rev}:{MANIFEST}").decode()
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"{rev[:12]} has no {MANIFEST}. Select a Gaudium engine with --engine COMMIT") from exc
    if not re.search(rf"^{re.escape(target)}\s*=", manifest, re.M):
        raise ValueError(f"{rev[:12]} is older than this tool: its engine has no feature {target}. "
                         "Select a newer engine with --engine COMMIT, or use the tools/rapid of that commit")
    if target == "rapid-stage":
        theirs = {}
        for line in git(tree, "ls-tree", rev, f"{RUNNER}/").decode().splitlines():
            meta, name = line.split("\t")
            theirs[Path(name).name] = meta.split()[2]
        mine = sorted(RUST.glob("*.rs"))
        ours = dict(zip((path.name for path in mine), git(tree, "hash-object", "--no-filters", "--", *mine).decode().split()))
    else:
        rel_paths = [FAMILY_RUNNER, *(RUNNER / name for name in FAMILY_SHARED)]
        theirs = {}
        for rel in rel_paths:
            lines = git(tree, "ls-tree", rev, str(rel)).decode().splitlines()
            if lines:
                theirs[rel.as_posix()] = lines[0].split("\t")[0].split()[2]
        mine = [ROOT / rel for rel in rel_paths]
        ours = dict(zip((rel.as_posix() for rel in rel_paths),
                        git(tree, "hash-object", "--no-filters", "--", *mine).decode().split()))
    differ = sorted(name for name in theirs.keys() | ours.keys() if theirs.get(name) != ours.get(name))
    if differ:
        raise ValueError(f"the runner of {rev[:12]} is not the one of this tool ({', '.join(differ)}). "
                         "Commit a change to the runner first, or use the tools/rapid of that commit")


def export(tree, rev, target_dir, target="rapid-stage"):
    compatible(tree, rev, target=target)
    with subprocess.Popen(["git", "-C", str(tree), "archive", rev], stdout=subprocess.PIPE) as archive:
        subprocess.run(["tar", "-xf", "-", "-C", str(target_dir)], stdin=archive.stdout, check=True)
        if archive.wait():
            raise ValueError("engine export failed")


def _native_supported_in_rev(tree, rev, target):
    try:
        driver = git(tree, "show", f"{rev}:{NATIVE_DRIVER}").decode()
    except subprocess.CalledProcessError:
        return False
    return f'"{target}"' in driver


def resolve_builder(tree, rev, target="rapid-stage", builder="auto", sdk=None):
    """Resolve the effective builder ('native' or 'cargo') and optional SDK directory."""
    _check_target(target)
    _check_builder(builder)
    raw_sdk = str(sdk) if sdk is not None else os.environ.get(SDK_ENV, "")
    sdk_dir = Path(raw_sdk).expanduser().resolve() if raw_sdk.strip() else None
    rattle_home = os.environ.get("RATTLE_HOME", "").strip()
    if builder == "cargo":
        return "cargo", None
    if builder == "native":
        missing = []
        if not rattle_home:
            missing.append("RATTLE_HOME")
        if sdk_dir is None:
            missing.append(f"--sdk (or {SDK_ENV})")
        if missing:
            raise ValueError(
                f"native Rapid build needs {' and '.join(missing)}: the pinned OpenRattle checkout "
                "and the prebuilt G2CFirm OpenRattle SDK. Use --build cargo without them"
            )
        if not (sdk_dir / "sdk.json").is_file():
            raise ValueError(
                f"native Rapid build expected a prebuilt G2CFirm OpenRattle SDK at {sdk_dir} "
                "(missing sdk.json). Use --build cargo without it"
            )
        if not _native_supported_in_rev(tree, rev, target):
            raise ValueError(
                f"{rev[:12]} does not support native OpenRattle builds of {target}. "
                "Select a newer engine with --engine COMMIT or use --build cargo"
            )
        return "native", sdk_dir
    # auto: prefer native OpenRattle when both RATTLE_HOME and a prebuilt SDK are configured
    # and the selected commit supports native builds of this target; otherwise fall back to Cargo.
    if rattle_home and sdk_dir is not None and (sdk_dir / "sdk.json").is_file() \
            and _native_supported_in_rev(tree, rev, target):
        return "native", sdk_dir
    return "cargo", None


def _native_toolchain_info(sdk_dir):
    rattle_dir = ROOT / "tools/rattle"
    if str(rattle_dir) not in sys.path:
        sys.path.insert(0, str(rattle_dir))
    import identity  # noqa: E402
    try:
        report, tool = identity.inspect_toolchain(mode="build")
    except identity.IdentityError as exc:
        raise ValueError(f"native OpenRattle toolchain check failed: {exc}") from exc
    cc = os.environ.get("CC") or "cc"
    found = shutil.which(cc)
    if found is None:
        raise ValueError(f"cannot find C compiler {cc!r} for native Rapid build")
    cc_version = subprocess.check_output(
        [found, "--version"], env={**os.environ, "LC_ALL": "C"}, text=True
    ).splitlines()[0]
    cc_sha = identity.sha256_file(Path(found).resolve())
    return {
        "source": report["source"]["commit"],
        "compiler": tool["RATTLE_COMPILER_SHA256"],
        "stdlib": tool["RATTLE_STDLIB_SHA256"],
        "processor": tool["RATTLE_DEFAULT_PROCESSOR"],
        "std_crates": tool["RATTLE_STD_CRATES"],
        "sdk_json": hashlib.sha256((sdk_dir / "sdk.json").read_bytes()).hexdigest(),
        "cc": cc_version,
        "cc_sha256": cc_sha,
    }


def cache_key(rev, target="rapid-stage", mode="cargo", sdk_dir=None, native_info=None):
    """Compute the cache key covering revision, target, builder mode, toolchain and flags."""
    _check_target(target)
    digest = hashlib.sha256()
    digest.update(f"mode={mode}\ntarget={target}\nrev={rev}\n".encode())
    digest.update(Path(__file__).read_bytes())
    build_commit = os.environ.get("GAUDIUM_BUILD_COMMIT", "")
    if mode == "native":
        info = native_info if native_info is not None else _native_toolchain_info(sdk_dir)
        digest.update(json.dumps(info, sort_keys=True).encode())
        digest.update(f"\nGAUDIUM_BUILD_COMMIT={build_commit or rev[:12]}\n".encode())
    else:
        compiler = subprocess.check_output(["rustc", "-vV"])
        digest.update(compiler)
        for key in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_TARGET", "GAUDIUM_BUILD_COMMIT"):
            digest.update(f"{key}={os.environ.get(key, '')}\n".encode())
    return digest.hexdigest()


def build(tree, rev, dest, *, target="rapid-stage", builder="auto", sdk=None, native_cache=None):
    """Check runner compatibility on every build request, including cache hits."""
    compatible(tree, rev, target=target)
    mode, sdk_dir = resolve_builder(tree, rev, target=target, builder=builder, sdk=sdk)
    dest = Path(dest).resolve()
    dest.mkdir(exist_ok=True, parents=True)
    with (dest / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _build(tree, rev, dest, target=target, mode=mode, sdk_dir=sdk_dir, native_cache=native_cache)


def _cached_valid(cache, target, mode):
    result = cache / target
    sha_file = cache / "sha256"
    if not (result.is_file() and sha_file.is_file()):
        return None
    digest = hashlib.sha256(result.read_bytes()).hexdigest()
    if sha_file.read_text().strip() != digest:
        return None
    if mode == "native":
        manifest = cache / f"{target}.json"
        if not manifest.is_file():
            return None
        try:
            info = json.loads(manifest.read_text())
        except (OSError, ValueError):
            return None
        if info.get("program") != target or info.get("binary_sha256") != digest:
            return None
    return result


def _build(tree, rev, dest, *, target="rapid-stage", mode="cargo", sdk_dir=None, native_cache=None):
    key = cache_key(rev, target=target, mode=mode, sdk_dir=sdk_dir)
    cache = dest / key
    hit = _cached_valid(cache, target, mode)
    if hit is not None:
        return hit
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work = Path(tmp)
        export(tree, rev, work, target=target)
        if mode == "native":
            built, manifest = _compile_native(work, rev, target, dest, sdk_dir, native_cache)
        else:
            built, manifest = _compile_cargo(work, target), None
        cache.mkdir(exist_ok=True)
        saved = work / target
        shutil.copy2(built, saved)
        digest = hashlib.sha256(saved.read_bytes()).hexdigest()
        (work / "sha256").write_text(digest)
        if manifest is not None:
            saved_manifest = work / f"{target}.json"
            shutil.copy2(manifest, saved_manifest)
            saved_manifest.replace(cache / f"{target}.json")
        saved.replace(cache / target)
        (work / "sha256").replace(cache / "sha256")
        return cache / target


def _compile_native(work, rev, target, dest, sdk_dir, native_cache):
    crate_cache = (
        Path(native_cache).expanduser().resolve()
        if native_cache is not None
        else Path(os.environ[NATIVE_CACHE_ENV]).expanduser().resolve()
        if os.environ.get(NATIVE_CACHE_ENV, "").strip()
        else dest / "openrattle-cache"
    )
    crate_cache.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "CARGO_TARGET_DIR": str(work / "target"),
        "GAUDIUM_BUILD_COMMIT": os.environ.get("GAUDIUM_BUILD_COMMIT") or rev[:12],
        "HABANA_VISIBLE_DEVICES": "",
        "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
    }
    cmd = [
        sys.executable, "-B", str(work / NATIVE_DRIVER), target,
        "--sdk", str(sdk_dir), "--cache", str(crate_cache),
    ]
    proc = subprocess.run(cmd, cwd=work, env=env, stdout=subprocess.PIPE, text=True)
    if proc.returncode:
        raise ValueError(f"native OpenRattle build of {target} failed. No card requested")
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"native OpenRattle build of {target} reported no executable. No card requested")
    built = Path(lines[-1])
    manifest = built.with_suffix(".json")
    if not built.is_file() or not manifest.is_file():
        raise ValueError(f"native OpenRattle build of {target} produced no executable or manifest. No card requested")
    return built, manifest


def _compile_cargo(work, target):
    # Use Cargo's reported executable, including when a site supplies a shared target directory.
    cmd = [
        "cargo", "build", "--locked", "--release", "-p", "gaudium",
        "--features", target, "--bin", target, "--message-format=json",
    ]
    built = None
    with subprocess.Popen(cmd, cwd=work / "gaudium", stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            item = json.loads(line)
            if item.get("reason") == "compiler-message":
                message = item["message"]
                detail = message.get("rendered", "")
                if message["level"] == "error" or "engine/rapid/" in detail or "engine/rapid_family.rs" in detail:
                    print(detail, file=sys.stderr)
            if item.get("target", {}).get("name") == target and item.get("executable"):
                built = Path(item["executable"])
    if proc.returncode or not built:
        raise ValueError("engine build failed. No card requested")
    return built
