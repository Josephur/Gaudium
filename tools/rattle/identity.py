#!/usr/bin/env python3
"""Verify OpenRattle toolchain, library, and Gaudium Rattle source identity.

Gaudium requires an explicit OpenRattle checkout (via RATTLE_HOME) and fails
closed on:
  - unset RATTLE_HOME (no fallback to PATH or /usr/local/lib/rattle),
  - non-OpenRattle checkouts (upstream Anthropic Rattle or unrelated trees),
  - legacy non-OpenRattle commit 3237c1496 (even via override),
  - missing or non-matching git source commit (unless explicitly matched by
    GAUDIUM_OPENRATTLE_COMMIT),
  - dirty tracked worktrees (unless GAUDIUM_OPENRATTLE_ALLOW_DIRTY=1),
  - missing or non-matching compiler SHA-256 (unless explicitly matched by
    GAUDIUM_OPENRATTLE_COMPILER_SHA256),
  - a missing or malformed compiler stamp, which proof artifacts must carry
    (the pin's `compiler_stamp`, or GAUDIUM_OPENRATTLE_COMPILER_STAMP for a
    candidate compiler),
  - missing, stale, or non-matching standard library aggregate SHA-256 in
    build mode (unless explicitly matched by GAUDIUM_OPENRATTLE_STDLIB_SHA256).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 2
HEX16_RE = re.compile(r"^[0-9a-f]{16}$")
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
FORBIDDEN_LEGACY_COMMIT_PREFIXES = ("3237c1496",)
# How a native executable is linked. Its record, its package and the choice of the release executable name it.
NATIVE_LINK = "openrattle-native-unproved"
# What a processor level needs of /proc/cpuinfo. `pni` is SSE3 and `abm` is LZCNT. Linux lists the AVX flags only
# when it saves the YMM state.
PROCESSOR_FLAGS = {"x86-64-v3": frozenset((
    "cx16", "lahf_lm", "popcnt", "pni", "sse4_1", "sse4_2", "ssse3",
    "avx", "avx2", "bmi1", "bmi2", "f16c", "fma", "abm", "movbe", "xsave"))}
STD_EXTENSIONS = ("rti", "rtc", "rtg", "rtb", "rto")
WRAPPER_FILES = (
    "cargo",
    "identity.py",
    "join-cc",
    "openrattle.pin",
    "prove",
)


class IdentityError(RuntimeError):
    """Raised when toolchain or source identity verification fails closed."""


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def tools_dir() -> Path:
    return Path(__file__).resolve().parent


def load_pin(pin_path: Path | None = None) -> dict[str, str]:
    path = pin_path or (tools_dir() / "openrattle.pin")
    if not path.is_file():
        raise IdentityError(f"missing OpenRattle pin file: {path.name}")
    pin: dict[str, str] = {}
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise IdentityError(f"malformed pin entry at {path.name}:{lineno}")
        key, value = line.split("=", 1)
        pin[key.strip()] = value.strip()
    required = (
        "fork_repo",
        "source_commit",
        "compiler_sha256",
        "compiler_stamp",
        "stdlib_sha256",
        "std_crates",
        "default_processor",
    )
    missing = [k for k in required if not pin.get(k)]
    if missing:
        raise IdentityError(f"incomplete pin file ({path.name}): missing {', '.join(missing)}")
    if not HEX40_RE.match(pin["source_commit"]):
        raise IdentityError(f"invalid pinned source_commit in {path.name}")
    if not HEX64_RE.match(pin["compiler_sha256"]):
        raise IdentityError(f"invalid pinned compiler_sha256 in {path.name}")
    if not HEX16_RE.match(pin["compiler_stamp"]):
        raise IdentityError(f"invalid pinned compiler_stamp in {path.name} (expected 16 hex digits)")
    if pin["stdlib_sha256"] != "pending" and not HEX64_RE.match(pin["stdlib_sha256"]):
        raise IdentityError(
            f"invalid pinned stdlib_sha256 in {path.name} (expected 64-hex SHA-256 or 'pending')"
        )
    return pin


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_records(records) -> str:
    """Hash path and digest pairs in the same order as the SDK manifest."""
    h = hashlib.sha256()
    for rel, digest in sorted(records):
        h.update(f"{digest}  {rel.as_posix()}\n".encode("utf-8"))
    return h.hexdigest()


def sha256_tree(root: Path, rel_files: list[Path] | None = None) -> str:
    """Deterministic digest of a directory tree or explicit relative file list."""
    if rel_files is None:
        if not root.is_dir():
            raise IdentityError(f"expected directory: {root}")
        rel_files = [p.relative_to(root) for p in root.rglob("*") if p.is_file()]

    def record(rel):
        full = root / rel
        if not full.is_file():
            raise IdentityError(f"missing tracked input file: {rel}")
        return rel, sha256_file(full)

    return sha256_records(record(rel) for rel in rel_files)


def parse_hex_allowlist(env_name: str, raw: str, pattern: re.Pattern[str], label: str) -> list[str]:
    values = [item.strip().lower() for item in raw.split(",") if item.strip()]
    if not values:
        raise IdentityError(f"{env_name} is set but empty; pass a {label} or unset it")
    for val in values:
        if not pattern.match(val):
            raise IdentityError(f"{env_name} contains invalid {label}: {val!r}")
    return values


def verify_openrattle_markers(rattle_home: Path) -> None:
    """Reject non-OpenRattle checkouts (including upstream Anthropic Rattle)."""
    module_bazel = rattle_home / "MODULE.bazel"
    if not module_bazel.is_file():
        raise IdentityError(
            "RATTLE_HOME is not a Rattle module directory (missing MODULE.bazel); "
            "point RATTLE_HOME to the `rattle/` directory inside an OpenRattle checkout"
        )
    module_text = module_bazel.read_text(encoding="utf-8", errors="replace")
    if 'module(name = "rattle")' not in module_text:
        raise IdentityError('RATTLE_HOME/MODULE.bazel does not declare module(name = "rattle")')

    fork_root = rattle_home.parent
    notice = fork_root / "NOTICE"
    fork_changes = fork_root / "FORK-CHANGES.yaml"
    rattle_readme = rattle_home / "README.md"

    missing_markers: list[str] = []
    if not notice.is_file():
        missing_markers.append("../NOTICE")
    else:
        notice_text = notice.read_text(encoding="utf-8", errors="replace")
        if "Open Rattle" not in notice_text or "openrattleorg/rattle" not in notice_text:
            raise IdentityError(
                "RATTLE_HOME parent NOTICE does not identify OpenRattle "
                "(expected Open Rattle and openrattleorg/rattle); upstream/old Rattle is rejected"
            )
    if not fork_changes.is_file():
        missing_markers.append("../FORK-CHANGES.yaml")
    if not rattle_readme.is_file():
        missing_markers.append("README.md")
    else:
        readme_text = rattle_readme.read_text(encoding="utf-8", errors="replace")
        if "Open Rattle" not in readme_text:
            raise IdentityError(
                "RATTLE_HOME/README.md does not carry the Open Rattle fork notice; "
                "upstream/old Rattle is rejected"
            )
    if missing_markers:
        raise IdentityError(
            "RATTLE_HOME is not an OpenRattle fork checkout "
            f"(missing {', '.join(missing_markers)}); upstream/old Rattle is not supported"
        )


def verify_git_identity(
    rattle_home: Path,
    pinned_commit: str,
    env: dict[str, str],
) -> tuple[str, bool, bool]:
    """Verify git HEAD commit and cleanliness of the OpenRattle checkout."""
    rev = subprocess.run(
        ["git", "-C", str(rattle_home), "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if rev.returncode != 0:
        raise IdentityError(
            "RATTLE_HOME is not inside a readable OpenRattle git checkout "
            f"(git rev-parse HEAD failed: {rev.stderr.strip() or 'unknown error'})"
        )
    commit = rev.stdout.strip().lower()
    if not HEX40_RE.match(commit):
        raise IdentityError(f"unexpected git commit id from RATTLE_HOME: {commit!r}")
    if any(commit.startswith(prefix) for prefix in FORBIDDEN_LEGACY_COMMIT_PREFIXES):
        raise IdentityError(
            f"refused legacy non-OpenRattle commit {commit}; Gaudium requires OpenRattle"
        )

    override_raw = env.get("GAUDIUM_OPENRATTLE_COMMIT")
    if override_raw is not None:
        allowed = parse_hex_allowlist(
            "GAUDIUM_OPENRATTLE_COMMIT", override_raw, HEX40_RE, "40-hex git commit SHA"
        )
        if any(
            item.startswith(prefix)
            for item in allowed
            for prefix in FORBIDDEN_LEGACY_COMMIT_PREFIXES
        ):
            raise IdentityError(
                "GAUDIUM_OPENRATTLE_COMMIT names a forbidden legacy non-OpenRattle commit"
            )
        override_used = True
    else:
        allowed = [pinned_commit.lower()]
        override_used = False

    if commit not in allowed:
        hint = (
            "update the OpenRattle checkout to the pinned commit or explicitly pass "
            "GAUDIUM_OPENRATTLE_COMMIT=<commit>"
            if not override_used
            else "GAUDIUM_OPENRATTLE_COMMIT does not match the checkout HEAD"
        )
        raise IdentityError(
            f"OpenRattle source commit mismatch: checkout has {commit}, "
            f"expected {', '.join(allowed)} ({hint})"
        )

    status = subprocess.run(
        ["git", "-C", str(rattle_home), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=False,
    )
    if status.returncode != 0:
        raise IdentityError(
            f"failed to inspect OpenRattle git worktree status: {status.stderr.strip()}"
        )
    dirty = bool(status.stdout.strip())
    if dirty and env.get("GAUDIUM_OPENRATTLE_ALLOW_DIRTY") != "1":
        raise IdentityError(
            "OpenRattle checkout has modified tracked files; clean the checkout or set "
            "GAUDIUM_OPENRATTLE_ALLOW_DIRTY=1 to acknowledge a local compiler/library edit"
        )
    return commit, dirty, override_used


def resolve_compiler_stamp(pinned_stamp: str, env: dict[str, str]) -> tuple[str, bool]:
    """The stamp that the accepted compiler writes into the header of every file it makes.

    It is a fact about one compiler binary, pinned beside that binary's SHA-256. A candidate
    compiler accepted with GAUDIUM_OPENRATTLE_COMPILER_SHA256 has its own stamp, which
    GAUDIUM_OPENRATTLE_COMPILER_STAMP names. Proof artifacts with another stamp are refused.
    """
    override_raw = env.get("GAUDIUM_OPENRATTLE_COMPILER_STAMP")
    if override_raw is None:
        return pinned_stamp, False
    values = parse_hex_allowlist(
        "GAUDIUM_OPENRATTLE_COMPILER_STAMP", override_raw, HEX16_RE, "16-hex compiler stamp"
    )
    if len(values) != 1:
        raise IdentityError("GAUDIUM_OPENRATTLE_COMPILER_STAMP takes exactly one compiler stamp")
    return values[0], True


def verify_compiler(
    rattle_home: Path,
    pinned_sha256: str,
    env: dict[str, str],
) -> tuple[Path, str, bool, list[str]]:
    compiler = rattle_home / "build" / "rattle"
    if not compiler.is_file():
        raise IdentityError(
            "missing OpenRattle compiler at $RATTLE_HOME/build/rattle; "
            "build OpenRattle first (no fallback to PATH)"
        )
    if not os.access(compiler, os.X_OK):
        raise IdentityError("$RATTLE_HOME/build/rattle is not executable")

    actual_sha = sha256_file(compiler)
    override_raw = env.get("GAUDIUM_OPENRATTLE_COMPILER_SHA256")
    if override_raw is not None:
        allowed = parse_hex_allowlist(
            "GAUDIUM_OPENRATTLE_COMPILER_SHA256", override_raw, HEX64_RE, "64-hex SHA-256"
        )
        override_used = True
    else:
        allowed = [pinned_sha256.lower()]
        override_used = False

    if actual_sha not in allowed:
        hint = (
            "rebuild/install the pinned OpenRattle compiler or explicitly pass "
            "GAUDIUM_OPENRATTLE_COMPILER_SHA256=<sha256>"
            if not override_used
            else "GAUDIUM_OPENRATTLE_COMPILER_SHA256 does not match build/rattle"
        )
        raise IdentityError(
            f"OpenRattle compiler SHA-256 mismatch: found {actual_sha}, "
            f"expected {', '.join(allowed)} ({hint})"
        )

    try:
        probe = subprocess.run(
            [str(compiler), "--print", "target-list"],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise IdentityError(f"failed to execute OpenRattle compiler build/rattle: {exc}") from exc
    if probe.returncode != 0:
        raise IdentityError(
            "OpenRattle compiler failed `--print target-list` "
            f"(exit {probe.returncode}: {probe.stderr.strip() or probe.stdout.strip()})"
        )
    targets = [line.strip() for line in probe.stdout.splitlines() if line.strip()]
    if "x86_64-linux" not in targets:
        raise IdentityError(
            f"OpenRattle compiler target-list does not include x86_64-linux: {targets}"
        )
    return compiler, actual_sha, override_used, targets


def verify_stdlib(
    rattle_home: Path,
    compiler: Path,
    std_crates: list[str],
    pinned_stdlib_sha256: str,
    env: dict[str, str],
    require_built: bool,
) -> dict[str, Any]:
    library_dir = rattle_home / "bazel-bin" / "library"
    compiler_mtime = compiler.stat().st_mtime
    crates_info: dict[str, dict[str, str]] = {}
    aggregate = hashlib.sha256()

    override_raw = env.get("GAUDIUM_OPENRATTLE_STDLIB_SHA256")
    if override_raw is not None:
        allowed = parse_hex_allowlist(
            "GAUDIUM_OPENRATTLE_STDLIB_SHA256", override_raw, HEX64_RE, "64-hex SHA-256"
        )
        override_used = True
    elif pinned_stdlib_sha256 == "pending":
        allowed = []
        override_used = False
    else:
        allowed = [pinned_stdlib_sha256.lower()]
        override_used = False

    if not library_dir.is_dir():
        if require_built:
            raise IdentityError(
                "missing built OpenRattle standard library at $RATTLE_HOME/bazel-bin/library "
                "(build //library/std in your OpenRattle checkout)"
            )
        return {
            "present": False,
            "stdlib_sha256": None,
            "pinned_stdlib_sha256": pinned_stdlib_sha256,
            "override_used": override_used,
            "crates": {},
        }

    for crate in std_crates:
        crate_dir = library_dir / crate
        entry: dict[str, str] = {}
        for ext in STD_EXTENSIONS:
            artifact = crate_dir / f"{crate}.{ext}"
            if not artifact.is_file():
                if require_built:
                    raise IdentityError(
                        f"missing built OpenRattle standard library artifact: "
                        f"bazel-bin/library/{crate}/{crate}.{ext} (build //library/std)"
                    )
                return {
                    "present": False,
                    "stdlib_sha256": None,
                    "pinned_stdlib_sha256": pinned_stdlib_sha256,
                    "override_used": override_used,
                    "crates": {},
                }
            st = artifact.stat()
            if st.st_size == 0:
                raise IdentityError(
                    f"empty OpenRattle standard library artifact: library/{crate}/{crate}.{ext}"
                )
            if st.st_mtime < compiler_mtime:
                raise IdentityError(
                    f"stale OpenRattle standard library artifact library/{crate}/{crate}.{ext} "
                    "(older than build/rattle); rebuild //library/std"
                )
            digest = sha256_file(artifact)
            entry[ext] = digest
            aggregate.update(f"{digest}  {crate}/{crate}.{ext}\n".encode("utf-8"))
        crates_info[crate] = entry

    actual_stdlib_sha = aggregate.hexdigest()
    if require_built:
        if not allowed:
            raise IdentityError(
                f"stdlib_sha256 in tools/rattle/openrattle.pin is 'pending' "
                f"(observed aggregate stdlib SHA-256: {actual_stdlib_sha}); "
                f"pin stdlib_sha256 in tools/rattle/openrattle.pin or pass "
                f"GAUDIUM_OPENRATTLE_STDLIB_SHA256={actual_stdlib_sha}"
            )
        if actual_stdlib_sha not in allowed:
            hint = (
                "rebuild //library/std for the pinned OpenRattle package or explicitly pass "
                "GAUDIUM_OPENRATTLE_STDLIB_SHA256=<sha256>"
                if not override_used
                else "GAUDIUM_OPENRATTLE_STDLIB_SHA256 does not match bazel-bin/library"
            )
            raise IdentityError(
                f"OpenRattle standard library SHA-256 mismatch: found {actual_stdlib_sha}, "
                f"expected {', '.join(allowed)} ({hint})"
            )

    return {
        "present": True,
        "stdlib_sha256": actual_stdlib_sha,
        "pinned_stdlib_sha256": pinned_stdlib_sha256,
        "override_used": override_used,
        "crates": crates_info,
    }


def detect_host_cpu_features() -> dict[str, Any]:
    flags: set[str] = set()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("flags"):
                _, _, rhs = line.partition(":")
                flags.update(rhs.split())
                break
    v3_required = PROCESSOR_FLAGS["x86-64-v3"]
    v4_required = (
        "avx512f",
        "avx512bw",
        "avx512cd",
        "avx512dq",
        "avx512vl",
        "avx512vbmi",
        "avx512_vbmi2",
        "avx512_vnni",
        "avx512_vpopcntdq",
    )
    return {
        "x86_64_v3_ready": all(flag in flags for flag in v3_required),
        "x86_64_v4_vbmi2_vnni_vpopcntdq_ready": all(flag in flags for flag in v4_required),
        "observed_subset": sorted(f for f in flags if f in set(v3_required) | set(v4_required)),
    }


def compute_gaudium_sources(root: Path) -> dict[str, str]:
    rt_root = root / "gaudium" / "rattle" / "rt"
    rattle_tools = root / "tools" / "rattle"

    src_hash = sha256_tree(rt_root / "src")
    proofs_hash = sha256_tree(rt_root / "proofs")
    bazel_hash = sha256_tree(rt_root, [Path("BUILD.bazel"), Path("MODULE.bazel")])
    rust_bridge_hash = sha256_tree(
        root / "gaudium" / "rattle",
        [Path("Cargo.toml"), Path("build.rs")]
        + sorted(
            Path("src") / p.relative_to(root / "gaudium" / "rattle" / "src")
            for p in (root / "gaudium" / "rattle" / "src").rglob("*")
            if p.is_file()
        ),
    )
    wrapper_hash = sha256_tree(rattle_tools, [Path(name) for name in WRAPPER_FILES])
    return {
        "gaudium_rt_src_sha256": src_hash,
        "gaudium_rt_proofs_sha256": proofs_hash,
        "gaudium_rt_bazel_sha256": bazel_hash,
        "gaudium_rattle_bridge_sha256": rust_bridge_hash,
        "tools_rattle_wrappers_sha256": wrapper_hash,
    }


def inspect_toolchain(
    *,
    mode: str,
    rattle_home_raw: str | None = None,
    env: dict[str, str] | None = None,
    pin_path: Path | None = None,
    gaudium_root: Path | None = None,
    include_paths: bool = False,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Verify the OpenRattle toolchain and return (public_report, local_paths)."""
    active_env = dict(os.environ if env is None else env)
    pin = load_pin(pin_path)
    root = gaudium_root or repo_root()

    raw_home = active_env.get("RATTLE_HOME", "") if rattle_home_raw is None else rattle_home_raw
    if not raw_home.strip():
        raise IdentityError(
            "RATTLE_HOME is not set; Gaudium requires an explicit OpenRattle checkout "
            "(no fallback to PATH or /usr/local/lib/rattle). "
            "Set RATTLE_HOME=/path/to/openrattle/rattle (see docs/rattle.md)."
        )
    rattle_home = Path(raw_home).expanduser().resolve()
    if not rattle_home.is_dir():
        raise IdentityError("RATTLE_HOME does not exist or is not a directory")

    verify_openrattle_markers(rattle_home)
    commit, dirty, commit_override = verify_git_identity(
        rattle_home, pin["source_commit"], active_env
    )
    compiler, compiler_sha, compiler_override, target_list = verify_compiler(
        rattle_home, pin["compiler_sha256"], active_env
    )
    compiler_stamp, stamp_override = resolve_compiler_stamp(pin["compiler_stamp"], active_env)
    std_crates = [c.strip() for c in pin["std_crates"].split(",") if c.strip()]
    stdlib = verify_stdlib(
        rattle_home,
        compiler,
        std_crates,
        pin["stdlib_sha256"],
        active_env,
        require_built=(mode == "build"),
    )
    sources = compute_gaudium_sources(root)

    cache_input = hashlib.sha256()
    for key in (
        "gaudium_rt_src_sha256",
        "gaudium_rt_proofs_sha256",
        "gaudium_rt_bazel_sha256",
        "gaudium_rattle_bridge_sha256",
        "tools_rattle_wrappers_sha256",
    ):
        cache_input.update(f"{key}={sources[key]}\n".encode("utf-8"))
    cache_input.update(f"source_commit={commit}\n".encode("utf-8"))
    cache_input.update(f"compiler_sha256={compiler_sha}\n".encode("utf-8"))
    cache_input.update(f"stdlib_sha256={stdlib['stdlib_sha256'] or ''}\n".encode("utf-8"))
    build_cache_key = cache_input.hexdigest()

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "fork": {
            "required_repo": pin["fork_repo"],
            "verified_openrattle_markers": True,
            "implicit_path_fallback": False,
        },
        "source": {
            "commit": commit,
            "pinned_commit": pin["source_commit"],
            "override_used": commit_override,
            "git_dirty": dirty,
        },
        "compiler": {
            "sha256": compiler_sha,
            "pinned_sha256": pin["compiler_sha256"],
            "override_used": compiler_override,
            "header_stamp": compiler_stamp,
            "header_stamp_override_used": stamp_override,
            "target_list": target_list,
            "default_processor": pin["default_processor"],
        },
        "stdlib": stdlib,
        "gaudium_sources": sources,
        "host_cpu": detect_host_cpu_features(),
        "build_cache_key": build_cache_key,
    }
    local_paths = {
        "RATTLE_HOME": str(rattle_home),
        "RATTLE_COMPILER": str(compiler),
        "RATTLE_LIBRARY": str(rattle_home / "bazel-bin" / "library"),
        "RATTLE_STD_CRATES": " ".join(std_crates),
        "RATTLE_SOURCE_COMMIT": commit,
        "RATTLE_COMPILER_SHA256": compiler_sha,
        "RATTLE_COMPILER_STAMP": compiler_stamp,
        "RATTLE_STDLIB_SHA256": stdlib["stdlib_sha256"] or "",
        "RATTLE_BUILD_CACHE_KEY": build_cache_key,
        "RATTLE_DEFAULT_PROCESSOR": pin["default_processor"],
    }
    if include_paths:
        report["local_paths_private"] = {
            "rattle_home": str(rattle_home),
            "compiler": str(compiler),
            "library": str(rattle_home / "bazel-bin" / "library"),
        }
    return report, local_paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify OpenRattle fork, commit, compiler, library, and source identity."
    )
    parser.add_argument(
        "--mode",
        choices=("build", "prove"),
        default="build",
        help="build requires built bazel-bin/library stdlib artifacts; prove checks checkout + compiler.",
    )
    parser.add_argument(
        "--format",
        choices=("json", "shell"),
        default="json",
        help="Output format (json for reports, shell for eval in wrapper scripts).",
    )
    parser.add_argument(
        "--rattle-home",
        default=None,
        help="Explicit OpenRattle rattle/ directory (defaults to RATTLE_HOME).",
    )
    parser.add_argument(
        "--pin",
        type=Path,
        default=None,
        help="Optional alternate pin file (defaults to tools/rattle/openrattle.pin).",
    )
    parser.add_argument(
        "--include-paths",
        action="store_true",
        help="Include machine-local paths in JSON output (do not commit such output).",
    )
    args = parser.parse_args(argv)

    try:
        report, local_paths = inspect_toolchain(
            mode=args.mode,
            rattle_home_raw=args.rattle_home,
            pin_path=args.pin,
            include_paths=args.include_paths,
        )
    except IdentityError as exc:
        print(f"tools/rattle/identity.py: error: {exc}", file=sys.stderr)
        return 2

    if args.format == "shell":
        for key, value in local_paths.items():
            print(f"{key}={shlex.quote(value)}")
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
