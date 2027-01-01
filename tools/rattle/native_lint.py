#!/usr/bin/env python3
"""Lint Gaudium's crates, binaries and host contracts with the pinned OpenRattle compiler, without Cargo."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.machinery
import os
from pathlib import Path
import subprocess
import sys
import types
from typing import NamedTuple

sys.dont_write_bytecode = True
import identity  # noqa: E402
import native_cache  # noqa: E402
import native_features  # noqa: E402

HERE = Path(__file__).resolve().parent
loader = importlib.machinery.SourceFileLoader("native", str(HERE / "native"))
native = types.ModuleType(loader.name)
native.__file__ = loader.path
loader.exec_module(native)

INNER_CRATES = {Path(entry).parts[0]: (name, entry)
                for name, entry in native.ENGINE_CRATES if name != native.ENGINE_LIB}
TARGETS = (*INNER_CRATES, "engine", "bins", "contracts")
NATIVE_FEATURE_CRATES = {
    "gaudium_base", "gaudium_both", "gaudium_video", "gaudium_card",
    native.ENGINE_LIB, *native.ENGINE_BINS, native.PANIC_CHECK,
}
# Files outside a crate's src/ that its #[cfg(test)] modules reach at compile time.
TEST_DATA = {
    "gaudium_text": ("text/tests/data/tokenizer",),
    "gaudium_pictures": ("tests/data/audio/audio_refs.json",),
    native.ENGINE_LIB: ("tests/support", "tests/data"),
    native.CLI: ("tests/support", "tests/data"),
}
BINARIES = (
    ("gaudium", native.CLI, "src/main.rs"),
    ("rapid-stage", native.RAPID_STAGE, "src/bin/rapid-stage.rs"),
    ("rapid-family", native.RAPID_FAMILY, "src/bin/rapid-family.rs"),
)
CONTRACTS = (
    ("gaudium_both (test-support)", "gaudium_both", "both/src/lib.rs", ("test-support",)),
    ("gaudium_video (test-support)", "gaudium_video", "video/src/lib.rs", ("test-support",)),
    ("gaudium_environment_check", "gaudium_environment_check", "both/tests/environment_contract.rs", ()),
    ("gaudium_process_check", "gaudium_process_check", "both/tests/process_contract.rs", ()),
    (native.PANIC_CHECK, native.PANIC_CHECK, "both/tests/panic_contract.rs", ()),
    ("gaudium_tokens", "gaudium_tokens", "src/cli/tokens.rs", ()),
    ("gaudium_checkpoint", "gaudium_checkpoint", "checkpoint/src/main.rt", ()),
    ("gaudium_host_check", "gaudium_host_check", "pictures/tests/host_contract.rs", ()),
    (native.DECODER_CHECK, native.DECODER_CHECK, "video/tests/decoder_process.rs", ()),
)


class LintPass(NamedTuple):
    target: str
    label: str
    crate: str
    entry: str
    features: tuple[str, ...]
    tests: bool


def crate_features(crate, cargo_features=(), extra=()):
    ordered = []
    if crate in NATIVE_FEATURE_CRATES:
        ordered.append("openrattle-native")
    package = native.ENGINE_LIB if crate in native.ENGINE_BINS else crate.replace("_", "-")
    ordered.extend(dict(cargo_features).get(package, ()))
    ordered.extend(extra)
    return tuple(dict.fromkeys(ordered))


def plan_passes(chosen, *, include_tests=True):
    """Build the ordered lint passes for `chosen` targets."""
    release_features = native_features.resolve(native.ENGINE, (native_features.RELEASE,))
    passes = []
    for target in chosen:
        if target in INNER_CRATES:
            crate, entry = INNER_CRATES[target]
            feats = crate_features(crate, release_features)
            passes.append(LintPass(target, crate, crate, entry, feats, False))
            if target == "base":
                passes.append(LintPass(target, "gaudium_base (openrattle_media)",
                                       "gaudium_base", "base/src/openrattle_media.rs", feats, False))
            if include_tests:
                passes.append(LintPass(target, f"{crate} (--tests)", crate, entry, feats, True))
        elif target == "engine":
            for prog_feats in dict.fromkeys(native.ENGINE_PROGRAMS.values()):
                resolved = native_features.resolve(native.ENGINE, prog_feats)
                feats = crate_features(native.ENGINE_LIB, resolved)
                tag = "+".join(prog_feats)
                passes.append(LintPass(target, f"{native.ENGINE_LIB} ({tag})",
                                       native.ENGINE_LIB, "src/lib.rs", feats, False))
                if include_tests:
                    passes.append(LintPass(target, f"{native.ENGINE_LIB} ({tag}, --tests)",
                                           native.ENGINE_LIB, "src/lib.rs", feats, True))
        elif target == "bins":
            for program, crate, entry in BINARIES:
                resolved = native_features.resolve(native.ENGINE, native.ENGINE_PROGRAMS[program])
                feats = crate_features(crate, resolved)
                passes.append(LintPass(target, crate, crate, entry, feats, False))
                if include_tests:
                    passes.append(LintPass(target, f"{crate} (--tests)", crate, entry, feats, True))
        elif target == "contracts":
            for label, crate, entry, extra in CONTRACTS:
                feats = crate_features(crate, extra=extra)
                passes.append(LintPass(target, label, crate, entry, feats, False))
        else:
            raise ValueError(f"unknown lint target {target}")
    return passes


def extra_test_files(crate):
    files = []
    for item in TEST_DATA.get(crate, ()):
        path = native.ENGINE / item
        files.extend(native.module_files(path) if path.is_dir() else [path])
    return files


def snapshot_passes(passes):
    """Hash every source and test-only input needed by `passes`."""
    pairs = list(dict.fromkeys((item.crate, item.entry) for item in passes))
    paths = [path for crate, entry in pairs for path in native.crate_files(crate, entry)]
    test_crates = list(dict.fromkeys(item.crate for item in passes if item.tests))
    paths.extend(path for crate in test_crates for path in extra_test_files(crate))
    all_files = native.snapshot(native.ENGINE.parent, paths)

    staged = {}
    for item in passes:
        key = (item.crate, item.entry, item.tests)
        if key in staged:
            continue
        rels = [path.relative_to(native.ENGINE.parent)
                for path in native.crate_files(item.crate, item.entry)]
        if item.tests:
            rels.extend(path.relative_to(native.ENGINE.parent)
                        for path in extra_test_files(item.crate))
        staged[key] = {rel: all_files[rel] for rel in dict.fromkeys(rels)}
    return all_files, staged


def compiler_stamp(tool):
    info = os.stat(tool["RATTLE_COMPILER"])
    return (info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns)


def lint_command(compiler, item, output):
    command = [
        compiler, "lint",
        "--crate-name", item.crate,
        "--edition", f"{item.crate}/2021",
        "--source-folder", f"{item.crate}/.",
    ]
    for feature in item.features:
        command.extend(["--feature", f"{item.crate}/{feature}"])
    if item.tests:
        command.append("--tests")
    command.extend(["--output", str(output), f"./gaudium/{item.entry}"])
    return command


def run_pass(compiler, item, root, output):
    """Run `rattle lint` for one pass. Any warning or compiler error fails the pass."""
    command = lint_command(compiler, item, output)
    result = subprocess.run(command, cwd=root, env={}, capture_output=True, text=True)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip() or f"exited with status {result.returncode}"
        return f"{item.label}: rattle lint failed:\n{detail}"
    report = output.read_text(encoding="utf-8") if output.is_file() else ""
    if report.strip():
        return f"{item.label}:\n{report.rstrip()}"
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="tools/rattle/native lint", description=__doc__,
        epilog="Needs only the pinned OpenRattle checkout and compiler (no built stdlib or SDK). "
               "Every warning or parse error fails the check.")
    parser.add_argument("targets", nargs="*", metavar="TARGET",
                        help=f"one of {', '.join(TARGETS)} (default: all)")
    parser.add_argument("--no-tests", action="store_true",
                        help="skip the second pass with --tests on crates and binaries")
    parser.add_argument("--jobs", type=int, default=min(8, len(os.sched_getaffinity(0))),
                        help="lint passes to run at the same time (default: %(default)s)")
    args = parser.parse_args(argv)
    chosen = list(dict.fromkeys(args.targets)) or list(TARGETS)
    if unknown := [target for target in chosen if target not in TARGETS]:
        parser.error(f"unknown target {unknown[0]}. Choose from {', '.join(TARGETS)}")
    if args.jobs < 1:
        parser.error("--jobs takes a positive number")

    report, tool = identity.inspect_toolchain(mode="prove")
    stamp = compiler_stamp(tool)
    print(f"OpenRattle {tool['RATTLE_SOURCE_COMMIT']}, compiler {tool['RATTLE_COMPILER_SHA256']}", flush=True)
    passes = plan_passes(chosen, include_tests=not args.no_tests)
    sources, staged_inputs = snapshot_passes(passes)
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", native.ENGINE / "target")).resolve() / "openrattle"
    target_dir.mkdir(parents=True, exist_ok=True)

    with native_cache.workspace(target_dir) as work:
        roots = {}
        for idx, (key, files) in enumerate(staged_inputs.items()):
            root = work / f"stage-{idx}"
            native.stage_sources(files, root)
            roots[key] = root
        outputs = [work / f"pass-{idx}.lint" for idx in range(len(passes))]
        with ThreadPoolExecutor(args.jobs) as pool:
            failures = list(pool.map(
                lambda pair: run_pass(
                    tool["RATTLE_COMPILER"],
                    pair[1],
                    roots[(pair[1].crate, pair[1].entry, pair[1].tests)],
                    outputs[pair[0]],
                ),
                enumerate(passes),
            ))

    current, _ = identity.inspect_toolchain(mode="prove")
    if any(current[k] != report[k] for k in ("source", "compiler")) or compiler_stamp(tool) != stamp:
        raise identity.IdentityError("OpenRattle inputs changed during lint")
    if snapshot_passes(passes)[0] != sources:
        raise SystemExit("source changed during lint, retry the check")

    problems = [failure for failure in failures if failure is not None]
    if problems:
        sys.exit("\n\n".join(["Native OpenRattle lint FAILED", *problems]))
    print(f"Native OpenRattle lint passed: {len(passes)} checks across {', '.join(chosen)}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (identity.IdentityError, OSError, ValueError) as error:
        sys.exit(f"tools/rattle/native lint: {error}")
