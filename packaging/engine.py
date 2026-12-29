#!/usr/bin/env python3
"""Chooses what builds and what runs as the release executable: Cargo or native OpenRattle.

  packaging/engine.py builder                          print the default builder
  packaging/engine.py path [--builder B]               print where that builder puts the executable
  packaging/engine.py command [--builder B] [options]  print the command that `build` runs, one line, run in gaudium/
  packaging/engine.py build [--builder B] [options]    build the release executable, print its path last
        native only: --sdk DIR, --cache DIR or --no-cache (see tools/rattle/native)
  packaging/engine.py stage DIR --cargo FILE [--native FILE] [--use B]
        put the executables of one commit into the release folder DIR and choose one
  packaging/engine.py use DIR B                        change the choice, `use DIR cargo` is the way back
  packaging/engine.py status DIR                       check the folder and print the choice

A release folder runs DIR/gaudium. DIR/engine/ keeps every staged executable, and DIR/engine.json says
which one DIR/gaudium is. A native executable is staged only beside the Cargo executable of the same
commit, so the way back is always there. Models, settings, kernels and caches are the same for both.
Every check runs before anything is replaced. A refused choice changes nothing and is an error: this
tool never falls back by itself.
"""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/rattle"))
import identity  # noqa: E402

BUILDERS = ("cargo", "native")
# The one place that decides what a release is built with. `native` needs the card qualification
# of issue #974 first: its link is unproved and no served model has been compared on it.
DEFAULT_BUILDER = "cargo"

LINK = "openrattle-native-unproved"
# Of /proc/cpuinfo. `abm` is LZCNT. Linux lists the AVX flags only when it saves the YMM state.
PROCESSOR_FLAGS = {"x86-64-v3": {
    "cx16", "lahf_lm", "popcnt", "sse4_1", "sse4_2", "ssse3",
    "avx", "avx2", "bmi1", "bmi2", "f16c", "fma", "abm", "movbe", "xsave"}}
VERSION = re.compile(r"gaudium (\d+\.\d+\.\d+) \(([0-9a-f]{12,40}(?:-[a-z]+)*)(, OpenRattle, unproved link)?\)")


class Refused(Exception):
    pass


def built_path(builder):
    target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "gaudium/target")).absolute()
    return target / {"cargo": "release", "native": "openrattle"}[builder] / "gaudium"


def build_command(builder, options):
    if builder == "cargo":
        if options:
            raise Refused(f"{' '.join(options)}: only the native builder takes these options")
        return ["cargo", "build", "--release", "--locked", "--features", "release"]
    return [str(ROOT / "tools/rattle/native"), "gaudium", *options]


def build(builder, options):
    print(f"engine: building with {builder}", file=sys.stderr, flush=True)
    # The builder's own output must not be taken for the path.
    subprocess.run(build_command(builder, options), cwd=ROOT / "gaudium", stdout=sys.stderr, check=True)
    print(built_path(builder))


def check_processor(level, cpuinfo=Path("/proc/cpuinfo")):
    if level not in PROCESSOR_FLAGS:
        raise Refused(f"the build needs an unknown processor level {level!r}")
    flags = next((line.partition(":")[2].split() for line in cpuinfo.read_text().splitlines()
                  if line.startswith("flags")), [])
    missing = sorted(PROCESSOR_FLAGS[level] - set(flags))
    if missing:
        raise Refused(f"this processor is below {level}, it lacks {' '.join(missing)}: use the Cargo executable")


def inspect(builder, binary):
    """Check that this executable is what it is taken for, and return its facts."""
    if binary.is_symlink() or not binary.is_file():
        raise Refused(f"expected a regular {builder} executable at {binary}")
    facts = {"sha256": identity.sha256_file(binary)}
    if builder == "native":
        # Before it runs: it would end with SIGILL on an older processor.
        record = binary.with_name(binary.name + ".json")
        if record.is_symlink() or not record.is_file():
            raise Refused(f"expected the build record {record}")
        info = json.loads(record.read_text())
        if not isinstance(info, dict) or info.get("program") != "gaudium" or info.get("link") != LINK:
            raise Refused(f"{record} is not the record of a native engine")
        if info.get("binary_sha256") != facts["sha256"]:
            raise Refused(f"{record} describes another executable")
        check_processor(info.get("processor"))
        facts.update(link=LINK, processor=info["processor"], record_sha256=identity.sha256_file(record))
    answer = subprocess.run([binary.absolute(), "--version"], capture_output=True, text=True, timeout=60)
    found = VERSION.fullmatch(answer.stdout.strip())
    if answer.returncode or not found:
        raise Refused(f"{binary} does not start or names no commit: exit {answer.returncode}, "
                      f"{(answer.stdout + answer.stderr).strip()[:200]!r}")
    if bool(found[3]) != (builder == "native"):
        raise Refused(f"{binary} calls itself {answer.stdout.strip()!r}, which is not a {builder} build")
    return {"version": found[1], "commit": found[2], **facts}


def replace(target, write):
    """Give `target` its new contents in one step, on the disk before the old ones go."""
    temporary = target.with_name(f".{target.name}.new")
    temporary.unlink(missing_ok=True)
    write(temporary)
    with temporary.open("rb") as file:
        os.fsync(file.fileno())
    temporary.replace(target)


def install(source, target, mode):
    def write(temporary):
        shutil.copyfile(source, temporary)
        temporary.chmod(mode)
    target.parent.mkdir(parents=True, exist_ok=True)
    replace(target, write)


def save(folder, state):
    replace(folder / "engine.json",
            lambda path: path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n"))


def staged(folder, builder):
    return folder / "engine" / builder / "gaudium"


def load(folder):
    state = json.loads((folder / "engine.json").read_text())
    if state.get("active") not in BUILDERS or "cargo" not in state.get("executables", {}):
        raise Refused(f"{folder / 'engine.json'} is not a state of this tool")
    return state


def check_staged(folder, state, builder):
    if builder not in state["executables"]:
        raise Refused(f"no {builder} executable is staged in {folder}")
    if inspect(builder, staged(folder, builder)) != state["executables"][builder]:
        raise Refused(f"the staged {builder} executable has changed since it was staged")


def choose(folder, state, builder):
    check_staged(folder, state, builder)
    if builder == "native":
        check_staged(folder, state, "cargo")  # a way back that does not work is none
    # The state names the choice only after it is made. `status` refuses what lies between.
    install(staged(folder, builder), folder / "gaudium", 0o755)
    save(folder, {**state, "active": builder})
    report(folder)


def stage(folder, sources, builder):
    if builder not in sources:
        raise Refused(f"no {builder} executable was given")
    facts = {name: inspect(name, path) for name, path in sources.items()}
    if len({(fact["version"], fact["commit"]) for fact in facts.values()}) != 1:
        raise Refused("the executables come from different commits: "
                      + ", ".join(f"{name} {fact['commit']}" for name, fact in facts.items()))
    if (folder / "engine.json").exists():
        raise Refused(f"{folder} already has a choice of executables: change it with `use`")
    for name, path in sources.items():
        install(path, staged(folder, name), 0o755)
        if name == "native":
            install(path.with_name(path.name + ".json"), staged(folder, name).with_name("gaudium.json"), 0o644)
    choose(folder, {"executables": facts}, builder)


def report(folder):
    state = load(folder)
    active = state["active"]
    fact = state["executables"][active]
    if identity.sha256_file(folder / "gaudium") != fact["sha256"]:
        raise Refused(f"{folder / 'gaudium'} is not the {active} executable that engine.json names: "
                      f"run `use {folder} {active}` again")
    line = f"engine: {active} {fact['version']} ({fact['commit']}), sha256 {fact['sha256']}"
    if active == "native":
        line += f", needs {fact['processor']}, UNPROVED link. Way back: packaging/engine.py use {folder} cargo"
    print(line)


def locked(folder, action, *args):
    handle = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)
        action(folder, *args)
    finally:
        os.close(handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("builder")
    for name in ("path", "command", "build"):
        commands.add_parser(name).add_argument("--builder", choices=BUILDERS, default=DEFAULT_BUILDER)
    command = commands.add_parser("stage")
    command.add_argument("folder", type=Path)
    for builder in BUILDERS:
        command.add_argument(f"--{builder}", type=Path, required=builder == "cargo")
    command.add_argument("--use", choices=BUILDERS, default=DEFAULT_BUILDER)
    command = commands.add_parser("use")
    command.add_argument("folder", type=Path)
    command.add_argument("choice", choices=BUILDERS)
    commands.add_parser("status").add_argument("folder", type=Path)
    args, options = parser.parse_known_args()
    if options and args.command not in ("build", "command"):
        parser.error(f"unrecognized arguments: {' '.join(options)}")
    if args.command == "builder":
        print(DEFAULT_BUILDER)
    elif args.command == "path":
        print(built_path(args.builder))
    elif args.command == "command":
        print(shlex.join(build_command(args.builder, options)))
    elif args.command == "build":
        build(args.builder, options)
    elif args.command == "stage":
        sources = {name: getattr(args, name) for name in BUILDERS if getattr(args, name)}
        locked(args.folder, stage, sources, args.use)
    elif args.command == "use":
        locked(args.folder, lambda folder: choose(folder, load(folder), args.choice))
    else:
        locked(args.folder, report)


if __name__ == "__main__":
    try:
        main()
    except (Refused, identity.IdentityError, OSError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(f"engine: {error}")
