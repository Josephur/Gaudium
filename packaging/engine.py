#!/usr/bin/env python3
"""Chooses what builds and what runs as the release executable: Cargo or native OpenRattle.

  packaging/engine.py builder                          print the default builder
  packaging/engine.py path [--builder B]               print where that builder puts the executable
  packaging/engine.py command [--builder B] [options]  print the command that `build` runs, one line, run in gaudium/
  packaging/engine.py build [--builder B] [options]    build the release executable, print its path last
        native only: --sdk DIR, --cache DIR or --no-cache (see tools/rattle/native), with RATTLE_HOME set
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
# The one place that decides what a release is built with. The card qualification of the native build is
# in issue #974. Its link is unproved. `--builder cargo` is the other build of the same sources.
DEFAULT_BUILDER = "native"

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


def check_inputs(options):
    """Without the compiler a plain `build` ends here and names the other build, instead of choosing it."""
    missing = [name for name, there in (("RATTLE_HOME", os.environ.get("RATTLE_HOME")),
                                        ("--sdk", any(o.split("=")[0] == "--sdk" for o in options))) if not there]
    if missing:
        raise Refused(f"the native build needs {' and '.join(missing)}: the pinned OpenRattle checkout and the "
                      "G2CFirm SDK build (docs/releasing.md). Without them: packaging/engine.py build --builder cargo")


def build(builder, options):
    print(f"engine: building with {builder}", file=sys.stderr, flush=True)
    # The builder runs in another folder, where a relative CARGO_TARGET_DIR would name another place.
    env = {**os.environ, "CARGO_TARGET_DIR": str(built_path(builder).parents[1])}
    # The builder's own output must not be taken for the path.
    subprocess.run(build_command(builder, options), cwd=ROOT / "gaudium", env=env, stdout=sys.stderr, check=True)
    print(built_path(builder))


def check_processor(level, cpuinfo=Path("/proc/cpuinfo")):
    if level not in identity.PROCESSOR_FLAGS:
        raise Refused(f"the build needs an unknown processor level {level!r}")
    flags = next((line.partition(":")[2].split() for line in cpuinfo.read_text().splitlines()
                  if line.startswith("flags")), [])
    missing = sorted(identity.PROCESSOR_FLAGS[level] - set(flags))
    if missing:
        raise Refused(f"this processor is below {level}, it lacks {' '.join(missing)}: use the Cargo executable")


def check_glibc(builder, answer):
    """The loader's own refusal names every missing version, one per line. A weak one is only a warning."""
    needs = [tuple(map(int, version.split("."))) for version in
             re.findall(r": version `GLIBC_(\d+(?:\.\d+)+)' not found", answer.stderr)]
    if needs and answer.returncode:
        raise Refused(f"the {builder} executable needs glibc {'.'.join(map(str, max(needs)))} or later, "
                      f"and this system has {os.confstr('CS_GNU_LIBC_VERSION')}")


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
        if not isinstance(info, dict) or info.get("program") != "gaudium" or info.get("link") != identity.NATIVE_LINK:
            raise Refused(f"{record} is not the record of a native engine")
        if info.get("binary_sha256") != facts["sha256"]:
            raise Refused(f"{record} describes another executable")
        check_processor(info.get("processor"))
        facts.update(link=identity.NATIVE_LINK, processor=info["processor"], record_sha256=identity.sha256_file(record))
    answer = subprocess.run([binary.absolute(), "--version"], capture_output=True, text=True, timeout=60)
    check_glibc(builder, answer)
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
    path = folder / "engine.json"
    try:
        state = json.loads(path.read_text())
        executables = state["executables"]
        if state["active"] not in executables or not {"cargo"} <= set(executables) <= set(BUILDERS):
            raise ValueError("it names no choice")
        for name, facts in executables.items():
            if not all(isinstance(facts[key], str) for key in
                       ("version", "commit", "sha256", *(["processor"] if name == "native" else []))):
                raise ValueError(f"it does not describe the {name} executable")
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        raise Refused(f"{path} is lost or damaged ({type(error).__name__}: {error}). The way back is "
                      f"`use {folder} cargo`, which copies {staged(folder, 'cargo')} to {folder / 'gaudium'}") from error
    return state


def use(folder, builder):
    """Change the choice. The way back to Cargo works without a state, from the staged executable alone."""
    try:
        state = load(folder)
    except Refused as error:
        if builder != "cargo":
            raise
        state = {"executables": {"cargo": inspect("cargo", staged(folder, "cargo"))}}
        print(f"engine: {error}\nengine: its digest is lost too: this uses the staged Cargo executable as it is, "
              "and forgets a native one", file=sys.stderr)
    choose(folder, state, builder)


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
        raise Refused(f"no {builder} executable was given: give it with --{builder}, or choose with --use cargo")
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
    # The way back is there before the native executable can run, also if this process ends in between.
    state = {"executables": facts, "active": "cargo"}
    save(folder, state)
    choose(folder, state, builder)


def report(folder):
    state = load(folder)
    active = state["active"]
    fact = state["executables"][active]
    running, back = folder / "gaudium", staged(folder, "cargo")
    if not running.is_file() or identity.sha256_file(running) != fact["sha256"]:
        raise Refused(f"{running} is not the {active} executable that engine.json names: "
                      f"run `use {folder} {active}` again")
    if not back.is_file() or identity.sha256_file(back) != state["executables"]["cargo"]["sha256"]:
        raise Refused(f"{running} is the {active} executable, but the way back is damaged: "
                      f"{back} has changed since it was staged")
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
        if args.builder == "native":
            check_inputs(options)
        build(args.builder, options)
    elif args.command == "stage":
        sources = {name: getattr(args, name) for name in BUILDERS if getattr(args, name)}
        locked(args.folder, stage, sources, args.use)
    elif args.command == "use":
        locked(args.folder, use, args.choice)
    else:
        locked(args.folder, report)


if __name__ == "__main__":
    try:
        main()
    except (Refused, identity.IdentityError, OSError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(f"engine: {error}")
