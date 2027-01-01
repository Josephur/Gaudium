#!/usr/bin/env python3
"""Compile the unit tests of the inner crates with the pinned OpenRattle compiler and run them, without Cargo."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import importlib.machinery
import json
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import types
from typing import NamedTuple

sys.dont_write_bytecode = True
import identity  # noqa: E402
import native_cache  # noqa: E402
import native_features  # noqa: E402
import native_sdk  # noqa: E402
import native_source  # noqa: E402

HERE = Path(__file__).resolve().parent
loader = importlib.machinery.SourceFileLoader("native", str(HERE / "native"))
native = types.ModuleType(loader.name)
native.__file__ = loader.path
loader.exec_module(native)

EXPECTED = HERE / "native_units.json"
CRATES = {Path(entry).parts[0]: (name, entry) for name, entry in native.ENGINE_CRATES if name != native.ENGINE_LIB}
# Files outside a crate's src/ that its tests include at compile time. The compiler sees no other.
TEST_DATA = {"text": ("text/tests/data/tokenizer",), "pictures": ("tests/data/audio/audio_refs.json",)}
HARNESS = "gaudium_test_harness"
SECONDS = 120  # for one test
# A line of the compiler's test list, as `list_of` of its compiler/cli/rattle/src/testing.rt writes it.
# The bytes are matched as they are: reading them as text would turn a bare CR into a line end.
LISTED = re.compile(rb"([0-9a-f]{16}) ([A-Za-z_]\w*(?:::[A-Za-z_]\w*)+)(?: (ignored)| (panics) ((?:[0-9a-f]{2})*))?")
# How OpenRattle's std panic hook and core::panicking write a panic on standard error,
# extracted by the same rule as OpenRattle's bazel/run_tests.sh.
PANIC_HEADER = rb"(?:thread '[^\n]*' )?panicked(?:: | at [^\n]*:\n)"
PANIC_LINE = re.compile(rb"(?:\A|\n)" + PANIC_HEADER)
PANIC_ANY = re.compile(PANIC_HEADER)
HEX_DIGITS = set("0123456789abcdefABCDEF")
SIMPLE_ESCAPES = {"0": 0, "n": 10, "r": 13, "t": 9, "\\": 92, "'": 39, '"': 34}
# How a test process ends, by the compiler's bazel/harness/protocol.rt and bazel/run_tests.sh. A plain
# exit with 0 is no pass: the test ended its process before the harness could report.
PASSED = "passed"
PANICKED = "panicked"
ENDINGS = {50: PASSED, 51: "returned an error", 52: "is not in the harness", None: "timed out",
           -signal.SIGILL: PANICKED, -signal.SIGTRAP: "ran out of room"}


class Test(NamedTuple):
    key: str
    name: str
    ending: str  # "", "panics" or "ignored"
    message: bytes = b""


def expectation(test):
    return ("panics", test.message) if test.ending == "panics" and test.message else test.ending


def describe_expectation(value):
    if isinstance(value, tuple):
        kind, message = value
        try:
            shown = repr(message.decode("utf-8"))
        except UnicodeDecodeError:
            shown = f"0x{message.hex()}"
        return f"{kind} ({shown})"
    return value or "to run"


def panic_message(stderr):
    """Return the panic payload bytes from standard error, following bazel/run_tests.sh."""
    body = stderr[:-1] if stderr.endswith(b"\n") else stderr
    if matches := list(PANIC_LINE.finditer(body)):
        return body[matches[-1].end():]
    if first := PANIC_ANY.search(body):
        return body[first.end():]
    return b""


def parse_rust_string(text, start):
    """Parse a Rust string literal (`"..."` or `r#*"..."#*`) starting at `start`.

    Returns `(decoded_bytes, next_index)` or `None` if malformed or suffixed.
    """
    n = len(text)
    if text[start:start + 1] == "r":
        hashes = 0
        at = start + 1
        while at < n and text[at] == "#":
            hashes += 1
            at += 1
        if at >= n or text[at] != '"':
            return None
        closer = '"' + "#" * hashes
        end = text.find(closer, at + 1)
        if end < 0:
            return None
        after = end + len(closer)
        if after < n and (text[after].isalnum() or text[after] == "_"):
            return None
        raw = text[at + 1:end]
        if "\r" in raw.replace("\r\n", ""):
            return None
        return raw.replace("\r\n", "\n").encode("utf-8"), after

    if text[start:start + 1] != '"':
        return None
    out = bytearray()
    at = start + 1
    while at < n:
        ch = text[at]
        if ch == '"':
            after = at + 1
            if after < n and (text[after].isalnum() or text[after] == "_"):
                return None
            return bytes(out), after
        if ch == "\r":
            if text[at + 1:at + 2] != "\n":
                return None
            out.append(10)
            at += 2
            continue
        if ch != "\\":
            out.extend(ch.encode("utf-8"))
            at += 1
            continue
        if at + 1 >= n:
            return None
        esc = text[at + 1]
        if esc in SIMPLE_ESCAPES:
            out.append(SIMPLE_ESCAPES[esc])
            at += 2
        elif esc == "\n" or (esc == "\r" and text[at + 2:at + 3] == "\n"):
            at += 3 if esc == "\r" else 2
            while at < n and text[at] in " \t\n\r":
                if text[at] == "\r" and text[at + 1:at + 2] != "\n":
                    return None
                at += 1
        elif esc == "x":
            hh = text[at + 2:at + 4]
            if len(hh) != 2 or not set(hh) <= HEX_DIGITS:
                return None
            byte = int(hh, 16)
            if byte > 0x7F:
                return None
            out.append(byte)
            at += 4
        elif esc == "u" and text[at + 2:at + 3] == "{":
            close = text.find("}", at + 3)
            if close < 0:
                return None
            inner = text[at + 3:close]
            digits = inner.replace("_", "")
            if inner.startswith("_") or not (1 <= len(digits) <= 6) or not set(digits) <= HEX_DIGITS:
                return None
            code = int(digits, 16)
            if code > 0x10FFFF or 0xD800 <= code <= 0xDFFF:
                return None
            out.extend(chr(code).encode("utf-8"))
            at = close + 1
        else:
            return None
    return None


def parse_should_panic(text):
    """Parse `#[should_panic]`, `#[should_panic = "..."]` or `#[should_panic(expected = "...")]`."""
    tokens = []
    at, n = 0, len(text)
    while at < n:
        ch = text[at]
        if ch in " \t\n":
            at += 1
        elif ch == "\r":
            if text[at + 1:at + 2] != "\n":
                return None
            at += 2
        elif text[at:at + 2] == "//":
            end = text.find("\n", at + 2)
            at = n if end < 0 else end + 1
        elif text[at:at + 2] == "/*":
            depth = 1
            at += 2
            while at < n and depth > 0:
                if text[at:at + 2] == "/*":
                    depth += 1
                    at += 2
                elif text[at:at + 2] == "*/":
                    depth -= 1
                    at += 2
                else:
                    at += 1
            if depth != 0:
                return None
        elif ch == '"' or (ch == "r" and re.match(r'r#*"', text[at:])):
            parsed = parse_rust_string(text, at)
            if parsed is None:
                return None
            value, at = parsed
            tokens.append(("str", value))
        elif ch.isalpha() or ch == "_":
            end = at + 1
            while end < n and (text[end].isalnum() or text[end] == "_"):
                end += 1
            tokens.append(text[at:end])
            at = end
        elif ch in "#[]()=,":
            tokens.append(ch)
            at += 1
        else:
            return None
    if tokens == ["#", "[", "should_panic", "]"]:
        return b""
    if len(tokens) == 6 and tokens[:4] == ["#", "[", "should_panic", "="] \
            and isinstance(tokens[4], tuple) and tokens[5] == "]":
        return tokens[4][1]
    if len(tokens) >= 9 and tokens[:6] == ["#", "[", "should_panic", "(", "expected", "="] \
            and isinstance(tokens[6], tuple) and tokens[7:] in ([")", "]"], [",", ")", "]"]):
        return tokens[6][1]
    return None


def plan(crate):
    """The crates that `crate` and its tests need, in build order, and the features Cargo gives them."""
    package = f"gaudium-{crate}"
    features = native_features.resolve(native.ENGINE / crate, (), root=package, tests=True)
    return [item for item in native.ENGINE_CRATES if item[0].replace("_", "-") in features], features


def read_list(data):
    """Read what the compiler's test-list step writes, and refuse anything else.

    The harness picks a test by its id. A repeated id would run one test twice and another never.
    """
    tests = []
    if data and not data.endswith(b"\n"):
        raise identity.IdentityError("the compiler's test list is cut off")
    for line in data.split(b"\n")[:-1]:
        if not (entry := LISTED.fullmatch(line)):
            raise identity.IdentityError(f"the compiler's test list has an unknown entry: {line!r}")
        key, name, ignored, panics, message = (field.decode() for field in entry.groups(default=b""))
        tests.append(Test(key, name, ignored or panics, bytes.fromhex(message)))
    for field in ("key", "name"):
        for value, count in Counter(getattr(test, field) for test in tests).most_common(1):
            if count > 1:
                raise identity.IdentityError(f"the compiler's test list has {value} {count} times")
    return tests


def source_tests(entry, crate):
    """Walk the modules of a crate and return {qualified name: ending} of its #[test] functions.

    This reads the text alone, whatever `cfg` says, and is independent of the compiler. Its answer decides
    what may run: the compiler's list must agree with it before any test starts.
    """
    found = {}

    def refuse(path, why):
        raise identity.IdentityError(f"{path}: {why}")

    def text_of(source, start, stop):
        """The one string in this part of the source. The scanner leaves strings out of its words."""
        strings = re.findall(r'"([^"\\]*)"', source[start:stop])
        return strings[-1] if strings else ""

    def walk_file(path, folder, module):
        source = path.read_text(encoding="utf-8")
        scanned = list(native_source.tokens(source))
        words, offsets = [word for word, _ in scanned], [offset for _, offset in scanned]

        def walk(at, stop, folder, beside, module):
            """The items from `at` to `stop`. A `mod x;` is in `folder`, one with a #[path] starts from `beside`."""
            while at < stop:
                ignored = is_test = False
                panics = []
                named = None
                while words[at:at + 2] == ["#", "["]:
                    end = native_source.end_group(words, at + 1)
                    attribute = words[at + 2:end - 1]
                    if attribute[:1] == ["cfg_attr"] and {"path", "ignore", "should_panic"} & set(attribute):
                        # The one condition of this kind that the native driver sets.
                        text = source[offsets[at]:offsets[end - 1]]
                        if not re.match(r'#\[cfg_attr\(feature = "openrattle-native", path = "[^"]+"\)$', text):
                            refuse(path, f"cannot tell what {text}] does to its tests")
                        named = text_of(source, offsets[at], offsets[end - 1])
                    elif attribute[:1] == ["path"]:
                        named = text_of(source, offsets[at], offsets[end - 1])
                    elif "should_panic" in attribute:
                        panics.append(source[offsets[at]:offsets[end - 1] + 1])
                    is_test |= attribute == ["test"]
                    ignored |= attribute[:1] == ["ignore"]
                    at = end
                if words[at:at + 1] == ["pub"]:
                    at = native_source.end_group(words, at + 1) if words[at + 1] == "(" else at + 1
                if is_test and words[at:at + 1] != ["fn"]:
                    refuse(path, "a #[test] stands before something else than a function")
                if at >= stop:
                    return
                if words[at] == "fn":
                    if is_test:
                        name = f"{module}::{words[at + 1]}"
                        if name in found:
                            refuse(path, f"{name} is a #[test] twice")
                        if len(panics) > 1:
                            refuse(path, f"{name}: more than one #[should_panic]")
                        message = b""
                        if panics:
                            parsed = parse_should_panic(panics[0])
                            if parsed is None:
                                refuse(path, f"{name}: cannot read {panics[0]}")
                            message = parsed
                        found[name] = "ignored" if ignored else ("panics", message) if message else "panics" if panics else ""
                    while at < stop and words[at] not in ("{", ";"):
                        at = native_source.end_group(words, at) if words[at] in ("(", "[") else at + 1
                    at = native_source.end_group(words, at) if words[at:at + 1] == ["{"] else at + 1
                elif words[at] == "mod" and words[at + 2:at + 3] == [";"]:
                    child = words[at + 1]
                    if named:
                        file, inside = beside / named, (beside / named).parent
                    else:
                        choices = [(folder / f"{child}.rs", folder / child), (folder / child / "mod.rs", folder / child)]
                        file, inside = next((c for c in choices if c[0].is_file()), choices[0])
                    walk_file(file, inside, f"{module}::{child}")
                    at += 3
                elif words[at] == "mod" and words[at + 2:at + 3] == ["{"]:
                    child, end = words[at + 1], native_source.end_group(words, at + 2)
                    walk(at + 3, end - 1, folder / child, folder / child, f"{module}::{child}")
                    at = end
                else:
                    at = native_source.end_group(words, at) if words[at] in native_source.CLOSER else at + 1

        walk(0, len(words), folder, path.parent, module)

    walk_file(entry, entry.parent, crate)
    return found


def run_test(program, test, cwd, env, seconds=SECONDS):
    """Run one test in a process of its own. Return how it ended and what it printed."""
    with tempfile.TemporaryFile() as out_file, tempfile.TemporaryFile() as err_file:
        process = subprocess.Popen([program, test.key], cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                   stdout=out_file, stderr=err_file, start_new_session=True)
        try:
            status = process.wait(seconds)
        except subprocess.TimeoutExpired:
            status = None
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        out_file.seek(0)
        err_file.seek(0)
        stdout, stderr = out_file.read(), err_file.read()
    ending = ENDINGS.get(status, f"ended with status {status}")
    if test.ending == "panics":
        if ending == PASSED:
            ending = "did not panic"
        elif ending == PANICKED:
            ending = PASSED if not test.message or test.message in panic_message(stderr) \
                else "panicked without the expected message"
    return ending, (stdout + stderr).decode(errors="replace")


def known_failures(expected):
    """What each test prints that is known to fail."""
    return {name: text for group in expected.get("known_failures", ()) for name, text in group["tests"].items()}


def check_list(expected, tests, in_source):
    """Compare the compiler's list with the sources before any test runs. Return every difference.

    An ignored test may open a card. One that the compiler does not mark must never start, and one that the
    compiler alone marks would drop out of the run unseen.
    """
    left_out = {name for group in expected.get("left_out", ()) for name in group["tests"]}
    listed = {test.name: expectation(test) for test in tests}
    missing = set(in_source) - set(listed)
    for name in sorted(missing - left_out):
        yield f"{name} is a #[test] in the sources, and the compiler did not list it"
    for name in sorted(left_out - missing):
        yield f"{name} is expected to be left out, and it is not. Remove its entry"
    for name in sorted(set(listed) - set(in_source)):
        yield f"{name} is in the compiler's list, and it is no #[test] in the sources"
    for name in sorted(set(listed) & set(in_source)):
        if listed[name] != in_source[name]:
            yield (f"{name} is {describe_expectation(listed[name])} in the compiler's list and "
                   f"{describe_expectation(in_source[name])} in the sources")


def judge(expected, results):
    """Compare how one crate's tests ended with what is expected of them. Return every difference.

    `results` holds, for each test that ran, how it ended and what it printed.
    """
    known = known_failures(expected)
    if PASSED not in (ending for ending, _ in results.values()):
        yield "no test ran and passed"
    for name, (ending, printed) in results.items():
        if name not in known:
            if ending != PASSED:
                yield f"{name} {ending}"
        elif ending == PASSED:
            yield f"{name} is a known failure, and it passed. Remove its entry"
        elif ending != PANICKED or known[name] not in printed:
            yield f"{name} {ending}, and not in the known way:\n{printed}"
    for name in sorted(set(known) - set(results)):
        yield f"{name} is a known failure, and no such test ran. Remove its entry"


def build(crate, tool, work, sdk_folder, cc, log):
    """Compile the crate with its tests. Return the test program, the tests, and the #[test]s in the sources."""
    crates, features = plan(crate)
    name, entry = CRATES[crate]
    _, inputs = native.source_snapshot(crates)
    data = [path for item in TEST_DATA.get(crate, ()) for path in
            (native.module_files(native.ENGINE / item) if (native.ENGINE / item).is_dir() else [native.ENGINE / item])]
    inputs[name].update(native.snapshot(native.ENGINE.parent, data))
    # The harness is part of the pinned compiler checkout, whose files identity.py has checked.
    harness = work / "src" / "gaudium" / HARNESS
    harness.mkdir(parents=True)
    for file in ("plain.rt", "protocol.rt"):
        shutil.copyfile(Path(tool["RATTLE_HOME"]) / "bazel" / "harness" / file, harness / file)
    inputs[HARNESS] = {}
    sdk = native_sdk.stage(sdk_folder, tool, work) if needs_sdk(crates) else None
    native.compile_program([*crates, (HARNESS, f"{HARNESS}/plain.rt")], tool, work, work / "tests", inputs, sdk,
                           features=features, cc=cc, tested=name, log=log)
    return (work / "tests", read_list((work / "tests.list").read_bytes()),
            source_tests(work / "src" / "gaudium" / entry, name))


def needs_sdk(crates):
    return any(name == "gaudium_base" for name, _ in crates)


def check_build_failure(crate, expected, error, printed):
    """Compare a failed build with the one that is expected of this crate."""
    command = list(map(str, error.cmd))
    where = (command[1], command[command.index("--crate-name") + 1]) if "--crate-name" in command else (command[0], "")
    if expected and where == (expected["step"], CRATES[crate][0]) and expected["error"] in printed:
        return []
    return [f"does not build in test mode (step {' of '.join(filter(None, where))}):\n{printed}"]


def child_environment(scratch, folder):
    """The caller's environment for a test, without anything that sets up the engine or names a card."""
    kept = {key: value for key, value in os.environ.items()
            if not key.startswith(("GAUDIUM_", "GAUDI_", "HABANA_", "HLS_"))}
    return {**kept, "TMPDIR": str(scratch), "HABANA_VISIBLE_DEVICES": "", "CARGO_MANIFEST_DIR": str(folder)}


def test_crate(crate, expected, tool, target, sdk_folder, cc, tests_at_once):
    """Build and run one crate's tests.

    Return how many passed, what to print about them, and every difference from `expected`.
    """
    broken = expected.get("does_not_build")
    with native_cache.workspace(target) as work:
        with (work / "build.log").open("w+") as log:
            try:
                program, tests, in_source = build(crate, tool, work, sdk_folder, cc, log)
            except subprocess.CalledProcessError as error:
                log.seek(0)
                return 0, f"{crate}: does not build in test mode, 0 tests ran ({(broken or {}).get('reason', 'NOT EXPECTED')})", \
                    check_build_failure(crate, broken, error, log.read())
        if broken:
            return 0, f"{crate}: builds in test mode", ["is expected not to build, and it does. Remove its entry"]
        if problems := list(check_list(expected, tests, in_source)):
            return 0, f"{crate}: {len(tests)} tests listed, and none was started", problems
        scratch = work / "tmp"
        scratch.mkdir()
        env = child_environment(scratch, native.ENGINE / crate)
        chosen = [test for test in tests if test.ending != "ignored"]
        results = list(tests_at_once.map(lambda test: run_test(program, test, native.ENGINE / crate, env), chosen))
    results = {test.name: result for test, result in zip(chosen, results)}
    known = known_failures(expected)
    unexpected = [f"---- {crate}: {name} {ending}\n{printed}\n" for name, (ending, printed) in results.items()
                  if ending != PASSED and name not in known]
    passed = sum(ending == PASSED for ending, _ in results.values())
    return passed, "".join([*unexpected, f"{crate}: {len(tests)} tests, {passed} passed, {len(results) - passed} failed "
                    f"({len(known)} known), {len(tests) - len(chosen)} ignored"]), \
        list(judge(expected, results))


def main():
    parser = argparse.ArgumentParser(
        prog="tools/rattle/native test", description=__doc__,
        epilog=f"{EXPECTED.name} names the known failures, the tests left out and the crates that do not build, "
               "each with its reason. Every difference from it fails the run.")
    parser.add_argument("crates", nargs="*", metavar="CRATE", help=f"one of {', '.join(CRATES)} (default: all)")
    parser.add_argument("--sdk", type=Path, help="directory produced by the G2CFirm OpenRattle SDK build, needed for "
                        + ", ".join(crate for crate in CRATES if needs_sdk(plan(crate)[0])))
    parser.add_argument("--jobs", type=int, default=min(8, len(os.sched_getaffinity(0))),
                        help="crates that build and tests that run at the same time (default: %(default)s)")
    args = parser.parse_args()
    chosen = list(dict.fromkeys(args.crates)) or list(CRATES)
    if unknown := [crate for crate in chosen if crate not in CRATES]:
        parser.error(f"unknown crate {unknown[0]}. Choose from {', '.join(CRATES)}")
    if args.jobs < 1:
        parser.error("--jobs takes a positive number")
    if args.sdk is None and (needed := [crate for crate in chosen if needs_sdk(plan(crate)[0])]):
        parser.error(f"--sdk is required for {', '.join(needed)}")
    expected = json.loads(EXPECTED.read_text())
    if set(expected) != set(CRATES):
        raise identity.IdentityError(f"{EXPECTED.name} must have one entry for each of {', '.join(CRATES)}")
    if args.sdk is not None:
        native_sdk.check_commit(native_features.read_manifest(native.ENGINE / "Cargo.toml"))
    _, tool = identity.inspect_toolchain(mode="build")
    stamp = native.toolchain_stamp(tool)
    print(f"OpenRattle {tool['RATTLE_SOURCE_COMMIT']}, compiler {tool['RATTLE_COMPILER_SHA256']}", flush=True)
    target = Path(os.environ.get("CARGO_TARGET_DIR", native.ENGINE / "target")).resolve() / "openrattle"
    target.mkdir(parents=True, exist_ok=True)
    # A panic ends its process with SIGILL. Leave no core files behind.
    resource.setrlimit(resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1]))
    problems, total, without = [], 0, []
    cc = os.environ.get("CC") or "cc"
    with ThreadPoolExecutor(args.jobs) as crates_at_once, ThreadPoolExecutor(args.jobs) as tests_at_once:
        for crate, (passed, about, found) in zip(chosen, crates_at_once.map(
                lambda crate: test_crate(crate, expected[crate], tool, target, args.sdk, cc, tests_at_once), chosen)):
            print(about, flush=True)
            total += passed
            if not passed:
                without.append(crate)
            problems += [f"{crate}: {problem}" for problem in found]
    if native.toolchain_stamp(tool) != stamp:
        raise identity.IdentityError("OpenRattle inputs changed during the run")
    if not total:
        problems.append("no test ran and passed")
    if problems:
        sys.exit("\n".join(["Native unit tests FAILED", *problems]))
    print(f"Native unit tests passed: {total} tests of {', '.join(crate for crate in chosen if crate not in without)}")
    if without:
        print(f"NOT COVERED, their tests do not build with OpenRattle: {', '.join(without)}")


if __name__ == "__main__":
    try:
        main()
    except (identity.IdentityError, OSError, ValueError) as error:
        sys.exit(f"tools/rattle/native test: {error}")
