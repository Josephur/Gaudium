"""The runner of the native unit tests: what it compiles, how it reads results and what it refuses. Needs no compiler."""

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rattle"))
import identity  # noqa: E402
import native_sdk  # noqa: E402
import native_units as units  # noqa: E402

# Stands in for the compiled harness: the id of the test says how it ends.
PROGRAM = """#!/bin/sh
echo "ran $1 in $(pwd) for $CARGO_MANIFEST_DIR"
case $1 in
  a*) exit 50;; b*) exit 51;; c*) exit 52;; d*) exit 0;;
  e*) echo "a known message"; kill -ILL $$;; f*) kill -TRAP $$;; 9*) sleep 60;;
  g*) printf "thread 'main' panicked at src/lib.rs:4:5:\\nexpected diagnostic here\\n" >&2; kill -ILL $$;;
  h*) printf "panicked at src/lib.rs:8:2:\\ncore diagnostic\\n" >&2; kill -ILL $$;;
  i*) printf "panicked: bare diagnostic\\n" >&2; kill -ILL $$;;
  j*) printf "thread 'main' panicked: expected diagnostic\\n"; printf "panicked: wrong\\n" >&2; kill -ILL $$;;
  k*) printf "panicked: expected diagnostic\\nthread 'main' panicked at src/lib.rs:9:1:\\nwrong\\n" >&2; kill -ILL $$;;
esac
"""


KEY = "a" * 16


class Endings(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.program = Path(folder.name) / "tests"
        self.program.write_text(PROGRAM)
        self.program.chmod(0o755)

    def ending(self, key, ending="", message=b"", seconds=20):
        test = units.Test(key, "crate::it", ending, message)
        return units.run_test(self.program, test, self.program.parent, dict(os.environ), seconds)[0]

    def test_only_the_harness_can_report_a_pass(self):
        self.assertEqual([self.ending(key) for key in "abcdef"], [
            "passed", "returned an error", "is not in the harness", "ended with status 0", "panicked", "ran out of room"])

    def test_a_test_that_hangs_is_ended(self):
        self.assertEqual(self.ending("9", seconds=0.2), "timed out")

    def test_should_panic_asks_for_the_panic(self):
        self.assertEqual(self.ending("e", "panics"), "passed")
        self.assertEqual(self.ending("a", "panics"), "did not panic")
        self.assertEqual(self.ending("f", "panics"), "ran out of room")

    def test_should_panic_with_expected_message_checks_the_panic_payload_on_stderr(self):
        self.assertEqual(self.ending("g", "panics", b"expected diagnostic"), "passed")
        self.assertEqual(self.ending("h", "panics", b"core diagnostic"), "passed")
        self.assertEqual(self.ending("i", "panics", b"bare diagnostic"), "passed")
        # Trailing newline of the hook is not part of the panic payload.
        self.assertEqual(self.ending("i", "panics", b"bare diagnostic\n"), "panicked without the expected message")
        # SIGILL with text only on stdout or without a panic header must not pass.
        self.assertEqual(self.ending("e", "panics", b"a known message"), "panicked without the expected message")
        self.assertEqual(self.ending("j", "panics", b"expected diagnostic"), "panicked without the expected message")
        # Earlier stderr lines that look like a panic header do not mask the final panic message.
        self.assertEqual(self.ending("k", "panics", b"expected diagnostic"), "panicked without the expected message")
        self.assertEqual(self.ending("a", "panics", b"expected diagnostic"), "did not panic")
        self.assertEqual(self.ending("f", "panics", b"expected diagnostic"), "ran out of room")


class Coverage(unittest.TestCase):
    KNOWN = [{"reason": "r", "tests": {"c::x": "no process"}}]

    def check(self, listed, sources, **expected):
        def make(i, name, value):
            if isinstance(value, tuple):
                return units.Test(f"{i:016x}", name, value[0], value[1])
            return units.Test(f"{i:016x}", name, value)

        tests = [make(i, name, value) for i, (name, value) in enumerate(listed.items())]
        return list(units.check_list(expected, tests, sources))

    def test_every_test_of_the_sources_is_listed_or_left_out_by_name(self):
        both = {"c::a::x": "", "c::b::x": "ignored"}
        self.assertEqual(self.check(both, both), [])
        self.assertEqual(self.check({"c::a::x": ""}, both),
                         ["c::b::x is a #[test] in the sources, and the compiler did not list it"])
        self.assertIn("c::b::x is in the compiler's list, and it is no", self.check(both, {"c::a::x": ""})[0])
        left_out = [{"reason": "r", "tests": ["c::b::x"]}]
        self.assertEqual(self.check({"c::a::x": ""}, both, left_out=left_out), [])
        self.assertIn("not. Remove its entry", self.check(both, both, left_out=left_out)[0])

    def test_the_endings_agree_for_each_test_and_not_only_in_number(self):
        for compiler, sources in (("", "ignored"), ("ignored", ""), ("panics", ""), ("", "panics"), ("panics", "ignored")):
            with self.subTest(compiler=compiler, sources=sources):
                self.assertEqual(self.check({"c::x": compiler}, {"c::x": sources}), [
                    f"c::x is {compiler or 'to run'} in the compiler's list and {sources or 'to run'} in the sources"])
        for compiler, sources in ((("panics", b"hi"), "panics"), ("panics", ("panics", b"hi")),
                                  (("panics", b"hi"), ("panics", b"bye")), (("panics", b"hi"), "")):
            with self.subTest(compiler=compiler, sources=sources):
                self.assertEqual(len(self.check({"c::x": compiler}, {"c::x": sources})), 1)
        self.assertEqual(self.check({"c::x": ("panics", b"hi")}, {"c::x": ("panics", b"hi")}), [])
        swapped = self.check({"c::a::x": "ignored", "c::b::x": ""}, {"c::a::x": "", "c::b::x": "ignored"})
        self.assertEqual(len(swapped), 2)

    def test_a_crate_without_a_pass_is_refused(self):
        self.assertEqual(list(units.judge({}, {})), ["no test ran and passed"])
        self.assertIn("no test ran and passed", list(units.judge({}, {"c::x": ("panicked", "")})))

    def test_known_failures_fail_in_the_known_way_or_the_run_fails(self):
        def judge(*result, known=self.KNOWN):
            return list(units.judge({"known_failures": known}, {"c::x": result, "c::ok": ("passed", "")}))

        self.assertEqual(judge("panicked", "Err: no process yet"), [])
        self.assertIn("it passed. Remove its entry", judge("passed", "")[0])
        self.assertIn("not in the known way", judge("panicked", "assertion failed")[0])
        self.assertIn("not in the known way", judge("timed out", "no process")[0])
        self.assertEqual(judge("panicked", "", known=[]), ["c::x panicked"])
        self.assertIn("no such test ran", list(units.judge({"known_failures": self.KNOWN}, {"c::ok": ("passed", "")}))[0])

    def test_the_compilers_list_is_read(self):
        a, b, c, d = "00000000000000af", "0" * 16, "f" * 16, "1" * 16
        self.assertEqual(units.read_list(f"{a} c::a\n{b} c::b ignored\n{c} c::d panics \n{d} c::e panics 6869\n".encode()), [
            units.Test(a, "c::a", ""), units.Test(b, "c::b", "ignored"),
            units.Test(c, "c::d", "panics"), units.Test(d, "c::e", "panics", b"hi")])
        self.assertEqual(units.read_list(b""), [])

    def test_a_malformed_list_is_refused(self):
        a = "00000000000000af"
        for line in ("", " ", a, f"{a} ", f"{a}  ", " c::a", "af c::a", f"{a.upper()} c::a", f"0x{a[2:]} c::a",
                     f"{a} c::a ", f"{a} c::a later", f"{a} c::a ignored ", f"{a} c::a ignored 6869",
                     f"{a} c::a panics", f"{a} c::a panics 686", f"{a} c::a panics hi",
                     f"{a} c::a panics 6869 more", f"{a}  c::a", f"\t{a} c::a",
                     # Names that are no path of a crate, and characters that only look like a separator.
                     f"{a} ?::ok", f"{a} ok", f"{a} ::ok", f"{a} c::", f"{a} c:::a", f"{a} c::1a", f"{a} c::a::", f"{a} c::é",
                     f"{a} c::a\v{'2' * 16} c::b", f"{a} c::a\f", f"{a}\vc::a", f"{a} c::a\r",
                     f"{a} c::a\x1c{'2' * 16} c::b", f"{a} c::a\u2028", f"{a} c::a\vignored",
                     f"{a} c::a\r{'2' * 16} c::b", f"\r{a} c::a"):
            with self.subTest(line=line), self.assertRaisesRegex(identity.IdentityError, "unknown entry"):
                units.read_list(f"{'1' * 16} c::ok\n{line}\n".encode())
        with self.assertRaisesRegex(identity.IdentityError, "cut off"):
            units.read_list(f"{a} c::a".encode())

    def test_a_repeated_id_or_name_is_refused(self):
        a, b = "00000000000000af", "00000000000000b0"
        # The harness picks by id: it would run the first test twice and the second never.
        with self.assertRaisesRegex(identity.IdentityError, f"{a} 2 times"):
            units.read_list(f"{a} c::first\n{b} c::other\n{a} c::second\n".encode())
        with self.assertRaisesRegex(identity.IdentityError, "c::same 2 times"):
            units.read_list(f"{a} c::same\n{b} c::same\n".encode())

    def crate(self, **files):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for name, text in files.items():
            path = Path(folder.name) / name.replace("__", "/")
            path = path.with_suffix(".rs")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return units.source_tests(Path(folder.name) / "lib.rs", "c")

    def test_the_sources_name_their_tests_and_how_they_end(self):
        found = self.crate(
            lib='mod a;\npub(crate) mod b;\n#[cfg(test)]\n#[path = "far/away.rs"]\nmod tests;\n'
                '#[cfg_attr(feature = "openrattle-native", path = "far/native.rs")]\nmod backend;\n'
                '// #[test] fn no() {}\nconst S: &str = "one \\\n  #[test] fn no() {}";\n'
                'fn outer() -> [u8; 2] { #[test] fn no() {} }\nstruct Z { f: fn(u8) -> u8 }\n',
            a='mod inner { mod deep; #[test] #[ignore = "opens a card"] fn after() {}\n'
              '#[ignore]\n#[cfg(feature = "x")]\n#[test]\npub fn before() {} }\n',
            a__inner__deep='// — multi-byte comment before attributes\n#[test]\n#[should_panic]\nfn same() {}\n'
                           '#[test]\n#[should_panic(expected = "a \\"quote\\"\\n\\x7f\\u{3b1}",)]\nfn msg() {}\n'
                           '#[test]\n#[should_panic /* note */ = r#"raw "msg""#]\nfn eq() {}\n'
                           '#[test]\n#[should_panic(expected = "")]\nfn empty() {}\n',
            b__mod="mod c;\n#[test] fn same() {}", b__c="#[ignore] #[should_panic(expected = \"x\")] #[test] fn both() {}",
            far__away="mod near;\n#[test] fn same() {}", far__near="#[test] fn n() {}",
            far__native="#[test] fn m() {}")
        self.assertEqual(found, {
            "c::a::inner::deep::same": "panics",
            "c::a::inner::deep::msg": ("panics", 'a "quote"\n\x7fα'.encode("utf-8")),
            "c::a::inner::deep::eq": ("panics", b'raw "msg"'),
            "c::a::inner::deep::empty": "panics",
            "c::a::inner::after": "ignored", "c::a::inner::before": "ignored",
            "c::b::c::both": "ignored", "c::b::same": "", "c::tests::near::n": "", "c::tests::same": "",
            "c::backend::m": ""})

    def test_the_engine_crates_should_panic_messages_are_read(self):
        found = units.source_tests(units.native.ENGINE / "src/lib.rs", "gaudium")
        self.assertEqual(found["gaudium::vision::host_vit::tests::bf16_microkernel_rejects_short_a_pack"],
                         ("panics", b"a_pack too short"))
        self.assertEqual(found["gaudium::vision::host_vit::tests::bf16_microkernel_rejects_short_b_pack"],
                         ("panics", b"b_pack too short"))
        self.assertEqual(found["gaudium::engine::qwen4::graphs::tests::slot_state_form_refuses_a_wide_plain_slot"],
                         ("panics", b"one K=0 row"))

    def test_sources_that_cannot_be_judged_are_refused(self):
        for text, why in (
                ('#[cfg_attr(unix, ignore)]\n#[test]\nfn a() {}', "cannot tell"),
                ('#[cfg_attr(feature = "openrattle-native", ignore)]\n#[test]\nfn a() {}', "cannot tell"),
                ('#[cfg_attr(unix, should_panic(expected = "x"))]\n#[test]\nfn a() {}', "cannot tell"),
                ('#[cfg_attr(unix, path = "x.rs")]\nmod a;', "cannot tell"),
                ('#[test]\n#[should_panic]\n#[should_panic]\nfn a() {}', "more than one"),
                ('#[test]\n#[should_panic()]\nfn a() {}', "cannot read"),
                ('#[test]\n#[should_panic("x")]\nfn a() {}', "cannot read"),
                ('#[test]\n#[should_panic(other = "x")]\nfn a() {}', "cannot read"),
                ('#[test]\n#[should_panic(expected = b"x")]\nfn a() {}', "cannot read"),
                ('#[test]\n#[should_panic(expected = "\\x80")]\nfn a() {}', "cannot read"),
                ('#[test]\n#[should_panic(expected = concat!("a", "b"))]\nfn a() {}', "cannot read"),
                ('#[test]\n#[should_panic = 1]\nfn a() {}', "cannot read"),
                ("#[test]\nstruct A;", "something else than a function"),
                ("#[test] fn a() {}\n#[cfg(unix)]\n#[test] fn a() {}", "twice")):
            with self.subTest(text=text), self.assertRaisesRegex(identity.IdentityError, why):
                self.crate(lib=text)
        with self.assertRaises(FileNotFoundError):
            self.crate(lib="mod gone;")

    def test_the_test_that_opens_cards_is_known_as_ignored(self):
        name, entry = units.CRATES["video"]
        found = units.source_tests(units.native.ENGINE / entry, name)
        self.assertEqual(found["gaudium_video::probe::tests::every_open_card_answers_for_itself"], "ignored")

    def test_no_test_inherits_a_card_or_a_setting_of_the_engine(self):
        with patch.dict(os.environ, {"GAUDIUM_TEST_CARDS": "/dev/null", "GAUDI_CARD_OWNER": "x", "HABANA_VISIBLE_DEVICES": "all",
                                     "HABANA_LOGS": "x", "HLS_MODULE_ID": "3", "PATH": "p"}, clear=True):
            self.assertEqual(units.child_environment(Path("tmp"), Path("crate")), {
                "PATH": "p", "TMPDIR": "tmp", "HABANA_VISIBLE_DEVICES": "", "CARGO_MANIFEST_DIR": "crate"})

    def test_the_expectations_name_tests_that_exist(self):
        """A renamed or deleted test shows here, on a machine without the compiler."""
        expected = json.loads(units.EXPECTED.read_text())
        self.assertEqual(set(expected), set(units.CRATES))
        for crate, about in expected.items():
            with self.subTest(crate=crate):
                self.assertLessEqual(set(about), {"known_failures", "left_out", "does_not_build"})
                if broken := about.get("does_not_build"):
                    self.assertEqual((set(broken), len(about)), ({"step", "error", "reason"}, 1))
                    self.assertTrue(all(broken.values()))
                name, entry = units.CRATES[crate]
                sources = units.source_tests(units.native.ENGINE / entry, name)
                self.assertTrue(sources)
                groups = [*about.get("known_failures", ()), *about.get("left_out", ())]
                self.assertTrue(all(group["reason"] and group["tests"] for group in groups))
                self.assertTrue(all(units.known_failures(about).values()))
                names = [test for group in groups for test in group["tests"]]
                self.assertEqual(len(names), len(set(names)))
                self.assertLessEqual(set(names), set(sources))
                self.assertEqual({sources[test] for test in units.known_failures(about)} - {""}, set())


class Compile(unittest.TestCase):
    TOOL = {"RATTLE_COMPILER": "frontend", "RATTLE_STD_CRATES": "std", "RATTLE_LIBRARY": "lib",
            "RATTLE_DEFAULT_PROCESSOR": "cpu-of-the-pin", "RATTLE_SOURCE_COMMIT": "commit",
            "RATTLE_COMPILER_SHA256": "digest"}

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        harness = self.root / "home" / "bazel" / "harness"
        harness.mkdir(parents=True)
        for name in ("plain.rt", "protocol.rt"):
            (harness / name).write_text(name)
        self.tool = {**self.TOOL, "RATTLE_HOME": str(self.root / "home")}

    def commands(self, crate):
        calls = []

        def record(command, **options):
            calls.append(list(map(str, command)))
            if command[1] == "test-list":
                Path(command[command.index("--output") + 1]).write_text(f"{KEY} c::x\n")

        work = self.root / "work"
        work.mkdir()
        with patch.object(subprocess, "run", side_effect=record), \
             patch.object(native_sdk, "stage", return_value=self.root / "sdk"):
            program, tests, in_source = units.build(crate, self.tool, work, self.root, "cc", None)
        self.assertEqual((program, tests), (work / "tests", [units.Test(KEY, "c::x", "")]))
        self.assertTrue(in_source)
        self.assertTrue((work / "src/gaudium" / units.HARNESS / "protocol.rt").is_file())
        return calls

    def test_only_the_tested_crate_keeps_its_tests_and_the_harness_is_linked(self):
        calls = self.commands("card")
        steps = [(call[1], call[call.index("--crate-name") + 1], "--tests" in call)
                 for call in calls if call[0] == "frontend" and call[1] in {"interface", "bodies", "test-list"}]
        order = ["gaudium_decisions", "gaudium_files", "gaudium_both", "gaudium_base", "gaudium_card", units.HARNESS]
        self.assertEqual([name for step, name, _ in steps if step == "interface"], order)
        self.assertEqual([entry for entry in steps if entry[2] or entry[0] == "test-list"],
                         [(step, "gaudium_card", True) for step in ("interface", "bodies", "test-list")])
        bodies = {call[call.index("--crate-name") + 1]: call for call in calls if call[1] == "bodies"}
        # What the crate's dev-dependencies ask for, and the release's own condition.
        for word in ("gaudium_both/test-support", "gaudium_base/test-support"):
            self.assertIn(word, bodies[word.partition("/")[0]])
        self.assertNotIn("gaudium_card/test-support", bodies["gaudium_card"])
        self.assertIn("gaudium_card/openrattle-native", bodies["gaudium_card"])
        self.assertIn(f"gaudium_card/CARGO_MANIFEST_DIR={units.native.ENGINE / 'card'}", bodies["gaudium_card"])
        link = calls[-1]
        self.assertEqual((link[1], link[link.index("--crate-name") + 1]), ("link", units.HARNESS))
        self.assertIn("--unproved", link)
        self.assertFalse([call for call in calls if "cargo" in call[0]])

    def test_a_crate_without_the_sdk_takes_none(self):
        calls = self.commands("text")
        self.assertFalse([word for call in calls for word in call if str(self.root / "sdk") in word])
        self.assertTrue((self.root / "work/src/gaudium/text/tests/data/tokenizer/qwen_cases.json").is_file())

    def run_main(self, *args, results="a", fails=None, expected=None, listed="", sources="", raw=None, scan=None):
        """Run the command with a stand-in for the compiler. Return the exit code or message, and the output."""
        def compile_stub(crates, tool, work, binary, *unused, log, tested, **more):
            if fails:
                log.write(fails[2])
                raise subprocess.CalledProcessError(1, ["frontend", fails[0], "--crate-name", fails[1]])
            binary.write_text(PROGRAM)
            binary.chmod(0o755)
            text = "".join(f"{key}{i:015x} {tested}::t{i}{listed}\n" for i, key in enumerate(results))
            (work / "tests.list").write_bytes(text.encode() if raw is None else raw)

        listing = self.root / "expected.json"
        listing.write_text(json.dumps({**{crate: {} for crate in units.CRATES}, **(expected or {})}))
        out = io.StringIO()
        with patch.object(units.native, "compile_program", side_effect=compile_stub), \
             patch.object(units, "source_tests", side_effect=scan or (lambda entry, crate: {
                 f"{crate}::t{i}": sources for i in range(len(results))})), \
             patch.object(units, "EXPECTED", listing), \
             patch.object(identity, "inspect_toolchain", return_value=({}, self.tool)), \
             patch.object(units.native, "toolchain_stamp", return_value=1), \
             patch.dict(os.environ, {"CARGO_TARGET_DIR": str(self.root / "target")}), \
             patch.object(sys, "argv", ["native test", *args]), \
             contextlib.redirect_stdout(out):
            try:
                units.main()
                code = 0
            except SystemExit as stopped:
                code = stopped.code
        return code, out.getvalue()

    def test_a_run_passes_with_its_counts_and_leaves_nothing_behind(self):
        code, out = self.run_main("files", "text", results="aa")
        self.assertEqual(code, 0)
        self.assertIn("files: 2 tests, 2 passed, 0 failed (0 known), 0 ignored", out)
        self.assertIn("Native unit tests passed: 4 tests of files, text", out)
        self.assertEqual(list((self.root / "target/openrattle/work-v1").iterdir()), [])

    def test_a_failure_an_empty_list_and_a_lost_test_fail_the_run(self):
        code, out = self.run_main("files", results="ab")
        self.assertIn("files: gaudium_files::t1 returned an error", code)
        self.assertIn(f"ran b000000000000001 in {units.native.ENGINE / 'files'} for {units.native.ENGINE / 'files'}", out)
        self.assertIn("no test ran and passed", self.run_main("files", results="")[0])

    def test_nothing_starts_when_the_compiler_and_the_sources_disagree(self):
        marker = self.root / "started"
        program = f"#!/bin/sh\ntouch '{marker}'\nexit 50\n"
        with patch.dict(globals(), {"PROGRAM": program}):
            for listed, sources in (("", "ignored"), (" ignored", ""), (" panics ", "ignored"), (" panics ", ""), ("", "panics")):
                with self.subTest(listed=listed, sources=sources):
                    code, out = self.run_main("files", results="aa", listed=listed, sources=sources)
                    self.assertIn("gaudium_files::t0 is", code)
                    self.assertIn("files: 2 tests listed, and none was started", out)
                    self.assertFalse(marker.exists())
            code, out = self.run_main("files", results="aa", listed=" ignored", sources="ignored")
            self.assertIn("no test ran and passed", code)
            self.assertFalse(marker.exists())
            self.assertEqual(self.run_main("files")[0], 0)
            self.assertTrue(marker.exists())

    def test_a_list_with_a_bare_carriage_return_is_refused_as_the_file_holds_it(self):
        started = self.root / "started"
        with patch.dict(globals(), {"PROGRAM": f"#!/bin/sh\ntouch '{started}'\nexit 50\n"}):
            with self.assertRaisesRegex(identity.IdentityError, "unknown entry"):
                self.run_main("files", results="aa", raw=b"%s gaudium_files::t0\r%s gaudium_files::t1\n" % (
                    b"a" * 16, b"b" * 16))
        self.assertFalse(started.exists())

    def test_a_panic_with_another_message_never_passes(self):
        """The real scan of a planted source, compared with the compiler list and the stderr panic payload."""
        source = self.root / "lib.rs"
        source.write_text('#[test]\n#[should_panic(expected = "expected diagnostic")]\nfn t0() {}\n')
        scan = units.source_tests
        started = self.root / "started"
        wrong_program = f"#!/bin/sh\ntouch '{started}'\nprintf 'panicked: a different diagnostic\\n' >&2\nkill -ILL $$\n"
        right_program = f"#!/bin/sh\ntouch '{started}'\nprintf \"thread 'main' panicked at src/lib.rs:3:1:\\nexpected diagnostic\\n\" >&2\nkill -ILL $$\n"
        expected_hex = b"expected diagnostic".hex().encode()

        def planted(entry, crate):
            return scan(source, crate)

        with patch.dict(globals(), {"PROGRAM": wrong_program}):
            # Disagreement between source and compiler list stops before any test runs.
            for payload in (b"", b"6f74686572"):
                with self.subTest(payload=payload):
                    code, out = self.run_main("files", scan=planted, raw=b"%s gaudium_files::t0 panics %s\n" % (b"a" * 16, payload))
                    self.assertIn("gaudium_files::t0 is", code)
                    self.assertIn("none was started", out)
                    self.assertFalse(started.exists())
            # Matching list and source runs the test and rejects a panic with another message.
            code, _ = self.run_main("files", scan=planted, raw=b"%s gaudium_files::t0 panics %s\n" % (b"a" * 16, expected_hex))
            self.assertTrue(started.exists())
            self.assertIn("panicked without the expected message", code)

        started.unlink()
        with patch.dict(globals(), {"PROGRAM": right_program}):
            self.assertEqual(self.run_main("files", scan=planted, raw=b"%s gaudium_files::t0 panics %s\n" % (b"a" * 16, expected_hex))[0], 0)
            self.assertTrue(started.exists())

            # Without a message in the sources the compiler may not bring one either, and any panic passes.
            started.unlink()
            source.write_text("#[test]\n#[should_panic]\nfn t0() {}\n")
            code, _ = self.run_main("files", scan=planted, raw=b"%s gaudium_files::t0 panics 6578\n" % (b"a" * 16))
            self.assertIn("gaudium_files::t0 is", code)
            self.assertFalse(started.exists())
            self.assertEqual(self.run_main("files", scan=planted, raw=b"%s gaudium_files::t0 panics \n" % (b"a" * 16))[0], 0)
            self.assertTrue(started.exists())

    def test_a_crate_that_does_not_build_is_never_reported_as_passed(self):
        broken = {"both": {"does_not_build": {"step": "bodies", "error": "no such name", "reason": "why"}}}
        known = ("bodies", "gaudium_both", "error: no such name")
        code, out = self.run_main("both", fails=known, expected=broken)
        self.assertIn("no test ran and passed", code)
        self.assertIn("does not build in test mode, 0 tests ran (why)", out)
        self.assertNotIn("gaudium_both", code)
        for other in (("bodies", "gaudium_both", "another error"), ("object", "gaudium_both", "no such name"),
                      ("bodies", "gaudium_files", "no such name")):
            with self.subTest(other=other):
                self.assertIn("both: does not build in test mode (step", self.run_main("both", fails=other, expected=broken)[0])
        self.assertIn("NOT EXPECTED", self.run_main("both", fails=known)[1])
        self.assertIn("it does. Remove its entry", self.run_main("both", expected=broken)[0])

    def test_wrong_arguments_and_a_missing_toolchain_stop_before_a_build(self):
        def run(*args):
            return subprocess.run([sys.executable, "-B", units.HERE / "native", "test", *args],
                                  env={**os.environ, "RATTLE_HOME": ""}, capture_output=True, text=True, timeout=30)

        for args, message in ((["engine"], "unknown crate engine"), (["card"], "--sdk is required for card"),
                              (["files", "--jobs", "0"], "positive number")):
            with self.subTest(args=args):
                done = run(*args)
                self.assertEqual(done.returncode, 2)
                self.assertIn(message, done.stderr)
        done = run("files")
        self.assertEqual(done.returncode, 1)
        self.assertIn("RATTLE_HOME is not set", done.stderr)
        self.assertEqual(run("--help").returncode, 0)


if __name__ == "__main__":
    unittest.main()
