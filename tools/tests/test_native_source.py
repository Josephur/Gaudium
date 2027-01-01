"""The hosted native regression check runs without an OpenRattle installation."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rattle"))
import native_source  # noqa: E402


class NativeSourceTests(unittest.TestCase):
    def test_rejects_the_940_regression_outside_the_process_boundary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = "use std::os::unix::{process::{CommandExt as Launch}, fs};\n"
            for location in ("gaudium/both/src/launch.rs", "gaudium/src/engine/calibrate.rs"):
                path = root / location
                path.parent.mkdir(parents=True)
                path.write_text(source, encoding="utf-8")
            self.assertEqual(list(native_source.check(root)), [
                "gaudium/src/engine/calibrate.rs:1: CommandExt requires gaudium/both or a cfg(test) item",
            ])

    def test_rejects_pre_exec_through_a_glob_import(self):
        self.assertEqual(list(native_source.violations("""
use std::os::unix::process::*;
fn launch() { cmd.pre_exec(setup); }
""")), [(3, "pre_exec")])

    def test_a_string_continued_on_the_next_line_hides_nothing_after_it(self):
        self.assertEqual(list(native_source.violations(r"""
fn a() { eprintln!("one \
  two"); }
use std::os::unix::process::CommandExt;
fn b() { println!("x"); }
""")), [(4, "CommandExt")])

    def test_skips_only_the_test_item(self):
        self.assertEqual(list(native_source.violations("""
#[cfg ( test )]
#[allow(unused)]
fn fixture() {
    use std::os::unix::process::CommandExt;
    let _ = || { cmd.pre_exec(setup); };
}
#[cfg(any(test, unix))]
use std::os::unix::process::CommandExt;
""")), [(9, "CommandExt")])

    def test_a_test_only_parameter_does_not_hide_a_production_function(self):
        self.assertEqual(list(native_source.violations("""
fn launch(#[cfg(test)] fixture: u32) {
    cmd.pre_exec(setup);
}
""")), [(3, "pre_exec")])

    def test_ignores_comments_literals_and_supported_exit_status_trait(self):
        self.assertEqual(list(native_source.violations(r'''
// CommandExt
/* outer /* nested */ CommandExt */
let _ = "CommandExt";
let _ = r#" } " pre_exec "#;
use std::os::unix::process::ExitStatusExt;
''')), [])
