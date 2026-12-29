//! Only the command selects the mode. Prompt text is data, even when it
//! names another command. Stop at an unknown option before any model load.
//! A command is named where its own parser reads an option, so options may
//! stand before it. Help reads no input, writes no file and sets nothing up.
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

fn command(args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_gaudium"));
    command
        .args(args)
        .env_remove("GAUDIUM_MODEL")
        .env_remove("GAUDIUM_MODEL_REGISTRY")
        .env_remove("GAUDIUM_KERNELS")
        .env_remove("GAUDIUM_H6")
        .env_remove("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT");
    command
}

fn output(args: &[&str]) -> std::process::Output {
    command(args).output().unwrap()
}

fn assert_usage(result: &std::process::Output, args: &[&str]) {
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(result.status.success(), "{args:?}: {:?} {stderr}", result.status);
    assert!(String::from_utf8_lossy(&result.stdout).contains("Usage:"), "{args:?}");
}

/// The run fails, and with what the parser of the expected command says.
fn assert_refused(args: &[&str], by: &str) {
    let result = output(args);
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(!result.status.success() && stderr.contains(by), "{args:?}: {:?} {stderr}", result.status);
}

#[test]
fn command_names_in_prompts_and_system_messages_are_data() {
    for option in ["--prompt", "--system"] {
        let run = |value: &str| output(&["--generate", option, value, "--invalid-test-argument"]);
        let control = run("hello");
        assert!(!control.status.success());
        assert!(String::from_utf8_lossy(&control.stderr)
            .contains("unknown argument '--invalid-test-argument'"));
        for value in [
            "--serve",
            "--generate",
            "--embed",
            "--build-cache",
            "--make-cert",
            "--trim-cache",
            "--fp8-pack",
            "--fp8-calibrate",
            "--kv-calibrate",
            "--help",
            "-h",
            "--version",
            "--q4-direct",
            "--direct-nic",
        ] {
            let actual = run(value);
            assert_eq!(actual.status, control.status, "{option} {value}");
            assert_eq!(actual.stdout, control.stdout, "{option} {value}");
            assert_eq!(actual.stderr, control.stderr, "{option} {value}");
        }
    }
}

#[test]
fn explicit_modes_and_help_still_select_their_command() {
    for args in [
        &["--serve", "--invalid-test-argument"][..],
        &["--ghost-drafts", "--serve", "--invalid-test-argument"],
        &["--build-cache", "--serve", "--invalid-test-argument"],
        &[
            "--build-cache",
            "--model",
            "m=absent",
            "--serve",
            "--invalid-test-argument",
        ],
    ] {
        let result = output(args);
        assert!(!result.status.success());
        assert!(
            String::from_utf8_lossy(&result.stderr).contains("unknown --serve flag"),
            "{args:?}"
        );
    }
    // `--serve --ui-dir --build-cache`: `--build-cache` is the value of `--ui-dir`, never retired.
    assert_refused(
        &["--serve", "--ui-dir", "--build-cache", "--invalid-test-argument"],
        "unknown --serve flag '--invalid-test-argument'",
    );
    assert_usage(
        &output(&["--serve", "--ui-dir", "--build-cache", "--help"]),
        &["--serve", "--ui-dir", "--build-cache", "--help"],
    );
    for args in [
        &["--help"][..],
        &["--generate", "-h"],
        &["--doctor", "--help"],
        &["--hpu-smoke", "-h"],
        &["--serve", "--help"],
        &["--serve", "--model", "absent", "--help"],
        &["--embed", "--help"],
        &["--inspect-model", "--help"],
        &["--inspect-model", "absent", "--help"],
        &["--probe-copy", "--help"],
        &["--probe-copy", "1", "--help"],
        &["--probe-park-copy", "1", "-h"],
        &["--compare-weights", "absent", "absent", "--help"],
        &["--tokenize", "absent", "text", "--help"],
        // a line without a command that a parser read to its end, and help as an option in it
        &["--model", "absent", "--help"],
        &["--chat", "-h"],
        &["--prompt", "hello", "--help"],
        &["--mock-speed", "1", "--help"],
        &["--context-radar", "--q3-direct", "absent", "--help"],
    ] {
        assert_usage(&output(args), args);
    }
}

#[test]
fn a_line_without_a_command_is_refused_whatever_its_values_spell() {
    let dir = std::env::temp_dir().join(format!("gaudium-cli-none-{}", std::process::id()));
    let path = dir.to_str().unwrap();
    for args in [
        &["--prompt", "hello"][..],
        &["--prompt", "--help"],
        &["--prompt", "-h"],
        &["--system", "--help"],
        &["--model", "--help"],
        &["--host", "--help"],
        // a misspelled command is no command, with a request for help or without
        &["--prompt", "--help", "--generat"],
        &["--prompt", "hello", "--help", "--generat"],
        &["--model", "absent", "--help", "--serv"],
        &["--nonexistent-command", "--help"],
        &["--generat", "--prompt", "hello", "-h"],
        // the text of --tokenize is no request for help, whatever follows it
        &["--tokenize", "absent", "--help", "--bogus"],
        &["--tokenize", "absent", "-h", "--bogus"],
        // and it sets nothing up, nor does a command by place with the wrong number of arguments
        &["--check-placement", path, "--tokenize", "absent", "--help", "--bogus"],
        &["--check-placement", path, "--tokenize", "absent"],
        &["--check-placement", path, "--inspect-model", "absent", "extra"],
        &["--check-placement", path, "--doctor", "extra"],
        &["--check-placement", path, "--prompt", "--help"],
        &["--check-placement", path, "--nonexistent-command", "--help"],
        &["--check-placement", path, "--model", "absent"],
        &["--check-placement", path, "--q3-direct", "absent", "--model", "absent"],
    ] {
        let result = output(args);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(2), "{args:?}: {stderr}");
        assert!(stderr.contains("unknown or incomplete command"), "{args:?}: {stderr}");
        assert!(result.stdout.is_empty(), "{args:?} printed");
        assert!(!dir.exists(), "{args:?} created {path}");
    }
}

#[test]
fn options_before_a_command_are_read_by_its_own_parser() {
    for args in [
        &["--host", "localhost", "--serve", "--help"][..],
        &["--build-cache", "--host", "localhost", "--serve", "--help"],
        &["--chat", "--generate", "--help"],
        &["--fp8-cache", "absent", "--fp8-pack", "--help"],
        &["--max-ctx", "4096", "--kv-calibrate", "-h"],
        &["--out", "absent", "--fp8-calibrate", "--help"],
        &["--cache-dir", "absent", "--trim-cache", "--help"],
        &["--cert-days", "3", "--make-cert", "absent", "--help"],
        &["--model", "absent", "--help", "--serve"],
        &["--help", "--generate"],
    ] {
        assert_usage(&output(args), args);
    }
    for (args, by) in [
        (&["--host", "localhost", "--serve", "--invalid-test-argument"][..], "unknown --serve flag"),
        (&["--build-cache", "--host", "localhost", "--serve", "--invalid-test-argument"], "unknown --serve flag"),
        (&["--chat", "--generate", "--invalid-test-argument"], "unknown argument '--invalid-test-argument'"),
        (&["--build-cache", "--invalid-test-argument"], "unknown argument '--invalid-test-argument'"),
        (&["--fp8-cache", "absent", "--fp8-pack", "--invalid-test-argument"], "unknown --fp8-pack argument"),
        (&["--build-cache", "--embed", "--invalid-test-argument"], "unknown --embed flag"),
        // the value of an option is no command, whichever parser reads it
        (&["--chat", "--prompt", "--serve", "--generate", "--invalid-test-argument"], "unknown argument '--invalid-test-argument'"),
        (&["--system", "--fp8-pack", "--generate", "--invalid-test-argument"], "unknown argument '--invalid-test-argument'"),
        (&["--host", "--generate", "--serve", "--invalid-test-argument"], "unknown --serve flag"),
        (&["--model", "--fp8-pack", "--serve", "--invalid-test-argument"], "unknown --serve flag"),
        // and a command read by place keeps its arguments
        (&["--tokenize", "absent", "--serve"], "TOKENIZE FAIL"),
        (&["--tokenize", "absent", "--help"], "TOKENIZE FAIL"),
    ] {
        assert_refused(args, by);
    }
}

#[test]
fn help_reads_no_file_an_option_names() {
    let dir = std::env::temp_dir().join(format!("gaudium-cli-input-{}", std::process::id()));
    let absent = dir.join("absent");
    let absent = absent.to_str().unwrap();
    for option in [
        "--prompt-file",
        "--prompt-ids-file",
        "--also-prompt-file",
        "--also-prompt-ids-file",
        "--after-prompt-file",
        "--oracle-file",
        "--force-tokens-file",
        "--score-rows",
    ] {
        let args = ["--generate", option, absent, "--help"];
        assert_usage(&output(&args), &args);
        assert_refused(&["--generate", option, absent, "--invalid-test-argument"], "unknown argument");
    }
    for args in [
        &["--weight-patch", absent, "--serve", "--help"][..],
        &["--weight-patch", absent, "--host", "localhost", "--serve", "-h"],
        &["--mind-reader", absent, "--serve", "--help"],
        &["--steer", absent, "--generate", "--help"],
    ] {
        assert_usage(&output(args), args);
    }
    // without the request for help the files are read, after the options
    assert_refused(&["--generate", "--prompt-file", absent], "read --prompt-file");
    assert_refused(&["--generate", "--force-tokens-file", absent], "read --force-tokens-file");
    assert_refused(&["--weight-patch", absent, "--generate"], "--weight-patch");
    assert!(!dir.exists());
}

/// Runs with an open pipe nobody writes to as standard input: a read of it never returns.
fn status_without_input(args: &[&str]) -> std::process::ExitStatus {
    let mut child = command(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let held = child.stdin.take();
    let start = std::time::Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if start.elapsed() > std::time::Duration::from_secs(60) {
            child.kill().unwrap();
            child.wait().unwrap();
            panic!("{args:?} waited for standard input");
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    };
    drop(held);
    status
}

#[test]
fn help_does_not_wait_for_standard_input() {
    for args in [
        &["--generate", "--prompt-file", "/dev/stdin", "--help"][..],
        &["--vision-suite", "/dev/stdin", "--help"],
        &["--vision-suite", "/dev/stdin", "--", "--help"],
        &["--vision-suite", "/dev/stdin", "--", "--chat", "-h"],
    ] {
        let status = status_without_input(args);
        assert!(status.success(), "{args:?}: {status:?}");
    }
    // handed-on options their parser refuses end the suite before it reads its file
    for args in [
        &["--vision-suite", "/dev/stdin", "--", "--max-new", "oops", "--help"][..],
        &["--vision-suite", "/dev/stdin", "--", "--max-new", "oops", "-h"],
        &["--vision-suite", "/dev/stdin", "--", "--invalid-test-argument"],
        &["--vision-suite", "/dev/stdin", "--", "--max-new"],
        &["--vision-suite", "/dev/stdin", "--", "--sampling", "oops"],
        &["--vision-suite", "/dev/stdin", "--", "--sampling", "oops", "--help"],
        &["--vision-suite", "/dev/stdin", "--", "--sampling", "0.7:x", "-h"],
        // and incompatible forwarded options fail before reading the suite
        &["--vision-suite", "/dev/stdin", "--", "--after-ids-file", "a", "--after-prompt-file", "b"],
        &["--vision-suite", "/dev/stdin", "--", "--h6", "a", "--q3-direct", "b"],
        &["--vision-suite", "/dev/stdin", "--", "--q4-save-readout", "out", "--q4-direct-plan", "token", "--prompt-ids", "17", "--prompt-ids-file", "second.ids"],
        &["--vision-suite", "/dev/stdin", "--", "--g4-direct-check", "--force-tokens-file", "a", "--score-rows", "b"],
        // and so does a second suite
        &["--vision-suite", "absent", "--vision-suite", "/dev/stdin"],
        &["--vision-suite", "/dev/stdin", "--vision-suite", "/dev/stdin", "--help"],
    ] {
        assert_eq!(status_without_input(args).code(), Some(2), "{args:?}");
    }
}

#[test]
fn help_among_the_options_a_suite_hands_on_is_help_and_their_values_are_not() {
    let dir = std::env::temp_dir().join(format!("gaudium-cli-suite-{}", std::process::id()));
    let path = dir.to_str().unwrap();
    for args in [
        &["--check-placement", path, "--vision-suite", "absent", "--", "--help"][..],
        &["--check-placement", path, "--vision-suite", "absent", "--", "-h"],
        &["--check-placement", path, "--vision-suite", "absent", "--out", path, "--", "--chat", "--max-new", "4", "--help"],
        &["--check-placement", path, "--vision-suite", "absent", "--", "--prompt", "--help", "--help"],
        // (help that is read before what the parser refuses, as in a line of --generate)
        &["--check-placement", path, "--vision-suite", "absent", "--", "--help", "--max-new", "oops"],
    ] {
        assert_usage(&output(args), args);
        assert!(!dir.exists(), "help created {path} for {args:?}");
    }
    // what their parser refuses is refused before anything is set up, with help behind it or not
    for (args, by) in [
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--max-new", "oops", "--help"][..], "--max-new"),
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--max-new", "oops", "-h"], "--max-new"),
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--max-new", "oops"], "--max-new"),
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--invalid-test-argument", "--help"], "unknown argument '--invalid-test-argument'"),
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--prompt"], "missing value for --prompt"),
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--sampling", "oops"], "invalid --sampling 'oops'"),
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--sampling", "oops", "--help"], "invalid --sampling 'oops'"),
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--sampling", "0.7:40:0.9:0:1:2", "-h"], "invalid --sampling coupled"),
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--dfusion-rank", "bad"], "invalid --dfusion-rank 'bad'"),
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--dfusion-rank", "4", "--dfusion-lr", "bad"], "invalid --dfusion-lr 'bad'"),
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--dfusion-file", "absent", "--dfusion-rank", "0"], "DFusion requires 1 <= rank"),
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--dfusion-rank", "4", "--dfusion-rank", "8"], "duplicate --dfusion-rank"),
        // (a value no run can hold, and a rule its own options decide)
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--dfusion-power", "0W"], "invalid --dfusion-power '0W'"),
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--dfusion-lr", "5"], "0 < learning rate <= 1"),
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--dfusion-rank", "65"], "DFusion requires 1 <= rank <= max-rank"),
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--dfusion-max-rank", "16", "--dfusion-rank", "48"], "DFusion requires 1 <= rank <= max-rank"),
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--dfusion-prompts", "same", "--dfusion-eval", "same"], "distinct training and evaluation files"),
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--after-ids-file", "a", "--after-prompt-file", "b"], "give --after-ids-file or --after-prompt-file, not both"),
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--h6", "a", "--q3-direct", "b"], "select only one Direct backend"),
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--build-cache", "--h6", "a"], "--build-cache has been retired"),
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--build-cache-chunks", "1"], "--build-cache-chunks has been retired"),
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--q4-save-prefill", "a", "--q4-resume-prefill", "b"], "restore prefill in a separate run"),
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--q4-save-readout", "out", "--q4-direct-plan", "token", "--prompt-ids", "17", "--prompt-ids-file", "second.ids"], "--q4-save-readout needs --q4-direct-plan token and one unforced greedy request"),
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--g4-direct-check", "--force-tokens-file", "a", "--score-rows", "b"], "--g4-direct-check runs one unforced greedy text prompt"),
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--spec", "bogus"], "unknown --spec method 'bogus'"),
        (&["--check-placement", path, "--vision-suite", "absent", "--", "--spec", "dflash2", "--tree", "4:1-2@2"], "--tree needs --spec mtp or --spec oracle"),
    ] {
        let result = output(args);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(2), "{args:?}: {stderr}");
        assert!(stderr.contains("VISION SUITE FAIL: after --: ") && stderr.contains(by), "{args:?}: {stderr}");
        assert!(result.stdout.is_empty() && !dir.exists(), "{args:?} printed or created {path}");
    }
    // the value of a handed-on option is no request: the suite starts, and its file is missing.
    // So it does with well-formed settings, and with an option that a row gives once more.
    for args in [
        &["--vision-suite", "absent", "--", "--prompt", "--help"][..],
        &["--vision-suite", "absent", "--", "--system", "-h"],
        &["--vision-suite", "absent", "--only", "--help"],
        &["--vision-suite", "absent", "--", "--sampling", "0.7:40:0.9", "--sampling", "0"],
        &["--vision-suite", "absent", "--", "--max-new", "48", "--max-new", "256"],
        // (a part of a line: a row of the suite may name the file, a higher ceiling for the
        // rank or the sensor of a power budget, and the line of each run is checked as a whole)
        &["--vision-suite", "absent", "--", "--dfusion-rank", "4"],
        &["--vision-suite", "absent", "--", "--dfusion-rank", "48"],
        &["--vision-suite", "absent", "--", "--dfusion-power", "30W", "--dfusion-energy", "20Wh"],
        &["--vision-suite", "absent", "--", "--dfusion-max-rank", "2"],
        &["--vision-suite", "absent", "--", "--dfusion-file", "absent", "--dfusion-rank", "4"],
        &["--vision-suite", "absent", "--", "--dfusion-file", "absent", "--dfusion-max-rank", "64", "--dfusion-rank", "48"],
        &["--vision-suite", "absent", "--", "--dfusion-file", "--help"],
        &["--vision-suite", "absent", "--", "--h6", "a"],
        &["--vision-suite", "absent", "--", "--tree", "4:1-2@2"],
    ] {
        let result = output(args);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(2), "{args:?}: {stderr}");
        assert!(stderr.contains("VISION SUITE FAIL") && !stderr.contains("after --"), "{args:?}: {stderr}");
        assert!(result.stdout.is_empty(), "{args:?} printed");
    }
}

#[test]
fn a_malformed_sampling_and_a_second_input_are_refused_before_anything_is_read() {
    let dir = std::env::temp_dir().join(format!("gaudium-cli-twice-{}", std::process::id()));
    let path = dir.to_str().unwrap();
    for (args, by) in [
        (&["--generate", "--sampling", "oops"][..], "GENERATE FAIL: invalid --sampling 'oops'"),
        (&["--generate", "--sampling", "oops", "--help"], "GENERATE FAIL: invalid --sampling 'oops'"),
        (&["--generate", "--sampling", "oops", "--prompt-file", "/dev/stdin"], "GENERATE FAIL: invalid --sampling 'oops'"),
        (&["--check-placement", path, "--generate", "--sampling", "0.7:x", "--invalid-test-argument"], "invalid --sampling '0.7:x'"),
        (&["--check-placement", path, "--vision-suite", ""], "VISION SUITE FAIL: --vision-suite <suite.json>"),
        (&["--check-placement", path, "--vision-suite", "", "--vision-suite", "absent"], "VISION SUITE FAIL: give --vision-suite once"),
        (&["--check-placement", path, "--vision-suite", "absent", "--vision-suite", "absent"], "VISION SUITE FAIL: give --vision-suite once"),
        (&["--check-placement", path, "--vision-suite", "absent", "--out", path, "--vision-suite", "absent", "--help"], "VISION SUITE FAIL: give --vision-suite once"),
        (&["--check-placement", path, "--make-cert", path, "--make-cert", path], "MAKE CERT FAIL: give --make-cert once"),
        // DFusion's options are checked before the global ones take effect, a whole line as a whole
        (&["--check-placement", path, "--generate", "--dfusion-rank", "bad"], "GENERATE FAIL: invalid --dfusion-rank 'bad'"),
        (&["--check-placement", path, "--generate", "--dfusion-rank", "4"], "GENERATE FAIL: DFusion options require --dfusion-file"),
        (&["--check-placement", path, "--generate", "--dfusion-file", "absent", "--dfusion-rank", "48"], "GENERATE FAIL: DFusion requires 1 <= rank <= max-rank"),
        (&["--check-placement", path, "--generate", "--dfusion-file", "absent", "--dfusion-power", "30W"], "budgets require --dfusion-sensor"),
        (&["--check-placement", path, "--serve", "--model", "m=absent", "--kernels", "absent", "--dfusion-rank", "bad"], "invalid --dfusion-rank 'bad'"),
        (&["--check-placement", path, "--serve", "--model", "m=absent", "--kernels", "absent", "--dfusion-rank", "4"], "DFusion options require --dfusion-file"),
        (&["--check-placement", path, "--serve", "--dfusion-file", "absent", "--dfusion-max-rank", "16", "--dfusion-rank", "48"], "DFusion requires 1 <= rank <= max-rank"),
        (&["--check-placement", path, "--serve", "--dfusion-file", "absent", "--dfusion-energy", "20Wh"], "budgets require --dfusion-sensor"),
        (&["--check-placement", path, "--serve", "--model", "m=absent", "--mock-engine", "--dfusion-file", "head"], "DFusion needs a live generation engine"),
        (&["--check-placement", path, "--serve", "--build-cache", "--dfusion-file", "head"], "--build-cache has been retired"),
        (&["--check-placement", path, "serve", "--model=m=absent", "--build-cache", "--dfusion-file=head"], "--build-cache has been retired"),
        (&["--check-placement", path, "--serve", "--mock-speed", "1"], "--mock-speed needs --mock-engine"),
        // every --stop-limit is checked, also behind the one that holds
        (&["--check-placement", path, "--serve", "--stop-limit", "320", "--stop-limit", "oops"], "--stop-limit expects"),
    ] {
        let result = output(args);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(!result.status.success() && stderr.contains(by), "{args:?}: {:?} {stderr}", result.status);
        assert!(result.stdout.is_empty() && !dir.exists(), "{args:?} printed or created {path}");
    }
    // well-formed settings are read as before
    assert_refused(&["--generate", "--sampling", "0.7:40:0.9:0.05:7:1:0", "--invalid-test-argument"], "unknown argument");
    assert_refused(&["--serve", "--stop-limit", "320", "--stop-limit", "5", "--invalid-test-argument"], "unknown --serve flag");
    // and a whole line of DFusion's options that is in order passes DFusion validation:
    // without retired front flags it reaches what the run lacks next; with retired
    // `--check-placement` it hits retirement without creating any directory.
    let whole = ["--dfusion-file", "absent", "--dfusion-max-rank", "64", "--dfusion-rank", "48", "--dfusion-sensor", "mW:absent", "--dfusion-power", "30W"];
    for (mode, rest, by) in [
        ("--generate", &["--prompt-file", "absent"][..], "GENERATE FAIL: read --prompt-file absent"),
        ("--serve", &[], "missing --kernels"),
    ] {
        let args = [&[mode][..], &whole[..], rest].concat();
        let result = output(&args);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(!result.status.success() && stderr.contains(by), "{args:?}: {:?} {stderr}", result.status);
        assert!(!stderr.contains("DFusion"), "{args:?}: {stderr}");

        let retired_args = [&["--check-placement", path, mode][..], &whole[..], rest].concat();
        let retired = output(&retired_args);
        let retired_err = String::from_utf8_lossy(&retired.stderr);
        assert_eq!(retired.status.code(), Some(2), "{retired_args:?}: {retired_err}");
        assert!(retired_err.contains("--check-placement has been retired") && !dir.exists(), "{retired_args:?}: {retired_err}");
    }
}

#[test]
fn the_direct_guard_reads_options_and_never_their_values() {
    let dir = std::env::temp_dir().join(format!("gaudium-cli-direct-{}", std::process::id()));
    let path = dir.to_str().unwrap();
    // a Direct engine under a global option that is not its own is refused before that option
    // takes effect, whatever the values of the other options spell
    for args in [
        &["--flight-recorder", path, "--serve", "--q3-direct", "absent", "--model", "local=absent", "--api-key", "--q3-direct-model"][..],
        &["--flight-recorder", path, "--serve", "--q3-direct", "absent", "--host", "--q4-direct-model"],
        &["--flight-recorder", path, "--serve", "--q3-direct", "absent", "--model", "local=absent"],
        &["--flight-recorder", path, "--generate", "--q3-direct", "absent", "--system", "--q3-direct-model"],
        &["--flight-recorder", path, "--embed", "--q3-direct", "absent", "--prompt", "hello"],
        &["--flight-recorder", path, "--model", "absent", "--embed", "--q3-direct", "absent"],
        // (an embedding takes no global option at all)
        &["--flight-recorder", path, "--embed", "--prompt", "--q3-direct"],
    ] {
        let result = output(args);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(2), "{args:?}: {stderr}");
        assert!(stderr.starts_with("FAIL: Direct") && stderr.contains("without global runtime options"), "{args:?}: {stderr}");
        assert!(!dir.exists(), "{args:?} created {path}");
    }
    // Retired `--check-placement` is refused without ever creating its directory, even when an
    // option's value spells a Direct flag.
    for args in [
        &["--check-placement", path, "--embed", "--prompt", "--q3-direct"][..],
        &["--check-placement", path, "--generate", "--system", "--q4-direct", "--prompt-file", "absent"],
        &["--check-placement", path, "run", "--model=absent", "--kernels=absent", "--system=--q4-direct", "--prompt-file=absent"],
    ] {
        let result = output(args);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(!result.status.success(), "{args:?}: {stderr}");
        assert!(!dir.exists(), "{args:?} must not create {path}");
    }
}

#[test]
fn a_missing_mode_does_not_run_the_self_check() {
    for args in [
        vec!["--model", "--serve"],
        vec!["--nonexistent-command"],
        vec!["--no-comm-layer"],
        vec!["--check-placement", "--serve"],
    ] {
        let result = output(&args);
        assert_eq!(result.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&result.stderr).contains("unknown or incomplete command"));
    }
}

#[test]
fn help_does_not_create_files_or_install_global_options() {
    let dir = std::env::temp_dir().join(format!("gaudium-cli-help-{}", std::process::id()));
    let path = dir.to_str().unwrap();
    assert!(!dir.exists());
    for args in [
        &["--generate", "--score-rows", path, "--help"][..],
        &["--check-placement", path, "--serve", "--help"],
        &[
            "--check-placement",
            path,
            "--serve",
            "--model",
            "m=absent",
            "--help",
        ],
        &[
            "--check-placement",
            path,
            "--generate",
            "--prompt",
            "--serve",
            "-h",
        ],
        &[
            "--check-placement",
            path,
            "--cache-dir",
            path,
            "--trim-cache",
            "--help",
        ],
        &["--check-placement", path, "--inspect-model", "absent", "--help"],
        &["--check-placement", path, "--probe-copy", "1", "--help"],
        &["--check-placement", path, "--host", "localhost", "--serve", "--help"],
        &["--check-placement", path, "--chat", "--generate", "--help"],
        &["--check-placement", path, "--make-cert", path, "--help"],
        &["--check-placement", path, "--vision-suite", "absent", "--out", path, "--help"],
        &["--serve", "--files-dir", path, "--batch-dir", path, "--ui-dir", "--build-cache", "--help"],
        &["--flight-recorder", path, "--serve", "--help"],
        &["--mme-firmware", "missing", "--make-cert", path, "--help"],
        &["--check-placement", path, "--q3-direct", "absent", "--help"],
        &["--check-placement", path, "--q3-direct", "absent", "--build-cache", "--help"],
    ] {
        assert_usage(&output(args), args);
        assert!(!dir.exists(), "help created {path} for {args:?}");
    }
    // a name that takes a value does not take the request for help as that value
    std::fs::create_dir(&dir).unwrap();
    for args in [&["--make-cert", "--help"][..], &["--make-cert", "-h"], &["--vision-suite", "--help"]] {
        let result = command(args).current_dir(&dir).output().unwrap();
        assert_usage(&result, args);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0, "{args:?}");
    }
    std::fs::remove_dir(&dir).unwrap();
}

#[test]
fn cache_maintenance_is_retired_even_with_options_before_the_command() {
    let dir = std::env::temp_dir().join(format!("gaudium-cli-trim-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let result = output(&[
        "--cache-dir",
        dir.to_str().unwrap(),
        "--trim-cache",
        "--cache-max-gb",
        "1",
    ]);
    std::fs::remove_dir(&dir).unwrap();
    assert_eq!(result.status.code(), Some(2), "{result:?}");
    assert!(
        String::from_utf8_lossy(&result.stderr).contains("--trim-cache has been retired"),
        "{result:?}"
    );
}

#[test]
fn task_help_is_focused_and_keeps_the_operator_reference_discoverable() {
    let top = output(&["--help"]);
    assert_usage(&top, &["--help"]);
    let overview = String::from_utf8(top.stdout).unwrap();
    assert!(overview.contains("--help-all") && !overview.contains("--flight-recorder"));
    for (task, legacy, own, unrelated) in [
        ("run", "--generate", "--temperature", "--port"),
        ("serve", "--serve", "--model-ctx", "--sampling"),
        ("embed", "--embed", "--pooling", "--port"),
        ("inspect", "--inspect-model", "GGUF", "--precision"),
    ] {
        let args = [task, "--help"];
        let page = output(&args);
        assert_usage(&page, &args);
        assert_eq!(page.stdout, output(&[legacy, "--help"]).stdout);
        for front in [
            &["--mind-reader"][..],
            &["--mind-reader", "auto"],
            &["--mind-reader", "./serve"],
            &["--mind-reader", "first=run"],
        ] {
            let with_front = [front, &args].concat();
            let help = output(&with_front);
            assert_usage(&help, &with_front);
            assert_eq!(page.stdout, help.stdout, "{with_front:?}");
        }
        let text = String::from_utf8(page.stdout).unwrap();
        assert!(text.starts_with(&format!("Usage: gaudium {task}")));
        assert!(text.contains(own) && !text.contains(unrelated), "{text}");
    }
    assert_eq!(output(&["--mind-reader", "-h"]).stdout, overview.as_bytes());
    assert_refused(&["--mind-reader", "serve", "--invalid-test-argument"], "unknown --serve flag");
    let full = output(&["--help-all"]);
    assert_usage(&full, &["--help-all"]);
    let full = String::from_utf8(full.stdout).unwrap();
    assert!(full.contains("--make-cert") && full.contains("--flight-recorder"));
}

#[test]
fn explicit_tasks_refuse_malformed_options_before_model_access() {
    for (args, error) in [
        (
            &["run", "--max-new", "--chat"][..],
            "missing value for --max-new",
        ),
        (&["run", "--prompt"], "missing value for --prompt"),
        (&["run", "--model=x", "--model", "y"], "duplicate --model"),
        (&["run", "-v", "--verbose"], "duplicate --verbose"),
        (&["run", "--chat=yes"], "--chat does not take a value"),
        (
            &["run", "--prompt", "--serve", "--unknown"],
            "unknown argument '--unknown'",
        ),
        (
            &["run", "--system", "--help", "--unknown"],
            "unknown argument '--unknown'",
        ),
        (
            &["run", "--sampling=0.7:x", "--help"],
            "invalid --sampling '0.7:x'",
        ),
        (
            &["serve", "--model", "a=x", "--model", "a=y"],
            "duplicate --model for alias 'a'",
        ),
        (
            &["serve", "--model", "a="],
            "--model expects <dir> or <id>=<dir>",
        ),
        (
            &["serve", "--model-ctx", "a=4096", "--model-ctx=a=8192"],
            "duplicate --model-ctx for alias 'a'",
        ),
        (
            &["serve", "--model", "a=x", "--model-ctx", "b=4096"],
            "unknown model alias 'b'",
        ),
        (
            &["serve", "--parallel", "1", "--parallel", "2"],
            "duplicate --parallel",
        ),
        (
            &["embed", "--pooling", "mean", "--pooling", "last"],
            "duplicate --pooling",
        ),
        (&["run", "--h6=a", "--h6", "b"], "duplicate --h6"),
        (&["run", "--h6="], "--h6 requires an H6 file"),
        (&["run", "--h6", "--chat"], "missing value for --h6"),
        (&["run", "--h6=--chat"], "missing --model"),
        (&["embed", "--q3-direct=a", "--q3-direct=b"], "duplicate --q3-direct"),
        (
            &["serve", "--q3-direct-model", "a", "--q3-direct-model=a"],
            "duplicate --q3-direct-model for alias 'a'",
        ),
        (
            &["serve", "--model", "a=x", "--q3-direct-model=b"],
            "unknown model alias 'b'",
        ),
        (&["inspect"], "inspect requires one checkpoint path"),
        (
            &["inspect", "x", "y"],
            "inspect requires one checkpoint path",
        ),
    ] {
        assert_refused(args, error);
    }
    assert_refused(
        &[
            "--no-comm-layer",
            "--generate",
            "--prompt-file",
            "--q4-direct",
        ],
        "read --prompt-file",
    );
}

#[test]
fn task_preflight_refuses_invalid_settings_before_global_setup() {
    let recorder =
        std::env::temp_dir().join(format!("gaudium-cli-preflight-{}", std::process::id()));
    assert!(!recorder.exists());
    let model = "--model=absent";
    let kernels = "--kernels=absent";
    for (args, error) in [
        (&["embed", model][..], "provide at least one --prompt"),
        (&["embed", "--prompt=text"], "missing --model"),
        (&["embed", model, "--prompt=text"], "missing --kernels"),
        (
            &["embed", model, "--mock-engine", "--prompt=text", "--precision=fp8"],
            "FP8 embedding weights require a Direct load",
        ),
        (
            &["embed", model, "--mock-engine", "--h6=absent", "--prompt=text"],
            "Direct embeddings have no mock engine",
        ),
        (
            &["embed", model, kernels, "--prompt=text"],
            "no config.json or params.json in absent",
        ),
        (
            &["serve", model, kernels],
            "no config.json or params.json in absent",
        ),
        (
            &["run", model, kernels, "--prompt-file=absent"],
            "no config.json or params.json in absent",
        ),
        (
            &["run", model, kernels, "--system=--q4-direct"],
            "no config.json or params.json in absent",
        ),
        (&["serve", model], "missing --kernels"),
        (
            &["serve", model, kernels, "--mock-speed=20"],
            "--mock-speed needs --mock-engine",
        ),
        (
            &["serve", model, "--mock-engine", "--dfusion-file=head"],
            "DFusion needs a live generation engine",
        ),
        (
            &["serve", model, kernels, "--build-cache", "--dfusion-file=head"],
            "--build-cache has been retired",
        ),
        (
            &["serve", model, kernels, "--batch-max-requests=3"],
            "need --batch-dir",
        ),
        (
            &["serve", model, kernels, "--card-telemetry-device=0"],
            "--card-telemetry-device needs --card-telemetry",
        ),
        (
            &["serve", model, kernels, "--dfusion-rank=4"],
            "DFusion options require --dfusion-file",
        ),
        (
            &[
                "serve",
                model,
                kernels,
                "--stop-limit=320",
                "--stop-limit=5",
            ],
            "duplicate --stop-limit",
        ),
        (
            &["run", model, kernels, "--score-rows=absent"],
            "--score-rows needs --force-tokens-file",
        ),
        (
            &[
                "run",
                model,
                kernels,
                "--dfusion-file=absent",
                "--dfusion-rank=no",
            ],
            "invalid --dfusion-rank 'no'",
        ),
        (
            &[
                "run",
                model,
                kernels,
                "--after-prompt-file=absent",
                "--after-ids-file=absent",
            ],
            "give --after-ids-file or --after-prompt-file",
        ),
        (
            &["run", model, kernels, "--build-cache-chunks=1"],
            "--build-cache-chunks has been retired",
        ),
        (
            &["run", model, kernels, "--g4-direct=absent"],
            "Direct requires --generate first or --serve first without global runtime options",
        ),
        (
            &["run", model, kernels, "--ik2-direct=absent"],
            "Direct requires --generate first or --serve first without global runtime options",
        ),
        (
            &[
                "run",
                model,
                kernels,
                "--prompt-ids-file=absent",
                "--prompt-ids=42",
            ],
            "Put --prompt-ids first to keep both requests",
        ),
        (
            &["inspect", "absent", "extra"],
            "inspect requires one checkpoint path",
        ),
    ] {
        let args = [
            &["--flight-recorder", recorder.to_str().unwrap()][..],
            args,
        ]
        .concat();
        assert_refused(&args, error);
        assert!(!recorder.exists(), "{args:?} applied global setup");
    }
}

#[test]
fn unsupported_request_combinations_are_refused_before_global_setup() {
    let work = Checkpoint::empty("unsupported-combos");
    let placement = work.0.join("placement");
    let readout = work.0.join("readout.bin");
    let scores = work.0.join("scores.bin");
    let placement_s = placement.to_str().unwrap();
    let readout_s = readout.to_str().unwrap();
    let scores_s = scores.to_str().unwrap();
    let common = ["--model", "absent", "--kernels", "absent"];

    for mode in ["run", "--generate"] {
        for (extra, expected) in [
            (
                &["--q4-save-readout", readout_s, "--q4-direct-plan", "token", "--prompt-ids", "17", "--prompt-ids-file", "second.ids"][..],
                "--q4-save-readout needs --q4-direct-plan token and one unforced greedy request",
            ),
            (
                &["--q4-direct", "absent", "--q4-save-readout", readout_s, "--q4-direct-plan", "token", "--prompt-ids", "17", "--prompt-ids-file", "second.ids"],
                "--q4-save-readout needs --q4-direct-plan token and one unforced greedy request",
            ),
            (
                &["--q4-save-readout", readout_s, "--q4-direct-plan", "token", "--prompt-ids-file", "first.ids", "--prompt-ids-file", "second.ids"],
                "--q4-save-readout needs --q4-direct-plan token and one unforced greedy request",
            ),
            (
                &["--q4-save-readout", readout_s, "--q4-direct-plan", "token", "--prompt-ids", "17", "--repeat", "2"],
                "--q4-save-readout needs --q4-direct-plan token and one unforced greedy request",
            ),
            (
                &["--q4-save-readout", readout_s, "--q4-direct-plan", "token", "--prompt-ids", "17", "--after-ids-file", "second.ids"],
                "--q4-save-readout needs --q4-direct-plan token and one unforced greedy request",
            ),
            (
                &["--g4-direct-check", "--force-tokens-file", "absent", "--score-rows", scores_s],
                "--g4-direct-check runs one unforced greedy text prompt",
            ),
            (
                &["--g4-direct", "absent", "--g4-direct-check", "--force-tokens-file", "absent", "--score-rows", scores_s],
                "--g4-direct-check runs one unforced greedy text prompt",
            ),
            (
                &["--g4-direct-check", "--force-tokens-file", "absent"],
                "--g4-direct-check runs one unforced greedy text prompt",
            ),
            (
                &["--g4-direct-check", "--prompt-ids", "17", "--prompt-ids-file", "second.ids"],
                "--g4-direct-check runs one prompt",
            ),
            (
                &["--after-ids-file", "a", "--after-prompt-file", "b"],
                "give --after-ids-file or --after-prompt-file, not both",
            ),
            (
                &["--score-rows", scores_s],
                "--score-rows needs --force-tokens-file",
            ),
            (
                &["--build-cache-chunks", "1"],
                "--build-cache-chunks has been retired",
            ),
            (
                &["--h6", "a", "--q3-direct", "b"],
                "select only one Direct backend",
            ),
            (
                &["--build-cache", "--h6", "a"],
                "--build-cache has been retired",
            ),
        ] {
            let args = [&["--check-placement", placement_s, mode][..], &common[..], extra].concat();
            assert_refused(&args, expected);
            assert!(!placement.exists(), "{args:?} applied global setup");
            assert!(!readout.exists() && !scores.exists(), "{args:?} created output file");
        }
    }
}

#[test]
fn inline_prompt_ids_can_be_followed_by_a_file_request() {
    let model = Checkpoint::qwen3("inline-ids");
    assert_refused(
        &[
            "run",
            "--model",
            model.path(),
            "--kernels=absent",
            "--h6=absent",
            "--prompt-ids=42",
            "--prompt-ids-file=absent",
        ],
        "read --prompt-ids-file absent",
    );
}

#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn task_run_reaches_the_existing_direct_plan_validator() {
    let model = Checkpoint::empty("direct-plan");
    model.write("config.json", include_bytes!("data/qwen4-moe.json"));
    for selector in ["--q4-direct=absent", "--h6=absent"] {
        let args = [
            "run",
            "--model",
            model.path(),
            "--kernels=absent",
            selector,
            "--q4-direct-plan=token",
        ];
        assert_refused(
            &args,
            "--q4-direct-plan token needs --q4-direct-g2r1 reports",
        );
        let args = [
            &args[..],
            &["--q4-direct-g2r1=reports", "--prompt-file=absent"],
        ]
        .concat();
        assert_refused(&args, "read --prompt-file absent");
    }
}

#[test]
fn recipe_build_spellings_are_retired_before_reading_inputs() {
    let model = Checkpoint::qwen3("recipe-build");
    for request in [
        &["--build-cache", "--prompt-file", "absent"][..],
        &[
            "run",
            "--model",
            model.path(),
            "--kernels=absent",
            "--build-cache",
            "--prompt-file=absent",
        ],
    ] {
        assert_refused(request, "--build-cache has been retired");
    }
}

/// A missing checkpoint ends every spelling of a generation with no score file, and the task
/// before a global option takes effect.
#[test]
fn a_missing_checkpoint_publishes_no_score_file() {
    let work = Checkpoint::empty("missing-model");
    work.write("forced.txt", b"7\n");
    let (forced, scores) = (work.0.join("forced.txt"), work.0.join("rows.bin"));
    let recorder = work.0.join("flight.bin");
    let placement = work.0.join("placement");
    let absent = work.0.join("absent");
    let common = [
        "--model",
        absent.to_str().unwrap(),
        "--kernels",
        "absent",
        "--prompt",
        "text",
        "--force-tokens-file",
        forced.to_str().unwrap(),
        "--score-rows",
        scores.to_str().unwrap(),
    ];
    for mode in ["run", "--generate"] {
        let args = [&[mode][..], &common].concat();
        assert_refused(&args, "no config.json or params.json in");
        assert!(!scores.exists(), "{mode}");
    }
    let run_with_front = [&["--flight-recorder", recorder.to_str().unwrap(), "run"][..], &common].concat();
    assert_refused(&run_with_front, "no config.json or params.json in");
    assert!(!scores.exists() && !recorder.exists());
    // Retired `--check-placement` must never create a directory on either spelling.
    for (mode, expected) in [
        ("run", "no config.json or params.json in"),
        ("--generate", "--check-placement has been retired"),
    ] {
        let args = [&["--check-placement", placement.to_str().unwrap(), mode][..], &common].concat();
        assert_refused(&args, expected);
        assert!(!scores.exists() && !placement.exists(), "{mode}");
    }
}

/// The checkpoint selects the engine in a task as in its older spelling, from `--h6` or the
/// environment, and an engine named by hand ends the same.
#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn tasks_select_the_direct_engine_of_the_checkpoint() {
    let model = Checkpoint::qwen3("automatic");
    let named = format!("a={}", model.path());
    for (task, legacy, own, by) in [
        ("run", "--generate", &["--model", model.path(), "--prompt", "text", "--kv-scales", "absent"][..], "reads no K/V scale table"),
        ("serve", "--serve", &["--model", &named], "needs an H6 file"),
    ] {
        let run = |mode: &str, more: &[&str], h6: Option<&str>| {
            let mut cmd = command(&[&[mode], own, &["--kernels", "absent"], more].concat());
            if let Some(h6) = h6 {
                cmd.env("GAUDIUM_H6", h6);
            }
            let result = cmd.output().unwrap();
            assert!(!result.status.success(), "{mode}");
            String::from_utf8(result.stderr).unwrap()
        };
        let want = run(legacy, &["--h6", "absent"], None);
        assert!(want.contains(by), "{want}");
        assert_eq!(run(task, &["--h6=absent"], None), want);
        assert_eq!(run(task, &[], Some("absent")), want);
        let by_hand: &[&str] = if task == "serve" { &["--q3-direct=absent", "--q3-direct-model=a"] } else { &["--q3-direct=absent"] };
        assert_eq!(run(task, by_hand, None), want);
        assert!(run(task, &[], None).contains("Direct needs an H6 file"), "{task}");
    }
    // a tap needs the profile of the engine the checkpoint selects, also after an option whose
    // value is left out before the task
    for front in [&["--mind-reader"][..], &["--context-radar"]] {
        let args = [front, &["run", "--model", model.path(), "--kernels=absent", "--h6=absent", "--direct-nic=/absent"]].concat();
        assert_refused(&args[..args.len() - 1], "Direct NIC taps require --direct-nic");
        assert_refused(&[&args[..], &["--kv-scales=absent"]].concat(), "reads no K/V scale table");
    }
    assert_refused(
        &["run", "--model", model.path(), "--kernels=absent", "--h6=absent", "--g4-direct-check"],
        "--g4-direct-check requires --g4-direct",
    );
}

struct Checkpoint(PathBuf);

impl Checkpoint {
    fn empty(label: &str) -> Self {
        let root = std::env::temp_dir().join(format!("gaudium-cli-{label}-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        Self(root)
    }

    fn qwen3(label: &str) -> Self {
        let checkpoint = Self::empty(label);
        checkpoint.write(
            "config.json",
            br#"{
            "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
            "hidden_size": 1024, "intermediate_size": 2048, "vocab_size": 512,
            "num_hidden_layers": 2, "num_attention_heads": 8, "num_key_value_heads": 2,
            "head_dim": 128, "max_position_embeddings": 32768
        }"#,
        );
        checkpoint.write(
            "tokenizer.json",
            gaudium::tokenizer::test_tokenizer_json(&[]).as_bytes(),
        );
        let header = br#"{"fixture":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut weights = (header.len() as u64).to_le_bytes().to_vec();
        weights.extend(header);
        weights.extend([0; 4]);
        checkpoint.write("model.safetensors", &weights);
        checkpoint
    }

    fn write(&self, name: &str, value: &[u8]) {
        std::fs::write(self.0.join(name), value).unwrap();
    }

    fn path(&self) -> &str {
        self.0.to_str().unwrap()
    }
}

impl Drop for Checkpoint {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn run_uses_the_generation_tokenizer_and_keeps_the_family_assertion() {
    let model = Checkpoint::qwen3("run");
    let args = [
        "--model",
        model.path(),
        "--kernels",
        "absent",
        "--prompt",
        "two words",
        "--dump-prompt-ids",
        "--q3-direct",
        "absent",
        "--kv-scales",
        "absent",
    ];
    for mode in ["run", "--generate"] {
        let result = output(&[&[mode], args.as_slice()].concat());
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(
            stderr.contains("PROMPT_IDS: [116, 119, 111, 32, 119, 111, 114, 100, 115]"),
            "{stderr}"
        );
        assert!(stderr.contains("reads no K/V scale table"), "{stderr}");
    }
    assert_refused(
        &[
            "run",
            "--model",
            model.path(),
            "--kernels",
            "absent",
            "--q4-direct",
            "absent",
        ],
        "conflicts with the checkpoint",
    );
}

#[test]
fn inspect_and_embed_use_the_existing_checkpoint_routes() {
    let model = Checkpoint::qwen3("checkpoint with spaces");
    let modern = output(&["inspect", model.path()]);
    assert!(modern.status.success(), "{modern:?}");
    assert!(String::from_utf8_lossy(&modern.stdout).contains("tensors=1"));
    assert_eq!(
        modern.stdout,
        output(&["--inspect-model", model.path()]).stdout
    );

    let modern = output(&[
        "embed",
        "--model",
        model.path(),
        "--mock-engine",
        "--prompt",
        "two words",
        "--prompt",
        "--serve",
    ]);
    let legacy = output(&[
        "--embed",
        "two words",
        "--model",
        model.path(),
        "--mock-engine",
        "--prompt",
        "--serve",
    ]);
    assert!(
        modern.status.success() && legacy.status.success(),
        "{modern:?}\n{legacy:?}"
    );
    assert_eq!(modern.stdout, legacy.stdout);
    let json = String::from_utf8(modern.stdout).unwrap();
    assert!(
        json.contains("\"index\":1") && json.contains("\"prompt_tokens\":16"),
        "{json}"
    );
}

struct MockServer(Child);

impl Drop for MockServer {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn serve_registers_two_aliases_and_applies_each_context_override() {
    let model = Checkpoint::qwen3("serve");
    let a = format!("a={}", model.path());
    let b = format!("b={}", model.path());
    let cmd = command(&[
        "serve",
        "--model",
        &a,
        "--model",
        &b,
        "--model-ctx",
        "a=4096",
        "--model-ctx=b=8192",
        "--parallel",
        "1",
        "--parallel",
        "b=1",
    ]);
    assert_mock_models(&model, cmd, &[("a", 4096), ("b", 8192)]);
}

#[test]
fn serve_accepts_registry_only_models_and_validates_their_options() {
    let model = Checkpoint::qwen3("saved-alias");
    let registry = model.0.join("registry");
    std::fs::create_dir(&registry).unwrap();
    model.write("registry/roots", model.0.parent().unwrap().to_str().unwrap().as_bytes());
    let record = format!(r#"{{"id":"saved","path":"{}","draft":"","context":4096}}"#, model.path());
    model.write("registry/active", record.as_bytes());
    for mode in ["serve", "--serve"] {
        let mut cmd = command(&[mode, "--model-ctx", "saved=8192"]);
        cmd.env("GAUDIUM_MODEL_REGISTRY", &registry);
        assert_mock_models(&model, cmd, &[("saved", 8192)]);
    }
    // The formats saved for a model that is no longer registered fail no start: only the
    // command line's names are checked.
    let stale = r#"{"id":"gone","formats":{"weights":"bf16","keys":"bf16","values":"bf16","drafter":"none"}}"#;
    model.write("registry/active", format!("{record}\n{stale}\n").as_bytes());
    let mut cmd = command(&["serve", "--model-ctx", "saved=8192"]);
    cmd.env("GAUDIUM_MODEL_REGISTRY", &registry);
    assert_mock_models(&model, cmd, &[("saved", 8192)]);
    // An unregistered name must fail after restore, before the listener binds, also one that
    // only a stale record knows.
    let reservation = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = reservation.local_addr().unwrap().port().to_string();
    for name in ["typo", "gone"] {
        let result = command(&["serve", "--mock-engine", "--model-ctx", &format!("{name}=4096")])
            .env("GAUDIUM_MODEL_REGISTRY", &registry)
            .args(["--host", "127.0.0.1", "--port", &port])
            .output()
            .unwrap();
        let error = String::from_utf8_lossy(&result.stderr);
        assert!(!result.status.success() && error.contains(&format!("unknown model alias '{name}'")), "{error}");
    }
}

fn assert_mock_models(model: &Checkpoint, mut cmd: Command, expected: &[(&str, u64)]) {
    let reservation = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = reservation.local_addr().unwrap();
    drop(reservation);
    let port = addr.port().to_string();
    let mut server = MockServer(
        cmd.args(["--host", "127.0.0.1", "--port", &port, "--mock-engine", "--lazy"])
        .current_dir(&model.0)
        .env_remove("GAUDIUM_API_KEY")
        .env_remove("GAUDIUM_QUEUE_CONFIG")
        .env_remove("GAUDI_LIVE_DIR")
        .stdout(Stdio::null())
        .spawn()
        .unwrap(),
    );
    let start = Instant::now();
    let mut stream = loop {
        if let Ok(stream) = TcpStream::connect(addr) {
            break stream;
        }
        assert!(server.0.try_wait().unwrap().is_none(), "mock server exited");
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "mock server did not listen"
        );
        std::thread::sleep(Duration::from_millis(20));
    };
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    stream
        .write_all(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    let (headers, body) = response.split_once("\r\n\r\n").unwrap();
    assert!(headers.starts_with("HTTP/1.1 200 "), "{response}");
    let parsed = gaudium::json::parse_json(body).unwrap();
    let models = parsed.get("data").and_then(|v| v.as_array()).unwrap();
    assert_eq!(models.len(), expected.len());
    for (entry, &(id, ctx)) in models.iter().zip(expected) {
        assert_eq!(entry.get("id").and_then(|v| v.as_str()), Some(id));
        assert_eq!(
            entry.get("context_length").and_then(|v| v.as_u64()),
            Some(ctx)
        );
    }
}

#[test]
fn vision_suite_refuses_incomplete_assembled_rows_before_creating_out_dir() {
    let suite = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vision_suite/suite.json");
    let work = Checkpoint::empty("vision-incomplete-rows");
    let out = work.0.join("out");
    let out_s = out.to_str().unwrap();
    let suite_s = suite.to_str().unwrap();

    for (only, forwarded, expected) in [
        ("qwen4-35b-a3b-bf16/k0", &["--score-rows", "rows.bin"][..], "--score-rows needs --force-tokens-file"),
        ("qwen4-35b-a3b-bf16/k0", &["--dfusion-rank", "4"][..], "DFusion options require --dfusion-file"),
        ("qwen4-35b-a3b-bf16/k0", &["--tree", "4:1-2@2"][..], "need --spec <method>"),
        ("qwen3.8-27b-bf16/k0", &["--draft-vocab", "8192"][..], "need --spec <method>"),
        ("qwen3.8-27b-bf16/k0", &["--draft-vocab", "0"][..], "need --spec <method>"),
        ("qwen3.8-27b-bf16/k0", &["--spec", "dfusion"][..], "--spec dfusion requires --dfusion-file and no --draft-model"),
        ("qwen3.8-27b-bf16/k0", &["--spec", "dspine"][..], "--spec dspine needs --draft-model"),
        ("qwen3.8-27b-bf16/k0", &["--spec", "dflash2"][..], "--spec dflash2 needs --draft-model"),
    ] {
        let mut args = vec![
            "--vision-suite",
            suite_s,
            "--models",
            "/models",
            "--kernels",
            "/k",
            "--h6",
            "/h6/coeffs.bin",
            "--only",
            only,
            "--out",
            out_s,
            "--",
        ];
        args.extend_from_slice(forwarded);
        let result = output(&args);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(2), "{args:?}: {stderr}");
        assert!(stderr.contains("VISION SUITE FAIL") && stderr.contains(expected), "{args:?}: {stderr}");
        assert!(!out.exists(), "{args:?} created --out before rejecting incomplete row");
    }
}

#[test]
fn documented_dfusion_invocations_without_explicit_spec_reach_model_open() {
    for extra in [
        &["--dfusion-file", "seed.dfusion", "--draft-model", "/draft"][..],
        &["--dfusion-file", "seed.dfusion", "--draft-k", "7"],
    ] {
        let mut args = vec![
            "--generate",
            "--model",
            "absent-dfusion-model",
            "--kernels",
            "absent-kernels",
            "--h6",
            "absent-h6",
        ];
        args.extend_from_slice(extra);
        let result = output(&args);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(!result.status.success(), "{args:?}: {stderr}");
        assert!(
            !stderr.contains("need --spec <method>"),
            "{args:?} was falsely rejected before DFusion spec inference: {stderr}"
        );
        assert!(
            stderr.contains("no config.json or params.json in absent-dfusion-model"),
            "{args:?} did not reach checkpoint open: {stderr}"
        );
    }
}
