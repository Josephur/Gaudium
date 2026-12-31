//! Tests of the command line: which word selects the command, and which options each takes.
//!
//! Only the command selects the mode. Prompt text is data, even when it
//! names another command. Stop at an unknown option before any model load.
//! A command is named where its own parser reads an option, so options may
//! stand before it. Help reads no input, writes no file and sets nothing up.
#[path = "support/bin_path.rs"]
mod bin_path;

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};

#[path = "support/server_addr.rs"]
mod server_addr;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

fn command(args: &[&str]) -> Command {
    let mut command = Command::new(bin_path::gaudium());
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
fn no_arguments_runs_the_core_self_check() {
    let result = output(&[]);
    assert!(result.status.success(), "{result:?}");
    assert!(String::from_utf8_lossy(&result.stdout).contains("Gaudium decision functions OK"), "{result:?}");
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
        &["--serve", "--help"],
        &["--serve", "--model", "absent", "--help"],
        &["--embed", "--help"],
        &["--inspect-model", "--help"],
        &["--inspect-model", "absent", "--help"],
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
    // and a whole line of DFusion's options that is in order passes: the run ends at what it
    // lacks next, a generation refuses the global option it does not take, and a retired one is
    // refused by its name
    let whole = ["--dfusion-file", "absent", "--dfusion-max-rank", "64", "--dfusion-rank", "48", "--dfusion-sensor", "mW:absent", "--dfusion-power", "30W"];
    // without `--kernels`, `--serve` fails preflight before global setup creates store state
    let no_kernels = [&["--prompt-store", path, "--serve"][..], &whole[..]].concat();
    assert_refused(&no_kernels, "missing --kernels");
    assert!(!dir.exists(), "{no_kernels:?} created {path}");
    let df_model = Checkpoint::qwen3("dfusion-whole");
    let df_alias = format!("a={}", df_model.path());
    let serve = ["--model", df_alias.as_str(), "--kernels", "absent", "--h6", "absent", "--q3-direct-model", "a"];
    let prompt = ["--prompt-file", "absent"];
    let (record, retired) = (["--flight-recorder", path], ["--check-placement", path]);
    let watched = ["--circuit-breaker-nudges", "1", "--circuit-breaker"];
    for (front, mode, rest, by) in [
        // (routed and standalone Direct servers refuse the retired `--flight-recorder` by name)
        (&record[..], "--serve", &serve[..], "--flight-recorder and its settings have been retired"),
        (&retired, "--serve", &serve, "--check-placement has been retired"),
        (&record, "--generate", &prompt, "--flight-recorder and its settings have been retired"),
        (&retired, "--generate", &prompt, "--check-placement has been retired"),
        // the first of them is named, with what the command has in its place
        (&watched, "--serve", &serve, "--circuit-breaker-nudges has been retired"),
        (&watched, "--generate", &prompt, "--circuit-breaker-nudges has been retired"),
        (&[], "--generate", &prompt, "GENERATE FAIL: read --prompt-file absent"),
    ] {
        let args = [front, &[mode], &whole[..], rest].concat();
        let result = output(&args);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(!result.status.success() && stderr.contains(by), "{args:?}: {:?} {stderr}", result.status);
        assert!(!stderr.contains("DFusion") && !dir.exists(), "{args:?}: {stderr}");
    }
}

#[test]
fn the_direct_guard_reads_options_and_never_their_values() {
    let dir = std::env::temp_dir().join(format!("gaudium-cli-direct-{}", std::process::id()));
    let path = dir.to_str().unwrap();
    // a Direct engine under a global option that is not its own is refused before that option
    // takes effect, whatever the values of the other options spell
    for (args, expected) in [
        (&["--flight-recorder", path, "--serve", "--q3-direct", "absent", "--model", "local=absent", "--api-key", "--q3-direct-model"][..], "--flight-recorder and its settings have been retired"),
        (&["--flight-recorder", path, "--serve", "--q3-direct", "absent", "--host", "--q4-direct-model"], "--flight-recorder and its settings have been retired"),
        (&["--flight-recorder", path, "--serve", "--q3-direct", "absent", "--model", "local=absent"], "--flight-recorder and its settings have been retired"),
        (&["--flight-recorder", path, "--generate", "--q3-direct", "absent", "--system", "--q3-direct-model"], "--flight-recorder and its settings have been retired"),
        (&["--flight-recorder", path, "--embed", "--q3-direct", "absent", "--prompt", "hello"], "--flight-recorder and its settings have been retired"),
        (&["--flight-recorder", path, "--model", "absent", "--embed", "--q3-direct", "absent"], "--flight-recorder and its settings have been retired"),
        // (every embedding and calibration is Direct, with a selector or without one)
        (&["--flight-recorder", path, "--embed", "--prompt", "--q3-direct"], "--flight-recorder and its settings have been retired"),
        (&["--prompt-store", path, "--embed", "--prompt", "hello"], "without global runtime options"),
        // every family is checked, and only wired engines take steering
        (&["--flight-recorder", path, "--generate", "--nemochonk-direct", "absent"], "--flight-recorder and its settings have been retired"),
        (&["--flight-recorder", path, "--serve", "--ik2-direct", "absent"], "--flight-recorder and its settings have been retired"),
        // no Direct load takes firmware of the graph runtime, whichever way its owner is found
        (&["--mme-firmware", "absent", "--flight-recorder", path, "--generate", "--h6", "absent"], "--mme-firmware has been retired"),
        (&["--mme-firmware", "absent", "--flight-recorder", path, "--ghost-drafts", "--serve"], "--mme-firmware has been retired"),
    ] {
        let result = output(args);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(2), "{args:?}: {stderr}");
        assert!(stderr.starts_with("FAIL: ") && stderr.contains(expected), "{args:?}: {stderr}");
        assert!(!dir.exists(), "{args:?} created {path}");
    }
    // Unwired Direct engines (NemoChonk) refuse `--steer` by name and reason before global setup.
    for args in [
        &["--prompt-store", path, "--steer", "absent", "--generate", "--nemochonk-direct", "absent"][..],
        &["--prompt-store", path, "--steer", "absent", "--serve", "--nemochonk-direct", "absent"],
    ] {
        let result = output(args);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(2), "{args:?}: {stderr}");
        assert!(stderr.contains("--steer is not supported on Direct NemoChonk") && stderr.contains("#369"), "{args:?}: {stderr}");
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

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn standalone_direct_accepts_load_threads_and_refuses_other_global_options() {
    let dir = std::env::temp_dir().join(format!("gaudium-cli-direct-threads-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let model = dir.join("missing-model");
    let placement = dir.join("placement");
    let generate = [
        "--generate", "--q3-direct", "unused-h6", "--model", model.to_str().unwrap(),
        "--kernels", "unused-kernels", "--prompt", "hi",
    ];

    let control = output(&generate);
    assert_eq!(control.status.code(), Some(1), "{control:?}");
    assert!(String::from_utf8_lossy(&control.stderr).contains("no config.json"), "{control:?}");

    let mut args = vec!["--load-threads", "4"];
    args.extend(generate);
    let with_threads = output(&args);
    assert_eq!(with_threads.status, control.status, "{with_threads:?}");
    assert_eq!(with_threads.stderr, control.stderr);

    args.splice(2..2, ["--flight-recorder", placement.to_str().unwrap()]);
    let refused = output(&args);
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert_eq!(refused.status.code(), Some(2), "{stderr}");
    assert!(stderr.contains("--flight-recorder and its settings have been retired"), "{stderr}");
    assert!(!placement.exists());

    std::fs::remove_dir(&dir).unwrap();
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn fp8_calibration_validates_options_before_global_setup() {
    let dir = std::env::temp_dir().join(format!("gaudium-cli-fp8-check-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let placement = dir.join("placement");
    let table = dir.join("table");
    let path = table.to_str().unwrap();
    let front = ["--load-threads", "4", "--check-placement", placement.to_str().unwrap()];
    let calibrate = ["--fp8-calibrate", "--model", "unused-model", "--kernels", "unused-kernels"];

    let mut args = front.to_vec();
    args.extend(calibrate);
    args.extend(["--check", path, "--out", path]);
    assert_refused(&args, "FP8 CALIBRATE FAIL: --check measures a table and writes none");
    assert!(!placement.exists() && !table.exists());

    args.extend(["--max-ctx", "invalid"]);
    assert_refused(&args, "FP8 CALIBRATE FAIL: invalid --max-ctx");
    assert!(!placement.exists() && !table.exists());

    args.truncate(args.len() - 2);
    args.push("--help");
    assert_usage(&output(&args), &args);
    assert!(!placement.exists() && !table.exists());

    let mut args = front.to_vec();
    args.extend(["--out", path]);
    args.extend(calibrate);
    args.extend(["--check", path]);
    assert_refused(&args, "FP8 CALIBRATE FAIL: --check measures a table and writes none");
    assert!(!placement.exists() && !table.exists());

    std::fs::remove_dir(&dir).unwrap();
}

#[test]
fn a_missing_mode_does_not_run_the_self_check() {
    for args in [
        vec!["--model", "--serve"],
        vec!["--nonexistent-command"],
        vec!["--no-comm-layer"],
    ] {
        let result = output(&args);
        assert_eq!(result.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&result.stderr).contains("unknown or incomplete command"));
    }
    // (a retired option without its value is named, and the command behind it does not run)
    let result = output(&["--check-placement", "--serve"]);
    assert_eq!(result.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&result.stderr).contains("--check-placement has been retired"));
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
        &["--check-placement", path, "--nic-selftest", "image", "--help"],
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
            &["--mind-reader", "on"],
            &["--mind-reader", "off"],
            &["--mind-reader", "first=on"],
            &["--mind-reader", "first=off"],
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
    // (the value of an option names no engine)
    assert_refused(&["--generate", "--prompt-file", "--q4-direct"], "read --prompt-file --q4-direct");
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
            &["--prompt-store", recorder.to_str().unwrap()][..],
            args,
        ]
        .concat();
        assert_refused(&args, error);
        assert!(!recorder.exists(), "{args:?} applied global setup");
    }
    // Host `--flight-recorder` is refused by name on Direct tasks before reading inputs or setup.
    for args in [
        &["run", model, kernels, "--g4-direct=absent"][..],
        &["run", model, kernels, "--ik2-direct=absent"],
        &["run", model, kernels, "--prompt-file=absent"],
        &["serve", model, kernels],
        &["embed", model, kernels, "--prompt=text"],
    ] {
        let full = [
            &["--flight-recorder", recorder.to_str().unwrap()][..],
            args,
        ]
        .concat();
        assert_refused(&full, "--flight-recorder and its settings have been retired");
        assert!(!recorder.exists(), "{full:?} applied global setup");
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
                &["--g4-direct", "absent", "--g4-direct-check", "--direct-nic", "/tmp"],
                "staged NIC profile",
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

/// A missing checkpoint ends every spelling of a generation with no score file, before a global
/// option takes effect.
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
    let record = ["--flight-recorder", recorder.to_str().unwrap()];
    let retired = ["--check-placement", placement.to_str().unwrap()];
    // `run` refuses front options in `front_refusal` (including retired options and
    // `--flight-recorder`) before reading the checkpoint, matching `--generate`.
    for (front, mode, by) in [
        (&record[..], "run", "--flight-recorder and its settings have been retired"),
        (&record, "--generate", "--flight-recorder and its settings have been retired"),
        (&retired, "run", "--check-placement has been retired"),
        (&retired, "--generate", "--check-placement has been retired"),
        (&[], "--generate", "no config.json or params.json in"),
    ] {
        assert_refused(&[front, &[mode], &common].concat(), by);
        assert!(!recorder.exists());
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
    // `--mind-reader off` asks no NIC tap, while an unknown `<model id>=...` on `serve` is refused.
    assert_refused(
        &["--mind-reader", "off", "run", "--model", model.path(), "--kernels=absent", "--h6=absent", "--kv-scales=absent"],
        "reads no K/V scale table",
    );
    assert_refused(
        &["--mind-reader", "typo=off", "serve", "--mock-engine", "--kernels", model.path(), "--model", &format!("real={}", model.path())],
        "unknown model alias 'typo'",
    );
}

#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn task_run_applies_weight_patch_probes_steering_and_prompt_store_after_preflight() {
    let q3 = Checkpoint::qwen3_bf16("run-globals-q3");
    let q4 = Checkpoint::qwen4("run-globals-q4");
    let edit = q3.0.join("edit.json");
    let bad_tensor = q3.0.join("bad-tensor.json");
    let probes = q3.0.join("probes.json");
    let steer = q3.0.join("steer.json");
    let store_dir = q3.0.join("prompt-store");
    let placement = q3.0.join("placement");
    let absent = q3.0.join("absent.json");
    std::fs::create_dir(&store_dir).unwrap();
    std::fs::write(
        &edit,
        r#"{"format":"gaudium-patch-1","name":"x","weights":[{"tensor":"norm.weight","op":"scale","value":1.02}]}"#,
    )
    .unwrap();
    std::fs::write(
        &bad_tensor,
        r#"{"format":"gaudium-patch-1","name":"bad","weights":[{"tensor":"no_such.weight","op":"scale","value":1.02}]}"#,
    )
    .unwrap();
    std::fs::write(
        &probes,
        r#"{"format":"gaudium-probes-1","layer":0,"hidden":4,"x_base":128,"probes":[{"name":"p","applies_to":"token","unit":0.01,"bias":0.0,"weights":"AQAAAA==","held_out":{"rows":10,"accuracy":0.9,"baseline":0.5,"auc":0.9}}]}"#,
    )
    .unwrap();
    std::fs::write(
        &steer,
        r#"{"format":"gaudium-patch-1","name":"dimmer","title":"Refusal dimmer","model":"m","hidden":4,"x_base":128,"steer":{"layers":[{"layer":0,"direction":"AACAPwAAAAAAAAAAAAAAAA==","mean_base":2.0,"std_base":1.5,"mean_target":10.0}]}}"#,
    )
    .unwrap();

    // 1. `--weight-patch` installs cleanly on `run` (never "already configured") and reaches
    //    both `weight_patch::view::direct` and `--build-cache` weight-load admission.
    for selector in ["--h6", "--q3-direct"] {
        let args = [
            "--weight-patch",
            bad_tensor.to_str().unwrap(),
            "run",
            "--model",
            q3.path(),
            "--kernels",
            "absent",
            selector,
            "absent",
            "--prompt",
            "text",
        ];
        let run_err = String::from_utf8(output(&args).stderr).unwrap();
        assert!(!run_err.contains("already configured"), "{selector}: {run_err}");
        assert!(
            run_err.contains("the checkpoint has no tensor 'no_such.weight'"),
            "{selector}: {run_err}"
        );
        let mut legacy = args;
        legacy[2] = "--generate";
        assert_eq!(run_err, String::from_utf8(output(&legacy).stderr).unwrap(), "{selector}");
    }
    for mode in ["run", "--generate"] {
        assert_refused(
            &[
                "--weight-patch",
                edit.to_str().unwrap(),
                mode,
                "--model",
                q3.path(),
                "--kernels",
                "absent",
                "--build-cache",
                "--prompt",
                "text",
            ],
            "--build-cache has been retired",
        );
    }

    // 2. `--prompt-store` reaches `Qwen3Config` on `run` (refused for embedding loads and checked
    //    on ordinary generation just like `--generate`).
    for mode in ["run", "--generate"] {
        assert_refused(
            &[
                "--prompt-store",
                store_dir.to_str().unwrap(),
                mode,
                "--model",
                q3.path(),
                "--kernels",
                "absent",
                "--h6",
                "absent",
                "--embeddings",
                "--prompt",
                "text",
            ],
            "--prompt-store is not honoured for Direct Qwen3 embeddings",
        );
        assert_refused(
            &[
                "--prompt-store",
                edit.to_str().unwrap(),
                mode,
                "--model",
                q3.path(),
                "--kernels",
                "absent",
                "--h6",
                "absent",
                "--prompt",
                "text",
            ],
            "--prompt-store",
        );
    }

    // 3. `--steer` reaches `Qwen3Config` on `run` (hidden-width check fires before card access).
    for selector in ["--h6", "--q3-direct"] {
        for mode in ["run", "--generate"] {
            assert_refused(
                &[
                    "--steer",
                    steer.to_str().unwrap(),
                    mode,
                    "--model",
                    q3.path(),
                    "--kernels",
                    "absent",
                    selector,
                    "absent",
                    "--prompt",
                    "text",
                ],
                "--steer: patch 'dimmer' is for hidden=4 at layer 0",
            );
        }
    }

    // 4. `--mind-reader` reaches `Qwen3Config` on `run` (probe hidden-width check fires before card access).
    let nic_dir = q4.path();
    for selector in ["--h6", "--q4-direct"] {
        let mut args = [
            "--mind-reader",
            probes.to_str().unwrap(),
            "run",
            "--model",
            q4.path(),
            "--kernels",
            "absent",
            selector,
            "absent",
            "--q4-direct-g2r1",
            "reports",
            "--q4-direct-plan",
            "token",
            "--q4-direct-nic",
            nic_dir,
            "--prompt",
            "text",
        ];
        let run_err = String::from_utf8(output(&args).stderr).unwrap();
        assert!(
            run_err.contains("--mind-reader")
                && run_err.contains("hidden states of 4 values")
                && run_err.contains("this model has 4 layers and 8192"),
            "{selector}: {run_err}"
        );
        args[2] = "--generate";
        assert_eq!(run_err, String::from_utf8(output(&args).stderr).unwrap(), "{selector}");
    }

    // 5. Invalid `run` options still fail before global setup (no patch file read, no placement dir created).
    assert_refused(
        &[
            "--weight-patch",
            absent.to_str().unwrap(),
            "run",
            "--model",
            q3.path(),
            "--kernels",
            "absent",
            "--q4-direct",
            "absent",
            "--prompt",
            "text",
        ],
        "conflicts with the checkpoint",
    );
    assert_refused(
        &[
            "--weight-patch",
            absent.to_str().unwrap(),
            "run",
            "--model",
            q4.path(),
            "--kernels",
            "absent",
            "--h6",
            "absent",
            "--q4-direct-plan",
            "token",
            "--prompt",
            "text",
        ],
        "--q4-direct-plan token needs --q4-direct-g2r1 reports",
    );
    assert_refused(
        &[
            "--weight-patch",
            absent.to_str().unwrap(),
            "run",
            "--model",
            q3.path(),
            "--kernels",
            "absent",
            "--h6",
            "absent",
            "--q4-direct-plan",
            "token",
            "--prompt",
            "text",
        ],
        "--q4-direct-g2r1 and --q4-direct-plan require --q4-direct",
    );
    assert_refused(
        &[
            "--weight-patch",
            absent.to_str().unwrap(),
            "--check-placement",
            placement.to_str().unwrap(),
            "run",
            "--model",
            q3.path(),
            "--kernels",
            "absent",
            "--build-cache",
            "--q4-direct-plan",
            "token",
            "--prompt",
            "text",
        ],
        "--build-cache has been retired",
    );
    assert!(!placement.exists(), "invalid run option applied global setup");
}

#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn automatic_serving_admits_routed_weight_patches_and_keeps_standalone_guards() {
    let q3 = Checkpoint::qwen3_bf16("serve-patch-q3");
    let q4 = Checkpoint::qwen4("serve-patch-q4");
    let edit = q3.0.join("edit.json");
    let bad_tensor = q3.0.join("bad-tensor.json");
    let placement = q3.0.join("placement");
    let absent = q3.0.join("absent.json");
    std::fs::write(
        &edit,
        r#"{"format":"gaudium-patch-1","name":"x","weights":[{"tensor":"norm.weight","op":"scale","value":1.02}]}"#,
    )
    .unwrap();
    std::fs::write(
        &bad_tensor,
        r#"{"format":"gaudium-patch-1","name":"bad","weights":[{"tensor":"no_such.weight","op":"scale","value":1.02}]}"#,
    )
    .unwrap();
    let named_q3 = format!("a={}", q3.path());
    let named_q4 = format!("a={}", q4.path());
    let edit_s = edit.to_str().unwrap();
    let edit_for_a = format!("a={edit_s}");

    // 1. Automatic single-model routed serving (`--h6` and `GAUDIUM_H6`, `serve` and `--serve`)
    //    accepts `--weight-patch` and `--allow-runtime-patch` and reaches routed H6 validation,
    //    matching an explicit routed alias.
    for flag in ["--weight-patch", "--allow-runtime-patch"] {
        for value in [edit_s, edit_for_a.as_str()] {
            let explicit = output(&[
                flag,
                value,
                "serve",
                "--model",
                &named_q3,
                "--kernels",
                "absent",
                "--q3-direct",
                "absent",
                "--q3-direct-model",
                "a",
            ]);
            let want = String::from_utf8(explicit.stderr).unwrap();
            assert!(!explicit.status.success() && want.contains("--q3-direct-model needs an H6 file"), "{flag} {value}: {want}");

            for mode in ["serve", "--serve"] {
                let via_flag = output(&[
                    flag,
                    value,
                    mode,
                    "--model",
                    &named_q3,
                    "--kernels",
                    "absent",
                    "--h6",
                    "absent",
                ]);
                let via_flag_err = String::from_utf8(via_flag.stderr).unwrap();
                assert_eq!(via_flag_err, want, "{flag} {value} {mode} --h6");

                let via_env = command(&[flag, value, mode, "--model", &named_q3, "--kernels", "absent"])
                    .env("GAUDIUM_H6", "absent")
                    .output()
                    .unwrap();
                let via_env_err = String::from_utf8(via_env.stderr).unwrap();
                assert_eq!(via_env_err, want, "{flag} {value} {mode} GAUDIUM_H6");
            }
        }
    }

    // 2. A missing H6 file ends the start before a patch is read. Past it, automatic single-model
    //    aliases reach `weight_patch::validate_server` (the mock engine takes any file for H6).
    //    `routed_weight_patches_are_checked_against_the_served_checkpoints` has what that refuses.
    for mode in ["serve", "--serve"] {
        assert_refused(
            &["--weight-patch", bad_tensor.to_str().unwrap(), mode, "--model", &named_q3, "--kernels", "absent", "--h6", "absent"],
            "--q3-direct-model needs an H6 file",
        );
        assert_refused(
            &["--weight-patch", edit_s, mode, "--model", &named_q3, "--mock-engine", "--h6", "Cargo.toml"],
            "weight patches require a real weight load",
        );
    }

    // 3. Inferred routed serving with taps still enforces a parsed NIC profile before setup,
    //    and accepts weight edits once the profile is given.
    let no_profile = output(&[
        "--weight-patch",
        absent.to_str().unwrap(),
        "--context-radar",
        "serve",
        "--model",
        &named_q3,
        "--kernels",
        "absent",
        "--h6",
        "absent",
    ]);
    assert_eq!(no_profile.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&no_profile.stderr).contains("Direct NIC taps require --direct-nic"),
        "{}",
        String::from_utf8_lossy(&no_profile.stderr)
    );
    assert_refused(
        &[
            "--weight-patch",
            edit_s,
            "--context-radar",
            "serve",
            "--model",
            &named_q3,
            "--kernels",
            "absent",
            "--h6",
            "absent",
            "--direct-nic",
            q3.path(),
        ],
        "--q3-direct-model needs an H6 file",
    );

    // 4. Actual standalone server routes (inferred diagnostic Qwen4 and explicit standalone Qwen3)
    //    still refuse weight edits and global overrides before global setup.
    for (front, expected) in [
        (&["--weight-patch", absent.to_str().unwrap()][..], "without global runtime options"),
        (&["--allow-runtime-patch", absent.to_str().unwrap()], "without global runtime options"),
        (&["--flight-recorder", placement.to_str().unwrap()], "--flight-recorder and its settings have been retired"),
    ] {
        let diag_q4 = output(&[
            front,
            &[
                "serve",
                "--model",
                &named_q4,
                "--kernels",
                "absent",
                "--h6",
                "absent",
                "--q4-direct-plan",
                "windowed",
            ],
        ].concat());
        assert_eq!(diag_q4.status.code(), Some(2), "{front:?}");
        assert!(
            String::from_utf8_lossy(&diag_q4.stderr).contains(expected),
            "{front:?}: {}",
            String::from_utf8_lossy(&diag_q4.stderr)
        );
        assert!(!placement.exists(), "{front:?} created placement dir");

        let standalone_q3 = output(&[
            front,
            &[
                "serve",
                "--model",
                &named_q3,
                "--kernels",
                "absent",
                "--q3-direct",
                "absent",
            ],
        ].concat());
        assert_eq!(standalone_q3.status.code(), Some(2), "{front:?}");
        assert!(
            String::from_utf8_lossy(&standalone_q3.stderr).contains(expected),
            "{front:?}: {}",
            String::from_utf8_lossy(&standalone_q3.stderr)
        );
        assert!(!placement.exists(), "{front:?} created placement dir");
    }

    // 5. Invalid automatic `serve` (missing H6) fails before global setup (no store dir, no patch read).
    assert_refused(
        &[
            "--weight-patch",
            absent.to_str().unwrap(),
            "--prompt-store",
            placement.to_str().unwrap(),
            "serve",
            "--model",
            &named_q3,
            "--kernels",
            "absent",
        ],
        "Direct needs an H6 file",
    );
    assert!(!placement.exists(), "invalid serve option applied global setup");
}

/// Asked directly: a server reads its patches behind the H6 file, whose real bytes no test has.
#[test]
fn routed_weight_patches_are_checked_against_the_served_checkpoints() {
    let q3 = Checkpoint::qwen3_bf16("patch-check-q3");
    let g4 = Checkpoint::gemma4("patch-check-g4");
    let patch = |name: &str, tensor: &str| {
        let file = q3.0.join(name);
        std::fs::write(&file, format!(
            r#"{{"format":"gaudium-patch-1","name":"{name}","weights":[{{"tensor":"{tensor}","op":"scale","value":1.02}}]}}"#
        )).unwrap();
        file.to_str().unwrap().to_owned()
    };
    let (good, bad) = (patch("good", "norm.weight"), patch("bad", "no_such.weight"));
    let mut options = gaudium::weight_patch::Options::default();
    let mut args = ["gaudium", "--weight-patch", &bad, "--allow-runtime-patch", &format!("other={good}"), "--weight-patch", &format!("fine={good}")]
        .map(String::from)
        .to_vec();
    while options.take_one(&mut args).unwrap() {}
    options.install(Some("--serve")).unwrap();
    let check = |served: &[(&str, &Checkpoint)]| {
        let models: Vec<_> = served.iter().map(|(id, c)| gaudium::server::ModelSpecEntry { id: id.to_string(), dir: c.0.clone() }).collect();
        let ids: Vec<_> = served.iter().map(|(id, _)| id.to_string()).collect();
        gaudium::weight_patch::options().validate_server(&models, &ids, false, false)
    };
    assert!(check(&[("fine", &q3)]).unwrap_err().contains("weight patches: unknown model 'other'"));
    for model in [&q3, &g4] {
        let why = check(&[("fine", &q3), ("other", model)]).unwrap_err();
        assert!(why.contains("other: ") && why.contains("the checkpoint has no tensor 'no_such.weight'"), "{why}");
    }
}

#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn load_threads_is_allowed_on_direct_embed_and_calibration_while_other_globals_stay_refused() {
    let q3 = Checkpoint::qwen3_bf16("load-threads-q3");
    let q3_no_tok = Checkpoint::empty("load-threads-q3-notok");
    q3_no_tok.write(
        "config.json",
        br#"{
        "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
        "hidden_size": 1024, "intermediate_size": 2048, "vocab_size": 512,
        "num_hidden_layers": 2, "num_attention_heads": 8, "num_key_value_heads": 2,
        "head_dim": 128, "max_position_embeddings": 32768
    }"#,
    );
    let q4 = Checkpoint::qwen4("load-threads-q4");
    let edit = q3.0.join("edit.json");
    let placement = q3.0.join("placement");
    std::fs::write(
        &edit,
        r#"{"format":"gaudium-patch-1","name":"x","weights":[{"tensor":"norm.weight","op":"scale","value":1.02}]}"#,
    )
    .unwrap();
    let named_q3 = format!("a={}", q3.path());
    let named_q4 = format!("a={}", q4.path());
    let edit_s = edit.to_str().unwrap();
    let place_s = placement.to_str().unwrap();

    // 1. `--load-threads` is accepted on explicit Direct generation, standalone serving,
    //    routed serving, embedding and FP8 calibration, matching the plain command.
    for (args, expected) in [
        (
            vec!["run", "--model", q3.path(), "--kernels", "absent", "--q3-direct", "absent", "--prompt", "text", "--kv-scales", "absent"],
            "reads no K/V scale table",
        ),
        (
            vec!["--generate", "--model", q3.path(), "--kernels", "absent", "--q3-direct", "absent", "--prompt", "text", "--kv-scales", "absent"],
            "reads no K/V scale table",
        ),
        (
            vec!["--generate", "--model", q4.path(), "--kernels", "absent", "--q4-direct", "absent", "--prompt", "text", "--q4-direct-plan", "token"],
            "--q4-direct-plan token needs --q4-direct-g2r1 reports",
        ),
        (
            vec!["--serve", "--model", &named_q3, "--kernels", "absent", "--q3-direct", "absent", "--parallel", "2"],
            "--serve --q3-direct requires an external lease",
        ),
        (
            vec!["serve", "--model", &named_q4, "--kernels", "absent", "--h6", "absent", "--q4-direct-plan", "windowed"],
            "--serve --q4-direct needs an H6 file",
        ),
        (
            vec!["serve", "--model", &named_q3, "--kernels", "absent", "--h6", "absent"],
            "--q3-direct-model needs an H6 file",
        ),
        (
            vec!["embed", "--model", q3_no_tok.path(), "--kernels", "absent", "--h6", "absent", "--prompt", "hello"],
            "no tokenizer",
        ),
        (
            vec!["--embed", "hello", "--model", q3_no_tok.path(), "--kernels", "absent", "--q3-direct", "absent"],
            "no tokenizer",
        ),
        (
            vec!["--fp8-calibrate", "--model", q3.path(), "--kernels", "absent", "--q3-direct", "absent", "--prompt-file", "absent"],
            "read --prompt-file absent",
        ),
        (
            vec!["--fp8-calibrate", "--model", q3.path(), "--kernels", "absent", "--h6", "absent", "--prompt-file", "absent"],
            "read --prompt-file absent",
        ),
    ] {
        let plain = String::from_utf8(output(&args).stderr).unwrap();
        let with_threads = String::from_utf8(output(&[&["--load-threads", "4"][..], &args].concat()).stderr).unwrap();
        assert!(!with_threads.contains("without global runtime options"), "{args:?}: {with_threads}");
        assert!(with_threads.contains(expected), "{args:?}: {with_threads}");
        assert_eq!(with_threads, plain, "{args:?}");
    }
    // Also allowed alongside valid standalone controls like `--weight-patch` on `run`, and with mock embed.
    let mock_embed = output(&[
        "--load-threads", "4", "embed", "--model", q3.path(), "--mock-engine", "--prompt", "two words",
    ]);
    assert!(mock_embed.status.success(), "{}", String::from_utf8_lossy(&mock_embed.stderr));
    assert_refused(
        &[
            "--load-threads", "4", "--weight-patch", edit_s, "run", "--model", q3.path(),
            "--kernels", "absent", "--q3-direct", "absent", "--prompt", "text", "--kv-scales", "absent",
        ],
        "reads no K/V scale table",
    );

    // 2. Unsupported global options remain refused (even beside `--load-threads`) without creating placement state.
    for (front, cmd, expected) in [
        (
            &["--load-threads", "4", "--check-placement", place_s][..],
            &["run", "--model", q3.path(), "--kernels", "absent", "--q3-direct", "absent", "--prompt", "text"][..],
            "--check-placement has been retired",
        ),
        (
            &["--load-threads", "4", "--nic-firmware", "absent"],
            &["--generate", "--model", q4.path(), "--kernels", "absent", "--q4-direct", "absent", "--prompt", "text"],
            "--nic-firmware has been retired",
        ),
        (
            &["--load-threads", "4", "--check-placement", place_s],
            &["--serve", "--model", &named_q3, "--kernels", "absent", "--q3-direct", "absent"],
            "--check-placement has been retired",
        ),
        (
            &["--load-threads", "4", "--weight-patch", edit_s],
            &["--serve", "--model", &named_q3, "--kernels", "absent", "--q3-direct", "absent"],
            "without global runtime options",
        ),
        (
            &["--load-threads", "4", "--check-placement", place_s],
            &["embed", "--model", q3.path(), "--kernels", "absent", "--h6", "absent", "--prompt", "hello"],
            "--check-placement has been retired",
        ),
        (
            &["--load-threads", "4", "--weight-patch", edit_s],
            &["--embed", "hello", "--model", q3.path(), "--kernels", "absent", "--q3-direct", "absent"],
            "without global runtime options",
        ),
        (
            &["--load-threads", "4", "--context-radar"],
            &["embed", "--model", q3.path(), "--kernels", "absent", "--h6", "absent", "--prompt", "hello"],
            "without global runtime options",
        ),
        (
            &["--load-threads", "4", "--check-placement", place_s],
            &["--fp8-calibrate", "--model", q3.path(), "--kernels", "absent", "--q3-direct", "absent"],
            "--check-placement has been retired",
        ),
        (
            &["--load-threads", "4", "--context-radar"],
            &["--fp8-calibrate", "--model", q3.path(), "--kernels", "absent", "--h6", "absent"],
            "without global runtime options",
        ),
        (
            &["--load-threads", "4", "--mme-firmware", "missing"],
            &["--fp8-calibrate", "--model", q3.path(), "--kernels", "absent", "--h6", "absent"],
            "--mme-firmware has been retired",
        ),
    ] {
        let out = output(&[front, cmd].concat());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{front:?} {cmd:?}: {stderr}");
        assert!(stderr.contains(expected), "{front:?} {cmd:?}: {stderr}");
        assert!(!placement.exists(), "{front:?} {cmd:?} created placement dir");
    }

    // 3. Calibration conflicts fail before process state install (never creating store state).
    for (args, expected) in [
        (
            vec!["--prompt-store", place_s, "--fp8-calibrate", "--model", q3.path(), "--kernels", "absent", "--q4-direct", "absent"],
            "conflicts with the checkpoint",
        ),
        (
            vec!["--prompt-store", place_s, "--fp8-calibrate", "--model", q3.path(), "--kernels", "absent", "--ik2-direct", "absent"],
            "has no FP8 activation scale collector",
        ),
        (
            vec!["--check-placement", place_s, "--fp8-calibrate", "--check", "a", "--out", "b"],
            "--check measures a table and writes none",
        ),
        (
            vec!["--check-placement", place_s, "--fp8-calibrate", "--h6", "a", "--q3-direct", "b"],
            "only one Direct backend",
        ),
    ] {
        assert_refused(&args, expected);
        assert!(!placement.exists(), "{args:?} created placement dir");
    }
}

#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn legacy_routed_selectors_and_legacy_serve_preflight_match_actual_routes() {
    let g4 = Checkpoint::gemma4("legacy-serve-g4");
    let q3 = Checkpoint::qwen3_bf16("legacy-serve-q3");
    let q4 = Checkpoint::qwen4("legacy-serve-q4");
    let edit = g4.0.join("edit.json");
    let bad_tensor = g4.0.join("bad-tensor.json");
    let placement = g4.0.join("placement");
    let absent = g4.0.join("absent.json");
    std::fs::write(
        &edit,
        r#"{"format":"gaudium-patch-1","name":"x","weights":[{"tensor":"norm.weight","op":"scale","value":1.02}]}"#,
    )
    .unwrap();
    std::fs::write(
        &bad_tensor,
        r#"{"format":"gaudium-patch-1","name":"bad","weights":[{"tensor":"no_such.weight","op":"scale","value":1.02}]}"#,
    )
    .unwrap();
    let edit_s = edit.to_str().unwrap();
    let edit_for_a = format!("a={edit_s}");
    let bad_s = bad_tensor.to_str().unwrap();
    let place_s = placement.to_str().unwrap();
    let absent_s = absent.to_str().unwrap();
    let named_g4 = format!("a={}", g4.path());
    let named_q3 = format!("a={}", q3.path());
    let named_q3_b = format!("b={}", q3.path());
    let named_q4 = format!("a={}", q4.path());
    let named_q4_b = format!("b={}", q4.path());

    // 1. Legacy family selectors that produce routed aliases (`--g4-direct`, non-diagnostic
    //    `--q4-direct`, `--q3-direct --dfusion-file`, and multi-model `--q3-direct`) accept
    //    `--weight-patch` and `--allow-runtime-patch` on both `serve` and `--serve` and reach
    //    routed validation + H6 checks instead of failing the standalone guard.
    for (selector_args, explicit_alias_flag, expected_h6) in [
        (
            vec!["--g4-direct", "absent", "--model", &named_g4],
            Some("--g4-direct-model"),
            "--g4-direct-model needs an H6 file",
        ),
        (
            vec!["--q4-direct", "absent", "--model", &named_q4],
            Some("--q4-direct-model"),
            "--q4-direct-model needs an H6 file",
        ),
        (
            vec!["--q3-direct", "absent", "--dfusion-file", "absent", "--model", &named_q3],
            Some("--q3-direct-model"),
            "--q3-direct-model needs an H6 file",
        ),
        (
            vec!["--q3-direct", "absent", "--model", &named_q3, "--model", &named_q3_b],
            None,
            "--q3-direct-model needs an H6 file",
        ),
    ] {
        for flag in ["--weight-patch", "--allow-runtime-patch"] {
            for value in [edit_s, edit_for_a.as_str()] {
                for mode in ["serve", "--serve"] {
                    let args = [
                        &[flag, value, mode][..],
                        &selector_args,
                        &["--kernels", "absent"],
                    ]
                    .concat();
                    let err = String::from_utf8(output(&args).stderr).unwrap();
                    assert!(
                        err.contains(expected_h6),
                        "{args:?}: {err}"
                    );
                    if let Some(alias_flag) = explicit_alias_flag {
                        let explicit_args = [
                            &args[..],
                            &[alias_flag, "a"],
                        ]
                        .concat();
                        assert_eq!(
                            err,
                            String::from_utf8(output(&explicit_args).stderr).unwrap(),
                            "{args:?}"
                        );
                    }
                }
            }
        }
    }
    // Routed validation runs on `serve --g4-direct` and `--serve --g4-direct`, behind the H6 file.
    for mode in ["serve", "--serve"] {
        assert_refused(
            &["--weight-patch", bad_s, mode, "--g4-direct", "absent", "--model", &named_g4, "--kernels", "absent"],
            "--g4-direct-model needs an H6 file",
        );
        assert_refused(
            &["--weight-patch", edit_s, mode, "--g4-direct", "Cargo.toml", "--model", &named_g4, "--mock-engine"],
            "weight patches require a real weight load",
        );
    }

    // 2. Genuinely standalone routes and missing NIC profiles still fail before global setup
    //    on BOTH `serve` and `--serve` (no global option in effect, no patch file read).
    for mode in ["serve", "--serve"] {
        for (front, cmd, expected) in [
            // Standalone Q3 (`--q3-direct` without DFusion on one model)
            (
                &["--weight-patch", absent_s, "--flight-recorder", place_s][..],
                &["--q3-direct", "absent", "--model", &named_q3, "--kernels", "absent"][..],
                "--flight-recorder and its settings have been retired",
            ),
            (
                &["--allow-runtime-patch", absent_s, "--flight-recorder", place_s],
                &["--q3-direct", "absent", "--model", &named_q3, "--kernels", "absent"],
                "--flight-recorder and its settings have been retired",
            ),
            // Standalone diagnostic Q4 (both explicit `--q4-direct` and inferred `--h6`)
            (
                &["--weight-patch", absent_s, "--flight-recorder", place_s],
                &["--q4-direct", "absent", "--q4-direct-plan", "windowed", "--model", &named_q4, "--kernels", "absent"],
                "--flight-recorder and its settings have been retired",
            ),
            (
                &["--allow-runtime-patch", absent_s, "--flight-recorder", place_s],
                &["--h6", "absent", "--q4-direct-plan", "windowed", "--model", &named_q4, "--kernels", "absent"],
                "--flight-recorder and its settings have been retired",
            ),
            // A routed server takes weight edits, and no other option a Direct owner does not take:
            // explicit `--g4-direct`, multi-model `--q3-direct` and an inferred single alias
            (
                &["--weight-patch", absent_s, "--flight-recorder", place_s],
                &["--g4-direct", "absent", "--model", &named_g4, "--kernels", "absent"],
                "--flight-recorder and its settings have been retired",
            ),
            (
                &["--allow-runtime-patch", absent_s, "--flight-recorder", place_s],
                &["--q3-direct", "absent", "--model", &named_q3, "--model", &named_q3_b, "--kernels", "absent"],
                "--flight-recorder and its settings have been retired",
            ),
            (
                &["--weight-patch", absent_s, "--flight-recorder", place_s],
                &["--h6", "absent", "--model", &named_q3, "--kernels", "absent"],
                "--flight-recorder and its settings have been retired",
            ),
            // Explicit routed `--g4-direct` with taps but no `--direct-nic`
            (
                &["--weight-patch", absent_s, "--prompt-store", place_s, "--context-radar"],
                &["--g4-direct", "absent", "--model", &named_g4, "--kernels", "absent"],
                "Direct NIC taps require --direct-nic",
            ),
            // Inferred routed alias with taps but no NIC profile (Q3 and Q4)
            (
                &["--weight-patch", absent_s, "--prompt-store", place_s, "--context-radar"],
                &["--h6", "absent", "--model", &named_q3, "--kernels", "absent"],
                "Direct NIC taps require --direct-nic",
            ),
            (
                &["--weight-patch", absent_s, "--prompt-store", place_s, "--context-radar"],
                &["--h6", "absent", "--model", &named_q4, "--kernels", "absent"],
                "Direct NIC taps require --q4-direct-nic",
            ),
            // Missing inferred H6 on both `serve` and `--serve`
            (
                &["--weight-patch", absent_s, "--prompt-store", place_s],
                &["--model", &named_q3, "--kernels", "absent"],
                "Direct needs an H6 file",
            ),
            // Missing `--kernels` on both `serve` and `--serve`
            (
                &["--weight-patch", absent_s, "--prompt-store", place_s],
                &["--model", &named_q3],
                "missing --kernels",
            ),
            // Multi-model `--observatory` missing `--q4-direct-nic`
            (
                &["--weight-patch", absent_s, "--prompt-store", place_s, "--observatory"],
                &["--h6", "absent", "--model", &named_q3, "--model", &named_q4_b, "--kernels", "absent", "--direct-nic", q3.path()],
                "Observatory requires Direct",
            ),
            // `--observatory-trace` incompatible with serving
            (
                &["--prompt-store", place_s, "--observatory-trace", "capture"],
                &[],
                "use --observatory before --serve",
            ),
            // Retired `--mme-buckets-v2` keeps its retirement diagnostic on `serve` / `--serve`
            (
                &["--prompt-store", place_s, "--mme-buckets-v2"],
                &[],
                "--mme-buckets-v2 has been retired",
            ),
        ] {
            let args = [front, &[mode], cmd].concat();
            assert_refused(&args, expected);
            assert!(!placement.exists(), "{args:?} applied global setup before validation");
        }
    }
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

    fn qwen3_bf16(label: &str) -> Self {
        let checkpoint = Self::empty(label);
        checkpoint.write(
            "config.json",
            br#"{
            "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
            "hidden_size": 4096, "intermediate_size": 12288, "vocab_size": 512,
            "num_hidden_layers": 2, "num_attention_heads": 32, "num_key_value_heads": 8,
            "head_dim": 128, "max_position_embeddings": 32768
        }"#,
        );
        checkpoint.write(
            "tokenizer.json",
            gaudium::tokenizer::test_tokenizer_json(&[]).as_bytes(),
        );
        let header = br#"{"model.norm.weight":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]}}"#;
        let mut weights = (header.len() as u64).to_le_bytes().to_vec();
        weights.extend(header);
        weights.extend([0; 8]);
        checkpoint.write("model.safetensors", &weights);
        checkpoint
    }

    fn qwen4(label: &str) -> Self {
        let checkpoint = Self::empty(label);
        checkpoint.write("config.json", include_bytes!("data/qwen4-moe.json"));
        checkpoint.write(
            "tokenizer.json",
            gaudium::tokenizer::test_tokenizer_json(&[]).as_bytes(),
        );
        let header = br#"{"model.language_model.norm.weight":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]}}"#;
        let mut weights = (header.len() as u64).to_le_bytes().to_vec();
        weights.extend(header);
        weights.extend([0; 8]);
        checkpoint.write("model.safetensors", &weights);
        checkpoint
    }

    fn gemma4(label: &str) -> Self {
        let checkpoint = Self::empty(label);
        checkpoint.write(
            "config.json",
            br#"{
            "architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4",
            "tie_word_embeddings": true, "eos_token_id": [1, 106],
            "text_config": {
                "model_type": "gemma4_text", "vocab_size": 262144, "num_hidden_layers": 5,
                "head_dim": 256, "global_head_dim": 512, "final_logit_softcapping": 30.0,
                "rms_norm_eps": 1e-6,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                "rope_parameters": {
                    "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                    "full_attention": {"rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 0.25}
                },
                "hidden_size": 1536, "intermediate_size": 6144, "num_attention_heads": 8,
                "num_key_value_heads": 1, "num_global_key_value_heads": null,
                "sliding_window": 512, "attention_k_eq_v": false,
                "hidden_size_per_layer_input": 256, "vocab_size_per_layer_input": 262144,
                "num_kv_shared_layers": 0, "use_double_wide_mlp": true
            }
        }"#,
        );
        checkpoint.write(
            "tokenizer.json",
            gaudium::tokenizer::test_tokenizer_json(&[]).as_bytes(),
        );
        let header = br#"{"model.language_model.norm.weight":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]}}"#;
        let mut weights = (header.len() as u64).to_le_bytes().to_vec();
        weights.extend(header);
        weights.extend([0; 8]);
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

fn saved_qwen3(label: &str) -> Checkpoint {
    let model = Checkpoint::qwen3_bf16(label);
    std::fs::create_dir(model.0.join("registry")).unwrap();
    model.write("registry/roots", model.0.parent().unwrap().to_str().unwrap().as_bytes());
    let record = format!(r#"{{"id":"reg-q3","path":"{}","draft":"","context":4096}}"#, model.path());
    model.write("registry/active", record.as_bytes());
    model.write("test.h6", b"h6");
    model
}

fn refused_registry_start(model: &Checkpoint, args: &[&str]) -> String {
    let out = command(args)
        .current_dir(&model.0)
        .env("GAUDIUM_MODEL_REGISTRY", model.0.join("registry"))
        .env("GAUDIUM_CARD_CONTROL", model.0.join("missing-control"))
        .env_remove("GAUDIUM_QUEUE_CONFIG")
        .env_remove("GAUDIUM_CARDS")
        .env_remove("IG_PCI")
        .args(["--lazy", "--kernels", model.path(), "--h6", "test.h6", "--cache-dir", model.path()])
        .output()
        .unwrap();
    assert!(!out.status.success(), "{args:?}");
    String::from_utf8(out.stderr).unwrap()
}

#[test]
fn restored_qwen4_options_take_precedence_over_an_unreadable_stock_card() {
    let model = saved_qwen3("registry-option-before-card");
    let err = refused_registry_start(&model, &[
        "serve", "--q4-direct-g2r1", "reports", "--q4-direct-plan", "token",
    ]);
    assert!(err.contains("Direct-SCAL server options require a Qwen4 Direct model"), "{err}");
}

#[test]
fn registry_direct_observatory_checks_the_restored_stock_profile() {
    let model = saved_qwen3("registry-observer");
    let active = std::fs::read_to_string(model.0.join("registry/active")).unwrap();
    let trial = active.replace("reg-q3", "trial-q3");
    for mode in ["serve", "--serve"] {
        // Preserve the restored stock owner when its card is unreadable. The routed startup
        // authentication check uses a readable-card fixture in server::http_tests::registry_tests.
        let err = refused_registry_start(&model, &["--observatory", mode, "--direct-nic", model.path()]);
        assert!(err.contains("the driver did not answer on") && !err.contains("skipped"), "{err}");
        model.write("registry/pending", trial.as_bytes());
        let err = refused_registry_start(&model, &[
            "--observatory", "--weight-patch", "absent.json", mode,
            "--direct-nic", model.path(), "--q3-direct-nic", model.path(),
        ]);
        assert!(err.contains("give the Direct NIC profile once"), "{err}");
        assert!(model.0.join("registry/pending").exists());
        let err = refused_registry_start(&model, &["--observatory", mode]);
        assert!(err.contains("model registry: Observatory requires Direct"), "{err}");
        assert_eq!(std::fs::read_to_string(model.0.join("registry/trial")).unwrap(), trial);
        assert_eq!(std::fs::read_to_string(model.0.join("registry/active")).unwrap(), active);
    }
}

#[test]
fn registry_direct_weight_patches_check_names_and_tensors_before_calibration() {
    let model = saved_qwen3("registry-patches");
    model.write("valid.json", br#"{"format":"gaudium-patch-1","name":"x","weights":[{"tensor":"norm.weight","op":"zero"}]}"#);
    model.write("bad.json", br#"{"format":"gaudium-patch-1","name":"bad","weights":[{"tensor":"missing.weight","op":"zero"}]}"#);
    let active = std::fs::read_to_string(model.0.join("registry/active")).unwrap();
    let trial = active.replace("reg-q3", "trial-q3");
    for (mode, flag) in [("serve", "--weight-patch"), ("--serve", "--allow-runtime-patch")] {
        let run = |value: &str| refused_registry_start(&model, &[
            flag, value, mode, "--precision", "reg-q3=bf16",
        ]);
        for patch in ["reg-q3=valid.json", "valid.json"] {
            let err = run(patch);
            // The patches pass, so the start gets as far as the unreadable card and keeps the alias.
            assert!(err.contains("the driver did not answer on") && !err.contains("skipped"), "{err}");
        }
        let err = run("typo=valid.json");
        assert!(err.contains("weight patches: unknown model 'typo'"), "{err}");
        // The accepted alias has a valid override. Only the new saved alias gets the bad default.
        let both = format!("{active}\n{trial}\n");
        model.write("registry/pending", both.as_bytes());
        let err = refused_registry_start(&model, &[
            flag, "bad.json", flag, "reg-q3=valid.json", mode,
        ]);
        assert!(err.contains("trial-q3: weight patch 'bad': the checkpoint has no tensor 'missing.weight'"), "{err}");
        assert!(!model.0.join("registry/pending").exists());
        assert_eq!(std::fs::read_to_string(model.0.join("registry/trial")).unwrap(), both);
        assert_eq!(std::fs::read_to_string(model.0.join("registry/active")).unwrap(), active);
        let err = run("trial-q3=valid.json");
        assert!(err.contains("weight patches: unknown model 'trial-q3'"), "{err}");
    }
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
    // An accepted model whose folder is gone is skipped, and its options stop no other model.
    let lost = format!(r#"{{"id":"lost","path":"{}/absent","draft":"","context":4096}}"#, model.path());
    model.write("registry/active", format!("{record}\n{stale}\n{lost}\n").as_bytes());
    for mode in ["serve", "--serve"] {
        let mut cmd = command(&[mode, "--model-ctx", "saved=8192", "--model-ctx", "lost=4096", "--parallel", "lost=1"]);
        cmd.env("GAUDIUM_MODEL_REGISTRY", &registry);
        assert_mock_models(&model, cmd, &[("saved", 8192)]);
    }
    // An unregistered name must fail after restore, before the listener binds, also one that
    // only a stale record knows.
    let reservation = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = reservation.local_addr().unwrap().port().to_string();
    for (mode, name) in [("serve", "typo"), ("serve", "gone"), ("--serve", "typo"), ("--serve", "gone")] {
        let result = command(&[mode, "--mock-engine", "--model-ctx", &format!("{name}=4096")])
            .env("GAUDIUM_MODEL_REGISTRY", &registry)
            .args(["--host", "127.0.0.1", "--port", &port])
            .output()
            .unwrap();
        let error = String::from_utf8_lossy(&result.stderr);
        assert!(!result.status.success() && error.contains(&format!("unknown model alias '{name}'")), "{error}");
    }
}

/// Starts the mock server of `cmd` and returns the parsed reply of `GET <path>`.
fn mock_reply(model: &Checkpoint, mut cmd: Command, path: &str) -> gaudium::json::JsonValue {
    let log = model.0.join("mock-server.log");
    let mut server = MockServer(
        cmd.args(["--host", "127.0.0.1", "--port", "0", "--mock-engine", "--lazy"])
        .current_dir(&model.0)
        .env_remove("GAUDIUM_API_KEY")
        .env_remove("GAUDIUM_QUEUE_CONFIG")
        .env_remove("GAUDI_LIVE_DIR")
        .stdout(Stdio::null())
        .stderr(std::fs::File::create(&log).unwrap())
        .spawn()
        .unwrap(),
    );
    let addr = server_addr::wait_for_listening(&mut server.0, &log)
        .unwrap_or_else(|e| panic!("mock {e}"));
    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(60)))
        .unwrap();
    stream
        .write_all(format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").as_bytes())
        .unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    let (headers, body) = response.split_once("\r\n\r\n").unwrap();
    assert!(headers.starts_with("HTTP/1.1 200 "), "{response}");
    gaudium::json::parse_json(body).unwrap()
}

/// What ends a reply that repeats itself since `--circuit-breaker` is retired: a server's guard
/// is on without an option, `--loop-guard` sets it, and a single generation has none and says so.
#[test]
fn a_server_guards_against_loops_by_itself_and_a_generation_does_not() {
    let model = Checkpoint::qwen3("loop-guard-default");
    for (options, on, repeats, tokens) in [
        (&[][..], true, 4, 2048),
        (&["--loop-guard", "8,128"], true, 8, 128),
        (&["--loop-guard", "off"], false, 0, 0),
    ] {
        let args = [&["--serve", "--model", model.path()][..], options].concat();
        let props = mock_reply(&model, command(&args), "/props");
        let guard = props.get("loop_guard").unwrap();
        assert_eq!(guard.get("enabled").and_then(|v| v.as_bool()), Some(on), "{options:?}");
        if on {
            let number = |name: &str| guard.get(name).and_then(|v| v.as_u64());
            assert_eq!((number("repeats"), number("tokens")), (Some(repeats), Some(tokens)), "{options:?}");
        }
    }
    let run = ["--generate", "--prompt", "x", "--max-new", "1", "--model", model.path()];
    let unknown = output(&[&run[..], &["--loop-guard", "8,128"]].concat());
    let said = String::from_utf8_lossy(&unknown.stderr);
    assert!(!unknown.status.success() && said.contains("--loop-guard"), "{said}");
    for breaker in [
        &["--circuit-breaker"][..],
        &["--circuit-breaker-nic"],
        &["--circuit-breaker-repeat", "8"],
        &["--circuit-breaker-span", "128"],
        &["--circuit-breaker-nudges", "0"],
        &["--circuit-breaker-snapshot", "absent"],
    ] {
        let named = format!("{} has been retired", breaker[0]);
        for (mode, there, not_there) in [
            (&run[..], "ends at --max-new", "--loop-guard"),
            (&["--serve", "--mock-engine", "--model", model.path()], "--loop-guard 8,128", "--max-new"),
        ] {
            let result = output(&[breaker, mode].concat());
            let said = String::from_utf8_lossy(&result.stderr);
            assert!(!result.status.success() && said.contains(&named), "{breaker:?}: {said}");
            assert!(said.contains(there) && !said.contains(not_there), "{breaker:?}: {said}");
            assert!(said.contains("checked for NaN and infinity"), "{breaker:?}: {said}");
        }
    }
}

fn assert_mock_models(model: &Checkpoint, cmd: Command, expected: &[(&str, u64)]) {
    let parsed = mock_reply(model, cmd, "/v1/models");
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

/// Rows of a prompt are those of a server's requests, and their directory is there before a model loads.
#[test]
fn a_capture_of_prompt_rows_needs_a_server_and_its_directory() {
    let file = std::env::temp_dir().join(format!("gaudium-capture-file-{}", std::process::id()));
    std::fs::write(&file, b"kept").unwrap();
    let file_path = file.to_str().unwrap();
    let front = ["--tap-capture", file_path, "--tap-capture-tensors", "prompt_logits"];
    let model = Checkpoint::qwen3("capture-mode");
    assert_refused(&[&front[..], &["--serve", "--model", model.path(), "--mock-engine"]].concat(), "FAIL: --tap-capture /");
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    assert_refused(&[&front[..], &["--generate", "--prompt", "x", "--model", model.path(), "--h6", file_path]].concat(), "use them before --serve");
    assert_refused(&["--tap-capture", file_path, "--tap-capture-tensors", "steer_prompt", "--serve", "--model", model.path(), "--mock-engine"], "needs --steer");
    // what used to write such rows says that it does not
    let mut old = command(&[&front[..], &["--serve", "--model", model.path(), "--mock-engine"]].concat());
    let said = old.env("GAUDIUM_STEER_ROWS_DUMP", "/absent").env("GAUDIUM_PREFILL_LOGITS_DUMP", "").output().unwrap();
    let said = String::from_utf8_lossy(&said.stderr);
    assert!(said.contains("GAUDIUM_STEER_ROWS_DUMP is retired") && !said.contains("GAUDIUM_PREFILL_LOGITS_DUMP"), "{said}");
    assert_eq!(std::fs::read(&file).unwrap(), b"kept");
    std::fs::remove_file(&file).unwrap();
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

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn load_threads_defers_setup_validates_repeats_and_keeps_literal_values_data() {
    let dir = std::env::temp_dir().join(format!("gaudium-cli-load-threads-{}", std::process::id()));
    let path = dir.to_str().unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    // Genuine help requests with --load-threads succeed without installing global options.
    for args in [
        &["--load-threads", "4", "--help"][..],
        &["--load-threads", "4", "-h"],
        &["--load-threads", "4", "--load-threads", "8", "--help"],
        &["--load-threads", "4", "--generate", "--help"],
        &["--load-threads", "4", "--serve", "--help"],
        &["--load-threads", "4", "--serve", "--stop-limit", "320", "--stop-limit", "5", "--help"],
        &["--load-threads", "4", "--check-placement", path, "--serve", "--help"],
        &["--load-threads", "4", "--vision-suite", "absent", "--", "--help"],
    ] {
        assert_usage(&output(args), args);
        assert!(!dir.exists(), "help created {path} for {args:?}");
    }
    let version = output(&["--load-threads", "4", "--version"]);
    assert!(version.status.success(), "{version:?}");
    assert!(String::from_utf8_lossy(&version.stdout).starts_with("gaudium "));

    // Invalid and repeated values (including behind valid ones and alongside --stop-limit) are refused.
    for (args, by) in [
        (&["--load-threads"][..], "--load-threads needs"),
        (&["--load-threads", "4"], "unknown or incomplete command"),
        (&["--load-threads", "0", "--help"], "--load-threads expects 1 to 256"),
        (&["--load-threads", "257", "--help"], "--load-threads expects 1 to 256"),
        (&["--load-threads", "oops", "--help"], "--load-threads expects 1 to 256"),
        (&["--load-threads", "--help", "--generate"], "--load-threads expects 1 to 256"),
        (&["--load-threads", "4", "--load-threads", "oops", "--help"], "--load-threads expects 1 to 256"),
        (
            &["--load-threads", "4", "--check-placement", path, "--serve", "--stop-limit", "320", "--stop-limit", "oops"],
            "--stop-limit expects",
        ),
        (
            &["--load-threads", "4", "--serve", "--stop-limit", "320", "--stop-limit", "5", "--invalid-test-argument"],
            "unknown --serve flag",
        ),
    ] {
        let result = output(args);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(!result.status.success() && stderr.contains(by), "{args:?}: {:?} {stderr}", result.status);
        assert!(result.stdout.is_empty() && !dir.exists(), "{args:?} printed or created {path}");
    }

    // Literal option-shaped text stays data, never parsed as a front flag.
    for option in ["--prompt", "--system"] {
        let control = output(&["--generate", option, "hello", "--invalid-test-argument"]);
        let actual = output(&["--generate", option, "--load-threads", "--invalid-test-argument"]);
        assert_eq!(actual.status, control.status, "{option}");
        assert_eq!(actual.stdout, control.stdout, "{option}");
        assert_eq!(actual.stderr, control.stderr, "{option}");
    }
    assert_refused(&["--tokenize", "absent", "--load-threads"], "TOKENIZE FAIL");
    let suite_literal = output(&["--vision-suite", "absent", "--", "--prompt", "--load-threads"]);
    let suite_err = String::from_utf8_lossy(&suite_literal.stderr);
    assert_eq!(suite_literal.status.code(), Some(2), "{suite_err}");
    assert!(suite_err.contains("VISION SUITE FAIL") && !suite_err.contains("after --"), "{suite_err}");

    // Real command setup starts cleanly with --load-threads (and repeated valid values), even
    // when GAUDIUM_LOAD_THREADS in the environment is invalid and in mixed builds with panic guard.
    for args in [
        &["--load-threads", "4", "--tokenize", "absent", "hello"][..],
        &["--load-threads", "4", "--load-threads", "8", "--tokenize", "absent", "hello"],
    ] {
        let result = command(args).env("GAUDIUM_LOAD_THREADS", "oops").output().unwrap();
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(1), "{args:?}: {stderr}");
        assert!(stderr.contains("TOKENIZE FAIL"), "{args:?}: {stderr}");
    }
    // The retired option beside it is refused once setup runs, and creates nothing.
    let retired = output(&["--load-threads", "4", "--check-placement", path, "--tokenize", "absent", "hello"]);
    let retired_err = String::from_utf8_lossy(&retired.stderr);
    assert_eq!(retired.status.code(), Some(2), "{retired_err}");
    assert!(retired_err.contains("--check-placement has been retired") && !dir.exists(), "{retired_err}");
    // The vision suite hands its load threads on to every row, and takes no other global option
    // than those of its Direct children.
    let suite = output(&["--load-threads", "4", "--vision-suite", "absent"]);
    let suite_err = String::from_utf8_lossy(&suite.stderr);
    assert!(suite.status.code() == Some(2) && suite_err.starts_with("VISION SUITE FAIL"), "{suite_err}");
    let refused_fr = output(&["--load-threads", "4", "--flight-recorder", path, "--vision-suite", "absent"]);
    let refused_fr_err = String::from_utf8_lossy(&refused_fr.stderr);
    assert_eq!(refused_fr.status.code(), Some(2), "{refused_fr_err}");
    assert!(refused_fr_err.contains("--flight-recorder and its settings have been retired") && !dir.exists(), "{refused_fr_err}");
    let refused = output(&["--load-threads", "4", "--prompt-store", path, "--vision-suite", "absent"]);
    let refused_err = String::from_utf8_lossy(&refused.stderr);
    assert_eq!(refused.status.code(), Some(2), "{refused_err}");
    assert!(refused_err.contains("Direct --vision-suite supports only") && !dir.exists(), "{refused_err}");
}
