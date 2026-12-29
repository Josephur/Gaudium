//! Only the command selects the mode. Prompt text is data, even when it
//! names another command. Stop at an unknown option before any model load.
//! A command is named where its own parser reads an option, so options may
//! stand before it. Help reads no input, writes no file and sets nothing up.
use std::process::{Command, Stdio};

fn command(args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_gaudium"));
    command
        .args(args)
        .env_remove("GAUDIUM_MODEL")
        .env_remove("GAUDIUM_KERNELS")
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
        (&["--check-placement", path, "--serve", "--build-cache", "--dfusion-file", "head"], "DFusion needs a live generation engine"),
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
    // A complete set of DFusion options passes. Serving still needs its
    // kernels before setup, while generation proceeds to read the prompt.
    let whole = ["--dfusion-file", "absent", "--dfusion-max-rank", "64", "--dfusion-rank", "48", "--dfusion-sensor", "mW:absent", "--dfusion-power", "30W"];
    for (mode, rest, by) in [
        ("--generate", &["--prompt-file", "absent"][..], "GENERATE FAIL: read --prompt-file absent"),
        ("--serve", &[], "missing --kernels"),
    ] {
        let args = [&["--check-placement", path, mode][..], &whole[..], rest].concat();
        let result = output(&args);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(!result.status.success() && stderr.contains(by), "{args:?}: {:?} {stderr}", result.status);
        assert!(!stderr.contains("DFusion"), "{args:?}: {stderr}");
        if mode == "--serve" {
            assert!(!dir.exists());
        } else {
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }
}

#[test]
fn serve_checks_kernels_and_queue_before_profile_and_global_setup() {
    let dir = std::env::temp_dir().join(format!("gaudium-cli-preflight-{}", std::process::id()));
    let path = dir.to_str().unwrap();
    let args = ["--check-placement", path, "--serve", "--model", "m=absent", "--profile-steps", "0-1"];
    assert_refused(&args, "missing --kernels");
    assert!(!dir.exists());
    let mut queued = args.to_vec();
    queued.extend(["--kernels", "absent", "--card-queue", "unused", "--idle-park", "1"]);
    assert_refused(&queued, "--idle-park and --card-queue do not go together");
    assert!(!dir.exists());
}

#[test]
fn the_direct_guard_reads_options_and_never_their_values() {
    let dir = std::env::temp_dir().join(format!("gaudium-cli-direct-{}", std::process::id()));
    let path = dir.to_str().unwrap();
    // a Direct engine under a global option that is not its own is refused before that option
    // takes effect, whatever the values of the other options spell
    for args in [
        &["--check-placement", path, "--serve", "--q3-direct", "absent", "--model", "local=absent", "--api-key", "--q3-direct-model"][..],
        &["--check-placement", path, "--serve", "--kernels", "absent", "--q3-direct", "absent", "--host", "--q4-direct-model"],
        &["--check-placement", path, "--serve", "--kernels", "absent", "--q3-direct", "absent", "--model", "local=absent"],
        &["--check-placement", path, "--generate", "--q3-direct", "absent", "--system", "--q3-direct-model"],
        &["--check-placement", path, "--embed", "--q3-direct", "absent", "--prompt", "hello"],
        &["--check-placement", path, "--model", "absent", "--embed", "--q3-direct", "absent"],
    ] {
        let result = output(args);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(2), "{args:?}: {stderr}");
        assert!(stderr.contains("FAIL: Direct-SCAL requires"), "{args:?}: {stderr}");
        assert!(!dir.exists(), "{args:?} created {path}");
    }
    // and the value of an option names no Direct engine: the global option takes effect
    for args in [
        &["--check-placement", path, "--embed", "--prompt", "--q3-direct"][..],
        &["--check-placement", path, "--generate", "--system", "--q4-direct", "--prompt-file", "absent"],
    ] {
        let result = output(args);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(1), "{args:?}: {stderr}");
        assert!(!stderr.contains("Direct-SCAL"), "{args:?}: {stderr}");
        assert!(dir.is_dir(), "{args:?}: the global option did not take effect");
        std::fs::remove_dir_all(&dir).unwrap();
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
    assert!(String::from_utf8_lossy(&control.stderr).contains("tokenizer"), "{control:?}");

    let mut args = vec!["--load-threads", "4"];
    args.extend(generate);
    let with_threads = output(&args);
    assert_eq!(with_threads.status, control.status, "{with_threads:?}");
    assert_eq!(with_threads.stderr, control.stderr);

    args.splice(2..2, ["--check-placement", placement.to_str().unwrap()]);
    let refused = output(&args);
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert_eq!(refused.status.code(), Some(2), "{stderr}");
    assert!(stderr.contains("FAIL: Direct-SCAL requires"), "{stderr}");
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

    let mut args = front.to_vec();
    args.extend(calibrate);
    args.extend(["--check", path]);
    assert_refused(&args, "read --check");
    assert!(!placement.exists() && !table.exists());

    std::fs::remove_dir(&dir).unwrap();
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
            "--dry-run",
            "--trim-cache",
            "--help",
        ],
        &["--check-placement", path, "--inspect-model", "absent", "--help"],
        &["--check-placement", path, "--probe-copy", "1", "--help"],
        &["--check-placement", path, "--host", "localhost", "--serve", "--help"],
        &["--check-placement", path, "--chat", "--generate", "--help"],
        &["--check-placement", path, "--make-cert", path, "--help"],
        &["--check-placement", path, "--vision-suite", "absent", "--out", path, "--help"],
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
fn cache_maintenance_accepts_options_before_the_command() {
    let dir = std::env::temp_dir().join(format!("gaudium-cli-trim-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let result = output(&[
        "--dry-run",
        "--trim-cache",
        "--cache-dir",
        dir.to_str().unwrap(),
        "--cache-max-gb",
        "1",
    ]);
    std::fs::remove_dir(&dir).unwrap();
    assert!(result.status.success(), "{result:?}");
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
    let started = command(&["--load-threads", "4", "--check-placement", path, "--tokenize", "absent", "hello"])
        .output()
        .unwrap();
    let started_err = String::from_utf8_lossy(&started.stderr);
    assert_eq!(started.status.code(), Some(1), "{started_err}");
    assert!(started_err.contains("TOKENIZE FAIL") && dir.is_dir(), "{started_err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Exercise the actual command entry and socket, including the CPU-host
/// case. A loadable library without synInitialize stops library discovery
/// before any SDK installation on this machine can be used.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[test]
fn workspace_probe_reports_unavailable_synapse_before_cli_setup() {
    use std::{io::Read, os::{fd::OwnedFd, unix::net::UnixStream}};
    let (mut parent, child) = UnixStream::pair().unwrap();
    let result = command(&[gaudium::engine::qwen4::workspace::WORKER])
        .env("GAUDIUM_RECIPE_CACHE", ".")
        .env("GAUDIUM_SYNAPSE_LIB", "libc.so.6")
        .stdin(Stdio::from(OwnedFd::from(child)))
        .output().unwrap();
    assert!(result.status.success(), "{result:?}");
    let mut reply = Vec::new();
    parent.read_to_end(&mut reply).unwrap();
    assert_eq!(reply, [0]);
}
