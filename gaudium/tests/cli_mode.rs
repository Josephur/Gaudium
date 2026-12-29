//! Only the command selects the mode. Prompt text is data, even when it
//! names another command. Stop at an unknown option before any model load.
use std::process::Command;

fn output(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_gaudium"))
        .args(args)
        .env_remove("GAUDIUM_MODEL")
        .env_remove("GAUDIUM_KERNELS")
        .env_remove("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT")
        .output()
        .unwrap()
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
    ] {
        let result = output(args);
        assert!(result.status.success());
        assert!(String::from_utf8_lossy(&result.stdout).contains("Usage:"));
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
            "--dry-run",
            "--trim-cache",
            "--help",
        ],
    ] {
        let result = output(args);
        assert!(result.status.success(), "{args:?} {result:?}");
        assert!(String::from_utf8_lossy(&result.stdout).contains("Usage:"));
        assert!(!dir.exists(), "help created {path} for {args:?}");
    }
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
