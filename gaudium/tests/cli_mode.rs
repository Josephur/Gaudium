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
    for args in [vec!["--model", "--serve"], vec!["--nonexistent-command"]] {
        let result = output(&args);
        assert_eq!(result.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&result.stderr).contains("unknown or incomplete command"));
    }
}
