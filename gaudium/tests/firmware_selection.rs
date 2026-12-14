//! Firmware selection must fail before opening a device. These process tests
//! intentionally use no model, driver, firmware or hardware.

use std::process::Command;

#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn comparison_servers_reject_incompatible_options_before_model_or_card_access() {
    let out = Command::new(env!("CARGO_BIN_EXE_gaudium"))
        .args([
            "--mme-firmware",
            "missing",
            "--serve",
            "--q4-direct",
            "missing",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("without global runtime options"));

    for (args, message) in [
        (
            vec!["--q4-direct", "x", "--q4-step-prefill"],
            "does not support --q4-step-prefill",
        ),
        (
            vec!["--q4-step-prefill", "--q4-step-prefill"],
            "duplicate --q4-step-prefill",
        ),
        (
            vec!["--q4-step-prefill", "--parallel", "2"],
            "one lane",
        ),
        (
            vec!["--q4-step-prefill", "--max-ctx", "8192"],
            "context 4096",
        ),
        (
            vec!["--q4-step-prefill", "--draft-model", "test=mtp"],
            "does not support --draft-model",
        ),
        (
            vec!["--q4-step-prefill", "--precision", "test=fp8"],
            "requires BF16",
        ),
        (
            vec!["--q4-step-prefill", "--model", "other=elsewhere"],
            "requires one Qwen4",
        ),
        (
            vec!["--q4-step-prefill"],
            "requires --mme-firmware and --mme-buckets-v2",
        ),
        (
            vec!["--q4-direct-nic", "/unused"],
            "server options require --q4-direct",
        ),
        (
            vec!["--q4-direct-plan", "token"],
            "server options require --q4-direct",
        ),
        (
            vec!["--q4-direct", "x", "--q4-direct", "x"],
            "duplicate --q4-direct",
        ),
        (
            vec!["--q4-direct", "x", "--draft-model", "test=none"],
            "does not support --draft-model",
        ),
        (vec!["--q4-direct", "x", "--parallel", "2"], "one lane"),
        (
            vec!["--q4-direct", "x", "--max-ctx", "8192"],
            "context 4096",
        ),
        (
            vec!["--q4-direct", "x", "--precision", "test=fp8"],
            "requires BF16",
        ),
        (
            vec!["--q4-direct", "x", "--model", "other=elsewhere"],
            "requires one Qwen4",
        ),
        (
            vec!["--q4-direct", "x", "--mock-engine"],
            "does not support --mock-engine",
        ),
        (
            vec!["--q4-direct", "x", "--q4-direct-plan", "token"],
            "needs --q4-direct-g2r1 reports",
        ),
        (vec!["--q4-direct", "absent-h6"], "needs an H6 file"),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_gaudium"))
            .args([
                "--serve",
                "--model",
                "test=absent",
                "--kernels",
                "absent",
                "--max-ctx",
                "4096",
            ])
            .args(&args)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && stderr.contains(message),
            "{args:?} {stderr}"
        );
    }
}

#[test]
fn debug_search_path_cannot_override_a_staged_mme_image() {
    for path in ["", "alternate-images"] {
        let out = Command::new(env!("CARGO_BIN_EXE_gaudium"))
            .env("HABANA_SCAL_DEBUG_BIN_PATH", path)
            .args([
                "--mme-firmware",
                "missing-image",
                "--inspect-model",
                "missing-model",
            ])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2));
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("unset HABANA_SCAL_DEBUG_BIN_PATH"),
            "{stderr}"
        );
    }
}

#[test]
fn buckets_cannot_silently_use_stock_firmware() {
    let out = Command::new(env!("CARGO_BIN_EXE_gaudium"))
        .args(["--mme-buckets-v2", "--inspect-model", "missing-model"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("--mme-buckets-v2 requires --mme-firmware"),
        "{stderr}"
    );
}

#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn direct_nic_discovery_is_explicit_and_cannot_start_via_wave() {
    for (args, message) in [
        (
            vec!["--q4-nic-profile", "probe", "dir"],
            "see --help for --q4-nic-profile",
        ),
        (
            vec!["--generate", "--q4-direct-nic", "relative"],
            "--q4-direct-nic requires one absolute deployment directory",
        ),
        (
            vec![
                "--generate",
                "--model",
                "missing-model",
                "--kernels",
                "missing-kernels",
                "--prompt",
                "test",
                "--q4-direct-nic",
                "/unused",
            ],
            "--q4-direct-nic requires --q4-direct",
        ),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_gaudium"))
            .args(args)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && stderr.contains(message),
            "{stderr}"
        );
    }
}
