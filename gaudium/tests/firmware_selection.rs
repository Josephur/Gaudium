//! Firmware selection must fail before opening a device. These process tests
//! intentionally use no model, driver, firmware or hardware.

use std::process::Command;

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
