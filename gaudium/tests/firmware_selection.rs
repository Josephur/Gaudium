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
