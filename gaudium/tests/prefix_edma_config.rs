use std::process::Command;

#[test]
fn communication_off_disables_requested_prefix_edma() {
    for (global_flags, sdk_off, expected_warning) in [
        (&["--no-comm-layer"][..], false, true),
        (&[][..], true, true),
        (&[][..], false, false),
    ] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_gaudium"));
        command
            .env("GAUDIUM_PREFIX_EDMA", "1")
            .env("ENABLE_EXPERIMENTAL_FLAGS", "true")
            .env(
                "INIT_HCCL_ON_ACQUIRE",
                if sdk_off { "false" } else { "true" },
            )
            .args(global_flags)
            .args(["--inspect-model", "/dev/null"]);

        let output = command
            .output()
            .expect("run Gaudium without opening a card");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            stderr.contains("warning: GAUDIUM_PREFIX_EDMA=1 ignored"),
            expected_warning,
            "{stderr}"
        );
    }
}
