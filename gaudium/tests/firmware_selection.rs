//! Firmware selection must fail before opening a device. These process tests
//! intentionally use no model, driver, firmware or hardware.

use std::process::Command;

#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn a_standalone_direct_owner_takes_a_prompt_store_and_no_other_runtime_option() {
    let run = |front: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_gaudium"))
            .args(front)
            .args(["--generate", "--model", "/missing", "--kernels", "/missing", "--prompt", "x", "--q3-direct", "/missing"])
            .output()
            .unwrap();
        assert!(!out.status.success());
        String::from_utf8_lossy(&out.stderr).into_owned()
    };
    let store = ["--prompt-store", "/missing", "--prompt-save", "last", "--prompt-store-any-build"];
    let plain = run(&[]);
    assert!(plain.contains("/missing"), "{plain}");
    assert_eq!(run(&store), plain);
    assert!(run(&["--prefix-park-gb", "1"]).contains("--prefix-park-gb"));
    assert!(run(&store[2..4]).contains("--prompt-save needs --prompt-store"));
}

/// The mock engine opens no Direct owner, so it keeps the firmware and the other options that
/// stand before the command. The retired recipe build is refused before any of them takes effect.
#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn only_a_command_without_a_direct_owner_keeps_its_global_options() {
    let run = |front: &[&str], command: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_gaudium"))
            .env_remove("GAUDIUM_H6")
            .args(front)
            .args(command)
            .args(["--model", "missing-model", "--kernels", "missing"])
            .output()
            .unwrap();
        assert!(!out.status.success());
        String::from_utf8_lossy(&out.stderr).into_owned()
    };
    let firmware = ["--mme-firmware", "missing-image"];
    for command in [&["--serve"][..], &["--generate"], &["--embed", "x"]] {
        assert!(run(&firmware, command).contains("--mme-firmware is not used by Direct engines"), "{command:?}");
        for front in [&firmware[..], &["--no-comm-layer"]] {
            let retired = run(front, &[command, &["--build-cache"]].concat());
            assert!(retired.contains("--build-cache has been retired"), "{command:?} {retired}");
            assert!(!retired.contains("missing-image") && !retired.contains("communication layer off"), "{retired}");
        }
    }
    let mock = ["--embed", "x", "--mock-engine"];
    let read = run(&firmware, &mock);
    assert!(read.contains("--mme-firmware: read missing-image"), "{read}");
    let ran = run(&["--no-comm-layer"], &mock);
    assert!(!ran.contains("Direct") && ran.contains("communication layer off"), "{ran}");
}

/// Every Direct family takes `--weight-patch` before `--generate`, as the help says.
#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn a_direct_generation_takes_edited_weights() {
    let file = std::env::temp_dir().join(format!("gaudium-edit-{}.json", std::process::id()));
    std::fs::write(&file, r#"{"format":"gaudium-patch-1","name":"x","weights":[{"tensor":"norm.weight","op":"scale","value":1.02}]}"#).unwrap();
    let edit = ["--weight-patch", file.to_str().unwrap()];
    for direct in ["--g4-direct", "--ik2-direct", "--mg-direct", "--q3-direct", "--q4-direct"] {
        let run = |front: &[&str]| {
            let out = Command::new(env!("CARGO_BIN_EXE_gaudium"))
                .args(front)
                .args(["--generate", "--model", "/missing", "--kernels", "/missing", "--prompt", "x", direct, "/missing"])
                .output()
                .unwrap();
            assert!(!out.status.success());
            String::from_utf8_lossy(&out.stderr).into_owned()
        };
        let plain = run(&[]);
        assert!(plain.contains("/missing"), "{direct}: {plain}");
        assert_eq!(run(&edit), plain, "{direct}");
        // (a live edit needs a server)
        assert_ne!(run(&["--allow-runtime-patch", edit[1]]), plain, "{direct}");
    }
    std::fs::remove_file(file).unwrap();
}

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
    assert!(String::from_utf8_lossy(&out.stderr).contains("--mme-firmware is not used by Direct engines"));

    for (args, message) in [
        (vec!["--q4-step-prefill"], "--q4-step-prefill has been retired"),
        (vec!["--q4-direct", "x", "--q4-step-prefill"], "--q4-step-prefill has been retired"),
        (
            vec!["--q4-direct-nic", "/unused"],
            "no config.json or params.json in absent",
        ),
        (
            vec!["--q4-direct-plan", "token"],
            "no config.json or params.json in absent",
        ),
        (
            vec!["--q4-direct", "x", "--q4-direct", "x"],
            "duplicate --q4-direct",
        ),
        // Another plan keeps the one-row diagnostic engine, and says so beside a longer context.
        (
            vec!["--q4-direct", "x", "--q4-direct-g2r1", "reports", "--q4-direct-plan", "windowed", "--draft-model", "test=none"],
            "does not support --draft-model",
        ),
        (vec!["--q4-direct", "x", "--q4-direct-g2r1", "reports", "--q4-direct-plan", "windowed", "--parallel", "2"], "one lane"),
        (
            vec!["--q4-direct", "x", "--q4-direct-g2r1", "reports", "--q4-direct-plan", "windowed", "--max-ctx", "8192"],
            "a --q4-direct-plan or --q4-direct-g2r1 other than token with reports runs the diagnostic engine",
        ),
        (
            vec!["--q4-direct", "x", "--q4-direct-g2r1", "reports", "--q4-direct-plan", "windowed", "--precision", "test=fp8"],
            "requires BF16",
        ),
        // Otherwise a standalone server is routed like an alias: with or without a drafter, at a
        // long context and with images it gets as far as its files.
        (vec!["--q4-direct", "x", "--draft-model", "test=none"], "needs an H6 file"),
        (vec!["--q4-direct", "x", "--max-ctx", "1048576"], "needs an H6 file"),
        (vec!["--q4-direct", "x", "--q4-direct-g2r1", "reports", "--q4-direct-plan", "token"], "needs an H6 file"),
        // (the mock engine is planned like the card and never opens it)
        (vec!["--q4-direct", "x", "--mock-engine"], "needs an H6 file"),
        (
            vec!["--q4-direct", "x", "--model", "other=elsewhere"],
            "no config.json or params.json in absent",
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
fn buckets_flag_is_retired_without_staging_firmware() {
    let out = Command::new(env!("CARGO_BIN_EXE_gaudium"))
        .args(["--mme-buckets-v2", "--inspect-model", "missing-model"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("--mme-buckets-v2 has been retired"),
        "{stderr}"
    );
}

/// `--q4-nic-profile preflight-lanes` for the profile at `root`, as a server's start runs it.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn preflight_lanes(root: &std::path::Path) -> (Option<i32>, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_gaudium"))
        .env_remove("HABANA_SCAL_DEBUG_BIN_PATH")
        .env("SCAL_CFG_OVERRIDE_PATH", root.join("config.json"))
        .env("HABANA_SCAL_BIN_PATH", root.join("images"))
        .args(["--q4-nic-profile", "preflight-lanes"])
        .output()
        .unwrap();
    (out.status.code(), String::from_utf8_lossy(&out.stderr).into_owned())
}

/// The environment only names a profile: its files decide.
#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn lanes_preflight_reads_the_profile_the_environment_names() {
    let root = std::env::temp_dir().join(format!("gaudium-preflight-lanes-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let refused = |what: &str| {
        let (code, said) = preflight_lanes(&root);
        assert_eq!(code, Some(2), "{what}: {said}");
        for part in ["NIC PROFILE FAIL: ", "--q4-direct-nic", root.to_str().unwrap()] {
            assert!(said.contains(part), "{what}: {said}");
        }
    };
    refused("no directory");
    std::fs::create_dir_all(root.join("images")).unwrap();
    refused("an empty directory");
    std::fs::write(root.join("config.json"), "{}").unwrap();
    std::fs::write(root.join("images/eng_g2cf_mme.bin"), [0; 64]).unwrap();
    refused("a foreign patch and image");
    std::fs::remove_dir_all(&root).unwrap();
}

/// Needs a staged profile of this release, named by `SCAL_CFG_OVERRIDE_PATH` and `HABANA_SCAL_BIN_PATH`,
/// and the SDK it was staged on. It opens no card.
#[test]
#[ignore = "needs a staged profile of this release and the SDK"]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn lanes_preflight_takes_a_valid_profile_and_no_changed_copy() {
    let config = std::path::PathBuf::from(std::env::var_os("SCAL_CFG_OVERRIDE_PATH").expect("SCAL_CFG_OVERRIDE_PATH"));
    let root = config.parent().unwrap();
    let (code, said) = preflight_lanes(root);
    assert_eq!(code, Some(0), "{said}");

    let copy = std::env::temp_dir().canonicalize().unwrap().join(format!("gaudium-changed-profile-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&copy);
    assert!(Command::new("cp").arg("-a").arg(root).arg(&copy).status().unwrap().success());
    assert_eq!(preflight_lanes(&copy).0, Some(0), "the copy is as good as the profile");
    let patch = std::fs::read_to_string(copy.join("config.json")).unwrap();
    std::fs::write(copy.join("config.json"), format!("{patch} ")).unwrap();
    assert_eq!(preflight_lanes(&copy).0, Some(2), "a changed patch");
    std::fs::write(copy.join("config.json"), patch).unwrap();
    let image = copy.join("images/eng_g2cf_mme.bin");
    let mut bytes = std::fs::read(&image).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    std::fs::write(&image, bytes).unwrap();
    assert_eq!(preflight_lanes(&copy).0, Some(2), "a changed image");
    std::fs::remove_dir_all(&copy).unwrap();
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
            "no config.json or params.json in missing-model",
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

#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn direct_active_taps_need_a_private_profile_and_refuse_wave_controls() {
    for mode in ["--serve", "--generate"] {
        for (front, expected) in [
            (
                vec!["--context-radar"],
                "Direct NIC taps require --q4-direct-nic",
            ),
            (
                vec!["--mind-reader", "missing"],
                "Direct NIC taps require --q4-direct-nic",
            ),
            (
                vec!["--context-radar", "--nic-firmware", "missing"],
                "--nic-firmware is not used by Direct engines",
            ),
            (
                vec!["--busy-wait", "50", "--context-radar"],
                "Direct NIC taps require --q4-direct-nic",
            ),
            (
                vec!["--mme-firmware", "missing", "--context-radar"],
                "--mme-firmware is not used by Direct engines",
            ),
            (vec!["--steer", "missing"], "without global runtime options"),
        ] {
            let out = Command::new(env!("CARGO_BIN_EXE_gaudium"))
                .args(&front)
                .args([mode, "--q4-direct", "missing"])
                .output()
                .unwrap();
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert_eq!(out.status.code(), Some(2));
            assert!(stderr.contains(expected), "{front:?} {mode}: {stderr}");
        }
    }
}

#[test]
fn prompt_and_system_values_are_not_direct_selectors() {
    for flag in ["--prompt", "--system"] {
        let out = Command::new(env!("CARGO_BIN_EXE_gaudium"))
            .args([
                "--no-comm-layer",
                "--generate",
                flag,
                "--q4-direct",
                "--invalid-test-argument",
            ])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("unknown argument '--invalid-test-argument'"),
            "{stderr}"
        );
    }
}

#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn direct_radar_passes_only_the_serving_and_generation_tap_options() {
    let binary = env!("CARGO_BIN_EXE_gaudium");
    let profile = std::env::current_dir().unwrap();
    for (mode, args, expected) in [
        (
            "--serve",
            vec![
                "--model",
                "q4=missing",
                "--precision",
                "q4=bf16",
                "--no-vision",
                "--host",
                "127.0.0.1",
                "--port",
                "8099",
            ],
            "needs an H6 file",
        ),
        (
            "--generate",
            vec![
                "--model",
                "missing-q4-nic-test",
                "--precision",
                "bf16",
                "--chat",
                "--no-think",
                "--temperature",
                "0",
                "--seed",
                "0",
                "--max-new",
                "16",
                "--prompt",
                "synthetic",
                "--dump-tokens",
            ],
            "no config.json or params.json in missing-q4-nic-test",
        ),
    ] {
        let out = Command::new(binary)
            .args([
                "--context-radar",
                "--context-radar-layer",
                "31",
                mode,
                "--q4-direct-g2r1",
                "reports",
                "--q4-direct-plan",
                "token",
                "--q4-direct-nic",
            ])
            .arg(&profile)
            .args(["--kernels", "missing", "--max-ctx", "4096"])
            .args(args)
            .args(["--q4-direct", "absent-h6"])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && stderr.contains(expected),
            "{mode}: {stderr}"
        );
    }

    let out = Command::new(binary)
        .args([
            "--no-comm-layer",
            "--model",
            "missing",
            "--generate",
            "--q4-direct",
            "missing",
            "--kernels",
            "missing",
        ])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("requires --generate first"), "{stderr}");
}

#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn prompt_commit_checks_parsed_selectors_and_limits_no_lazy_alias() {
    let command = || {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_gaudium"));
        cmd.env("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", "1");
        cmd
    };
    let reject = |cmd: &mut Command, why: &str| {
        let out = cmd.output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && stderr.contains(why), "{cmd:?}: {stderr}");
    };
    reject(
        command().args([
            "--generate", "--model", "absent", "--kernels", "absent",
            "--prompt", "--q4-direct", "--system", "--draft-model",
        ]),
        "no config.json or params.json in absent",
    );
    reject(
        command().args([
            "--serve", "--model", "q=absent", "--kernels", "absent", "--draft-model", "q=none",
        ]),
        "no config.json or params.json in absent",
    );
    for (extra, selectors, expected) in [
        // The switch applies to every Direct Qwen4 alias and stops none: each selection reaches the
        // deliberately absent checkpoint. Lanes read their prompts in the same tiles (without
        // single-lane reader/plan selectors, which the multi-lane batch worker does not consume). The
        // mock engine takes any file for H6. Without one the start ends before it reads the switch.
        (vec!["--parallel", "a=2", "--parallel", "b=2"], false, "applies to: a, b\n"),
        (vec!["--parallel", "b=2"], false, "applies to: a, b\n"),
        // A one-lane alias takes it with or without a drafter, at any context: its verifier plans
        // the same prompt tiles.
        (vec!["--draft-model", "a=d", "--model-ctx", "b=1048576"], true, "applies to: a, b\n"),
        (vec!["--draft-model", "a=d", "--draft-model", "b=d", "--model-ctx", "a=1048576"], true, "applies to: a, b\n"),
        (vec!["--draft-model", "b=d"], true, "needs an H6 file"),
    ] {
        let h6 = if expected.contains("H6") { &["absent-h6"][..] } else { &["Cargo.toml", "--mock-engine"] };
        let mut cmd = command();
        cmd.args([
            "--serve", "--lazy", "--model", "a=missing",
            "--model", "b=missing", "--parallel", "1", "--max-ctx", "4096",
            "--q4-direct-model", "a", "--q4-direct-model", "b", "--kernels", "absent", "--q4-direct",
        ]).args(h6);
        if selectors {
            cmd.args(["--q4-direct-g2r1", "reports", "--q4-direct-plan", "token"]);
        }
        reject(cmd.args(extra), expected);
    }
}

/// The commit is the default, so only a value somebody set may stop a start without Qwen4 Direct.
#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn prompt_commit_by_default_stops_no_other_start() {
    const ENV: &str = "GAUDIUM_Q4_DIRECT_PREFILL_COMMIT";
    let run = |args: &[&str], value: Option<&str>| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_gaudium"));
        cmd.args(args).env_remove(ENV);
        if let Some(v) = value {
            cmd.env(ENV, v);
        }
        String::from_utf8_lossy(&cmd.output().unwrap().stderr).into_owned()
    };
    for args in [
        &["--generate", "--model", "absent", "--kernels", "absent", "--prompt", "x"][..],
        &["--serve", "--model", "q=absent", "--kernels", "absent"],
    ] {
        // (it goes on to the model, which is not there)
        for value in [None, Some("0")] {
            let stderr = run(args, value);
            assert!(!stderr.contains(ENV) && stderr.contains("absent"), "{args:?} {value:?}: {stderr}");
        }
        for (value, why) in [("1", "no config.json or params.json in absent"), ("2", "expects 0 or 1")] {
            let stderr = run(args, Some(value));
            assert!(stderr.contains(why), "{args:?} {value}: {stderr}");
        }
    }
    // the aliases it applies to are named as with 1
    let stderr = run(&[
        "--serve", "--lazy", "--model", "a=missing", "--parallel", "1", "--max-ctx", "4096",
        "--q4-direct", "Cargo.toml", "--mock-engine", "--q4-direct-model", "a", "--q4-direct-g2r1", "reports", "--q4-direct-plan", "token", "--kernels", "absent",
    ], None);
    assert!(stderr.contains("applies to: a\n"), "{stderr}");
}

#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn explicit_alias_refuses_bad_selections_and_unresolved_owners_before_open() {
    let profile = std::env::current_dir().unwrap();
    for flags in [["--ghost-drafts", "--serve"], ["--serve", "--ghost-drafts"]] {
        for (ids, selectors, why) in [
            (vec!["q4-direct"], true, "model 'second': no config.json or params.json in missing"),
            (vec!["missing"], true, "unknown or repeated"),
            (vec!["q4-direct", "q4-direct"], true, "unknown or repeated"),
            // An all-Direct service with a multi-lane alias fails closed when explicit
            // single-lane reader/plan flags are supplied, and reaches the H6 check without them.
            (vec!["second", "q4-direct"], true, "Qwen4 Direct batch"),
            (vec!["second", "q4-direct"], false, "needs an H6 file"),
        ] {
            let mut command = Command::new(env!("CARGO_BIN_EXE_gaudium"));
            command
                .args(["--no-comm-layer", "--context-radar"])
                .args(flags)
                .args([
                    "--model", "second=missing", "--model", "q4-direct=missing",
                    "--parallel", "2", "--max-ctx", "262144",
                    "--lazy", "--model-ctx", "q4-direct=4096", "--parallel", "q4-direct=1",
                    "--model-vision", "q4-direct=off", "--precision", "q4-direct=bf16",
                    "--q4-direct-nic",
                ])
                .arg(&profile);
            if selectors {
                command.args(["--q4-direct-g2r1", "reports", "--q4-direct-plan", "token"]);
            }
            for id in ids {
                command.args(["--q4-direct-model", id]);
            }
            let out = command
                .args(["--kernels", "missing", "--q4-direct", "missing-h6-alias-test"])
                .output()
                .unwrap();
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(!out.status.success() && stderr.contains(why), "{stderr}");
        }
    }
}

#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn standalone_dfusion_routes_every_direct_family_before_open() {
    for direct in ["--q3-direct", "--q4-direct", "--mg-direct"] {
        for draft in [false, true] {
            let mut cmd = Command::new(env!("CARGO_BIN_EXE_gaudium"));
            cmd.args([
                "--serve", "--lazy", "--model", "local=missing-target",
                "--kernels", "missing", "--max-ctx", "4096",
                "--dfusion-file", "missing-directory/test.dfusion",
                "--dfusion-threshold", "code=90%,prose=25%",
            ]);
            if draft {
                cmd.args(["--draft-model", "local=renamed-checkpoint"]);
            }
            let out = cmd.args([direct, "missing-h6-alias-test"]).output().unwrap();
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(!out.status.success(), "{direct} draft={draft}");
            assert!(stderr.contains(&format!("{direct}-model needs an H6 file")), "{stderr}");
        }
    }
}

#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn a_worker_never_starts_with_ordinary_standard_input() {
    let out = Command::new(env!("CARGO_BIN_EXE_gaudium"))
        .arg("--q4-direct-worker")
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("Direct worker:"));
}

/// The server can stop a load from here on, without a look at the worker's status.
#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn a_worker_says_first_that_it_can_be_stopped() {
    use std::io::{Read, Write};
    use std::os::unix::net::UnixStream;
    for worker in ["--q4-direct-worker", "--q3-direct-batch-worker", "--mg-direct-worker"] {
        let (mut ours, theirs) = UnixStream::pair().unwrap();
        let mut child = Command::new(env!("CARGO_BIN_EXE_gaudium"))
            .arg(worker)
            .stdin(std::os::fd::OwnedFd::from(theirs))
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let mut word = [0u8; 5];
        ours.read_exact(&mut word).unwrap();
        assert_eq!((word[0], &word[1..]), (0xa5, &std::process::id().to_le_bytes()[..]), "{worker}");
        let status = std::fs::read_to_string(format!("/proc/{}/status", child.id())).unwrap();
        let caught = status.lines().find_map(|l| l.strip_prefix("SigCgt:")).unwrap();
        assert_eq!(u64::from_str_radix(caught.trim(), 16).unwrap() >> 14 & 1, 1, "{worker}: it said so without a handler");
        // (no code of an open frame: the worker leaves before it looks at a card)
        let _ = ours.write_all(&[0xff]);
        drop(ours);
        assert_eq!(child.wait().unwrap().code(), Some(2), "{worker}");
    }
}

#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn observatory_refuses_missing_profiles_and_incompatible_modes_before_open() {
    for (args, expected) in [
        (vec!["--observatory", "--serve", "--q4-direct", "missing"], "Direct NIC taps require --q4-direct-nic"),
        (vec!["--observatory-trace", "capture", "--generate", "--q3-direct", "missing"], "Direct NIC taps require --direct-nic"),
        (vec!["--observatory", "--serve", "--mg-direct", "missing"], "Direct NIC taps require --direct-nic"),
        (vec!["--observatory", "--generate"], "use --observatory before --serve"),
        (vec!["--observatory-trace", "capture", "--serve"], "use --observatory before --serve"),
        (vec!["--observatory", "--serve", "--model", "test=missing", "--kernels", "missing"], "no config.json or params.json in missing"),
        (vec!["--observatory-trace", "capture", "--generate", "--model", "missing", "--prompt", "test", "--kernels", "missing"], "no config.json or params.json in missing"),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_gaudium")).args(&args).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && err.contains(expected), "{args:?} {err}");
    }
}

#[test]
fn observatory_report_reads_a_browser_export_without_opening_the_card() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../ui/observatory/replay.json");
    let out = Command::new(env!("CARGO_BIN_EXE_gaudium"))
        .arg("--observatory-report").arg(path).arg("20").output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let report = gaudium::json::parse_json(std::str::from_utf8(&out.stdout).unwrap()).unwrap();
    assert_eq!(report.get("schema").unwrap().as_str(), Some("gaudium.observatory.report.v1"));
    for run in report.get("runs").unwrap().as_array().unwrap() {
        assert_eq!(run.get("layer_filter").unwrap().as_u64(), Some(20));
    }
}
