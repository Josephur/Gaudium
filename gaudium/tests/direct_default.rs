//! Resolve real modes from a tiny, valid config. There are no weights,
//! authenticated deployments or device handles in these tests.
use gaudium::server::{complete_direct_selection, ModelSpecEntry};
use std::path::PathBuf;
use std::process::Command;

struct Checkpoint(PathBuf);

impl Checkpoint {
    fn new(label: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("direct-{label}-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{
            "model_type":"qwen3", "architectures":["Qwen3ForCausalLM"],
            "hidden_size":1024, "intermediate_size":3072, "vocab_size":151936,
            "num_hidden_layers":28, "num_attention_heads":16,
            "num_key_value_heads":8, "head_dim":128
        }"#,
        )
        .unwrap();
        Self(dir)
    }

    fn reject(&self, args: &[&str], env: &[(&str, &str)]) -> String {
        let out = Command::new(env!("CARGO_BIN_EXE_gaudium"))
            .env_remove("GAUDIUM_H6")
            .env_remove("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT")
            .env_remove("GAUDIUM_QUEUE_CONFIG")
            .env("GAUDIUM_MODEL", &self.0)
            .env("GAUDIUM_KERNELS", self.0.join("missing-kernels"))
            .envs(env.iter().copied())
            .args(args)
            .output()
            .unwrap();
        assert!(!out.status.success(), "{args:?}");
        String::from_utf8(out.stderr).unwrap()
    }
}

impl Drop for Checkpoint {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn each_live_mode_needs_a_direct_deployment_and_never_falls_back() {
    let c = Checkpoint::new("modes");
    for args in [
        &["--generate", "--prompt", "--q4-direct"][..],
        &["--serve", "--lazy"],
        &["--embed", "hello"],
        &["--fp8-calibrate"],
    ] {
        for env in [&[][..], &[("GAUDIUM_H6", "")]] {
            let why = c.reject(args, env);
            assert!(
                why.contains("needs an H6 file") && why.contains("--q3-direct"),
                "{args:?} {why}"
            );
        }
    }
}

#[test]
fn common_path_and_family_flag_agree_on_the_same_checkpoint() {
    let c = Checkpoint::new("selection");
    let missing = c.0.join("missing-h6");
    let h6 = missing.to_str().unwrap();
    for mode in ["--generate", "--embed", "--serve"] {
        let mut args = vec![mode];
        if mode == "--generate" {
            args.extend(["--prompt", "text"]);
        } else if mode == "--embed" {
            args.push("text");
        }
        let automatic = c.reject(&args, &[("GAUDIUM_H6", h6)]);
        args.extend(["--h6", h6]);
        let common = c.reject(&args, &[]);
        assert_eq!(automatic, common, "{mode}");
        let n = args.len();
        args[n - 2] = "--q3-direct";
        if mode == "--serve" {
            args.extend([
                "--q3-direct-model",
                c.0.file_name().unwrap().to_str().unwrap(),
            ]);
        }
        assert_eq!(common, c.reject(&args, &[]), "{mode}");
        assert!(
            common.contains(if mode == "--serve" {
                "needs an H6 file"
            } else {
                "tokenizer"
            }),
            "{common}"
        );
    }
}

#[test]
fn invalid_explicit_choices_cannot_override_the_checkpoint() {
    let c = Checkpoint::new("conflict");
    for (args, why) in [
        (
            &["--generate", "--g4-direct", "coeff"][..],
            "conflicts with the checkpoint",
        ),
        (
            &["--generate", "--q3-direct", "a", "--nemochonk-direct", "b"],
            "only one Direct backend",
        ),
        (
            &["--generate", "--h6", "a", "--q3-direct", "b"],
            "only one Direct backend",
        ),
        (&["--generate", "--h6", "a", "--h6", "b"], "duplicate --h6"),
        (
            &["--generate", "--h6", "a", "--q4-direct-nic", "/unused"],
            "--q4-direct-nic requires",
        ),
        (&["--generate", "--h6", "a", "--spec", "mtp"], "#784"),
        (&["--kv-calibrate"], "#785"),
        (&["--generate", "--q4-step-prefill"], "retired"),
    ] {
        let msg = c.reject(args, &[]);
        assert!(msg.contains(why), "{args:?} {msg}");
    }
    for mode in ["--generate", "--serve"] {
        let msg = c.reject(
            &[mode, "--h6", "file"],
            &[("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", "1")],
        );
        assert!(msg.contains("requires a Qwen4 Direct model"), "{msg}");
    }
}

#[test]
fn route_each_alias_once_even_for_two_ids_pointing_to_one_checkpoint() {
    let c = Checkpoint::new("aliases");
    let image = c.0.join("image");
    std::fs::create_dir(&image).unwrap();
    std::fs::write(image.join("model_index.json"), "{}").unwrap();
    let models = [
        ModelSpecEntry {
            id: "q4-looking-name".into(),
            dir: c.0.clone(),
        },
        ModelSpecEntry {
            id: "other".into(),
            dir: c.0.clone(),
        },
        ModelSpecEntry {
            id: "picture".into(),
            dir: image,
        },
    ];
    let mut groups: [Vec<String>; 6] = Default::default();
    groups[0].push("other".into());
    complete_direct_selection(&models, &mut groups).unwrap();
    assert_eq!(groups[0], ["other", "q4-looking-name"]);
    assert!(groups[1..].iter().all(Vec::is_empty));
    groups[2].push("other".into());
    assert!(complete_direct_selection(&models, &mut groups).is_err());
    groups[2][0] = "unknown".into();
    assert!(complete_direct_selection(&models, &mut groups).is_err());
}

#[test]
fn only_a_parsed_profile_authorizes_a_tap() {
    let c = Checkpoint::new("profiles");
    for mode in ["--serve", "--generate"] {
        for path in ["--h6", "--q3-direct"] {
            let msg = c.reject(&["--context-radar", mode, path, "--direct-nic"], &[]);
            assert!(
                msg.contains("Direct NIC taps require --direct-nic"),
                "{mode} {path} {msg}"
            );
        }
    }
    for flag in ["--prompt", "--system"] {
        let msg = c.reject(
            &[
                "--context-radar",
                "--generate",
                "--h6",
                "file",
                flag,
                "--q4-direct-nic",
            ],
            &[],
        );
        assert!(
            msg.contains("Direct NIC taps require --direct-nic"),
            "{msg}"
        );
    }
}

#[test]
fn global_options_a_direct_load_does_not_take_are_refused_with_every_selector() {
    let c = Checkpoint::new("front");
    // (the calibration identifies the checkpoint by its weight files first)
    std::fs::write(c.0.join("model.safetensors"), b"test").unwrap();
    let placement = c.0.join("placement");
    let front = ["--check-placement", placement.to_str().unwrap()];
    for mode in ["--generate", "--serve", "--embed", "--fp8-calibrate"] {
        for selector in ["--h6", "--q3-direct"] {
            let args = [&front[..], &[mode, selector, "file"]].concat();
            let msg = c.reject(&args, &[]);
            assert!(msg.contains("without global runtime options"), "{args:?} {msg}");
            // (an owner that only the checkpoint names is known after the global options)
            let inferred = selector == "--h6" && matches!(mode, "--generate" | "--serve");
            assert_eq!(placement.exists(), inferred, "{args:?}");
            if inferred {
                std::fs::remove_dir_all(&placement).unwrap();
            }
        }
        // the threads of the weight load are taken by every one of them
        if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            let msg = c.reject(&["--load-threads", "4", mode], &[]);
            assert!(msg.contains("needs an H6 file"), "{mode} {msg}");
        }
    }
    // a selector that does not fit the checkpoint is refused before the options take effect
    for (flag, why) in [
        ("--g4-direct", "conflicts with the checkpoint"),
        ("--ik2-direct", "no FP8 activation scale collector"),
    ] {
        let msg = c.reject(&[&front[..], &["--fp8-calibrate", flag, "file"]].concat(), &[]);
        assert!(msg.contains(why) && !placement.exists(), "{flag} {msg}");
    }
}
