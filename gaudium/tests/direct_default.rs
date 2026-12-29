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

    /// Build a subprocess command isolated from host device/control-node discovery and
    /// inherited serving environment variables using a nonexistent fixture path.
    fn isolated_command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_gaudium"));
        cmd.env_remove("GAUDIUM_H6")
            .env_remove("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT")
            .env_remove("GAUDIUM_QUEUE_CONFIG")
            .env_remove("GAUDIUM_MODEL_REGISTRY")
            .env_remove("GAUDIUM_CARDS")
            .env_remove("IG_PCI")
            .env_remove("GAUDIUM_CARD_LAUNCH")
            .env_remove("GAUDI_CARD_ACCEL_INDEX")
            .env("GAUDIUM_CARD_CONTROL", self.0.join("missing-card-control"))
            .env("GAUDIUM_KERNELS", self.0.join("missing-kernels"));
        cmd
    }

    fn reject(&self, args: &[&str], env: &[(&str, &str)]) -> String {
        let out = self
            .isolated_command()
            .env("GAUDIUM_MODEL", &self.0)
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
        &["run", "--prompt", "--q4-direct"],
        &["serve", "--lazy"],
        &["embed", "--prompt", "hello"],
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
    for mode in ["--generate", "--embed", "--serve", "run", "embed", "serve"] {
        let mut args = vec![mode];
        let serves = mode.ends_with("serve");
        if mode == "--embed" {
            args.push("text");
        } else if !serves {
            args.extend(["--prompt", "text"]);
        }
        let automatic = c.reject(&args, &[("GAUDIUM_H6", h6)]);
        args.extend(["--h6", h6]);
        let common = c.reject(&args, &[]);
        assert_eq!(automatic, common, "{mode}");
        let n = args.len();
        args[n - 2] = "--q3-direct";
        if serves {
            args.extend([
                "--q3-direct-model",
                c.0.file_name().unwrap().to_str().unwrap(),
            ]);
        }
        assert_eq!(common, c.reject(&args, &[]), "{mode}");
        assert!(
            common.contains(if serves {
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
fn serve_registry_trial_validates_direct_owner_and_preserves_rollback() {
    let c = Checkpoint::new("reg-serve");
    let models = c.0.join("models");
    let reg = c.0.join("registry");
    let q3 = models.join("q3");
    let mg = models.join("glimmer");
    std::fs::create_dir_all(&q3).unwrap();
    std::fs::create_dir_all(&mg).unwrap();
    std::fs::create_dir_all(&reg).unwrap();
    std::fs::write(reg.join("roots"), models.to_str().unwrap()).unwrap();
    std::fs::copy(c.0.join("config.json"), q3.join("config.json")).unwrap();
    std::fs::write(
        mg.join("config.json"),
        r#"{
            "architectures": ["Gemma4ForConditionalGeneration"],
            "model_type": "gemma4",
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": 5376,
                "intermediate_size": 21504,
                "vocab_size": 262144,
                "num_hidden_layers": 6,
                "num_attention_heads": 32,
                "num_key_value_heads": 16,
                "num_global_key_value_heads": 4,
                "head_dim": 256,
                "global_head_dim": 512,
                "sliding_window": 1024,
                "max_position_embeddings": 262144,
                "rms_norm_eps": 1e-6,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
            }
        }"#,
    )
    .unwrap();
    let tok = gaudium::tokenizer::test_tokenizer_json(&[("<|endoftext|>", true)]);
    for dir in [&q3, &mg] {
        std::fs::write(dir.join("tokenizer.json"), &tok).unwrap();
        std::fs::write(dir.join("model.safetensors"), [2, 0, 0, 0, 0, 0, 0, 0, b'{', b'}']).unwrap();
    }
    let h6 = c.0.join("q3.h6");
    std::fs::write(&h6, b"h6").unwrap();

    // Conflicting explicit CLI assignment fails before touching pending registry state.
    let pending = reg.join("pending");
    let bad_trial = format!(
        r#"{{"id":"g4-trial","path":"{}","draft":"","context":4096}}"#,
        mg.display()
    );
    std::fs::write(&pending, format!("{bad_trial}\n")).unwrap();
    let conflict = c.reject(
        &[
            "--serve",
            "--lazy",
            "--model",
            &format!("q3={}", q3.display()),
            "--q4-direct",
            h6.to_str().unwrap(),
            "--q4-direct-model",
            "q3",
        ],
        &[("GAUDIUM_MODEL_REGISTRY", reg.to_str().unwrap())],
    );
    assert!(conflict.contains("conflicts with the checkpoint"), "{conflict}");
    assert!(pending.exists(), "conflicting CLI assignment must not consume pending trial");

    // Single-model --q3-direct with managed registry routes through the routed server,
    // rejects adding an unconfigured family (Gemma 4 without --h6 / GAUDIUM_H6),
    // and renames pending -> trial so the next start rolls back.
    let missing_h6 = c.reject(
        &[
            "--serve",
            "--lazy",
            "--model",
            &format!("q3={}", q3.display()),
            "--q3-direct",
            h6.to_str().unwrap(),
        ],
        &[("GAUDIUM_MODEL_REGISTRY", reg.to_str().unwrap())],
    );
    assert!(
        missing_h6.contains("Direct needs an H6 file") && missing_h6.contains("--g4-direct"),
        "{missing_h6}"
    );
    assert!(!pending.exists() && reg.join("trial").exists());

    // Common --h6 override reaches the newly added family while preserving --q3-direct on q3.
    let missing_common = c.0.join("missing-common.h6");
    std::fs::write(&pending, format!("{bad_trial}\n")).unwrap();
    let common_err = c.reject(
        &[
            "--serve",
            "--lazy",
            "--model",
            &format!("q3={}", q3.display()),
            "--q3-direct",
            h6.to_str().unwrap(),
            "--h6",
            missing_common.to_str().unwrap(),
        ],
        &[("GAUDIUM_MODEL_REGISTRY", reg.to_str().unwrap())],
    );
    assert!(
        common_err.contains("--g4-direct-model needs an H6 file"),
        "{common_err}"
    );
}

#[test]
fn serve_registry_only_startup_routes_persisted_aliases_through_direct() {
    let c = Checkpoint::new("reg-only");
    let models = c.0.join("models");
    let reg = c.0.join("registry");
    let q3 = models.join("q3");
    std::fs::create_dir_all(&q3).unwrap();
    std::fs::create_dir_all(&reg).unwrap();
    std::fs::write(reg.join("roots"), models.to_str().unwrap()).unwrap();
    std::fs::copy(c.0.join("config.json"), q3.join("config.json")).unwrap();
    let tok = gaudium::tokenizer::test_tokenizer_json(&[("<|endoftext|>", true)]);
    std::fs::write(q3.join("tokenizer.json"), &tok).unwrap();
    std::fs::write(q3.join("model.safetensors"), [2, 0, 0, 0, 0, 0, 0, 0, b'{', b'}']).unwrap();

    let reject_no_cli_model = |args: &[&str], env: &[(&str, &str)]| -> String {
        let out = c
            .isolated_command()
            .env_remove("GAUDIUM_MODEL")
            .env("GAUDIUM_MODEL_REGISTRY", &reg)
            .envs(env.iter().copied())
            .args(args)
            .output()
            .unwrap();
        assert!(!out.status.success(), "{args:?}");
        String::from_utf8(out.stderr).unwrap()
    };

    let line = format!(
        r#"{{"id":"reg-q3","path":"{}","draft":"","context":4096}}"#,
        q3.display()
    );
    let pending = reg.join("pending");

    // 1. Registry-only startup with no H6 rejects a pending text trial instead of skipping Direct.
    std::fs::write(&pending, format!("{line}\n")).unwrap();
    let no_h6 = reject_no_cli_model(&["--serve", "--lazy"], &[]);
    assert!(
        no_h6.contains("Direct needs an H6 file") && no_h6.contains("--q3-direct"),
        "{no_h6}"
    );
    assert!(!pending.exists() && reg.join("trial").exists());

    // 2. Registry-only startup with active text entry and no H6 skips the unowned entry
    // and never falls through to an unrouted live text server.
    std::fs::write(reg.join("active"), format!("{line}\n")).unwrap();
    let active_no_h6 = reject_no_cli_model(&["--serve", "--lazy"], &[]);
    assert!(
        active_no_h6.contains("at least one --model") && active_no_h6.contains("Direct needs an H6 file"),
        "{active_no_h6}"
    );

    // 3. Common --h6 flag and GAUDIUM_H6 env both reach registry-only Direct binding identically.
    let missing_h6 = c.0.join("missing-common.h6");
    std::fs::write(reg.join("active"), "").unwrap();
    std::fs::write(&pending, format!("{line}\n")).unwrap();
    let by_flag = reject_no_cli_model(
        &["--serve", "--lazy", "--h6", missing_h6.to_str().unwrap()],
        &[],
    );
    std::fs::write(&pending, format!("{line}\n")).unwrap();
    let by_env = reject_no_cli_model(
        &["--serve", "--lazy"],
        &[("GAUDIUM_H6", missing_h6.to_str().unwrap())],
    );
    assert!(by_flag.contains("--q3-direct-model needs an H6 file"), "{by_flag}");
    assert_eq!(by_flag, by_env);

    // 4. With a valid H6 file, a registry-only pending trial runs Direct admission
    // (rejecting non-multiple-of-4096 context before any card open).
    let valid_h6 = c.0.join("valid.h6");
    std::fs::write(&valid_h6, b"h6").unwrap();
    let bad_ctx_line = format!(
        r#"{{"id":"reg-q3","path":"{}","draft":"","context":2048}}"#,
        q3.display()
    );
    std::fs::write(&pending, format!("{bad_ctx_line}\n")).unwrap();
    let bad_ctx = reject_no_cli_model(
        &["--serve", "--lazy", "--h6", valid_h6.to_str().unwrap()],
        &[],
    );
    assert!(bad_ctx.contains("multiple of 4096"), "{bad_ctx}");

    // 5. An option for a name that neither the command line nor the registry has fails the
    // Direct start after the restore, before calibration, and promotes no trial. (The accepted
    // entry of this small checkpoint has no kernels, so the restore skips it.)
    let accepted = format!("{line}\n");
    std::fs::write(reg.join("active"), &accepted).unwrap();
    for mode in ["serve", "--serve"] {
        std::fs::write(&pending, &accepted).unwrap();
        let typo = reject_no_cli_model(
            &[mode, "--lazy", "--h6", valid_h6.to_str().unwrap(), "--model-ctx", "typo=4096"],
            &[],
        );
        assert!(typo.contains("unknown model alias 'typo'"), "{mode}: {typo}");
        assert!(!pending.exists() && reg.join("trial").exists());
        assert_eq!(std::fs::read_to_string(reg.join("active")).unwrap(), accepted);
    }
}

#[test]
fn serve_registry_rejects_two_card_embedding_and_invalid_cards_before_calibration() {
    let c = Checkpoint::new("reg-cards");
    let models = c.0.join("models");
    let reg = c.0.join("registry");
    let q3 = models.join("q3");
    let emb = models.join("q3-emb");
    std::fs::create_dir_all(&q3).unwrap();
    std::fs::create_dir_all(&emb).unwrap();
    std::fs::create_dir_all(&reg).unwrap();
    std::fs::write(reg.join("roots"), models.to_str().unwrap()).unwrap();
    let q3_cfg = std::fs::read_to_string(c.0.join("config.json")).unwrap();
    std::fs::write(q3.join("config.json"), &q3_cfg).unwrap();
    let emb_cfg = q3_cfg
        .replace("Qwen3ForCausalLM", "Qwen3VLForEmbedding")
        .replace(r#""model_type":"qwen3""#, r#""model_type":"qwen3vl""#);
    std::fs::write(emb.join("config.json"), emb_cfg).unwrap();
    let tok = gaudium::tokenizer::test_tokenizer_json(&[("<|endoftext|>", true)]);
    for dir in [&q3, &emb] {
        std::fs::write(dir.join("tokenizer.json"), &tok).unwrap();
        std::fs::write(dir.join("model.safetensors"), [2, 0, 0, 0, 0, 0, 0, 0, b'{', b'}']).unwrap();
    }
    let h6 = c.0.join("q3.h6");
    std::fs::write(&h6, b"h6").unwrap();

    let pending = reg.join("pending");
    let emb_line = format!(
        r#"{{"id":"emb-reg","path":"{}","draft":"","context":4096}}"#,
        emb.display()
    );
    std::fs::write(&pending, format!("{emb_line}\n")).unwrap();
    let two_card = c.reject(
        &[
            "--serve",
            "--lazy",
            "--model",
            &format!("q3={}", q3.display()),
            "--h6",
            h6.to_str().unwrap(),
            "--cards",
            "01:00.0,02:00.0",
        ],
        &[
            ("GAUDIUM_MODEL_REGISTRY", reg.to_str().unwrap()),
            ("GAUDIUM_CARD_LAUNCH", "true {pci}"),
        ],
    );
    assert!(
        two_card.contains("an embedding model runs on one card, not on the 2 of --cards"),
        "{two_card}"
    );
    assert!(!pending.exists() && reg.join("trial").exists());

    // Invalid per-alias card list is also rejected before calibration or card open.
    let q3_line = format!(
        r#"{{"id":"q3-reg","path":"{}","draft":"","context":4096}}"#,
        q3.display()
    );
    std::fs::write(&pending, format!("{q3_line}\n")).unwrap();
    let bad_cards = c.reject(
        &[
            "--serve",
            "--lazy",
            "--model",
            &format!("q3={}", q3.display()),
            "--h6",
            h6.to_str().unwrap(),
            "--cards",
            "q3-reg=not-a-pci",
        ],
        &[
            ("GAUDIUM_MODEL_REGISTRY", reg.to_str().unwrap()),
            ("GAUDIUM_CARD_LAUNCH", "true {pci}"),
        ],
    );
    assert!(bad_cards.contains("q3-reg"), "{bad_cards}");
    assert!(!pending.exists() && reg.join("trial").exists());
}

#[test]
fn serve_image_only_cli_startup_evaluates_registry_and_binds_direct_text_aliases() {
    let c = Checkpoint::new("reg-img-only");
    let models = c.0.join("models");
    let reg = c.0.join("registry");
    let img = models.join("img");
    let q3 = models.join("q3");
    std::fs::create_dir_all(&img).unwrap();
    std::fs::create_dir_all(&q3).unwrap();
    std::fs::create_dir_all(&reg).unwrap();
    std::fs::write(img.join("model_index.json"), "{}").unwrap();
    std::fs::write(reg.join("roots"), models.to_str().unwrap()).unwrap();
    std::fs::copy(c.0.join("config.json"), q3.join("config.json")).unwrap();
    let tok = gaudium::tokenizer::test_tokenizer_json(&[("<|endoftext|>", true)]);
    std::fs::write(q3.join("tokenizer.json"), &tok).unwrap();
    std::fs::write(q3.join("model.safetensors"), [2, 0, 0, 0, 0, 0, 0, 0, b'{', b'}']).unwrap();

    let reject_img_cli = |args: &[&str], env: &[(&str, &str)]| -> String {
        let out = c
            .isolated_command()
            .env_remove("GAUDIUM_MODEL")
            .env("GAUDIUM_MODEL_REGISTRY", &reg)
            .envs(env.iter().copied())
            .args(args)
            .output()
            .unwrap();
        assert!(!out.status.success(), "{args:?}");
        String::from_utf8(out.stderr).unwrap()
    };

    let img_arg = format!("pic={}", img.display());
    let q3_line = format!(
        r#"{{"id":"reg-q3","path":"{}","draft":"","context":4096}}"#,
        q3.display()
    );
    let pending = reg.join("pending");

    // 1. Image-only CLI startup under a managed registry must evaluate pending trials
    // instead of returning early through `images::serve`.
    std::fs::write(&pending, format!("{q3_line}\n")).unwrap();
    let no_h6 = reject_img_cli(&["--serve", "--lazy", "--model", &img_arg], &[]);
    assert!(
        no_h6.contains("Direct needs an H6 file") && no_h6.contains("--q3-direct"),
        "{no_h6}"
    );
    assert!(!pending.exists() && reg.join("trial").exists());

    // 2. Common --h6 override reaches the persisted text alias on image-only CLI startup.
    let missing_h6 = c.0.join("missing-common.h6");
    std::fs::write(&pending, format!("{q3_line}\n")).unwrap();
    let by_flag = reject_img_cli(
        &[
            "--serve",
            "--lazy",
            "--model",
            &img_arg,
            "--h6",
            missing_h6.to_str().unwrap(),
        ],
        &[],
    );
    assert!(by_flag.contains("--q3-direct-model needs an H6 file"), "{by_flag}");

    // 3. With a valid H6 file, Direct admission evaluates the persisted text alias
    // (rejecting non-multiple-of-4096 context before any card open).
    let valid_h6 = c.0.join("valid.h6");
    std::fs::write(&valid_h6, b"h6").unwrap();
    let bad_ctx_line = format!(
        r#"{{"id":"reg-q3","path":"{}","draft":"","context":2048}}"#,
        q3.display()
    );
    std::fs::write(&pending, format!("{bad_ctx_line}\n")).unwrap();
    let bad_ctx = reject_img_cli(
        &[
            "--serve",
            "--lazy",
            "--model",
            &img_arg,
            "--h6",
            valid_h6.to_str().unwrap(),
        ],
        &[],
    );
    assert!(bad_ctx.contains("multiple of 4096"), "{bad_ctx}");

    // 4. Managed image-only startup with an empty pending registry must not probe HBM
    // (even on a multi-control-node host without GAUDIUM_CARD_CONTROL) and must not
    // promote `pending` -> `active` when `images::serve` fails before binding its listener.
    let prior_active = "# prior accepted registry sentinel\n";
    std::fs::write(reg.join("active"), prior_active).unwrap();
    std::fs::write(&pending, "").unwrap();
    let occupied = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = occupied.local_addr().unwrap().port().to_string();
    let out = c
        .isolated_command()
        .env_remove("GAUDIUM_MODEL")
        .env_remove("GAUDIUM_CARD_CONTROL")
        .env_remove("GAUDIUM_KERNELS")
        .env("GAUDIUM_MODEL_REGISTRY", &reg)
        .args([
            "--serve",
            "--lazy",
            "--model",
            &img_arg,
            "--host",
            "127.0.0.1",
            "--port",
            &port,
        ])
        .output()
        .unwrap();
    drop(occupied);
    assert!(!out.status.success());
    let img_err = String::from_utf8(out.stderr).unwrap();
    assert!(
        !img_err.contains("GAUDIUM_CARD_CONTROL") && !img_err.contains("this machine has"),
        "empty managed image-only startup must not probe HBM: {img_err}"
    );
    assert!(!pending.exists() && reg.join("trial").exists());
    assert_eq!(
        std::fs::read_to_string(reg.join("active")).unwrap(),
        prior_active,
        "failed image fallback must not promote pending trial to active"
    );
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn serve_qwen4_diagnostic_plan_rejects_managed_registry_without_dropping_pending() {
    let c = Checkpoint::new("reg-q4-diag");
    let models = c.0.join("models");
    let reg = c.0.join("registry");
    let q4 = models.join("q4");
    let q3 = models.join("q3");
    std::fs::create_dir_all(&q4).unwrap();
    std::fs::create_dir_all(&q3).unwrap();
    std::fs::create_dir_all(&reg).unwrap();
    std::fs::write(reg.join("roots"), models.to_str().unwrap()).unwrap();
    std::fs::write(q4.join("config.json"), include_str!("data/qwen4-moe.json")).unwrap();
    std::fs::copy(c.0.join("config.json"), q3.join("config.json")).unwrap();
    let tok = gaudium::tokenizer::test_tokenizer_json(&[("<|endoftext|>", true)]);
    for dir in [&q4, &q3] {
        std::fs::write(dir.join("tokenizer.json"), &tok).unwrap();
        std::fs::write(dir.join("model.safetensors"), [2, 0, 0, 0, 0, 0, 0, 0, b'{', b'}']).unwrap();
    }
    let h6 = c.0.join("common.h6");
    std::fs::write(&h6, b"h6").unwrap();

    let pending = reg.join("pending");
    let q3_bad_ctx = format!(
        r#"{{"id":"reg-q3","path":"{}","draft":"","context":2048}}"#,
        q3.display()
    );
    let q4_arg = format!("q4={}", q4.display());
    let h6_str = h6.to_str().unwrap();
    let reg_str = reg.to_str().unwrap();

    // 1. Diagnostic `--q4-direct-plan windowed` / `--q4-direct-g2r1 parallel` with a managed
    // registry rejects early without bypassing restoration or consuming `pending`.
    for extra in [
        &["--h6", h6_str, "--q4-direct-plan", "windowed"][..],
        &["--q4-direct", h6_str, "--q4-direct-plan", "windowed"][..],
        &["--h6", h6_str, "--q4-direct-g2r1", "parallel"][..],
    ] {
        std::fs::write(&pending, format!("{q3_bad_ctx}\n")).unwrap();
        let mut args = vec!["--serve", "--lazy", "--model", &q4_arg, "--max-ctx", "4096"];
        args.extend_from_slice(extra);
        let msg = c.reject(&args, &[("GAUDIUM_MODEL_REGISTRY", reg_str)]);
        assert!(msg.contains("GAUDIUM_MODEL_REGISTRY"), "{extra:?}: {msg}");
        assert!(pending.exists(), "{extra:?} must not consume pending trial on early refusal");
    }

    // 2. Non-diagnostic `--q4-direct-g2r1 reports --q4-direct-plan token` routes through
    // managed restoration and runs real Direct preflight on the pending Qwen3 addition.
    std::fs::write(&pending, format!("{q3_bad_ctx}\n")).unwrap();
    let token_msg = c.reject(
        &[
            "--serve",
            "--lazy",
            "--model",
            &q4_arg,
            "--h6",
            h6_str,
            "--max-ctx",
            "4096",
            "--q4-direct-g2r1",
            "reports",
            "--q4-direct-plan",
            "token",
        ],
        &[("GAUDIUM_MODEL_REGISTRY", reg_str)],
    );
    assert!(token_msg.contains("multiple of 4096"), "{token_msg}");
    assert!(!pending.exists() && reg.join("trial").exists());

    // 3. Without a managed registry, `--q4-direct-plan windowed` still reaches standalone
    // diagnostic Qwen4 admission (never failing with the managed-registry guard).
    let unmanaged = c.reject(
        &[
            "--serve",
            "--lazy",
            "--model",
            &q4_arg,
            "--h6",
            h6_str,
            "--max-ctx",
            "4096",
            "--q4-direct-plan",
            "windowed",
        ],
        &[],
    );
    assert!(!unmanaged.contains("GAUDIUM_MODEL_REGISTRY"), "{unmanaged}");
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn serve_qwen4_cli_with_common_h6_and_direct_nic_binds_registry_qwen3() {
    let c = Checkpoint::new("reg-q4-direct-nic");
    let models = c.0.join("models");
    let reg = c.0.join("registry");
    let q4 = models.join("q4");
    let q3 = models.join("q3");
    let stock_nic = c.0.join("stock-nic");
    let q4_nic = c.0.join("q4-nic");
    std::fs::create_dir_all(&q4).unwrap();
    std::fs::create_dir_all(&q3).unwrap();
    std::fs::create_dir_all(&reg).unwrap();
    std::fs::create_dir_all(&stock_nic).unwrap();
    std::fs::create_dir_all(&q4_nic).unwrap();
    std::fs::write(reg.join("roots"), models.to_str().unwrap()).unwrap();
    std::fs::write(q4.join("config.json"), include_str!("data/qwen4-moe.json")).unwrap();
    std::fs::copy(c.0.join("config.json"), q3.join("config.json")).unwrap();
    let tok = gaudium::tokenizer::test_tokenizer_json(&[("<|endoftext|>", true)]);
    for dir in [&q4, &q3] {
        std::fs::write(dir.join("tokenizer.json"), &tok).unwrap();
        std::fs::write(dir.join("model.safetensors"), [2, 0, 0, 0, 0, 0, 0, 0, b'{', b'}']).unwrap();
    }
    let h6 = c.0.join("common.h6");
    std::fs::write(&h6, b"h6").unwrap();

    let pending = reg.join("pending");
    let q4_arg = format!("q4={}", q4.display());
    let h6_str = h6.to_str().unwrap();
    let reg_str = reg.to_str().unwrap();
    let stock_nic_str = stock_nic.to_str().unwrap();
    let q4_nic_str = q4_nic.to_str().unwrap();
    let missing_nic = c.0.join("missing-stock-nic");

    // 1. Qwen4 on CLI + common H6 + `--direct-nic` must NOT reject `--direct-nic` before
    // binding saved Qwen3 from the managed registry; an absent profile directory is caught
    // when binding the saved Qwen3 alias with `defaults.stock_nic`.
    let q3_ok = format!(
        r#"{{"id":"reg-q3","path":"{}","draft":"","context":4096}}"#,
        q3.display()
    );
    std::fs::write(&pending, format!("{q3_ok}\n")).unwrap();
    let missing_dir_err = c.reject(
        &[
            "--serve",
            "--lazy",
            "--model",
            &q4_arg,
            "--h6",
            h6_str,
            "--direct-nic",
            missing_nic.to_str().unwrap(),
        ],
        &[("GAUDIUM_MODEL_REGISTRY", reg_str)],
    );
    assert!(
        !missing_dir_err.contains("--direct-nic requires"),
        "must not reject --direct-nic before binding saved Qwen3: {missing_dir_err}"
    );
    assert!(
        missing_dir_err.contains("Direct NIC profile must be an absolute directory"),
        "{missing_dir_err}"
    );
    assert!(!pending.exists() && reg.join("trial").exists());

    // 2. With a real `--direct-nic` directory and `GAUDIUM_H6`, saved Qwen3 binds with
    // `--direct-nic` and reaches real Direct preflight (rejecting 2048 context).
    let q3_bad_ctx = format!(
        r#"{{"id":"reg-q3","path":"{}","draft":"","context":2048}}"#,
        q3.display()
    );
    std::fs::write(&pending, format!("{q3_bad_ctx}\n")).unwrap();
    let preflight_err = c.reject(
        &[
            "--serve",
            "--lazy",
            "--model",
            &q4_arg,
            "--direct-nic",
            stock_nic_str,
        ],
        &[
            ("GAUDIUM_MODEL_REGISTRY", reg_str),
            ("GAUDIUM_H6", h6_str),
        ],
    );
    assert!(
        !preflight_err.contains("--direct-nic requires") && preflight_err.contains("multiple of 4096"),
        "{preflight_err}"
    );
    assert!(!pending.exists() && reg.join("trial").exists());

    // 3. With `--observatory` + `--q4-direct-nic` + `--direct-nic` and valid saved Qwen3,
    // both Qwen4 and restored Qwen3 pass observatory target validation and reach Direct preflight.
    std::fs::write(&pending, format!("{q3_ok}\n")).unwrap();
    let obs_err = c.reject(
        &[
            "--observatory",
            "--serve",
            "--lazy",
            "--model",
            &q4_arg,
            "--h6",
            h6_str,
            "--q4-direct-nic",
            q4_nic_str,
            "--direct-nic",
            stock_nic_str,
        ],
        &[("GAUDIUM_MODEL_REGISTRY", reg_str)],
    );
    assert!(
        !obs_err.contains("--direct-nic requires") && !obs_err.contains("Observatory requires Direct"),
        "both Qwen4 and restored Qwen3 must satisfy observatory profile validation: {obs_err}"
    );

    // 4. Without a managed registry (or without common H6 when only `--q4-direct` is given),
    // `--direct-nic` is still rejected early as before.
    let unmanaged = c.reject(
        &[
            "--serve",
            "--lazy",
            "--model",
            &q4_arg,
            "--h6",
            h6_str,
            "--direct-nic",
            stock_nic_str,
        ],
        &[],
    );
    assert!(unmanaged.contains("--direct-nic requires"), "{unmanaged}");

    std::fs::write(&pending, format!("{q3_ok}\n")).unwrap();
    let no_common_h6 = c.reject(
        &[
            "--serve",
            "--lazy",
            "--model",
            &q4_arg,
            "--q4-direct",
            h6_str,
            "--direct-nic",
            stock_nic_str,
        ],
        &[("GAUDIUM_MODEL_REGISTRY", reg_str)],
    );
    assert!(no_common_h6.contains("--direct-nic requires"), "{no_common_h6}");
    assert!(pending.exists(), "early --direct-nic refusal without common H6 must not consume pending");
}

#[test]
fn retired_recipe_modes_and_controls_fail_explicitly_without_falling_back() {
    let c = Checkpoint::new("retired-recipes");
    let absent_placement = c.0.join("must-not-be-created");
    let placement_str = absent_placement.to_str().unwrap();
    let missing_h6 = c.0.join("missing-h6");
    let h6 = missing_h6.to_str().unwrap();

    for (args, expected) in [
        (&["--build-cache"][..], "--build-cache has been retired"),
        (&["--build-cache", "--h6", h6][..], "--build-cache has been retired"),
        (&["--generate", "--build-cache", "--h6", h6][..], "--build-cache has been retired"),
        (&["--generate", "--build-cache-chunks", "1,2"][..], "--build-cache-chunks has been retired"),
        (&["--serve", "--build-cache"][..], "--build-cache has been retired"),
        (&["--serve", "--build-cache-only", "m"][..], "--build-cache-only has been retired"),
        (&["--serve", "--prepare-recipes", "eager"][..], "--prepare-recipes has been retired"),
        (&["--serve", "--prepare-recipes", "idle"][..], "--prepare-recipes has been retired"),
        (&["--serve", "--prepare-recipes", "on-demand"][..], "--prepare-recipes has been retired"),
        (&["serve", "--prepare-recipes=idle", "--dfusion-file=missing"][..], "--prepare-recipes has been retired"),
        (&["serve", "--cache-dir", placement_str, "--cache-trim-every=1"][..], "--cache-trim-every"),
        (&["--serve", "--cache-max-gb", "10"][..], "--cache-max-gb"),
        (&["--serve", "--cache-keep-days", "1"][..], "--cache-keep-days"),
        (&["--serve", "--cache-trim-every", "30"][..], "--cache-trim-every"),
        (&["--embed", "--build-cache"][..], "--build-cache has been retired"),
        (&["--vision-suite", "missing.json", "--build-cache"][..], "--build-cache has been retired"),
        (&["--trim-cache", "--cache-max-gb", "10"][..], "--trim-cache has been retired"),
        (&["--trim-cache", "--dry-run"][..], "--trim-cache has been retired"),
        (&["--cache-dir", placement_str, "--trim-cache", "--dry-run", "--cache-max-gb", "10"][..], "--trim-cache has been retired"),
        (&["--check-placement", placement_str, "--generate"][..], "--check-placement has been retired"),
        (&["--mme-buckets-v2", "--generate"][..], "--mme-buckets-v2 has been retired"),
    ] {
        let msg = c.reject(args, &[("GAUDIUM_H6", h6)]);
        assert!(msg.contains(expected), "{args:?}: {msg}");
    }
    assert!(
        !absent_placement.exists(),
        "retired --check-placement must not create its directory"
    );

    // Combined front-option + retired standalone mode must hit the actionable
    // retirement error before firmware staging or flight-recorder side effects.
    let absent_fr = c.0.join("must-not-exist.fr");
    let fr_str = absent_fr.to_str().unwrap();
    for (args, expected) in [
        (&["--mme-firmware", "missing", "--build-cache"][..], "--build-cache has been retired"),
        (&["--nic-firmware", "missing", "--build-cache"][..], "--build-cache has been retired"),
        (&["--flight-recorder", fr_str, "--build-cache"][..], "--build-cache has been retired"),
        (&["--mme-firmware", "missing", "--trim-cache", "--cache-max-gb", "10"][..], "--trim-cache has been retired"),
        (&["--mme-firmware", "missing", "--cache-dir", fr_str, "--trim-cache", "--cache-max-gb", "10"][..], "--trim-cache has been retired"),
        (&["--mme-firmware", "missing", "--cache-dir", fr_str, "--cache-max-gb", "10", "--trim-cache"][..], "--trim-cache has been retired"),
        (&["--mme-firmware", "missing", "--cache-dir", fr_str, "--build-cache"][..], "--build-cache has been retired"),
        (&["--nic-firmware", "missing", "--trim-cache"][..], "--trim-cache has been retired"),
        (&["--vision-suite", "missing.json", "--", "--build-cache"][..], "--build-cache has been retired"),
    ] {
        let msg = c.reject(args, &[("GAUDIUM_H6", h6)]);
        assert!(msg.contains(expected), "{args:?}: {msg}");
    }
    assert!(
        !absent_fr.exists(),
        "retired standalone mode must not create flight-recorder files"
    );

    // `--score-rows` must not create its output file before CLI validation succeeds.
    let absent_rows = c.0.join("must-not-create-score-rows.bin");
    let rows_str = absent_rows.to_str().unwrap();
    for (args, expected) in [
        (&["--generate", "--score-rows", rows_str, "--build-cache"][..], "--build-cache has been retired"),
        (&["--generate", "--score-rows", rows_str, "--unknown-flag"][..], "unknown argument '--unknown-flag'"),
        (&["--generate", "--score-rows", rows_str, "--h6", h6][..], "--score-rows needs --force-tokens-file"),
    ] {
        let msg = c.reject(args, &[("GAUDIUM_H6", h6)]);
        assert!(msg.contains(expected), "{args:?}: {msg}");
        assert!(
            !absent_rows.exists(),
            "{args:?} must not create --score-rows output file"
        );
    }

    // Option values that look like retired flags must never trigger retirement or wrong dispatch.
    for args in [
        &["--generate", "--prompt", "--build-cache", "--h6", h6][..],
        &["--generate", "--prompt", "--trim-cache", "--h6", h6][..],
        &["--generate", "--system", "--trim-cache", "--h6", h6][..],
    ] {
        let msg = c.reject(args, &[]);
        assert!(
            !msg.contains("has been retired") && msg.contains("no tokenizer"),
            "{args:?}: {msg}"
        );
    }
    let ui_dir_collision = c.reject(&["--serve", "--ui-dir", "--build-cache", "--h6", h6], &[]);
    assert!(
        !ui_dir_collision.contains("has been retired") && ui_dir_collision.contains("needs an H6 file"),
        "{ui_dir_collision}"
    );
}

#[test]
fn vision_suite_rejects_unsupported_front_controls_and_accepts_h6_and_direct_taps() {
    let c = Checkpoint::new("vision-direct");
    let absent_fr = c.0.join("vision-no-fr.bin");
    let fr_str = absent_fr.to_str().unwrap();
    for (args, expected) in [
        (
            &["--mme-firmware", "missing", "--vision-suite", "missing.json"][..],
            "without global runtime options for firmware",
        ),
        (
            &["--nic-firmware", "missing", "--vision-suite", "missing.json"][..],
            "without global runtime options for firmware",
        ),
        (
            &["--circuit-breaker", "--vision-suite", "missing.json"][..],
            "watchdog, wait, recorder and other global runtime controls are unsupported",
        ),
        (
            &["--busy-wait", "100", "--vision-suite", "missing.json"][..],
            "watchdog, wait, recorder and other global runtime controls are unsupported",
        ),
        (
            &["--flight-recorder", fr_str, "--vision-suite", "missing.json"][..],
            "watchdog, wait, recorder and other global runtime controls are unsupported",
        ),
        (
            &["--flight-recorder-nic", "--vision-suite", "missing.json"][..],
            "watchdog, wait, recorder and other global runtime controls are unsupported",
        ),
        (
            &["--no-comm-layer", "--vision-suite", "missing.json"][..],
            "watchdog, wait, recorder and other global runtime controls are unsupported",
        ),
        (
            &["--prefix-park-gb", "1", "--vision-suite", "missing.json"][..],
            "watchdog, wait, recorder and other global runtime controls are unsupported",
        ),
        (
            &["--prompt-store", fr_str, "--vision-suite", "missing.json"][..],
            "watchdog, wait, recorder and other global runtime controls are unsupported",
        ),
        (
            &["--tap-capture", fr_str, "--tap-capture-tensors", "L0_out", "--vision-suite", "missing.json"][..],
            "watchdog, wait, recorder and other global runtime controls are unsupported",
        ),
    ] {
        let err = c.reject(args, &[]);
        assert!(err.contains(expected), "{args:?}: {err}");
    }
    assert!(
        !absent_fr.exists(),
        "rejected --vision-suite front controls must not create files"
    );
    let empty_h6 = c.reject(&["--vision-suite", "missing.json", "--h6", ""], &[]);
    assert!(empty_h6.contains("--h6 requires an H6 file"), "{empty_h6}");
    let missing_suite = c.reject(
        &["--context-radar", "--vision-suite", "missing.json", "--h6", "coeffs.bin"],
        &[],
    );
    assert!(
        !missing_suite.contains("unknown --vision-suite option")
            && !missing_suite.contains("unsupported"),
        "{missing_suite}"
    );
    // Duplicate/conflicting Direct selectors or suite options across `--vision-suite` and `--`
    // must fail before opening the suite or creating `--out`, while preserving `--help`.
    let no_out = c.0.join("vision-must-not-exist");
    let no_out_str = no_out.to_str().unwrap();
    for (args, expected) in [
        (
            &["--vision-suite", "missing.json", "--h6", "a.bin", "--h6", "b.bin", "--out", no_out_str][..],
            "duplicate --h6",
        ),
        (
            &["--vision-suite", "missing.json", "--h6", "a.bin", "--out", no_out_str, "--", "--h6", "b.bin"][..],
            "duplicate --h6",
        ),
        (
            &["--vision-suite", "missing.json", "--h6", "a.bin", "--out", no_out_str, "--", "--q4-direct", "b.bin"][..],
            "only one Direct backend",
        ),
        (
            &["--vision-suite", "missing.json", "--kernels", "a", "--out", no_out_str, "--", "--kernels", "b"][..],
            "duplicate --kernels",
        ),
        (
            &["--vision-suite", "missing.json", "--out", no_out_str, "--", "--sampling", "0.7:bad"][..],
            "invalid --sampling '0.7:bad'",
        ),
    ] {
        let err = c.reject(args, &[]);
        assert!(err.contains(expected), "{args:?}: {err}");
        assert!(!no_out.exists(), "{args:?} created {no_out_str}");
    }
    for help_args in [
        &["--vision-suite", "missing.json", "--h6", "a.bin", "--", "--h6", "b.bin", "--help"][..],
        &["--trim-cache", "--dry-run", "--help"][..],
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_gaudium"))
            .args(help_args)
            .output()
            .unwrap();
        assert!(out.status.success(), "{help_args:?}: {out:?}");
        assert!(!out.stdout.is_empty(), "{help_args:?} printed no usage");
    }
}

#[test]
fn supported_direct_cache_dir_and_no_cache_flags_remain_accepted() {
    let c = Checkpoint::new("cache-compat");
    let h6 = c.0.join("missing-h6");
    let h6 = h6.to_str().unwrap();
    let dir = c.0.to_str().unwrap();
    for args in [
        &["--generate", "--h6", h6, "--cache-dir", dir, "--no-cache", "--prompt", "hi"][..],
        &["--embed", "hi", "--h6", h6, "--cache-dir", dir, "--no-cache"][..],
    ] {
        let msg = c.reject(args, &[]);
        assert!(
            !msg.contains("retired") && !msg.contains("unknown"),
            "{args:?}: {msg}"
        );
    }
    // The packaged service passes the H6 path in the environment. Both cache
    // options must reach the same Direct deployment check as a plain startup.
    let env = &[("GAUDIUM_H6", h6)];
    let mut args = vec!["--serve", "--model", dir, "--max-ctx", "32768"];
    let plain = c.reject(&args, env);
    assert!(plain.contains("needs an H6 file"), "{plain}");
    args.extend(["--cache-dir", dir, "--no-cache"]);
    assert_eq!(c.reject(&args, env), plain);
}

#[test]
fn shipped_vision_suite_runnable_rows_pass_cli_admission_and_deferred_rows_fail_cleanly() {
    use gaudium::vision::suite::{child_command, Suite, SuiteOptions};

    let suite_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/vision_suite/suite.json");
    let suite = Suite::load(&suite_path).unwrap();

    let root = std::env::temp_dir().join(format!("direct-vision-admit-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let models_dir = root.join("models");
    let row_dir = root.join("row");
    std::fs::create_dir_all(&models_dir).unwrap();
    std::fs::create_dir_all(&row_dir).unwrap();

    let q38_cfg = r#"{
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 5120, "intermediate_size": 17408, "vocab_size": 248320,
            "num_hidden_layers": 64, "num_attention_heads": 24, "num_key_value_heads": 4,
            "head_dim": 256, "full_attention_interval": 4,
            "linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_conv_kernel_dim": 4
        },
        "vision_config": {"depth": 27}
    }"#;
    let q36_cfg = r#"{
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "quantization_config": {"quant_method": "fp8"},
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 2048, "intermediate_size": 512, "vocab_size": 248320,
            "num_hidden_layers": 40, "num_attention_heads": 16, "num_key_value_heads": 2,
            "head_dim": 256, "full_attention_interval": 4,
            "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_conv_kernel_dim": 4,
            "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512
        },
        "vision_config": {"depth": 27}
    }"#;
    let q4_cfg = r#"{
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 2048, "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512, "vocab_size": 248320,
            "num_hidden_layers": 40, "num_attention_heads": 16, "num_key_value_heads": 2,
            "head_dim": 256, "full_attention_interval": 4,
            "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256, "num_experts_per_tok": 8
        },
        "vision_config": {"depth": 27}
    }"#;
    let g4_cfg = r#"{
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": 5376, "intermediate_size": 21504, "vocab_size": 262144,
            "num_hidden_layers": 60, "num_attention_heads": 32, "num_key_value_heads": 16,
            "head_dim": 256, "global_head_dim": 512, "num_global_key_value_heads": 4,
            "sliding_window": 1024, "attention_k_eq_v": true,
            "rope_parameters": {
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                "full_attention": {"rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 0.25}
            }
        }
    }"#;
    for (dir_name, cfg) in [
        ("Qwen3.8-27B", q38_cfg),
        ("Qwen3.6-35B-A3B-FP8", q36_cfg),
        ("Qwen4-35B-A3B", q4_cfg),
        ("gemma-4-E2B-it", g4_cfg),
        ("gemma-4-E4B-it", g4_cfg),
        ("gemma-4-12B-it", g4_cfg),
        ("gemma-4-31B-it", g4_cfg),
    ] {
        let d = models_dir.join(dir_name);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("config.json"), cfg).unwrap();
    }
    std::fs::write(row_dir.join("text.txt"), &suite.text_prompt).unwrap();
    for (ci, c) in suite.cases.iter().enumerate() {
        std::fs::write(row_dir.join(format!("case{ci}-{}.txt", c.name)), &c.prompt).unwrap();
    }

    let missing_h6 = root.join("missing-h6");
    let opts = SuiteOptions {
        suite: suite_path.clone(),
        models_dir: Some(models_dir.clone()),
        kernels: Some(root.join("missing-kernels")),
        h6: Some(missing_h6.clone()),
        cache_dir: Some(root.join("unused-cache")),
        out_dir: root.join("out"),
        only: Vec::new(),
        extra: Vec::new(),
        parse_generate_flags: None,
        validate_child_command: None,
    };

    let mut runnable = 0usize;
    let mut deferred = 0usize;
    for row in &suite.models {
        for method in &row.methods {
            if method.is_deferred() {
                deferred += 1;
                continue;
            }
            runnable += 1;
            let cmd = child_command(&suite, &opts, row, method, &row_dir).unwrap();
            let out = Command::new(env!("CARGO_BIN_EXE_gaudium"))
                .env_remove("GAUDIUM_H6")
                .env_remove("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT")
                .env_remove("GAUDIUM_QUEUE_CONFIG")
                .args(&cmd.args)
                .output()
                .unwrap();
            assert!(!out.status.success(), "{}/{}", row.name, method.name);
            let stderr = String::from_utf8(out.stderr).unwrap();
            assert!(
                stderr.contains("tokenizer"),
                "{}/{} failed before tokenizer load (CLI admission rejected): {stderr}\nargs={:?}",
                row.name,
                method.name,
                cmd.args
            );
        }
    }
    assert!(runnable >= 20, "expected all runnable shipped rows, got {runnable}");
    assert!(deferred >= 7, "expected visible deferred Qwen MTP rows, got {deferred}");

    // Selecting only a deferred row must fail cleanly with its reason and never create `--out`.
    let deferred_out = root.join("deferred-out");
    let out = Command::new(env!("CARGO_BIN_EXE_gaudium"))
        .args([
            "--vision-suite",
            suite_path.to_str().unwrap(),
            "--only",
            "qwen4-35b-a3b-bf16/mtp",
            "--models",
            models_dir.to_str().unwrap(),
            "--h6",
            missing_h6.to_str().unwrap(),
            "--out",
            deferred_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains("deferred") && stderr.contains("#784"), "{stderr}");
    assert!(!deferred_out.exists(), "deferred-only run must not create --out");

    // Configuring NIC taps for a Qwen4 vision row must fail before creating `--out`.
    let tap_out = root.join("q4-tap-out");
    let out = Command::new(env!("CARGO_BIN_EXE_gaudium"))
        .args([
            "--context-radar",
            "--vision-suite",
            suite_path.to_str().unwrap(),
            "--only",
            "qwen4-35b-a3b-bf16/dflash2",
            "--models",
            models_dir.to_str().unwrap(),
            "--h6",
            missing_h6.to_str().unwrap(),
            "--out",
            tap_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains("--q4-direct-nic"), "{stderr}");
    assert!(!tap_out.exists(), "rejected Qwen4 tap run must not create --out");

    // Qwen4 K=0 with `-- --system --spec` must NOT treat `--spec` (value of `--system`) as
    // speculation: the spawned child command must omit `--compare-k0` and pass Qwen4 CLI admission.
    let q4_collision_out = root.join("q4-collision-out");
    let out = Command::new(env!("CARGO_BIN_EXE_gaudium"))
        .env_remove("GAUDIUM_H6")
        .env_remove("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT")
        .env_remove("GAUDIUM_QUEUE_CONFIG")
        .args([
            "--vision-suite",
            suite_path.to_str().unwrap(),
            "--only",
            "qwen4-35b-a3b-bf16/k0",
            "--models",
            models_dir.to_str().unwrap(),
            "--kernels",
            root.join("missing-kernels").to_str().unwrap(),
            "--h6",
            missing_h6.to_str().unwrap(),
            "--out",
            q4_collision_out.to_str().unwrap(),
            "--",
            "--system",
            "--spec",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1), "{}", String::from_utf8_lossy(&out.stderr));
    let cmd_txt = std::fs::read_to_string(
        q4_collision_out.join("qwen4-35b-a3b-bf16--k0/command.txt"),
    )
    .unwrap();
    let child_stderr = std::fs::read_to_string(
        q4_collision_out.join("qwen4-35b-a3b-bf16--k0/stderr.txt"),
    )
    .unwrap();
    assert!(
        !cmd_txt.lines().any(|l| l == "--compare-k0")
            && !cmd_txt.lines().any(|l| l == "--after-prompt-file"),
        "Qwen4 K=0 with `--system --spec` must omit --compare-k0 and --after-prompt-file:\n{cmd_txt}"
    );
    assert!(
        child_stderr.contains("tokenizer"),
        "Qwen4 K=0 child should pass CLI admission and fail only at missing tokenizer:\n{child_stderr}"
    );

    // Manifest-sourced malformed `samplings` and duplicate `--h6` must fail before creating `--out`
    // or spawning any child.
    let suite_raw = std::fs::read_to_string(&suite_path).unwrap();
    let bad_sampling_path = root.join("bad-sampling.json");
    std::fs::write(
        &bad_sampling_path,
        suite_raw.replace("\"0.7:20:0.95:0:7\"", "\"0.7:bad\""),
    )
    .unwrap();
    let bad_h6_path = root.join("bad-h6.json");
    std::fs::write(
        &bad_h6_path,
        suite_raw.replace("\"--max-new\", \"48\"", "\"--max-new\", \"48\", \"--h6\", \"/manifest/h6.bin\""),
    )
    .unwrap();
    for img in ["shapes.png", "number.png", "number-960.png"] {
        std::fs::copy(suite_path.parent().unwrap().join(img), root.join(img)).unwrap();
    }
    for (manifest, expected) in [
        (&bad_sampling_path, "invalid --sampling '0.7:bad'"),
        (&bad_h6_path, "duplicate --h6"),
    ] {
        let must_not_create = root.join("manifest-must-not-create");
        let out = Command::new(env!("CARGO_BIN_EXE_gaudium"))
            .args([
                "--vision-suite",
                manifest.to_str().unwrap(),
                "--only",
                "qwen4-35b-a3b-bf16/k0",
                "--models",
                models_dir.to_str().unwrap(),
                "--kernels",
                root.join("missing-kernels").to_str().unwrap(),
                "--h6",
                missing_h6.to_str().unwrap(),
                "--out",
                must_not_create.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2), "{}", String::from_utf8_lossy(&out.stderr));
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains(expected), "{manifest:?}: {stderr}");
        assert!(
            !must_not_create.exists(),
            "{manifest:?} must not create --out on invalid manifest options"
        );
    }

    std::fs::remove_dir_all(&root).unwrap();
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn qwen4_run_options_are_checked_before_loading_the_tokenizer() {
    let c = Checkpoint::new("q4-run-options");
    std::fs::write(c.0.join("config.json"), include_str!("data/qwen4-moe.json")).unwrap();
    for selector in ["--h6", "--q4-direct"] {
        let message = |flags: &[&str]| {
            let mut args = vec![
                "--generate", "--prompt", "sample", "--max-ctx", "4096", selector, "missing",
            ];
            args.extend_from_slice(flags);
            c.reject(&args, &[])
        };
        let plain = message(&[]);
        assert!(plain.contains("no tokenizer"), "{plain}");
        for kv in ["bf16", "bf16-fp8"] {
            assert_eq!(message(&["--kv-cache", kv, "--repeat", "2"]), plain);
            assert_eq!(message(&[
                "--q4-direct-g2r1", "reports", "--q4-direct-plan", "token",
                "--kv-cache", kv, "--repeat", "2",
            ]), plain);
        }
        assert!(message(&["--repeat", "0"]).contains("--repeat must be at least 1"));
        assert!(message(&["--kv-cache", "fp8"]).contains("--kv-cache bf16 or bf16-fp8"));
        for mode in [
            &["--q4-save-prefill", "unused"][..],
            &["--q4-direct-g2r1", "reports"],
            &["--q4-direct-g2r1", "parallel"],
            &["--q4-direct-plan", "windowed"],
            &["--q4-direct-plan", "fused"],
            &["--q4-direct-plan", "tpc-trains"],
            &["--q4-direct-plan", "independent"],
            &["--q4-direct-g2r1", "reports", "--q4-direct-plan", "windowed"],
        ] {
            assert_eq!(message(&[mode, &["--kv-cache", "bf16"]].concat()), plain, "{mode:?}");
            let error = message(&[mode, &["--repeat", "2"]].concat());
            assert!(error.contains("does not support --repeat"), "{error}");
            for kv in ["bf16-fp8", "fp8"] {
                let error = message(&[mode, &["--kv-cache", kv]].concat());
                assert!(error.contains("diagnostic engine that requires --kv-cache bf16"), "{error}");
            }
        }
        let error = message(&["--repeat", "2", "--q4-direct-plan", "token"]);
        assert!(error.contains("token needs --q4-direct-g2r1 reports"), "{error}");
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn qwen4_repeat_and_verification_check_the_resolved_samplers() {
    let c = Checkpoint::new("q4-sampler-options");
    std::fs::write(c.0.join("config.json"), include_str!("data/qwen4-moe.json")).unwrap();
    let draft = ["--spec", "dflash2", "--draft-model", "unused"];
    let on = "0.7:40:0.95:0:1:0:1";
    let off = "0.7:40:0.95:0:1:0:0";
    for selector in ["--h6", "--q4-direct"] {
        let message = |flags: &[&str]| {
            let mut args = vec!["--generate", "--prompt", "sample", "--max-ctx", "4096", selector, "missing"];
            args.extend_from_slice(flags);
            c.reject(&args, &[])
        };
        let plain = message(&[]);
        for (mode, expected) in [
            (&["--repeat", "2"][..], "does not support --repeat"),
            (&draft, "does not support sample checks"),
        ] {
            for sampling in [
                &["--sample-check"][..],
                &["--sampling", on],
                &["--sample-check", "--sampling", "0.7"],
                &["--sampling", off, "--sampling", on],
            ] {
                let error = message(&[mode, sampling].concat());
                assert!(error.contains(expected), "{mode:?} {sampling:?} {error}");
            }
            assert_eq!(message(&[mode, &["--sample-check", "--sampling", off]].concat()), plain);
        }
        assert_eq!(message(&["--sample-check"]), plain);
        assert_eq!(message(&["--sampling", on]), plain);
        assert_eq!(message(&[
            "--repeat", "2", "--temperature", "-1", "--top-p", "2", "--min-p", "2",
            "--sampling", "0.7:40:0.95:0:7",
        ]), plain);
        for flags in [
            &["--top-p", "2"][..],
            &["--sampling", "0.7:40:0.95:0:7", "--sampling", "0.7:40:2:0:7"],
        ] {
            let error = message(&[&["--repeat", "2"][..], flags].concat());
            assert!(error.contains("invalid Direct sampler"), "{error}");
        }
        let error = message(&[&draft[..], &["--repeat", "2"]].concat());
        assert!(error.contains("does not support --repeat"), "{error}");
        let error = message(&[&draft[..], &["--q4-direct-plan", "fused"]].concat());
        assert!(error.contains("needs a run without a drafter or DFusion seed"), "{error}");
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn qwen4_refused_repeat_leaves_the_score_path_available() {
    let c = Checkpoint::new("q4-repeat-score-rows");
    std::fs::write(c.0.join("config.json"), include_str!("data/qwen4-moe.json")).unwrap();
    let forced = c.0.join("forced.txt");
    std::fs::write(&forced, "7\n").unwrap();
    let scores = c.0.join("new.bin");
    for selector in ["--h6", "--q4-direct"] {
        let args = [
            "--generate", selector, "missing", "--prompt", "sample",
            "--force-tokens-file", forced.to_str().unwrap(), "--score-rows", scores.to_str().unwrap(),
        ];
        let error = c.reject(&[&args[..], &["--repeat", "2"]].concat(), &[]);
        assert!(error.contains("does not support --repeat"), "{error}");
        assert!(!scores.exists());
        let retry = c.reject(&args, &[]);
        assert!(retry.contains("no tokenizer"), "{retry}");
        assert!(!scores.exists());
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn qwen4_refused_precision_leaves_the_score_path_available() {
    let c = Checkpoint::new("q4-precision-score-rows");
    std::fs::write(c.0.join("config.json"), include_str!("data/qwen4-moe.json")).unwrap();
    std::fs::write(c.0.join("tokenizer.json"), gaudium_text::tokenizer::test_tokenizer_json(&[])).unwrap();
    let forced = c.0.join("forced.txt");
    std::fs::write(&forced, "7\n").unwrap();
    let scores = c.0.join("new.bin");
    for selector in ["--h6", "--q4-direct"] {
        let args = [
            "--generate", selector, "missing", "--prompt-ids", "17,19",
            "--force-tokens-file", forced.to_str().unwrap(), "--score-rows", scores.to_str().unwrap(),
            "--precision", "bf16", "--fp8-act", "table",
        ];
        let error = c.reject(&args, &[]);
        assert!(error.contains("FP8 activation scales, cache or calibration"), "{error}");
        assert!(!scores.exists());
        std::fs::write(&scores, "keep").unwrap();
        let existing = c.reject(&args, &[]);
        assert!(existing.contains("file already exists"), "{existing}");
        assert_eq!(std::fs::read(&scores).unwrap(), b"keep");
        std::fs::remove_file(&scores).unwrap();
    }
}

#[test]
fn global_options_a_direct_load_does_not_take_are_refused_with_every_selector() {
    let c = Checkpoint::new("front");
    // (the calibration identifies the checkpoint by its weight files first)
    std::fs::write(c.0.join("model.safetensors"), b"test").unwrap();
    let record = c.0.join("flight");
    let front = ["--flight-recorder", record.to_str().unwrap()];
    let took_effect = |msg: &str| msg.contains("flight recorder on");
    for mode in ["--generate", "--serve", "--embed", "--fp8-calibrate"] {
        for selector in ["--h6", "--q3-direct"] {
            let args = [&front[..], &[mode, selector, "file"]].concat();
            let msg = c.reject(&args, &[]);
            assert!(msg.contains("without global runtime options"), "{args:?} {msg}");
            // (also where only the checkpoint is going to name the owner)
            assert!(!took_effect(&msg), "{args:?} {msg}");
        }
        // the threads of the weight load are taken by every one of them
        if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            // (an embedding asks for its text first)
            let text = if mode == "--embed" { &["--prompt", "hello"][..] } else { &[] };
            let msg = c.reject(&[&["--load-threads", "4", mode], text].concat(), &[]);
            assert!(msg.contains("needs an H6 file"), "{mode} {msg}");
        }
    }
    // a selector that does not fit the checkpoint is refused before the options take effect
    for (flag, why) in [
        ("--g4-direct", "conflicts with the checkpoint"),
        ("--ik2-direct", "no FP8 activation scale collector"),
    ] {
        let msg = c.reject(&[&front[..], &["--fp8-calibrate", flag, "file"]].concat(), &[]);
        assert!(msg.contains(why) && !took_effect(&msg), "{flag} {msg}");
    }
}
