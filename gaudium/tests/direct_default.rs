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

#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn serve_qwen4_routed_reader_and_schedule_validate_before_calibration_and_reload() {
    const QWEN4_CFG: &str = r#"{
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "tie_word_embeddings": false,
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 2048, "num_hidden_layers": 40,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
            "vocab_size": 248320, "rms_norm_eps": 1e-6, "eos_token_id": 248044,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4, "output_gate_type": "sigmoid",
            "hc_count": 4, "hc_lowrank": 256,
            "ple_layer_ids": [2], "ple_embed_dim": 2048, "ple_conv_kernel_size": 4,
            "ngram_size": 3, "heads_per_ngram": 8, "ngram_vocab_size_base": 10000000,
            "make_ngram_vocab_size_divisible_by": 512, "split_ngram_parts": 128,
            "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128,
            "indexer_budget": 2048, "indexer_compress_ratio": 4,
            "num_experts": 256, "num_experts_per_tok": 8,
            "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
            "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]}
        }
    }"#;
    const QWEN3_FP8_CFG: &str = r#"{
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "quantization_config": {"quant_method": "fp8"},
        "hidden_size": 4096, "intermediate_size": 12288, "vocab_size": 151936,
        "num_hidden_layers": 36, "num_attention_heads": 32,
        "num_key_value_heads": 8, "head_dim": 128
    }"#;

    let c = Checkpoint::new("q4-routed-opts");
    let models = c.0.join("models");
    let q4 = models.join("q4");
    let q3_fp8 = models.join("q3-fp8");
    let img = models.join("img");
    let reg = c.0.join("registry");
    let queue_dir = c.0.join("queue");
    std::fs::create_dir_all(&q4).unwrap();
    std::fs::create_dir_all(&q3_fp8).unwrap();
    std::fs::create_dir_all(&img).unwrap();
    std::fs::create_dir_all(&reg).unwrap();
    std::fs::create_dir_all(&queue_dir).unwrap();
    std::fs::write(img.join("model_index.json"), "{}").unwrap();
    std::fs::write(reg.join("roots"), models.to_str().unwrap()).unwrap();
    std::fs::write(q4.join("config.json"), QWEN4_CFG).unwrap();
    std::fs::write(q3_fp8.join("config.json"), QWEN3_FP8_CFG).unwrap();
    let tok = gaudium::tokenizer::test_tokenizer_json(&[("<|endoftext|>", true)]);
    for dir in [&q4, &q3_fp8] {
        std::fs::write(dir.join("tokenizer.json"), &tok).unwrap();
        std::fs::write(dir.join("model.safetensors"), [2, 0, 0, 0, 0, 0, 0, 0, b'{', b'}']).unwrap();
    }
    let valid_h6 = c.0.join("valid.h6");
    let missing_h6 = c.0.join("missing.h6");
    std::fs::write(&valid_h6, b"h6").unwrap();

    let run = |args: &[String], env: &[(&str, &str)]| -> String {
        let out = c
            .isolated_command()
            .env_remove("GAUDIUM_MODEL")
            .env_remove("GAUDIUM_FP8_ACT")
            .envs(env.iter().copied())
            .args(args)
            .output()
            .unwrap();
        assert!(!out.status.success(), "{args:?}");
        String::from_utf8(out.stderr).unwrap()
    };

    // 1. Two multi-lane Qwen4 aliases beside an FP8 Qwen3 checkpoint (with --card-queue so
    // `first_scales::ensure` would immediately report "activation scales" if reached):
    // test both automatic (`--h6`, `GAUDIUM_H6`) and explicit (`--q4-direct` + `--q4-direct-model`).
    let pending = reg.join("pending");
    let pending_line = format!(
        r#"{{"id":"reg-q4","path":"{}","draft":"","context":4096,"parallel":1}}"#,
        q4.display()
    );
    let q3_arg = format!("q3={}", q3_fp8.display());
    let a_arg = format!("a={}", q4.display());
    let b_arg = format!("b={}", q4.display());
    let img_arg = format!("pic={}", img.display());
    let queue_tool = c.0.join("unused-queue-tool");

    for selector_mode in ["auto-flag", "auto-env", "explicit"] {
        for (lane_flags, first_is_batch) in [
            (vec!["--parallel", "2"], true),
            (vec!["--parallel", "1", "--parallel", "a=2", "--parallel", "b=2"], true),
            (vec!["--parallel", "1", "--parallel", "b=2"], false),
            (vec!["--parallel", "2", "--parallel", "a=1"], false),
        ] {
            let diag_needle = if first_is_batch {
                "Qwen4 Direct batch"
            } else {
                "(1-lane)"
            };
            for (extra, needle) in [
                (vec!["--q4-direct-plan", "bogus"], "--q4-direct-plan needs"),
                (vec!["--q4-direct-g2r1", "bogus"], "--q4-direct-g2r1 needs"),
                (vec!["--q4-direct-plan", "token"], "--q4-direct-plan token needs --q4-direct-g2r1 reports"),
                (vec!["--q4-direct-g2r1", "parallel", "--q4-direct-plan", "token"], "--q4-direct-plan token needs --q4-direct-g2r1 reports"),
                (vec!["--q4-direct-plan", "windowed"], diag_needle),
                (vec!["--q4-direct-g2r1", "parallel"], diag_needle),
                (vec!["--q4-direct-g2r1", "reports"], diag_needle),
                (vec!["--q4-direct-g2r1", "reports", "--q4-direct-plan", "token"], "Qwen4 Direct batch"),
            ] {
                std::fs::write(&pending, format!("{pending_line}\n")).unwrap();
                let mut args: Vec<String> = vec![
                    "--serve".into(), "--lazy".into(), "--no-vision".into(),
                    "--max-ctx".into(), "8192".into(),
                    "--card-queue".into(), queue_tool.to_string_lossy().into(),
                    "--card-queue-dir".into(), queue_dir.to_string_lossy().into(),
                    "--model".into(), q3_arg.clone(),
                    "--model".into(), a_arg.clone(),
                    "--model".into(), b_arg.clone(),
                    "--parallel".into(), "q3=1".into(),
                ];
                args.extend(lane_flags.iter().map(|s| s.to_string()));
                let mut envs: Vec<(&str, &str)> = vec![("GAUDIUM_MODEL_REGISTRY", reg.to_str().unwrap())];
                match selector_mode {
                    "auto-flag" => args.extend(["--h6".into(), valid_h6.to_string_lossy().into()]),
                    "auto-env" => envs.push(("GAUDIUM_H6", valid_h6.to_str().unwrap())),
                    "explicit" => args.extend([
                        "--q3-direct".into(), valid_h6.to_string_lossy().into(),
                        "--q3-direct-model".into(), "q3".into(),
                        "--q4-direct".into(), valid_h6.to_string_lossy().into(),
                        "--q4-direct-model".into(), "a".into(),
                        "--q4-direct-model".into(), "b".into(),
                    ]),
                    _ => unreachable!(),
                }
                args.extend(extra.iter().map(|s| s.to_string()));
                let err = run(&args, &envs);
                assert!(
                    err.contains(needle)
                        && !err.contains("activation scales")
                        && !err.contains("--q4-direct-nic"),
                    "{selector_mode} {lane_flags:?} {extra:?}: {err}"
                );
                assert!(
                    pending.exists(),
                    "{selector_mode} {lane_flags:?} {extra:?} must fail before consuming registry pending"
                );
            }
        }
    }

    // 2. Positive controls without selectors (multi-lane & mixed) and with reports+token (single-lane):
    // all pass Qwen4 option validation and reach the FP8 Qwen3 calibration gate (pre-calibration
    // lane firmware preflight on hosts without staged firmware, or `first_scales::ensure`).
    for (lane_flags, extra, has_q4_batch) in [
        (vec!["--parallel", "2", "--parallel", "q3=1"], vec![], true),
        (vec!["--parallel", "1", "--parallel", "b=2"], vec![], true),
        (vec!["--parallel", "1"], vec!["--q4-direct-g2r1", "reports", "--q4-direct-plan", "token"], false),
        (vec!["--parallel", "2", "--parallel", "q3=1", "--parallel", "a=1", "--parallel", "b=1"], vec!["--q4-direct-g2r1", "reports", "--q4-direct-plan", "token"], false),
    ] {
        let mut args: Vec<String> = vec![
            "--serve".into(), "--lazy".into(), "--no-vision".into(),
            "--max-ctx".into(), "8192".into(),
            "--card-queue".into(), queue_tool.to_string_lossy().into(),
            "--card-queue-dir".into(), queue_dir.to_string_lossy().into(),
            "--model".into(), q3_arg.clone(),
            "--model".into(), a_arg.clone(),
            "--model".into(), b_arg.clone(),
            "--h6".into(), valid_h6.to_string_lossy().into(),
        ];
        args.extend(lane_flags.iter().map(|s| s.to_string()));
        args.extend(extra.iter().map(|s| s.to_string()));
        let err = run(&args, &[]);
        let reached_gate = err.contains("activation scales")
            || (has_q4_batch && err.contains("--q4-direct-nic"));
        assert!(reached_gate, "{lane_flags:?} {extra:?}: {err}");
    }

    // 3. Supported standalone single-lane diagnostic path is preserved, and bogus plan fails with
    // its parse diagnostic even at longer contexts or multiple lanes.
    let diag_ok = run(
        &[
            "--serve".into(), "--model".into(), a_arg.clone(),
            "--max-ctx".into(), "4096".into(), "--parallel".into(), "1".into(),
            "--h6".into(), missing_h6.to_string_lossy().into(),
            "--q4-direct-plan".into(), "windowed".into(),
        ],
        &[],
    );
    assert!(diag_ok.contains("needs an H6 file"), "{diag_ok}");
    let diag_bogus = run(
        &[
            "--serve".into(), "--model".into(), a_arg.clone(),
            "--max-ctx".into(), "8192".into(), "--parallel".into(), "2".into(),
            "--h6".into(), valid_h6.to_string_lossy().into(),
            "--q4-direct-plan".into(), "bogus".into(),
        ],
        &[],
    );
    assert!(diag_bogus.contains("--q4-direct-plan needs"), "{diag_bogus}");

    // 4. Process-level registry reload: CLI 1-lane Qwen4 + reports+token rejects a pending
    // multi-lane Qwen4 registry addition (and CLI `--parallel reg-override=2` overriding JSON
    // `parallel: 1`), while CLI `--parallel reg-override=1` overriding JSON `parallel: 2` passes
    // as 1-lane, and selector-free startups allow multi-lane reload.
    let batch_pending = format!(
        r#"{{"id":"reg-batch","path":"{}","draft":"","context":8192,"parallel":2}}"#,
        q4.display()
    );
    std::fs::write(reg.join("active"), "").unwrap();
    std::fs::write(&pending, format!("{batch_pending}\n")).unwrap();
    let reg_reject = run(
        &[
            "--serve".into(), "--lazy".into(), "--no-vision".into(),
            "--max-ctx".into(), "8192".into(), "--parallel".into(), "1".into(),
            "--model".into(), a_arg.clone(),
            "--h6".into(), valid_h6.to_string_lossy().into(),
            "--q4-direct-g2r1".into(), "reports".into(),
            "--q4-direct-plan".into(), "token".into(),
        ],
        &[("GAUDIUM_MODEL_REGISTRY", reg.to_str().unwrap())],
    );
    assert!(
        reg_reject.contains("Direct alias reg-batch") && reg_reject.contains("Qwen4 Direct batch"),
        "{reg_reject}"
    );
    assert!(!pending.exists() && reg.join("trial").exists());

    // CLI `--parallel reg-override=2` overrides JSON `parallel: 1` and fails closed under reports+token.
    let one_pending = format!(
        r#"{{"id":"reg-override","path":"{}","draft":"","context":8192,"parallel":1}}"#,
        q4.display()
    );
    std::fs::write(&pending, format!("{one_pending}\n")).unwrap();
    let cli_batch_override = run(
        &[
            "--serve".into(), "--lazy".into(), "--no-vision".into(),
            "--max-ctx".into(), "8192".into(), "--parallel".into(), "1".into(),
            "--parallel".into(), "reg-override=2".into(),
            "--model".into(), a_arg.clone(),
            "--h6".into(), valid_h6.to_string_lossy().into(),
            "--q4-direct-g2r1".into(), "reports".into(),
            "--q4-direct-plan".into(), "token".into(),
        ],
        &[("GAUDIUM_MODEL_REGISTRY", reg.to_str().unwrap())],
    );
    assert!(
        cli_batch_override.contains("Direct alias reg-override") && cli_batch_override.contains("Qwen4 Direct batch"),
        "{cli_batch_override}"
    );

    // CLI `--parallel reg-override=1` overrides JSON `parallel: 2` and passes Qwen4 reader/schedule check.
    let two_pending = format!(
        r#"{{"id":"reg-override","path":"{}","draft":"","context":4096,"parallel":2}}"#,
        q4.display()
    );
    std::fs::write(&pending, format!("{two_pending}\n")).unwrap();
    let cli_single_override = run(
        &[
            "--serve".into(), "--lazy".into(), "--no-vision".into(),
            "--max-ctx".into(), "8192".into(), "--parallel".into(), "1".into(),
            "--parallel".into(), "reg-override=1".into(),
            "--model".into(), a_arg.clone(),
            "--h6".into(), valid_h6.to_string_lossy().into(),
            "--q4-direct-g2r1".into(), "reports".into(),
            "--q4-direct-plan".into(), "token".into(),
        ],
        &[("GAUDIUM_MODEL_REGISTRY", reg.to_str().unwrap())],
    );
    assert!(
        cli_single_override.contains("Direct alias reg-override: the card's HBM size is unknown"),
        "CLI --parallel=1 override should pass reader/schedule validation as 1-lane and reach HBM planning: {cli_single_override}"
    );

    // Default without selectors allows multi-lane Qwen4 registry addition.
    std::fs::write(&pending, format!("{batch_pending}\n")).unwrap();
    let reg_allow = run(
        &[
            "--serve".into(), "--lazy".into(), "--no-vision".into(),
            "--max-ctx".into(), "8192".into(), "--parallel".into(), "1".into(),
            "--card-queue".into(), queue_tool.to_string_lossy().into(),
            "--card-queue-dir".into(), queue_dir.to_string_lossy().into(),
            "--model".into(), q3_arg.clone(),
            "--model".into(), a_arg.clone(),
            "--h6".into(), valid_h6.to_string_lossy().into(),
        ],
        &[("GAUDIUM_MODEL_REGISTRY", reg.to_str().unwrap())],
    );
    assert!(
        reg_allow.contains("Direct alias reg-batch: the card's HBM size is unknown"),
        "default selectors should pass reader/schedule validation and reach batch HBM planning: {reg_allow}"
    );

    // 5. Image-only CLI startup under a managed registry: explicit Qwen4 flags fail before
    // touching `pending`, while selector-free startup binds and admits a persisted multi-lane Qwen4 alias.
    std::fs::write(&pending, format!("{batch_pending}\n")).unwrap();
    let img_bad_q4 = run(
        &[
            "--serve".into(), "--lazy".into(), "--no-vision".into(),
            "--max-ctx".into(), "8192".into(),
            "--model".into(), img_arg.clone(),
            "--h6".into(), valid_h6.to_string_lossy().into(),
            "--q4-direct-plan".into(), "bogus".into(),
        ],
        &[("GAUDIUM_MODEL_REGISTRY", reg.to_str().unwrap())],
    );
    assert!(
        img_bad_q4.contains("require a Qwen4 Direct model"),
        "{img_bad_q4}"
    );
    assert!(pending.exists(), "image-only CLI rejection must not consume pending");

    let img_allow_batch = run(
        &[
            "--serve".into(), "--lazy".into(), "--no-vision".into(),
            "--max-ctx".into(), "8192".into(),
            "--model".into(), img_arg.clone(),
            "--h6".into(), valid_h6.to_string_lossy().into(),
        ],
        &[("GAUDIUM_MODEL_REGISTRY", reg.to_str().unwrap())],
    );
    assert!(
        img_allow_batch.contains("Direct alias reg-batch: the card's HBM size is unknown"),
        "image-only managed startup should bind and admit persisted multi-lane Qwen4 alias: {img_allow_batch}"
    );

    // 6. Conflicting legacy selectors with restored registry entries (including without
    // GAUDIUM_CARD_CONTROL on multi-card hosts) fail closed before consuming `pending`,
    // probing HBM, or calibrating.
    let run_no_ctrl = |args: &[String], env: &[(&str, &str)]| -> String {
        let out = c
            .isolated_command()
            .env_remove("GAUDIUM_MODEL")
            .env_remove("GAUDIUM_FP8_ACT")
            .env_remove("GAUDIUM_CARD_CONTROL")
            .envs(env.iter().copied())
            .args(args)
            .output()
            .unwrap();
        assert!(!out.status.success(), "{args:?}");
        String::from_utf8(out.stderr).unwrap()
    };
    std::fs::write(reg.join("active"), format!("{pending_line}\n")).unwrap();
    for (label, args, needle) in [
        (
            "single-q4-diagnostic-plan-with-registry",
            vec![
                "--serve".into(), "--lazy".into(), "--no-vision".into(),
                "--max-ctx".into(), "4096".into(), "--parallel".into(), "1".into(),
                "--model".into(), a_arg.clone(),
                "--q4-direct".into(), valid_h6.to_string_lossy().into(),
                "--q4-direct-plan".into(), "windowed".into(),
            ],
            "(1-lane)",
        ),
        (
            "single-q4-diagnostic-reader-with-registry",
            vec![
                "--serve".into(), "--lazy".into(), "--no-vision".into(),
                "--max-ctx".into(), "4096".into(), "--parallel".into(), "1".into(),
                "--model".into(), a_arg.clone(),
                "--q4-direct".into(), valid_h6.to_string_lossy().into(),
                "--q4-direct-g2r1".into(), "parallel".into(),
            ],
            "(1-lane)",
        ),
        (
            "single-q3-with-legacy-q4-selector",
            vec![
                "--serve".into(), "--lazy".into(), "--no-vision".into(),
                "--max-ctx".into(), "4096".into(), "--parallel".into(), "1".into(),
                "--model".into(), q3_arg.clone(),
                "--q4-direct".into(), valid_h6.to_string_lossy().into(),
            ],
            "conflicts with the checkpoint",
        ),
        (
            "single-q4-with-legacy-q3-selector",
            vec![
                "--serve".into(), "--lazy".into(), "--no-vision".into(),
                "--max-ctx".into(), "4096".into(), "--parallel".into(), "1".into(),
                "--model".into(), a_arg.clone(),
                "--q3-direct".into(), valid_h6.to_string_lossy().into(),
            ],
            "conflicts with the checkpoint",
        ),
        (
            "image-only-with-legacy-q4-selector",
            vec![
                "--serve".into(), "--lazy".into(), "--no-vision".into(),
                "--max-ctx".into(), "4096".into(),
                "--model".into(), img_arg,
                "--q4-direct".into(), valid_h6.to_string_lossy().into(),
            ],
            "--q4-direct has no matching text alias",
        ),
    ] {
        std::fs::write(&pending, format!("{batch_pending}\n")).unwrap();
        let err = run_no_ctrl(&args, &[("GAUDIUM_MODEL_REGISTRY", reg.to_str().unwrap())]);
        assert!(
            err.contains(needle)
                && !err.contains("GAUDIUM_CARD_CONTROL")
                && !err.contains("this machine has")
                && !err.contains("activation scales"),
            "{label}: {err}"
        );
        assert!(pending.exists(), "{label} must fail before consuming pending");
    }

    // Valid 1-lane legacy selector + restored pending 2-lane Qwen4 entry still reports the
    // Qwen4 batch refusal BEFORE any ambiguous multi-card control-node HBM error.
    std::fs::write(reg.join("active"), "").unwrap();
    std::fs::write(&pending, format!("{batch_pending}\n")).unwrap();
    let batch_before_hbm = run_no_ctrl(
        &[
            "--serve".into(), "--lazy".into(), "--no-vision".into(),
            "--max-ctx".into(), "8192".into(), "--parallel".into(), "1".into(),
            "--model".into(), a_arg,
            "--q4-direct".into(), valid_h6.to_string_lossy().into(),
            "--q4-direct-g2r1".into(), "reports".into(),
            "--q4-direct-plan".into(), "token".into(),
        ],
        &[("GAUDIUM_MODEL_REGISTRY", reg.to_str().unwrap())],
    );
    assert!(
        batch_before_hbm.contains("Direct alias reg-batch")
            && batch_before_hbm.contains("Qwen4 Direct batch")
            && !batch_before_hbm.contains("GAUDIUM_CARD_CONTROL")
            && !batch_before_hbm.contains("this machine has"),
        "{batch_before_hbm}"
    );
}

#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn serve_routed_setup_catalog_reports_formats_for_direct_aliases() {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::time::{Duration, Instant};

    const QWEN3_CFG: &str = r#"{
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": 4096, "intermediate_size": 12288, "vocab_size": 151936,
        "num_hidden_layers": 36, "num_attention_heads": 32,
        "num_key_value_heads": 8, "head_dim": 128
    }"#;
    const QWEN4_CFG: &str = r#"{
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "tie_word_embeddings": false,
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 2048, "num_hidden_layers": 40,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
            "vocab_size": 248320, "rms_norm_eps": 1e-6, "eos_token_id": 248044,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4, "output_gate_type": "sigmoid",
            "hc_count": 4, "hc_lowrank": 256,
            "ple_layer_ids": [2], "ple_embed_dim": 2048, "ple_conv_kernel_size": 4,
            "ngram_size": 3, "heads_per_ngram": 8, "ngram_vocab_size_base": 10000000,
            "make_ngram_vocab_size_divisible_by": 512, "split_ngram_parts": 128,
            "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128,
            "indexer_budget": 2048, "indexer_compress_ratio": 4,
            "num_experts": 256, "num_experts_per_tok": 8,
            "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
            "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]}
        }
    }"#;

    struct ChildGuard(std::process::Child);
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    let c = Checkpoint::new("routed-setup-catalog");
    let q3 = c.0.join("models/q3");
    let q4 = c.0.join("models/q4");
    std::fs::create_dir_all(&q3).unwrap();
    std::fs::create_dir_all(&q4).unwrap();
    std::fs::write(q3.join("config.json"), QWEN3_CFG).unwrap();
    std::fs::write(q4.join("config.json"), QWEN4_CFG).unwrap();
    let tok = gaudium::tokenizer::test_tokenizer_json(&[("<|endoftext|>", true)]);
    for dir in [&q3, &q4] {
        std::fs::write(dir.join("tokenizer.json"), &tok).unwrap();
        std::fs::write(dir.join("model.safetensors"), [2, 0, 0, 0, 0, 0, 0, 0, b'{', b'}']).unwrap();
    }
    let valid_h6 = c.0.join("valid.h6");
    std::fs::write(&valid_h6, b"h6").unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);

    let child = c
        .isolated_command()
        .env_remove("GAUDIUM_MODEL")
        .env_remove("GAUDIUM_FP8_ACT")
        .args([
            "--serve",
            "--lazy",
            "--mock-engine",
            "--no-vision",
            "--max-ctx",
            "8192",
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--h6",
            valid_h6.to_str().unwrap(),
            "--model",
            &format!("q3={}", q3.display()),
            "--model",
            &format!("q4={}", q4.display()),
            "--parallel",
            "q3=1",
            "--parallel",
            "q4=2",
        ])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut guard = ChildGuard(child);

    let deadline = Instant::now() + Duration::from_secs(20);
    let mut stream = loop {
        if let Some(status) = guard.0.try_wait().unwrap() {
            let mut stderr = String::new();
            if let Some(mut s) = guard.0.stderr.take() {
                let _ = s.read_to_string(&mut stderr);
            }
            panic!("routed server exited early ({status}): {stderr}");
        }
        match TcpStream::connect(("127.0.0.1", port)) {
            Ok(s) => break s,
            Err(_) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(25)),
            Err(e) => panic!("failed to connect to routed server on 127.0.0.1:{port}: {e}"),
        }
    };

    let body = r#"{"action":"setup"}"#;
    let req = format!(
        "POST /gaudium/engine HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    drop(guard);

    assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
    let json_body = resp.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or(&resp);
    let parsed = gaudium::json::parse_json(json_body).unwrap_or_else(|e| panic!("{e}: {json_body}"));
    let profiles = parsed
        .get("profiles")
        .and_then(|v| v.as_array())
        .unwrap_or_else(|| panic!("missing profiles array: {json_body}"));
    assert_eq!(profiles.len(), 2, "{json_body}");
    for expected_id in ["q3", "q4"] {
        let row = profiles
            .iter()
            .find(|p| p.get("id").and_then(|v| v.as_str()) == Some(expected_id))
            .unwrap_or_else(|| panic!("missing profile '{expected_id}': {json_body}"));
        assert_eq!(row.get("direct").and_then(|v| v.as_bool()), Some(true), "{row:?}");
        assert!(
            !matches!(row.get("formats"), None | Some(gaudium::json::JsonValue::Null)),
            "routed setup catalog must not report null formats for '{expected_id}': {json_body}"
        );
        assert!(
            row.get("formatsLabel")
                .and_then(|v| v.as_str())
                .is_some_and(|s| !s.is_empty()),
            "routed setup catalog must report non-empty formatsLabel for '{expected_id}': {json_body}"
        );
    }
}
