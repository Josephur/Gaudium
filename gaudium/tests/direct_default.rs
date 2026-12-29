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
