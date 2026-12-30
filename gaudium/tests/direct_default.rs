//! Tests that every start command selects the Direct engine and refuses what it cannot run.
//!
//! Resolve real modes from a tiny, valid config. There are no weights,
//! authenticated deployments or device handles in these tests.
use gaudium::server::{complete_direct_selection, ModelSpecEntry};
use std::path::PathBuf;
use std::process::Command;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "support/server_addr.rs"]
mod server_addr;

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

    /// [`Self::reject`] for what a routed start with a model of its own refuses behind its H6 file, whose
    /// real bytes no test has. The mock engine takes any file. A start that nothing refuses ends at its
    /// port, which is taken: "bind".
    fn reject_past_h6(&self, args: &[&str], env: &[(&str, &str)]) -> String {
        let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = taken.local_addr().unwrap().port().to_string();
        self.reject(&[args, &["--mock-engine", "--host", "127.0.0.1", "--port", &port]].concat(), env)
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
        (&["--generate", "--request-reset", "full"], "--request-reset has been retired"),
        (&["--generate", "--prefill-warm", "16"], "--prefill-warm has been retired"),
        (&["--generate", "--prefill", "tile=512"], "--prefill has been retired"),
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

    // A conflicting explicit CLI assignment with an H6 file no owner loads fails before touching
    // pending registry state.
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
    // (behind the file comes the conflict: `routed_server_rejects_missing_or_conflicting_owners_before_card_or_calibration`)
    assert!(conflict.contains("--q4-direct-model needs an H6 file"), "{conflict}");
    assert!(pending.exists(), "conflicting CLI assignment must not consume pending trial");

    // Single-model --q3-direct with managed registry routes through the routed server,
    // rejects adding an unconfigured family (Gemma 4 without --h6 / GAUDIUM_H6),
    // and renames pending -> trial so the next start rolls back.
    let missing_h6 = c.reject_past_h6(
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
    let common_err = c.reject_past_h6(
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
    let two_card = c.reject_past_h6(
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
    let bad_cards = c.reject_past_h6(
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
    let token_msg = c.reject_past_h6(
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
    // (a valid expert layout: the registry reads the model too)
    let config = include_str!("data/qwen4-moe.json")
        .replace(r#""num_experts": 16"#, r#""num_experts": 256"#)
        .replace(r#""num_experts_per_tok": 4"#, r#""num_experts_per_tok": 8"#);
    std::fs::write(q4.join("config.json"), config).unwrap();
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

    // 1. Qwen4 on CLI + common H6 + `--direct-nic` must NOT reject `--direct-nic` before a saved Qwen3
    // can bind: such a start gets as far as its H6 file, and leaves the registry alone.
    let q3_ok = format!(
        r#"{{"id":"reg-q3","path":"{}","draft":"","context":4096}}"#,
        q3.display()
    );
    let observed = ["--q4-direct-nic", q4_nic_str];
    for (front, more) in [(&[][..], &[][..]), (&["--observatory"][..], &observed[..])] {
        std::fs::write(&pending, format!("{q3_ok}\n")).unwrap();
        let args = [front, &["--serve", "--lazy", "--model", &q4_arg, "--h6", h6_str, "--direct-nic", stock_nic_str], more].concat();
        let err = c.reject(&args, &[("GAUDIUM_MODEL_REGISTRY", reg_str)]);
        assert!(err.contains("--q4-direct-model needs an H6 file"), "{args:?}: {err}");
        assert!(pending.exists(), "{args:?}");
    }

    // The registry names the Qwen4 model too from here on: no test has the bytes of an H6 file that a
    // start with an alias of its own takes. An absent profile directory is caught when the saved Qwen3
    // binds with `defaults.stock_nic`.
    let saved_q4 = format!(r#"{{"id":"q4","path":"{}","draft":"","context":4096}}"#, q4.display());
    std::fs::write(&pending, format!("{q3_ok}\n{saved_q4}\n")).unwrap();
    let missing_dir_err = c.reject(
        &["--serve", "--lazy", "--h6", h6_str, "--direct-nic", missing_nic.to_str().unwrap()],
        &[("GAUDIUM_MODEL", ""), ("GAUDIUM_MODEL_REGISTRY", reg_str)],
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
    std::fs::write(&pending, format!("{q3_bad_ctx}\n{saved_q4}\n")).unwrap();
    let preflight_err = c.reject(
        &[
            "--serve",
            "--lazy",
            "--direct-nic",
            stock_nic_str,
        ],
        &[
            ("GAUDIUM_MODEL", ""),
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
    std::fs::write(&pending, format!("{q3_ok}\n{saved_q4}\n")).unwrap();
    let obs_err = c.reject(
        &[
            "--observatory",
            "--serve",
            "--lazy",
            "--h6",
            h6_str,
            "--q4-direct-nic",
            q4_nic_str,
            "--direct-nic",
            stock_nic_str,
        ],
        &[("GAUDIUM_MODEL", ""), ("GAUDIUM_MODEL_REGISTRY", reg_str)],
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

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn serve_managed_qwen4_nic_waits_for_a_matching_registry_owner() {
    let c = Checkpoint::new("reg-q4-nic-owner");
    let reg = c.0.join("registry");
    let q4 = c.0.join("q4");
    let nic = c.0.join("reports");
    for dir in [&reg, &q4, &nic] {
        std::fs::create_dir(dir).unwrap();
    }
    std::fs::write(reg.join("roots"), c.0.to_str().unwrap()).unwrap();
    // Use a valid expert layout but keep four layers to stop before loading kernels.
    let config = include_str!("data/qwen4-moe.json")
        .replace(r#""num_experts": 16"#, r#""num_experts": 256"#)
        .replace(r#""num_experts_per_tok": 4"#, r#""num_experts_per_tok": 8"#);
    std::fs::write(q4.join("config.json"), config).unwrap();
    let tok = gaudium::tokenizer::test_tokenizer_json(&[("<|endoftext|>", true)]);
    std::fs::write(q4.join("tokenizer.json"), &tok).unwrap();
    std::fs::write(q4.join("model.safetensors"), b"").unwrap();
    let stock_dir = c.0.join("stock");
    std::fs::create_dir(&stock_dir).unwrap();
    std::fs::copy(c.0.join("config.json"), stock_dir.join("config.json")).unwrap();
    std::fs::write(stock_dir.join("tokenizer.json"), &tok).unwrap();
    std::fs::write(stock_dir.join("model.safetensors"), [2, 0, 0, 0, 0, 0, 0, 0, b'{', b'}']).unwrap();
    let cli = format!("stock={}", c.0.display());
    // (a stock model of the command line itself ends a start at its made-up H6 file)
    let stock = format!("{{\"id\":\"stock\",\"path\":\"{}\",\"draft\":\"\",\"context\":4096}}\n", stock_dir.display());
    let h6 = c.0.join("common.h6");
    std::fs::write(&h6, b"h6").unwrap();
    let h6 = h6.to_str().unwrap();
    let nic = nic.to_str().unwrap();
    let pending = reg.join("pending");
    let trial = reg.join("trial");
    let active = reg.join("active");
    std::fs::write(&active, "").unwrap();
    let run = |args: &[&str]| c.reject(args, &[
        ("GAUDIUM_MODEL", ""), ("GAUDIUM_MODEL_REGISTRY", reg.to_str().unwrap()),
    ]);
    let line = format!(r#"{{"id":"saved","path":"{}","context":8192,"parallel":2}}"#, q4.display());
    std::fs::write(&pending, &line).unwrap();
    for bad in ["relative", h6] {
        let msg = run(&["--serve", "--h6", h6, "--q4-direct-nic", bad]);
        assert!(msg.contains("absolute directory"), "{msg}");
        assert!(pending.exists() && !trial.exists());
    }
    let q4_cli = format!("original={}", q4.display());
    let msg = run(&["--serve", "--model", &q4_cli, "--q4-direct", h6, "--parallel", "2",
        "--q4-direct-nic", nic, "--q4-direct-g2r1", "reports", "--q4-direct-plan", "token"]);
    assert!(msg.contains("original") && msg.contains("Qwen4 Direct batch"), "{msg}");
    assert!(pending.exists() && !trial.exists());
    for args in [
        &["--serve", "--q4-direct-nic", nic][..],
        &["--serve", "--h6", h6, "--mock-engine", "--q4-direct-nic", nic],
        &["--serve", "--h6", h6, "--q4-direct-nic", nic, "--q4-direct-plan", "windowed"],
        &["--serve", "--model", &cli, "--q3-direct", h6, "--q4-direct-nic", nic],
    ] {
        let msg = run(args);
        assert!(msg.contains("Qwen4 Direct model") || msg.contains("diagnostic"), "{msg}");
        assert!(pending.exists() && !trial.exists(), "{args:?}");
    }

    // Overriding the saved lane count allows the pair. Observatory requires
    // the restored profile. This tiny fixture stops at the geometry check.
    for extra in [&[][..], &["--q4-direct-g2r1", "reports", "--q4-direct-plan", "token"]] {
        std::fs::write(&pending, &line).unwrap();
        let mut args = vec!["--observatory", "--serve", "--max-ctx", "16384",
            "--parallel", "saved=1", "--q4-direct-nic", nic];
        args.extend_from_slice(extra);
        let msg = c.reject(&args, &[
            ("GAUDIUM_MODEL", ""), ("GAUDIUM_MODEL_REGISTRY", reg.to_str().unwrap()),
            ("GAUDIUM_H6", h6),
        ]);
        assert!(msg.contains("Direct alias saved requires Qwen4-35B-A3B"), "{msg}");
        assert!(!pending.exists() && trial.exists());
    }

    // Weight edits and steering belong to a routed server too: the rules of a standalone model must
    // not refuse them before the saved alias is checked. An option that no Direct model takes
    // still ends the start first and leaves the registry alone.
    let patch = c.0.join("edit.json");
    std::fs::write(&patch, r#"{"format":"gaudium-patch-1","name":"x","weights":[{"tensor":"norm.weight","op":"zero"}]}"#).unwrap();
    let steer = c.0.join("steer.json");
    std::fs::write(&steer, r#"{"format":"gaudium-patch-1","name":"dimmer","title":"Refusal dimmer","model":"m","hidden":4,"x_base":128,"steer":{"layers":[{"layer":0,"direction":"AACAPwAAAAAAAAAAAAAAAA==","mean_base":2.0,"std_base":1.5,"mean_target":10.0}]}}"#).unwrap();
    let named = format!("saved={}", patch.display());
    let record = c.0.join("flight");
    for (extra, taken) in [
        (["--weight-patch", named.as_str()], true),
        (["--steer", steer.to_str().unwrap()], true),
        (["--flight-recorder", record.to_str().unwrap()], false),
    ] {
        std::fs::write(&pending, &line).unwrap();
        let _ = std::fs::remove_file(&trial);
        let rest = ["--serve", "--h6", h6, "--max-ctx", "16384", "--parallel", "saved=1", "--q4-direct-nic", nic];
        let msg = run(&[&extra[..], &rest].concat());
        assert_eq!(msg.contains("Direct alias saved requires Qwen4-35B-A3B"), taken, "{extra:?}: {msg}");
        assert_eq!((pending.exists(), trial.exists()), (!taken, taken), "{extra:?}: {msg}");
        assert!(!record.exists(), "owner validation must precede flight recorder setup");
        assert!(std::fs::read_dir(nic).unwrap().next().is_none(), "a refused owner must leave the NIC profile alone");
    }

    // Both an empty registry and one with a stock owner must carry the
    // explicit pair through restore. A batch cannot honor that pair.
    for mixed in [false, true] {
        std::fs::write(&pending, format!("{}{line}", if mixed { stock.as_str() } else { "" })).unwrap();
        let mut args = vec!["--observatory", "--serve", "--h6", h6, "--max-ctx", "16384",
            "--q4-direct-nic", nic, "--q4-direct-g2r1", "reports", "--q4-direct-plan", "token"];
        if mixed {
            args.extend(["--direct-nic", c.0.to_str().unwrap()]);
        }
        let msg = run(&args);
        assert!(msg.contains("saved") && msg.contains("Qwen4 Direct batch"), "{msg}");
        assert!(!pending.exists() && trial.exists());
        assert_eq!(std::fs::read_to_string(&active).unwrap(), "");
    }

    // The next start uses active. Neither an empty registry nor a surviving
    // stock model can satisfy an explicit Qwen4 request.
    for (kept, extra) in [
        ("", &["--q4-direct-nic", nic][..]),
        ("", &["--q4-direct-g2r1", "reports", "--q4-direct-plan", "token"]),
        (&stock, &["--q4-direct-nic", nic]),
    ] {
        std::fs::write(&active, kept).unwrap();
        let mut args = vec!["--serve", "--h6", h6];
        args.extend_from_slice(extra);
        let msg = run(&args);
        assert!(msg.contains("require a Qwen4 Direct model"), "{msg}");
    }
    std::fs::write(&active, "").unwrap();
    let msg = run(&["--serve", "--h6", h6, "--direct-nic", nic]);
    assert!(msg.contains("--direct-nic requires"), "{msg}");
    let msg = c.reject(&["--serve", "--h6", h6, "--q4-direct-nic", nic], &[]);
    assert!(msg.contains("require a Qwen4 Direct model"), "{msg}");
}

#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn serve_warns_for_options_and_patches_of_a_skipped_registration() {
    let c = Checkpoint::new("registry-skipped-options");
    let reg = c.0.join("registry");
    let reports = c.0.join("reports");
    let missing = c.0.join("gone");
    std::fs::create_dir(&reg).unwrap();
    std::fs::create_dir(&reports).unwrap();
    std::fs::write(reg.join("roots"), c.0.to_str().unwrap()).unwrap();
    let active = reg.join("active");
    // The models that stay come from the registry too: one of the command line would end at the made-up H6 file.
    let entry = |id: &str, dir: &std::path::Path| format!(r#"{{"id":"{id}","path":"{}","context":4096}}"#, dir.display());
    let accepted = entry("gone", &missing);
    let served = c.0.join("served");
    std::fs::create_dir(&served).unwrap();
    let stock = entry("stock", &served);
    std::fs::write(&active, format!("{stock}\n{accepted}\n")).unwrap();

    let tok = gaudium::tokenizer::test_tokenizer_json(&[("<|endoftext|>", true)]);
    std::fs::copy(c.0.join("config.json"), served.join("config.json")).unwrap();
    std::fs::write(served.join("tokenizer.json"), &tok).unwrap();
    std::fs::write(served.join("model.safetensors"), [2, 0, 0, 0, 0, 0, 0, 0, b'{', b'}']).unwrap();
    let h6 = c.0.join("common.h6");
    std::fs::write(&h6, b"h6").unwrap();
    let patch = c.0.join("edit.json");
    std::fs::write(&patch, r#"{"format":"gaudium-patch-1","name":"trim","weights":[{"tensor":"norm.weight","op":"zero"}]}"#).unwrap();
    let gone_patch = format!("gone={}", patch.display());
    let args = [
        "--serve", "--lazy", "--h6", h6.to_str().unwrap(),
        "--q4-direct-nic", reports.to_str().unwrap(), "--q4-direct-g2r1", "reports", "--q4-direct-plan", "token",
    ];
    let run = |more: &[&str]| c.reject(
        &[more, &args[..]].concat(),
        &[("GAUDIUM_MODEL", ""), ("GAUDIUM_MODEL_REGISTRY", reg.to_str().unwrap())],
    );
    let msg = run(&["--weight-patch", &gone_patch, "--allow-runtime-patch", &gone_patch]);
    assert!(msg.contains("WARNING: --q4-direct-nic, --q4-direct-g2r1, --q4-direct-plan unused"), "{msg}");
    assert!(msg.contains("registry entry for model 'gone' was skipped"), "{msg}");
    assert!(msg.contains("WARNING: --weight-patch 'trim' unused for model 'gone'"), "{msg}");
    assert!(msg.contains("WARNING: --allow-runtime-patch 'trim' unused for model 'gone'"), "{msg}");
    assert!(msg.contains("Direct alias stock"), "{msg}");
    assert!(!msg.contains("Qwen4 schedule flags require"), "{msg}");

    let unknown_patch = format!("unknown={}", patch.display());
    let msg = run(&["--weight-patch", &unknown_patch]);
    assert!(msg.contains("weight patches: unknown model 'unknown'"), "{msg}");

    let q4 = c.0.join("q4");
    std::fs::create_dir(&q4).unwrap();
    let config = include_str!("data/qwen4-moe.json")
        .replace(r#""num_experts": 16"#, r#""num_experts": 256"#)
        .replace(r#""num_experts_per_tok": 4"#, r#""num_experts_per_tok": 8"#);
    std::fs::write(q4.join("config.json"), config).unwrap();
    std::fs::copy(served.join("tokenizer.json"), q4.join("tokenizer.json")).unwrap();
    std::fs::copy(served.join("model.safetensors"), q4.join("model.safetensors")).unwrap();
    std::fs::write(&active, format!("{}\n{accepted}\n", entry("q4", &q4))).unwrap();
    let msg = c.reject(
        &["--serve", "--lazy", "--h6", h6.to_str().unwrap(), "--direct-nic", reports.to_str().unwrap()],
        &[("GAUDIUM_MODEL", ""), ("GAUDIUM_MODEL_REGISTRY", reg.to_str().unwrap())],
    );
    assert!(msg.contains("WARNING: --direct-nic unused because the registry entry for model 'gone' was skipped"), "{msg}");

    // A skipped checkpoint whose metadata still identifies it as stock does
    // not account for Qwen4's controls.
    std::fs::write(&active, format!("{stock}\n{accepted}\n")).unwrap();
    std::fs::create_dir(&missing).unwrap();
    std::fs::copy(c.0.join("config.json"), missing.join("config.json")).unwrap();
    let msg = run(&[]);
    assert!(msg.contains("require a Qwen4 Direct model"), "{msg}");
    assert!(!msg.contains("--q4-direct-plan unused"), "{msg}");

    // A new entry still rolls back on the same missing checkpoint.
    std::fs::remove_dir_all(&missing).unwrap();
    std::fs::write(&active, &stock).unwrap();
    let pending = reg.join("pending");
    std::fs::write(&pending, &accepted).unwrap();
    let msg = run(&[]);
    assert!(msg.contains("model registry: Checkpoint path does not exist"), "{msg}");
    assert!(!pending.exists() && reg.join("trial").exists());
    assert_eq!(std::fs::read_to_string(&active).unwrap(), stock);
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

    let run_past_h6 = |args: &[String], env: &[(&str, &str)]| -> String {
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        c.reject_past_h6(&args, &[&[("GAUDIUM_MODEL", "")][..], env].concat())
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
    // all pass Qwen4 option validation and reach the size of the card. The registry names the models:
    // aliases of the command line would end at the made-up H6 file.
    let saved = |id: &str, lanes: u64| {
        format!(r#"{{"id":"{id}","path":"{}","draft":"","context":8192,"parallel":{lanes}}}"#, q4.display())
    };
    let _ = std::fs::remove_file(&pending);
    for (a_lanes, b_lanes, extra) in [
        (2, 2, vec![]),
        (1, 2, vec![]),
        (1, 1, vec!["--q4-direct-g2r1", "reports", "--q4-direct-plan", "token"]),
    ] {
        std::fs::write(reg.join("active"), format!("{}\n{}\n", saved("a", a_lanes), saved("b", b_lanes))).unwrap();
        let mut args: Vec<String> = vec![
            "--serve".into(), "--lazy".into(), "--no-vision".into(),
            "--max-ctx".into(), "8192".into(),
            "--h6".into(), valid_h6.to_string_lossy().into(),
        ];
        args.extend(extra.iter().map(|s| s.to_string()));
        let err = run(&args, &[("GAUDIUM_MODEL_REGISTRY", reg.to_str().unwrap())]);
        assert!(
            err.contains("Direct alias a: the card's HBM size is unknown") && !err.contains("skipped"),
            "{a_lanes} {b_lanes} {extra:?}: {err}"
        );
        // (which build refused is told, and once)
        assert_eq!(err.matches(concat!("[server] gaudium ", env!("CARGO_PKG_VERSION"))).count(), 1, "{err}");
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
    let reg_reject = run_past_h6(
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
    let cli_batch_override = run_past_h6(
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
        img_bad_q4.contains("GAUDIUM_MODEL_REGISTRY"),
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
            "-direct-model needs an H6 file", // (the conflict comes behind it: `routed_server_rejects_missing_or_conflicting_owners_before_card_or_calibration`)
        ),
        (
            "single-q4-with-legacy-q3-selector",
            vec![
                "--serve".into(), "--lazy".into(), "--no-vision".into(),
                "--max-ctx".into(), "4096".into(), "--parallel".into(), "1".into(),
                "--model".into(), a_arg.clone(),
                "--q3-direct".into(), valid_h6.to_string_lossy().into(),
            ],
            "-direct-model needs an H6 file", // (the conflict comes behind it: `routed_server_rejects_missing_or_conflicting_owners_before_card_or_calibration`)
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

    // A saved one-lane Qwen4 with a restored pending 2-lane Qwen4 entry still reports the Qwen4 batch
    // refusal BEFORE any ambiguous multi-card control-node HBM error.
    std::fs::write(reg.join("active"), "").unwrap();
    std::fs::write(&pending, format!("{}\n{batch_pending}\n", saved("a", 1))).unwrap();
    let batch_before_hbm = run_no_ctrl(
        &[
            "--serve".into(), "--lazy".into(), "--no-vision".into(),
            "--max-ctx".into(), "8192".into(), "--parallel".into(), "1".into(),
            "--h6".into(), valid_h6.to_string_lossy().into(),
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
    use std::net::TcpStream;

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
    let q3_h6 = c.0.join("q3.h6");
    let q4_h6 = c.0.join("q4.h6");
    std::fs::write(&q3_h6, b"q3").unwrap();
    std::fs::write(&q4_h6, b"q4").unwrap();

    let q3_h6 = q3_h6.to_str().unwrap();
    let q4_h6 = q4_h6.to_str().unwrap();
    for (idx, owner_args) in [
        &["--q3-direct", q3_h6, "--q4-direct", q4_h6][..],
        &["--q3-direct", q3_h6, "--h6", q4_h6],
        &["--h6", q4_h6],
    ]
    .into_iter()
    .enumerate()
    {
        let log = c.0.join(format!("routed-server-{idx}.log"));
        let child = c
            .isolated_command()
            .env_remove("GAUDIUM_MODEL")
            .env_remove("GAUDIUM_FP8_ACT")
            .args(owner_args)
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
                "0",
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
            .stderr(std::fs::File::create(&log).unwrap())
            .spawn()
            .unwrap();
        let mut guard = ChildGuard(child);

        let addr = server_addr::wait_for_listening(&mut guard.0, &log)
            .unwrap_or_else(|e| panic!("routed {e}"));
        let mut stream = TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(60)))
            .unwrap();

        let body = r#"{"action":"setup"}"#;
        let req = format!(
            "POST /gaudium/engine HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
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
        (&["--serve", "--vdec-split", "0,1"][..], "--vdec-split has been retired"),
        (&["serve", "--vdec-split=0.5,0.5"][..], "--vdec-split has been retired"),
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
            "--mme-firmware is not used by Direct engines",
        ),
        (
            &["--nic-firmware", "missing", "--vision-suite", "missing.json"][..],
            "--nic-firmware is not used by Direct engines",
        ),
        (
            &["--circuit-breaker", "--vision-suite", "missing.json"][..],
            "--circuit-breaker has been retired: the logits of every request are checked for NaN and infinity without it. Omit",
        ),
        (
            &["--busy-wait", "100", "--vision-suite", "missing.json"][..],
            "watchdog, wait, recorder and other global runtime controls are unsupported",
        ),
        (
            &["--flight-recorder", fr_str, "--vision-suite", "missing.json"][..],
            "--flight-recorder is not supported by Direct engines",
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
            "--prefix-park-gb",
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
        own_card: false,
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
            assert!(msg.contains("--flight-recorder is not supported by Direct engines"), "{args:?} {msg}");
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
    let store = c.0.join("store");
    let store_front = ["--prompt-store", store.to_str().unwrap()];
    for (flag, why) in [
        ("--g4-direct", "conflicts with the checkpoint"),
        ("--ik2-direct", "no FP8 activation scale collector"),
    ] {
        let msg = c.reject(&[&store_front[..], &["--fp8-calibrate", flag, "file"]].concat(), &[]);
        assert!(msg.contains(why) && !store.exists(), "{flag} {msg}");
    }
}
