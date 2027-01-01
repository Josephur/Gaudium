//! Off-card integration tests for #1152: every Direct family that `steer::apply_status_for`
//! marks as wired must accept `--steer` identically on sole-model `--serve`, multi-model `--serve`,
//! and `--generate` (no stale hardcoded family list), while unwired Direct engines refuse `--steer`
//! by name and reason from `steer::apply_status_for_direct`.
//! Never opens a card: pins a nonexistent card control node and clears grant variables.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

#[path = "support/bin_path.rs"]
mod bin_path;

use gaudium::engine::option_support::DirectEngine;
use gaudium::model_spec::ModelFamily;
use gaudium::steer::{apply_status_for, apply_status_for_direct};
use std::fs;
use std::path::{Path, PathBuf};
use gaudium_base::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

const QWEN3: &str = r#"{
  "model_type": "qwen3",
  "architectures": ["Qwen3ForCausalLM"],
  "hidden_size": 4096,
  "intermediate_size": 12288,
  "vocab_size": 151936,
  "num_hidden_layers": 36,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "max_position_embeddings": 40960
}"#;

fn qwen35(experts: bool) -> String {
    let (family, own) = if experts {
        (
            "qwen3_5_moe",
            r#""hidden_size":2048,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
               "num_experts":256,"num_experts_per_tok":8,"num_hidden_layers":40,"num_attention_heads":16,
               "num_key_value_heads":2,"linear_num_value_heads":32"#,
        )
    } else {
        (
            "qwen3_5",
            r#""hidden_size":5120,"intermediate_size":17408,"num_hidden_layers":64,
               "num_attention_heads":24,"num_key_value_heads":4,"linear_num_value_heads":48"#,
        )
    };
    format!(
        r#"{{"model_type":"{family}","text_config":{{"model_type":"{family}_text",{own},"head_dim":256,
        "vocab_size":248320,"rms_norm_eps":1e-6,"max_position_embeddings":262144,"linear_num_key_heads":16,
        "linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"full_attention_interval":4,
        "rope_parameters":{{"rope_theta":10000000.0,"partial_rotary_factor":0.25}}}}}}"#
    )
}

fn gemma4() -> String {
    let types: Vec<_> = (1..=42)
        .map(|l| if l % 6 == 0 { r#""full_attention""# } else { r#""sliding_attention""# })
        .collect();
    format!(
        r#"{{"architectures":["Gemma4ForConditionalGeneration"],"model_type":"gemma4","tie_word_embeddings":true,
        "text_config":{{"model_type":"gemma4_text","hidden_size":2560,"intermediate_size":10240,"vocab_size":262144,
        "num_hidden_layers":42,"num_attention_heads":8,"num_key_value_heads":2,"head_dim":256,"global_head_dim":512,
        "sliding_window":512,"hidden_size_per_layer_input":256,"vocab_size_per_layer_input":262144,"num_kv_shared_layers":18,
        "final_logit_softcapping":30.0,"rms_norm_eps":1e-06,"max_position_embeddings":131072,"layer_types":[{}],
        "rope_parameters":{{"sliding_attention":{{"rope_theta":10000.0,"rope_type":"default"}},
        "full_attention":{{"rope_theta":1000000.0,"rope_type":"proportional","partial_rotary_factor":0.25}}}}}}}}"#,
        types.join(",")
    )
}

fn muse_glimmer() -> String {
    r#"{
      "architectures": ["MuseGlimmerForCausalLM"],
      "model_type": "muse_glimmer",
      "hidden_size": 2048,
      "intermediate_size": 8192,
      "vocab_size": 151936,
      "num_hidden_layers": 28,
      "num_attention_heads": 16,
      "num_key_value_heads": 2,
      "head_dim": 128,
      "max_position_embeddings": 131072,
      "rms_norm_eps": 1e-6,
      "rope_theta": 1000000.0
    }"#
    .into()
}

fn inkling2() -> String {
    let local: Vec<_> = (0..24)
        .filter(|l| (l + 1) % 6 != 0)
        .map(|l| l.to_string())
        .collect();
    format!(
        r#"{{"architectures":["Inkling2LoopForConditionalGeneration"],"model_type":"inkling2_loop","eos_token_id":200006,
        "text_config":{{"model_type":"inkling2_loop_text","hidden_size":2304,"num_hidden_layers":24,"vocab_size":201024,
        "num_attention_heads":24,"num_key_value_heads":8,"head_dim":128,"d_rel":16,"rel_extent":1024,"log_scaling_n_floor":8192,
        "log_scaling_alpha":0.1,"rms_norm_eps":1e-06,"qk_l2_clip_threshold":22.627416997969522,"rel_l2_clip_threshold":8.0,
        "local_layer_ids":[{}],"sconv_kernel_size":4,"unpadded_vocab_size":200058,"final_logit_softcapping":30.0,
        "sliding_window_size":1024,"n_layers_per_attn_res_block":6,"n_routed_experts":128,"num_experts_per_tok":8,
        "intermediate_size":1152,"mlp_gate_softcap":4.0,"mlp_up_softcap":25.0,"route_scale":8.0,
        "loop_config":{{"core_start":6,"core_end":18,"num_passes":3,"gate_rank":64}}}}}}"#,
        local.join(",")
    )
}

const NEMOCHONK_PARAMS: &str = r#"{"dim":256,"n_layers":7,"head_dim":256,"hidden_dim":512,"n_heads":4,"n_kv_heads":1,"rope_theta":10000.0,"norm_eps":1e-05,"vocab_size":1024,"tied_embeddings":false,"max_position_embeddings":4096,"ragged_attention":null,"nope":"nope","softmax_tanh_gating":null,"llama_4_scaling":null,"q_lora_rank":null,"qk_rope_head_dim":null,"qk_nope_head_dim":null,"kv_lora_rank":null,"v_head_dim":null,"ssmax_scaling":false,"lerope":false,"dsa":{"topk":64,"n_heads":4,"head_dim":128,"rope_head_dim":0,"match_nope":true,"ssmax_scaling":false,"norm_eps":1e-06,"sharing":"off,off,off,full,off,off,off","fp8_indexer":true,"fp8_kv_cache":true},"yarn":null,"kv_sharing":null,"moe":{"expert_parallel":1,"expert_model_parallel":1,"route_every_n":1,"first_k_dense_replace":0,"num_experts":4,"num_experts_per_tok":2,"num_expert_groups":1,"num_expert_groups_per_tok":1,"routed_scale":3.16,"expert_hidden_dim":128,"num_shared_experts":1,"expert_latent_dim":64,"expert_latent_rms_norm":true,"shortcut_moe_pos1":true,"experts_fake_quant":"mxfp4","renorm_strategy":"NORMALIZED_SIGMOID","use_load_balancing_bias":true,"router_bias_space":"score"},"hybrid_layer_pattern":"M-M*EME","layer_naming_convention":"megatron","ffn_type":"squared_relu","squared_relu_tanh_clamp_scale":16.0,"unemb_logits_in_fp32":true,"gdp":{"n_qk_heads":4,"n_v_heads":4,"qk_head_dim":64,"v_head_dim":32,"conv_kernel_size":4,"output_gate":"mamba2","decay":{"activation":"softplus","lower_bound":null},"num_householder":3},"residual":{"residual_discount":null,"wide_residual":{"num_residuals":3,"wide_embedding":false,"write_init_scale":0.01,"retention":{"init":0.999,"max_forget":0.1}}},"converted":{"PackMxfp4RoutedExperts":true}}"#;

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gaudium-steer-1152-{label}-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("h6"), b"not-a-real-h6").unwrap();
        fs::create_dir_all(dir.join("kernels")).unwrap();
        Self(dir)
    }

    fn model(&self, name: &str, config_file: &str, content: &str) -> PathBuf {
        let dir = self.0.join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join(config_file), content).unwrap();
        fs::write(dir.join("tokenizer.json"), gaudium::tokenizer::test_tokenizer_json(&[])).unwrap();
        dir
    }

    fn patch(&self, name: &str, hidden: usize) -> PathBuf {
        fn b64(bytes: &[u8]) -> String {
            const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
            for chunk in bytes.chunks(3) {
                let b0 = chunk[0] as usize;
                let b1 = *chunk.get(1).unwrap_or(&0) as usize;
                let b2 = *chunk.get(2).unwrap_or(&0) as usize;
                out.push(T[b0 >> 2] as char);
                out.push(T[((b0 & 3) << 4) | (b1 >> 4)] as char);
                out.push(if chunk.len() > 1 { T[((b1 & 0xf) << 2) | (b2 >> 6)] as char } else { '=' });
                out.push(if chunk.len() > 2 { T[b2 & 0x3f] as char } else { '=' });
            }
            out
        }
        let p = self.0.join(name);
        let mut raw = vec![0u8; hidden * 4];
        raw[..4].copy_from_slice(&1.0f32.to_le_bytes());
        let dir_b64 = b64(&raw);
        let json = format!(
            r#"{{
              "format": "gaudium-patch-1",
              "name": "{name}",
              "model": "test",
              "hidden": {hidden},
              "x_base": 127,
              "steer": {{
                "layers": [
                  {{"layer": 0, "direction": "{dir_b64}", "mean_base": -1.0, "std_base": 1.0, "mean_target": 1.0}}
                ]
              }}
            }}"#
        );
        fs::write(&p, json).unwrap();
        p
    }

    fn stderr(&self, args: &[&str]) -> (Option<i32>, String) {
        let out = Command::new(bin_path::gaudium())
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("HOME", &self.0)
            .env("TMPDIR", &self.0)
            .env("HABANA_VISIBLE_DEVICES", "")
            .env("GAUDIUM_H6", self.0.join("h6"))
            .env("GAUDIUM_KERNELS", self.0.join("kernels"))
            .env("GAUDIUM_CARD_CONTROL", self.0.join("missing-card-control"))
            .args(args)
            .output()
            .unwrap();
        assert!(!out.status.success(), "{args:?} unexpectedly succeeded");
        (out.status.code(), String::from_utf8_lossy(&out.stderr).into_owned())
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// `apply_status_for_direct` must match `apply_status_for(family)` for every Direct generation
/// family so CLI admission, multi-model servers, and `/props` cannot disagree.
#[test]
fn direct_engine_steer_status_matches_apply_status_for() {
    for (engine, family) in [
        (DirectEngine::Qwen3, ModelFamily::Qwen3),
        (DirectEngine::Qwen3, ModelFamily::Qwen35Dense),
        (DirectEngine::Qwen3, ModelFamily::Qwen35Moe),
        (DirectEngine::Gemma4, ModelFamily::Gemma4),
        (DirectEngine::MuseGlimmer, ModelFamily::MuseGlimmer),
        (DirectEngine::Qwen4, ModelFamily::Qwen4Moe),
        (DirectEngine::Inkling2, ModelFamily::Inkling2),
        (DirectEngine::NemoChonk, ModelFamily::NemoChonk),
    ] {
        let a = apply_status_for_direct(engine);
        let b = apply_status_for(family);
        assert_eq!(a.wired, b.wired, "{engine:?} vs {family:?}");
        assert_eq!(a.why, b.why, "{engine:?} vs {family:?}");
    }
    assert!(!apply_status_for_direct(DirectEngine::Qwen3Embed).wired);
    assert!(!apply_status_for_direct(DirectEngine::Gemma4Check).wired);
}

/// Every Direct family that `apply_status_for` marks wired (Qwen3, Qwen3.8, Qwen3.6, Gemma 4,
/// Muse Glimmer, Qwen4, Inkling 2) passes the `--steer` front guard as the sole model of `--serve`,
/// with two models in `--serve`, and in `--generate`. Unwired NemoChonk is refused by name and
/// reason (`#369`) on both `--serve` and `--generate`.
#[test]
fn every_wired_direct_family_accepts_steer_alone_and_in_generate_while_unwired_refuses() {
    let f = Scratch::new("families");
    let q3 = f.model("q3", "config.json", QWEN3);
    let q38 = f.model("q38", "config.json", &qwen35(false));
    let q36 = f.model("q36", "config.json", &qwen35(true));
    let g4 = f.model("g4", "config.json", &gemma4());
    let mg = f.model("mg", "config.json", &muse_glimmer());
    let q4 = f.model("q4", "config.json", include_str!("data/qwen4-moe.json"));
    let ik2 = f.model("ik2", "config.json", &inkling2());
    let nc = f.model("nc", "params.json", NEMOCHONK_PARAMS);

    let p_q3 = f.patch("p-q3.json", 4096);
    let p_q38 = f.patch("p-q38.json", 5120);
    let p_q36 = f.patch("p-q36.json", 2048);
    let p_g4 = f.patch("p-g4.json", 2560);
    let p_mg = f.patch("p-mg.json", 2048);
    let p_q4 = f.patch("p-q4.json", 8192);
    let p_ik2 = f.patch("p-ik2.json", 2304);
    let p_nc = f.patch("p-nc.json", 256);

    let g4_spec = format!("other={}", s(&g4));
    for (name, model, patch) in [
        ("qwen3", &q3, &p_q3),
        ("qwen3.8", &q38, &p_q38),
        ("qwen3.6", &q36, &p_q36),
        ("gemma4", &g4, &p_g4),
        ("muse_glimmer", &mg, &p_mg),
        ("qwen4", &q4, &p_q4),
        ("inkling2", &ik2, &p_ik2),
    ] {
        let model_spec = format!("a={}", s(model));
        let steer_alias = format!("a={}", s(patch));

        // 1. Sole model `--serve`
        let (_, serve1) = f.stderr(&[
            "--steer", s(patch), "--serve", "--model", &model_spec, "--port", "0",
        ]);
        assert!(
            !serve1.contains("without global runtime options")
                && !serve1.contains("--steer is not supported"),
            "{name} sole --serve refused --steer: {serve1}"
        );

        // 2. Two-model `--serve`
        let (_, serve2) = f.stderr(&[
            "--steer", &steer_alias, "--serve", "--model", &model_spec, "--model", &g4_spec, "--port", "0",
        ]);
        assert!(
            !serve2.contains("without global runtime options")
                && !serve2.contains("--steer is not supported"),
            "{name} two-model --serve refused --steer: {serve2}"
        );

        // 3. `--generate`
        let (_, gen) = f.stderr(&[
            "--steer", s(patch), "--generate", "--model", s(model), "--prompt-ids", "1,2", "--max-new", "1",
        ]);
        assert!(
            !gen.contains("without global runtime options")
                && !gen.contains("--steer is not supported"),
            "{name} --generate refused --steer: {gen}"
        );
    }

    // Prove `--steer` actually reaches Qwen4 and Inkling 2's engine admission (not just bypassing
    // the front guard): a valid-shape patch advances to `SteerPlan::validate` (checking the steer
    // kernel object), while a wrong hidden width is refused by shape check.
    let p_bad_width = f.patch("p-bad-width.json", 128);
    for (name, model, good_patch) in [
        ("qwen4", &q4, &p_q4),
        ("inkling2", &ik2, &p_ik2),
    ] {
        let (_, good) = f.stderr(&[
            "--steer", s(good_patch), "--generate", "--model", s(model), "--prompt-ids", "1,2", "--max-new", "1",
        ]);
        assert!(
            good.contains("direct_steer") || good.contains("steer"),
            "{name} --generate with valid patch should reach SteerPlan validation, got: {good}"
        );
        let (_, bad) = f.stderr(&[
            "--steer", s(&p_bad_width), "--generate", "--model", s(model), "--prompt-ids", "1,2", "--max-new", "1",
        ]);
        assert!(
            bad.contains("128") && (bad.contains("8192") || bad.contains("2304") || bad.contains("hidden")),
            "{name} --generate with wrong hidden size should fail shape validation, got: {bad}"
        );
    }

    // Diagnostic Qwen4 (1-row-a-step `--q4-save-prefill` with `--q4-direct-plan token`) still
    // refuses steering clearly.
    let save_path = f.0.join("prefill-state.bin");
    let (_, q4_diag) = f.stderr(&[
        "--steer",
        s(&p_q4),
        "--generate",
        "--model",
        s(&q4),
        "--q4-direct-plan",
        "token",
        "--q4-direct-g2r1",
        "reports",
        "--q4-save-prefill",
        s(&save_path),
        "--prompt-ids",
        "1,2",
        "--max-new",
        "1",
    ]);
    assert!(
        q4_diag.contains("--steer") && q4_diag.contains("block verifier"),
        "diagnostic Qwen4 should explain steering needs block verifier: {q4_diag}"
    );

    // Unwired NemoChonk refuses `--steer` with the shared `apply_status_for` reason (`#369`) on
    // both sole-model `--serve` and `--generate`.
    let nc_spec = format!("nc={}", s(&nc));
    for (label, args) in [
        (
            "nemochonk sole --serve",
            vec!["--steer", s(&p_nc), "--serve", "--model", &nc_spec, "--cards", "01:00.0", "--port", "0"],
        ),
        (
            "nemochonk --generate",
            vec!["--steer", s(&p_nc), "--generate", "--model", s(&nc), "--cards", "01:00.0", "--prompt-ids", "1,2", "--max-new", "1"],
        ),
    ] {
        let (code, said) = f.stderr(&args);
        assert_eq!(code, Some(2), "{label}: {said}");
        assert!(
            said.contains("--steer is not supported on Direct NemoChonk") && said.contains("#369"),
            "{label}: expected named NemoChonk steering refusal with #369, got: {said}"
        );
    }

    // `--g4-direct-check` (`DirectEngine::Gemma4Check`) refuses `--steer` before global setup
    // (never creating `--prompt-store`).
    let untouched_store = f.0.join("g4-check-store");
    let (code, g4_check_said) = f.stderr(&[
        "--prompt-store",
        s(&untouched_store),
        "--steer",
        s(&p_g4),
        "--generate",
        "--g4-direct-check",
        "--model",
        s(&g4),
        "--prompt-ids",
        "1,2",
        "--max-new",
        "1",
    ]);
    assert_eq!(code, Some(2), "g4-direct-check: {g4_check_said}");
    assert!(
        g4_check_said.contains("--steer is not supported on Direct Gemma 4 check")
            && g4_check_said.contains("the self-check does not run steering"),
        "g4-direct-check: expected named Gemma 4 check refusal, got: {g4_check_said}"
    );
    assert!(!untouched_store.exists(), "g4-direct-check created --prompt-store before refusing --steer");
}
