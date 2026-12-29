//! Hardware-free integration tests for the shared standalone Direct loader (`engine::load_engine`
//! and `engine::DirectLoad`) matched against the CLI standalone modes.

use gaudium::engine::direct_target::DirectTarget;
use gaudium::engine::option_support::DirectEngine;
use gaudium::engine::qwen3::spec::{SpecConfig, SpecMethod};
use gaudium::engine::{load_engine, DirectLoad, EngineConfig};
use gaudium::model_spec::ModelFamily;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

static ENV_LOCK: Mutex<()> = Mutex::new(());

struct EnvGuard {
    saved: Vec<(String, Option<std::ffi::OsString>)>,
}

impl EnvGuard {
    fn set(vars: &[(&str, Option<&str>)]) -> Self {
        let mut saved = Vec::with_capacity(vars.len());
        for &(k, v) in vars {
            saved.push((k.to_owned(), std::env::var_os(k)));
            match v {
                Some(val) => std::env::set_var(k, val),
                None => std::env::remove_var(k),
            }
        }
        Self { saved }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (k, v) in self.saved.drain(..).rev() {
            match v {
                Some(val) => std::env::set_var(k, val),
                None => std::env::remove_var(k),
            }
        }
    }
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gaudium-direct-entry-{label}-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn checkpoint(&self, name: &str, filename: &str, content: &str) -> PathBuf {
        let dir = self.0.join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join(filename), content).unwrap();
        dir
    }

    fn h6(&self) -> PathBuf {
        let p = self.0.join("dummy.h6");
        fs::write(&p, b"h6-stub").unwrap();
        p
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn cli_stderr(model_dir: &Path, args: &[&str], env: &[(&str, &str)]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_gaudium"))
        .env_remove("GAUDIUM_H6")
        .env_remove("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT")
        .env_remove("GAUDIUM_QUEUE_CONFIG")
        .env("GAUDIUM_MODEL", model_dir)
        .env("GAUDIUM_KERNELS", model_dir.join("missing-kernels"))
        .envs(env.iter().copied())
        .args(args)
        .output()
        .unwrap();
    assert!(!out.status.success(), "{args:?}");
    String::from_utf8(out.stderr).unwrap()
}

const QWEN3_CONFIG: &str = r#"{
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

const QWEN4_CONFIG: &str = r#"{
  "architectures": ["Qwen4MoeForConditionalGeneration"],
  "model_type": "qwen4_moe",
  "text_config": {
    "model_type": "qwen4_moe_text",
    "hidden_size": 2048,
    "vocab_size": 248320,
    "num_hidden_layers": 40,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_conv_kernel_dim": 4,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "max_position_embeddings": 262144
  }
}"#;

const GEMMA4_CONFIG: &str = r#"{
  "architectures": ["Gemma4ForConditionalGeneration"],
  "model_type": "gemma4",
  "text_config": {
    "model_type": "gemma4_text",
    "hidden_size": 2560,
    "intermediate_size": 10240,
    "vocab_size": 262144,
    "num_hidden_layers": 6,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "global_head_dim": 512,
    "sliding_window": 512,
    "max_position_embeddings": 131072,
    "layer_types": ["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"],
    "rope_parameters": {
      "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
      "full_attention": {"rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 0.25}
    }
  }
}"#;

const INKLING2_CONFIG: &str = r#"{
  "architectures": ["Inkling2LoopForConditionalGeneration"],
  "model_type": "inkling2_loop",
  "text_config": {
    "model_type": "inkling2_loop_text",
    "hidden_size": 2304,
    "num_hidden_layers": 24,
    "vocab_size": 201024,
    "num_attention_heads": 24,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "d_rel": 16,
    "rel_extent": 1024,
    "log_scaling_n_floor": 8192,
    "log_scaling_alpha": 0.1,
    "rms_norm_eps": 1e-6,
    "local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
    "sconv_kernel_size": 4,
    "sliding_window_size": 1024,
    "n_layers_per_attn_res_block": 6,
    "n_routed_experts": 128,
    "num_experts_per_tok": 8,
    "intermediate_size": 1152,
    "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64}
  }
}"#;

const MUSE_CONFIG: &str = r#"{
  "architectures": ["MuseGlimmerForConditionalGeneration"],
  "model_type": "muse_glimmer",
  "text_config": {
    "model_type": "muse_glimmer_text",
    "hidden_size": 6656,
    "intermediate_size": 19968,
    "vocab_size": 202048,
    "num_hidden_layers": 4,
    "num_attention_heads": 32,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "sliding_window": 2048,
    "max_position_embeddings": 1048576,
    "layer_types": ["sliding_attention","sliding_attention","sliding_attention","full_attention"],
    "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0],
    "qk_scale_factor": 3.87,
    "output_multiplier": 0.19611613513818404,
    "final_logit_softcapping": 20.0,
    "tie_word_embeddings": false
  }
}"#;

const NEMOCHONK_PARAMS: &str = r#"{
  "dim": 3072,
  "n_layers": 72,
  "head_dim": 256,
  "hidden_dim": 12288,
  "n_heads": 16,
  "n_kv_heads": 1,
  "rope_theta": 10000.0,
  "norm_eps": 1e-05,
  "vocab_size": 262144,
  "tied_embeddings": false,
  "max_position_embeddings": 1048576,
  "ragged_attention": null,
  "nope": "nope",
  "softmax_tanh_gating": null,
  "llama_4_scaling": null,
  "q_lora_rank": null,
  "qk_rope_head_dim": null,
  "qk_nope_head_dim": null,
  "kv_lora_rank": null,
  "v_head_dim": null,
  "ssmax_scaling": false,
  "lerope": false,
  "dsa": {
    "topk": 2048,
    "n_heads": 4,
    "head_dim": 128,
    "rope_head_dim": 0,
    "match_nope": true,
    "ssmax_scaling": false,
    "norm_eps": 1e-06,
    "sharing": "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off",
    "fp8_indexer": true,
    "fp8_kv_cache": true
  },
  "yarn": null,
  "kv_sharing": null,
  "moe": {
    "expert_parallel": 1,
    "expert_model_parallel": 1,
    "route_every_n": 1,
    "first_k_dense_replace": 0,
    "num_experts": 512,
    "num_experts_per_tok": 10,
    "num_expert_groups": 1,
    "num_expert_groups_per_tok": 1,
    "routed_scale": 3.16,
    "expert_hidden_dim": 4096,
    "num_shared_experts": 1,
    "expert_latent_dim": 768,
    "expert_latent_rms_norm": true,
    "shortcut_moe_pos1": true,
    "experts_fake_quant": "mxfp4",
    "renorm_strategy": "NORMALIZED_SIGMOID",
    "use_load_balancing_bias": true,
    "router_bias_space": "score"
  },
  "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
  "layer_naming_convention": "megatron",
  "ffn_type": "squared_relu",
  "squared_relu_tanh_clamp_scale": 16.0,
  "unemb_logits_in_fp32": true,
  "gdp": {
    "n_qk_heads": 24,
    "n_v_heads": 24,
    "qk_head_dim": 128,
    "v_head_dim": 64,
    "conv_kernel_size": 4,
    "output_gate": "mamba2",
    "decay": {
      "activation": "softplus",
      "lower_bound": null
    },
    "num_householder": 3
  },
  "residual": {
    "residual_discount": null,
    "wide_residual": {
      "num_residuals": 3,
      "wide_embedding": false,
      "write_init_scale": 0.01,
      "retention": {
        "init": 0.999,
        "max_forget": 0.1
      }
    }
  },
  "quantization": {
    "qscheme_act": "BLOCK",
    "qformat_weight": "fp8_e4m3",
    "qdynamic_act": true,
    "qscheme_weight": "BLOCK",
    "use_ue8m0_for_qscales": true,
    "block_size_out": 1,
    "block_size_in": 32,
    "quantize_kv_a": false,
    "qformat_act": "fp8_e4m3",
    "quantize_attn_projections": true,
    "quantize_indexer_q_projection": true
  },
  "converted": {
    "PackMxfp4RoutedExperts": true
  }
}"#;

#[test]
fn load_engine_and_cli_match_on_missing_h6_for_every_direct_owner() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[
        ("GAUDIUM_H6", None),
        ("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None),
    ]);
    let s = Scratch::new("matched-owners");
    let cases = [
        ("q3", "config.json", QWEN3_CONFIG, "--q3-direct", DirectEngine::Qwen3),
        ("q4", "config.json", QWEN4_CONFIG, "--q4-direct", DirectEngine::Qwen4),
        ("g4", "config.json", GEMMA4_CONFIG, "--g4-direct", DirectEngine::Gemma4),
        ("ik2", "config.json", INKLING2_CONFIG, "--ik2-direct", DirectEngine::Inkling2),
        ("mg", "config.json", MUSE_CONFIG, "--mg-direct", DirectEngine::MuseGlimmer),
        ("nc", "params.json", NEMOCHONK_PARAMS, "--nemochonk-direct", DirectEngine::NemoChonk),
    ];
    let h6 = s.h6();
    for (name, file, content, flag, want_engine) in cases {
        let dir = s.checkpoint(name, file, content);
        let cfg = EngineConfig::new(dir.clone(), s.0.join("missing-kernels"));

        // Public `load_engine` fails closed with the exact missing-H6 message naming the owner's flag.
        let lib_err = load_engine(&cfg).err().expect("load_engine needs H6");
        let cli_err = cli_stderr(&dir, &["--generate", "--prompt", "hi"], &[]);
        assert!(lib_err.contains("needs an H6 file") && lib_err.contains(flag), "{name}: {lib_err}");
        assert!(cli_err.contains("needs an H6 file") && cli_err.contains(flag), "{name}: {cli_err}");

        // With an H6 file, `DirectLoad::preflight` resolves the same owner.
        let plan = DirectLoad::with_h6(&h6).preflight(&cfg).unwrap();
        assert_eq!(plan.engine, want_engine, "{name}");
        assert_eq!(plan.target.flag, flag, "{name}");
    }
}

#[test]
fn load_engine_matches_cli_on_embeddings_mtp_and_collectors() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let s = Scratch::new("matched-features");
    let h6 = s.h6();
    let _env = EnvGuard::set(&[
        ("GAUDIUM_H6", Some(h6.to_str().unwrap())),
        ("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None),
    ]);

    let q3 = s.checkpoint("q3", "config.json", QWEN3_CONFIG);
    let g4 = s.checkpoint("g4", "config.json", GEMMA4_CONFIG);
    let ik2 = s.checkpoint("ik2", "config.json", INKLING2_CONFIG);

    // Qwen native MTP (#784) fails closed in both `load_engine` and CLI `--generate`.
    let mut mtp_cfg = EngineConfig::new(q3.clone(), s.0.join("missing-kernels"));
    mtp_cfg.spec = Some(SpecConfig {
        method: SpecMethod::Mtp {
            reference: Vec::new(),
            tree: None,
            draft_vocab: 0,
        },
        draft_k: vec![4],
    });
    let lib_mtp = load_engine(&mtp_cfg).err().expect("MTP must be deferred");
    let cli_mtp = cli_stderr(
        &q3,
        &["--generate", "--h6", h6.to_str().unwrap(), "--spec", "mtp"],
        &[],
    );
    assert!(lib_mtp.contains("#784"), "{lib_mtp}");
    assert!(cli_mtp.contains("#784"), "{cli_mtp}");

    // Non-Qwen3 embedding fails closed in both `load_engine` and CLI `--embed`.
    let mut g4_emb = EngineConfig::new(g4.clone(), s.0.join("missing-kernels"));
    g4_emb.embed_mode = true;
    let lib_emb = load_engine(&g4_emb).err().expect("Gemma4 embedding must fail");
    let cli_emb = cli_stderr(&g4, &["--embed", "hello", "--h6", h6.to_str().unwrap()], &[]);
    assert!(lib_emb.contains("dense Qwen3"), "{lib_emb}");
    assert!(cli_emb.contains("dense Qwen3"), "{cli_emb}");

    // Unsupported FP8 activation scale collector (Inkling2) fails closed in both `DirectLoad::open_calibrator` and CLI `--fp8-calibrate`.
    let ik_cfg = EngineConfig::new(ik2.clone(), s.0.join("missing-kernels"));
    let lib_cal = DirectLoad::with_h6(&h6)
        .open_calibrator(&ik_cfg)
        .err()
        .expect("Inkling2 has no collector");
    let cli_cal = cli_stderr(&ik2, &["--fp8-calibrate", "--h6", h6.to_str().unwrap()], &[]);
    assert!(lib_cal.contains("no FP8 activation scale collector"), "{lib_cal}");
    assert!(cli_cal.contains("no FP8 activation scale collector"), "{cli_cal}");

    // Explicit conflicting target fails closed in `DirectLoad::open` and CLI `--generate`.
    let q3_cfg = EngineConfig::new(q3.clone(), s.0.join("missing-kernels"));
    let lib_conflict = DirectLoad::with_h6(&h6)
        .with_expected_target(DirectTarget::for_model(ModelFamily::Gemma4).unwrap())
        .open(&q3_cfg)
        .err()
        .expect("conflict must fail");
    let cli_conflict = cli_stderr(&q3, &["--generate", "--g4-direct", h6.to_str().unwrap()], &[]);
    assert!(lib_conflict.contains("conflicts with the checkpoint"), "{lib_conflict}");
    assert!(cli_conflict.contains("conflicts with the checkpoint"), "{cli_conflict}");
}
