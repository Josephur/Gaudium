use super::*;
use crate::engine::fp8_graph::WeightPrecision;
use crate::engine::qwen3::spec::{SpecConfig, SpecMethod};
use crate::engine::shared::ple_tier::PleTier;
use crate::engine::{load_engine, EngineConfig, GenEngine, GenParams, GenReport};
use crate::model_spec::{ModelFamily, ModelSpec, PoolingType};
use crate::verified::KvDtype;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Serializes tests that read or write process-wide environment variables (`GAUDIUM_H6`,
/// `GAUDIUM_Q4_DIRECT_PREFILL_COMMIT`, etc.).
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

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gaudium-direct-open-{label}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn write(&self, rel: &str, content: &[u8]) -> PathBuf {
        let path = self.0.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&path, content).unwrap();
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn qwen3_dense_json(embedding: bool) -> String {
    let arch = if embedding {
        "Qwen3ForSequenceClassification"
    } else {
        "Qwen3ForCausalLM"
    };
    format!(
        r#"{{
          "model_type": "qwen3",
          "architectures": ["{arch}"],
          "hidden_size": 4096,
          "intermediate_size": 12288,
          "vocab_size": 151936,
          "num_hidden_layers": 36,
          "num_attention_heads": 32,
          "num_key_value_heads": 8,
          "head_dim": 128,
          "max_position_embeddings": 40960,
          "rms_norm_eps": 1e-6,
          "rope_theta": 1000000.0
        }}"#
    )
}

fn qwen35_dense_json() -> &'static str {
    r#"{
      "model_type": "qwen3_5",
      "architectures": ["Qwen3_5ForConditionalGeneration"],
      "text_config": {
        "model_type": "qwen3_5_text",
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "vocab_size": 248320,
        "num_hidden_layers": 32,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_conv_kernel_dim": 4,
        "max_position_embeddings": 262144
      }
    }"#
}

fn qwen35_moe_json() -> &'static str {
    r#"{
      "model_type": "qwen3_5_moe",
      "architectures": ["Qwen3_5MoeForConditionalGeneration"],
      "text_config": {
        "model_type": "qwen3_5_moe_text",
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
    }"#
}

fn qwen4_moe_json() -> &'static str {
    r#"{
      "architectures": ["Qwen4MoeForConditionalGeneration"],
      "model_type": "qwen4_moe",
      "tie_word_embeddings": false,
      "image_token_id": 248056,
      "video_token_id": 248057,
      "vision_start_token_id": 248053,
      "vision_end_token_id": 248054,
      "text_config": {
        "model_type": "qwen4_moe_text",
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248320,
        "rms_norm_eps": 1e-6,
        "eos_token_id": 248044,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "output_gate_type": "sigmoid",
        "hc_count": 4,
        "hc_lowrank": 256,
        "ple_layer_ids": [2],
        "ple_embed_dim": 2048,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ngram_vocab_size_base": 10000000,
        "make_ngram_vocab_size_divisible_by": 512,
        "split_ngram_parts": 128,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "max_position_embeddings": 262144,
        "rope_parameters": {
          "rope_theta": 10000000,
          "partial_rotary_factor": 0.25,
          "mrope_section": [11, 11, 10]
        }
      }
    }"#
}

fn muse_glimmer_json() -> String {
    let mut layer_types = Vec::new();
    let mut rope_thetas = Vec::new();
    for l in 0..52 {
        if (l + 1) % 4 == 0 {
            layer_types.push(r#""full_attention""#);
            rope_thetas.push("0");
        } else {
            layer_types.push(r#""sliding_attention""#);
            rope_thetas.push("500000.0");
        }
    }
    format!(
        r#"{{
          "architectures": ["MuseGlimmerForConditionalGeneration"],
          "model_type": "muse_glimmer",
          "text_config": {{
            "model_type": "muse_glimmer_text",
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "vocab_size": 202048,
            "num_hidden_layers": 52,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "sliding_window": 2048,
            "max_position_embeddings": 1048576,
            "layer_types": [{}],
            "layer_rope_theta": [{}],
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.19611613513818404,
            "final_logit_softcapping": 20.0,
            "tie_word_embeddings": false
          }}
        }}"#,
        layer_types.join(", "),
        rope_thetas.join(", ")
    )
}

fn gemma4_e4b_json() -> String {
    let tc = r#""hidden_size": 2560, "intermediate_size": 10240, "num_attention_heads": 8,
        "num_key_value_heads": 2, "num_global_key_value_heads": null, "sliding_window": 512,
        "attention_k_eq_v": false, "hidden_size_per_layer_input": 256,
        "vocab_size_per_layer_input": 262144, "num_kv_shared_layers": 18,
        "use_double_wide_mlp": false, "max_position_embeddings": 131072"#;
    super::super::gemma4::tests::spec_json(tc, 42, 6)
}

fn gemma4_assistant_json() -> &'static str {
    r#"{
      "architectures": ["Gemma4AssistantForCausalLM"],
      "model_type": "gemma4_assistant",
      "hidden_size": 1536,
      "intermediate_size": 6144,
      "vocab_size": 262144,
      "num_hidden_layers": 4,
      "num_attention_heads": 8,
      "num_key_value_heads": 1,
      "head_dim": 256
    }"#
}

fn inkling2_mini_json() -> String {
    let local: Vec<String> = (0..24u32)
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

fn nemochonk_params_json() -> &'static str {
    super::super::nemochonk::spec::tests::NANO_PARAMS
}

fn write_bf16_safetensors_checkpoint(dir: &TempDir, config_json: &str) -> PathBuf {
    dir.write("config.json", config_json.as_bytes());
    let data = vec![0u8; 8 * 2]; // 8 BF16 elements = [2, 4]
    let header = r#"{"model.norm.weight":{"dtype":"BF16","shape":[2,4],"data_offsets":[0,16]}}"#;
    let mut raw = Vec::new();
    raw.extend_from_slice(&(header.len() as u64).to_le_bytes());
    raw.extend_from_slice(header.as_bytes());
    raw.extend_from_slice(&data);
    dir.write("model.safetensors", &raw);
    dir.path().to_path_buf()
}

#[test]
fn every_direct_family_resolves_preflight_and_rejects_target_conflicts() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None)]);
    let root = TempDir::new("families");
    let h6 = root.write("coeff.h6", b"stub-h6");

    let cases: Vec<(&str, String, bool, bool, DirectEngine, ModelFamily)> = vec![
        ("q3", qwen3_dense_json(false), false, false, DirectEngine::Qwen3, ModelFamily::Qwen3),
        ("q3-emb-flag", qwen3_dense_json(false), true, false, DirectEngine::Qwen3Embed, ModelFamily::Qwen3),
        ("q35-dense", qwen35_dense_json().into(), false, false, DirectEngine::Qwen3, ModelFamily::Qwen35Dense),
        ("q35-moe", qwen35_moe_json().into(), false, false, DirectEngine::Qwen3, ModelFamily::Qwen35Moe),
        ("q4", qwen4_moe_json().into(), false, false, DirectEngine::Qwen4, ModelFamily::Qwen4Moe),
        ("mg", muse_glimmer_json(), false, false, DirectEngine::MuseGlimmer, ModelFamily::MuseGlimmer),
        ("g4", gemma4_e4b_json(), false, false, DirectEngine::Gemma4, ModelFamily::Gemma4),
        ("g4-check", gemma4_e4b_json(), false, true, DirectEngine::Gemma4Check, ModelFamily::Gemma4),
        ("ik2", inkling2_mini_json(), false, false, DirectEngine::Inkling2, ModelFamily::Inkling2),
    ];

    for (name, json, embed_mode, g4_check, want_engine, want_family) in cases {
        let model_dir = root.path().join(name);
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(model_dir.join("config.json"), json).unwrap();
        let mut cfg = EngineConfig::new(model_dir, root.path().join("kernels"));
        cfg.embed_mode = embed_mode;
        let load = DirectLoad::with_h6(&h6).with_gemma4_check(g4_check);
        let plan = load.preflight(&cfg).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(plan.engine, want_engine, "{name}");
        assert_eq!(plan.spec.family, want_family, "{name}");
        assert_eq!(plan.h6, h6, "{name}");

        // Explicit matching target succeeds, conflicting target fails closed.
        let matching = load.clone().with_expected_target(plan.target);
        assert!(matching.preflight(&cfg).is_ok(), "{name}");
        let wrong = if plan.target.engine == DirectEngine::Gemma4 {
            DirectTarget::for_model(ModelFamily::Qwen3).unwrap()
        } else {
            DirectTarget::for_model(ModelFamily::Gemma4).unwrap()
        };
        let err = load.with_expected_target(wrong).preflight(&cfg).unwrap_err();
        assert!(err.contains("conflicts with the checkpoint"), "{name}: {err}");
    }

    // NemoChonk checkpoint uses params.json.
    let nc_dir = root.path().join("nc");
    fs::create_dir_all(&nc_dir).unwrap();
    fs::write(nc_dir.join("params.json"), nemochonk_params_json()).unwrap();
    let cfg = EngineConfig::new(nc_dir, root.path().join("kernels"));
    let plan = DirectLoad::with_h6(&h6).preflight(&cfg).unwrap();
    assert_eq!(plan.engine, DirectEngine::NemoChonk);
    assert_eq!(plan.spec.family, ModelFamily::NemoChonk);

    // Gemma 4 Assistant is a drafter, not a standalone checkpoint.
    let assist_dir = root.path().join("g4-assist");
    fs::create_dir_all(&assist_dir).unwrap();
    fs::write(assist_dir.join("config.json"), gemma4_assistant_json()).unwrap();
    let cfg = EngineConfig::new(assist_dir, root.path().join("kernels"));
    let err = DirectLoad::with_h6(&h6).preflight(&cfg).unwrap_err();
    assert!(err.contains("drafter"), "{err}");
}

#[test]
fn missing_or_nonexistent_h6_and_invalid_nic_fail_closed_before_open() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = TempDir::new("h6");
    let model_dir = root.path().join("q3");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(model_dir.join("config.json"), qwen3_dense_json(false)).unwrap();
    let cfg = EngineConfig::new(model_dir, root.path().join("kernels"));

    for env_val in [None, Some("")] {
        let _env = EnvGuard::set(&[("GAUDIUM_H6", env_val)]);
        let err = load_engine(&cfg).err().expect("must fail without H6");
        assert!(
            err.contains("needs an H6 file") && err.contains("--q3-direct"),
            "{env_val:?}: {err}"
        );
    }

    let missing_h6 = root.path().join("does-not-exist.h6");
    {
        let _env = EnvGuard::set(&[("GAUDIUM_H6", Some(missing_h6.to_str().unwrap()))]);
        let err = load_engine(&cfg).err().expect("must fail on missing H6 file");
        assert!(err.contains("needs an H6 file"), "{err}");
    }

    // Passing a directory as H6 also fails closed.
    let dir_h6 = root.path().join("dir-as-h6");
    fs::create_dir_all(&dir_h6).unwrap();
    let err = DirectLoad::with_h6(&dir_h6).preflight(&cfg).unwrap_err();
    assert!(err.contains("needs an H6 file"), "{err}");

    // Relative or missing NIC profile fails closed.
    let h6 = root.write("coeff.h6", b"stub-h6");
    let err = DirectLoad::with_h6(&h6)
        .with_nic(Some(PathBuf::from("relative/nic")))
        .preflight(&cfg)
        .unwrap_err();
    assert!(err.contains("absolute directory"), "{err}");

    let err = DirectLoad::with_h6(&h6)
        .with_nic(Some(root.path().join("missing-nic-dir")))
        .preflight(&cfg)
        .unwrap_err();
    assert!(err.contains("absolute directory"), "{err}");
}

#[test]
fn embeddings_support_dense_qwen3_and_refuse_incompatible_modes() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None)]);
    let root = TempDir::new("embed");
    let h6 = root.write("coeff.h6", b"stub-h6");

    let q3_dir = root.path().join("q3");
    fs::create_dir_all(&q3_dir).unwrap();
    fs::write(q3_dir.join("config.json"), qwen3_dense_json(false)).unwrap();

    // Dense Qwen3 with embed_mode + pooling succeeds in preflight.
    let mut cfg = EngineConfig::new(q3_dir.clone(), root.path().join("kernels"));
    cfg.embed_mode = true;
    cfg.embed_pooling = Some(PoolingType::Mean);
    let plan = DirectLoad::with_h6(&h6).preflight(&cfg).unwrap();
    assert_eq!(plan.engine, DirectEngine::Qwen3Embed);

    // Pooling without embedding mode is refused.
    let mut non_emb = EngineConfig::new(q3_dir.clone(), root.path().join("kernels"));
    non_emb.embed_pooling = Some(PoolingType::Last);
    let err = DirectLoad::with_h6(&h6).preflight(&non_emb).unwrap_err();
    assert!(err.contains("--pooling"), "{err}");

    // Incompatible embedding options fail closed.
    for (label, mutate, needle) in [
        ("lanes", Box::new(|c: &mut EngineConfig| c.lanes = 2) as Box<dyn Fn(&mut EngineConfig)>, "several lanes"),
        (
            "drafter",
            Box::new(|c: &mut EngineConfig| {
                c.spec = Some(SpecConfig {
                    method: SpecMethod::DFlash2 { draft_model: PathBuf::from("d") },
                    draft_k: vec![7],
                });
            }),
            "no drafter",
        ),
        ("fp8-kv", Box::new(|c: &mut EngineConfig| c.kv_dtype = KvDtype::KvFp8), "FP8 K/V"),
        ("fp8-values", Box::new(|c: &mut EngineConfig| c.kv_fp8_values = Some(true)), "FP8 K/V"),
        ("lbf16", Box::new(|c: &mut EngineConfig| c.precision = WeightPrecision::Lbf16), "BF16 and FP8"),
        (
            "prompt-store",
            Box::new(|c: &mut EngineConfig| {
                c.prompt_store = crate::prompt_store::from_frame(("/prompts".into(), u64::MAX, 1 << 30, 2));
            }),
            "--prompt-store",
        ),
        (
            "prefix-cache",
            Box::new(|c: &mut EngineConfig| {
                c.prefix_slots = 1;
                c.prefix_cache_asked = true;
            }),
            "--prefix-cache",
        ),
    ] {
        let mut c = cfg.clone();
        mutate(&mut c);
        let err = DirectLoad::with_h6(&h6).preflight(&c).unwrap_err();
        assert!(err.contains(needle), "{label}: {err}");
    }

    // Non-dense / non-Qwen3 families refuse embeddings.
    for (name, json) in [
        ("q35-dense", qwen35_dense_json().to_string()),
        ("q35-moe", qwen35_moe_json().to_string()),
        ("q4", qwen4_moe_json().to_string()),
        ("g4", gemma4_e4b_json()),
        ("mg", muse_glimmer_json()),
        ("ik2", inkling2_mini_json()),
    ] {
        let dir = root.path().join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), json).unwrap();
        let mut c = EngineConfig::new(dir, root.path().join("kernels"));
        c.embed_mode = true;
        let err = DirectLoad::with_h6(&h6).preflight(&c).unwrap_err();
        assert!(err.contains("dense Qwen3"), "{name}: {err}");
    }
}

#[test]
fn deferred_gguf_qwen_mtp_kv_calibrate_and_retired_step_fail_closed() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None)]);
    let root = TempDir::new("deferred");
    let h6 = root.write("coeff.h6", b"stub-h6");

    // Deferred GGUF (#783) fails closed in both `DirectLoad::preflight` and `load_engine`.
    let gguf = root.write(
        "model.gguf",
        b"GGUF\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
    );
    let gguf_cfg = EngineConfig::new(gguf, root.path().join("kernels"));
    let err = DirectLoad::with_h6(&h6).preflight(&gguf_cfg).unwrap_err();
    assert!(err.contains("#783"), "{err}");
    let _h6_env = EnvGuard::set(&[("GAUDIUM_H6", Some(h6.to_str().unwrap()))]);
    let err = load_engine(&gguf_cfg).err().expect("GGUF must fail closed");
    assert!(err.contains("#783"), "{err}");

    // Deferred Qwen native MTP (#784) on Qwen3, Qwen3.5 dense/MoE, and Qwen4 MoE.
    for (name, json) in [
        ("q3", qwen3_dense_json(false)),
        ("q35d", qwen35_dense_json().into()),
        ("q35m", qwen35_moe_json().into()),
        ("q4", qwen4_moe_json().into()),
    ] {
        let dir = root.path().join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), json).unwrap();
        let mut cfg = EngineConfig::new(dir, root.path().join("kernels"));
        cfg.spec = Some(SpecConfig {
            method: SpecMethod::Mtp {
                reference: Vec::new(),
                tree: None,
                draft_vocab: 0,
            },
            draft_k: vec![4],
        });
        let err = DirectLoad::with_h6(&h6).preflight(&cfg).unwrap_err();
        assert!(err.contains("#784"), "{name}: {err}");
    }

    // Deferred KV calibration (#785) and retired --q4-step-prefill.
    let q3_dir = root.path().join("q3-flags");
    fs::create_dir_all(&q3_dir).unwrap();
    fs::write(q3_dir.join("config.json"), qwen3_dense_json(false)).unwrap();
    let mut kv_cal = EngineConfig::new(q3_dir.clone(), root.path().join("kernels"));
    kv_cal.kv_calibrate = true;
    assert!(DirectLoad::with_h6(&h6).preflight(&kv_cal).unwrap_err().contains("#785"));

    let mut step = EngineConfig::new(q3_dir, root.path().join("kernels"));
    step.q4_step_prefill = true;
    assert!(DirectLoad::with_h6(&h6).preflight(&step).unwrap_err().contains("retired"));
}

#[test]
fn specializations_and_options_are_never_silently_dropped() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None)]);
    let root = TempDir::new("specs");
    let h6 = root.write("coeff.h6", b"stub-h6");

    let q3_dir = root.path().join("q3");
    fs::create_dir_all(&q3_dir).unwrap();
    fs::write(q3_dir.join("config.json"), qwen3_dense_json(false)).unwrap();
    let base_q3 = EngineConfig::new(q3_dir.clone(), root.path().join("kernels"));

    // Wave-only options fail closed.
    let mut wave_opt = base_q3.clone();
    wave_opt.prefill = Some("tile=512".into());
    assert!(DirectLoad::with_h6(&h6).preflight(&wave_opt).unwrap_err().contains("--prefill"));

    let mut moe_cache = base_q3.clone();
    moe_cache.moe_cache_mb = 256;
    assert!(DirectLoad::with_h6(&h6).preflight(&moe_cache).unwrap_err().contains("--moe-cache-mb"));

    // Zero lanes fails closed.
    let mut zero_lanes = base_q3.clone();
    zero_lanes.lanes = 0;
    assert!(DirectLoad::with_h6(&h6).preflight(&zero_lanes).unwrap_err().contains("at least one lane"));

    // --ple-tier on non-Qwen4 fails closed.
    let mut ple = base_q3.clone();
    ple.ple_tier = Some("hbm".parse::<PleTier>().unwrap());
    assert!(DirectLoad::with_h6(&h6).preflight(&ple).unwrap_err().contains("--ple-tier"));

    // --indexer-cache on non-NemoChonk fails closed.
    let mut idx = base_q3.clone();
    idx.indexer_kv_dtype = Some(KvDtype::KvFp8);
    assert!(DirectLoad::with_h6(&h6).preflight(&idx).unwrap_err().contains("--indexer-cache"));

    // Family specializations on the wrong family fail closed.
    let draft_dir = root.path().join("mg-draft");
    fs::create_dir_all(&draft_dir).unwrap();
    assert!(DirectLoad::with_h6(&h6)
        .with_muse_dflash2(Some(draft_dir.clone()))
        .preflight(&base_q3)
        .unwrap_err()
        .contains("--mg-dflash2"));
    assert!(DirectLoad::with_h6(&h6)
        .with_gemma4_check(true)
        .preflight(&base_q3)
        .unwrap_err()
        .contains("--g4-direct-check"));
    assert!(DirectLoad::with_h6(&h6)
        .with_qwen4_save_readout(Some(root.path().join("ro.bin")))
        .preflight(&base_q3)
        .unwrap_err()
        .contains("--q4-save-readout"));

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        assert!(DirectLoad::with_h6(&h6)
            .with_qwen4_options(Some(super::super::qwen4::direct::Options::TOKEN))
            .preflight(&base_q3)
            .unwrap_err()
            .contains("--q4-direct-g2r1"));

        let _commit = EnvGuard::set(&[("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", Some("1"))]);
        assert!(DirectLoad::with_h6(&h6)
            .preflight(&base_q3)
            .unwrap_err()
            .contains("requires a Qwen4 Direct model"));
    }

    // Muse Glimmer DFlash2 specialization populates `plan.cfg.spec` (works for 1 lane and multi-lane)
    // and rejects nonexistent dir or conflicting spec.
    let mg_dir = root.path().join("mg");
    fs::create_dir_all(&mg_dir).unwrap();
    fs::write(mg_dir.join("config.json"), muse_glimmer_json()).unwrap();
    let mut mg_cfg = EngineConfig::new(mg_dir, root.path().join("kernels"));
    mg_cfg.lanes = 2;
    let plan = DirectLoad::with_h6(&h6)
        .with_muse_dflash2(Some(draft_dir.clone()))
        .preflight(&mg_cfg)
        .unwrap();
    assert!(matches!(
        plan.cfg.spec.as_ref().map(|s| &s.method),
        Some(SpecMethod::DFlash2 { draft_model }) if draft_model == &draft_dir
    ));
    assert!(DirectLoad::with_h6(&h6)
        .with_muse_dflash2(Some(root.path().join("missing-draft")))
        .preflight(&mg_cfg)
        .unwrap_err()
        .contains("does not exist"));

    // Gemma4 diagnostic check refuses `open()` and refuses multi-prompt `open_or_check()`.
    let g4_dir = root.path().join("g4");
    fs::create_dir_all(&g4_dir).unwrap();
    fs::write(g4_dir.join("config.json"), gemma4_e4b_json()).unwrap();
    let g4_cfg = EngineConfig::new(g4_dir, root.path().join("kernels"));
    let g4_load = DirectLoad::with_h6(&h6)
        .with_gemma4_check(true)
        .with_ensure_first_scales(false);
    assert!(g4_load.open(&g4_cfg).err().unwrap().contains("open_or_check"));
    let prepared = g4_load.prepare(&g4_cfg).unwrap();
    assert!(prepared
        .open_or_check(&[vec![1], vec![2]], 4)
        .err()
        .unwrap()
        .contains("runs one prompt"));

    // Qwen4 multi-lane refuses diagnostic options and snapshots.
    let q4_dir = root.path().join("q4");
    fs::create_dir_all(&q4_dir).unwrap();
    fs::write(q4_dir.join("config.json"), qwen4_moe_json()).unwrap();
    let mut q4_batch = EngineConfig::new(q4_dir, root.path().join("kernels"));
    q4_batch.lanes = 2;
    assert!(DirectLoad::with_h6(&h6)
        .with_qwen4_save_readout(Some(root.path().join("ro.bin")))
        .preflight(&q4_batch)
        .unwrap_err()
        .contains("require one lane"));
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    assert!(DirectLoad::with_h6(&h6)
        .with_qwen4_options(Some(super::super::qwen4::direct::Options::default()))
        .preflight(&q4_batch)
        .unwrap_err()
        .contains("require one lane"));
}

#[test]
fn calibrator_preflight_covers_supported_collectors_and_refuses_others() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None)]);
    let root = TempDir::new("cal");
    let h6 = root.write("coeff.h6", b"stub-h6");

    for (name, json, want) in [
        ("q3", qwen3_dense_json(false), DirectEngine::Qwen3),
        ("q4", qwen4_moe_json().into(), DirectEngine::Qwen4),
        ("g4", gemma4_e4b_json(), DirectEngine::Gemma4),
        ("mg", muse_glimmer_json(), DirectEngine::MuseGlimmer),
    ] {
        let dir = root.path().join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), json).unwrap();
        let cfg = EngineConfig::new(dir, root.path().join("kernels"));
        let plan = DirectLoad::with_h6(&h6)
            .preflight_calibrator(&cfg)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(plan.engine, want, "{name}");
        assert_eq!(plan.cfg.precision, WeightPrecision::Bf16, "{name}");
        assert!(plan.cfg.fp8_calibrate, "{name}");
        assert!(!plan.ensure_first_scales, "{name}");

        // Calibrator refuses multi-lane.
        let mut two = cfg.clone();
        two.lanes = 2;
        assert!(DirectLoad::with_h6(&h6)
            .preflight_calibrator(&two)
            .unwrap_err()
            .contains("one lane"));
    }

    // Inkling2 and NemoChonk have no FP8 activation scale collector.
    let ik_dir = root.path().join("ik2");
    fs::create_dir_all(&ik_dir).unwrap();
    fs::write(ik_dir.join("config.json"), inkling2_mini_json()).unwrap();
    let ik_cfg = EngineConfig::new(ik_dir, root.path().join("kernels"));
    assert!(DirectLoad::with_h6(&h6)
        .preflight_calibrator(&ik_cfg)
        .unwrap_err()
        .contains("no FP8 activation scale collector"));

    let nc_dir = root.path().join("nc");
    fs::create_dir_all(&nc_dir).unwrap();
    fs::write(nc_dir.join("params.json"), nemochonk_params_json()).unwrap();
    let nc_cfg = EngineConfig::new(nc_dir, root.path().join("kernels"));
    assert!(DirectLoad::with_h6(&h6)
        .preflight_calibrator(&nc_cfg)
        .unwrap_err()
        .contains("no FP8 activation scale collector"));

    // Live `preflight` with `fp8_calibrate = true` directs Gemma 4 to `open_calibrator`.
    let g4_dir = root.path().join("g4-live-cal");
    fs::create_dir_all(&g4_dir).unwrap();
    fs::write(g4_dir.join("config.json"), gemma4_e4b_json()).unwrap();
    let mut g4_cal = EngineConfig::new(g4_dir, root.path().join("kernels"));
    g4_cal.fp8_calibrate = true;
    assert!(DirectLoad::with_h6(&h6)
        .preflight(&g4_cal)
        .unwrap_err()
        .contains("open_calibrator"));
}

struct FakeEngine {
    spec: ModelSpec,
    max_ctx: u64,
    hbm: [u64; 5],
    teardown: Arc<Mutex<Option<String>>>,
    view_dir: PathBuf,
    dir_existed_on_drop: Arc<AtomicBool>,
    dropped: Arc<AtomicBool>,
}

impl Drop for FakeEngine {
    fn drop(&mut self) {
        self.dir_existed_on_drop
            .store(self.view_dir.is_dir(), Ordering::SeqCst);
        self.dropped.store(true, Ordering::SeqCst);
    }
}

impl GenEngine for FakeEngine {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }
    fn max_ctx(&self) -> u64 {
        self.max_ctx
    }
    fn hbm_bytes(&self) -> [u64; 5] {
        self.hbm
    }
    fn generate_cancellable(
        &mut self,
        prompt_ids: &[i32],
        _params: &GenParams,
        _cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Result<GenReport, String> {
        // Verify edited weights remain readable during requests / simulated worker restarts.
        if !self.view_dir.is_dir() {
            return Err("edited weight view disappeared while engine was alive".into());
        }
        on_token(42);
        Ok(GenReport {
            prompt_tokens: prompt_ids.len(),
            generated_tokens: vec![42],
            ..GenReport::default()
        })
    }
    fn teardown_status(&self) -> Option<Arc<Mutex<Option<String>>>> {
        Some(Arc::clone(&self.teardown))
    }
    fn lanes(&self) -> usize {
        3
    }
}

#[test]
fn edited_engine_preserves_weight_patch_view_lifetime_drop_order_and_zero_overhead() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None)]);
    let root = TempDir::new("patch-life");
    let h6 = root.write("coeff.h6", b"stub-h6");
    let ckpt_dir = TempDir::new("patch-ckpt");
    let model_dir = write_bf16_safetensors_checkpoint(&ckpt_dir, &qwen3_dense_json(false));

    let patch_file = root.write(
        "patch.json",
        br#"{"format":"gaudium-patch-1","name":"scale-norm","weights":[{"tensor":"norm.weight","op":"scale","value":1.05}]}"#,
    );
    let mut opts = crate::weight_patch::Options::default();
    let mut args = vec![
        "gaudium".into(),
        "--weight-patch".into(),
        patch_file.to_string_lossy().into_owned(),
    ];
    assert!(opts.take_one(&mut args).unwrap());
    let patch = opts.for_model(None).unwrap();

    // Standalone live_patches are refused (never silently dropped).
    let mut live_cfg = EngineConfig::new(model_dir.clone(), root.path().join("kernels"));
    live_cfg.live_patches = vec![Arc::clone(&patch)];
    assert!(DirectLoad::with_h6(&h6)
        .preflight(&live_cfg)
        .unwrap_err()
        .contains("--allow-runtime-patch"));

    // NemoChonk refuses weight patches before card open.
    let nc_dir = root.path().join("nc");
    fs::create_dir_all(&nc_dir).unwrap();
    fs::write(nc_dir.join("params.json"), nemochonk_params_json()).unwrap();
    let mut nc_cfg = EngineConfig::new(nc_dir, root.path().join("kernels"));
    nc_cfg.weight_patch = Some(Arc::clone(&patch));
    assert!(DirectLoad::with_h6(&h6)
        .preflight(&nc_cfg)
        .unwrap_err()
        .contains("NemoChonk"));

    // Materialize a real edited-weight view via `DirectLoad::prepare`.
    let mut cfg = EngineConfig::new(model_dir.clone(), root.path().join("kernels"));
    cfg.weight_patch = Some(Arc::clone(&patch));
    cfg.cache_dir = Some(root.path().join("cache"));
    let prepared = DirectLoad::with_h6(&h6)
        .with_ensure_first_scales(false)
        .prepare(&cfg)
        .unwrap();
    assert!(prepared.has_edited_view());
    assert!(prepared.config().weight_patch.is_none());
    let view_dir = prepared.config().model_dir.clone();
    assert_ne!(view_dir, model_dir);
    assert!(view_dir.is_dir());
    assert!(crate::weight_patch::view::is_edited(&view_dir));

    // Dropping PreparedDirect before open cleans up the view directory.
    drop(prepared);
    assert!(!view_dir.exists(), "dropping PreparedDirect must clean up view");

    // Re-prepare and attach to a FakeEngine to verify drop order and GenEngine delegation.
    let prepared = DirectLoad::with_h6(&h6)
        .with_ensure_first_scales(false)
        .prepare(&cfg)
        .unwrap();
    let view_dir = prepared.config().model_dir.clone();
    let spec = prepared.plan().spec.clone();
    let view = prepared.view.expect("view materialized");
    let teardown = Arc::new(Mutex::new(Some("clean-test-marker".to_string())));
    let dir_existed_on_drop = Arc::new(AtomicBool::new(false));
    let dropped = Arc::new(AtomicBool::new(false));

    let fake = FakeEngine {
        spec: spec.clone(),
        max_ctx: 8192,
        hbm: [1, 2, 3, 4, 5],
        teardown: Arc::clone(&teardown),
        view_dir: view_dir.clone(),
        dir_existed_on_drop: Arc::clone(&dir_existed_on_drop),
        dropped: Arc::clone(&dropped),
    };
    let mut wrapped = attach_view(Box::new(fake), Some(view));
    assert_eq!(wrapped.max_ctx(), 8192);
    assert_eq!(wrapped.hbm_bytes(), [1, 2, 3, 4, 5]);
    assert_eq!(wrapped.lanes(), 3);
    assert_eq!(wrapped.spec().family, ModelFamily::Qwen3);
    assert!(Arc::ptr_eq(&wrapped.teardown_status().unwrap(), &teardown));

    let mut emitted = Vec::new();
    let rep = wrapped
        .generate_cancellable(&[1, 2, 3], &GenParams::default(), None, &mut |t| {
            emitted.push(t)
        })
        .unwrap();
    assert_eq!(emitted, vec![42]);
    assert_eq!(rep.generated_tokens, vec![42]);
    assert!(view_dir.is_dir());

    drop(wrapped);
    assert!(dropped.load(Ordering::SeqCst));
    assert!(
        dir_existed_on_drop.load(Ordering::SeqCst),
        "engine must drop before WeightPatchView deletes edited weights"
    );
    assert!(
        !view_dir.exists(),
        "WeightPatchView must remove temporary edited directory after engine drops"
    );

    // Zero wrapper when view is None: data pointer is identical.
    let plain_fake = Box::new(FakeEngine {
        spec,
        max_ctx: 4096,
        hbm: [0; 5],
        teardown,
        view_dir: PathBuf::new(),
        dir_existed_on_drop: Arc::new(AtomicBool::new(false)),
        dropped: Arc::new(AtomicBool::new(false)),
    }) as Box<dyn GenEngine>;
    let raw_before = &*plain_fake as *const dyn GenEngine as *const ();
    let unwrapped = attach_view(plain_fake, None);
    let raw_after = &*unwrapped as *const dyn GenEngine as *const ();
    assert_eq!(raw_before, raw_after, "unedited engine must not be wrapped");
}

#[test]
fn probe_auto_resolution_and_insight_calibrate_integration() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[("GAUDIUM_H6", None), ("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None)]);
    let root = TempDir::new("probes");
    let h6 = root.write("coeff.h6", b"stub-h6");
    let model_dir = root.path().join("q3");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(model_dir.join("config.json"), qwen3_dense_json(false)).unwrap();

    // `prepare` resolves `probes_file = Some("auto")` through `insight::calibrate::cached`.
    let mut cfg = EngineConfig::new(model_dir, root.path().join("kernels"));
    cfg.probes_file = Some(PathBuf::from("auto"));
    let prepared = DirectLoad::with_h6(&h6)
        .with_ensure_first_scales(false)
        .prepare(&cfg)
        .unwrap();
    assert!(
        !prepared
            .config()
            .probes_file
            .as_deref()
            .is_some_and(crate::nic::options::probes_auto),
        "prepared standalone config must resolve literal 'auto' probes_file"
    );

    // `insight::calibrate::load` accepts `&load_engine` directly and fails closed on missing H6.
    let err = super::super::insight::calibrate::load(
        None,
        &cfg,
        Err("no chat in hardware-free test"),
        &load_engine,
    )
    .err()
    .expect("must fail closed without H6");
    assert!(err.contains("needs an H6 file"), "{err}");
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn offline_memory_planning_works_across_direct_families() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None)]);
    let root = TempDir::new("memplan");
    let h6 = root.write("coeff.h6", b"stub-h6");

    // Dense Qwen3 (8B-class), Qwen3 dense embedding, Gemma 4 E4B, Muse Glimmer.
    let cases: Vec<(&str, String, bool, WeightPrecision)> = vec![
        ("q3-8b", qwen3_dense_json(false), false, WeightPrecision::Bf16),
        ("q3-embed", qwen3_dense_json(false), true, WeightPrecision::Bf16),
        ("g4-e4b", gemma4_e4b_json(), false, WeightPrecision::Bf16),
        ("mg-30b", muse_glimmer_json(), false, WeightPrecision::Bf16),
    ];

    for (name, json, embed_mode, precision) in cases {
        let dir = root.path().join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), json).unwrap();
        let mut cfg = EngineConfig::new(dir, root.path().join("kernels"));
        cfg.embed_mode = embed_mode;
        cfg.precision = precision;
        let plan = DirectLoad::with_h6(&h6).preflight(&cfg).unwrap();
        let bytes = plan
            .serving_bytes()
            .unwrap_or_else(|e| panic!("{name} serving_bytes failed: {e}"));
        assert!(bytes > 0, "{name}: expected positive HBM plan");
    }

    // Inkling 2 Mini inspects expert tensor dtypes from Safetensors metadata when planning.
    let ik_dir = root.path().join("ik2-mini");
    fs::create_dir_all(&ik_dir).unwrap();
    fs::write(ik_dir.join("config.json"), inkling2_mini_json()).unwrap();
    let experts: Vec<String> = (0..24)
        .flat_map(|l| {
            ["w13", "w2"].map(move |w| {
                format!(
                    r#""{}layers.{l}.mlp.experts.{w}_weight":{{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#,
                    crate::model_spec::INKLING2_PREFIX
                )
            })
        })
        .collect();
    let ik_hdr = format!("{{{}}}", experts.join(","));
    let mut ik_raw = Vec::new();
    ik_raw.extend_from_slice(&(ik_hdr.len() as u64).to_le_bytes());
    ik_raw.extend_from_slice(ik_hdr.as_bytes());
    ik_raw.extend_from_slice(&[0u8; 4]);
    fs::write(ik_dir.join("model.safetensors"), &ik_raw).unwrap();
    let mut ik_cfg = EngineConfig::new(ik_dir, root.path().join("kernels"));
    ik_cfg.precision = WeightPrecision::Bf16;
    let ik_plan = DirectLoad::with_h6(&h6).preflight(&ik_cfg).unwrap();
    let ik_bytes = ik_plan
        .serving_bytes()
        .unwrap_or_else(|e| panic!("ik2-mini serving_bytes failed: {e}"));
    assert!(ik_bytes > 0, "ik2-mini: expected positive HBM plan");

    // Qwen4-35B-A3B: diagnostic schedule plans purely from geometry; default token verifier
    // validates kernel objects before opening the card.
    let q4_dir = root.path().join("q4-35b");
    fs::create_dir_all(&q4_dir).unwrap();
    fs::write(q4_dir.join("config.json"), qwen4_moe_json()).unwrap();
    let mut q4_cfg = EngineConfig::new(q4_dir, root.path().join("kernels"));
    q4_cfg.precision = WeightPrecision::Bf16;
    let q4_diag = DirectLoad::with_h6(&h6)
        .with_qwen4_options(Some(super::super::qwen4::direct::Options::default()))
        .preflight(&q4_cfg)
        .unwrap();
    let q4_bytes = q4_diag
        .serving_bytes()
        .unwrap_or_else(|e| panic!("q4-35b diagnostic serving_bytes failed: {e}"));
    assert!(q4_bytes > 0, "q4-35b: expected positive HBM plan");
    let q4_tok = DirectLoad::with_h6(&h6).preflight(&q4_cfg).unwrap();
    assert!(
        q4_tok.serving_bytes().is_err(),
        "q4-35b token verifier plan must fail closed when kernel objects are missing"
    );

    // NemoChonk 1-card Nano offline memory plan (with synthetic safetensors index).
    let nc_dir = root.path().join("nc-nano");
    fs::create_dir_all(&nc_dir).unwrap();
    fs::write(nc_dir.join("params.json"), nemochonk_params_json()).unwrap();
    let nc_base = super::super::nemochonk::spec::NemoChonkSpec::from_params_json(
        nemochonk_params_json(),
    )
    .unwrap();
    let entries: Vec<String> = nc_base
        .all_tensors()
        .iter()
        .map(|t| format!(r#""{}":"consolidated-00001-of-00001.safetensors""#, t.name))
        .collect();
    fs::write(
        nc_dir.join("consolidated.safetensors.index.json"),
        format!(r#"{{"weight_map":{{{}}}}}"#, entries.join(",")),
    )
    .unwrap();
    let mut nc_cfg = EngineConfig::new(nc_dir, root.path().join("kernels"));
    nc_cfg.cards = Some("01:00.0".into());
    nc_cfg.kv_dtype = KvDtype::KvFp8;
    let nc_plan = DirectLoad::with_h6(&h6).preflight(&nc_cfg).unwrap();
    let nc_bytes = nc_plan
        .serving_bytes_for_dram(96 << 30)
        .unwrap_or_else(|e| panic!("nc-nano serving_bytes failed: {e}"));
    assert!(nc_bytes > 0, "nc-nano: expected positive HBM plan");
}
