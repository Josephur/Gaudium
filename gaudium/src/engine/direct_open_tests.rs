//! Tests of what a Direct load checks and starts before the card opens.

use super::*;
use crate::engine::fp8_graph::WeightPrecision;
use crate::engine::qwen3::spec::{SpecConfig, SpecMethod};
use crate::engine::step_opts::DraftHead;
use crate::engine::shared::ple_tier::PleTier;
use crate::engine::{load_engine, EngineConfig, GenEngine, GenParams, GenReport};
use crate::model_spec::{ModelFamily, ModelSpec, PoolingType};
use crate::decisions::KvDtype;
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
        "hidden_size": 5120,
        "intermediate_size": 17408,
        "vocab_size": 248320,
        "num_hidden_layers": 64,
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "rms_norm_eps": 1e-6,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "max_position_embeddings": 262144,
        "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}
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

/// A NemoChonk checkpoint of `params`, with every tensor named in its index and none of them written.
fn nemochonk_checkpoint(dir: &Path, params: &str) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("params.json"), params).unwrap();
    let entries: Vec<String> = super::super::nemochonk::spec::NemoChonkSpec::from_params_json(params)
        .unwrap()
        .all_tensors()
        .iter()
        .map(|t| format!(r#""{}":"consolidated-00001-of-00001.safetensors""#, t.name))
        .collect();
    fs::write(
        dir.join("consolidated.safetensors.index.json"),
        format!(r#"{{"weight_map":{{{}}}}}"#, entries.join(",")),
    )
    .unwrap();
}

/// An Inkling 2 Mini checkpoint whose expert tensors have their header alone: a plan reads their type.
fn inkling2_checkpoint(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("config.json"), inkling2_mini_json()).unwrap();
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
    let header = format!("{{{}}}", experts.join(","));
    let mut raw = Vec::new();
    raw.extend_from_slice(&(header.len() as u64).to_le_bytes());
    raw.extend_from_slice(header.as_bytes());
    raw.extend_from_slice(&[0u8; 4]);
    fs::write(dir.join("model.safetensors"), &raw).unwrap();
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
        if name == "ik2" {
            inkling2_checkpoint(&model_dir);
        }
        let mut cfg = EngineConfig::new(model_dir, root.path().join("kernels"));
        cfg.embed_mode = embed_mode;
        let load = DirectLoad::with_h6(&h6).with_gemma4_check(g4_check);
        let plan = load.preflight(&cfg).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(plan.engine(), want_engine, "{name}");
        assert_eq!(plan.spec().family, want_family, "{name}");
        assert_eq!(plan.h6(), h6.as_path(), "{name}");

        // Explicit matching target succeeds, conflicting target fails closed.
        let matching = load.clone().with_expected_target(plan.target());
        assert!(matching.preflight(&cfg).is_ok(), "{name}");
        let wrong = if plan.target().engine == DirectEngine::Gemma4 {
            DirectTarget::for_model(ModelFamily::Qwen3).unwrap()
        } else {
            DirectTarget::for_model(ModelFamily::Gemma4).unwrap()
        };
        let err = load.with_expected_target(wrong).preflight(&cfg).unwrap_err();
        assert!(err.contains("conflicts with the checkpoint"), "{name}: {err}");
    }

    // NemoChonk checkpoint uses params.json, and its load names its cards.
    let nc_dir = root.path().join("nc");
    nemochonk_checkpoint(&nc_dir, nemochonk_params_json());
    let mut cfg = EngineConfig::new(nc_dir, root.path().join("kernels"));
    cfg.cards = Some("01:00.0".into());
    let plan = DirectLoad::with_h6(&h6).preflight(&cfg).unwrap();
    assert_eq!(plan.engine(), DirectEngine::NemoChonk);
    assert_eq!(plan.spec().family, ModelFamily::NemoChonk);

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

    // Dense Qwen3 with embed_mode + pooling succeeds in preflight for 1, 3, and 16 slots (#1213).
    let mut cfg = EngineConfig::new(q3_dir.clone(), root.path().join("kernels"));
    cfg.embed_mode = true;
    cfg.embed_pooling = Some(PoolingType::Mean);
    for lanes in [1u64, 3, 16] {
        cfg.lanes = lanes;
        let plan = DirectLoad::with_h6(&h6).preflight(&cfg).unwrap();
        assert_eq!(plan.engine(), DirectEngine::Qwen3Embed, "lanes={lanes}");
    }
    cfg.lanes = 1;

    // Pooling without embedding mode is refused.
    let mut non_emb = EngineConfig::new(q3_dir.clone(), root.path().join("kernels"));
    non_emb.embed_pooling = Some(PoolingType::Last);
    let err = DirectLoad::with_h6(&h6).preflight(&non_emb).unwrap_err();
    assert!(err.contains("--pooling"), "{err}");

    // Incompatible embedding options fail closed.
    for (label, mutate, needle) in [
        ("zero-lanes", Box::new(|c: &mut EngineConfig| c.lanes = 0) as Box<dyn Fn(&mut EngineConfig)>, "at least one lane"),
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
        ("fp8-values", Box::new(|c: &mut EngineConfig| c.kv_fp8_values = Some(true)), "bf16-fp8"),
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

    // Options no Direct engine has fail closed.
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
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    super::super::muse_glimmer::direct::draft_headers(&draft_dir);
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
        plan.config().spec.as_ref().map(|s| &s.method),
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
        assert_eq!(plan.engine(), want, "{name}");
        assert_eq!(plan.config().precision, WeightPrecision::Bf16, "{name}");
        assert!(plan.config().fp8_calibrate, "{name}");
        assert!(!plan.ensures_first_scales(), "{name}");
        let prep_err = plan.prepare().err().expect("calibration plan must refuse prepare");
        assert!(prep_err.contains("open_calibrator"), "{name}: {prep_err}");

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

    let patch = Arc::new(
        crate::weight_patch::Patch::parse(
            r#"{"format":"gaudium-patch-1","name":"scale-norm","weights":[{"tensor":"norm.weight","op":"scale","value":1.05}]}"#,
        )
        .unwrap(),
    );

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
    inkling2_checkpoint(&ik_dir);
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
    nemochonk_checkpoint(&nc_dir, nemochonk_params_json());
    let mut nc_cfg = EngineConfig::new(nc_dir, root.path().join("kernels"));
    nc_cfg.cards = Some("01:00.0".into());
    nc_cfg.kv_dtype = KvDtype::KvFp8;
    let nc_plan = DirectLoad::with_h6(&h6).preflight(&nc_cfg).unwrap();
    let nc_bytes = nc_plan
        .serving_bytes_for_dram(96 << 30)
        .unwrap_or_else(|e| panic!("nc-nano serving_bytes failed: {e}"));
    assert!(nc_bytes > 0, "nc-nano: expected positive HBM plan");
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn inkling_explicit_dram_respects_the_same_hbm_cap_as_worker_admission() {
    let root = TempDir::new("inkling-dram-cap");
    let h6 = root.write("coeff.h6", b"stub-h6");
    let dir = root.path().join("inkling-mini");
    inkling2_checkpoint(&dir);

    let mut cfg = EngineConfig::new(dir, root.path().join("kernels"));
    cfg.max_ctx = 8192;
    cfg.precision = WeightPrecision::Bf16;
    let dram = crate::engine::direct_hbm::TEST_CARD_BYTES;
    let preflight = |cfg: &EngineConfig| DirectLoad::with_h6(&h6).preflight(cfg).unwrap();

    for lanes in [1, 2] {
        cfg.lanes = lanes;
        cfg.prefix_slots = 0;
        let no_prefix = preflight(&cfg).serving_bytes_for_dram(dram).unwrap();
        cfg.prefix_slots = 2;
        let mut plan = preflight(&cfg);
        let uncapped = plan.serving_bytes_for_dram(dram).unwrap();
        assert!(uncapped > no_prefix, "{lanes} lanes: {uncapped} <= {no_prefix}");

        plan.cfg.hbm_limit_bytes = Some(dram + (1 << 30));
        assert_eq!(plan.serving_bytes_for_dram(dram), Ok(uncapped));

        plan.cfg.hbm_limit_bytes = Some(no_prefix);
        let expected = plan.serving_bytes().unwrap();
        assert!(expected <= no_prefix);
        assert_eq!(plan.serving_bytes_for_dram(dram), Ok(expected), "{lanes} lanes");

        // Apply the same too-small cap even if a card size is supplied explicitly.
        plan.cfg.hbm_limit_bytes = Some(1 << 30);
        let error = plan.serving_bytes().unwrap_err();
        assert_eq!(plan.serving_bytes_for_dram(dram), Err(error), "{lanes} lanes");
    }
}

/// One change of a load, by name, and the words its refusal must have.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
type Refused = (&'static str, Box<dyn Fn(&mut EngineConfig, &mut DirectLoad)>, &'static str);

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn refused(
    name: &'static str,
    change: impl Fn(&mut EngineConfig, &mut DirectLoad) + 'static,
    why: &'static str,
) -> Refused {
    (name, Box::new(change), why)
}

/// A load whose activation scales would be measured first passes the admission of its owner before
/// that, and what the owner refuses is refused there: neither the folder of the table nor its probe
/// file is made, which is the first thing a calibration does.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn a_load_its_owner_refuses_measures_no_scales() {
    use crate::engine::qwen4::direct::Options;
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[
        ("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None),
        ("GAUDIUM_FP8_ACT", None),
        ("GAUDIUM_CARDS", None),
    ]);
    let root = TempDir::new("no-scales");
    let h6 = root.write("coeff.h6", b"stub-h6");
    let assistant = root.path().join("assistant");
    fs::create_dir_all(&assistant).unwrap();
    super::super::muse_glimmer::direct::draft_headers(&assistant);
    let dflash2 = |dir: &Path, widths: &[u64]| {
        Some(SpecConfig {
            method: SpecMethod::DFlash2 { draft_model: dir.to_path_buf() },
            draft_k: widths.to_vec(),
        })
    };
    let (mg5, q4_5) = (dflash2(&assistant, &[5]), dflash2(&assistant, &[5]));
    let taken = root.write("taken.bin", b"x");

    let both = || {
        vec![
            refused("lanes", |c, _| c.lanes = 65, "lanes"),
            refused("cards", |c, _| c.cards = Some("01:00.0,02:00.0".into()), "--cards"),
            refused("own card", |c, _| (c.lanes, c.cards) = (1, Some("01:00.0".into())), "--cards"),
            refused("readout", |c, _| c.lm_head = crate::engine::lm_head::LmHeadPrecision::Fp8, "BF16"),
        ]
    };
    let mut q3 = both();
    // (Qwen3 has an FP8 output layer, with scales that are powers of two)
    q3.pop();
    q3.push(refused("readout", |c, _| c.lm_head = crate::engine::lm_head::LmHeadPrecision::Fp8Amax, "powers of two"));
    q3.push(refused("context", |c, _| c.max_ctx = 5000, "4096"));
    q3.push(refused("batch context", |c, _| (c.lanes, c.max_ctx) = (2, 5000), "4096"));
    q3.push(refused("expert form", |c, _| c.precision = WeightPrecision::HybridMoeFp8, "BF16 and FP8"));
    q3.push(refused("embedding rows", |c, _| c.embed_batch = 3, "--embed-batch"));
    let mut q4 = both();
    q4.push(refused("context", |c, _| c.max_ctx = 5000, "4096"));
    q4.push(refused("batch context", |c, _| (c.lanes, c.max_ctx) = (2, 5000), "4096"));
    q4.push(refused("batch width", move |c, _| (c.lanes, c.spec) = (2, q4_5.clone()), "1, 3 and 7"));
    q4.push(refused("batch diagnostics", |c, l| {
        c.lanes = 2;
        l.specializations.qwen4_options = Some(Options::default());
    }, "one lane"));
    q4.push(refused("diagnostic FP8", |_, l| l.specializations.qwen4_options = Some(Options::default()), "Leave it out for FP8"));
    q4.push(refused("used readout", move |_, l| l.specializations.qwen4_save_readout = Some(taken.clone()), "readout"));
    let mut mg = both();
    mg.push(refused("keys", |c, _| c.kv_dtype = KvDtype::KvFp8, "BF16 keys"));
    mg.push(refused("width", move |c, _| c.spec = mg5.clone(), "fixed K="));
    let mut g4 = vec![
        refused("lanes", |c, _| c.lanes = 65, "lanes"),
        refused("cards", |c, _| c.cards = Some("01:00.0,02:00.0".into()), "--cards"),
        refused("readout", |c, _| c.lm_head = crate::engine::lm_head::LmHeadPrecision::Fp8, "readout"),
    ];
    g4.push(refused("context", |c, _| c.max_ctx = 4096 << 20, "131072 positions"));

    let cases = [
        ("q3", qwen3_dense_json(false), WeightPrecision::Fp8, q3),
        ("q4", qwen4_moe_json().to_string(), WeightPrecision::Fp8All, q4),
        ("mg", muse_glimmer_json(), WeightPrecision::Fp8, mg),
        ("g4", gemma4_e4b_json(), WeightPrecision::Fp8, g4),
    ];
    for (family, json, precision, changes) in cases {
        let dir = root.path().join(family);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), json).unwrap();
        let mut cfg = EngineConfig::new(dir, root.path().join("kernels"));
        cfg.precision = precision;
        let table = crate::engine::fp8_pack::act_path_of(&cfg);
        let load = DirectLoad::with_h6(&h6);
        for lanes in [1, 2] {
            cfg.lanes = lanes;
            assert!(crate::engine::first_scales::needed(&cfg), "{family}: nothing to measure");
            load.preflight(&cfg).unwrap_or_else(|e| panic!("{family}, {lanes} lanes: {e}"));
            // (without the calibration the missing table is the refusal, at the same place)
            assert!(load.clone().with_ensure_first_scales(false).preflight(&cfg).is_err(), "{family}");
        }
        cfg.lanes = 1;
        for (name, change, why) in changes {
            let (mut bad, mut load) = (cfg.clone(), load.clone());
            change(&mut bad, &mut load);
            let e = load.prepare(&bad).err().unwrap_or_else(|| panic!("{family} {name}: prepared"));
            assert!(e.contains(why), "{family} {name}: {e}");
            assert!(!table.parent().unwrap().exists(), "{family} {name}: a calibration was begun");
        }
        // An admitted load begins one on a card that tells its size and on no other, and only on images that
        // were checked. (The program of the children is this test program, which checks none.)
        use crate::engine::direct_hbm::{with_test_probes, TestFixture};
        let bare = TestFixture::from_cards(&[], Ok(None));
        let e = with_test_probes(bare, || load.prepare(&cfg).err().expect("prepared without a card"));
        assert!(e.contains("no card is on this machine"), "{family}: {e}");
        assert!(!table.parent().unwrap().exists(), "{family}: a calibration was begun without a card");
        let e = load.prepare(&cfg).err().unwrap_or_else(|| panic!("{family}: prepared without a table"));
        // (the one-lane plan of Qwen4 reads the kernel files, which are not here)
        let why = if family == "q4" { "direct_embedp_gaudi2.o" } else { "the firmware images this program was started on" };
        assert!(e.contains(why), "{family}: {e}");
        // (a load that opens the card in this process is checked itself, before the process that measures)
        let itself = "so its activation scales are not measured either";
        assert_eq!(e.contains(itself), matches!(family, "q3" | "mg"), "{family}: {e}");
        let nic = root.path().join("nic");
        fs::create_dir_all(&nic).unwrap();
        let e = load.with_nic(Some(nic.clone())).prepare(&cfg).err().unwrap_or_else(|| panic!("{family}: prepared on no profile"));
        let on_nic = format!("on the profile {}", nic.display());
        // (and outside --serve it takes a profile for BF16 only)
        assert!(e.contains(if family == "q4" { "--q4-direct-nic" } else { &on_nic }), "{family}: {e}");
        assert_eq!(e.contains(itself), matches!(family, "q3" | "mg"), "{family}: {e}");
        let images = |nic| crate::engine::first_scales::check_images(&cfg, nic).unwrap_err();
        let option = if family == "q4" { "Add --q4-direct-nic <" } else { "Add --direct-nic <" };
        assert!(images(None).contains(option) && images(Some(nic.as_path())).contains(&on_nic), "{family}");
        assert!(!table.parent().unwrap().exists(), "{family}: a calibration was begun on images nobody checked");
    }
}

/// The process that measures the scales is started on the images of the load's own worker: its staged
/// profile, else what a worker of the family has without one.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn scales_are_measured_on_the_images_of_the_worker() {
    const ALONE: &str = "TEST_IMAGES_OF_A_CALIBRATION";
    const NAMES: [&str; 3] = ["SCAL_CFG_OVERRIDE_PATH", "HABANA_SCAL_BIN_PATH", "HABANA_SCAL_DEBUG_BIN_PATH"];
    if std::env::var_os(ALONE).is_none() {
        // (what names images holds for the whole process)
        let run = gaudium_base::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", std::thread::current().name().unwrap()])
            .envs([(ALONE, "1"), (NAMES[0], "/server/config.json"), (NAMES[1], "/server/images"), (NAMES[2], "/server/debug")])
            .env_remove("GAUDIUM_FP8_ACT")
            .env_remove("GAUDIUM_CARDS")
            .env_remove("GAUDI_CARD_OWNER")
            .env_remove("GAUDI_CARDLOCK_DIR")
            .env("HABANA_VISIBLE_DEVICES", "")
            .env_remove("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT")
            .env_remove("GAUDIUM_DIRECT_STOCK_CONFIG")
            .env_remove("GAUDIUM_DIRECT_ROUTED_PROFILE")
            .output()
            .unwrap();
        assert!(run.status.success() && String::from_utf8_lossy(&run.stdout).contains("1 passed"), "{run:?}");
        return;
    }
    let root = TempDir::new("images");
    let stock = root.write("stock-sram.json", b"{}").display().to_string();
    let routed = root.path().join("routed");
    fs::create_dir_all(routed.join("images")).unwrap();
    fs::write(routed.join("config.json"), "{}").unwrap();
    let seen = root.path().join("seen");
    let of = |dir: &str| vec![format!("{dir}/config.json"), format!("{dir}/images"), "-".into()];
    let server = vec!["/server/config.json".to_string(), "/server/images".into(), "/server/debug".into()];
    for (family, json, precision) in [
        ("q3", qwen3_dense_json(false), WeightPrecision::Fp8),
        ("q35", qwen35_dense_json().to_string(), WeightPrecision::Fp8),
        ("q35moe", qwen35_moe_json().to_string(), WeightPrecision::Fp8),
        ("q4", qwen4_moe_json().to_string(), WeightPrecision::Fp8All),
        ("mg", muse_glimmer_json(), WeightPrecision::Fp8),
        ("g4", gemma4_e4b_json(), WeightPrecision::Fp8),
    ] {
        let dir = root.path().join(family);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), json).unwrap();
        let mut cfg = EngineConfig::new(dir, root.path().join("kernels"));
        cfg.precision = precision;
        let started_on = |nic: Option<&Path>| -> Vec<String> {
            let _ = fs::remove_file(&seen);
            let e = crate::engine::first_scales::ensure_by(&cfg, Path::new("h6"), nic, false, || {
                let mut run = gaudium_base::process::Command::new("/bin/sh");
                let [a, b, c] = NAMES.map(|name| format!("${{{name}--}}"));
                run.arg("-c").arg(format!("printf '%s\\n' \"{a}\" \"{b}\" \"{c}\" > '{}'; exit 3", seen.display()));
                Ok(run)
            })
            .unwrap_err();
            assert!(e.contains("exit status: 3"), "{family}: {e}");
            fs::read_to_string(&seen).unwrap().lines().map(str::to_owned).collect()
        };
        // A staged profile is the only selection its process sees, whatever else is named.
        assert_eq!(started_on(Some(Path::new("/staged"))), of("/staged"), "{family}");
        assert_eq!(started_on(None), server, "{family}");
        std::env::set_var("GAUDIUM_DIRECT_STOCK_CONFIG", &stock);
        std::env::set_var("GAUDIUM_DIRECT_ROUTED_PROFILE", &routed);
        assert_eq!(started_on(Some(Path::new("/staged"))), of("/staged"), "{family}");
        let own = match family {
            "q4" => server.clone(),
            "q35moe" => of(routed.to_str().unwrap()),
            _ => vec![stock.clone(), "-".into(), "/server/debug".into()],
        };
        assert_eq!(started_on(None), own, "{family}");
        std::env::remove_var("GAUDIUM_DIRECT_STOCK_CONFIG");
        std::env::remove_var("GAUDIUM_DIRECT_ROUTED_PROFILE");
    }
}

/// Machine-independent check that every admitted first-load FP8 configuration spawns exactly one
/// `--fp8-calibrate` child with the matching Direct family flag and model path, regardless of
/// whether the host has a card, built kernel objects, or pinned firmware profiles.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn admitted_first_loads_spawn_one_calibration_child_with_family_flag() {
    use std::os::unix::fs::PermissionsExt;
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[
        ("GAUDIUM_FP8_ACT", None),
        ("GAUDIUM_CARDS", None),
        ("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None),
        ("GAUDIUM_DIRECT_STOCK_CONFIG", None),
        ("GAUDIUM_DIRECT_ROUTED_PROFILE", None),
    ]);
    let root = TempDir::new("calib-spawn");
    let h6 = root.write("coeff.h6", b"stub-h6");
    let log = root.path().join("started");
    let recorder = root.path().join("recorder.sh");
    fs::write(&recorder, format!("#!/bin/sh\necho \"$@\" >> '{}'\nexit 7\n", log.display())).unwrap();
    fs::set_permissions(&recorder, fs::Permissions::from_mode(0o755)).unwrap();

    for (family, json, precision, flag) in [
        ("q3", qwen3_dense_json(false), WeightPrecision::Fp8, "--q3-direct"),
        ("q35", qwen35_dense_json().to_string(), WeightPrecision::Fp8, "--q3-direct"),
        ("q4", qwen4_moe_json().to_string(), WeightPrecision::Fp8All, "--q4-direct"),
        ("mg", muse_glimmer_json(), WeightPrecision::Fp8, "--mg-direct"),
        ("g4", gemma4_e4b_json(), WeightPrecision::Fp8, "--g4-direct"),
    ] {
        let dir = root.path().join(family);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), json).unwrap();
        let mut cfg = EngineConfig::new(dir.clone(), root.path().join("missing-kernels"));
        cfg.precision = precision;
        DirectLoad::with_h6(&h6)
            .preflight(&cfg)
            .unwrap_or_else(|e| panic!("{family}: admitted load must pass preflight: {e}"));
        let _ = fs::remove_file(&log);
        let err = crate::engine::first_scales::ensure_by(&cfg, &h6, None, false, || {
            Ok(gaudium_base::process::Command::new(&recorder))
        })
        .unwrap_err();
        assert!(err.contains("calibration") && err.contains("did not finish"), "{family}: {err}");
        let started: Vec<String> = fs::read_to_string(&log)
            .unwrap_or_default()
            .lines()
            .map(str::to_owned)
            .collect();
        assert_eq!(started.len(), 1, "{family}: {started:?}");
        assert!(
            started[0].starts_with("--fp8-calibrate") && started[0].contains(flag),
            "{family}: {started:?}"
        );
        assert!(started[0].contains(dir.to_str().unwrap()), "{family}: {started:?}");
    }
}

/// Machine-independent check that a spawned `--fp8-calibrate` child process does not inherit parent
/// drafter environment variables (for both 1-lane and multi-lane Qwen4 DFlash2 loads).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn first_load_calibration_child_strips_parent_drafter_env() {
    use std::os::unix::fs::PermissionsExt;
    const ALONE: &str = "TEST_CALIBRATION_STRIPS_DRAFTER_ENV";
    if std::env::var_os(ALONE).is_none() {
        let run = gaudium_base::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", std::thread::current().name().unwrap()])
            .env(ALONE, "1")
            .env("GAUDIUM_DRAFT_FP8", "0")
            .env("GAUDIUM_DRAFT_HEAD_FP8", "bf16")
            .env_remove("GAUDIUM_DRAFT_FP8_ACT")
            .env_remove("GAUDIUM_DRAFT_VOCAB")
            .env_remove("GAUDIUM_DRAFT_RING")
            .env_remove("GAUDIUM_MTP_GATE")
            .env_remove("GAUDIUM_FP8_ACT")
            .env_remove("GAUDIUM_CARDS")
            .env_remove("GAUDI_CARD_OWNER")
            .env_remove("GAUDI_CARDLOCK_DIR")
            .env("HABANA_VISIBLE_DEVICES", "")
            .env_remove("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT")
            .env_remove("GAUDIUM_DIRECT_STOCK_CONFIG")
            .env_remove("GAUDIUM_DIRECT_ROUTED_PROFILE")
            .output()
            .unwrap();
        assert!(
            run.status.success() && String::from_utf8_lossy(&run.stdout).contains("1 passed"),
            "{run:?}"
        );
        return;
    }

    let root = TempDir::new("calib-strip-drafter-env");
    let h6 = root.write("coeff.h6", b"stub-h6");
    let q4 = root.path().join("q4");
    fs::create_dir_all(&q4).unwrap();
    fs::write(q4.join("config.json"), qwen4_moe_json()).unwrap();
    let q4_draft = qwen4_dflash2_dir(&root, "q4-dflash2");

    let log = root.path().join("started");
    let env_log = root.path().join("started.env");
    let recorder = root.path().join("recorder.sh");
    fs::write(
        &recorder,
        format!(
            "#!/bin/sh\necho \"$@\" >> '{}'\nprintf 'GAUDIUM_DRAFT_FP8=%s|GAUDIUM_DRAFT_HEAD_FP8=%s|GAUDIUM_DRAFT_FP8_ACT=%s|GAUDIUM_DRAFT_VOCAB=%s|GAUDIUM_DRAFT_RING=%s|GAUDIUM_MTP_GATE=%s\\n' \"$GAUDIUM_DRAFT_FP8\" \"$GAUDIUM_DRAFT_HEAD_FP8\" \"$GAUDIUM_DRAFT_FP8_ACT\" \"$GAUDIUM_DRAFT_VOCAB\" \"$GAUDIUM_DRAFT_RING\" \"$GAUDIUM_MTP_GATE\" >> '{}'\nexit 7\n",
            log.display(),
            env_log.display(),
        ),
    )
    .unwrap();
    fs::set_permissions(&recorder, fs::Permissions::from_mode(0o755)).unwrap();

    for lanes in [1u64, 2] {
        // Construct and admit with parent BF16 drafter env vars active.
        std::env::remove_var("GAUDIUM_DRAFT_FP8_ACT");
        std::env::remove_var("GAUDIUM_DRAFT_VOCAB");
        std::env::remove_var("GAUDIUM_DRAFT_RING");
        std::env::remove_var("GAUDIUM_MTP_GATE");
        let mut cfg = EngineConfig::new(q4.clone(), root.path().join("missing-kernels"));
        assert_eq!(cfg.step.draft_fp8, Some(false));
        assert_eq!(cfg.step.draft_head, Some(DraftHead::Bf16));
        cfg.lanes = lanes;
        cfg.precision = WeightPrecision::Fp8All;
        cfg.spec = Some(SpecConfig {
            method: SpecMethod::DFlash2 { draft_model: q4_draft.clone() },
            draft_k: vec![],
        });
        DirectLoad::with_h6(&h6)
            .preflight(&cfg)
            .unwrap_or_else(|e| panic!("lanes={lanes}: admitted load must pass preflight: {e}"));

        // Set every remaining drafter env var before spawning the calibration child so the child
        // process proves all six are cleared.
        std::env::set_var("GAUDIUM_DRAFT_FP8_ACT", "/tmp/unused-draft-act.txt");
        std::env::set_var("GAUDIUM_DRAFT_VOCAB", "8192");
        std::env::set_var("GAUDIUM_DRAFT_RING", "1");
        std::env::set_var("GAUDIUM_MTP_GATE", "1");
        let _ = fs::remove_file(&log);
        let _ = fs::remove_file(&env_log);
        let err = crate::engine::first_scales::ensure_by(&cfg, &h6, None, false, || {
            Ok(gaudium_base::process::Command::new(&recorder))
        })
        .unwrap_err();
        assert!(err.contains("calibration") && err.contains("did not finish"), "lanes={lanes}: {err}");
        let started: Vec<String> = fs::read_to_string(&log)
            .unwrap_or_default()
            .lines()
            .map(str::to_owned)
            .collect();
        assert_eq!(started.len(), 1, "lanes={lanes}: {started:?}");
        assert!(
            started[0].starts_with("--fp8-calibrate") && started[0].contains("--q4-direct"),
            "lanes={lanes}: {started:?}"
        );
        let envs: Vec<String> = fs::read_to_string(&env_log)
            .unwrap_or_default()
            .lines()
            .map(str::to_owned)
            .collect();
        assert_eq!(
            envs,
            vec!["GAUDIUM_DRAFT_FP8=|GAUDIUM_DRAFT_HEAD_FP8=|GAUDIUM_DRAFT_FP8_ACT=|GAUDIUM_DRAFT_VOCAB=|GAUDIUM_DRAFT_RING=|GAUDIUM_MTP_GATE="],
            "lanes={lanes}: calibration child inherited parent drafter env: {envs:?}"
        );
    }
}

/// Machine-independent check through `DirectLoad::prepare` under synthetic HBM (no real control
/// node opened): deleting either the kernel-object room check or the in-process firmware check
/// fails on every host (cardless or with a card), without starting a calibration or creating its
/// table directory.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn prepare_enforces_kernel_and_firmware_gates_before_calibration_under_synthetic_hbm() {
    const ALONE: &str = "TEST_PREPARE_GATES_SYNTHETIC_HBM";
    if std::env::var_os(ALONE).is_none() {
        let mut run = gaudium_base::process::Command::new(std::env::current_exe().unwrap());
        run.args(["--exact", std::thread::current().name().unwrap()])
            .env(ALONE, "1")
            .env("HABANA_VISIBLE_DEVICES", "");
        for var in [
            "SCAL_CFG_OVERRIDE_PATH",
            "HABANA_SCAL_BIN_PATH",
            "HABANA_SCAL_DEBUG_BIN_PATH",
            "GAUDIUM_DIRECT_STOCK_CONFIG",
            "GAUDIUM_DIRECT_ROUTED_PROFILE",
            "GAUDIUM_FP8_ACT",
            "GAUDIUM_CARDS",
            "GAUDIUM_CARD_CONTROL",
            "GAUDI_CARD_ACCEL_INDEX",
            "GAUDI_CARD_OWNER",
            "GAUDI_CARDLOCK_DIR",
            "GAUDIUM_Q4_DIRECT_PREFILL_COMMIT",
            "GAUDIUM_DRAFT_FP8",
            "GAUDIUM_DRAFT_HEAD_FP8",
            "GAUDIUM_DRAFT_FP8_ACT",
            "GAUDIUM_DRAFT_VOCAB",
            "GAUDIUM_DRAFT_RING",
            "GAUDIUM_MTP_GATE",
        ] {
            run.env_remove(var);
        }
        let out = run.output().unwrap();
        assert!(
            out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
            "{out:?}"
        );
        return;
    }

    use crate::engine::direct_hbm::{with_test_probes, TestFixture, TEST_CARD_BYTES};
    let root = TempDir::new("prepare-gates");
    let h6 = root.write("coeff.h6", b"stub-h6");
    let load = DirectLoad::with_h6(&h6);
    let synth_card = || {
        TestFixture::from_cards(
            &[("01:00.0", 0, Some(TEST_CARD_BYTES))],
            Ok(Some(PathBuf::from("/dev/accel/accel_controlD0"))),
        )
    };

    // Dense families pass admission and synthetic HBM room checks, then fail closed at the
    // in-process firmware gate (`SCAL_CFG_OVERRIDE_PATH` -> `stock-sram.json`) with no table dir.
    for (family, json) in [
        ("q3", qwen3_dense_json(false)),
        ("q35", qwen35_dense_json().to_string()),
        ("mg", muse_glimmer_json()),
    ] {
        let dir = root.path().join(family);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), json).unwrap();
        let mut cfg = EngineConfig::new(dir, root.path().join("missing-kernels"));
        cfg.precision = WeightPrecision::Fp8;
        let table_dir = crate::engine::fp8_pack::act_path_of(&cfg).parent().unwrap().to_path_buf();
        load.preflight(&cfg)
            .unwrap_or_else(|e| panic!("{family}: admitted load must pass preflight: {e}"));
        let err = with_test_probes(synth_card(), || {
            load.prepare(&cfg).err().expect("missing stock-sram.json must fail prepare")
        });
        assert!(
            err.contains("so its activation scales are not measured either")
                && err.contains("SCAL_CFG_OVERRIDE_PATH"),
            "{family}: expected firmware gate refusal, got: {err}"
        );
        assert!(!table_dir.exists(), "{family}: prepare created table directory before firmware gate");
    }

    // Qwen4 1-lane K=0 and 1/2-lane DFlash2 pass admission and synthetic HBM discovery, then fail
    // closed at the missing kernel object gate with no table directory created.
    let q4 = root.path().join("q4");
    fs::create_dir_all(&q4).unwrap();
    fs::write(q4.join("config.json"), qwen4_moe_json()).unwrap();
    let q4_draft = qwen4_dflash2_dir(&root, "q4-dflash2");

    let mut q4_k0 = EngineConfig::new(q4.clone(), root.path().join("missing-kernels"));
    q4_k0.precision = WeightPrecision::Fp8All;
    let table_dir = crate::engine::fp8_pack::act_path_of(&q4_k0).parent().unwrap().to_path_buf();
    load.preflight(&q4_k0).unwrap();
    let err = with_test_probes(synth_card(), || {
        load.prepare(&q4_k0).err().expect("missing Qwen4 kernel must fail prepare")
    });
    assert!(err.contains("direct_embedp_gaudi2.o"), "q4 K=0: {err}");
    assert!(!table_dir.exists(), "q4 K=0: prepare created table directory before kernel gate");

    std::env::set_var("GAUDIUM_DRAFT_FP8", "0");
    std::env::set_var("GAUDIUM_DRAFT_HEAD_FP8", "bf16");
    for lanes in [1u64, 2] {
        let mut cfg = EngineConfig::new(q4.clone(), root.path().join("missing-kernels"));
        assert_eq!(cfg.step.draft_fp8, Some(false));
        assert_eq!(cfg.step.draft_head, Some(DraftHead::Bf16));
        cfg.lanes = lanes;
        cfg.precision = WeightPrecision::Fp8All;
        cfg.spec = Some(SpecConfig {
            method: SpecMethod::DFlash2 { draft_model: q4_draft.clone() },
            draft_k: vec![],
        });
        load.preflight(&cfg)
            .unwrap_or_else(|e| panic!("q4 dflash2 lanes={lanes} preflight failed: {e}"));
        let err = with_test_probes(synth_card(), || {
            load.prepare(&cfg).err().expect("missing Qwen4 taps kernel must fail prepare")
        });
        assert!(
            err.contains("direct_q4_taps_gaudi2.o")
                && !err.contains("a drafter precision needs a drafter"),
            "q4 dflash2 lanes={lanes}: {err}"
        );
        assert!(
            !table_dir.exists(),
            "q4 dflash2 lanes={lanes}: prepare created table directory before kernel gate"
        );
    }
}

/// A load that opens the card in this process is refused before its scales are measured where its open would
/// refuse the images, and the refusal names what to change. A load with a worker of its own is not.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn a_load_in_this_process_is_checked_on_its_own_images() {
    const ALONE: &str = "TEST_IMAGES_OF_A_LOAD";
    const NAMES: [&str; 3] = ["SCAL_CFG_OVERRIDE_PATH", "HABANA_SCAL_BIN_PATH", "HABANA_SCAL_DEBUG_BIN_PATH"];
    if std::env::var_os(ALONE).is_none() {
        // (what names images holds for the whole process)
        let mut run = gaudium_base::process::Command::new(std::env::current_exe().unwrap());
        run.args(["--exact", std::thread::current().name().unwrap()]).env(ALONE, "1");
        for name in NAMES.into_iter().chain(["GAUDIUM_FP8_ACT", "GAUDIUM_CARDS", "GAUDIUM_Q4_DIRECT_PREFILL_COMMIT"]) {
            run.env_remove(name);
        }
        let run = run.output().unwrap();
        assert!(run.status.success() && String::from_utf8_lossy(&run.stdout).contains("1 passed"), "{run:?}");
        return;
    }
    let root = TempDir::new("own-images");
    let load = DirectLoad::with_h6(root.write("coeff.h6", b"stub-h6"));
    // Two folders that look like staged profiles with a NIC image: what matters is which one is named where.
    let [own, other] = ["own", "other"].map(|name| {
        let dir = root.path().join(name);
        fs::create_dir_all(dir.join("images")).unwrap();
        fs::write(dir.join("config.json"), "[]").unwrap();
        fs::write(dir.join("images").join(crate::engine::insight::direct::profile::NAME), "nic").unwrap();
        dir
    });
    // (a check of experts tells the two apart by what is wrong with them)
    let short = other.join("images/eng_g2cf_mme.bin");
    fs::write(&short, "mme").unwrap();
    let started_on = |dir: Option<&Path>| match dir {
        Some(dir) => {
            std::env::set_var(NAMES[0], dir.join("config.json"));
            std::env::set_var(NAMES[1], dir.join("images"));
        }
        None => NAMES.iter().for_each(|name| std::env::remove_var(name)),
    };
    let add_own = format!("Add --direct-nic {}", own.display());
    let on_other = format!("SCAL_CFG_OVERRIDE_PATH={0}/config.json and HABANA_SCAL_BIN_PATH={0}/images", other.display());
    let reports = "on the Reports matrix image";
    // What is wrong, in the words of the one check that this load's open makes, and what to change.
    let [stock, stock_nic] = ["set SCAL_CFG_OVERRIDE_PATH to stock-sram.json", "direct benchmark requires stock engine image paths"];
    let routed = |why| format!("a Direct model with routed experts runs the G2R1 Reports MME image (docs/g2cfirm.md). That image is not in the released packages, so a machine that has only a package cannot run this model: {why}");
    let [routed_none, routed_own, routed_other] = ["no private image directory", "No such file or directory (os error 2)", &format!("wrong image size for {}", short.display())].map(routed);
    // (what the start names: nothing, a folder that no option names, and another one than --direct-nic)
    let dense = [(stock, "stock-sram.json"), (stock_nic, &add_own), ("wrong worker length", &on_other)];
    for (family, json, precision, says) in [
        ("q3", qwen3_dense_json(false), WeightPrecision::Fp8, dense),
        ("mg", muse_glimmer_json(), WeightPrecision::Fp8, dense),
        ("q35moe", qwen35_moe_json().to_string(), WeightPrecision::Fp8, [(&*routed_none, reports), (&routed_own, reports), (&routed_other, &on_other)]),
        ("q4", qwen4_moe_json().to_string(), WeightPrecision::Fp8All, [("no private image directory", reports), ("unexpected Stage 5 configuration", "image alone"), ("", "")]),
        ("g4", gemma4_e4b_json(), WeightPrecision::Fp8, [("", ""); 3]),
    ] {
        let dir = root.path().join(family);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), json).unwrap();
        let mut cfg = EngineConfig::new(dir, root.path().join("kernels"));
        cfg.precision = precision;
        for (start, nic, says) in [(None, None, says[0]), (Some(&own), None, says[1]), (Some(&own), Some(&other), says[2])] {
            if family == "q4" && nic.is_some() {
                // (outside --serve it takes a profile for BF16 only)
                continue;
            }
            started_on(start.map(|p| p.as_path()));
            let load = load.clone().with_nic(nic.cloned());
            for lanes in [1, 2] {
                cfg.lanes = lanes;
                let plan = load.preflight(&cfg).unwrap_or_else(|e| panic!("{family}, {lanes} lanes: {e}"));
                let checked = plan.check_images_here();
                if lanes > 1 || family == "g4" {
                    assert_eq!(checked, Ok(()), "{family}, {lanes} lanes");
                    continue;
                }
                let e = checked.expect_err(family);
                let (_, said) = e.split_once(", so its activation scales are not measured either: ").unwrap_or_else(|| panic!("{family}: {e}"));
                assert!(said.starts_with(&format!("{}. ", says.0)) && said.contains(says.1), "{family}, {says:?}: {e}");
            }
        }
    }
}

/// A load that its card does not hold, or whose scales cannot be measured there in BF16, is refused with
/// the sizes and takes no card time. The prompt positions a load keeps give way before that.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn a_load_the_card_does_not_hold_measures_no_scales() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[
        ("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None),
        ("GAUDIUM_FP8_ACT", None),
        ("GAUDIUM_CARDS", None),
    ]);
    let root = TempDir::new("no-room");
    let load = DirectLoad::with_h6(root.write("coeff.h6", b"stub-h6"));
    for (family, json, precision) in [
        ("q3", qwen3_dense_json(false), WeightPrecision::Fp8),
        ("q4", qwen4_moe_json().to_string(), WeightPrecision::Fp8All),
        ("mg", muse_glimmer_json(), WeightPrecision::Fp8),
        ("g4", gemma4_e4b_json(), WeightPrecision::Fp8),
    ] {
        let dir = root.path().join(family);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), json).unwrap();
        let mut cfg = EngineConfig::new(dir, root.path().join("kernels"));
        cfg.precision = precision;
        let begun = crate::engine::fp8_pack::act_path_of(&cfg).parent().unwrap().to_path_buf();
        let bytes = |cfg: &EngineConfig| {
            let plan = load.preflight(cfg).unwrap();
            crate::engine::fp8_pack::with_tables_to_come(crate::engine::first_scales::table_to_make(cfg), || plan.serving_bytes()).unwrap()
        };
        let with = |cfg: &EngineConfig, limit| {
            let cfg = EngineConfig { hbm_limit_bytes: Some(limit), ..cfg.clone() };
            let e = load.prepare(&cfg).err().unwrap_or_else(|| panic!("{family}: prepared without a table"));
            assert!(!begun.exists() || e.contains("the FP8 calibration of"), "{family}: {e}");
            e
        };
        if family == "q4" {
            // (the plan of one lane reads the kernel files, that of several does not)
            cfg.lanes = 2;
            let e = with(&cfg, 4 << 30);
            assert!(e.contains("GiB"), "{e}");
            assert!(!begun.exists(), "a calibration was begun");
            continue;
        }
        // (Gemma 4 plans its memory against the limit and says itself what is missing)
        let short = |e: &str| match family {
            "g4" => e.contains(": 1 short (the load does not fit the card's memory)"),
            _ => e.contains(" GiB of card memory with these settings, 1 MiB more than the "),
        };
        cfg.prefix_slots = 0;
        let bare = bytes(&cfg);
        let e = with(&cfg, bare - 1);
        assert!(short(&e), "{family}: {e}");
        assert!(!begun.exists(), "{family}: a calibration was begun");
        // Kept positions are not what such a load is refused for.
        cfg.prefix_slots = 1;
        let e = with(&cfg, bare - 1);
        assert!(short(&e), "{family}: {e}");
        // It fits in FP8, and the load in BF16 that measures it does not.
        let e = with(&cfg, bare);
        assert!(e.contains("BF16") && !e.contains("with these settings"), "{family}: {e}");
        assert!(!begun.exists(), "{family}: a calibration was begun");
    }
}

/// The collector takes the cards, readers and context it is given or refuses them, as a load does.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn a_calibrator_is_admitted_like_a_load() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None)]);
    let root = TempDir::new("cal-admit");
    let h6 = root.write("coeff.h6", b"stub-h6");
    let nic = root.path().join("nic");
    fs::create_dir_all(&nic).unwrap();
    for (name, json) in [
        ("q3", qwen3_dense_json(false)),
        ("q4", qwen4_moe_json().to_string()),
        ("g4", gemma4_e4b_json()),
        ("mg", muse_glimmer_json()),
    ] {
        let dir = root.path().join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), json).unwrap();
        let cfg = EngineConfig::new(dir, root.path().join("kernels"));
        let load = DirectLoad::with_h6(&h6);
        load.preflight_calibrator(&cfg).unwrap_or_else(|e| panic!("{name}: {e}"));
        let e = load.clone().with_nic(Some(nic.clone())).preflight_calibrator(&cfg).unwrap_err();
        assert!(e.contains("no readers"), "{name}: {e}");
        let one = EngineConfig { cards: Some("01:00.0".into()), ..cfg.clone() };
        assert!(load.preflight_calibrator(&one).unwrap_err().contains("in-process Direct load cannot honor --cards"), "{name}");
        let long = EngineConfig { max_ctx: 4096 << 20, ..cfg.clone() };
        assert!(load.preflight_calibrator(&long).is_err(), "{name}: a context no owner has");
        let bad_batch = EngineConfig { embed_batch: 3, ..cfg.clone() };
        assert!(load.preflight_calibrator(&bad_batch).unwrap_err().contains("--embed-batch"), "{name}");
        let bad_pool = EngineConfig { embed_pooling: Some(PoolingType::Mean), ..cfg.clone() };
        assert!(load.preflight_calibrator(&bad_pool).unwrap_err().contains("--pooling"), "{name}");
    }
}

/// An embedding load packs the rows it is asked for, or says that it cannot.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn an_embedding_load_has_the_rows_of_its_request_or_is_refused() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None)]);
    let root = TempDir::new("embed-rows");
    let h6 = root.write("coeff.h6", b"stub-h6");
    let dir = root.path().join("q3");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("config.json"), qwen3_dense_json(false)).unwrap();
    let mut cfg = EngineConfig::new(dir, root.path().join("kernels"));
    let load = DirectLoad::with_h6(&h6);
    let default = crate::engine::embed::DEFAULT_EMBED_BATCH;
    for (rows, ok_plain, ok_embed) in [
        (0, true, true),
        (default, true, true),
        (256, false, true),
        (1024, false, true),
        (3, false, false),
        (5000, false, false),
    ] {
        for (embeds, want) in [(false, ok_plain), (true, ok_embed)] {
            (cfg.embed_mode, cfg.embed_batch) = (embeds, rows);
            let got = load.preflight(&cfg).map(drop);
            assert_eq!(got.is_ok(), want, "{rows} rows, embeddings {embeds}: {got:?}");
        }
    }
    cfg.embed_mode = true;
    let bytes = |rows| load.preflight(&EngineConfig { embed_batch: rows, ..cfg.clone() }).unwrap().serving_bytes().unwrap();
    assert_eq!(bytes(0), bytes(default), "no size named is the default one");
    assert_eq!(bytes(256), bytes(default), "valid custom batch size plans cleanly");
}

/// What a plan tells of the lanes of Qwen4 is the plan their worker allocates, in the formats the load
/// resolves for its routed experts and values.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn the_plan_of_qwen4_lanes_is_the_plan_of_their_worker() {
    use crate::engine::qwen4::direct::{batch_worker, resolve_formats};
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None), ("GAUDIUM_FP8_ACT", None)]);
    let root = TempDir::new("q4-lanes");
    let h6 = root.write("coeff.h6", b"stub-h6");
    let dir = root.path().join("q4");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("config.json"), qwen4_moe_json()).unwrap();
    let plan = |precision, values| {
        let mut cfg = EngineConfig::new(dir.clone(), root.path().join("kernels"));
        (cfg.lanes, cfg.max_ctx) = (2, 32_768);
        (cfg.precision, cfg.kv_fp8_values) = (precision, values);
        cfg
    };
    // (a plan of the lanes takes seconds without optimization, so they are made side by side)
    let told: Vec<u64> = std::thread::scope(|s| {
        let runs = [
            (WeightPrecision::Bf16, None),
            (WeightPrecision::HybridMoeFp8, None),
            (WeightPrecision::Bf16, Some(true)),
        ]
        .map(|(precision, values)| {
            let cfg = plan(precision, values);
            let (routed, load) = (cfg.clone(), DirectLoad::with_h6(&h6));
            let told = s.spawn(move || load.preflight(&cfg)?.serving_bytes());
            // the server's route plans the same load from the formats it resolves itself
            let route = s.spawn(move || {
                let mut spec = crate::engine::model_spec(&routed.model_dir)?;
                spec.moe_routed = true;
                resolve_formats(&routed, &mut spec)?;
                batch_worker::serving_lanes(&routed, &spec, false).map(|(bytes, _)| bytes)
            });
            (precision, values, told, route)
        });
        runs.into_iter()
            .map(|(precision, values, told, route)| {
                let told = told.join().unwrap().unwrap_or_else(|e| panic!("{precision:?} {values:?}: {e}"));
                assert_eq!(Ok(told), route.join().unwrap(), "{precision:?} {values:?}");
                told
            })
            .collect()
    });
    assert!(told[1] < told[0], "FP8 experts take less: {told:?}");
    assert!(told[2] < told[0], "FP8 values take less: {told:?}");
}

/// Valid synthetic Qwen4 DFlash2 drafter directory (`config.json` + sparse `model.safetensors`
/// headers derived from the production `DraftPlan` schema), optionally omitting `skip` or
/// corrupting `zero_bytes` to `data_offsets: [0, 0]`.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn qwen4_dflash2_dir_with(
    root: &TempDir,
    name: &str,
    skip: Option<&str>,
    zero_bytes: Option<&str>,
) -> PathBuf {
    let dir = root.path().join(name);
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("config.json"),
        r#"{"architectures": ["DFlash2DraftModel"], "is_causal": true, "hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 5, "intermediate_size": 6144, "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 128, "rms_norm_eps": 1e-06, "rope_theta": 10000000, "sliding_window": 2048, "use_sliding_window": true, "dflash_config": {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": 248077, "selector_rank": 256, "selector_top_k": 16, "target_layer_ids": [19, 23, 27, 31, 35]}}"#,
    )
    .unwrap();
    crate::engine::qwen4::direct::draft_headers_with(&dir, skip, zero_bytes);
    dir
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn qwen4_dflash2_dir(root: &TempDir, name: &str) -> PathBuf {
    qwen4_dflash2_dir_with(root, name, None, None)
}

/// What a plan tells of a NemoChonk load is the placement its launch makes: in the formats it was
/// admitted with, with the MTP block that several cards stage also without a drafter, with the
/// exact verify row width `LiveClusterLaunch` sends to workers (including `GAUDIUM_NEMO_LOOKUP_MAX=0`),
/// and with the readers on the card that holds them.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn the_plan_of_nemochonk_is_the_placement_of_its_launch() {
    use crate::engine::nemochonk::cards::{
        pci::parse_pci_list,
        placement::{plan_direct, CardBudget, SpecPlacementOpts},
        prefill_cache::PrefillOptions,
    };
    use crate::engine::nemochonk::runtime::{drafter::{DrafterKind, DEFAULT_MTP_DEPTH}, engine as nc};
    use crate::engine::nemochonk::spec::tests::{FLASH_PARAMS, NANO_PARAMS};
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = TempDir::new("nc-bytes");
    let h6 = root.write("coeff.h6", b"stub-h6");
    let dram = 96u64 << 30;
    let mtp = || {
        Some(SpecConfig {
            method: SpecMethod::Mtp { reference: Vec::new(), tree: None, draft_vocab: 0 },
            draft_k: vec![],
        })
    };
    let four = "01:00.0,02:00.0,03:00.0,04:00.0";
    let border_buffers = crate::engine::nemochonk::cards::direct_stage::border_buffers_from_env().unwrap();
    for lookup_env in [Some("0"), None] {
        let _env = EnvGuard::set(&[
            ("GAUDIUM_CARDS", None),
            ("GAUDIUM_NEMO_LOOKUP_MAX", lookup_env),
            ("GAUDIUM_DIRECT_PROMPT_LOOKUP", None),
        ]);
        for (name, params, cards) in [("nano", NANO_PARAMS, "01:00.0"), ("flash", FLASH_PARAMS, four)] {
            let dir = root.path().join(format!("{name}-{}", lookup_env.unwrap_or("unset")));
            nemochonk_checkpoint(&dir, params);
            let mut told = Vec::new();
            for precision in [WeightPrecision::Bf16, WeightPrecision::Fp8] {
                for spec in [None, mtp()] {
                    let mut cfg = EngineConfig::new(dir.clone(), root.path().join("kernels"));
                    (cfg.cards, cfg.precision, cfg.spec) = (Some(cards.into()), precision, spec);
                    cfg.max_ctx = 32_768;
                    let drafts = cfg.spec.is_some();
                    let what = format!("{name}, lookup={lookup_env:?}, {border_buffers} transport banks, {precision:?}, drafts {drafts}");
                    let bytes = DirectLoad::with_h6(&h6)
                        .preflight(&cfg)
                        .and_then(|p| p.serving_bytes_for_dram(dram))
                        .unwrap_or_else(|e| panic!("{what}: {e}"));
                    let budgets = || -> Vec<CardBudget> {
                        let list = parse_pci_list(cards).unwrap();
                        list.into_iter().map(|pci| CardBudget::from_dram_bytes(pci, dram, false)).collect()
                    };
                    let launch = nc::place_load(&cfg, None, name, true, Some(budgets())).unwrap();
                    assert_eq!(bytes, launch.card_bytes(), "{what}");
                    assert_eq!(launch.use_builtin_mtp, drafts, "{what}");
                    assert_eq!(launch.include_mtp, drafts || launch.cards > 1, "{what}");
                    // Live launch reserves 8 verify rows for built-in MTP even with LOOKUP_MAX=0,
                    // and 4 verify rows for K=0 (including multi-card K=0 that stages MTP weights).
                    let expected_rows = if drafts { 8 } else { 4 };
                    assert_eq!(launch.max_step_rows, expected_rows, "{what}");

                    // Reconstruct the exact `SpecPlacementOpts` that `live_worker::spawn_with_readers`
                    // builds from `LiveClusterLaunch` and verify byte-for-byte agreement with
                    // `DirectPlan::serving_bytes_for_dram`.
                    let state = launch
                        .nc_spec
                        .default_state_opts(cfg.max_ctx, cfg.lanes)
                        .with_cache_formats(Some(launch.kv_format), launch.indexer_format);
                    let worker_placement = plan_direct(
                        &launch.nc_spec,
                        SpecPlacementOpts {
                            state,
                            max_step_rows: launch.max_step_rows.max(4),
                            tile_rows: launch.tile_rows.max(16),
                            prefix_slots: 0,
                            include_vision: false,
                            include_mtp: launch.include_mtp,
                            kernel_code_bytes_per_card: 16 << 20,
                            border_buffers,
                        },
                        budgets(),
                        launch.readers,
                        0,
                        &launch.formats,
                        PrefillOptions::from_env().unwrap().tiles,
                    )
                    .unwrap_or_else(|e| panic!("{what} worker placement: {e}"));
                    let worker_stages: Vec<u64> =
                        worker_placement.stages.iter().map(|s| s.total_hbm_bytes).collect();
                    assert_eq!(worker_stages, launch.per_card_bytes(), "{what}: worker stages");
                    assert_eq!(
                        bytes,
                        worker_stages.iter().copied().max().unwrap_or(0),
                        "{what}: serving_bytes_for_dram vs worker placement"
                    );
                    for s in &worker_placement.stages {
                        assert_eq!(s.step_rows, expected_rows, "{what}: stage step_rows");
                    }

                    // the planner of the launch, given that load's own settings, with and without the block
                    // and the readers
                    let plan = |drafter, include_mtp, readers| {
                        nc::plan_with_readers(
                            &launch.nc_spec, &launch.pci_list, cfg.max_ctx, 1, launch.tile_rows,
                            nc::prefill_slot_h().unwrap(), None, drafter, include_mtp,
                            Some(launch.kv_format), launch.indexer_format, &cfg.nemochonk_transport,
                            Some(budgets()), readers, &launch.formats,
                        )
                        .unwrap_or_else(|e| panic!("{what}: {e}"))
                    };
                    let stages = |p: &nc::NemoChonkLaunchPlan| -> Vec<u64> {
                        p.placement.stages.iter().map(|s| s.total_hbm_bytes).collect()
                    };
                    let active_drafter = if launch.use_builtin_mtp {
                        DrafterKind::BuiltInMtp { depth: DEFAULT_MTP_DEPTH }
                    } else {
                        DrafterKind::None
                    };
                    let staged = plan(active_drafter, launch.include_mtp, None);
                    assert_eq!(stages(&staged), stages(&launch.plan), "{what}");
                    let sum = |p: &nc::NemoChonkLaunchPlan| stages(p).iter().sum::<u64>();
                    if launch.include_mtp {
                        let bare = plan(DrafterKind::None, false, None);
                        assert!(sum(&bare) < sum(&staged), "{what}: the MTP block was not counted");
                    }
                    let ws = crate::engine::multi_card::placement::BlockWorkspace { block: 0, bytes: 64 << 20, ..Default::default() };
                    let read = plan(active_drafter, launch.include_mtp, Some(ws));
                    assert_eq!(sum(&read), sum(&staged) + (64 << 20), "{what}: the readers");
                    told.push((precision, drafts, bytes));
                }
            }
            let of = |p| told.iter().find(|t| t.0 == p && !t.1).unwrap().2;
            assert_ne!(of(WeightPrecision::Bf16), of(WeightPrecision::Fp8), "{name}: the formats of the load");
        }
    }
}

/// Cards and draft widths a standalone load is given are those it runs, or it is refused.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn named_cards_and_draft_widths_are_run_or_refused() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None), ("GAUDIUM_CARDS", None)]);
    let root = TempDir::new("cards-widths");
    let h6 = root.write("coeff.h6", b"stub-h6");
    let load = DirectLoad::with_h6(&h6);
    let at = |name: &str, json: String| {
        let dir = root.path().join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), json).unwrap();
        EngineConfig::new(dir, root.path().join("kernels"))
    };

    // The lanes of Qwen4 verify 1, 3 and 7 drafts together.
    let q4 = EngineConfig { lanes: 2, ..at("q4", qwen4_moe_json().into()) };
    let q4_drafter = qwen4_dflash2_dir(&root, "q4-dflash2");
    for (widths, runs) in [
        (vec![], true),
        (vec![1, 3, 7], true),
        (vec![7, 3, 1], true),
        (vec![7], false),
        (vec![1, 3], false),
        (vec![1, 3, 7, 15], false),
    ] {
        let mut cfg = q4.clone();
        cfg.spec = Some(SpecConfig {
            method: SpecMethod::DFlash2 { draft_model: q4_drafter.clone() },
            draft_k: widths.clone(),
        });
        let got = load.preflight(&cfg).map(drop);
        assert_eq!(got.is_ok(), runs, "{widths:?}: {got:?}");
        if !runs {
            let err = got.unwrap_err();
            assert!(err.contains("verify drafts of 1, 3 and 7"), "{widths:?}: {err}");
        }
    }

    // NemoChonk drafts one depth.
    let nc_dir = root.path().join("nc");
    nemochonk_checkpoint(&nc_dir, nemochonk_params_json());
    let mut nc = EngineConfig::new(nc_dir, root.path().join("kernels"));
    assert!(load.preflight(&nc).unwrap_err().contains("--cards"), "NemoChonk names its cards");
    nc.cards = Some("01:00.0".into());
    let depth = crate::engine::nemochonk::runtime::drafter::DEFAULT_MTP_DEPTH as u64;
    for (widths, runs) in [(vec![], true), (vec![depth], true), (vec![depth + 1], false), (vec![1, depth], false)] {
        nc.spec = Some(SpecConfig {
            method: SpecMethod::Mtp { reference: Vec::new(), tree: None, draft_vocab: 0 },
            draft_k: widths.clone(),
        });
        let got = load.preflight(&nc).map(drop);
        assert_eq!(got.is_ok(), runs, "{widths:?}: {got:?}");
    }

    // A load in this process cannot choose its card, and no other family runs on two.
    for (name, json) in [("q3", qwen3_dense_json(false)), ("mg", muse_glimmer_json())] {
        let cfg = at(name, json);
        for cards in ["01:00.0", "01:00.0,02:00.0", "nonsense"] {
            let e = load.preflight(&EngineConfig { cards: Some(cards.into()), ..cfg.clone() }).unwrap_err();
            assert!(e.contains("in-process Direct load cannot honor") && e.contains(cards), "{name} {cards}: {e}");
        }
    }
}

/// Every standalone load takes the cards it opens and refuses the others: none in this process, one in a
/// worker without a seat of its own, and all of them for NemoChonk.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn a_load_takes_only_the_cards_it_opens() {
    use DirectEngine::*;
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[("GAUDIUM_CARDS", None), ("GAUDIUM_CARD_LAUNCH", Some("true --only {pci} --"))]);
    let root = TempDir::new("cards-of-a-load");
    let h6 = root.write("coeff.h6", b"stub-h6");
    let dir = root.path().join("q3");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("config.json"), qwen3_dense_json(false)).unwrap();
    let mut plan = DirectLoad::with_h6(&h6)
        .preflight(&EngineConfig::new(dir, root.path().join("kernels")))
        .unwrap();
    let mut told = |engine, lanes, cards: Option<&str>| {
        (plan.engine, plan.cfg.lanes, plan.cfg.cards) = (engine, lanes, cards.map(str::to_owned));
        plan.check_cards(plan.in_worker())
    };
    let (one, two) = ("02:00.0", "01:00.0,02:00.0");
    let here = [(Qwen3, 1), (Qwen3Embed, 1), (Gemma4Check, 1), (MuseGlimmer, 1), (Qwen4, 1)];
    let worker = [(Gemma4, 1), (Inkling2, 1), (Qwen3, 2), (MuseGlimmer, 2), (Qwen4, 2)];
    for (engine, lanes) in here {
        for cards in [one, two] {
            let e = told(engine, lanes, Some(cards)).unwrap_err();
            assert!(e.contains("in-process Direct load cannot honor") && e.contains(cards), "{engine:?}: {e}");
        }
    }
    for (engine, lanes) in worker {
        assert_eq!(told(engine, lanes, Some(one)), Ok(()), "{engine:?}");
        let e = told(engine, lanes, Some(two)).unwrap_err();
        assert!(e.contains("single-worker Direct load cannot honor 2 cards") && e.contains(two), "{engine:?}: {e}");
    }
    for cards in [one, two] {
        assert_eq!(told(NemoChonk, 1, Some(cards)), Ok(()));
    }
    for (engine, lanes) in here.into_iter().chain(worker).chain([(NemoChonk, 1)]) {
        assert_eq!(told(engine, lanes, None), Ok(()), "{engine:?}");
    }
}

/// A load of edited weights answers every question as its engine does. A method of the trait with a
/// default that [`EditedEngine`] does not forward would compile and lose what the engine does there.
#[test]
fn an_edited_engine_forwards_every_method() {
    fn methods<'a>(source: &'a str, from: &str) -> Vec<&'a str> {
        let start = source.find(from).unwrap_or_else(|| panic!("no {from}"));
        let body = &source[start..];
        let body = &body[..body.find("\n}").unwrap()];
        body.lines()
            .filter_map(|l| l.strip_prefix("    fn "))
            .map(|l| &l[..l.find(['(', '<']).unwrap()])
            .collect()
    }
    let all = methods(include_str!("mod.rs"), "pub trait GenEngine");
    let edited = include_str!("direct_open.rs");
    let own = methods(edited, "impl GenEngine for EditedEngine");
    assert!(all.len() > 30, "{all:?}");
    for name in &all {
        assert!(own.contains(name), "{name} is not forwarded");
        assert!(edited.contains(&format!(".{name}(")), "{name} does not ask the engine");
    }
}

/// What an owner says of `cfg` before the table of its activation scales is measured.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn before_its_table(cfg: &EngineConfig, owner: impl FnOnce(&EngineConfig) -> Result<(), String>) -> Result<(), String> {
    use crate::engine::fp8_pack::{act_path_of, with_tables_to_come};
    with_tables_to_come([act_path_of(cfg)], || owner(cfg))
}

/// What the one-lane Qwen4 load of a server's worker decides.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn served(cfg: &EngineConfig) -> Result<(), String> {
    use crate::engine::qwen4::direct::{decode, Options};
    let ask = decode::Ask { resume: None, options: Options::TOKEN, readout: None, profile: false, remote: true };
    decode::admit(cfg, ask, false).map(drop)
}

/// Standalone 1-lane Qwen4 offline memory planning accepts pinned DFlash2 widths (`draft_k = [3]`)
/// just like preflight and live execution, while server admission and server planning still refuse
/// them (`Direct serving chooses DFlash2 width per request`).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn qwen4_standalone_planner_accepts_pinned_dflash2_width_while_server_refuses_it() {
    use crate::engine::qwen4::direct;
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None), ("GAUDIUM_FP8_ACT", None)]);
    let root = TempDir::new("q4-pinned-width");
    let h6 = root.write("coeff.h6", b"stub-h6");
    let dir = root.path().join("q4");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("config.json"), qwen4_moe_json()).unwrap();
    let drafter = qwen4_dflash2_dir(&root, "q4-dflash2");

    let mut unpinned = EngineConfig::new(dir.clone(), root.path().join("missing-kernels"));
    unpinned.lanes = 1;
    unpinned.precision = WeightPrecision::Bf16;
    unpinned.prefix_slots = 0;
    unpinned.prompt_store = None;
    unpinned.spec = Some(SpecConfig {
        method: SpecMethod::DFlash2 { draft_model: drafter.clone() },
        draft_k: vec![],
    });
    let mut pinned = unpinned.clone();
    pinned.spec = Some(SpecConfig {
        method: SpecMethod::DFlash2 { draft_model: drafter },
        draft_k: vec![3],
    });

    let load = DirectLoad::with_h6(&h6);
    let plan_unpinned = load.preflight(&unpinned).unwrap();
    let plan_pinned = load.preflight(&pinned).unwrap();
    let got_unpinned = plan_unpinned.serving_bytes();
    let got_pinned = plan_pinned.serving_bytes();
    // Both reach the same kernel/setup check; standalone never hits the server width refusal.
    assert_eq!(got_pinned, got_unpinned);
    if let Err(err) = &got_pinned {
        assert!(
            !err.contains("Direct serving chooses DFlash2 width per request"),
            "standalone serving_bytes hit server refusal: {err}"
        );
    }

    // Server admission and server verifier planning still refuse pinned DFlash2 width.
    let spec = crate::engine::model_spec(&dir).unwrap();
    let srv_bytes = direct::Options::TOKEN.verifier_bytes(&spec, &pinned, false).unwrap_err();
    assert!(srv_bytes.contains("Direct serving chooses DFlash2 width per request"), "{srv_bytes}");
    let srv_admit = served(&pinned).unwrap_err();
    assert!(srv_admit.contains("Direct serving chooses DFlash2 width per request"), "{srv_admit}");
}

/// Qwen4 refuses explicit unsupported drafter settings (including `draft_fp8 = Some(true)`) and
/// invalid/missing drafter checkpoints before calibration on both 1-lane and multi-lane loads.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn qwen4_explicit_drafter_settings_and_missing_drafter_are_refused() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None), ("GAUDIUM_FP8_ACT", None)]);
    let root = TempDir::new("q4-drafter-settings");
    let h6 = root.write("coeff.h6", b"stub-h6");
    let dir = root.path().join("q4");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("config.json"), qwen4_moe_json()).unwrap();
    let valid_drafter = qwen4_dflash2_dir(&root, "q4-dflash2");
    let missing_tensor_drafter =
        qwen4_dflash2_dir_with(&root, "q4-dflash2-missing-tensor", Some("layers.0.self_attn.q_proj.weight"), None);
    let zero_byte_drafter =
        qwen4_dflash2_dir_with(&root, "q4-dflash2-zero-byte", None, Some("layers.0.self_attn.q_proj.weight"));
    let empty_header_drafter = root.path().join("q4-dflash2-empty-header");
    fs::create_dir_all(&empty_header_drafter).unwrap();
    fs::copy(valid_drafter.join("config.json"), empty_header_drafter.join("config.json")).unwrap();
    fs::write(
        empty_header_drafter.join("model.safetensors"),
        [2, 0, 0, 0, 0, 0, 0, 0, b'{', b'}'],
    )
    .unwrap();
    let missing_drafter = root.path().join("no-such-drafter");
    let load = DirectLoad::with_h6(&h6);

    for lanes in [1u64, 2] {
        // Missing directory, empty safetensors header, missing required tensor, and zero-byte
        // mapped tensor all fail preflight/prepare before any scale dir is created.
        for (label, bad_dir, needles) in [
            ("missing dir", &missing_drafter, &["config.json"][..]),
            ("empty header", &empty_header_drafter, &["drafter tensor"][..]),
            (
                "missing required tensor",
                &missing_tensor_drafter,
                &["layers.0.self_attn.q_proj.weight"][..],
            ),
            (
                "zero-byte mapped tensor",
                &zero_byte_drafter,
                &["layers.0.self_attn.q_proj.weight", "0 mapped bytes", "8388608"][..],
            ),
        ] {
            let mut missing = EngineConfig::new(dir.clone(), root.path().join("kernels"));
            missing.lanes = lanes;
            missing.precision = WeightPrecision::Fp8All;
            missing.spec = Some(SpecConfig {
                method: SpecMethod::DFlash2 { draft_model: bad_dir.clone() },
                draft_k: vec![],
            });
            let table = crate::engine::fp8_pack::act_path_of(&missing);
            let e1 = load.preflight(&missing).unwrap_err();
            for needle in needles {
                assert!(e1.contains(needle), "lanes={lanes} {label} preflight missing {needle:?}: {e1}");
            }
            let e2 = load.prepare(&missing).err().unwrap();
            for needle in needles {
                assert!(e2.contains(needle), "lanes={lanes} {label} prepare missing {needle:?}: {e2}");
            }
            assert!(!table.parent().unwrap().exists(), "lanes={lanes} {label}: calibration must not start");
        }

        // Valid drafter with explicit BF16 (`draft_fp8 = Some(false)`) is accepted.
        let mut base = EngineConfig::new(dir.clone(), root.path().join("kernels"));
        base.lanes = lanes;
        base.precision = WeightPrecision::Bf16;
        base.spec = Some(SpecConfig {
            method: SpecMethod::DFlash2 { draft_model: valid_drafter.clone() },
            draft_k: vec![],
        });
        let mut bf16_draft = base.clone();
        bf16_draft.step.draft_fp8 = Some(false);
        load.preflight(&bf16_draft)
            .unwrap_or_else(|e| panic!("lanes={lanes} draft_fp8=false should pass: {e}"));

        // Explicit FP8 / calibration drafter settings are refused on both 1-lane and 2-lane loads.
        for (label, mutate) in [
            ("draft_fp8=true", Box::new(|c: &mut EngineConfig| c.step.draft_fp8 = Some(true)) as Box<dyn Fn(&mut EngineConfig)>),
            ("draft_head=fp8", Box::new(|c: &mut EngineConfig| c.step.draft_head = Some(DraftHead::Fp8))),
            ("draft_fp8_act", Box::new(|c: &mut EngineConfig| c.step.draft_fp8_act = Some(root.path().join("act.txt")))),
            ("draft_fp8_calibrate", Box::new(|c: &mut EngineConfig| c.step.draft_fp8_calibrate = Some(root.path().join("out.txt")))),
        ] {
            let mut bad = base.clone();
            mutate(&mut bad);
            let err = load.preflight(&bad).unwrap_err();
            assert!(err.contains("BF16 only"), "lanes={lanes} {label}: {err}");
            assert!(
                crate::engine::load_formats::loaded(&bad).is_err(),
                "lanes={lanes} {label}: load_formats::loaded must also refuse"
            );
        }

        // Drafter precision without a drafter is refused.
        let mut no_drafter = EngineConfig::new(dir.clone(), root.path().join("kernels"));
        no_drafter.lanes = lanes;
        no_drafter.step.draft_fp8 = Some(false);
        let err = load.preflight(&no_drafter).unwrap_err();
        assert!(err.contains("needs a drafter"), "lanes={lanes}: {err}");
    }

    // NemoChonk refuses every explicit CLI/Rust drafter precision or calibration flag with a
    // flag-specific preflight error instead of silently dropping them.
    let nc_dir = root.path().join("nc");
    nemochonk_checkpoint(&nc_dir, nemochonk_params_json());
    let mtp = Some(SpecConfig {
        method: SpecMethod::Mtp { reference: Vec::new(), tree: None, draft_vocab: 0 },
        draft_k: vec![],
    });
    for spec in [None, mtp] {
        let mut base = EngineConfig::new(nc_dir.clone(), root.path().join("kernels"));
        base.cards = Some("01:00.0".into());
        base.spec = spec;
        // (the options that name a part of the drafter are taken where there is one)
        let takes = |flag: &str| matches!(flag, "--draft-head" | "--draft-fp8") && base.spec.is_some();
        for (flag, mutate) in [
            ("--draft-fp8", Box::new(|c: &mut EngineConfig| c.step.draft_fp8 = Some(true)) as Box<dyn Fn(&mut EngineConfig)>),
            ("--draft-head", Box::new(|c: &mut EngineConfig| c.step.draft_head = Some(DraftHead::Fp8))),
            ("--draft-head", Box::new(|c: &mut EngineConfig| c.step.draft_head = Some(DraftHead::Bf16))),
            ("--draft-fp8-act", Box::new(|c: &mut EngineConfig| c.step.draft_fp8_act = Some(root.path().join("draft_act.txt")))),
            ("--draft-fp8-calibrate", Box::new(|c: &mut EngineConfig| c.step.draft_fp8_calibrate = Some(root.path().join("draft_cal.txt")))),
        ] {
            let mut bad = base.clone();
            mutate(&mut bad);
            if takes(flag) {
                load.preflight(&bad).unwrap_or_else(|e| panic!("nc {flag}: {e}"));
                continue;
            }
            let err = load.preflight(&bad).unwrap_err();
            assert!(err.contains(flag), "nc {flag}: {err}");
            let lf_err = crate::engine::load_formats::loaded(&bad).unwrap_err();
            assert!(lf_err.contains(flag), "nc loaded {flag}: {lf_err}");
        }
    }
}

/// Qwen3.8-27B FP8 admission validates both DFlash2 and DSpine drafter checkpoints (shard open,
/// required BF16 tensor headers, and mapped byte lengths) before FP8 calibration on both 1-lane
/// and multi-lane loads, without touching tensor payloads.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn qwen3_drafter_checkpoint_is_validated_before_calibration() {
    use crate::engine::shared::drafts::{dflash2, dspine};
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[("GAUDIUM_FP8_ACT", None), ("GAUDIUM_CARDS", None)]);
    let root = TempDir::new("q3-drafter-admit");
    let h6 = root.write("coeff.h6", b"stub-h6");
    let model = root.path().join("q38-27b");
    fs::create_dir_all(&model).unwrap();
    fs::write(model.join("config.json"), qwen35_dense_json()).unwrap();

    let make_dir = |name: &str, cfg_json: &str| {
        let d = root.path().join(name);
        fs::create_dir_all(&d).unwrap();
        fs::write(d.join("config.json"), cfg_json).unwrap();
        d
    };

    let df_no_weights = make_dir("df-no-weights", dflash2::tests::CFG_27B);
    let df_empty = make_dir("df-empty", dflash2::tests::CFG_27B);
    fs::write(df_empty.join("model.safetensors"), [2, 0, 0, 0, 0, 0, 0, 0, b'{', b'}']).unwrap();
    let df_missing_tensor = make_dir("df-missing", dflash2::tests::CFG_27B);
    dflash2::write_test_headers(&df_missing_tensor, Some("layers.0.self_attn.q_proj.weight"), None);
    let df_zero_byte = make_dir("df-zero-byte", dflash2::tests::CFG_27B);
    dflash2::write_test_headers(&df_zero_byte, None, Some("layers.0.self_attn.q_proj.weight"));
    let df_valid = make_dir("df-valid", dflash2::tests::CFG_27B);
    dflash2::write_test_headers(&df_valid, None, None);

    let ds_no_weights = make_dir("ds-no-weights", dspine::tests::CFG_27B);
    let ds_zero_byte = make_dir("ds-zero-byte", dspine::tests::CFG_27B);
    dspine::write_test_headers(&ds_zero_byte, None, Some("layers.0.self_attn.q_proj.weight"));
    let ds_valid = make_dir("ds-valid", dspine::tests::CFG_27B);
    dspine::write_test_headers(&ds_valid, None, None);

    let load = DirectLoad::with_h6(&h6);
    for lanes in [1u64, 2] {
        let bad_cases: [(&str, SpecMethod, &[&str]); 6] = [
            (
                "dflash2 no weights",
                SpecMethod::DFlash2 { draft_model: df_no_weights.clone() },
                &["open drafter safetensors"],
            ),
            (
                "dflash2 empty header",
                SpecMethod::DFlash2 { draft_model: df_empty.clone() },
                &["drafter tensor", "fc.weight"],
            ),
            (
                "dflash2 missing tensor",
                SpecMethod::DFlash2 { draft_model: df_missing_tensor.clone() },
                &["layers.0.self_attn.q_proj.weight"],
            ),
            (
                "dflash2 zero-byte tensor",
                SpecMethod::DFlash2 { draft_model: df_zero_byte.clone() },
                &["layers.0.self_attn.q_proj.weight", "0 mapped bytes", "41943040"],
            ),
            (
                "dspine no weights",
                SpecMethod::DSpine { draft_model: ds_no_weights.clone() },
                &["open drafter safetensors"],
            ),
            (
                "dspine zero-byte tensor",
                SpecMethod::DSpine { draft_model: ds_zero_byte.clone() },
                &["layers.0.self_attn.q_proj.weight", "0 mapped bytes", "41943040"],
            ),
        ];
        for (label, method, needles) in bad_cases {
            let mut cfg = EngineConfig::new(model.clone(), root.path().join("kernels"));
            cfg.lanes = lanes;
            cfg.precision = WeightPrecision::Fp8;
            cfg.step.draft_fp8 = matches!(method, SpecMethod::DSpine { .. }).then_some(true);
            cfg.spec = Some(SpecConfig { method, draft_k: vec![] });
            let table = crate::engine::fp8_pack::act_path_of(&cfg);
            let e1 = load.preflight(&cfg).unwrap_err();
            for needle in needles {
                assert!(e1.contains(needle), "lanes={lanes} {label} preflight missing {needle:?}: {e1}");
            }
            let e2 = load.prepare(&cfg).err().unwrap();
            for needle in needles {
                assert!(e2.contains(needle), "lanes={lanes} {label} prepare missing {needle:?}: {e2}");
            }
            assert!(!table.parent().unwrap().exists(), "lanes={lanes} {label}: calibration must not start");
        }

        // Complete sparse DFlash2 and DSpine fixtures pass preflight cleanly (no payload reads).
        for (label, method) in [
            ("dflash2 valid", SpecMethod::DFlash2 { draft_model: df_valid.clone() }),
            ("dspine valid", SpecMethod::DSpine { draft_model: ds_valid.clone() }),
        ] {
            let mut cfg = EngineConfig::new(model.clone(), root.path().join("kernels"));
            cfg.lanes = lanes;
            cfg.precision = WeightPrecision::Bf16;
            cfg.spec = Some(SpecConfig { method, draft_k: vec![] });
            load.preflight(&cfg)
                .unwrap_or_else(|e| panic!("lanes={lanes} {label} should pass preflight: {e}"));
        }
    }
}

/// Qwen3 Direct refuses unsupported drafter calibration/head/table flags early (before target
/// calibration and card acquisition), validates explicit `--draft-fp8-act` tables on FP8 DSpine
/// loads upfront, and preserves valid `--draft-fp8-act` through env parsing -> preflight -> descriptor.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn qwen3_dspine_draft_fp8_act_and_calibrate_admission_and_preservation() {
    use crate::engine::shared::drafts::{dflash2, dspine};
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[
        ("GAUDIUM_FP8_ACT", None),
        ("GAUDIUM_CARDS", None),
        ("GAUDIUM_DRAFT_FP8", None),
        ("GAUDIUM_DRAFT_HEAD_FP8", None),
        ("GAUDIUM_DRAFT_FP8_ACT", None),
    ]);
    let root = TempDir::new("q3-dspine-opts");
    let h6 = root.write("coeff.h6", b"stub-h6");

    let q38 = root.path().join("q38-27b");
    fs::create_dir_all(&q38).unwrap();
    fs::write(q38.join("config.json"), qwen35_dense_json()).unwrap();

    let q3_8b = root.path().join("q3-8b");
    fs::create_dir_all(&q3_8b).unwrap();
    fs::write(q3_8b.join("config.json"), qwen3_dense_json(false)).unwrap();

    let make_draft = |name: &str, cfg_json: &str, is_dflash2: bool| {
        let d = root.path().join(name);
        fs::create_dir_all(&d).unwrap();
        fs::write(d.join("config.json"), cfg_json).unwrap();
        if is_dflash2 {
            dflash2::write_test_headers(&d, None, None);
        } else {
            dspine::write_test_headers(&d, None, None);
        }
        d
    };
    let ds_27b = make_draft("ds-27b", dspine::tests::CFG_27B, false);
    let df_27b = make_draft("df-27b", dflash2::tests::CFG_27B, true);
    let ds_8b = make_draft("ds-8b", dspine::tests::CFG_8B, false);

    let write_draft_table = |name: &str, nl: usize, omit: Option<&str>, include_head: bool| {
        let mut text = String::new();
        for l in 0..nl {
            for site in ["xin", "core", "h2", "m"] {
                let k = format!("D{l}_{site}");
                if omit != Some(k.as_str()) {
                    text.push_str(&format!("{k} 2 30.0 1.0\n"));
                }
            }
        }
        if include_head {
            text.push_str(&format!("D{nl}_xin 2 30.0 1.0\n"));
        }
        root.write(name, text.as_bytes())
    };
    let write_target_table = |name: &str, layers: usize| {
        let mut text = String::new();
        for l in 0..layers {
            for site in ["h", "core", "h2", "m"] {
                text.push_str(&format!("L{l}_{site} 2 30.0 1.0\n"));
            }
        }
        root.write(name, text.as_bytes())
    };

    let missing_act = root.path().join("missing-draft-act.txt");
    let no_layer_act = write_draft_table("ds-no-d0-m.txt", 5, Some("D0_m"), true);
    let no_head_act = write_draft_table("ds-no-head.txt", 5, None, false);
    let valid_draft_act = write_draft_table("ds-valid.txt", 5, None, true);
    let q38_target_act = write_target_table("q38-target-act.txt", 64);
    let q3_8b_target_act = write_target_table("q3-8b-target-act.txt", 36);
    let cal_out = root.path().join("draft-cal-out.txt");
    let load = DirectLoad::with_h6(&h6);

    // 1. Negative cases on Qwen3.8-27B FP8 (without target scale table -> would otherwise trigger
    // target calibration!) for 1-lane and 2-lane loads.
    for lanes in [1u64, 2] {
        let base_ds = |precision| {
            let mut cfg = EngineConfig::new(q38.clone(), root.path().join("kernels"));
            cfg.lanes = lanes;
            cfg.precision = precision;
            cfg.step.draft_fp8 = Some(precision == WeightPrecision::Fp8);
            cfg.spec = Some(SpecConfig {
                method: SpecMethod::DSpine { draft_model: ds_27b.clone() },
                draft_k: vec![],
            });
            cfg
        };
        let cases: [(&str, EngineConfig, &[&str]); 7] = [
            (
                "dspine --draft-fp8-calibrate",
                {
                    let mut c = base_ds(WeightPrecision::Fp8);
                    c.step.draft_fp8_calibrate = Some(cal_out.clone());
                    c
                },
                &["--draft-fp8-calibrate"],
            ),
            (
                "dspine --draft-head fp8",
                {
                    let mut c = base_ds(WeightPrecision::Fp8);
                    c.step.draft_head = Some(DraftHead::Fp8);
                    c
                },
                &["--draft-head"],
            ),
            (
                "dspine missing --draft-fp8-act",
                {
                    let mut c = base_ds(WeightPrecision::Fp8);
                    c.step.draft_fp8_act = Some(missing_act.clone());
                    c
                },
                &["dspine FP8 table", "missing-draft-act.txt"],
            ),
            (
                "dspine --draft-fp8-act missing layer site",
                {
                    let mut c = base_ds(WeightPrecision::Fp8);
                    c.step.draft_fp8_act = Some(no_layer_act.clone());
                    c
                },
                &["dspine FP8 table", "D0_m"],
            ),
            (
                "dspine --draft-fp8-act missing readout site",
                {
                    let mut c = base_ds(WeightPrecision::Fp8);
                    c.step.draft_fp8_act = Some(no_head_act.clone());
                    c
                },
                &["dspine FP8 table", "D5_xin"],
            ),
            (
                "bf16 dspine --draft-fp8-act",
                {
                    let mut c = base_ds(WeightPrecision::Bf16);
                    c.step.draft_fp8_act = Some(valid_draft_act.clone());
                    c
                },
                &["--draft-fp8-act", "BF16"],
            ),
            (
                "dflash2 --draft-fp8-act",
                {
                    let mut c = EngineConfig::new(q38.clone(), root.path().join("kernels"));
                    c.lanes = lanes;
                    c.precision = WeightPrecision::Fp8;
                    c.spec = Some(SpecConfig {
                        method: SpecMethod::DFlash2 { draft_model: df_27b.clone() },
                        draft_k: vec![],
                    });
                    c.step.draft_fp8_act = Some(valid_draft_act.clone());
                    c
                },
                &["--draft-fp8-act"],
            ),
        ];
        for (label, cfg, needles) in cases {
            let table = crate::engine::fp8_pack::act_path_of(&cfg);
            let e1 = load.preflight(&cfg).unwrap_err();
            let e2 = load.prepare(&cfg).err().unwrap();
            for needle in needles {
                assert!(e1.contains(needle), "lanes={lanes} {label} preflight missing {needle:?}: {e1}");
                assert!(e2.contains(needle), "lanes={lanes} {label} prepare missing {needle:?}: {e2}");
            }
            assert!(!table.parent().unwrap().exists(), "lanes={lanes} {label}: calibration must not start");
        }
    }

    // 2. Qwen3-8B FP8 with an FP8 drafter and a missing `--draft-fp8-act` must refuse the missing
    // table instead of silently falling back to BF16 drafting; a table alone names no format.
    {
        let mut c = EngineConfig::new(q3_8b.clone(), root.path().join("kernels"));
        c.precision = WeightPrecision::Fp8;
        c.spec = Some(SpecConfig {
            method: SpecMethod::DSpine { draft_model: ds_8b.clone() },
            draft_k: vec![],
        });
        c.step.draft_fp8_act = Some(missing_act.clone());
        let err = load.preflight(&c).unwrap_err();
        assert!(err.contains("--draft-fp8 1"), "{err}");
        c.step.draft_fp8 = Some(true);
        let err = load.preflight(&c).unwrap_err();
        assert!(err.contains("dspine FP8 table") && err.contains("missing-draft-act.txt"), "{err}");

        // Explicit BF16 drafting (`draft_fp8 = Some(false)`) with `--draft-fp8-act` is refused.
        c.step.draft_fp8 = Some(false);
        c.step.draft_fp8_act = Some(valid_draft_act.clone());
        let err = load.preflight(&c).unwrap_err();
        assert!(err.contains("--draft-fp8-act") && err.contains("BF16"), "{err}");
    }

    // 3. K=0 and DFusion seed refuse `--draft-fp8-calibrate`, `--draft-fp8-act`, and `--draft-head`.
    for (label, spec, needle) in [
        ("K=0", None, "needs a drafter"),
        (
            "seed",
            Some(SpecConfig { method: SpecMethod::DFusion, draft_k: vec![7] }),
            "no drafter precision",
        ),
    ] {
        for mutate in [
            Box::new(|c: &mut EngineConfig| c.step.draft_fp8_calibrate = Some(cal_out.clone()))
                as Box<dyn Fn(&mut EngineConfig)>,
            Box::new(|c: &mut EngineConfig| c.step.draft_fp8_act = Some(valid_draft_act.clone())),
            Box::new(|c: &mut EngineConfig| c.step.draft_head = Some(DraftHead::Fp8)),
        ] {
            let mut c = EngineConfig::new(q38.clone(), root.path().join("kernels"));
            c.spec = spec.clone();
            mutate(&mut c);
            let err = load.preflight(&c).unwrap_err();
            assert!(err.contains(needle), "{label}: {err}");
        }
    }

    // 4. Positive preservation through `EngineConfig` -> `DirectLoad::preflight` ->
    // `qwen3::direct::descriptor`: valid `--draft-fp8-act` is preserved beside an FP8 DSpine
    // on both Qwen3.8-27B and Qwen3-8B (avoid mutating process-wide
    // `GAUDIUM_DRAFT_FP8_ACT` in the parallel lib test binary; env-var parsing is covered in the
    // isolated `direct_load_entry` integration test).
    for (label, model_dir, draft_dir, target_act, lanes) in [
        ("q38 1-lane", &q38, &ds_27b, &q38_target_act, 1u64),
        ("q38 2-lane", &q38, &ds_27b, &q38_target_act, 2u64),
        ("q3-8b 1-lane", &q3_8b, &ds_8b, &q3_8b_target_act, 1u64),
    ] {
        let mut cfg = EngineConfig::new(model_dir.clone(), root.path().join("kernels"));
        cfg.step.draft_fp8 = Some(true);
        cfg.step.draft_fp8_act = Some(valid_draft_act.clone());
        cfg.lanes = lanes;
        cfg.precision = WeightPrecision::Fp8;
        cfg.fp8_act = Some(target_act.clone());
        cfg.spec = Some(SpecConfig {
            method: SpecMethod::DSpine { draft_model: draft_dir.clone() },
            draft_k: vec![],
        });
        let plan = load
            .preflight(&cfg)
            .unwrap_or_else(|e| panic!("{label} preflight failed: {e}"));
        assert_eq!(
            plan.config().step.draft_fp8_act.as_deref(),
            Some(valid_draft_act.as_path()),
            "{label}: preflight dropped draft_fp8_act"
        );
        let (_, _, model, block) = crate::engine::qwen3::direct::descriptor(plan.config())
            .unwrap_or_else(|e| panic!("{label} descriptor failed: {e}"));
        assert!(model.fp8_weights && block.fp8(), "{label}: expected FP8 target + FP8 DSpine");
    }

    // 5. Weight-derived scales (no `--draft-fp8-act`, no default file) still pass Qwen3.8-27B FP8.
    {
        let mut cfg = EngineConfig::new(q38.clone(), root.path().join("kernels"));
        cfg.precision = WeightPrecision::Fp8;
        cfg.step.draft_fp8 = Some(true);
        cfg.fp8_act = Some(q38_target_act);
        cfg.spec = Some(SpecConfig {
            method: SpecMethod::DSpine { draft_model: ds_27b },
            draft_k: vec![],
        });
        let plan = load.preflight(&cfg).unwrap();
        assert!(plan.config().step.draft_fp8_act.is_none());
        let (_, _, model, block) = crate::engine::qwen3::direct::descriptor(plan.config()).unwrap();
        assert!(model.fp8_weights && block.fp8());
    }
}

/// Direct Qwen3 (1-lane and 2-lane) and all other Direct engines refuse every SynapseAI-only
/// drafter steering and decode-step option early in admission without rejecting defaults or
/// explicit `--draft-lookup 0` opt-out.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn qwen3_direct_refuses_all_unsupported_dspine_steering_and_step_flags() {
    use crate::engine::{shared::drafts::dspine, step_opts::GdnVerify};
    use crate::decisions::LookupMode;
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[
        ("GAUDIUM_FP8_ACT", None),
        ("GAUDIUM_CARDS", None),
        ("GAUDIUM_DRAFT_FP8", None),
        ("GAUDIUM_DRAFT_HEAD_FP8", None),
        ("GAUDIUM_DRAFT_FP8_ACT", None),
        ("GAUDIUM_GDN_VERIFY", None),
        ("GAUDIUM_GDN_FAST_ROWS", None),
        ("GAUDIUM_K0_PIPELINE", None),
        ("GAUDIUM_K0_HOLD", None),
    ]);
    let root = TempDir::new("q3-dspine-steering");
    let h6 = root.write("coeff.h6", b"stub-h6");
    let q38 = root.path().join("q38-27b");
    fs::create_dir_all(&q38).unwrap();
    fs::write(q38.join("config.json"), qwen35_dense_json()).unwrap();
    let ds_27b = root.path().join("ds-27b");
    fs::create_dir_all(&ds_27b).unwrap();
    fs::write(ds_27b.join("config.json"), dspine::tests::CFG_27B).unwrap();
    dspine::write_test_headers(&ds_27b, None, None);

    let load = DirectLoad::with_h6(&h6);
    let flags: [(&str, fn(&mut EngineConfig)); 22] = [
        ("--draft-block", |c| {
            c.step.draft_block = Some(8);
            c.step.draft_gate = Some(0.5);
            c.step.draft_lookup = Some(4);
        }),
        ("--draft-block", |c| c.step.draft_block = Some(8)),
        ("--draft-gate", |c| c.step.draft_gate = Some(0.5)),
        ("--draft-gate-min", |c| c.step.draft_gate_min = Some(2)),
        ("--draft-gate-cut", |c| c.step.draft_gate_cut = Some(0.6)),
        ("--draft-gate-width", |c| c.step.draft_gate_width = Some(false)),
        ("--draft-gate-fresh", |c| c.step.draft_gate_fresh = Some(true)),
        ("--draft-full-rows", |c| c.step.draft_full_rows = Some(8)),
        ("--draft-share-scratch", |c| c.step.draft_share_scratch = Some(true)),
        ("--draft-lookup", |c| c.step.draft_lookup = Some(4)),
        ("--draft-lookup-match", |c| c.step.draft_lookup_match = Some(8)),
        ("--draft-lookup-branch", |c| c.step.draft_lookup_branch = Some(LookupMode::LookCut)),
        ("--draft-lookup-branch-min", |c| c.step.draft_lookup_branch_min = Some(8)),
        ("--draft-lookup-branch-rows", |c| c.step.draft_lookup_branch_rows = Some(4)),
        ("--draft-lookup-branch-low", |c| c.step.draft_lookup_branch_low = Some(4)),
        ("--draft-lookup-check", |c| c.step.draft_lookup_check = true),
        ("--gdn-verify", |c| {
            c.step.gdn_verify = GdnVerify::Mme;
            c.step.gdn_verify_asked = true;
        }),
        // Public Rust callers setting `gdn_verify` directly without `gdn_verify_asked`:
        ("--gdn-verify", |c| {
            c.step.gdn_verify = GdnVerify::Mme;
            assert!(!c.step.gdn_verify_asked);
        }),
        ("--gdn-verify", |c| {
            c.step.gdn_verify = GdnVerify::Replay;
            assert!(!c.step.gdn_verify_asked);
        }),
        ("--gdn-fast-rows", |c| c.step.gdn_fast_rows = Some(true)),
        ("--k0-pipeline", |c| c.step.k0_pipeline = false),
        ("--k0-hold", |c| c.step.k0_hold = 16),
    ];

    for lanes in [1u64, 2] {
        let mut base = EngineConfig::new(q38.clone(), root.path().join("kernels"));
        base.lanes = lanes;
        base.precision = WeightPrecision::Fp8;
        base.step.draft_fp8 = Some(true);
        base.spec = Some(SpecConfig {
            method: SpecMethod::DSpine { draft_model: ds_27b.clone() },
            draft_k: vec![],
        });

        // Defaults and explicit `--draft-lookup 0` opt-out both pass preflight cleanly.
        load.preflight(&base)
            .unwrap_or_else(|e| panic!("lanes={lanes} default failed: {e}"));
        let mut opt_out = base.clone();
        opt_out.step.draft_lookup = Some(0);
        load.preflight(&opt_out)
            .unwrap_or_else(|e| panic!("lanes={lanes} draft_lookup=0 failed: {e}"));

        // Every unsupported steering/step flag fails preflight, prepare (before calibration), and
        // direct family admission (`admit_load` / `batch_worker::admit_load`).
        for (flag, mutate) in flags {
            let mut bad = base.clone();
            mutate(&mut bad);
            let table = crate::engine::fp8_pack::act_path_of(&bad);
            let e_pre = load.preflight(&bad).unwrap_err();
            let e_prep = load.prepare(&bad).err().unwrap();
            let e_own = if lanes > 1 {
                before_its_table(&bad, |cfg| crate::engine::qwen3::direct::batch_worker::admit_load(cfg, false))
                    .unwrap_err()
            } else {
                before_its_table(&bad, |cfg| crate::engine::qwen3::direct::admit_load(cfg, false)).unwrap_err()
            };
            for (where_, err) in [("preflight", e_pre), ("prepare", e_prep), ("owner", e_own)] {
                assert!(err.contains(flag), "lanes={lanes} {flag} ({where_}): {err}");
            }
            assert!(!table.parent().unwrap().exists(), "lanes={lanes} {flag}: calibration must not start");
        }
    }

    // Public Rust caller setting `step.gdn_verify = GdnVerify::Mme` on a default 1-lane K=0 config
    // (leaving `gdn_verify_asked == false`) is refused by preflight, prepare, and owner admission.
    {
        let k0 = EngineConfig::new(q38.clone(), root.path().join("kernels"));
        assert_eq!(k0.lanes, 1);
        assert!(!k0.step.gdn_verify_asked);
        load.preflight(&k0).unwrap();
        for mode in [GdnVerify::Mme, GdnVerify::Replay] {
            let mut bad = k0.clone();
            bad.step.gdn_verify = mode;
            assert!(!bad.step.gdn_verify_asked);
            let e_pre = load.preflight(&bad).unwrap_err();
            let e_own = before_its_table(&bad, |cfg| crate::engine::qwen3::direct::admit_load(cfg, false)).unwrap_err();
            assert!(e_pre.contains("--gdn-verify"), "{mode:?} preflight: {e_pre}");
            assert!(e_own.contains("--gdn-verify"), "{mode:?} owner: {e_own}");
        }
    }

    // Other Direct families (e.g. Qwen4) also reject SynapseAI steering and `--draft-beside` /
    // `--q4-step-prefill` options via `check_options`.
    let q4 = root.path().join("q4");
    fs::create_dir_all(&q4).unwrap();
    fs::write(q4.join("config.json"), qwen4_moe_json()).unwrap();
    let mut q4_bad = EngineConfig::new(q4.clone(), root.path().join("kernels"));
    q4_bad.step.draft_block = Some(8);
    let err = load.preflight(&q4_bad).unwrap_err();
    assert!(err.contains("--draft-block"), "q4: {err}");
    let mut q4_beside = EngineConfig::new(q4.clone(), root.path().join("kernels"));
    q4_beside.draft_beside = Some(root.path().join("other-drafter"));
    let err = load.preflight(&q4_beside).unwrap_err();
    assert!(err.contains("--draft-beside"), "q4 draft_beside: {err}");
}

/// Multi-lane Qwen4 Direct batch workers do not transmit `--profile-steps` and must refuse
/// profiling upfront across `DirectLoad`, batch worker admission, and server batch validation,
/// while 1-lane diagnostic BF16 K=0 Qwen4 continues to accept it.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn qwen4_batch_refuses_profile_steps_while_one_lane_keeps_it() {
    use crate::engine::qwen4::direct;
    use crate::profiler::ProfileWindow;
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None), ("GAUDIUM_FP8_ACT", None)]);
    let root = TempDir::new("q4-batch-profile");
    let h6 = root.write("coeff.h6", b"stub-h6");
    let q4 = root.path().join("q4");
    fs::create_dir_all(&q4).unwrap();
    fs::write(q4.join("config.json"), qwen4_moe_json()).unwrap();
    let load = DirectLoad::with_h6(&h6);
    let win = vec![ProfileWindow::parse("1-2").unwrap()];

    // 1-lane BF16 K=0 at 4096 context honours `--profile-steps` cleanly (diagnostic engine).
    let mut one = EngineConfig::new(q4.clone(), root.path().join("kernels"));
    one.lanes = 1;
    one.max_ctx = 4096;
    one.precision = WeightPrecision::Bf16;
    one.step.profile = win.clone();
    load.preflight(&one)
        .unwrap_or_else(|e| panic!("1-lane BF16 K=0 profiling should pass: {e}"));
    // Remote 1-lane served worker refuses `--profile-steps` because its wire does not carry it.
    let err = served(&one).unwrap_err();
    assert!(err.contains("--profile-steps"), "1-lane worker: {err}");

    // Multi-lane (`lanes = 2`) BF16 and FP8All loads refuse `--profile-steps` everywhere before
    // calibration or worker launch.
    for precision in [WeightPrecision::Bf16, WeightPrecision::Fp8All] {
        let mut two = EngineConfig::new(q4.clone(), root.path().join("kernels"));
        two.lanes = 2;
        two.max_ctx = 4096;
        two.precision = precision;
        two.step.profile = win.clone();
        let table = crate::engine::fp8_pack::act_path_of(&two);
        let e_pre = load.preflight(&two).unwrap_err();
        let e_prep = load.prepare(&two).err().unwrap();
        let e_opts = direct::batch_worker::options(&two).unwrap_err();
        let e_admit = before_its_table(&two, |cfg| direct::batch_worker::admit_load(cfg, false)).unwrap_err();
        for (where_, err) in [
            ("preflight", e_pre),
            ("prepare", e_prep),
            ("options", e_opts),
            ("admit_load", e_admit),
        ] {
            assert!(
                err.contains("--profile-steps"),
                "{precision:?} {where_} missing --profile-steps: {err}"
            );
        }
        assert!(
            !table.parent().unwrap().exists(),
            "{precision:?}: calibration must not start when profiling is refused"
        );
    }
}

/// Gemma 4 and Muse Glimmer K=0 (no drafter) loads refuse unused `step.draft_fp8` upfront
/// across 1-lane and multi-lane configs before first-load calibration or worker launch.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn gemma4_and_muse_glimmer_k0_refuse_unused_draft_fp8_before_calibration() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[
        ("GAUDIUM_FP8_ACT", None),
        ("GAUDIUM_CARDS", None),
        ("GAUDIUM_DRAFT_FP8", None),
    ]);
    let root = TempDir::new("g4-mg-k0-draft-fp8");
    let h6 = root.write("coeff.h6", b"stub-h6");
    let g4 = root.path().join("g4-e4b");
    fs::create_dir_all(&g4).unwrap();
    fs::write(g4.join("config.json"), gemma4_e4b_json()).unwrap();
    let mg = root.path().join("mg-30b");
    fs::create_dir_all(&mg).unwrap();
    fs::write(mg.join("config.json"), muse_glimmer_json()).unwrap();
    let load = DirectLoad::with_h6(&h6);

    for (name, dir) in [("gemma4", &g4), ("muse_glimmer", &mg)] {
        for lanes in [1u64, 2] {
            let mut base = EngineConfig::new(dir.clone(), root.path().join("kernels"));
            base.lanes = lanes;
            base.precision = WeightPrecision::Fp8;
            // Default K=0 (no `draft_fp8`) passes preflight.
            load.preflight(&base)
                .unwrap_or_else(|e| panic!("{name} lanes={lanes} default K=0 failed: {e}"));

            for asked in [true, false] {
                let mut bad = base.clone();
                bad.step.draft_fp8 = Some(asked);
                let table = crate::engine::fp8_pack::act_path_of(&bad);
                let e_pre = load.preflight(&bad).unwrap_err();
                let e_prep = load.prepare(&bad).err().unwrap();
                let e_own = if name == "gemma4" {
                    before_its_table(&bad, |cfg| crate::engine::gemma4::direct::admit_load(cfg, false)).unwrap_err()
                } else {
                    before_its_table(&bad, |cfg| crate::engine::muse_glimmer::direct::admit_load(cfg, false)).unwrap_err()
                };
                for (where_, err) in [("preflight", e_pre), ("prepare", e_prep), ("owner", e_own)] {
                    assert!(
                        err.contains("needs a drafter"),
                        "{name} lanes={lanes} draft_fp8={asked} ({where_}): {err}"
                    );
                }
                assert!(
                    !table.parent().unwrap().exists(),
                    "{name} lanes={lanes} draft_fp8={asked}: calibration must not start"
                );
            }
        }
    }

    // Gemma 4 refuses an orphan `--draft-beside` (valid assistant checkpoint in `cfg.draft_beside`
    // with `cfg.spec = None`) before calibration on both 1-lane and multi-lane BF16/FP8 loads.
    let g4_assist = root.path().join("g4-e4b-assistant");
    fs::create_dir_all(&g4_assist).unwrap();
    fs::write(
        g4_assist.join("config.json"),
        r#"{
          "model_type": "gemma4_assistant",
          "backbone_hidden_size": 2560,
          "use_ordered_embeddings": false,
          "text_config": {
            "hidden_size": 256,
            "intermediate_size": 2048,
            "num_attention_heads": 4,
            "vocab_size": 262144,
            "num_hidden_layers": 4,
            "num_kv_shared_layers": 4,
            "hidden_size_per_layer_input": 0,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "num_key_value_heads": 2,
            "head_dim": 256,
            "num_global_key_value_heads": 2,
            "global_head_dim": 512,
            "sliding_window": 1024,
            "hidden_activation": "gelu_pytorch_tanh",
            "final_logit_softcapping": null
          }
        }"#,
    )
    .unwrap();
    for lanes in [1u64, 2] {
        for precision in [WeightPrecision::Bf16, WeightPrecision::Fp8] {
            let mut orphan = EngineConfig::new(g4.clone(), root.path().join("kernels"));
            orphan.lanes = lanes;
            orphan.precision = precision;
            orphan.spec = None;
            orphan.draft_beside = Some(g4_assist.clone());
            let table = crate::engine::fp8_pack::act_path_of(&orphan);
            let e_pre = load.preflight(&orphan).unwrap_err();
            let e_prep = load.prepare(&orphan).err().unwrap();
            let e_own =
                before_its_table(&orphan, |cfg| crate::engine::gemma4::direct::admit_load(cfg, false)).unwrap_err();
            for (where_, err) in [("preflight", e_pre), ("prepare", e_prep), ("owner", e_own)] {
                assert!(
                    err.contains("--draft-beside"),
                    "gemma4 orphan draft_beside lanes={lanes} {precision:?} ({where_}): {err}"
                );
            }
            assert!(
                !table.parent().unwrap().exists(),
                "gemma4 orphan draft_beside lanes={lanes} {precision:?}: calibration must not start"
            );
        }
    }
}

#[test]
fn public_direct_preflight_rejects_ignored_nic_on_g4_check_and_q4_prefill_on_calibrator() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None)]);
    let root = TempDir::new("preflight-950");
    let h6 = root.write("coeff.h6", b"stub-h6");
    let nic = root.path().join("nic");
    fs::create_dir_all(&nic).unwrap();

    // 1. Gemma4Check rejects an ignored NIC directory before touching any weight view,
    // calibrating, or opening a card, while Gemma4Check without NIC and Gemma4 generation with NIC
    // stay valid.
    let g4 = root.path().join("g4");
    fs::create_dir_all(&g4).unwrap();
    fs::write(g4.join("config.json"), gemma4_e4b_json()).unwrap();
    let g4_cfg = EngineConfig::new(g4.clone(), root.path().join("kernels"));

    let patch = Arc::new(
        crate::weight_patch::Patch::parse(
            r#"{"format":"gaudium-patch-1","name":"scale-norm","weights":[{"tensor":"norm.weight","op":"scale","value":1.05}]}"#,
        )
        .unwrap(),
    );
    let mut g4_with_patch = g4_cfg.clone();
    g4_with_patch.weight_patch = Some(Arc::clone(&patch));
    let err = DirectLoad::with_h6(&h6)
        .with_gemma4_check(true)
        .with_nic(Some(nic.clone()))
        .preflight(&g4_with_patch)
        .unwrap_err();
    assert!(err.contains("staged NIC profile"), "{err}");

    let err_prep = DirectLoad::with_h6(&h6)
        .with_gemma4_check(true)
        .with_nic(Some(nic.clone()))
        .prepare(&g4_with_patch)
        .err()
        .unwrap();
    assert!(err_prep.contains("staged NIC profile"), "{err_prep}");

    assert!(DirectLoad::with_h6(&h6)
        .with_gemma4_check(true)
        .with_ensure_first_scales(false)
        .preflight(&g4_cfg)
        .is_ok());
    assert!(DirectLoad::with_h6(&h6)
        .with_nic(Some(nic.clone()))
        .with_ensure_first_scales(false)
        .preflight(&g4_cfg)
        .is_ok());

    // 2. Calibrator preflight rejects q4_save_prefill and q4_resume_prefill across Gemma 4,
    // Muse Glimmer, Qwen3, and Qwen4 before calibration or device open, while ordinary valid
    // calibration without them stays valid.
    for (name, json) in [
        ("g4-cal", gemma4_e4b_json()),
        ("mg-cal", muse_glimmer_json()),
        ("q3-cal", qwen3_dense_json(false)),
        ("q4-cal", qwen4_moe_json().into()),
    ] {
        let dir = root.path().join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), json).unwrap();
        let base_cfg = EngineConfig::new(dir, root.path().join("kernels"));

        assert!(
            DirectLoad::with_h6(&h6).preflight_calibrator(&base_cfg).is_ok(),
            "{name} ordinary calibrator preflight should pass"
        );

        let mut save = base_cfg.clone();
        save.q4_save_prefill = Some(root.path().join(format!("{name}-save")));
        let err = DirectLoad::with_h6(&h6)
            .preflight_calibrator(&save)
            .unwrap_err();
        assert!(err.contains("--q4-save-prefill"), "{name} save: {err}");

        let mut resume = base_cfg;
        resume.q4_resume_prefill = Some(root.path().join(format!("{name}-resume")));
        let err = DirectLoad::with_h6(&h6)
            .preflight_calibrator(&resume)
            .unwrap_err();
        assert!(err.contains("--q4-resume-prefill"), "{name} resume: {err}");
    }
}

#[test]
fn gemma4_check_rejects_wrong_prompt_count_before_prepare_on_unprepared_checkpoint() {
    let root = TempDir::new("preflight-951");
    let h6 = root.write("coeff.h6", b"stub-h6");
    let g4 = root.path().join("g4-unprepared");
    fs::create_dir_all(&g4).unwrap();
    fs::write(g4.join("config.json"), gemma4_e4b_json()).unwrap();

    // Unprepared checkpoint (missing H6 and unmaterialized weight patch): wrong prompt counts fail
    // via `check_prompt_count` before `prepare()` runs.
    let patch = Arc::new(
        crate::weight_patch::Patch::parse(
            r#"{"format":"gaudium-patch-1","name":"scale-norm","weights":[{"tensor":"norm.weight","op":"scale","value":1.05}]}"#,
        )
        .unwrap(),
    );
    let mut unprepared = EngineConfig::new(g4.clone(), root.path().join("kernels"));
    unprepared.weight_patch = Some(patch);
    let unprepared_load = DirectLoad::with_h6(root.path().join("missing.h6")).with_gemma4_check(true);
    for count in [0usize, 2] {
        let err = unprepared_load.check_prompt_count(count).unwrap_err();
        assert!(err.contains("--g4-direct-check runs one prompt"), "count={count}: {err}");
    }
    assert!(unprepared_load.check_prompt_count(1).is_ok());
    assert!(unprepared_load.prepare(&unprepared).is_err());

    // Valid one-prompt Gemma4Check path stays valid through preflight and prepare.
    let valid_cfg = EngineConfig::new(g4, root.path().join("kernels"));
    let valid_load = DirectLoad::with_h6(&h6)
        .with_gemma4_check(true)
        .with_ensure_first_scales(false);
    assert!(valid_load.check_prompt_count(1).is_ok());
    assert!(valid_load.prepare(&valid_cfg).is_ok());

    // Ordinary non-check loads accept any prompt count.
    let ordinary = DirectLoad::with_h6(&h6);
    assert!(ordinary.check_prompt_count(2).is_ok());
}

#[test]
fn qwen3vl_embed_gguf_preflights_plans_bytes_and_refuses_other_ggufs() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None)]);
    let root = TempDir::new("gguf-embed-8b");
    let h6 = root.write("coeff.h6", b"stub-h6");

    // Full 36-layer 8B Qwen3-VL-Embedding GGUF (sparse file: exact 8B geometry, ~2 MiB on disk).
    let gguf = root.path().join("Qwen3-VL-Embedding-8B-Q8_0.gguf");
    crate::gguf::qwen3::fixture::write_gguf(
        &gguf,
        &crate::gguf::qwen3::fixture::Qwen3GgufOpts::full_8b_embed(),
    );

    let mut cfg = EngineConfig::new(gguf.clone(), root.path().join("kernels"));
    cfg.max_ctx = 65_536;
    cfg.embed_batch = 1024;
    cfg.lanes = 1;

    // Omitting --precision on a quantised GGUF (Q8_0) is refused before opening the card (#1203).
    let err = DirectLoad::with_h6(&h6).preflight(&cfg).unwrap_err();
    assert!(
        err.contains("GGUF Q8_0") && err.contains("--precision bf16") && err.contains("--precision fp8"),
        "expected explicit precision refusal, got: {err}"
    );

    // Explicit --precision bf16 runs BF16 on the card and records GGUF Q8_0 on disk.
    cfg.precision = WeightPrecision::Bf16;
    let plan = DirectLoad::with_h6(&h6).preflight(&cfg).unwrap();
    assert_eq!(plan.engine(), DirectEngine::Qwen3Embed);
    assert_eq!(plan.spec().disk_format.as_deref(), Some("GGUF Q8_0"));
    assert!(!plan.spec().fp8_weights);
    let bf16_bytes = plan.serving_bytes().unwrap();
    let bf16_plans = crate::engine::qwen3::direct::serving_plans(plan.config(), false, None).unwrap();
    let bf16_max = bf16_plans.iter().map(|p| p.total_bytes()).max().unwrap();
    assert_eq!(bf16_bytes, bf16_max);
    // 8B BF16 embedding at 65,536 context fits well within a 96 GiB card (~28-30 GiB).
    assert!(bf16_bytes > (20u64 << 30) && bf16_bytes < (35u64 << 30), "bf16_bytes={bf16_bytes}");

    // Explicit --precision fp8 with an activation-scale table also passes and uses less HBM.
    let table = root.path().join("act_scales_lc.txt");
    let mut table_text = String::new();
    for l in 0..36 {
        for site in ["h", "core", "h2", "m"] {
            table_text.push_str(&format!("L{l}_{site} 1 16.0 1.0\n"));
        }
    }
    fs::write(&table, table_text).unwrap();
    let mut fp8_cfg = cfg.clone();
    fp8_cfg.precision = WeightPrecision::Fp8;
    fp8_cfg.fp8_act = Some(table);
    let fp8_plan = DirectLoad::with_h6(&h6).preflight(&fp8_cfg).unwrap();
    assert_eq!(fp8_plan.engine(), DirectEngine::Qwen3Embed);
    let fp8_bytes = fp8_plan.serving_bytes().unwrap();
    let fp8_plans = crate::engine::qwen3::direct::serving_plans(fp8_plan.config(), false, None).unwrap();
    assert_eq!(fp8_bytes, fp8_plans.iter().map(|p| p.total_bytes()).max().unwrap());
    assert!(fp8_bytes < bf16_bytes, "FP8 ({fp8_bytes}) should use less HBM than BF16 ({bf16_bytes})");

    // Memory-planned parallel slots (1, 3, 16, 100) all preflight and plan cleanly without a fixed cap (#1213).
    for lanes in [1u64, 3, 16, 100] {
        let mut par = cfg.clone();
        par.lanes = lanes;
        let p = DirectLoad::with_h6(&h6).preflight(&par).unwrap();
        assert_eq!(p.engine(), DirectEngine::Qwen3Embed, "lanes={lanes}");
        assert_eq!(p.serving_bytes().unwrap(), bf16_bytes, "lanes={lanes}");
    }

    // A BF16-stored GGUF needs no conversion and works with omitted --precision (#1203).
    let bf16_gguf = root.path().join("Qwen3-VL-Embedding-8B-BF16.gguf");
    crate::gguf::qwen3::fixture::write_gguf(
        &bf16_gguf,
        &crate::gguf::qwen3::fixture::Qwen3GgufOpts {
            bf16_weights: true,
            ..crate::gguf::qwen3::fixture::Qwen3GgufOpts::full_8b_embed()
        },
    );
    let auto_bf16 = EngineConfig::new(bf16_gguf, root.path().join("kernels"));
    let auto_plan = DirectLoad::with_h6(&h6).preflight(&auto_bf16).unwrap();
    assert_eq!(auto_plan.spec().disk_format.as_deref(), Some("GGUF BF16"));
    assert!(!auto_plan.spec().fp8_weights);

    // Plan cache key notices edits to a single GGUF file.
    let key1 = crate::engine::direct_plans::made_of(&cfg, &[]);
    let len = fs::metadata(&gguf).unwrap().len();
    fs::OpenOptions::new().write(true).open(&gguf).unwrap().set_len(len + 32).unwrap();
    let key2 = crate::engine::direct_plans::made_of(&cfg, &[]);
    assert_ne!(key1, key2, "single-file GGUF edit must invalidate plan key");

    // Non-embedding causal Qwen3 GGUF (including tied-head + add_eos_token=true) stays refused
    // with #783 unless the user explicitly asks for embeddings (#1212).
    let causal = root.path().join("qwen3-causal.gguf");
    crate::gguf::qwen3::fixture::write_gguf(
        &causal,
        &crate::gguf::qwen3::fixture::Qwen3GgufOpts {
            arch: "qwen3",
            is_embedding: false,
            tied_head: true,
            add_eos: Some(true),
            ..crate::gguf::qwen3::fixture::Qwen3GgufOpts::full_8b_embed()
        },
    );
    let err = DirectLoad::with_h6(&h6)
        .preflight(&EngineConfig::new(causal.clone(), root.path().join("kernels")))
        .unwrap_err();
    assert!(err.contains("#783"), "tied causal Qwen3 GGUF must stay refused: {err}");
    let mut explicit_emb = EngineConfig::new(causal, root.path().join("kernels"));
    explicit_emb.embed_mode = true;
    explicit_emb.precision = WeightPrecision::Bf16;
    assert_eq!(
        DirectLoad::with_h6(&h6).preflight(&explicit_emb).unwrap().engine(),
        DirectEngine::Qwen3Embed
    );

    // Missing tensor in embedding GGUF fails preflight before card open, naming the tensor.
    let broken = root.path().join("broken-embed.gguf");
    crate::gguf::qwen3::fixture::write_gguf(
        &broken,
        &crate::gguf::qwen3::fixture::Qwen3GgufOpts {
            omit_tensor: Some("blk.12.ffn_up.weight"),
            ..crate::gguf::qwen3::fixture::Qwen3GgufOpts::full_8b_embed()
        },
    );
    let err = DirectLoad::with_h6(&h6)
        .preflight(&EngineConfig::new(broken, root.path().join("kernels")))
        .unwrap_err();
    assert!(err.contains("blk.12.ffn_up.weight"), "{err}");
}
