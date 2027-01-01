//! Hardware-free integration tests for the shared standalone Direct loader (`engine::load_engine`
//! and `engine::DirectLoad`) matched against the CLI standalone modes.

#[path = "support/bin_path.rs"]
mod bin_path;

use gaudium::engine::direct_target::DirectTarget;
use gaudium::engine::option_support::DirectEngine;
use gaudium::engine::qwen3::spec::{SpecConfig, SpecMethod};
use gaudium::engine::{load_engine, DirectLoad, EngineConfig};
use gaudium::model_spec::ModelFamily;
use std::fs;
use std::path::{Path, PathBuf};
use gaudium_base::process::Command;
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

/// The control node of the card these tests plan for where a load asks for its size: the caller's if that one
/// answers, else the first that does. `None`: no card of this machine answers, or it has none. Only sizes are
/// read here, no card is opened.
// (a machine with several cards refuses a load that names none of them)
fn card_control() -> Option<&'static str> {
    static NODE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let find = || {
        let named = std::env::var("GAUDIUM_CARD_CONTROL").ok().map(PathBuf::from);
        let answers = |p: &PathBuf| gaudium::media::probe::probe_hw_media_at(p).is_some_and(|c| c.dram_size_bytes > 0);
        named.into_iter().chain(card_nodes()).find(answers).map(|p| p.to_str().unwrap().to_owned())
    };
    NODE.get_or_init(find).as_deref()
}

/// The control nodes of this machine's cards, in order.
fn card_nodes() -> Vec<PathBuf> {
    let is_node = |p: &PathBuf| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("accel_controlD"));
    let mut nodes: Vec<_> = fs::read_dir("/dev/accel").into_iter().flatten().flatten().map(|e| e.path()).filter(is_node).collect();
    nodes.sort();
    nodes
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
    let out = Command::new(bin_path::gaudium())
        .env_remove("GAUDIUM_H6")
        .env_remove("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT")
        .env_remove("GAUDIUM_QUEUE_CONFIG")
        .env_remove("GAUDI_CARD_OWNER")
        .env_remove("GAUDI_CARDLOCK_DIR")
        .env_remove("GAUDI_CARD_ACCEL_INDEX")
        .env_remove("GAUDIUM_CARDS")
        .env_remove("IG_PCI")
        .env_remove("SCAL_CFG_OVERRIDE_PATH")
        .env_remove("HABANA_SCAL_BIN_PATH")
        .env_remove("HABANA_SCAL_DEBUG_BIN_PATH")
        .env_remove("GAUDIUM_DIRECT_STOCK_CONFIG")
        .env_remove("GAUDIUM_DIRECT_ROUTED_PROFILE")
        .env_remove("GAUDIUM_DRAFT_FP8")
        .env_remove("GAUDIUM_DRAFT_HEAD_FP8")
        .env_remove("GAUDIUM_DRAFT_FP8_ACT")
        .env_remove("GAUDIUM_DRAFT_VOCAB")
        .env_remove("GAUDIUM_DRAFT_RING")
        .env_remove("GAUDIUM_MTP_GATE")
        .env_remove("GAUDIUM_GDN_VERIFY")
        .env_remove("GAUDIUM_GDN_FAST_ROWS")
        .env_remove("GAUDIUM_K0_PIPELINE")
        .env_remove("GAUDIUM_K0_HOLD")
        .env("HABANA_VISIBLE_DEVICES", "")
        .env("GAUDIUM_CARD_CONTROL", model_dir.join("missing-card-control"))
        .env("GAUDIUM_MODEL", model_dir)
        .env("GAUDIUM_KERNELS", model_dir.join("missing-kernels"))
        .envs(env.iter().copied())
        .args(args)
        .output()
        .unwrap();
    assert!(!out.status.success(), "{args:?}");
    String::from_utf8(out.stderr).unwrap()
}

/// This test program links the library and is not `gaudium`, so it is the client an embedder writes: its
/// workers come from the program it names. That one hands the contract to the real `gaudium` and writes
/// down everything else it is started for, which is how a test sees that nothing was.
#[cfg(target_os = "linux")]
struct Children {
    program: PathBuf,
    log: PathBuf,
}

#[cfg(target_os = "linux")]
impl Children {
    /// The program of this process's children, one for all of its tests: call it under `ENV_LOCK`.
    fn named() -> Self {
        use std::os::unix::fs::PermissionsExt;
        static PROGRAM: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
        let program = PROGRAM.get_or_init(|| {
            let dir = std::env::temp_dir().join(format!("gaudium-direct-entry-child-{}", std::process::id()));
            fs::create_dir_all(&dir).unwrap();
            let (path, log) = (dir.join("gaudium"), dir.join("started"));
            let real = bin_path::gaudium();
            fs::write(
                &path,
                format!(
                    "#!/bin/sh\n[ \"$1\" = --child-contract ] && exec '{}' \"$@\"\necho \"$@\" >> '{}'\nexit 7\n",
                    real.display(),
                    log.display(),
                ),
            )
            .unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
            gaudium::child_program::set(&path).unwrap();
            path
        });
        let log = program.with_file_name("started");
        let _ = fs::remove_file(&log);
        Self {
            program: program.clone(),
            log,
        }
    }

    /// Verifies that an admitted load with a nonexistent card control node failed closed at card
    /// HBM discovery (after passing admission) and spawned no calibration child.
    fn reached_card_gate(&self, what: &str, why: &str) {
        assert_eq!(self.started(), Vec::<String>::new(), "{what}: {why}");
        assert!(
            why.contains("HBM size") || why.contains("GAUDIUM_CARD_CONTROL"),
            "{what}: expected card HBM gate after admission, got: {why}"
        );
    }

    /// The command lines it was started with since [`Self::named`], the contract left out.
    fn started(&self) -> Vec<String> {
        fs::read_to_string(&self.log).unwrap_or_default().lines().map(str::to_owned).collect()
    }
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
    "max_position_embeddings": 262144,
    "rms_norm_eps": 1e-6,
    "full_attention_interval": 4,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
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
    "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]}
  }
}"#;

fn gemma4_config() -> String {
    let types: Vec<&str> = (0..42)
        .map(|l| if (l + 1) % 6 == 0 { "\"full_attention\"" } else { "\"sliding_attention\"" })
        .collect();
    format!(
        r#"{{
  "architectures": ["Gemma4ForConditionalGeneration"],
  "model_type": "gemma4",
  "tie_word_embeddings": true,
  "eos_token_id": [1, 106],
  "text_config": {{
    "model_type": "gemma4_text",
    "hidden_size": 2560,
    "intermediate_size": 10240,
    "vocab_size": 262144,
    "num_hidden_layers": 42,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "num_global_key_value_heads": null,
    "head_dim": 256,
    "global_head_dim": 512,
    "sliding_window": 512,
    "attention_k_eq_v": false,
    "hidden_size_per_layer_input": 256,
    "vocab_size_per_layer_input": 262144,
    "num_kv_shared_layers": 18,
    "use_double_wide_mlp": false,
    "final_logit_softcapping": 30.0,
    "rms_norm_eps": 1e-06,
    "max_position_embeddings": 131072,
    "layer_types": [{}],
    "rope_parameters": {{
      "sliding_attention": {{"rope_theta": 10000.0, "rope_type": "default"}},
      "full_attention": {{"rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 0.25}}
    }}
  }}
}}"#,
        types.join(", ")
    )
}

const INKLING2_CONFIG: &str = r#"{
  "architectures": ["Inkling2LoopForConditionalGeneration"],
  "model_type": "inkling2_loop",
  "eos_token_id": 200006,
  "text_config": {
    "model_type": "inkling2_loop_text",
    "hidden_size": 2304,
    "num_hidden_layers": 24,
    "vocab_size": 201024,
    "unpadded_vocab_size": 200058,
    "num_attention_heads": 24,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "d_rel": 16,
    "rel_extent": 1024,
    "log_scaling_n_floor": 8192,
    "log_scaling_alpha": 0.1,
    "rms_norm_eps": 1e-6,
    "qk_l2_clip_threshold": 22.627416997969522,
    "rel_l2_clip_threshold": 8.0,
    "final_logit_softcapping": 30.0,
    "local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
    "sconv_kernel_size": 4,
    "sliding_window_size": 1024,
    "n_layers_per_attn_res_block": 6,
    "n_routed_experts": 128,
    "num_experts_per_tok": 8,
    "intermediate_size": 1152,
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
    "route_scale": 8.0,
    "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64}
  }
}"#;

fn muse_config() -> String {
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

fn write_inkling2_headers(dir: &Path) {
    let experts: Vec<String> = (0..24)
        .flat_map(|l| {
            ["w13", "w2"].map(move |w| {
                format!(
                    r#""{}layers.{l}.mlp.experts.{w}_weight":{{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#,
                    gaudium::model_spec::INKLING2_PREFIX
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

fn write_nemochonk_index(dir: &Path, params: &str) {
    let entries: Vec<String> = gaudium::engine::nemochonk::spec::NemoChonkSpec::from_params_json(params)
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
    #[cfg(target_os = "linux")]
    let _children = Children::named();
    let _env = EnvGuard::set(&[
        ("GAUDIUM_H6", None),
        ("GAUDIUM_CARDS", None),
        ("IG_PCI", None),
        ("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None),
    ]);
    let s = Scratch::new("matched-owners");
    let g4_cfg = gemma4_config();
    let mg_cfg = muse_config();
    let cases = [
        ("q3", "config.json", QWEN3_CONFIG, "--q3-direct", DirectEngine::Qwen3),
        ("q4", "config.json", QWEN4_CONFIG, "--q4-direct", DirectEngine::Qwen4),
        ("g4", "config.json", g4_cfg.as_str(), "--g4-direct", DirectEngine::Gemma4),
        ("ik2", "config.json", INKLING2_CONFIG, "--ik2-direct", DirectEngine::Inkling2),
        ("mg", "config.json", mg_cfg.as_str(), "--mg-direct", DirectEngine::MuseGlimmer),
        ("nc", "params.json", NEMOCHONK_PARAMS, "--nemochonk-direct", DirectEngine::NemoChonk),
    ];
    let h6 = s.h6();
    for (name, file, content, flag, want_engine) in cases {
        let dir = s.checkpoint(name, file, content);
        if name == "ik2" {
            write_inkling2_headers(&dir);
        }
        if name == "nc" {
            write_nemochonk_index(&dir, content);
        }
        let mut cfg = EngineConfig::new(dir.clone(), s.0.join("missing-kernels"));

        // Public `load_engine` fails closed with the exact missing-H6 message naming the owner's flag.
        let lib_err = load_engine(&cfg).err().expect("load_engine needs H6");
        let cli_err = cli_stderr(&dir, &["--generate", "--prompt", "hi"], &[]);
        assert!(lib_err.contains("needs an H6 file") && lib_err.contains(flag), "{name}: {lib_err}");
        assert!(cli_err.contains("needs an H6 file") && cli_err.contains(flag), "{name}: {cli_err}");

        if name == "nc" {
            // NemoChonk requires --cards before admission; with cards named, its owner admits the load.
            let no_cards = DirectLoad::with_h6(&h6).preflight(&cfg).unwrap_err();
            assert!(no_cards.contains("NemoChonk requires --cards"), "{name}: {no_cards}");
            cfg.cards = Some("01:00.0,02:00.0,03:00.0,04:00.0".into());
        }
        let plan = DirectLoad::with_h6(&h6).preflight(&cfg).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(plan.engine(), want_engine, "{name}");
        assert_eq!(plan.target().flag, flag, "{name}");
        assert_eq!(plan.h6(), h6.as_path(), "{name}");
        assert!(plan.nic().is_none(), "{name}");
        assert_eq!(plan.config().model_dir, dir, "{name}");
        assert!(plan.spec().vocab > 0, "{name}");
        assert!(!plan.specializations().gemma4_check, "{name}");
        assert!(plan.ensures_first_scales(), "{name}");
    }
    // Calibrator plans stay immutable and cannot be prepared as live engines.
    let q3 = s.checkpoint("q3-cal-plan", "config.json", QWEN3_CONFIG);
    let q3_cfg = EngineConfig::new(q3, s.0.join("missing-kernels"));
    let cal_plan = DirectLoad::with_h6(&h6).preflight_calibrator(&q3_cfg).unwrap();
    assert!(!cal_plan.ensures_first_scales());
    assert!(cal_plan.config().fp8_calibrate);
    let prep_err = cal_plan.prepare().err().expect("calibration plan must refuse prepare");
    assert!(prep_err.contains("open_calibrator"), "{prep_err}");
}

#[test]
fn load_engine_matches_cli_on_embeddings_mtp_and_collectors() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let s = Scratch::new("matched-features");
    let h6 = s.h6();
    let _env = EnvGuard::set(&[
        ("GAUDIUM_H6", Some(h6.to_str().unwrap())),
        ("GAUDIUM_CARDS", None),
        ("IG_PCI", None),
        ("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None),
    ]);

    let q3 = s.checkpoint("q3", "config.json", QWEN3_CONFIG);
    let g4 = s.checkpoint("g4", "config.json", &gemma4_config());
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

/// Runs the test `client` of this program as a process of its own, with `env` over a clean Gaudium
/// environment, and returns what it printed.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn client(dir: &Path, h6: &Path, env: &[(&str, &Path)]) -> String {
    let mut client = Command::new(std::env::current_exe().unwrap());
    match card_control() {
        Some(node) => client.env("GAUDIUM_CARD_CONTROL", node),
        None => client.env_remove("GAUDIUM_CARD_CONTROL"),
    };
    let out = client
        .args(["--exact", "an_embedder", "--nocapture", "--test-threads=1"])
        .env_remove("GAUDI_CARD_ACCEL_INDEX")
        .env_remove("GAUDIUM_CARDS")
        .env_remove("IG_PCI")
        .env_remove("GAUDIUM_CHILD_PROGRAM")
        .env_remove("EMBEDDER_API_PROGRAM")
        .env_remove("EMBEDDER_MODE")
        .env_remove("EMBEDDER_RETRY_PROGRAM")
        .env_remove("EMBEDDER_EXTRA_PROGRAM")
        .env_remove("EMBEDDER_CARDS")
        .env_remove("GAUDIUM_CARD_LAUNCH")
        .env_remove("GAUDIUM_DIRECT_STOCK_CONFIG")
        .env_remove("GAUDIUM_DIRECT_ROUTED_PROFILE")
        .env_remove("GAUDIUM_FP8_ACT")
        .env_remove("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT")
        .env_remove("GAUDIUM_DRAFT_FP8")
        .env_remove("GAUDIUM_DRAFT_HEAD_FP8")
        .env_remove("GAUDIUM_DRAFT_FP8_ACT")
        .env_remove("GAUDIUM_DRAFT_VOCAB")
        .env_remove("GAUDIUM_DRAFT_RING")
        .env_remove("GAUDIUM_MTP_GATE")
        .env_remove("GAUDIUM_GDN_VERIFY")
        .env_remove("GAUDIUM_GDN_FAST_ROWS")
        .env_remove("GAUDIUM_K0_PIPELINE")
        .env_remove("GAUDIUM_K0_HOLD")
        .env("EMBEDDER_MODEL", dir)
        .env("GAUDIUM_H6", h6)
        .envs(env.iter().copied())
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{said}");
    said
}

/// The embedder of [`client`]: a program with a `main` of its own that loads a model through the
/// public loader. It writes down that it ran, so a client that starts itself is seen.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn an_embedder() {
    use std::io::Write;
    let Some(dir) = std::env::var_os("EMBEDDER_MODEL").map(PathBuf::from) else { return };
    let mut runs = fs::OpenOptions::new().create(true).append(true).open(dir.join("runs")).unwrap();
    writeln!(runs, "{}", std::process::id()).unwrap();
    let mut cfg = EngineConfig::new(dir.clone(), dir.join("missing-kernels"));
    cfg.lanes = 2;
    if let Some(cards) = std::env::var_os("EMBEDDER_CARDS") {
        cfg.cards = Some(cards.to_string_lossy().into_owned());
    }
    let h6 = PathBuf::from(std::env::var_os("GAUDIUM_H6").unwrap());
    let api_program = std::env::var_os("EMBEDDER_API_PROGRAM").map(PathBuf::from);
    match std::env::var("EMBEDDER_MODE").ok().as_deref() {
        Some("recover") => {
            let first = DirectLoad::with_h6(&h6)
                .with_child_program(api_program)
                .preflight(&cfg);
            let retry_prog = PathBuf::from(std::env::var_os("EMBEDDER_RETRY_PROGRAM").unwrap());
            let second = DirectLoad::with_h6(&h6)
                .with_child_program(Some(retry_prog))
                .preflight(&cfg);
            let extra_prog = PathBuf::from(std::env::var_os("EMBEDDER_EXTRA_PROGRAM").unwrap());
            let third = DirectLoad::with_h6(&h6)
                .with_child_program(Some(extra_prog))
                .preflight(&cfg);
            println!("FIRST={:?}", first.err());
            println!("SECOND={}", second.is_ok());
            println!("THIRD={:?}", third.err());
        }
        Some("open") => match DirectLoad::with_h6(&h6).with_child_program(api_program).open(&cfg) {
            Ok(_) => println!("OPENED"),
            Err(e) => println!("OPEN_ERR {e}"),
        },
        _ => match DirectLoad::with_h6(h6).with_child_program(api_program).preflight(&cfg) {
            Ok(_) => println!("ADMITTED"),
            Err(e) => println!("REFUSED {e}"),
        },
    }
}

/// A program that links the library never becomes its own worker: without a named program its load is
/// refused, one that names itself is found out by the question for the contract, a failed contract
/// check still allows recovery in the same process, and opening a generation worker starts it from
/// the named program (and through `GAUDIUM_CARD_LAUNCH` when an explicit card is selected).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn an_embedder_starts_its_workers_from_the_program_it_names() {
    use std::os::unix::fs::PermissionsExt;
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let s = Scratch::new("embedder");
    let h6 = s.h6();
    let dir = s.checkpoint("q3", "config.json", QWEN3_CONFIG);
    let runs = || {
        let n = fs::read_to_string(dir.join("runs")).unwrap_or_default().lines().count();
        let _ = fs::remove_file(dir.join("runs"));
        n
    };

    let said = client(&dir, &h6, &[]);
    assert!(said.contains("REFUSED") && said.contains("GAUDIUM_CHILD_PROGRAM"), "{said}");
    assert_eq!(runs(), 1);

    // Its own file does not answer: a test program knows no such flag.
    let own = std::env::current_exe().unwrap();
    let said = client(&dir, &h6, &[("GAUDIUM_CHILD_PROGRAM", &own)]);
    assert!(said.contains("REFUSED") && said.contains("is not the gaudium program of this build"), "{said}");
    assert_eq!(runs(), 1);

    // Nor does a client whose `main` takes any arguments and loads its model: it runs once more for the
    // question, where its load is refused, and starts nothing itself.
    let again = s.0.join("client");
    fs::write(&again, format!("#!/bin/sh\nexec '{}' --exact an_embedder --nocapture\n", own.display())).unwrap();
    fs::set_permissions(&again, fs::Permissions::from_mode(0o755)).unwrap();
    let said = client(&dir, &h6, &[("GAUDIUM_CHILD_PROGRAM", &again)]);
    assert!(said.contains("REFUSED") && said.contains("is not the gaudium program of this build"), "{said}");
    assert_eq!(runs(), 2);

    let gaudium = bin_path::gaudium();
    let said = client(&dir, &h6, &[("GAUDIUM_CHILD_PROGRAM", &gaudium)]);
    assert!(said.contains("ADMITTED"), "{said}");
    assert_eq!(runs(), 1);

    // Naming the `gaudium` program explicitly via `DirectLoad::with_child_program` also admits.
    let said = client(&dir, &h6, &[("EMBEDDER_API_PROGRAM", &gaudium)]);
    assert!(said.contains("ADMITTED"), "{said}");
    assert_eq!(runs(), 1);

    // Same-process recovery: a failed preflight with `/usr/bin/true` (or any non-contract binary)
    // does not poison the process; retrying with genuine `gaudium` succeeds, and replacing the
    // verified binary afterwards is refused.
    let bad = s.0.join("not-gaudium");
    fs::write(&bad, "#!/bin/sh\nexit 0\n").unwrap();
    fs::set_permissions(&bad, fs::Permissions::from_mode(0o755)).unwrap();
    let other = s.0.join("other-program");
    fs::write(&other, "#!/bin/sh\nexit 0\n").unwrap();
    fs::set_permissions(&other, fs::Permissions::from_mode(0o755)).unwrap();
    let said = client(
        &dir,
        &h6,
        &[
            ("EMBEDDER_MODE", Path::new("recover")),
            ("EMBEDDER_API_PROGRAM", &bad),
            ("EMBEDDER_RETRY_PROGRAM", &gaudium),
            ("EMBEDDER_EXTRA_PROGRAM", &other),
        ],
    );
    assert!(
        said.contains("FIRST=Some(") && said.contains("is not the gaudium program of this build"),
        "{said}"
    );
    assert!(said.contains("SECOND=true"), "{said}");
    assert!(said.contains("THIRD=Some(") && said.contains("cannot also start them"), "{said}");
    assert_eq!(runs(), 1);

    // Actual generation worker startup: opening a 2-lane Qwen3 BF16 load spawns `--q3-direct-batch-worker`
    // from the named child program and never re-execs the embedder itself.
    let worker_log = s.0.join("worker.log");
    let wrapper = s.0.join("worker-wrapper");
    fs::write(
        &wrapper,
        format!(
            "#!/bin/sh\n[ \"$1\" = --child-contract ] && exec '{}' \"$@\"\necho \"$@\" >> '{}'\nexit 7\n",
            gaudium.display(),
            worker_log.display(),
        ),
    )
    .unwrap();
    fs::set_permissions(&wrapper, fs::Permissions::from_mode(0o755)).unwrap();
    let said = client(
        &dir,
        &h6,
        &[
            ("EMBEDDER_MODE", Path::new("open")),
            ("EMBEDDER_API_PROGRAM", &wrapper),
        ],
    );
    assert!(said.contains("OPEN_ERR"), "{said}");
    assert_eq!(runs(), 1);
    let spawned: Vec<String> = fs::read_to_string(&worker_log)
        .unwrap_or_default()
        .lines()
        .map(str::to_owned)
        .collect();
    // (cards of which none tells its size refuse the load before its worker)
    if card_control().is_none() && !card_nodes().is_empty() {
        assert!(said.contains("HBM size") || said.contains("GAUDIUM_CARD_CONTROL"), "{said}");
        assert_eq!(spawned, Vec::<String>::new(), "{said}");
    } else {
        assert_eq!(spawned, vec!["--q3-direct-batch-worker"], "{said}");
    }

    // Explicit card preflight requires GAUDIUM_CARD_LAUNCH and admits when present.
    let said = client(
        &dir,
        &h6,
        &[
            ("EMBEDDER_API_PROGRAM", &gaudium),
            ("EMBEDDER_CARDS", Path::new("01:00.0")),
        ],
    );
    assert!(said.contains("REFUSED") && said.contains("GAUDIUM_CARD_LAUNCH"), "{said}");
    assert_eq!(runs(), 1);

    // When the host exposes accel sysfs entries (read-only discovery; zero `/dev/accel` opens),
    // exercise full `DirectLoad::open` worker startup on an explicitly selected card through
    // `GAUDIUM_CARD_LAUNCH`, verifying the launcher receives the PCI address, module id (if
    // reported), named child program, and `--q3-direct-batch-worker`.
    if let Ok(cards) = gaudium::engine::multi_card::pci::discover_accel_cards() {
        // the first card that tells its size, else the first of all: that one is refused before its launcher runs
        let answers = |info: &gaudium::engine::multi_card::pci::CardDeviceInfo| {
            info.probe_hw().is_some_and(|c| c.dram_size_bytes > 0)
        };
        let answering = cards.iter().find(|(_, info)| answers(info));
        if let Some((pci, info)) = answering.or_else(|| cards.iter().next()) {
            let launch_log = s.0.join("card-launch.log");
            let launcher = s.0.join("card-launcher");
            fs::write(
                &launcher,
                format!("#!/bin/sh\nprintf '%s\\n' \"$*\" >> '{}'\nexit 7\n", launch_log.display()),
            )
            .unwrap();
            fs::set_permissions(&launcher, fs::Permissions::from_mode(0o755)).unwrap();
            let template = match info.module_id {
                Some(_) => format!("{} {{pci}} {{module}} --", launcher.display()),
                None => format!("{} {{pci}} --", launcher.display()),
            };
            let pci_str = pci.canonical();
            let said = client(
                &dir,
                &h6,
                &[
                    ("EMBEDDER_MODE", Path::new("open")),
                    ("EMBEDDER_API_PROGRAM", &wrapper),
                    ("EMBEDDER_CARDS", Path::new(&pci_str)),
                    ("GAUDIUM_CARD_LAUNCH", Path::new(&template)),
                ],
            );
            assert!(said.contains("OPEN_ERR"), "{said}");
            assert_eq!(runs(), 1);
            let logged = fs::read_to_string(&launch_log).unwrap_or_default();
            if answering.is_none() {
                assert!(said.contains("HBM size unknown"), "{said}");
                assert_eq!(logged, "", "{said}");
                return;
            }
            let expected = match info.module_id {
                Some(m) => format!("{pci_str} {m} -- {} --q3-direct-batch-worker", wrapper.display()),
                None => format!("{pci_str} -- {} --q3-direct-batch-worker", wrapper.display()),
            };
            assert_eq!(logged.trim(), expected, "{said}");
        }
    }
}

const QWEN38_27B_CONFIG: &str = r#"{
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
}"#;

const QWEN38_27B_DFLASH2_CONFIG: &str = r#"{
  "architectures": ["DFlash2DraftModel"],
  "is_causal": false,
  "hidden_size": 5120,
  "intermediate_size": 17408,
  "vocab_size": 248320,
  "num_hidden_layers": 5,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "rms_norm_eps": 1e-06,
  "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
  "sliding_window": 2048,
  "use_sliding_window": true,
  "dflash_config": {
    "block_size": 8,
    "conv_group_size": 16,
    "conv_kernel_size": 2,
    "mask_token_id": 248070,
    "selector_rank": 256,
    "selector_top_k": 16,
    "target_layer_ids": [5, 19, 33, 47, 61]
  }
}"#;

/// Valid synthetic DFlash2 drafter checkpoint (`config.json` + sparse `model.safetensors`
/// headers for every required BF16 slab tensor without writing payload pages), optionally
/// omitting `omit` or corrupting `zero_bytes` to `data_offsets: [0, 0]`.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn write_dflash2_sparse(
    s: &Scratch,
    name: &str,
    config_json: &str,
    hidden: u64,
    inter: u64,
    vocab: u64,
    nl: usize,
    n_heads: u64,
    n_kv_heads: u64,
    taps: usize,
    omit: Option<&str>,
    zero_bytes: Option<&str>,
) -> PathBuf {
    use std::io::Write;
    let dir = s.checkpoint(name, "config.json", config_json);
    let q_dim = n_heads * 128;
    let kv_dim = n_kv_heads * 128;
    let kp = hidden / 16 * 4;
    let mut tensors: Vec<(String, Vec<u64>)> = vec![
        ("fc.weight".into(), vec![hidden, hidden * taps as u64]),
        ("hidden_norm.weight".into(), vec![hidden]),
        ("norm.weight".into(), vec![hidden]),
        ("candidate_selector.hidden_projection.weight".into(), vec![256, hidden]),
        ("candidate_selector.predecessor_codebook".into(), vec![vocab, 256]),
        ("candidate_selector.successor_codebook".into(), vec![vocab, 256]),
    ];
    for l in 0..nl {
        let lp = format!("layers.{l}.");
        tensors.extend([
            (format!("{lp}input_layernorm.weight"), vec![hidden]),
            (format!("{lp}post_attention_layernorm.weight"), vec![hidden]),
            (format!("{lp}self_attn.q_proj.weight"), vec![q_dim, hidden]),
            (format!("{lp}self_attn.k_proj.weight"), vec![kv_dim, hidden]),
            (format!("{lp}self_attn.v_proj.weight"), vec![kv_dim, hidden]),
            (format!("{lp}self_attn.o_proj.weight"), vec![hidden, q_dim]),
            (format!("{lp}mlp.gate_proj.weight"), vec![inter, hidden]),
            (format!("{lp}mlp.up_proj.weight"), vec![inter, hidden]),
            (format!("{lp}mlp.down_proj.weight"), vec![hidden, inter]),
            (format!("{lp}attention_conv.kernel_projection.weight"), vec![kp, hidden]),
            (format!("{lp}mlp_conv.kernel_projection.weight"), vec![kp, hidden]),
            (format!("{lp}self_attn.q_norm.weight"), vec![128]),
            (format!("{lp}self_attn.k_norm.weight"), vec![128]),
            (format!("{lp}attention_conv.base_kernel"), vec![2, 2, hidden]),
            (format!("{lp}mlp_conv.base_kernel"), vec![2, 2, hidden]),
        ]);
    }
    let mut at = 0u64;
    let rows: Vec<String> = tensors
        .into_iter()
        .filter(|(key, _)| omit != Some(key.as_str()))
        .map(|(key, shape)| {
            if zero_bytes == Some(key.as_str()) {
                format!(r#""{key}":{{"dtype":"BF16","shape":{shape:?},"data_offsets":[0,0]}}"#)
            } else {
                let from = at;
                at += 2 * shape.iter().product::<u64>();
                format!(r#""{key}":{{"dtype":"BF16","shape":{shape:?},"data_offsets":[{from},{at}]}}"#)
            }
        })
        .collect();
    let header = format!("{{{}}}", rows.join(","));
    let mut file = fs::File::create(dir.join("model.safetensors")).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    file.write_all(header.as_bytes()).unwrap();
    file.set_len(8 + header.len() as u64 + at).unwrap();
    dir
}

/// Valid synthetic Qwen4 DFlash2 drafter checkpoint (`config.json` + sparse `model.safetensors`
/// headers for every required BF16 slab tensor), optionally omitting `omit` or corrupting
/// `zero_bytes` to `data_offsets: [0, 0]`.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn write_qwen4_dflash2_with(
    s: &Scratch,
    name: &str,
    omit: Option<&str>,
    zero_bytes: Option<&str>,
) -> PathBuf {
    write_dflash2_sparse(
        s,
        name,
        r#"{"architectures": ["DFlash2DraftModel"], "is_causal": true, "hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 5, "intermediate_size": 6144, "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 128, "rms_norm_eps": 1e-06, "rope_theta": 10000000, "sliding_window": 2048, "use_sliding_window": true, "dflash_config": {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": 248077, "selector_rank": 256, "selector_top_k": 16, "target_layer_ids": [19, 23, 27, 31, 35]}}"#,
        2048,
        6144,
        248320,
        5,
        16,
        2,
        5,
        omit,
        zero_bytes,
    )
}

const QWEN38_27B_DSPINE_CONFIG: &str = r#"{
  "architectures": ["DFlashDraftModel"],
  "block_size": 16,
  "code_bridge_second_pass": {"first_exact": 4, "head_topk": 16, "mode": "serial_table"},
  "dflash_config": {
    "draft_block_causal": true,
    "mask_token_id": 248070,
    "selected_prefix_code_bridge": {"code_size": 1024, "eps": 1e-06, "kappa": 10.0, "rank": 512},
    "selected_prefix_decode_mode": "serial",
    "selected_prefix_feature_layers": [1, 2, 3, 4, 5],
    "selected_prefix_feature_write_mode": "independent",
    "selected_prefix_feature_writes": true,
    "selected_prefix_last_write_refine": {"head_topk": 16, "kind": "exact_sender", "version": 1, "weight": 1.0},
    "selected_prefix_terminal": false,
    "target_layer_ids": [1, 16, 31, 46, 61]
  },
  "head_dim": 128,
  "hidden_size": 5120,
  "intermediate_size": 17408,
  "num_attention_heads": 32,
  "num_hidden_layers": 5,
  "num_key_value_heads": 8,
  "rms_norm_eps": 1e-06,
  "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
  "sliding_window": 8192,
  "vocab_size": 248320
}"#;

/// Valid synthetic Qwen3.8-27B DSpine drafter checkpoint (`config.json` + sparse
/// `model.safetensors` headers without writing payload pages).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn write_qwen38_dspine_sparse(s: &Scratch, name: &str) -> PathBuf {
    use std::io::Write;
    let dir = s.checkpoint(name, "config.json", QWEN38_27B_DSPINE_CONFIG);
    let (hid, inter, vocab, cs, r, nl) = (5120u64, 17408u64, 248320u64, 1024u64, 512u64, 5u64);
    let b = "selected_prefix_bridge.";
    let mut tensors: Vec<(String, Vec<u64>)> = vec![
        ("fc.weight".into(), vec![hid, hid * 5]),
        ("hidden_norm.weight".into(), vec![hid]),
        ("norm.weight".into(), vec![hid]),
        (format!("{b}codebook"), vec![vocab, cs]),
        (format!("{b}gate.bias"), vec![r]),
        (format!("{b}gate.weight"), vec![r, cs]),
        (format!("{b}predecessor_gate.weight"), vec![r, cs]),
        (format!("{b}prev.weight"), vec![r, cs]),
        (format!("{b}read_weight"), vec![cs, hid]),
        (format!("{b}early_read_weights"), vec![nl - 1, cs, hid]),
        (format!("{b}feature_write_weights"), vec![nl, hid, r]),
    ];
    for l in 0..nl {
        let lp = format!("layers.{l}.");
        tensors.extend([
            (format!("{lp}input_layernorm.weight"), vec![hid]),
            (format!("{lp}post_attention_layernorm.weight"), vec![hid]),
            (format!("{lp}self_attn.q_proj.weight"), vec![4096, hid]),
            (format!("{lp}self_attn.k_proj.weight"), vec![1024, hid]),
            (format!("{lp}self_attn.v_proj.weight"), vec![1024, hid]),
            (format!("{lp}self_attn.o_proj.weight"), vec![hid, 4096]),
            (format!("{lp}mlp.gate_proj.weight"), vec![inter, hid]),
            (format!("{lp}mlp.up_proj.weight"), vec![inter, hid]),
            (format!("{lp}mlp.down_proj.weight"), vec![hid, inter]),
            (format!("{lp}self_attn.q_norm.weight"), vec![128]),
            (format!("{lp}self_attn.k_norm.weight"), vec![128]),
        ]);
    }
    let mut at = 0u64;
    let rows: Vec<String> = tensors
        .into_iter()
        .map(|(key, shape)| {
            let from = at;
            at += 2 * shape.iter().product::<u64>();
            format!(r#""{key}":{{"dtype":"BF16","shape":{shape:?},"data_offsets":[{from},{at}]}}"#)
        })
        .collect();
    let header = format!("{{{}}}", rows.join(","));
    let mut file = fs::File::create(dir.join("model.safetensors")).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    file.write_all(header.as_bytes()).unwrap();
    file.set_len(8 + header.len() as u64 + at).unwrap();
    dir
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn write_dspine_act_table(s: &Scratch, name: &str, nl: usize, include_head: bool) -> PathBuf {
    let mut text = String::new();
    for l in 0..nl {
        for site in ["xin", "core", "h2", "m"] {
            text.push_str(&format!("D{l}_{site} 2 30.0 1.0\n"));
        }
    }
    if include_head {
        text.push_str(&format!("D{nl}_xin 2 30.0 1.0\n"));
    }
    let path = s.0.join(name);
    fs::write(&path, text).unwrap();
    path
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn write_qwen38_target_act_table(s: &Scratch, name: &str) -> PathBuf {
    let mut text = String::new();
    for l in 0..64 {
        for site in ["h", "core", "h2", "m"] {
            text.push_str(&format!("L{l}_{site} 2 30.0 1.0\n"));
        }
    }
    let path = s.0.join(name);
    fs::write(&path, text).unwrap();
    path
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn write_qwen4_dflash2(s: &Scratch, name: &str) -> PathBuf {
    write_qwen4_dflash2_with(s, name, None, None)
}

/// A load that has its activation scales measured first starts exactly one calibration, from the named
/// program, on the card it names. A load its owner refuses starts nothing at all.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn a_refused_load_starts_no_calibration_and_an_admitted_one_starts_one() {
    use gaudium::engine::fp8_graph::WeightPrecision;
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let s = Scratch::new("calibration");
    let missing_ctrl = s.0.join("missing-card-control");
    let _env = EnvGuard::set(&[
        ("GAUDIUM_FP8_ACT", None),
        ("GAUDIUM_CARDS", None),
        ("IG_PCI", None),
        ("GAUDIUM_CARD_CONTROL", Some(missing_ctrl.to_str().unwrap())),
        ("GAUDI_CARD_ACCEL_INDEX", None),
        ("GAUDI_CARD_OWNER", None),
        ("GAUDI_CARDLOCK_DIR", None),
        ("HABANA_VISIBLE_DEVICES", Some("")),
        ("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None),
        ("SCAL_CFG_OVERRIDE_PATH", None),
        ("HABANA_SCAL_BIN_PATH", None),
        ("HABANA_SCAL_DEBUG_BIN_PATH", None),
        ("GAUDIUM_DIRECT_STOCK_CONFIG", None),
        ("GAUDIUM_DIRECT_ROUTED_PROFILE", None),
    ]);
    let children = Children::named();
    let h6 = s.h6();
    for (name, config, precision) in [
        ("q3", QWEN3_CONFIG, WeightPrecision::Fp8),
        ("q4", QWEN4_CONFIG, WeightPrecision::Fp8All),
    ] {
        let dir = s.checkpoint(name, "config.json", config);
        let mut cfg = EngineConfig::new(dir.clone(), s.0.join("missing-kernels"));
        cfg.precision = precision;
        let refused: [(&str, Box<dyn Fn(&mut EngineConfig)>); 5] = [
            ("65 lanes", Box::new(|c| c.lanes = 65)),
            ("context", Box::new(|c| c.max_ctx = 5000)),
            ("context of two lanes", Box::new(|c| (c.lanes, c.max_ctx) = (2, 5000))),
            ("readout", Box::new(|c| c.lm_head = gaudium::engine::lm_head::LmHeadPrecision::Fp8)),
            ("two cards", Box::new(|c| c.cards = Some("01:00.0,02:00.0".into()))),
        ];
        for (what, change) in refused {
            let mut bad = cfg.clone();
            change(&mut bad);
            assert!(DirectLoad::with_h6(&h6).open(&bad).is_err(), "{name}, {what}");
            assert_eq!(children.started(), Vec::<String>::new(), "{name}, {what}");
        }
        if name == "q4" {
            let diag = DirectLoad::with_h6(&h6)
                .with_qwen4_options(Some(gaudium::engine::qwen4::direct::Options::default()))
                .open(&cfg);
            assert!(diag.is_err(), "q4 diagnostic FP8 must fail closed");
            assert_eq!(children.started(), Vec::<String>::new(), "q4 diagnostic FP8");

            // Nonexistent directory, empty header, missing required tensor, and zero-byte mapped
            // tensor (`data_offsets: [0, 0]`) must all be refused before calibration on 1-lane
            // and 2-lane loads.
            let missing_tensor_dir = write_qwen4_dflash2_with(
                &s,
                "q4-dflash2-missing-qproj",
                Some("layers.0.self_attn.q_proj.weight"),
                None,
            );
            let zero_byte_dir = write_qwen4_dflash2_with(
                &s,
                "q4-dflash2-zero-qproj",
                None,
                Some("layers.0.self_attn.q_proj.weight"),
            );
            let empty_header_dir = s.checkpoint(
                "q4-dflash2-empty-header",
                "config.json",
                &fs::read_to_string(missing_tensor_dir.join("config.json")).unwrap(),
            );
            fs::write(
                empty_header_dir.join("model.safetensors"),
                [2, 0, 0, 0, 0, 0, 0, 0, b'{', b'}'],
            )
            .unwrap();
            for lanes in [1u64, 2] {
                for (label, bad_dir, needles) in [
                    ("missing dir", s.0.join("missing-dflash2"), &["config.json"][..]),
                    ("empty header", empty_header_dir.clone(), &["drafter tensor"][..]),
                    (
                        "missing required tensor",
                        missing_tensor_dir.clone(),
                        &["layers.0.self_attn.q_proj.weight"][..],
                    ),
                    (
                        "zero-byte mapped tensor",
                        zero_byte_dir.clone(),
                        &["layers.0.self_attn.q_proj.weight", "0 mapped bytes", "8388608"][..],
                    ),
                ] {
                    let mut bad_draft = cfg.clone();
                    bad_draft.lanes = lanes;
                    bad_draft.spec = Some(SpecConfig {
                        method: SpecMethod::DFlash2 { draft_model: bad_dir },
                        draft_k: vec![],
                    });
                    let err = DirectLoad::with_h6(&h6)
                        .prepare(&bad_draft)
                        .err()
                        .unwrap_or_else(|| panic!("q4 lanes={lanes} {label} must fail prepare"));
                    for needle in needles {
                        assert!(err.contains(needle), "q4 lanes={lanes} {label} missing {needle:?}: {err}");
                    }
                    assert_eq!(
                        children.started(),
                        Vec::<String>::new(),
                        "q4 lanes={lanes} {label} must start no calibration"
                    );
                }
            }
        }
        DirectLoad::with_h6(&h6)
            .preflight(&cfg)
            .unwrap_or_else(|e| panic!("{name}: admitted load must pass preflight: {e}"));
        let e = DirectLoad::with_h6(&h6).open(&cfg).err().expect("missing card control stops before open");
        children.reached_card_gate(name, &e);
    }

    // Qwen3.8-27B FP8 with no activation table must validate its DFlash2 drafter checkpoint
    // (shard open, required tensors, and checked byte counts) before starting `--fp8-calibrate`.
    let q38_dir = s.checkpoint("q38-27b", "config.json", QWEN38_27B_CONFIG);
    let q38_df_no_weights = s.checkpoint("q38-df-no-weights", "config.json", QWEN38_27B_DFLASH2_CONFIG);
    let q38_df_empty = s.checkpoint("q38-df-empty", "config.json", QWEN38_27B_DFLASH2_CONFIG);
    fs::write(
        q38_df_empty.join("model.safetensors"),
        [2, 0, 0, 0, 0, 0, 0, 0, b'{', b'}'],
    )
    .unwrap();
    let q38_df_zero = write_dflash2_sparse(
        &s,
        "q38-df-zero",
        QWEN38_27B_DFLASH2_CONFIG,
        5120,
        17408,
        248320,
        5,
        32,
        8,
        5,
        None,
        Some("layers.0.self_attn.q_proj.weight"),
    );
    let q38_df_valid = write_dflash2_sparse(
        &s,
        "q38-df-valid",
        QWEN38_27B_DFLASH2_CONFIG,
        5120,
        17408,
        248320,
        5,
        32,
        8,
        5,
        None,
        None,
    );
    for lanes in [1u64, 2] {
        for (label, bad_dir, needles) in [
            ("no weights", &q38_df_no_weights, &["open drafter safetensors"][..]),
            ("empty header", &q38_df_empty, &["drafter tensor", "fc.weight"][..]),
            (
                "zero-byte mapped tensor",
                &q38_df_zero,
                &["layers.0.self_attn.q_proj.weight", "0 mapped bytes", "41943040"][..],
            ),
        ] {
            let mut bad = EngineConfig::new(q38_dir.clone(), s.0.join("missing-kernels"));
            bad.lanes = lanes;
            bad.precision = WeightPrecision::Fp8;
            bad.spec = Some(SpecConfig {
                method: SpecMethod::DFlash2 { draft_model: bad_dir.clone() },
                draft_k: vec![],
            });
            let err = DirectLoad::with_h6(&h6)
                .prepare(&bad)
                .err()
                .unwrap_or_else(|| panic!("q38 lanes={lanes} {label} must fail prepare"));
            for needle in needles {
                assert!(err.contains(needle), "q38 lanes={lanes} {label} missing {needle:?}: {err}");
            }
            assert_eq!(
                children.started(),
                Vec::<String>::new(),
                "q38 lanes={lanes} {label} must start no calibration"
            );
        }
    }
    let mut valid_q38 = EngineConfig::new(q38_dir.clone(), s.0.join("missing-kernels"));
    valid_q38.precision = WeightPrecision::Fp8;
    valid_q38.spec = Some(SpecConfig {
        method: SpecMethod::DFlash2 { draft_model: q38_df_valid },
        draft_k: vec![],
    });
    DirectLoad::with_h6(&h6)
        .preflight(&valid_q38)
        .unwrap_or_else(|e| panic!("q38 valid must pass preflight: {e}"));
    let e = DirectLoad::with_h6(&h6)
        .open(&valid_q38)
        .err()
        .expect("missing card control stops before open");
    children.reached_card_gate("q38 valid", &e);

    // Qwen3.8-27B FP8 DSpine must refuse `--draft-fp8-calibrate`, missing `--draft-fp8-act`, and
    // incomplete `--draft-fp8-act` before starting target calibration, while a valid table passes
    // admission and starts exactly one `--fp8-calibrate --q3-direct` child.
    let q38_ds = write_qwen38_dspine_sparse(&s, "q38-ds-valid");
    let ds_missing_act = s.0.join("missing-dspine-act.txt");
    let ds_no_head_act = write_dspine_act_table(&s, "ds-no-head.txt", 5, false);
    let ds_valid_act = write_dspine_act_table(&s, "ds-valid.txt", 5, true);
    let ds_cal_out = s.0.join("ds-cal-out.txt");
    for lanes in [1u64, 2] {
        for (label, mutate, needles) in [
            (
                "--draft-fp8-calibrate",
                Box::new(|c: &mut EngineConfig| c.step.draft_fp8_calibrate = Some(ds_cal_out.clone()))
                    as Box<dyn Fn(&mut EngineConfig)>,
                &["--draft-fp8-calibrate"][..],
            ),
            (
                "missing --draft-fp8-act",
                Box::new(|c: &mut EngineConfig| c.step.draft_fp8_act = Some(ds_missing_act.clone())),
                &["dspine FP8 table", "missing-dspine-act.txt"][..],
            ),
            (
                "incomplete --draft-fp8-act (no D5_xin)",
                Box::new(|c: &mut EngineConfig| c.step.draft_fp8_act = Some(ds_no_head_act.clone())),
                &["dspine FP8 table", "D5_xin"][..],
            ),
            (
                "steering flags --draft-block/--draft-gate/--draft-lookup",
                Box::new(|c: &mut EngineConfig| {
                    c.step.draft_block = Some(8);
                    c.step.draft_gate = Some(0.5);
                    c.step.draft_lookup = Some(4);
                }),
                &["--draft-block"][..],
            ),
            (
                "steering flag --draft-gate",
                Box::new(|c: &mut EngineConfig| c.step.draft_gate = Some(0.5)),
                &["--draft-gate"][..],
            ),
            (
                "steering flag --draft-lookup",
                Box::new(|c: &mut EngineConfig| c.step.draft_lookup = Some(4)),
                &["--draft-lookup"][..],
            ),
            (
                "steering flag --draft-full-rows",
                Box::new(|c: &mut EngineConfig| c.step.draft_full_rows = Some(8)),
                &["--draft-full-rows"][..],
            ),
            (
                "steering flag --draft-share-scratch",
                Box::new(|c: &mut EngineConfig| c.step.draft_share_scratch = Some(true)),
                &["--draft-share-scratch"][..],
            ),
            (
                "step flag --gdn-verify",
                Box::new(|c: &mut EngineConfig| {
                    c.step.gdn_verify = gaudium::engine::step_opts::GdnVerify::Mme;
                    c.step.gdn_verify_asked = true;
                }),
                &["--gdn-verify"][..],
            ),
        ] {
            let mut bad = EngineConfig::new(q38_dir.clone(), s.0.join("missing-kernels"));
            bad.lanes = lanes;
            bad.precision = WeightPrecision::Fp8;
            bad.spec = Some(SpecConfig {
                method: SpecMethod::DSpine { draft_model: q38_ds.clone() },
                draft_k: vec![],
            });
            bad.step.draft_fp8 = Some(true);
            mutate(&mut bad);
            let err = DirectLoad::with_h6(&h6)
                .prepare(&bad)
                .err()
                .unwrap_or_else(|| panic!("q38 dspine lanes={lanes} {label} must fail prepare"));
            for needle in needles {
                assert!(err.contains(needle), "q38 dspine lanes={lanes} {label} missing {needle:?}: {err}");
            }
            assert_eq!(
                children.started(),
                Vec::<String>::new(),
                "q38 dspine lanes={lanes} {label} must start no calibration"
            );
        }
    }
    let mut valid_q38_ds = EngineConfig::new(q38_dir.clone(), s.0.join("missing-kernels"));
    valid_q38_ds.precision = WeightPrecision::Fp8;
    valid_q38_ds.spec = Some(SpecConfig {
        method: SpecMethod::DSpine { draft_model: q38_ds },
        draft_k: vec![],
    });
    valid_q38_ds.step.draft_fp8 = Some(true);
    valid_q38_ds.step.draft_fp8_act = Some(ds_valid_act);
    DirectLoad::with_h6(&h6)
        .preflight(&valid_q38_ds)
        .unwrap_or_else(|e| panic!("q38 dspine valid must pass preflight: {e}"));
    let e = DirectLoad::with_h6(&h6)
        .open(&valid_q38_ds)
        .err()
        .expect("missing card control stops before open");
    children.reached_card_gate("q38 dspine valid", &e);

    // Gemma 4 and Muse Glimmer K=0 FP8 loads with unused `draft_fp8 = Some(...)`, multi-lane
    // Qwen4 FP8All with `--profile-steps`, and default 1-lane Qwen3 with `gdn_verify = Mme`
    // (without `gdn_verify_asked`) must all fail prepare with zero calibration launches.
    let g4_dir = s.checkpoint("g4-k0", "config.json", &gemma4_config());
    let mg_dir = s.checkpoint("mg-k0", "config.json", &muse_config());
    for (name, dir) in [("gemma4", &g4_dir), ("muse_glimmer", &mg_dir)] {
        for lanes in [1u64, 2] {
            for asked in [true, false] {
                let mut bad = EngineConfig::new(dir.clone(), s.0.join("missing-kernels"));
                bad.lanes = lanes;
                bad.precision = WeightPrecision::Fp8;
                bad.step.draft_fp8 = Some(asked);
                let err = DirectLoad::with_h6(&h6)
                    .prepare(&bad)
                    .err()
                    .unwrap_or_else(|| panic!("{name} K=0 lanes={lanes} draft_fp8={asked} must fail"));
                assert!(err.contains("needs a drafter"), "{name} lanes={lanes} {asked}: {err}");
                assert_eq!(
                    children.started(),
                    Vec::<String>::new(),
                    "{name} K=0 lanes={lanes} draft_fp8={asked} must start no calibration"
                );
            }
        }
    }
    {
        let q4_dir = s.checkpoint("q4-prof", "config.json", QWEN4_CONFIG);
        let mut q4_batch_prof = EngineConfig::new(q4_dir, s.0.join("missing-kernels"));
        q4_batch_prof.lanes = 2;
        q4_batch_prof.precision = WeightPrecision::Fp8All;
        q4_batch_prof.step.profile =
            vec![gaudium::profiler::ProfileWindow::parse("1-2").unwrap()];
        let err = DirectLoad::with_h6(&h6)
            .prepare(&q4_batch_prof)
            .err()
            .expect("q4 batch profile must fail prepare");
        assert!(err.contains("--profile-steps"), "q4 batch profile: {err}");
        assert_eq!(children.started(), Vec::<String>::new(), "q4 batch profile must start no calibration");

        let mut q3_gdn = EngineConfig::new(q38_dir.clone(), s.0.join("missing-kernels"));
        q3_gdn.precision = WeightPrecision::Fp8;
        q3_gdn.step.gdn_verify = gaudium::engine::step_opts::GdnVerify::Mme;
        assert!(!q3_gdn.step.gdn_verify_asked);
        let err = DirectLoad::with_h6(&h6)
            .prepare(&q3_gdn)
            .err()
            .expect("q3 gdn_verify=Mme without asked must fail prepare");
        assert!(err.contains("--gdn-verify"), "q3 gdn_verify=Mme: {err}");
        assert_eq!(children.started(), Vec::<String>::new(), "q3 gdn_verify=Mme must start no calibration");

        // Gemma 4 with an orphan `--draft-beside` (valid assistant checkpoint, `cfg.spec = None`)
        // must fail prepare with zero calibration spawns on 1-lane and 2-lane FP8 loads.
        let g4_assist = s.checkpoint(
            "g4-k0-assistant",
            "config.json",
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
        );
        for lanes in [1u64, 2] {
            let mut orphan = EngineConfig::new(g4_dir.clone(), s.0.join("missing-kernels"));
            orphan.lanes = lanes;
            orphan.precision = WeightPrecision::Fp8;
            orphan.spec = None;
            orphan.draft_beside = Some(g4_assist.clone());
            let err = DirectLoad::with_h6(&h6)
                .prepare(&orphan)
                .err()
                .unwrap_or_else(|| panic!("gemma4 orphan draft_beside lanes={lanes} must fail prepare"));
            assert!(err.contains("--draft-beside"), "gemma4 orphan lanes={lanes}: {err}");
            assert_eq!(
                children.started(),
                Vec::<String>::new(),
                "gemma4 orphan draft_beside lanes={lanes} must start no calibration"
            );
        }
    }
}

/// Parent drafter environment variables (e.g. `GAUDIUM_DRAFT_FP8=0` with a BF16 Qwen4 DFlash2
/// drafter) must be stripped from the spawned `--fp8-calibrate` child so the target-only
/// calibration child does not reject itself with `a drafter precision needs a drafter`.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn first_load_calibration_child_does_not_inherit_parent_drafter_env() {
    use gaudium::engine::fp8_graph::WeightPrecision;
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let s = Scratch::new("calib-env");
    let missing_ctrl = s.0.join("missing-card-control");
    let _env = EnvGuard::set(&[
        ("GAUDIUM_FP8_ACT", None),
        ("GAUDIUM_CARDS", None),
        ("IG_PCI", None),
        ("GAUDIUM_CARD_CONTROL", Some(missing_ctrl.to_str().unwrap())),
        ("GAUDI_CARD_ACCEL_INDEX", None),
        ("GAUDI_CARD_OWNER", None),
        ("GAUDI_CARDLOCK_DIR", None),
        ("HABANA_VISIBLE_DEVICES", Some("")),
        ("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None),
        ("SCAL_CFG_OVERRIDE_PATH", None),
        ("HABANA_SCAL_BIN_PATH", None),
        ("HABANA_SCAL_DEBUG_BIN_PATH", None),
        ("GAUDIUM_DIRECT_STOCK_CONFIG", None),
        ("GAUDIUM_DIRECT_ROUTED_PROFILE", None),
        ("GAUDIUM_DRAFT_FP8", Some("0")),
        ("GAUDIUM_DRAFT_HEAD_FP8", Some("bf16")),
    ]);
    let children = Children::named();
    let h6 = s.h6();
    let q4 = s.checkpoint("q4", "config.json", QWEN4_CONFIG);
    write_tiny_tokenizer(&q4);
    let q4_draft = write_qwen4_dflash2(&s, "q4-dflash2");

    for lanes in [1u64, 2] {
        let mut cfg = EngineConfig::new(q4.clone(), s.0.join("missing-kernels"));
        assert_eq!(cfg.step.draft_fp8, Some(false));
        assert_eq!(cfg.step.draft_head, Some(gaudium::engine::step_opts::DraftHead::Bf16));
        cfg.lanes = lanes;
        cfg.precision = WeightPrecision::Fp8All;
        cfg.spec = Some(SpecConfig {
            method: SpecMethod::DFlash2 { draft_model: q4_draft.clone() },
            draft_k: vec![],
        });
        DirectLoad::with_h6(&h6)
            .preflight(&cfg)
            .unwrap_or_else(|e| panic!("lanes={lanes}: admitted load must pass preflight: {e}"));
        let e = DirectLoad::with_h6(&h6)
            .open(&cfg)
            .err()
            .expect("missing card control stops before open");
        assert!(
            !e.contains("a drafter precision needs a drafter"),
            "lanes={lanes}: failed with drafter precision error: {e}"
        );
        children.reached_card_gate(&format!("lanes={lanes}"), &e);
    }

    // Even direct CLI `--fp8-calibrate` with ambient `GAUDIUM_DRAFT_FP8=0` must not fail with
    // `a drafter precision needs a drafter`.
    let out_path = s.0.join("out-act.txt");
    let cli_err = cli_stderr(
        &q4,
        &[
            "--fp8-calibrate",
            "--q4-direct",
            h6.to_str().unwrap(),
            "--out",
            out_path.to_str().unwrap(),
        ],
        &[
            ("HABANA_VISIBLE_DEVICES", ""),
            ("GAUDIUM_DRAFT_FP8", "0"),
            ("GAUDIUM_DRAFT_HEAD_FP8", "bf16"),
            ("GAUDIUM_DRAFT_FP8_ACT", "/tmp/unused-draft-act.txt"),
            ("GAUDIUM_DRAFT_VOCAB", "8192"),
            ("GAUDIUM_DRAFT_RING", "1"),
            ("GAUDIUM_MTP_GATE", "1"),
        ],
    );
    assert!(
        !cli_err.contains("a drafter precision needs a drafter"),
        "direct --fp8-calibrate failed on ambient drafter env: {cli_err}"
    );
}

/// Minimal valid ByteLevel BPE `tokenizer.json` for CLI `--generate` tests.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn write_tiny_tokenizer(dir: &Path) {
    let mut vocab = Vec::with_capacity(256);
    let mut extra = 256u32;
    for b in 0u32..=255 {
        let keep = matches!(b, 33..=126 | 161..=172 | 174..=255);
        let cp = if keep { b } else { let n = extra; extra += 1; n };
        let s = char::from_u32(cp).unwrap().to_string();
        vocab.push(format!("{}: {b}", gaudium::json::quote_json(&s)));
    }
    fs::write(
        dir.join("tokenizer.json"),
        format!(
            r#"{{"model":{{"type":"BPE","vocab":{{{}}},"merges":[]}},"added_tokens":[]}}"#,
            vocab.join(",")
        ),
    )
    .unwrap();
}

/// Explicit drafter settings never silently disappear in CLI or standalone Rust loads:
/// Qwen4 refuses `--draft-fp8 on` (1-lane & multi-lane) and CLI `--spec mtp` refuses `--draft-model`.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn explicit_drafter_settings_are_not_silently_dropped() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[
        ("GAUDIUM_FP8_ACT", None),
        ("GAUDIUM_CARDS", None),
        ("IG_PCI", None),
        ("GAUDIUM_CARD_CONTROL", card_control()),
        ("GAUDI_CARD_ACCEL_INDEX", None),
        ("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None),
    ]);
    let _children = Children::named();
    let s = Scratch::new("drafter-settings");
    let h6 = s.h6();
    let q4 = s.checkpoint("q4", "config.json", QWEN4_CONFIG);
    write_tiny_tokenizer(&q4);
    let q4_draft = write_qwen4_dflash2(&s, "q4-dflash2");

    // CLI Qwen4 `--spec dflash2 --draft-fp8 on` (and `GAUDIUM_DRAFT_FP8=1`) are refused instead
    // of silently running a BF16 drafter.
    let cli_q4 = cli_stderr(
        &q4,
        &[
            "--generate",
            "--precision",
            "bf16",
            "--spec",
            "dflash2",
            "--draft-model",
            q4_draft.to_str().unwrap(),
            "--draft-fp8",
            "on",
            "--prompt-ids",
            "0,1",
            "--h6",
            h6.to_str().unwrap(),
        ],
        &[],
    );
    assert!(cli_q4.contains("--draft-fp8"), "{cli_q4}");

    let cli_q4_env = cli_stderr(
        &q4,
        &[
            "--generate",
            "--precision",
            "bf16",
            "--spec",
            "dflash2",
            "--draft-model",
            q4_draft.to_str().unwrap(),
            "--prompt-ids",
            "0,1",
            "--h6",
            h6.to_str().unwrap(),
        ],
        &[("GAUDIUM_DRAFT_FP8", "1")],
    );
    assert!(cli_q4_env.contains("BF16 only"), "{cli_q4_env}");

    // Standalone Rust Qwen4 (1-lane and 2-lane) refuses `cfg.step.draft_fp8 = Some(true)`.
    for lanes in [1u64, 2] {
        let mut cfg = EngineConfig::new(q4.clone(), s.0.join("missing-kernels"));
        cfg.lanes = lanes;
        cfg.spec = Some(SpecConfig {
            method: SpecMethod::DFlash2 { draft_model: q4_draft.clone() },
            draft_k: vec![],
        });
        cfg.step.draft_fp8 = Some(true);
        let err = DirectLoad::with_h6(&h6).preflight(&cfg).unwrap_err();
        assert!(err.contains("BF16 only"), "lanes={lanes}: {err}");
    }

    // CLI `--spec mtp --draft-model /missing` is refused before reaching NemoChonk.
    let nc = s.checkpoint("nc", "params.json", NEMOCHONK_PARAMS);
    write_nemochonk_index(&nc, NEMOCHONK_PARAMS);
    write_tiny_tokenizer(&nc);
    let cards = "01:00.0,02:00.0,03:00.0,04:00.0";
    let cli_mtp = cli_stderr(
        &nc,
        &[
            "--generate",
            "--cards",
            cards,
            "--spec",
            "mtp",
            "--draft-model",
            "/missing",
            "--prompt-ids",
            "0,1",
            "--h6",
            h6.to_str().unwrap(),
        ],
        &[],
    );
    assert!(cli_mtp.contains("--spec mtp") && cli_mtp.contains("--draft-model"), "{cli_mtp}");

    // NemoChonk CLI and Rust preflight both refuse the MTP drafter flags they do not take, by the
    // flag's name, instead of silently dropping them.
    let act_path = s.0.join("nc-draft-act.txt");
    let cal_path = s.0.join("nc-draft-cal.txt");
    for (flag, extra_args) in [
        // (both are taken by name since #1203: this checkpoint has no drafter for them)
        ("no MTP block", vec!["--draft-fp8", "on"]),
        ("no MTP block", vec!["--draft-head", "fp8"]),
        ("--draft-fp8-act", vec!["--draft-fp8-act", act_path.to_str().unwrap()]),
        ("--draft-fp8-calibrate", vec!["--draft-fp8-calibrate", cal_path.to_str().unwrap()]),
    ] {
        let mut args = vec![
            "--generate",
            "--cards",
            cards,
            "--spec",
            "mtp",
            "--prompt-ids",
            "0,1",
            "--h6",
            h6.to_str().unwrap(),
        ];
        args.extend(extra_args);
        let err = cli_stderr(&nc, &args, &[]);
        assert!(err.contains(flag), "CLI NemoChonk {flag}: {err}");
    }
    let mut nc_base = EngineConfig::new(nc.clone(), s.0.join("missing-kernels"));
    nc_base.cards = Some(cards.into());
    nc_base.spec = Some(SpecConfig {
        method: SpecMethod::Mtp { reference: Vec::new(), tree: None, draft_vocab: 0 },
        draft_k: vec![],
    });
    for (flag, mutate) in [
        ("no MTP block", Box::new(|c: &mut EngineConfig| c.step.draft_fp8 = Some(true)) as Box<dyn Fn(&mut EngineConfig)>),
        ("no MTP block", Box::new(|c: &mut EngineConfig| c.step.draft_head = Some(gaudium::engine::step_opts::DraftHead::Fp8))),
        ("--draft-fp8-act", Box::new(|c: &mut EngineConfig| c.step.draft_fp8_act = Some(act_path.clone()))),
        ("--draft-fp8-calibrate", Box::new(|c: &mut EngineConfig| c.step.draft_fp8_calibrate = Some(cal_path.clone()))),
    ] {
        let mut bad = nc_base.clone();
        mutate(&mut bad);
        let err = DirectLoad::with_h6(&h6).preflight(&bad).unwrap_err();
        assert!(err.contains(flag), "Rust NemoChonk {flag}: {err}");
    }

    // Qwen3.8-27B DSpine through the REAL CLI parser -> DirectLoad::prepare -> descriptor:
    // negative tests for unsupported `--draft-fp8-calibrate`, `--draft-head`, missing/incomplete
    // `--draft-fp8-act`, BF16 + `--draft-fp8-act`, and DFlash2 + `--draft-fp8-act`; plus positive
    // preservation proving a valid `--draft-fp8-act` passes CLI parsing and admission cleanly.
    let q38 = s.checkpoint("q38-cli", "config.json", QWEN38_27B_CONFIG);
    write_tiny_tokenizer(&q38);
    let q38_ds = write_qwen38_dspine_sparse(&s, "q38-cli-ds");
    let q38_df = write_dflash2_sparse(
        &s,
        "q38-cli-df",
        QWEN38_27B_DFLASH2_CONFIG,
        5120,
        17408,
        248320,
        5,
        32,
        8,
        5,
        None,
        None,
    );
    let ds_missing_act = s.0.join("cli-missing-ds-act.txt");
    let ds_no_head_act = write_dspine_act_table(&s, "cli-no-head-ds-act.txt", 5, false);
    let ds_valid_act = write_dspine_act_table(&s, "cli-valid-ds-act.txt", 5, true);
    let q38_target_act = write_qwen38_target_act_table(&s, "cli-q38-target-act.txt");
    let ds_cal_out = s.0.join("cli-ds-cal.txt");

    for (label, precision, spec_name, draft_dir, extra_args, extra_env, needles) in [
        (
            "dspine --draft-fp8-calibrate",
            "fp8",
            "dspine",
            &q38_ds,
            vec!["--draft-fp8-calibrate", ds_cal_out.to_str().unwrap()],
            vec![],
            &["--draft-fp8-calibrate"][..],
        ),
        (
            "dspine --draft-head fp8",
            "fp8",
            "dspine",
            &q38_ds,
            vec!["--draft-head", "fp8"],
            vec![],
            &["--draft-head"][..],
        ),
        (
            "dspine missing --draft-fp8-act",
            "fp8",
            "dspine",
            &q38_ds,
            vec!["--draft-fp8-act", ds_missing_act.to_str().unwrap()],
            vec![],
            &["dspine FP8 table", "cli-missing-ds-act.txt"][..],
        ),
        (
            "dspine env GAUDIUM_DRAFT_FP8_ACT missing",
            "fp8",
            "dspine",
            &q38_ds,
            vec![],
            vec![("GAUDIUM_DRAFT_FP8_ACT", ds_missing_act.to_str().unwrap())],
            &["dspine FP8 table", "cli-missing-ds-act.txt"][..],
        ),
        (
            "dspine --draft-fp8-act missing readout site",
            "fp8",
            "dspine",
            &q38_ds,
            vec!["--draft-fp8-act", ds_no_head_act.to_str().unwrap()],
            vec![],
            &["dspine FP8 table", "D5_xin"][..],
        ),
        (
            "bf16 dspine --draft-fp8-act",
            "bf16",
            "dspine",
            &q38_ds,
            vec!["--draft-fp8-act", ds_valid_act.to_str().unwrap()],
            vec![],
            &["--draft-fp8-act", "BF16"][..],
        ),
        (
            "dflash2 --draft-fp8-act",
            "fp8",
            "dflash2",
            &q38_df,
            vec!["--draft-fp8-act", ds_valid_act.to_str().unwrap()],
            vec![],
            &["--draft-fp8-act"][..],
        ),
        (
            "dspine --draft-block/--draft-gate/--draft-lookup",
            "fp8",
            "dspine",
            &q38_ds,
            vec!["--draft-block", "8", "--draft-gate", "0.5", "--draft-lookup", "4"],
            vec![],
            &["--draft-block"][..],
        ),
        (
            "dspine --draft-gate",
            "fp8",
            "dspine",
            &q38_ds,
            vec!["--draft-gate", "0.5"],
            vec![],
            &["--draft-gate"][..],
        ),
        (
            "dspine --draft-gate-min",
            "fp8",
            "dspine",
            &q38_ds,
            vec!["--draft-gate-min", "2"],
            vec![],
            &["--draft-gate-min"][..],
        ),
        (
            "dspine --draft-gate-cut",
            "fp8",
            "dspine",
            &q38_ds,
            vec!["--draft-gate-cut", "0.6"],
            vec![],
            &["--draft-gate-cut"][..],
        ),
        (
            "dspine --draft-gate-width",
            "fp8",
            "dspine",
            &q38_ds,
            vec!["--draft-gate-width", "0"],
            vec![],
            &["--draft-gate-width"][..],
        ),
        (
            "dspine --draft-gate-fresh",
            "fp8",
            "dspine",
            &q38_ds,
            vec!["--draft-gate-fresh", "1"],
            vec![],
            &["--draft-gate-fresh"][..],
        ),
        (
            "dspine --draft-full-rows",
            "fp8",
            "dspine",
            &q38_ds,
            vec!["--draft-full-rows", "8"],
            vec![],
            &["--draft-full-rows"][..],
        ),
        (
            "dspine --draft-share-scratch",
            "fp8",
            "dspine",
            &q38_ds,
            vec!["--draft-share-scratch", "1"],
            vec![],
            &["--draft-share-scratch"][..],
        ),
        (
            "dspine --draft-lookup 4",
            "fp8",
            "dspine",
            &q38_ds,
            vec!["--draft-lookup", "4"],
            vec![],
            &["--draft-lookup"][..],
        ),
        (
            "dspine --draft-lookup-match",
            "fp8",
            "dspine",
            &q38_ds,
            vec!["--draft-lookup-match", "8"],
            vec![],
            &["--draft-lookup-match"][..],
        ),
        (
            "dspine --draft-lookup-branch",
            "fp8",
            "dspine",
            &q38_ds,
            vec!["--draft-lookup-branch", "cut"],
            vec![],
            &["--draft-lookup-branch"][..],
        ),
        (
            "dspine --draft-lookup-branch-min",
            "fp8",
            "dspine",
            &q38_ds,
            vec!["--draft-lookup-branch-min", "8"],
            vec![],
            &["--draft-lookup-branch-min"][..],
        ),
        (
            "dspine --draft-lookup-branch-rows",
            "fp8",
            "dspine",
            &q38_ds,
            vec!["--draft-lookup-branch-rows", "4"],
            vec![],
            &["--draft-lookup-branch-rows"][..],
        ),
        (
            "dspine --draft-lookup-branch-low",
            "fp8",
            "dspine",
            &q38_ds,
            vec!["--draft-lookup-branch-low", "4"],
            vec![],
            &["--draft-lookup-branch-low"][..],
        ),
        (
            "dspine --draft-lookup-check",
            "fp8",
            "dspine",
            &q38_ds,
            vec!["--draft-lookup-check"],
            vec![],
            &["--draft-lookup-check"][..],
        ),
        (
            "dspine --gdn-verify",
            "fp8",
            "dspine",
            &q38_ds,
            vec!["--gdn-verify", "mme"],
            vec![],
            &["--gdn-verify"][..],
        ),
        (
            "dspine --gdn-fast-rows",
            "fp8",
            "dspine",
            &q38_ds,
            vec!["--gdn-fast-rows", "1"],
            vec![],
            &["--gdn-fast-rows"][..],
        ),
        (
            "dspine --k0-pipeline 0",
            "fp8",
            "dspine",
            &q38_ds,
            vec!["--k0-pipeline", "0"],
            vec![],
            &["--k0-pipeline"][..],
        ),
        (
            "dspine --k0-hold 16",
            "fp8",
            "dspine",
            &q38_ds,
            vec!["--k0-hold", "16"],
            vec![],
            &["--k0-hold"][..],
        ),
    ] {
        let mut args = vec![
            "--generate",
            "--precision",
            precision,
            "--spec",
            spec_name,
            "--draft-model",
            draft_dir.to_str().unwrap(),
            "--prompt-ids",
            "0,1",
            "--h6",
            h6.to_str().unwrap(),
        ];
        if precision == "fp8" {
            args.extend(["--fp8-act", q38_target_act.to_str().unwrap()]);
        }
        if precision == "fp8" && spec_name == "dspine" {
            args.extend(["--draft-fp8", "1"]);
        }
        args.extend(extra_args);
        let err = cli_stderr(&q38, &args, &extra_env);
        for needle in needles {
            assert!(err.contains(needle), "CLI Qwen3 {label} missing {needle:?}: {err}");
        }
    }

    // Positive CLI parser -> admission -> descriptor preservation: both `--draft-fp8-act <valid>`
    // and `GAUDIUM_DRAFT_FP8_ACT=<valid>` pass admission cleanly and reach target shard opening
    // (`open safetensors`, ahead of card acquisition) rather than failing on the drafter table.
    for (label, extra_args, extra_env) in [
        (
            "flag --draft-fp8-act",
            vec!["--draft-fp8-act", ds_valid_act.to_str().unwrap()],
            vec![],
        ),
        (
            "flag --draft-fp8-act with --draft-lookup 0 opt-out",
            vec!["--draft-fp8-act", ds_valid_act.to_str().unwrap(), "--draft-lookup", "0"],
            vec![],
        ),
        (
            "env GAUDIUM_DRAFT_FP8_ACT",
            vec![],
            vec![("GAUDIUM_DRAFT_FP8_ACT", ds_valid_act.to_str().unwrap())],
        ),
    ] {
        let mut args = vec![
            "--generate",
            "--precision",
            "fp8",
            "--fp8-act",
            q38_target_act.to_str().unwrap(),
            "--spec",
            "dspine",
            "--draft-model",
            q38_ds.to_str().unwrap(),
            "--draft-fp8",
            "1",
            "--prompt-ids",
            "0,1",
            "--h6",
            h6.to_str().unwrap(),
        ];
        args.extend(extra_args);
        let err = cli_stderr(&q38, &args, &extra_env);
        assert!(
            err.contains("cli-valid-ds-act.txt")
                && !err.contains("dspine FP8 table")
                && !err.contains("--draft-fp8-act")
                && !err.contains("--draft-fp8-calibrate"),
            "CLI Qwen3 positive {label} did not load and admit valid draft table: {err}"
        );
    }

    // Plain Gemma 4 CLI `--generate` must reject `--sweep-draft-k` and invalid `--sampling`
    // (individually and combined, BF16 and FP8 without an activation table) before preparation,
    // calibration, or worker/card open.
    let g4 = s.checkpoint("g4-cli-early", "config.json", &gemma4_config());
    write_tiny_tokenizer(&g4);
    let children = Children::named();
    for precision in ["bf16", "fp8"] {
        for (label, extra, needle) in [
            ("--sampling invalid", vec!["--sampling", "invalid"], "invalid --sampling"),
            (
                "--sweep-draft-k without --spec",
                vec!["--sweep-draft-k"],
                "--sweep-draft-k needs --spec with several --draft-k widths",
            ),
            (
                "combined --sampling invalid --sweep-draft-k",
                vec!["--sampling", "invalid", "--sweep-draft-k"],
                "invalid --sampling",
            ),
            (
                "combined valid --sampling with invalid --sweep-draft-k",
                vec!["--sampling", "0.7:40:0.95", "--sweep-draft-k"],
                "--sweep-draft-k needs --spec with several --draft-k widths",
            ),
        ] {
            let mut args = vec![
                "--generate",
                "--precision",
                precision,
                "--prompt-ids",
                "0,1",
                "--h6",
                h6.to_str().unwrap(),
            ];
            args.extend(extra);
            let err = cli_stderr(
                &g4,
                &args,
                &[
                    ("GAUDIUM_CHILD_PROGRAM", children.program.to_str().unwrap()),
                    ("GAUDIUM_FP8_ACT", ""),
                ],
            );
            assert!(
                err.contains(needle),
                "CLI Gemma4 {precision} {label} missing {needle:?}: {err}"
            );
            assert_eq!(
                children.started(),
                Vec::<String>::new(),
                "CLI Gemma4 {precision} {label} must not start calibration or workers"
            );
        }
    }
}
