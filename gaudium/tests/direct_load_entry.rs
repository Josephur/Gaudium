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

/// This test program links the library and is not `gaudium`, so it is the client an embedder writes: its
/// workers come from the program it names. That one hands the contract to the real `gaudium` and writes
/// down everything else it is started for, which is how a test sees that nothing was.
#[cfg(target_os = "linux")]
struct Children {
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
            let real = env!("CARGO_BIN_EXE_gaudium");
            fs::write(
                &path,
                format!("#!/bin/sh\n[ \"$1\" = --child-contract ] && exec '{real}' \"$@\"\necho \"$@\" >> '{}'\nexit 7\n", log.display()),
            )
            .unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
            gaudium::child_program::set(&path).unwrap();
            path
        });
        let log = program.with_file_name("started");
        let _ = fs::remove_file(&log);
        Self { log }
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
    let out = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "an_embedder", "--nocapture", "--test-threads=1"])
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

    let gaudium = PathBuf::from(env!("CARGO_BIN_EXE_gaudium"));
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
    assert_eq!(spawned, vec!["--q3-direct-batch-worker"], "{said}");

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
        if let Some((pci, info)) = cards.iter().next() {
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
            let expected = match info.module_id {
                Some(m) => format!("{pci_str} {m} -- {} --q3-direct-batch-worker", wrapper.display()),
                None => format!("{pci_str} -- {} --q3-direct-batch-worker", wrapper.display()),
            };
            assert_eq!(logged.trim(), expected, "{said}");
        }
    }
}

/// Valid synthetic Qwen4 DFlash2 drafter checkpoint (`config.json` + empty `model.safetensors`).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn write_qwen4_dflash2(s: &Scratch, name: &str) -> PathBuf {
    let dir = s.checkpoint(
        name,
        "config.json",
        r#"{"architectures": ["DFlash2DraftModel"], "is_causal": true, "hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 5, "intermediate_size": 6144, "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 128, "rms_norm_eps": 1e-06, "rope_theta": 10000000, "sliding_window": 2048, "use_sliding_window": true, "dflash_config": {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": 248077, "selector_rank": 256, "selector_top_k": 16, "target_layer_ids": [19, 23, 27, 31, 35]}}"#,
    );
    fs::write(dir.join("model.safetensors"), [2, 0, 0, 0, 0, 0, 0, 0, b'{', b'}']).unwrap();
    dir
}

/// A load that has its activation scales measured first starts exactly one calibration, from the named
/// program, on the card it names. A load its owner refuses starts nothing at all.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn a_refused_load_starts_no_calibration_and_an_admitted_one_starts_one() {
    use gaudium::engine::fp8_graph::WeightPrecision;
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::set(&[
        ("GAUDIUM_FP8_ACT", None),
        ("GAUDIUM_CARDS", None),
        ("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT", None),
    ]);
    let children = Children::named();
    let s = Scratch::new("calibration");
    let h6 = s.h6();
    for (name, config, precision, calibrates) in [
        ("q3", QWEN3_CONFIG, WeightPrecision::Fp8, "--q3-direct"),
        ("q4", QWEN4_CONFIG, WeightPrecision::Fp8All, "--q4-direct"),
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

            // Invalid/nonexistent DFlash2 drafter directory (with default draft_k) must be refused
            // before calibration on both 1-lane and 2-lane Qwen4 loads.
            for lanes in [1u64, 2] {
                let mut bad_draft = cfg.clone();
                bad_draft.lanes = lanes;
                bad_draft.spec = Some(SpecConfig {
                    method: SpecMethod::DFlash2 { draft_model: s.0.join("missing-dflash2") },
                    draft_k: vec![],
                });
                assert!(
                    DirectLoad::with_h6(&h6).prepare(&bad_draft).is_err(),
                    "q4 lanes={lanes} invalid drafter must fail prepare"
                );
                assert_eq!(
                    children.started(),
                    Vec::<String>::new(),
                    "q4 lanes={lanes} invalid drafter must start no calibration"
                );
            }
        }
        let e = DirectLoad::with_h6(&h6).open(&cfg).err().expect("the named program measures nothing");
        assert!(e.contains("calibration") && e.contains("did not finish"), "{name}: {e}");
        let started = children.started();
        assert_eq!(started.len(), 1, "{name}: {started:?}");
        assert!(started[0].starts_with("--fp8-calibrate") && started[0].contains(calibrates), "{started:?}");
        assert!(started[0].contains(dir.to_str().unwrap()), "{started:?}");
        fs::remove_file(&children.log).unwrap();
    }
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
    let cli_mtp = cli_stderr(
        &nc,
        &[
            "--generate",
            "--cards",
            "01:00.0,02:00.0,03:00.0,04:00.0",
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
}
