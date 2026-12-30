//! docs/outstanding-features.md lists what the last version with graph engines could do and Direct cannot
//! yet. Each line of it that says "refused" quotes the program's own words. This test gives the program
//! each of these commands with a small checkpoint that has no weights, compares its answer with those
//! words, and looks them up in the page. Nothing here can open a card: the control node that is named does
//! not exist, and the process has no grant.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]
use gaudium::engine::qwen3::spec::{SpecConfig, SpecMethod};
use gaudium::engine::{DirectLoad, EngineConfig};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const PAGE: &str = include_str!("../../docs/outstanding-features.md");

const QWEN3: &str = r#"{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"],"hidden_size":4096,
    "intermediate_size":12288,"vocab_size":151936,"num_hidden_layers":36,"num_attention_heads":32,
    "num_key_value_heads":8,"head_dim":128,"max_position_embeddings":40960}"#;

/// Qwen3.8-27B (dense) and Qwen3.6-35B-A3B (experts).
fn qwen35(experts: bool) -> String {
    let (family, own) = if experts {
        ("qwen3_5_moe", r#""hidden_size":2048,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
            "num_experts":256,"num_experts_per_tok":8,"num_hidden_layers":40,"num_attention_heads":16,
            "num_key_value_heads":2,"linear_num_value_heads":32"#)
    } else {
        ("qwen3_5", r#""hidden_size":5120,"intermediate_size":17408,"num_hidden_layers":64,
            "num_attention_heads":24,"num_key_value_heads":4,"linear_num_value_heads":48"#)
    };
    format!(
        r#"{{"model_type":"{family}","text_config":{{"model_type":"{family}_text",{own},"head_dim":256,
        "vocab_size":248320,"rms_norm_eps":1e-6,"max_position_embeddings":262144,"linear_num_key_heads":16,
        "linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"full_attention_interval":4,
        "rope_parameters":{{"rope_theta":10000000.0,"partial_rotary_factor":0.25}}}}}}"#
    )
}

fn inkling2() -> String {
    let local: Vec<_> = (0..24).filter(|l| (l + 1) % 6 != 0).map(|l| l.to_string()).collect();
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

fn gemma4() -> String {
    let types: Vec<_> = (1..=42).map(|l| if l % 6 == 0 { r#""full_attention""# } else { r#""sliding_attention""# }).collect();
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

/// The configuration of a block drafter (DFlash, DFlash2 or DSpine by `own`) for a target of `hidden` channels.
fn drafter(hidden: u32, vocab: u32, own: &str) -> String {
    format!(
        r#"{{"hidden_size":{hidden},"intermediate_size":7680,"vocab_size":{vocab},"num_hidden_layers":5,
        "num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"rms_norm_eps":1e-06,"block_size":16,"hidden_act":"silu","layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"],
        "rope_parameters":{{"rope_theta":1000000,"rope_type":"default"}},"sliding_window":2048,"use_sliding_window":true,{own}}}"#
    )
}

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("outstanding-{name}-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("h6"), "not the table").unwrap();
        Self(dir)
    }

    fn model(&self, name: &str, config: &str) -> PathBuf {
        let dir = self.0.join(name);
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("config.json"), config).unwrap();
        std::fs::write(dir.join("tokenizer.json"), gaudium::tokenizer::test_tokenizer_json(&[])).unwrap();
        dir
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_gaudium"))
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("HOME", &self.0)
            .env("TMPDIR", &self.0)
            .env("GAUDIUM_H6", self.0.join("h6"))
            .env("GAUDIUM_KERNELS", self.0.join("missing-kernels"))
            .env("GAUDIUM_CARD_CONTROL", self.0.join("missing-card-control"))
            .args(args)
            .output()
            .unwrap()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn text(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn every_missing_feature_is_refused_in_the_words_of_the_page() {
    let f = Folder::new("features");
    std::env::set_var("GAUDIUM_CARD_CONTROL", f.0.join("missing-card-control"));
    let qwen3 = f.model("qwen3", QWEN3);
    let small = f.model("qwen3-small", &QWEN3.replace("4096", "2560").replace("heads\":32", "heads\":20"));
    let q38 = f.model("q38", &qwen35(false));
    let q36 = f.model("q36", &qwen35(true));
    let q4 = f.model("q4", include_str!("data/qwen4-moe.json"));
    let g4 = f.model("g4", &gemma4());
    let ik = f.model("ik", &inkling2());
    let gptq = f.model("gptq", &qwen35(true).replacen('{', r#"{"quantization_config":{"quant_method":"gptq","bits":4},"#, 1));
    let dspine = r#""architectures":["DFlashDraftModel"],"dflash_config":{"draft_block_causal":true,"mask_token_id":4,
        "selected_prefix_code_bridge":{"code_size":1024,"rank":512},"target_layer_ids":[1,16,31,46,61]}"#;
    let dspine = f.model("dspine", &drafter(5120, 248320, dspine));
    let dflash = r#""architectures":["DFlashDraftModel"],"dflash_config":{"mask_token_id":4,"target_layer_ids":[1,5,9,13,17,22]}"#;
    let dflash = f.model("dflash", &drafter(2560, 262144, dflash));
    let prompt = f.0.join("prompt.txt");
    std::fs::write(&prompt, "hello").unwrap();

    let mut wrong = String::new();
    let mut refused = |args: &[&str], words: &str| {
        let out = f.run(args);
        let said = String::from_utf8_lossy(&out.stderr);
        if out.status.success() || !said.contains(words) {
            wrong += &format!("{args:?}\n  expected: {words}\n  said: {said}\n");
        }
        if !PAGE.contains(words) {
            wrong += &format!("the page does not quote: {words}\n");
        }
    };

    // Generation.
    let mtp = "Direct checkpoint MTP for Qwen is pending (#784)";
    let k8v4 = "Direct Qwen3 does not support --kv-cache k8v4: needs BF16 or FP8 K/V (#447)";
    let lm_head = "Direct Qwen3 does not support --lm-head fp8: needs a BF16 readout (#721)";
    let ik_drafter = "Inkling 2 Direct runs its drafter in BF16";
    let table = f.0.join("table.txt");
    let g4_drafter = "Gemma 4 Direct does not support --draft-head, --draft-fp8-act or --draft-fp8-calibrate";
    let cases: &[(&Path, &[&str], &str)] = &[
        (&gptq, &[], "weights yet (#1036)"),
        (&q38, &["--spec", "mtp"], mtp),
        (&q36, &["--spec", "mtp"], mtp),
        (&q4, &["--spec", "mtp"], mtp),
        (&small, &[], "has no kernels for a model of"),
        (&q38, &["--kv-cache", "k8v4"], k8v4),
        (&q38, &["--lm-head", "fp8"], lm_head),
        (&q38, &["--spec", "dspine", "--draft-model", text(&dspine), "--draft-fp8-calibrate", text(&table)], "Direct Qwen3 does not support --draft-fp8-calibrate"),
        (&q38, &["--spec", "dspine", "--draft-model", text(&dspine), "--draft-head", "fp8"], "does not support --draft-head"),
        (&qwen3, &["--spec", "layerskip"], "Direct Qwen3 does not support --spec layerskip (requires a DSpine or DFlash2 drafter or a DFusion seed)"),
        (&q36, &["--moe-cache-mb", "4096"], "--moe-cache-mb is not honoured for Direct Qwen3: this engine has no routed-expert cache"),
        (&q36, &["--moe-form", "dense"], "does not support the dense form of the experts (--moe-form dense) yet"),
        (&q36, &["--spec", "dspine", "--draft-model", text(&dspine)], "does not support a drafter but DFlash2 yet"),
        (&q4, &["--mtp-gate"], "does not support --mtp-gate"),
        (&q4, &["--precision", "hybrid-moe-fp8", "--lm-head", "fp8"], "does not support --lm-head"),
        (&q36, &["--lm-head", "fp8"], lm_head),
        (&g4, &["--lm-head", "fp8"], "Gemma 4 Direct keeps the readout in BF16"),
        (&g4, &["--spec", "dflash2", "--draft-model", text(&dflash), "--draft-fp8", "1"], "Gemma 4 Direct runs a block drafter (DFlash, DFlash2) in BF16"),
        (&g4, &["--spec", "dflash2", "--draft-model", text(&dflash), "--draft-head", "fp8"], g4_drafter),
        (&g4, &["--spec", "dflash2", "--draft-model", text(&dflash), "--draft-fp8-calibrate", text(&table)], g4_drafter),
        (&ik, &["--kv-cache", "fp8"], "Inkling 2 Direct only implements BF16 and cannot honor compressed KV or KV calibration"),
        (&ik, &["--precision", "fp8"], "Inkling 2 Direct has no FP8 dense weights yet (#447)"),
        (&ik, &["--spec", "mtp", "--draft-fp8", "1"], ik_drafter),
        (&ik, &["--spec", "mtp", "--draft-fp8-calibrate", text(&table)], ik_drafter),
    ];
    for (model, own, words) in cases {
        let base = ["--generate", "--prompt-ids", "1,2", "--max-new", "1", "--model", text(model)];
        refused(&[&base[..], own].concat(), words);
    }

    // Measuring scales.
    let measure = |mode: &'static str, model| [mode, "--model", text(model), "--prompt-file", text(&prompt)];
    refused(&measure("--kv-calibrate", &q38), "Direct K/V scale calibration and reload are pending (#785)");
    refused(&measure("--fp8-calibrate", &ik), "has no FP8 activation scale collector");

    // Several lanes. A server asks for the coefficient table before these answers, so the load is asked itself.
    let mut wrong_lanes = String::new();
    let mut lanes = |model: &Path, lanes, spec: Option<SpecConfig>, words: &str| {
        let mut cfg = EngineConfig::new(model.into(), f.0.join("missing-kernels"));
        (cfg.lanes, cfg.max_ctx, cfg.spec) = (lanes, 8192, spec);
        let said = DirectLoad::with_h6(f.0.join("h6")).preflight(&cfg).err().unwrap_or_default();
        if !said.contains(words) || !PAGE.contains(words) {
            wrong_lanes += &format!("{lanes} lanes\n  expected here and in the page: {words}\n  said: {said}\n");
        }
    };
    lanes(&q36, 9, None, "Direct Qwen3.6 with routed experts runs 1 to 8 lanes");
    let block = SpecConfig { method: SpecMethod::DFlash2 { draft_model: dflash.clone() }, draft_k: vec![7] };
    lanes(&g4, 2, Some(block), "Gemma 4 Direct runs a block drafter (DFlash, DFlash2) on one lane");

    // (a GGUF file that is complete enough to be refused is made in src/engine/direct_open_tests.rs)
    assert!(PAGE.contains("Direct GGUF loading is pending (#783)"));

    // Options that come before the mode.
    let general = "Direct requires --generate first or --serve first without global runtime options";
    let recording = f.0.join("recording");
    let mut front = |own: &[&str], words: &str| {
        for mode in ["--generate", "--serve"] {
            let end: &[&str] = if mode == "--serve" { &["--port", "0"] } else { &["--prompt-ids", "1,2"] };
            refused(&[own, &[mode, "--model", text(&qwen3)], end].concat(), words);
        }
    };
    front(&["--circuit-breaker"], "--circuit-breaker has been retired");
    front(&["--flight-recorder", text(&recording)], "--flight-recorder is not supported by Direct engines");
    front(&["--flight-recorder-nic"], general);
    wrong += &wrong_lanes;
    assert!(wrong.is_empty(), "{wrong}");
}
