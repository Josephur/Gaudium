//! Every engine family describes its step taps for the shared layer (`engine/insight`), so that
//! `--context-radar`, `--mind-reader`, `--circuit-breaker-nic` and `--tap-capture` work for every
//! model, or the family is listed as pending in `engine::insight::PENDING` (one place, with the
//! issue that tracks it).
//!
//! This test fails `cargo test` when:
//! 1. A `ModelFamily` variant is added without a tap description or a pending entry (an exhaustive
//!    `match` with no wildcard arm fails compilation).
//! 2. A described family's `TapModel` is refused by `TapModel::check` (tensor names, head shape,
//!    hidden rows), or a family is both described and listed as pending.
//! 3. A live engine (`impl GenEngine for ...` under `src/engine/`, excluding `mock.rs` and test
//!    modules) neither runs the shared taps (`insight::Taps` or `insight::direct::DirectTaps`) nor is listed as pending, or a
//!    pending engine does not refuse a feature through `options::untapped_engine`.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use gaudium::core::kv_cache::KvDtype;
use gaudium::engine::insight::{self, Unit, PENDING};
use gaudium::engine::{gemma4, inkling2, muse_glimmer, nemochonk, qwen3, qwen4};
use gaudium::model_spec::{ModelFamily, ModelSpec};

const ALL: [ModelFamily; 10] = [
    ModelFamily::Qwen3,
    ModelFamily::Qwen3Moe,
    ModelFamily::Qwen35Dense,
    ModelFamily::Qwen35Moe,
    ModelFamily::Qwen4Moe,
    ModelFamily::Gemma4,
    ModelFamily::Gemma4Assistant,
    ModelFamily::Inkling2,
    ModelFamily::MuseGlimmer,
    ModelFamily::NemoChonk,
];

fn spec(json: &str) -> ModelSpec {
    ModelSpec::from_config_json(json).unwrap()
}

fn qwen3_dense_spec() -> ModelSpec {
    spec(
        r#"{
            "model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"],
            "hidden_size": 4096, "intermediate_size": 12288, "num_hidden_layers": 2,
            "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
            "vocab_size": 151936, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
            "tie_word_embeddings": false
        }"#,
    )
}

fn qwen3_moe_spec() -> ModelSpec {
    spec(
        r#"{
            "model_type": "qwen3_moe", "architectures": ["Qwen3MoeForCausalLM"],
            "hidden_size": 2048, "intermediate_size": 6144, "moe_intermediate_size": 768,
            "num_experts": 128, "num_experts_per_tok": 8, "num_hidden_layers": 2,
            "num_attention_heads": 32, "num_key_value_heads": 4, "head_dim": 128,
            "vocab_size": 151936, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
            "tie_word_embeddings": false
        }"#,
    )
}

fn qwen35_dense_spec() -> ModelSpec {
    spec(
        r#"{
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text", "hidden_size": 5120, "intermediate_size": 17408,
                "num_hidden_layers": 4, "num_attention_heads": 24, "num_key_value_heads": 4,
                "head_dim": 256, "vocab_size": 248320, "rms_norm_eps": 1e-6,
                "linear_num_key_heads": 16, "linear_num_value_heads": 48,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4, "full_attention_interval": 4,
                "rope_parameters": { "rope_theta": 10000000.0, "partial_rotary_factor": 0.25 }
            }
        }"#,
    )
}

fn qwen35_moe_spec() -> ModelSpec {
    spec(
        r#"{
            "model_type": "qwen3_5_moe",
            "text_config": {
                "model_type": "qwen3_5_moe_text", "hidden_size": 2048,
                "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
                "num_experts": 256, "num_experts_per_tok": 8, "num_hidden_layers": 4,
                "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
                "vocab_size": 248320, "rms_norm_eps": 1e-6,
                "linear_num_key_heads": 16, "linear_num_value_heads": 32,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4, "full_attention_interval": 4,
                "rope_parameters": { "rope_theta": 10000000.0, "partial_rotary_factor": 0.25 }
            }
        }"#,
    )
}

/// A Gemma 4 trunk with a global layer every fifth, layers without keys of their own at the top
/// and one KV head (the shape of the smallest size).
fn gemma4_spec() -> ModelSpec {
    let types: Vec<&str> = (0..35)
        .map(|l| if (l + 1) % 5 == 0 { "\"full_attention\"" } else { "\"sliding_attention\"" })
        .collect();
    spec(&format!(
        r#"{{
            "architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4",
            "tie_word_embeddings": true, "eos_token_id": [1, 106],
            "text_config": {{
                "model_type": "gemma4_text", "vocab_size": 262144, "num_hidden_layers": 35,
                "head_dim": 256, "global_head_dim": 512, "final_logit_softcapping": 30.0,
                "rms_norm_eps": 1e-06, "layer_types": [{}],
                "rope_parameters": {{
                    "sliding_attention": {{"rope_theta": 10000.0, "rope_type": "default"}},
                    "full_attention": {{"rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 0.25}}
                }},
                "hidden_size": 1536, "intermediate_size": 6144, "num_attention_heads": 8,
                "num_key_value_heads": 1, "num_global_key_value_heads": null, "sliding_window": 512,
                "attention_k_eq_v": false, "hidden_size_per_layer_input": 256,
                "vocab_size_per_layer_input": 262144, "num_kv_shared_layers": 20,
                "use_double_wide_mlp": true
            }}
        }}"#,
        types.join(", ")
    ))
}

fn qwen4_moe_spec() -> ModelSpec {
    spec(
        r#"{
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 2048, "num_hidden_layers": 8,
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
                "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25}
            }
        }"#,
    )
}

fn assert_described(label: &str, family: ModelFamily, spec: &ModelSpec) {
    let models = [KvDtype::KvBf16, KvDtype::KvFp8].map(|kv| qwen3::tap_model(spec, kv));
    assert_models(label, family, spec, &models);
}

fn assert_models(label: &str, family: ModelFamily, spec: &ModelSpec, models: &[insight::TapModel]) {
    assert_eq!(spec.family, family, "{label}: spec family");
    assert!(
        insight::pending(family).is_none(),
        "{label}: described and also listed as pending in engine::insight::PENDING"
    );
    for m in models {
        let kv = m.kv_dtype;
        assert!(!m.family.is_empty(), "{label}: tap description without a name");
        m.check().unwrap_or_else(|e| panic!("{label} ({kv:?}): tap description refused: {e}"));
        assert!(m.units > 0 && !m.attention_units.is_empty(), "{label}: no units");
        let radar = m.default_radar_unit.unwrap_or_else(|| panic!("{label}: no radar unit"));
        assert!(m.attention_units.contains(&radar), "{label}: radar unit {radar} is not an attention unit");
        assert!(m.watchdog_unit < m.units, "{label}: watchdog unit outside the trunk");
        assert_eq!(m.unit, Unit::Layer, "{label}: a trunk step is a layer");
        assert_names_parse(label, &m);
    }
}

/// Every step tensor of a description is a name `--tap-capture-tensors` takes and maps back to
/// its unit and kind (the capture refuses a name that is not the model's own).
fn assert_names_parse(label: &str, m: &insight::TapModel) {
    use gaudium::nic::options::{parse_tensor, TapKind};
    for u in 0..m.units {
        let h = m.tensor_name(u, TapKind::Hidden);
        assert_eq!(parse_tensor(&h), Some((u, TapKind::Hidden)), "{label}: hidden row name {h}");
    }
    for &u in &m.attention_units {
        let q = m.tensor_name(u, TapKind::Query);
        assert_eq!(parse_tensor(&q), Some((u, TapKind::Query)), "{label}: query block name {q}");
    }
}

fn inkling2_mini_spec() -> ModelSpec {
    let local: Vec<String> = (0..24u32).filter(|l| (l + 1) % 6 != 0).map(|l| l.to_string()).collect();
    spec(&format!(
        r#"{{"architectures":["Inkling2LoopForConditionalGeneration"],"model_type":"inkling2_loop","eos_token_id":200006,
        "text_config":{{"model_type":"inkling2_loop_text","hidden_size":2304,"num_hidden_layers":24,"vocab_size":201024,
        "num_attention_heads":24,"num_key_value_heads":8,"head_dim":128,"d_rel":16,"rel_extent":1024,"log_scaling_n_floor":8192,
        "log_scaling_alpha":0.1,"rms_norm_eps":1e-06,"qk_l2_clip_threshold":22.627416997969522,"rel_l2_clip_threshold":8.0,
        "local_layer_ids":[{}],"sconv_kernel_size":4,"unpadded_vocab_size":200058,"final_logit_softcapping":30.0,
        "sliding_window_size":1024,"n_layers_per_attn_res_block":6,"n_routed_experts":128,"num_experts_per_tok":8,
        "intermediate_size":1152,"mlp_gate_softcap":4.0,"mlp_up_softcap":25.0,"route_scale":8.0,
        "loop_config":{{"core_start":6,"core_end":18,"num_passes":3,"gate_rank":64}}}}}}"#,
        local.join(",")
    ))
}

/// The Inkling 2 description: an application of the looped trunk is the unit.
fn assert_described_inkling2(label: &str, spec: &ModelSpec) {
    assert_eq!(spec.family, ModelFamily::Inkling2, "{label}: spec family");
    assert!(insight::pending(spec.family).is_none(), "{label}: described and also listed as pending");
    for kv_fp8 in [false, true] {
        let m = inkling2::tap_model(spec, kv_fp8).unwrap();
        m.check().unwrap_or_else(|e| panic!("{label} (FP8 K/V {kv_fp8}): tap description refused: {e}"));
        assert_eq!(m.unit, Unit::Application, "{label}: a looped trunk's step is an application");
        let radar = m.default_radar_unit.unwrap_or_else(|| panic!("{label}: no radar unit"));
        assert!(m.attention_units.contains(&radar), "{label}: radar unit {radar} is not an attention unit");
        assert!(m.watchdog_unit < m.units, "{label}: watchdog unit outside the trunk");
        assert_eq!(m.kv_dtype, if kv_fp8 { KvDtype::KvFp8 } else { KvDtype::KvBf16 });
        assert_names_parse(label, &m);
    }
}

/// A family listed in `engine::insight::PENDING` (none today) names itself and its issue.
#[allow(dead_code)]
fn assert_pending(label: &str, family: ModelFamily) {
    let (name, issue) = insight::pending(family)
        .unwrap_or_else(|| panic!("{label}: neither described nor listed in engine::insight::PENDING"));
    assert!(!name.is_empty() && issue > 0, "{label}: pending entry without a name or an issue");
}

/// Every `ModelFamily` is described or pending; adding a variant fails compilation here.
#[test]
fn every_model_family_describes_its_step_taps_or_is_pending() {
    for family in ALL {
        match family {
            ModelFamily::Qwen3 => assert_described("Qwen3", family, &qwen3_dense_spec()),
            ModelFamily::Qwen3Moe => assert_described("Qwen3Moe", family, &qwen3_moe_spec()),
            ModelFamily::Qwen35Dense => assert_described("Qwen35Dense", family, &qwen35_dense_spec()),
            ModelFamily::Qwen35Moe => assert_described("Qwen35Moe", family, &qwen35_moe_spec()),
            ModelFamily::Qwen4Moe => {
                let s = qwen4_moe_spec();
                // the Qwen4-MoE decode graphs keep BF16 key caches
                assert_models("Qwen4Moe", family, &s, &[qwen4::insight::tap_model(&s)]);
            }
            ModelFamily::Gemma4 => {
                let s = gemma4_spec();
                assert_models("Gemma4", family, &s, &[gemma4::tap_model(&s).expect("Gemma 4 dims")]);
            }
            ModelFamily::Gemma4Assistant => {
                // Drafter-only checkpoint, loaded beside a Gemma 4 model: it serves no request of
                // its own, so it has no step taps.
                assert!(insight::pending(family).is_none());
            }
            ModelFamily::Inkling2 => assert_described_inkling2("Inkling2", &inkling2_mini_spec()),
            ModelFamily::MuseGlimmer => {
                let s = spec(
                    r#"{"architectures":["MuseGlimmerForConditionalGeneration"],"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text","hidden_size":6656,"intermediate_size":19968,"vocab_size":202048,"num_hidden_layers":4,"num_attention_heads":32,"num_key_value_heads":2,"head_dim":128,"sliding_window":2048,"max_position_embeddings":1048576,"layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention"],"layer_rope_theta":[500000.0,500000.0,500000.0,0],"qk_scale_factor":3.87,"output_multiplier":0.19611613513818404,"final_logit_softcapping":20.0,"tie_word_embeddings":false}}"#,
                );
                let tm = muse_glimmer::tap_model(&s).expect("Muse Glimmer tap model");
                assert_models("MuseGlimmer", family, &s, &[tm]);
            }
            ModelFamily::NemoChonk => {
                let s = spec(
                    r#"{"dim":256,"n_layers":7,"head_dim":256,"hidden_dim":512,"n_heads":4,"n_kv_heads":1,"rope_theta":10000.0,"norm_eps":1e-05,"vocab_size":1024,"tied_embeddings":false,"max_position_embeddings":4096,"ragged_attention":null,"nope":"nope","softmax_tanh_gating":null,"llama_4_scaling":null,"q_lora_rank":null,"qk_rope_head_dim":null,"qk_nope_head_dim":null,"kv_lora_rank":null,"v_head_dim":null,"ssmax_scaling":false,"lerope":false,"dsa":{"topk":64,"n_heads":4,"head_dim":128,"rope_head_dim":0,"match_nope":true,"ssmax_scaling":false,"norm_eps":1e-06,"sharing":"off,off,off,full,off,off,off","fp8_indexer":true,"fp8_kv_cache":true},"yarn":null,"kv_sharing":null,"moe":{"expert_parallel":1,"expert_model_parallel":1,"route_every_n":1,"first_k_dense_replace":0,"num_experts":4,"num_experts_per_tok":2,"num_expert_groups":1,"num_expert_groups_per_tok":1,"routed_scale":3.16,"expert_hidden_dim":128,"num_shared_experts":1,"expert_latent_dim":64,"expert_latent_rms_norm":true,"shortcut_moe_pos1":true,"experts_fake_quant":"mxfp4","renorm_strategy":"NORMALIZED_SIGMOID","use_load_balancing_bias":true,"router_bias_space":"score"},"hybrid_layer_pattern":"M-M*EME","layer_naming_convention":"megatron","ffn_type":"squared_relu","squared_relu_tanh_clamp_scale":16.0,"unemb_logits_in_fp32":true,"gdp":{"n_qk_heads":4,"n_v_heads":4,"qk_head_dim":64,"v_head_dim":32,"conv_kernel_size":4,"output_gate":"mamba2","decay":{"activation":"softplus","lower_bound":null},"num_householder":3},"residual":{"residual_discount":null,"wide_residual":{"num_residuals":3,"wide_embedding":false,"write_init_scale":0.01,"retention":{"init":0.999,"max_forget":0.1}}},"converted":{"PackMxfp4RoutedExperts":true}}"#,
                );
                let tm = nemochonk::tap_model(&s).expect("NemoChonk tap model");
                assert_models("NemoChonk", family, &s, &[tm]);
            }
        }
    }
    // the pending list names each family once and nothing that is described
    let listed: BTreeSet<String> = PENDING.iter().map(|(f, _, _)| format!("{f:?}")).collect();
    assert_eq!(listed.len(), PENDING.len(), "a family listed twice in PENDING");
}

#[path = "support/live_engines.rs"]
mod engines;
#[path = "support/ownership_tokens.rs"]
mod ownership_tokens;
#[path = "support/production_code.rs"]
mod production_code;

/// The engine modules a pending family's models load into.
fn pending_module(family: ModelFamily) -> &'static str {
    match family {
        ModelFamily::Qwen4Moe => "qwen4",
        ModelFamily::Gemma4 | ModelFamily::Gemma4Assistant => "gemma4",
        ModelFamily::Inkling2 => "inkling2",
        ModelFamily::MuseGlimmer => "muse_glimmer",
        ModelFamily::NemoChonk => "nemochonk",
        ModelFamily::Qwen3 | ModelFamily::Qwen3Moe | ModelFamily::Qwen35Dense | ModelFamily::Qwen35Moe => {
            "qwen3"
        }
    }
}

/// A Direct engine is on the one tap interface (`engine/insight/direct/source.rs`): `binding`
/// says where its rows live and binds the shared readers, and `owners` (its request loop) reach
/// them only through the shared hook. It names no reader, no NIC core and no feature of its own.
fn assert_on_shared_taps(engine: &str, binding: &str, owners: &[&str]) {
    assert!(
        binding.contains("impl TapSource for ") && binding.contains("::bind(plan, &rows, "),
        "Direct engine `{engine}` must describe its rows (TapSource) and bind the shared taps once"
    );
    let owner = owners.concat();
    assert!(owner.contains(".begin(0, "), "Direct engine `{engine}` never begins a request on the shared taps");
    assert!(
        owner.contains(".stage(") || owner.contains(".step("),
        "Direct engine `{engine}` never hands a drained step to the shared taps"
    );
    assert!(owner.contains(".close("), "Direct engine `{engine}` never closes the shared taps");
    for own in ["begin_with_keys(", "completed_keys(", "DirectTaps", "DirectStep {", "nic::radar::", "nic::probes::Probes"] {
        assert!(
            !binding.contains(own) && !owner.contains(own),
            "Direct engine `{engine}` reaches past the shared tap interface (`{own}`)"
        );
    }
}

/// The lanes of a Direct family are on the shared readers of several lanes
/// (`engine/insight/direct/lanes.rs`): `binding` says where each lane's rows live and binds them
/// once, and `owners` hand them what the lane loop tells and close them.
fn assert_on_lane_taps(family: &str, binding: &str, owners: &[&str]) {
    assert!(
        binding.contains("impl TapSource for ") && binding.contains("LaneTaps::bind(plan, "),
        "the lanes of `{family}` must describe their rows (TapSource) and bind the shared readers once"
    );
    let owner = owners.concat();
    assert!(
        owner.contains("fn tell(&mut self, event: LaneEvent<'_>)") && owner.contains(".told("),
        "the lanes of `{family}` never hand the shared readers what the lane loop tells"
    );
    assert!(owners.iter().any(|src| closes_lane_taps(src)), "the lanes of `{family}` never close their readers");
    for own in ["begin_with_keys(", "completed_keys(", "DirectStep {", "nic::radar::", "nic::probes::Probes"] {
        assert!(!binding.contains(own) && !owner.contains(own), "the lanes of `{family}` reach past the shared tap interface (`{own}`)");
    }
}

/// Whether code that is not only for tests calls the shared close.
fn closes_lane_taps(src: &str) -> bool {
    let owner = production_code::production(src);
    ["LaneTaps::close(", ".map(LaneTaps::close", ".map_or(Ok(()), LaneTaps::close"].iter().any(|call| {
        let call: Vec<_> = ownership_tokens::tokens(call).into_iter().map(|(token, _)| token).collect();
        owner.windows(call.len()).any(|at| at == call)
    })
}

#[test]
fn lane_tap_close_guard_requires_a_production_call() {
    let missing = r#"
        fn retire(readers: Option<LaneTaps>) {
            drop(readers);
            // readers.map(LaneTaps::close);
            let _ = "readers.map(LaneTaps::close)";
        }
        #[cfg(test)]
        mod tests { fn retire(readers: Option<LaneTaps>) { readers.map(LaneTaps::close); } }
        #[cfg(test)]
        #[test]
        fn close() { LaneTaps::close(readers); }
    "#;
    assert!(!closes_lane_taps(missing));
    assert!(closes_lane_taps(&format!("{missing}\nfn retire_readers() {{ readers.map(LaneTaps::close); }}")));
    assert!(closes_lane_taps("fn retire_readers() { readers.map_or(Ok(()), LaneTaps::close); }"));
}

/// Whatever a test-only attribute stands on is skipped whole, whatever commas and braces its signature has, and
/// nothing behind it is.
#[test]
fn lane_tap_close_guard_skips_whole_test_only_items() {
    const CALL: &str = "readers.map(LaneTaps::close)";
    let decoys = [
        format!("#[cfg(test)] fn close(readers: R) -> Result<(), String> {{ {CALL} }}"),
        format!("#[cfg(test)] fn close<A, B>(readers: R) {{ {CALL}; }}"),
        format!("#[cfg(test)] pub(crate) const fn close<A, B>() -> Result<(A, B), String> where A: Into<B>, B: Of<A, {{ N }}> {{ {CALL} }}"),
        format!("#[cfg(test)] #[allow(dead_code, unused)] pub async unsafe fn close() -> Map<A, B> {{ {CALL} }}"),
        format!("#[test] fn close() -> Result<(), String> {{ {CALL} }}"),
        format!("#[cfg(all(feature = \"x\", test))] fn close() -> Result<(), String> {{ {CALL} }}"),
        format!("#[cfg(test)] impl Of<A, B> for Map<A, B> {{ fn close() {{ {CALL}; }} }}"),
        format!("#[cfg(test)] const CLOSE: Of<A, B> = Of {{ a, b: |readers| {CALL} }};"),
        format!("#[cfg(test)] use a::{{b, c}}; #[cfg(test)] type Of = fn(A, B) -> Result<(), String>; #[cfg(test)] static X: F = |r: Of<A, B>| {CALL};"),
        format!("fn f() {{ #[cfg(test)] let closed: Result<(), String> = if x {{ {CALL} }} else {{ {CALL} }}; }}"),
        format!("fn f() {{ #[cfg(test)] if x {{ a }} else {{ {CALL}; }} }}"),
        format!("fn f() {{ match x {{ #[cfg(test)] A(b, c) => of::<A, B>({CALL}), _ => () }} }}"),
        format!("struct S {{ #[cfg(test)] f: Map<A, B> }} #[cfg(test)] macro_rules! close {{ () => {{ {CALL} }}; }}"),
    ];
    for decoy in &decoys {
        assert!(!closes_lane_taps(decoy), "{decoy}");
        assert!(closes_lane_taps(&format!("{decoy} fn retire() -> Result<(), String> {{ {CALL} }}")), "{decoy}");
    }
    for real in ["#[cfg(any(test, x))] fn close() { CALL; }", "#[cfg(not(test))] fn close() { CALL; }", "struct S { #[cfg(test)] a: Map<A, B>, b: u8 } fn f(#[cfg(test)] a: A, b: B) { CALL; }", "fn f() { #[cfg(test)] assert!(a, b); CALL; }"] {
        assert!(closes_lane_taps(&real.replace("CALL", CALL)), "{real}");
    }
}

/// A live engine runs the shared taps, or every family it loads is pending and refuses a feature
/// at load (`options::untapped_engine` in `load_engine`).
#[test]
fn every_live_engine_runs_the_shared_taps_or_is_pending() {
    let engine_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/engine");
    let live = engines::live_engines(&engine_dir);
    assert!(live.len() >= 4, "expected at least 4 live engines, found {live:?}");
    let pending: BTreeSet<&str> = PENDING.iter().map(|(f, _, _)| pending_module(*f)).collect();
    let loader = fs::read_to_string(engine_dir.join("mod.rs")).expect("read engine/mod.rs");

    for module in live.iter().filter(|m| !engines::over_cards(&engine_dir, m)) {
        let file = engine_dir.join(format!("{module}.rs"));
        let dir = engine_dir.join(module).join("mod.rs");
        let src_path = if file.is_file() { file } else { dir };
        let mut src = fs::read_to_string(&src_path)
            .unwrap_or_else(|e| panic!("live engine `{module}`: read {}: {e}", src_path.display()));
        // and the child modules the engine's file names by path (`#[path = "<module>_x.rs"]`):
        // a path is relative to the directory of the file that names it
        let src_dir = src_path.parent().expect("engine source directory").to_path_buf();
        for child in path_children(&src) {
            let child_path = src_dir.join(&child);
            let text = fs::read_to_string(&child_path)
                .unwrap_or_else(|e| panic!("live engine `{module}`: read {}: {e}", child_path.display()));
            src.push_str(&text);
        }
        if module == "qwen3/direct/engine" {
            // Radar and probes use the committed prefix in the active parity bank.
            // Check both the in-process owner and the queued transport.
            let dir = engine_dir.join("qwen3/direct");
            let nic = fs::read_to_string(dir.join("nic.rs")).expect("Direct DSpine binding");
            let owner = fs::read_to_string(dir.join("runtime.rs")).expect("Direct DSpine owner");
            let link = fs::read_to_string(engine_dir.join("direct_worker/dspine.rs"))
                .expect("Direct DSpine transport");
            assert!(src.contains("runtime::run(") && src.contains("self.ready.tapped"));
            assert!(owner.contains("nic::Hooks::bind(") && owner.contains("nic::Hooks::close"));
            // Only rows that never left a paged cache keep their Radar summaries.
            assert!(owner.contains("self.cache.as_ref().filter(|_| self.layout.long()).map_or_else(InPlace::default, |c| c.in_place(rows))"));
            assert_eq!(owner.matches("t.begin(0, p.insight.clone(), self.in_place(report.reused_tokens))").count(), 2);
            assert!(owner.contains("tap.previous(self.s, 0, pos as u64)?") && owner.contains("overlap_radar(previous_keys.take()"));
            assert!(owner.contains("delivery.finish()") && owner.contains("host.while_delivering("));
            assert!(nic.contains("DirectPlan::select(") && nic.contains("capture_plan(model, lanes)?"));
            assert_on_shared_taps(module, &nic, &[&owner]);
            assert!(owner.contains("c.block(") && link.contains("tap.push(frame)"));
            assert!(owner.contains("nic::bind_host_rows(") && link.contains("Ask::with_decode_capture"));
            continue;
        }
        if module == "direct_worker" {
            let owner = fs::read_to_string(engine_dir.join(module).join("owner.rs")).expect("Direct worker");
            let blocks = fs::read_to_string(engine_dir.join(module).join("dspine.rs")).expect("Direct block protocol");
            assert!(src.contains("DirectPlan::select(") && blocks.contains("tap.push(frame)"));
            assert!(owner.contains("load_with_transport(") && blocks.contains("w.send_frames("));
            let delivery = fs::read_to_string(engine_dir.join(module).join("delivery.rs"))
                .expect("Direct readout delivery");
            let (_, after_probe) = delivery.split_once("pending.finish()?")
                .expect("finish staged probes before handing off the block");
            assert!(after_probe.contains("self.block(ids, drafted, insight)"));
            let live = engine_dir.join("qwen4/direct/multi/live");
            let taps = fs::read_to_string(live.join("taps.rs")).expect("DFlash2 taps");
            let request = fs::read_to_string(live.join("request.rs")).expect("DFlash2 owner");
            assert!(taps.contains("self.active.stage(") && taps.contains("delivery.settle()"));
            assert!(src.contains("Ask::with_decode_capture") && request.contains("capture.step_on_rows("));
            assert_on_shared_taps(module, &taps, &[&taps]);
            assert!(request.contains("host.while_delivering(") && request.contains("host.block("));
            continue;
        }
        if module == "qwen4/direct/decode" {
            // Direct owns the same feature selection and a synchronous bridge.
            // Check the model owner, retained views and decode loop together.
            let dir = engine_dir.join(module);
            let taps = fs::read_to_string(dir.join("taps.rs")).expect("Direct tap binding");
            let step = fs::read_to_string(dir.join("step.rs")).expect("Direct decode step");
            assert!(src.contains("DirectPlan::select(") && src.contains("Schedule::Token"));
            assert!(src.contains("taps::bind(") && step.contains("taps.begin("));
            assert_on_shared_taps(module, &taps, &[&step, &src]);
            continue;
        }
        if module == "embed" {
            // Embedding has no decode step and must reject these features.
            assert!(
                src.contains("nic::options::untapped_reason"),
                "live engine `{module}` ({}) has no decode taps and must reject NIC tap flags via nic::options::untapped_reason",
                src_path.display()
            );
            continue;
        }
        if module == "nemochonk/runtime/engine" {
            // The transport determines whether the reader can bind. The owning
            // rank assembles verified hidden planes before publishing frames.
            let taps = fs::read_to_string(engine_dir.join("nemochonk/cards/direct_stage/insight.rs"))
                .expect("NemoChonk committed readers");
            let (before, _) = src.split_once("direct_stage::spawn_with_readers(").expect("worker launch");
            assert!(before.contains("nic_policy::check_and_note_process_nic_policy("));
            assert!(before.contains("insight::select(") && before.contains("insight::capture("));
            assert!(src.contains("sched.committed_observations = observe"));
            assert!(before.contains("nic_policy.nic_cores_available_for_tools"));
            assert!(taps.contains("if available") && taps.contains("DirectPlan::select("));
            assert!(taps.contains("stock::preflight(") && taps.contains("check_routed_images()"));
            assert!(taps.contains("s.exchange(") && src.contains("sched.reader_rank"));
            assert!(taps.contains("impl TapSource for ") && taps.contains("OneLane::new(Taps::bind("));
            assert!(taps.contains("LaneTaps::bind(") && taps.contains("t.begin(") && taps.contains("t.step("));
            assert!(taps.contains("t.told(") && taps.contains("LaneEvent::Wrote(") && taps.contains("t.close()"));
            assert!(taps.contains("Observation::Commit") && taps.contains("nic.commit("));
            for own in ["begin_with_keys(", "completed_keys(", "DirectStep {", "nic::radar::", "nic::probes::Probes"] {
                assert!(!taps.contains(own), "NemoChonk bypasses the shared tap interface (`{own}`)");
            }
            continue;
        }
        if matches!(module.as_str(), "muse_glimmer/direct/engine" | "muse_glimmer/direct/worker") {
            // One owner behind the engine of this process and the one behind a worker, for one lane
            // and for several.
            let dir = engine_dir.join("muse_glimmer/direct");
            let taps = fs::read_to_string(dir.join("taps.rs")).expect("Direct Muse Glimmer rows");
            let resident = fs::read_to_string(dir.join("runtime.rs")).expect("Direct Muse Glimmer resident");
            let batch = fs::read_to_string(dir.join("batch.rs")).expect("Direct Muse Glimmer lanes");
            assert!(src.contains(if module.ends_with("worker") { "super::descriptor(cfg)?" } else { "super::taps::plan(" }));
            assert_on_shared_taps(module, &taps, &[&resident]);
            assert_on_lane_taps(module, &taps, &[&batch]);
            assert!(resident.contains("taps.prefilled(") && resident.contains("taps.end()"));
            continue;
        }
        if module == "direct_batch_worker/client" {
            // Every family that starts this worker hands it the taps it was asked for. (One that binds none
            // has to refuse them first, with `nic::options::untapped_reason`.)
            let mut callers = 0;
            let mut dirs = vec![engine_dir.clone()];
            while let Some(dir) = dirs.pop() {
                for entry in fs::read_dir(&dir).unwrap() {
                    let path = entry.unwrap().path();
                    if path.is_dir() {
                        dirs.push(path);
                        continue;
                    }
                    let text = fs::read_to_string(&path).unwrap_or_default();
                    if text.contains("direct_batch_worker::start_featured(") {
                        callers += 1;
                        let asked = text.split_once("let features = Features {").and_then(|(_, rest)| rest.split_once('}'));
                        let given = asked.is_some_and(|(fields, _)| fields.split(',').any(|f| matches!(f.trim(), "taps" | "taps: ask")));
                        assert!(given || text.contains("nic::options::untapped_reason("), "{} drops the taps of a request", path.display());
                    }
                }
            }
            assert!(callers >= 5, "found {callers} families behind the worker");
            for (family, binding, owners) in [
                ("gemma4/direct", "taps.rs", &["batch.rs", "runtime.rs"][..]),
                ("qwen3/direct", "batch.rs", &["batch.rs", "runtime.rs"]),
                ("qwen4/direct/multi/live", "lanes/readouts.rs", &["lanes.rs"]),
            ] {
                let read = |file: &str| fs::read_to_string(engine_dir.join(family).join(file)).unwrap_or_else(|e| panic!("{family}: read {file}: {e}"));
                let owners: Vec<String> = owners.iter().map(|file| read(file)).collect();
                assert_on_lane_taps(family, &read(binding), &owners.iter().map(String::as_str).collect::<Vec<_>>());
            }
            continue;
        }
        let tapped = src.contains("insight::Taps");
        if pending.contains(module.as_str()) {
            assert!(!tapped, "live engine `{module}` runs the shared taps: take it off engine::insight::PENDING");
        } else {
            assert!(
                tapped,
                "live engine `{module}` ({}) neither runs the shared step taps (engine::insight::Taps) nor is \
                 listed in engine::insight::PENDING",
                src_path.display()
            );
        }
    }
    for (family, _, _) in PENDING {
        assert!(
            loader.contains(&format!("untapped_engine(ModelFamily::{family:?})")),
            "load_engine does not refuse a feature for pending family {family:?} (options::untapped_engine)"
        );
    }
}

/// The files of the child modules a source names with `#[path = "..."]`.
fn path_children(src: &str) -> Vec<String> {
    src.lines()
        .filter_map(|l| l.trim().strip_prefix("#[path = \""))
        .filter_map(|rest| rest.split('"').next())
        .map(str::to_string)
        .collect()
}
