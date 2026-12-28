//! Every model family reports its device-memory plan through `engine/mem_report.rs` (`AGENTS.md`
//! section 8).
//!
//! This test fails `cargo test` when:
//! 1. A `ModelFamily` variant is added without wiring an itemised `MemReport` check here (an
//!    exhaustive `match` with no wildcard arm fails compilation).
//! 2. Any live engine (`impl GenEngine for ...` under `src/engine/`, excluding `mock.rs` and test
//!    modules) fails to build a `MemReport`, check it against the planned total, log it at load,
//!    and publish it to `LiveReporter`.
//! 3. Any family's itemised `MemReport` misses the verified plan total, leaves any planned buffer
//!    outside every named part (`unclassified`), or produces invalid / inconsistent JSON detail.

#[path = "support/live_engines.rs"]
mod engines;
use std::fs;
use std::path::Path;

use gaudium::engine::gemma4::{self, G4NormMode};
use gaudium::engine::inkling2;
use gaudium::engine::mem_report::{MemReport, UNCLASSIFIED_PART};
use gaudium::engine::qwen3;
use gaudium::engine::qwen3::spec::dflash2::DFlash2Cfg;
use gaudium::engine::qwen4::{self, Q4PlanReportMode};
use gaudium::json::parse_json;
use gaudium::model_spec::{ModelFamily, ModelSpec};
use gaudium::vision::vit::VisionTower;
use gaudium::vision::VisionSpec;

const CAT_KEYS: [&str; 5] = ["weights_gb", "kv_gb", "state_gb", "scratch_gb", "other_gb"];

fn assert_complete_report(label: &str, report: &MemReport, planned_total: u64) {
    assert_eq!(
        report.total_bytes(),
        planned_total,
        "{label}: MemReport total ({}) differs from verified plan total ({planned_total})",
        report.total_bytes()
    );
    assert!(
        report.unclassified().is_empty(),
        "{label}: planned buffer(s) fell outside every named part: {:?}",
        report.unclassified()
    );
    assert_eq!(
        report.part_bytes(UNCLASSIFIED_PART),
        0,
        "{label}: non-zero bytes under `{UNCLASSIFIED_PART}`"
    );
    let totals = report.totals();
    assert_eq!(
        totals.iter().sum::<u64>(),
        planned_total,
        "{label}: category totals do not sum to plan total"
    );

    let detail = parse_json(&report.detail_json())
        .unwrap_or_else(|e| panic!("{label}: invalid detail_json: {e:?}"));
    for (ci, key) in CAT_KEYS.iter().enumerate() {
        let Some(obj) = detail.get(key).and_then(|o| o.as_object()) else {
            assert_eq!(totals[ci], 0, "{label}: non-zero {key} missing from detail_json");
            continue;
        };
        assert!(!obj.is_empty(), "{label}: empty {key} object in detail_json");
        let sum_milli: i64 = obj
            .iter()
            .map(|(_, x)| (x.as_f64().unwrap() * 1000.0).round() as i64)
            .sum();
        let cat_milli = (totals[ci] as f64 / 1e9 * 1000.0).round() as i64;
        assert_eq!(
            sum_milli, cat_milli,
            "{label}: detail_json parts of {key} ({sum_milli}) != category total ({cat_milli})"
        );
    }

    let _ = parse_json(&report.kinds_json())
        .unwrap_or_else(|e| panic!("{label}: invalid kinds_json: {e:?}"));
    let _ = parse_json(&report.sources_json())
        .unwrap_or_else(|e| panic!("{label}: invalid sources_json: {e:?}"));

    let lines = report.log_lines();
    assert!(
        lines.first().is_some_and(|l| l.starts_with("HBM plan by part:")),
        "{label}: log_lines missing header: {lines:?}"
    );
    assert!(
        lines.len() >= 3,
        "{label}: log_lines too short to list parts: {lines:?}"
    );
}

fn qwen3_dense_spec() -> ModelSpec {
    ModelSpec::from_config_json(
        r#"{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "hidden_size": 4096,
            "intermediate_size": 12288,
            "num_hidden_layers": 2,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 151936,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "tie_word_embeddings": false
        }"#,
    )
    .unwrap()
}

fn qwen3_moe_spec() -> ModelSpec {
    ModelSpec::from_config_json(
        r#"{
            "model_type": "qwen3_moe",
            "architectures": ["Qwen3MoeForCausalLM"],
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "moe_intermediate_size": 768,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 2,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "vocab_size": 151936,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "tie_word_embeddings": false
        }"#,
    )
    .unwrap()
}

fn qwen35_dense_spec() -> ModelSpec {
    ModelSpec::from_config_json(
        r#"{
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 5120,
                "intermediate_size": 17408,
                "num_hidden_layers": 4,
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "vocab_size": 248320,
                "rms_norm_eps": 1e-6,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 48,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "full_attention_interval": 4,
                "rope_parameters": { "rope_theta": 10000000.0, "partial_rotary_factor": 0.25 }
            }
        }"#,
    )
    .unwrap()
}

fn qwen35_moe_spec() -> ModelSpec {
    ModelSpec::from_config_json(
        r#"{
            "model_type": "qwen3_5_moe",
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "hidden_size": 2048,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "num_hidden_layers": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "vocab_size": 248320,
                "rms_norm_eps": 1e-6,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "full_attention_interval": 4,
                "rope_parameters": { "rope_theta": 10000000.0, "partial_rotary_factor": 0.25 }
            }
        }"#,
    )
    .unwrap()
}

fn qwen4_moe_spec() -> ModelSpec {
    let mut s = ModelSpec::from_config_json(
        r#"{
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 2048,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "num_experts": 16,
                "num_experts_per_tok": 4,
                "num_hidden_layers": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "vocab_size": 248320,
                "rms_norm_eps": 1e-6,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "full_attention_interval": 4,
                "hc_count": 4,
                "hc_lowrank": 64,
                "ple_embed_dim": 512,
                "ple_ngram_size": 2,
                "ple_heads_per_ngram": 4,
                "ple_vocab_size": 65536,
                "ple_conv_kernel_size": 2,
                "ple_conv_dilation": 1,
                "ple_layer_ids": [1, 3],
                "indexer_n_heads": 4,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 128,
                "indexer_compress_ratio": 16,
                "indexer_top_k": 32,
                "mtp_num_hidden_layers": 1,
                "rope_parameters": { "rope_theta": 10000000.0, "partial_rotary_factor": 0.25 }
            }
        }"#,
    )
    .unwrap();
    if let Some(q) = s.qwen4.as_mut() {
        q.mtp_num_hidden_layers = 1;
        q.mtp_rope_theta = s.rope_theta;
    }
    s
}

fn qwen4_dflash2_cfg(nvd: u64) -> DFlash2Cfg {
    let mut dc = DFlash2Cfg::from_json(
        r#"{
          "architectures": ["DFlash2DraftModel"], "is_causal": true,
          "hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 2,
          "intermediate_size": 6144, "num_attention_heads": 16, "num_key_value_heads": 2,
          "head_dim": 128, "rms_norm_eps": 1e-06, "sliding_window": 2048,
          "use_sliding_window": true,
          "layer_types": ["sliding_attention", "sliding_attention"],
          "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
          "dflash_config": {
            "block_size": 8, "target_layer_ids": [0, 1, 2], "mask_token_id": 248077,
            "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256,
            "selector_top_k": 16
          }
        }"#,
    )
    .unwrap();
    dc.nvd = nvd;
    dc
}

fn qwen4_vision_tower(hidden: u64) -> VisionTower {
    let cfg = format!(
        r#"{{
      "architectures": ["Qwen4MoeForConditionalGeneration"],
      "model_type": "qwen4_moe",
      "image_token_id": 248056,
      "video_token_id": 248057,
      "vision_start_token_id": 248053,
      "vision_end_token_id": 248054,
      "text_config": {{
        "rope_parameters": {{
          "mrope_interleaved": true,
          "mrope_section": [11, 11, 10],
          "partial_rotary_factor": 0.25,
          "rope_theta": 10000000
        }}
      }},
      "vision_config": {{
        "deepstack_visual_indexes": [],
        "depth": 2,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 1152,
        "in_channels": 3,
        "intermediate_size": 4304,
        "num_heads": 16,
        "num_position_embeddings": 2304,
        "out_hidden_size": {hidden},
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2
      }}
    }}"#
    );
    let vs = VisionSpec::from_json(&cfg, None).unwrap();
    VisionTower::plan(vs, hidden, 1024, 2048, &[1024]).unwrap()
}

fn gemma4_spec(ple: bool, fp8: bool) -> ModelSpec {
    let tc = if ple {
        r#""hidden_size": 1536, "intermediate_size": 6144, "num_attention_heads": 8,
           "num_key_value_heads": 1, "num_global_key_value_heads": null, "sliding_window": 512,
           "attention_k_eq_v": false, "hidden_size_per_layer_input": 256,
           "vocab_size_per_layer_input": 262144, "num_kv_shared_layers": 2,
           "use_double_wide_mlp": true"#
    } else {
        r#""hidden_size": 3840, "intermediate_size": 15360, "num_attention_heads": 16,
           "num_key_value_heads": 8, "num_global_key_value_heads": 2, "sliding_window": 1024,
           "attention_k_eq_v": true, "hidden_size_per_layer_input": 0,
           "num_kv_shared_layers": 0, "use_double_wide_mlp": false"#
    };
    let json = format!(
        r#"{{
          "architectures": ["Gemma4ForConditionalGeneration"],
          "model_type": "gemma4",
          "tie_word_embeddings": true,
          "eos_token_id": [1, 106],
          "text_config": {{
            "model_type": "gemma4_text",
            "vocab_size": 262144, "num_hidden_layers": 4,
            "head_dim": 256, "global_head_dim": 512, "final_logit_softcapping": 30.0,
            "rms_norm_eps": 1e-06,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
            "rope_parameters": {{
                "sliding_attention": {{"rope_theta": 10000.0, "rope_type": "default"}},
                "full_attention": {{"rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 0.25}}
            }},
            {tc}
          }}
        }}"#
    );
    let mut spec = ModelSpec::from_config_json(&json).unwrap();
    spec.fp8_weights = fp8;
    spec
}

fn inkling2_spec() -> ModelSpec {
    let local: Vec<String> = (0..24u32)
        .filter(|l| (l + 1) % 6 != 0)
        .map(|l| l.to_string())
        .collect();
    let json = format!(
        r#"{{"architectures":["Inkling2LoopForConditionalGeneration"],"model_type":"inkling2_loop","eos_token_id":200006,
        "text_config":{{"model_type":"inkling2_loop_text","hidden_size":2304,"num_hidden_layers":24,"vocab_size":201024,
        "num_attention_heads":24,"num_key_value_heads":8,"head_dim":128,"d_rel":16,"rel_extent":1024,"log_scaling_n_floor":8192,
        "log_scaling_alpha":0.1,"rms_norm_eps":1e-06,"qk_l2_clip_threshold":22.627416997969522,"rel_l2_clip_threshold":8.0,
        "local_layer_ids":[{}],"sconv_kernel_size":4,"unpadded_vocab_size":200058,"final_logit_softcapping":30.0,
        "sliding_window_size":1024,"n_layers_per_attn_res_block":6,"n_routed_experts":128,"num_experts_per_tok":8,
        "intermediate_size":1152,"mlp_gate_softcap":4.0,"mlp_up_softcap":25.0,"route_scale":8.0,
        "loop_config":{{"core_start":6,"core_end":18,"num_passes":3,"gate_rank":64}}}}}}"#,
        local.join(",")
    );
    ModelSpec::from_config_json(&json).unwrap()
}

/// Every `ModelFamily` variant is listed here with no wildcard arm: adding a new model family is a
/// compile error until its itemised `MemReport` is wired up and verified here.
const ALL_FAMILIES: &[ModelFamily] = &[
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

#[test]
fn every_model_family_has_an_itemised_mem_report() {
    for &family in ALL_FAMILIES {
        match family {
            ModelFamily::Qwen3 => {
                let spec = qwen3_dense_spec();
                assert_eq!(spec.family, family);
                let (report, total) = qwen3::hbm_plan_report(&spec, 4096, 64).unwrap();
                assert_complete_report("Qwen3", &report, total);
                assert!(report.part_bytes("target-mlp") > 0);
                assert!(report.part_bytes("kv-target") > 0);
                assert!(report.part_bytes("arena") > 0);
            }
            ModelFamily::Qwen3Moe => {
                let mut spec = qwen3_moe_spec();
                assert_eq!(spec.family, family);
                spec.moe_routed = true;
                let (report, total) = qwen3::hbm_plan_report(&spec, 4096, 64).unwrap();
                assert_complete_report("Qwen3Moe", &report, total);
                assert!(report.part_bytes("target-moe") > 0);
                assert!(report.part_bytes("arena") > 0);
            }
            ModelFamily::Qwen35Dense => {
                let mut spec = qwen35_dense_spec();
                assert_eq!(spec.family, family);
                let (report, total) = qwen3::hbm_plan_report(&spec, 4096, 64).unwrap();
                assert_complete_report("Qwen35Dense BF16", &report, total);
                assert!(report.part_bytes("target-deltanet") > 0);
                assert!(report.part_bytes("rings") > 0);
                assert!(report.part_bytes("arena") > 0);
                assert!(report.part_bytes("prefill") > 0);
                spec.fp8_weights = true;
                let (report_fp8, total_fp8) = qwen3::hbm_plan_report(&spec, 4096, 64).unwrap();
                assert_complete_report("Qwen35Dense FP8", &report_fp8, total_fp8);
                assert!(report_fp8.part_bytes("target-scales") > 0);
                assert!(report_fp8.part_bytes("arena") > 0);

                // Multi-lane vision: extra lanes account for batched step activations/IO plus
                // per-lane decoder M-RoPE tables (`rope_c` + `rope_s`) under `"lanes"`.
                let spec_vl = qwen35_dense_spec();
                let tower = qwen4_vision_tower(spec_vl.hidden);
                let (report_vl, total_vl) =
                    qwen3::hbm_plan_report_vision_lanes(&spec_vl, 4096, 64, &tower, 4).unwrap();
                assert_complete_report("Qwen35Dense vision lanes", &report_vl, total_vl);
                assert!(report_vl.part_bytes("vision") > 0);
                let each_rope = gaudium::verified::ln_lane_buf_bytes(128 * 4096 * 4);
                let rope_tables = 3 * 2 * each_rope;
                assert!(
                    report_vl.part_bytes("lanes") > rope_tables,
                    "expected lanes part ({}) to cover batched acts plus {rope_tables} of per-lane RoPE tables",
                    report_vl.part_bytes("lanes")
                );
                let live =
                    gaudium::live_report::LiveReporter::in_memory("gaudium-rust", "v0.1", "engine");
                report_vl.log_plan();
                report_vl.publish_live(&live);
            }
            ModelFamily::Qwen35Moe => {
                let mut spec = qwen35_moe_spec();
                assert_eq!(spec.family, family);
                spec.moe_routed = true;
                let (report, total) = qwen3::hbm_plan_report(&spec, 4096, 64).unwrap();
                assert_complete_report("Qwen35Moe", &report, total);
                assert!(report.part_bytes("target-moe") > 0);
                assert!(report.part_bytes("rings") > 0);
                assert!(report.part_bytes("arena") > 0);

                // Mixed-precision AutoRound sub-4-bit (2/3/4-bit) routed experts, including
                // packed codes (`AQ12`/`AQ3`), group scales (`AS12`/`AS3`), zero points
                // (`AZ12`/`AZ3`), BF16 prefill staging (`MS_EW12`/`MS_EW3`), and hot BF16 slots.
                let mut ar_spec = ModelSpec::from_config_json(
                    r#"{
                        "model_type": "qwen3_5_moe",
                        "quantization_config": {
                            "quant_method": "auto-round",
                            "bits": 3,
                            "group_size": 64,
                            "sym": true,
                            "extra_config": {
                                "layers.0": {"bits": 4, "group_size": 64},
                                "layers.1.mlp.experts.gate_proj": {"bits": 2, "group_size": 32},
                                "layers.1.mlp.experts.up_proj": {"bits": 2, "group_size": 32},
                                "layers.2": {"bits": 2, "group_size": 32},
                                "layers.3": {"bits": 4, "group_size": 64}
                            }
                        },
                        "text_config": {
                            "model_type": "qwen3_5_moe_text",
                            "hidden_size": 2048,
                            "moe_intermediate_size": 512,
                            "shared_expert_intermediate_size": 512,
                            "num_experts": 256,
                            "num_experts_per_tok": 8,
                            "num_hidden_layers": 4,
                            "num_attention_heads": 16,
                            "num_key_value_heads": 2,
                            "head_dim": 256,
                            "vocab_size": 248320,
                            "rms_norm_eps": 1e-6,
                            "linear_num_key_heads": 16,
                            "linear_num_value_heads": 32,
                            "linear_key_head_dim": 128,
                            "linear_value_head_dim": 128,
                            "linear_conv_kernel_dim": 4,
                            "full_attention_interval": 4,
                            "rope_parameters": { "rope_theta": 10000000.0, "partial_rotary_factor": 0.25 }
                        }
                    }"#,
                )
                .unwrap();
                ar_spec.moe_routed = true;
                let ar_plan = gaudium::engine::moe_autoround::ArPlan::build(
                    &ar_spec,
                    4u64 << 30,
                    1,
                    true,
                )
                .unwrap()
                .expect("AutoRound plan expected");
                assert!(ar_plan.hot > 0, "expected hot slots under 4 GiB budget for 4 layers");
                ar_spec.autoround_plan = Some(ar_plan);
                let (ar_report, ar_total) = qwen3::hbm_plan_report(&ar_spec, 4096, 64).unwrap();
                assert_complete_report("Qwen35Moe AutoRound", &ar_report, ar_total);
                assert!(ar_report.part_bytes("target-moe") > 0);
                assert!(ar_report.part_bytes("target-scales") > 0);
                assert!(
                    ar_report.part_bytes("target-moe") < report.part_bytes("target-moe"),
                    "mixed-bit AutoRound should shrink target-moe HBM vs BF16"
                );
            }
            ModelFamily::Qwen4Moe => {
                let mut spec = qwen4_moe_spec();
                assert_eq!(spec.family, family);
                spec.moe_routed = true;
                let (report, total) = qwen4::hbm_plan_report(&spec, 4096, 64).unwrap();
                assert_complete_report("Qwen4Moe routed", &report, total);
                assert!(report.part_bytes("target-hc") > 0);
                assert!(report.part_bytes("target-ple") > 0);
                assert!(report.part_bytes("target-qsa") > 0);
                assert!(report.part_bytes("target-moe") > 0);
                assert!(report.part_bytes("kv-indexer") > 0);
                assert!(report.part_bytes("ple-state") > 0);
                assert!(report.part_bytes("prefill") > 0);

                // Vision tower alone
                let tower = qwen4_vision_tower(spec.hidden);
                let (report_vis, total_vis) = qwen4::hbm_plan_report_with(
                    &spec,
                    4096,
                    64,
                    Q4PlanReportMode::Plain,
                    Some(&tower),
                )
                .unwrap();
                assert_complete_report("Qwen4Moe vision", &report_vis, total_vis);
                assert!(report_vis.part_bytes("vision") > 0);

                // Native MTP head (`--spec mtp`), with draft vocab + recursive drafts + vision
                let (report_mtp, total_mtp) = qwen4::hbm_plan_report_with(
                    &spec,
                    4096,
                    64,
                    Q4PlanReportMode::Mtp {
                        widths: &[1, 2],
                        nvd: 98_304,
                    },
                    Some(&tower),
                )
                .unwrap();
                assert_complete_report("Qwen4Moe mtp+vision", &report_mtp, total_mtp);
                assert!(report_mtp.part_bytes("mtp") > 0);
                assert!(report_mtp.part_bytes("kv-mtp") > 0);
                assert!(report_mtp.part_bytes("verify") > 0);
                assert!(report_mtp.part_bytes("vision") > 0);
                assert_eq!(report_mtp.part_bytes("drafter"), 0);

                // Native MTP head (`--spec mtp`, full vocab, K=1, no vision)
                let (report_mtp1, total_mtp1) = qwen4::hbm_plan_report_with(
                    &spec,
                    4096,
                    64,
                    Q4PlanReportMode::Mtp {
                        widths: &[1],
                        nvd: 0,
                    },
                    None,
                )
                .unwrap();
                assert_complete_report("Qwen4Moe mtp K=1", &report_mtp1, total_mtp1);
                assert!(report_mtp1.part_bytes("mtp") > 0);
                assert!(report_mtp1.part_bytes("kv-mtp") > 0);
                assert_eq!(report_mtp1.part_bytes("drafter"), 0);

                // DFlash2 + MTP gate (`--spec dflash2 --mtp-gate`) + vision tower
                let dc = qwen4_dflash2_cfg(98_304);
                let (report_gate, total_gate) = qwen4::hbm_plan_report_with(
                    &spec,
                    4096,
                    64,
                    Q4PlanReportMode::DFlash2 {
                        dc: &dc,
                        widths: &[1, 3],
                        mtp_gate: true,
                    },
                    Some(&tower),
                )
                .unwrap();
                assert_complete_report(
                    "Qwen4Moe dflash2+mtpgate+vision",
                    &report_gate,
                    total_gate,
                );
                assert!(report_gate.part_bytes("drafter") > 0);
                assert!(report_gate.part_bytes("kv-drafter") > 0);
                assert!(report_gate.part_bytes("mtp") > 0);
                assert!(report_gate.part_bytes("kv-mtp") > 0);
                assert!(report_gate.part_bytes("vision") > 0);
                assert!(report_gate.part_bytes("verify") > 0);

                // Wave MME BF16 routed-MoE (`--mme-firmware`) + DFlash2 + vision tower
                let (report_mmew, total_mmew) = qwen4::hbm_plan_report_mme_wave(
                    &spec,
                    4096,
                    64,
                    Q4PlanReportMode::DFlash2 {
                        dc: &dc,
                        widths: &[1, 3],
                        mtp_gate: false,
                    },
                    Some(&tower),
                )
                .unwrap();
                assert_complete_report(
                    "Qwen4Moe mme-wave+dflash2+vision",
                    &report_mmew,
                    total_mmew,
                );
                assert!(report_mmew.part_bytes("mme-wave") > 0);
                assert!(report_mmew.part_bytes("target-moe") > 0);

                spec.moe_routed = false;
                let (report_dense, total_dense) = qwen4::hbm_plan_report(&spec, 4096, 64).unwrap();
                assert_complete_report("Qwen4Moe dense", &report_dense, total_dense);
            }
            ModelFamily::Gemma4 => {
                for (label, ple, fp8, norm) in [
                    ("Gemma4 E2B PLE", true, false, G4NormMode::Tile),
                    ("Gemma4 12B BF16", false, false, G4NormMode::Vendor),
                    ("Gemma4 12B FP8", false, true, G4NormMode::Row),
                ] {
                    let spec = gemma4_spec(ple, fp8);
                    assert_eq!(spec.family, family);
                    let (report, total) = gemma4::hbm_plan_report(&spec, 4096, 64, norm).unwrap();
                    assert_complete_report(label, &report, total);
                    assert!(report.part_bytes("target-mlp") > 0);
                    assert!(report.part_bytes("rings") > 0);
                    assert!(report.part_bytes("kv-target") > 0);
                    assert!(report.part_bytes("prefill-scratch") > 0);
                    if ple {
                        assert!(report.part_bytes("ple") > 0);
                        assert!(report.part_bytes("target-ple") > 0);
                    }
                    if fp8 {
                        assert!(report.part_bytes("target-scales") > 0);
                    }
                }
            }
            ModelFamily::Gemma4Assistant => {
                // Drafter-only checkpoint (loaded inside `Gemma4Engine` as a drafter, not a
                // standalone engine in `load_engine`). Covered by `gemma4::tests`.
            }
            ModelFamily::Inkling2 => {
                let spec = inkling2_spec();
                assert_eq!(spec.family, family);
                let (report, total) = inkling2::hbm_plan_report(&spec, 4096, 64).unwrap();
                assert_complete_report("Inkling2", &report, total);
                assert!(report.part_bytes("target-moe") > 0);
                assert!(report.part_bytes("target-gates") > 0);
                assert!(report.part_bytes("rings") > 0);
                assert!(report.part_bytes("conv-rings") > 0);
                assert!(report.part_bytes("kv-target") > 0);
                assert!(report.part_bytes("prefill-scratch") > 0);
            }
            ModelFamily::MuseGlimmer => {
                let spec = ModelSpec::from_config_json(
                    r#"{"architectures":["MuseGlimmerForConditionalGeneration"],"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text","hidden_size":6656,"intermediate_size":19968,"vocab_size":202048,"num_hidden_layers":4,"num_attention_heads":32,"num_key_value_heads":2,"head_dim":128,"sliding_window":2048,"max_position_embeddings":1048576,"layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention"],"layer_rope_theta":[500000.0,500000.0,500000.0,0],"qk_scale_factor":3.87,"output_multiplier":0.19611613513818404,"final_logit_softcapping":20.0,"tie_word_embeddings":false}}"#,
                )
                .unwrap();
                assert_eq!(spec.family, family);
                let (report, total) =
                    gaudium::engine::muse_glimmer::hbm_plan_report(&spec, 4096, 64).unwrap();
                assert_complete_report("MuseGlimmer", &report, total);
                assert!(report.part_bytes("target-embed") > 0);
                assert!(report.part_bytes("target-lm-head") > 0);
                assert!(report.part_bytes("target-attn") > 0);
                assert!(report.part_bytes("target-mlp") > 0);
                assert!(report.part_bytes("rings") > 0);
                assert!(report.part_bytes("kv-target") > 0);
                assert!(report.part_bytes("prefill-scratch") > 0);
            }
            ModelFamily::NemoChonk => {
                let spec = ModelSpec::from_config_json(
                    r#"{"dim":256,"n_layers":7,"head_dim":256,"hidden_dim":512,"n_heads":4,"n_kv_heads":1,"rope_theta":10000.0,"norm_eps":1e-05,"vocab_size":1024,"tied_embeddings":false,"max_position_embeddings":4096,"ragged_attention":null,"nope":"nope","softmax_tanh_gating":null,"llama_4_scaling":null,"q_lora_rank":null,"qk_rope_head_dim":null,"qk_nope_head_dim":null,"kv_lora_rank":null,"v_head_dim":null,"ssmax_scaling":false,"lerope":false,"dsa":{"topk":64,"n_heads":4,"head_dim":128,"rope_head_dim":0,"match_nope":true,"ssmax_scaling":false,"norm_eps":1e-06,"sharing":"off,off,off,full,off,off,off","fp8_indexer":true,"fp8_kv_cache":true},"yarn":null,"kv_sharing":null,"moe":{"expert_parallel":1,"expert_model_parallel":1,"route_every_n":1,"first_k_dense_replace":0,"num_experts":4,"num_experts_per_tok":2,"num_expert_groups":1,"num_expert_groups_per_tok":1,"routed_scale":3.16,"expert_hidden_dim":128,"num_shared_experts":1,"expert_latent_dim":64,"expert_latent_rms_norm":true,"shortcut_moe_pos1":true,"experts_fake_quant":"mxfp4","renorm_strategy":"NORMALIZED_SIGMOID","use_load_balancing_bias":true,"router_bias_space":"score"},"hybrid_layer_pattern":"M-M*EME","layer_naming_convention":"megatron","ffn_type":"squared_relu","squared_relu_tanh_clamp_scale":16.0,"unemb_logits_in_fp32":true,"gdp":{"n_qk_heads":4,"n_v_heads":4,"qk_head_dim":64,"v_head_dim":32,"conv_kernel_size":4,"output_gate":"mamba2","decay":{"activation":"softplus","lower_bound":null},"num_householder":3},"residual":{"residual_discount":null,"wide_residual":{"num_residuals":3,"wide_embedding":false,"write_init_scale":0.01,"retention":{"init":0.999,"max_forget":0.1}}},"converted":{"PackMxfp4RoutedExperts":true}}"#,
                )
                .unwrap();
                assert_eq!(spec.family, family);
                let (report, total) =
                    gaudium::engine::nemochonk::hbm_plan_report(&spec, 4096, 1).unwrap();
                assert_complete_report("NemoChonk", &report, total);
                assert!(report.part_bytes("target-embed") > 0);
                assert!(report.part_bytes("target-lm-head") > 0);
                assert!(report.part_bytes("target-attn") > 0);
                assert!(report.part_bytes("target-mlp") > 0);
                assert!(report.part_bytes("kv-target") > 0);
                assert!(report.part_bytes("gdp-state") > 0);
                assert!(report.part_bytes("prefill-scratch") > 0);
            }
        }
    }
}

/// Scans `gaudium/src/engine/` for every non-mock `impl GenEngine for <Type>` and verifies that
/// the engine's source builds `MemReport`, checks it against the plan, logs it, and publishes it
/// to `LiveReporter`.
#[test]
fn every_live_engine_wires_mem_report_into_load() {
    let engine_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/engine");
    let live_engines = engines::live_engines(&engine_dir);
    assert!(
        live_engines.len() >= 4,
        "expected at least 4 live engines (qwen3, gemma4, inkling2, qwen4), found {live_engines:?}"
    );

    for module in live_engines.iter().filter(|m| !engines::over_cards(&engine_dir, m)) {
        let candidate_file = engine_dir.join(format!("{module}.rs"));
        let candidate_dir = engine_dir.join(module).join("mod.rs");
        let src_path = if candidate_file.is_file() {
            candidate_file
        } else if candidate_dir.is_file() {
            candidate_dir
        } else {
            panic!("could not locate source file for live engine module `{module}`");
        };
        let src = fs::read_to_string(&src_path).expect("read engine module");

        assert!(
            src.contains("MemReport"),
            "live engine `{module}` ({}) does not build a MemReport (AGENTS.md section 8)",
            src_path.display()
        );
        assert!(
            src.contains("matches_plan(") || src.contains("mem_report.total_bytes() =="),
            "live engine `{module}` ({}) does not verify MemReport total against the plan total",
            src_path.display()
        );
        assert!(
            src.contains("log_plan(") || src.contains("mem_report.log_lines()"),
            "live engine `{module}` ({}) does not log the itemised MemReport at load",
            src_path.display()
        );
        // A routed batch worker checks the child's actual ledger against
        // its plan. Only the device opener may publish that plan. Check
        // both ends so the service cannot mask a missing child report.
        let publisher = match module.as_str() {
            // (the parent's side of the worker: the worker's side opens, in the root of the folder)
            "direct_batch_worker/client" => {
                assert!(src.contains("proxy.ledger == mem_report.totals()"));
                let root = fs::read_to_string(engine_dir.join("direct_batch_worker/mod.rs")).unwrap();
                assert!(root.contains("S::open_with_parent("));
                // The lanes of both live in a one-lane load, which opens the card for them.
                for (family, opener, open, reports) in [
                    ("qwen3", "runtime.rs", "engine::serve_lanes(", ["LiveReporter::for_active_device(", "engine::publish(&report, &live)"]),
                    ("qwen4", "multi/live/lanes.rs", "lanes::serve(", ["LiveReporter::for_active_device(", "setup.report.publish_live(&live)"]),
                ] {
                    let dir = engine_dir.join(family).join("direct");
                    let adapter = fs::read_to_string(dir.join("batch_worker.rs")).unwrap();
                    // (lanes that draft name their widths beside the grant)
                    assert!(["start_with_grant(", "start_featured("].iter().any(|f| adapter.contains(&format!("direct_batch_worker::{f}"))));
                    assert!(adapter.contains(open));
                    let opener = fs::read_to_string(dir.join(opener)).unwrap();
                    assert!(reports.iter().all(|r| opener.contains(r)), "{family} must report in the opener");
                }
                let lanes = fs::read_to_string(engine_dir.join("qwen3/direct/engine.rs")).unwrap();
                assert!(lanes.contains("runtime::Work::Lanes") && lanes.contains("report.publish_live(live)"));
                let owner = fs::read_to_string(engine_dir.join("direct_owner.rs")).unwrap();
                assert!(owner.contains("LiveReporter::for_active_device("));
                assert!(owner.contains("report.publish_live(&live)"));
                continue;
            }
            "muse_glimmer/direct/worker" => {
                assert!(src.contains("super::engine::load_owner("));
                let single = fs::read_to_string(engine_dir.join("muse_glimmer/direct/engine.rs")).unwrap();
                assert!(single.contains("mem_report.publish_live(&live)"));
                Some(("muse_glimmer/direct/batch.rs", "BatchLaneServer::load_with_parent"))
            }
            _ => None,
        };
        if let Some((batch, open)) = publisher {
            assert!(src.contains(open), "{module} must open its batch owner");
            assert!(src.contains("proxy.ledger == mem_report.totals()"), "{module} ledger unchecked");
            let batch = fs::read_to_string(engine_dir.join(batch)).unwrap();
            assert!(batch.contains("direct_owner::Owner::open("), "{module} must report in the opener");
            let owner = fs::read_to_string(engine_dir.join("direct_owner.rs")).unwrap();
            assert!(owner.contains("LiveReporter::for_active_device("));
            assert!(owner.contains("report.publish_live(&live)"));
            continue;
        }
        assert!(
            src.contains("publish_live(")
                || (src.contains("set_hbm_detail(")
                    && src.contains("set_hbm_kinds(")
                    && src.contains("set_sources(")),
            "live engine `{module}` ({}) does not publish MemReport to LiveReporter",
            src_path.display()
        );
    }
}
