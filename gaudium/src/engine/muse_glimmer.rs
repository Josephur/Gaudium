//! Muse Glimmer 1.5 (30B dense hybrid-SWA/NoPE multimodal transformer) Direct-SCAL planning,
//! checkpoint inventory, and step-tap metadata.
//!
//! Architecture highlights (`meta-models/Muse-Glimmer-1.5-30B`):
//! - 52 dense layers: 39 local sliding-window (`sliding_window=2048`, RoPE theta=500,000) and
//!   13 global full-attention layers (NoPE, `layer_rope_theta=0`), repeating `[L, L, L, G]`.
//! - GQA 32 Q heads / 2 KV heads (`head_dim=128`), separate `self_attn.gate_proj` (`[4096, 6656]`),
//!   `qk_scale_factor=3.87`, `rms_norm_eps=1e-5`, `post_norm_eps=1e-8`,
//!   `output_multiplier=0.19611613513818404`, `final_logit_softcapping=20.0`.
//! - Up to `1,048,576` (1M) context: because only 13 layers hold global KV with `2` KV heads,
//!   full BF16 weights (~51.89 GiB) + 39 SWA rings (~0.10 GiB) + 13 global 1M BF16 KV caches
//!   (~13.00 GiB) fit comfortably inside 96 GiB HBM on a single Gaudi 2 card.

use crate::core::kv_cache::KvDtype;
use crate::engine::insight::{self as tapl, TapModel, Unit};
use crate::engine::mem_report::MemReport;
use crate::model_spec::{ModelFamily, ModelSpec, MuseGlimmerSpec};
use crate::verified::{align_up, HbmCat};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod direct;
#[cfg(all(feature = "rapid-family", target_os = "linux", target_arch = "x86_64"))]
pub(crate) use direct::rapid;
pub mod vision;

/// Global KV page/chunk granularity for Muse Glimmer Direct-SCAL planning.
pub const MG_KV_CHUNK: u64 = 4096;

/// Fixed block draft width announced by Direct Muse Glimmer loads.
pub(crate) const DIRECT_WIDTH: u64 = 15;

/// Family-owned Direct drafting facts shared between loaded workers and pre-load server planning.
pub(crate) const DIRECT_DRAFTING: crate::engine::shared::spec::DirectDrafting =
    crate::engine::shared::spec::DirectDrafting {
        samples: true,
        multi_lane_width: None,
        fixed_widths: &[("dflash2", &[DIRECT_WIDTH]), ("dfusion", &[DIRECT_WIDTH])],
        beside_widths: None,
    };

fn align256(n: u64) -> u64 {
    align_up(n.max(256), 256)
}

/// Verified geometry extractor for `ModelFamily::MuseGlimmer`.
pub fn require_spec(spec: &ModelSpec) -> Result<&MuseGlimmerSpec, String> {
    if spec.family != ModelFamily::MuseGlimmer {
        return Err(format!("expected MuseGlimmer model, got {:?}", spec.family));
    }
    spec.muse_glimmer
        .as_ref()
        .ok_or_else(|| "Muse Glimmer spec missing muse_glimmer geometry".to_string())
}

/// Step-tap description for the shared insight layer (`engine/insight`).
///
/// Only the 13 global full-attention layers attend over the full context; sliding layers use a
/// 2,048-token ring buffer, so context radar reads global layers (matching Gemma 4's convention).
pub fn tap_model(spec: &ModelSpec) -> Result<TapModel, String> {
    let _mg = require_spec(spec)?;
    let units = spec.n_layers;
    let attention: Vec<u64> = (0..spec.n_layers as usize)
        .filter(|&l| spec.is_full_attention_layer(l))
        .map(|l| l as u64)
        .collect();
    Ok(TapModel {
        family: "Muse Glimmer",
        unit: Unit::Layer,
        units,
        hidden: spec.hidden,
        hidden_stride: crate::verified::nc_bf16_row(spec.hidden),
        hidden_bf16: true,
        default_radar_unit: tapl::default_radar_unit(units, &attention),
        attention_units: attention,
        nkv: spec.n_kv_heads,
        gq: spec.n_heads / spec.n_kv_heads.max(1),
        dh: spec.head_dim,
        query_order: tapl::QueryOrder::HeadGroupRows,
        kv_dtype: spec.kv_dtype,
        kv_chunk: MG_KV_CHUNK,
        hidden_name: |l| format!("L{l}_out"),
        query_name: |l| format!("L{l}_qb"),
        kcache_name: |l| format!("L{l}_kcache"),
        kstep_name: None,
    })
}

/// Itemised Direct-SCAL HBM plan for a Muse Glimmer checkpoint at `max_ctx` positions and
/// `prefill_tile` rows (text decoder weights, SWA rings, global KV caches, RoPE tables, and
/// scratch workspace).
///
/// TODO(rusty-bends-overhaul): prove Muse Glimmer HBM accounting and SWA ring/global KV capacity
/// conservation when re-enabling Bend.
pub fn hbm_plan_report(
    spec: &ModelSpec,
    max_ctx: u64,
    prefill_tile: u64,
) -> Result<(MemReport, u64), String> {
    let mg = require_spec(spec)?;
    let elem_w = if spec.fp8_weights { 1u64 } else { 2u64 };
    // TODO(rusty-bends-overhaul): full layers and rings charge K and V at their respective stored widths.
    let (k_elem, v_elem) = match spec.kv_dtype {
        KvDtype::KvBf16 => (2, if spec.fp8_values { 1 } else { 2 }),
        KvDtype::KvFp8 => (1, 1),
        KvDtype::KvK8v4 => return Err("Muse Glimmer does not store INT4 values".into()),
    };
    let h = spec.hidden;
    let inter = spec.intermediate;
    let q_dim = spec.n_heads * spec.head_dim;
    let kv_dim = spec.n_kv_heads * spec.head_dim;
    let ctx = max_ctx.max(MG_KV_CHUNK);
    let tile = prefill_tile.max(1);
    let ring_rows = mg.sliding_window.saturating_add(tile);

    let mut report = MemReport::new();

    // Embeddings and readout (`tie_word_embeddings == false` on Muse-Glimmer-1.5-30B).
    let embed_bytes = align256(spec.vocab * h * 2);
    report.add(HbmCat::CatWeights, "target-embed", "embed_tokens", embed_bytes);
    if !spec.tie_word_embeddings {
        let lm_elem = if spec.lm_head.is_fp8() { 1u64 } else { 2u64 };
        report.add(
            HbmCat::CatWeights,
            "target-lm-head",
            "lm_head",
            align256(spec.vocab * h * lm_elem),
        );
    }
    report.add(
        HbmCat::CatWeights,
        "target-norms",
        "final_norm",
        align256(h * 2),
    );

    // Per-layer weights and KV caches.
    for l in 0..spec.n_layers as usize {
        // Separate Q, K, V, Gate, and O projections.
        report.add(
            HbmCat::CatWeights,
            "target-attn",
            &format!("L{l}_q_proj"),
            align256(q_dim * h * elem_w),
        );
        report.add(
            HbmCat::CatWeights,
            "target-attn",
            &format!("L{l}_k_proj"),
            align256(kv_dim * h * elem_w),
        );
        report.add(
            HbmCat::CatWeights,
            "target-attn",
            &format!("L{l}_v_proj"),
            align256(kv_dim * h * elem_w),
        );
        report.add(
            HbmCat::CatWeights,
            "target-attn",
            &format!("L{l}_gate_proj"),
            align256(q_dim * h * elem_w),
        );
        report.add(
            HbmCat::CatWeights,
            "target-attn",
            &format!("L{l}_o_proj"),
            align256(h * q_dim * elem_w),
        );

        // SwiGLU MLP: gate_proj, up_proj, down_proj.
        report.add(
            HbmCat::CatWeights,
            "target-mlp",
            &format!("L{l}_mlp_gate"),
            align256(inter * h * elem_w),
        );
        report.add(
            HbmCat::CatWeights,
            "target-mlp",
            &format!("L{l}_mlp_up"),
            align256(inter * h * elem_w),
        );
        report.add(
            HbmCat::CatWeights,
            "target-mlp",
            &format!("L{l}_mlp_down"),
            align256(h * inter * elem_w),
        );

        // Four RMSNorms per layer (input, post_attention, pre_feedforward, post_feedforward).
        report.add(
            HbmCat::CatWeights,
            "target-norms",
            &format!("L{l}_norms"),
            align256(4 * h * 2),
        );

        if spec.is_full_attention_layer(l) {
            report.add(HbmCat::CatKv, "kv-target", &format!("L{l}_kcache"), align256(ctx * kv_dim * k_elem));
            report.add(HbmCat::CatKv, "kv-target", &format!("L{l}_vcache"), align256(ctx * kv_dim * v_elem));
        } else {
            report.add(HbmCat::CatKv, "rings", &format!("L{l}_kring"), align256(ring_rows * kv_dim * k_elem));
            report.add(HbmCat::CatKv, "rings", &format!("L{l}_vring"), align256(ring_rows * kv_dim * v_elem));
        }
    }

    // RoPE cos/sin tables for sliding layers (head_dim floats per position).
    let rope_bytes = align256(ctx * spec.head_dim * 4);
    report.add(HbmCat::CatOther, "rope", "rope_cos", rope_bytes);
    report.add(HbmCat::CatOther, "rope", "rope_sin", rope_bytes);

    // Direct-SCAL prefill / decode activation workspace (hidden + Q/gate + SwiGLU + logits).
    let act_bytes = align256(
        (tile * (4 * h + 2 * q_dim + 2 * kv_dim + 2 * inter) * 2)
            .saturating_add(spec.vocab * 4),
    );
    report.add(HbmCat::CatScratch, "prefill-scratch", "direct_work", act_bytes);

    let total = report.total_bytes();
    Ok((report, total))
}

/// Complete list of required text-decoder safetensors keys for a Muse Glimmer checkpoint
/// (verified against `meta-models/Muse-Glimmer-1.5-30B/model.safetensors.index.json`).
pub fn required_text_weights(spec: &ModelSpec) -> Result<Vec<String>, String> {
    let _mg = require_spec(spec)?;
    let p = &spec.text_prefix;
    let mut keys = Vec::with_capacity(spec.n_layers as usize * 12 + 3);
    keys.push(format!("{p}embed_tokens.weight"));
    keys.push(format!("{p}norm.weight"));
    if !spec.tie_word_embeddings {
        keys.push("lm_head.weight".to_string());
    }
    for l in 0..spec.n_layers {
        let lp = format!("{p}layers.{l}.");
        for suffix in [
            "input_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.gate_proj.weight",
            "self_attn.o_proj.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
            "post_feedforward_layernorm.weight",
        ] {
            keys.push(format!("{lp}{suffix}"));
        }
    }
    Ok(keys)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The `config.json` of the checkpoint.
    pub(crate) fn glimmer_15_config() -> String {
        let mut layer_types = Vec::new();
        let mut rope_thetas = Vec::new();
        for l in 0..52 {
            if (l + 1) % 4 == 0 {
                layer_types.push("\"full_attention\"");
                rope_thetas.push("0");
            } else {
                layer_types.push("\"sliding_attention\"");
                rope_thetas.push("500000.0");
            }
        }
        format!(
            r#"{{
                "architectures": ["MuseGlimmerForConditionalGeneration"],
                "dtype": "bfloat16",
                "image_token_id": 200092,
                "video_token_id": 200091,
                "model_type": "muse_glimmer",
                "out_hidden_size": 6144,
                "projector_hidden_act": "gelu",
                "projector_hidden_size": 4096,
                "text_config": {{
                    "bos_token_id": 200000,
                    "eos_token_id": 200001,
                    "pad_token_id": 200018,
                    "final_logit_softcapping": 20.0,
                    "head_dim": 128,
                    "hidden_activation": "silu",
                    "hidden_size": 6656,
                    "intermediate_size": 19968,
                    "layer_rope_theta": [{}],
                    "layer_types": [{}],
                    "max_position_embeddings": 1048576,
                    "model_type": "muse_glimmer_text",
                    "num_attention_heads": 32,
                    "num_hidden_layers": 52,
                    "num_key_value_heads": 2,
                    "output_multiplier": 0.19611613513818404,
                    "post_norm_eps": 1e-08,
                    "qk_scale_factor": 3.87,
                    "rms_norm_eps": 1e-05,
                    "rope_parameters": {{"rope_theta": 500000.0, "rope_type": "default"}},
                    "sliding_window": 2048,
                    "tie_word_embeddings": false,
                    "vocab_size": 202048
                }},
                "vision_config": {{
                    "hidden_act": "gelu",
                    "hidden_size": 1536,
                    "intermediate_size": 8960,
                    "layer_norm_eps": 1e-05,
                    "max_position_embeddings": 1024,
                    "merge_size": 2,
                    "model_type": "muse_glimmer_vision",
                    "num_attention_heads": 16,
                    "num_hidden_layers": 50,
                    "patch_size": 14,
                    "patch_temporal": 2,
                    "pos_emb_height": 32,
                    "pos_emb_width": 32,
                    "rope_parameters": {{"rope_theta": 10000.0, "rope_type": "default"}},
                    "use_ij_pos_encoding": true,
                    "video_compression_ratio": 4
                }}
            }}"#,
            rope_thetas.join(","),
            layer_types.join(","),
        )
    }

    fn glimmer_15_spec() -> ModelSpec {
        ModelSpec::from_config_json(&glimmer_15_config()).unwrap()
    }

    #[test]
    fn parses_validates_and_plans_1m_context_in_96gb_hbm() {
        let mut spec = glimmer_15_spec();
        assert_eq!(spec.family, ModelFamily::MuseGlimmer);
        assert_eq!(spec.text_prefix, "model.language_model.");
        assert_eq!(spec.qg_dim(), 32 * 128);
        assert_eq!(spec.n_full_attention_layers(), 13);
        let mg = spec.muse_glimmer.as_ref().unwrap();
        assert_eq!(mg.max_position_embeddings, 1_048_576);
        assert_eq!(mg.sliding_window, 2048);
        assert!(mg.layer_uses_rope(0));
        assert!(!mg.layer_uses_rope(3));
        assert!(mg.vision.as_ref().unwrap().use_ij_pos_encoding);
        spec.validate().unwrap();

        let keys = required_text_weights(&spec).unwrap();
        assert_eq!(keys.len(), 52 * 12 + 3);
        assert!(keys.contains(&"model.language_model.layers.0.self_attn.gate_proj.weight".into()));
        assert!(keys.contains(&"lm_head.weight".into()));

        // Full 1M context in BF16 fits on a single 96 GiB Gaudi 2 card (~66 GiB total).
        let (report, total) = hbm_plan_report(&spec, 1_048_576, 512).unwrap();
        assert!(report.matches_plan(total));
        assert!(total < 80 * (1u64 << 30), "1M BF16 plan should fit under 80 GiB, got {total}");
        assert_eq!(report.part_bytes("kv-target"), 13 * 2 * 1_048_576 * 256 * 2);
        for (dtype, mixed, width) in [(KvDtype::KvBf16, true, 3), (KvDtype::KvFp8, false, 2)] {
            spec.kv_dtype = dtype;
            spec.fp8_values = mixed;
            let (smaller, bytes) = hbm_plan_report(&spec, 1_048_576, 512).unwrap();
            assert!(smaller.matches_plan(bytes) && bytes < total);
            for part in ["kv-target", "rings"] {
                assert_eq!(smaller.part_bytes(part) * 4, report.part_bytes(part) * width);
            }
        }
        spec.kv_dtype = KvDtype::KvK8v4;
        assert!(hbm_plan_report(&spec, 1_048_576, 512).is_err());
    }
}
