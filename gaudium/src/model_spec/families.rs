//! Per-family checkpoint spec detection and sub-spec parsers (Inkling 2, Qwen4, Muse Glimmer,
//! Gemma 4, and NemoChonk `params.json`).

use crate::json::JsonValue;

use super::helpers::{
    bool_field, checked_layers, f64_field, i32_field, str_field, u64_field, unknown_family,
};
use super::types::{
    Gemma4Spec, Inkling2Spec, MiniCpmOSpec, ModelFamily, ModelSpec, MoeSlots, MuseGlimmerSpec,
    MuseGlimmerVisionSpec, PoolingType, Qwen4Spec, SpecError,
};

pub(super) fn detect_family(
    architecture: &str,
    model_type: &str,
    text_model_type: &str,
    tc: &JsonValue,
) -> Result<ModelFamily, SpecError> {
    if architecture.contains("Inkling2")
        || model_type.starts_with("inkling2")
        || text_model_type.starts_with("inkling2")
    {
        Ok(ModelFamily::Inkling2)
    } else if architecture.contains("MuseGlimmer")
        || model_type == "muse_glimmer"
        || text_model_type == "muse_glimmer_text"
    {
        Ok(ModelFamily::MuseGlimmer)
    } else if architecture.contains("Gemma4Assistant") || model_type == "gemma4_assistant" {
        Ok(ModelFamily::Gemma4Assistant)
    } else if architecture.contains("Gemma4")
        || model_type.starts_with("gemma4")
        || text_model_type.starts_with("gemma4")
    {
        Ok(ModelFamily::Gemma4)
    } else if architecture.contains("Qwen4Moe")
        || architecture.contains("Qwen4Exp")
        || model_type == "qwen4_moe"
        || text_model_type == "qwen4_moe_text"
        || model_type == "qwen4_exp"
        || text_model_type == "qwen4_exp_text"
    {
        Ok(ModelFamily::Qwen4Moe)
    } else if architecture.contains("Qwen3_5Moe")
        || text_model_type == "qwen3_5_moe_text"
        || model_type == "qwen3_5_moe"
    {
        Ok(ModelFamily::Qwen35Moe)
    } else if architecture.contains("Qwen3Moe")
        || model_type == "qwen3_moe"
        || text_model_type == "qwen3_moe"
    {
        Ok(ModelFamily::Qwen3Moe)
    } else if u64_field(tc, "num_experts") > 0 {
        // an unnamed MoE checkpoint: the hybrid trunk declares linear-attention heads
        if u64_field(tc, "linear_num_key_heads") > 0 {
            Ok(ModelFamily::Qwen35Moe)
        } else {
            Ok(ModelFamily::Qwen3Moe)
        }
    } else if architecture.contains("Qwen3_5")
        || text_model_type == "qwen3_5_text"
        || u64_field(tc, "linear_num_key_heads") > 0
    {
        Ok(ModelFamily::Qwen35Dense)
    } else if architecture.contains("Qwen3")
        || model_type == "qwen3"
        || model_type == "qwen3vl"
        || model_type == "qwen3_vl"
    {
        Ok(ModelFamily::Qwen3)
    } else {
        Err(unknown_family(architecture, model_type))
    }
}

/// Rows of the vocabulary matrices on the card of a model with `tokens` tokens. The kernels of
/// the Qwen3 engine read them in blocks of 128, so its families get whole blocks: the rows a
/// checkpoint does not have are zeros ([`ModelSpec::tokens`]). Every other family keeps its count,
/// and its own rule for it.
// TODO(proof #1217): the rows are whole blocks of 128, at least the tokens and fewer than 128 more.
pub(super) fn vocab_rows(family: ModelFamily, tokens: u64) -> u64 {
    match family {
        ModelFamily::Qwen3 | ModelFamily::Qwen3Moe | ModelFamily::Qwen35Dense | ModelFamily::Qwen35Moe => {
            crate::decisions::align128(tokens)
        }
        _ => tokens,
    }
}

/// A MiniCPM-o file (`model_type: minicpmo`): a text decoder of another family with a picture
/// encoder, an audio encoder and a speech decoder around it.
pub(super) fn is_minicpm_o(model_type: &str) -> bool {
    model_type == "minicpmo"
}

/// The family of the text decoder a MiniCPM-o file names (`text_model_type`; a file that names
/// none has the dense one, as its publisher's reader has).
// TODO(proof #1217): a text decoder whose tensors this build has no names for is refused, never
// read as another family.
pub(super) fn minicpm_o_text_family(text_model_type: &str) -> Result<ModelFamily, SpecError> {
    match text_model_type {
        "qwen3_5_moe_text" => Ok(ModelFamily::Qwen35Moe),
        "" | "qwen3_5_text" => Ok(ModelFamily::Qwen35Dense),
        other => Err(unknown_minicpm_o_text(other)),
    }
}

pub(super) fn unknown_minicpm_o_text(text_model_type: &str) -> SpecError {
    SpecError::Unsupported(format!(
        "MiniCPM-o around a '{text_model_type}' text model (qwen3_5_moe_text and qwen3_5_text are read)"
    ))
}

pub(super) fn parse_minicpm_o(root: &JsonValue) -> MiniCpmOSpec {
    // a part is there when the file was saved with it and describes it
    let has = |saved: &str, described: &str, default: bool| {
        bool_field(root, saved, default) && root.get(described).and_then(JsonValue::as_object).is_some()
    };
    MiniCpmOSpec {
        version: str_field(root, "version").to_owned(),
        canvas_positions: str_field(root, "mrope_mode") == "canvas",
        has_audio: has("init_audio", "audio_config", true),
        has_speech: has("init_tts", "tts_config", false),
        audio_pool_step: root.get("audio_pool_step").and_then(JsonValue::as_u64).unwrap_or(5),
        audio_chunk_seconds: f64_field(root, "audio_chunk_length", 1.0),
        duplex_slots: bool_field(root, "duplex_slot_protocol", false),
    }
}

pub(super) fn parse_inkling2(root: &JsonValue, tc: &JsonValue, vocab: u64) -> Inkling2Spec {
    let lc = tc.get("loop_config");
    let lf = |key: &str| lc.map_or(0, |v| u64_field(v, key));
    let passes = lf("num_passes").max(1);
    Inkling2Spec {
        loop_start: lf("core_start"),
        loop_end: lf("core_end"),
        passes,
        gate_rank: lf("gate_rank"),
        block: u64_field(tc, "n_layers_per_attn_res_block"),
        d_rel: u64_field(tc, "d_rel"),
        rel_extent: u64_field(tc, "rel_extent"),
        window: u64_field(tc, "sliding_window_size"),
        conv_taps: u64_field(tc, "sconv_kernel_size"),
        log_floor: u64_field(tc, "log_scaling_n_floor"),
        log_alpha: f64_field(tc, "log_scaling_alpha", 0.0),
        qk_clip: f64_field(tc, "qk_l2_clip_threshold", 0.0),
        rel_clip: f64_field(tc, "rel_l2_clip_threshold", 0.0),
        gate_softcap: f64_field(tc, "mlp_gate_softcap", 0.0),
        up_softcap: f64_field(tc, "mlp_up_softcap", 0.0),
        logit_softcap: f64_field(tc, "final_logit_softcapping", 0.0),
        route_scale: f64_field(tc, "route_scale", 1.0),
        unpadded_vocab: {
            let v = u64_field(tc, "unpadded_vocab_size");
            if v > 0 { v } else { vocab }
        },
        image_token_id: u64_field(root, "image_token_id"),
    }
}

pub(super) fn parse_qwen4(root: &JsonValue, tc: &JsonValue, hidden: u64, rope_theta: f64) -> Qwen4Spec {
    let mtp = tc.get("mtp");
    let mtp_layers = {
        let v = u64_field(tc, "num_mtp_layers");
        let v = if v > 0 { v } else { u64_field(tc, "mtp_num_hidden_layers") };
        if v > 0 {
            v
        } else {
            mtp.map_or(0, |x| u64_field(x, "num_hidden_layers"))
        }
    };
    let or = |key: &str, default: u64| tc.get(key).and_then(JsonValue::as_u64).unwrap_or(default);
    let gate_act = tc
        .get("output_gate_type")
        .and_then(JsonValue::as_str)
        .unwrap_or_else(|| str_field(tc, "hidden_act"));
    let mut ple_layer_ids: Vec<u64> = tc
        .get("ple_layer_ids")
        .and_then(JsonValue::as_array)
        .map(|a| a.iter().filter_map(JsonValue::as_u64).collect())
        .unwrap_or_default();
    ple_layer_ids.sort_unstable();
    ple_layer_ids.dedup();
    Qwen4Spec {
        hc_count: or("hc_count", 4),
        hc_lowrank: or("hc_lowrank", 320),
        ple_layer_ids,
        ple_embed_dim: or("ple_embed_dim", hidden),
        ple_conv_kernel_size: or("ple_conv_kernel_size", 4),
        ngram_size: or("ngram_size", 3),
        heads_per_ngram: or("heads_per_ngram", 8),
        ngram_vocab_size_base: or("ngram_vocab_size_base", 20_000_000),
        make_ngram_vocab_size_divisible_by: or("make_ngram_vocab_size_divisible_by", 128),
        split_ngram_parts: or("split_ngram_parts", 512),
        seed: or("seed", 1234),
        indexer_n_heads: or("indexer_n_heads", 4),
        indexer_kv_heads: or("indexer_kv_heads", 1),
        indexer_head_dim: or("indexer_head_dim", 256),
        indexer_budget: or("indexer_budget", 2048),
        indexer_compress_ratio: or("indexer_compress_ratio", 4),
        output_gate_sigmoid: gate_act == "sigmoid",
        mtp_num_hidden_layers: mtp_layers,
        mtp_rope_theta: mtp
            .and_then(|x| x.get("rope_theta"))
            .and_then(JsonValue::as_f64)
            .unwrap_or(rope_theta),
        image_token_id: i32_field(root, "image_token_id"),
        video_token_id: i32_field(root, "video_token_id"),
        vision_start_token_id: i32_field(root, "vision_start_token_id"),
        vision_end_token_id: i32_field(root, "vision_end_token_id"),
    }
}

pub(super) fn parse_muse_glimmer(
    root: &JsonValue,
    tc: &JsonValue,
    layer_types: &[String],
    rope_theta: f64,
) -> Result<MuseGlimmerSpec, SpecError> {
    let layer_rope_theta: Vec<f64> = tc
        .get("layer_rope_theta")
        .and_then(JsonValue::as_array)
        .map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect())
        .unwrap_or_else(|| {
            layer_types
                .iter()
                .map(|t| if t == "sliding_attention" { rope_theta } else { 0.0 })
                .collect()
        });
    let vision = root
        .get("vision_config")
        .filter(|v| v.as_object().is_some())
        .map(|vc| {
            Ok::<_, SpecError>(MuseGlimmerVisionSpec {
                hidden_size: u64_field(vc, "hidden_size"),
                intermediate_size: u64_field(vc, "intermediate_size"),
                num_attention_heads: u64_field(vc, "num_attention_heads"),
                num_hidden_layers: checked_layers("num_hidden_layers", u64_field(vc, "num_hidden_layers"))
                    .map_err(SpecError::InvalidDims)?,
                patch_size: u64_field(vc, "patch_size"),
                patch_temporal: u64_field(vc, "patch_temporal").max(1),
                merge_size: u64_field(vc, "merge_size").max(1),
                pos_emb_height: u64_field(vc, "pos_emb_height"),
                pos_emb_width: u64_field(vc, "pos_emb_width"),
                use_ij_pos_encoding: bool_field(vc, "use_ij_pos_encoding", false),
                video_compression_ratio: u64_field(vc, "video_compression_ratio").max(1),
                layer_norm_eps: f64_field(vc, "layer_norm_eps", 1e-5),
                rope_theta: vc
                    .get("rope_parameters")
                    .and_then(|rp| rp.get("rope_theta"))
                    .and_then(JsonValue::as_f64)
                    .unwrap_or_else(|| f64_field(vc, "rope_theta", 10_000.0)),
                layer_types: vc
                    .get("layer_types")
                    .and_then(JsonValue::as_array)
                    .map(|a| a.iter().map(|x| x.as_str().unwrap_or("").to_owned()).collect())
                    .unwrap_or_default(),
            })
        })
        .transpose()?;
    Ok(MuseGlimmerSpec {
        sliding_window: u64_field(tc, "sliding_window"),
        max_position_embeddings: u64_field(tc, "max_position_embeddings"),
        layer_rope_theta,
        qk_scale_factor: f64_field(tc, "qk_scale_factor", 1.0),
        post_norm_eps: f64_field(tc, "post_norm_eps", 1e-8),
        output_multiplier: f64_field(tc, "output_multiplier", 1.0),
        final_logit_softcapping: f64_field(tc, "final_logit_softcapping", 0.0),
        bos_token_id: i32_field(tc, "bos_token_id"),
        pad_token_id: i32_field(tc, "pad_token_id"),
        image_token_id: i32_field(root, "image_token_id"),
        video_token_id: i32_field(root, "video_token_id"),
        out_hidden_size: u64_field(root, "out_hidden_size"),
        projector_hidden_size: u64_field(root, "projector_hidden_size"),
        projector_hidden_act: str_field(root, "projector_hidden_act").to_owned(),
        vision,
    })
}

pub(super) fn parse_gemma4(
    root: &JsonValue,
    tc: &JsonValue,
    architecture: &str,
    head_dim: u64,
    n_kv_heads: u64,
) -> Gemma4Spec {
    let rp = tc.get("rope_parameters");
    let srp = rp.and_then(|x| x.get("sliding_attention"));
    let grp = rp.and_then(|x| x.get("full_attention"));
    let g_dh = {
        let v = u64_field(tc, "global_head_dim");
        if v > 0 { v } else { head_dim }
    };
    let g_nkv = {
        let v = u64_field(tc, "num_global_key_value_heads");
        if v > 0 { v } else { n_kv_heads }
    };
    let vc = root.get("vision_config");
    let ac = root.get("audio_config").filter(|v| v.as_object().is_some());
    Gemma4Spec {
        unified: architecture.contains("Unified"),
        sliding_window: u64_field(tc, "sliding_window"),
        global_head_dim: g_dh,
        global_kv_heads: g_nkv,
        k_eq_v: bool_field(tc, "attention_k_eq_v", false),
        softcap: f64_field(tc, "final_logit_softcapping", 0.0),
        ple_dim: u64_field(tc, "hidden_size_per_layer_input"),
        ple_vocab: u64_field(tc, "vocab_size_per_layer_input"),
        kv_shared: u64_field(tc, "num_kv_shared_layers"),
        double_wide_mlp: bool_field(tc, "use_double_wide_mlp", false),
        s_theta: srp.map(|x| f64_field(x, "rope_theta", 10_000.0)).unwrap_or(10_000.0),
        g_theta: grp.map(|x| f64_field(x, "rope_theta", 1_000_000.0)).unwrap_or(1_000_000.0),
        s_rope_type: srp.map(|x| str_field(x, "rope_type")).unwrap_or("default").to_owned(),
        g_rope_type: grp.map(|x| str_field(x, "rope_type")).unwrap_or("default").to_owned(),
        s_partial: srp.map(|x| f64_field(x, "partial_rotary_factor", 1.0)).unwrap_or(1.0),
        g_partial: grp.map(|x| f64_field(x, "partial_rotary_factor", 1.0)).unwrap_or(1.0),
        has_audio: ac.is_some(),
        a_left: ac.map(|x| u64_field(x, "attention_context_left")).unwrap_or(0),
        a_right: ac.map(|x| u64_field(x, "attention_context_right")).unwrap_or(0),
        v_heads: vc.map(|x| u64_field(x, "num_attention_heads")).unwrap_or(0),
        v_head_dim: vc.map(|x| u64_field(x, "head_dim")).unwrap_or(0),
        v_hidden: vc.map(|x| u64_field(x, "hidden_size")).unwrap_or(0),
        bidirectional_vision: tc.get("use_bidirectional_attention").and_then(JsonValue::as_str)
            == Some("vision"),
        pad_id: tc
            .get("pad_token_id")
            .or_else(|| root.get("pad_token_id"))
            .and_then(JsonValue::as_i64)
            .map_or(0, |v| v as i32),
        audio_token_id: root
            .get("audio_token_id")
            .and_then(JsonValue::as_i64)
            .map_or(-1, |v| v as i32),
    }
}

impl ModelSpec {
    pub(super) fn of_params_json(text: &str) -> Result<Self, SpecError> {
        let nc = super::nemochonk::NemoChonkSpec::from_params_json(text)
            .map_err(|e| SpecError::InvalidDims(e.to_string()))?;
        Ok(Self::from_nemochonk_spec(nc))
    }

    /// Builds a [`ModelSpec`] from a validated NemoChonk `params.json` specification.
    pub fn from_nemochonk_spec(nc: super::nemochonk::NemoChonkSpec) -> Self {
        let layer_types = nc
            .blocks
            .iter()
            .map(|b| {
                if b.kind.is_gdp() {
                    "linear_attention".to_owned()
                } else {
                    "full_attention".to_owned()
                }
            })
            .collect();
        let has_vision = nc.vision.is_some();
        let hidden = nc.dim;
        let intermediate = nc.hidden_dim;
        let vocab = nc.vocab_size;
        let n_layers = nc.num_blocks as u64;
        let n_heads = nc.n_heads;
        let n_kv_heads = nc.n_kv_heads;
        let head_dim = nc.head_dim;
        let rms_eps = nc.norm_eps;
        let stated_ctx = Some(nc.max_position_embeddings);
        let n_experts = nc.moe.num_experts;
        let experts_per_tok = nc.moe.num_experts_per_tok;
        let moe_intermediate = nc.moe.expert_hidden_dim;
        let shared_expert_intermediate = nc.moe.shared_hidden_dim().unwrap_or(0);
        let gdn_k_heads = nc.gdp.n_qk_heads;
        let gdn_v_heads = nc.gdp.n_v_heads;
        let gdn_k_dim = nc.gdp.qk_head_dim;
        let gdn_v_dim = nc.gdp.v_head_dim;
        let gdn_conv_k = nc.gdp.conv_kernel_size;
        let default_state = nc.default_state_opts(1, 1);
        let kv_dtype = match default_state.kv_format {
            super::nemochonk::KvCacheFormat::Fp8Group128F32Scale
            | super::nemochonk::KvCacheFormat::Fp8Group128Ue8m0 => {
                crate::decisions::KvDtype::KvFp8
            }
            super::nemochonk::KvCacheFormat::Bf16 => crate::decisions::KvDtype::KvBf16,
        };
        let indexer_kv_dtype = Some(match default_state.indexer_format {
            super::nemochonk::IndexerCacheFormat::Fp8Group128 => {
                crate::decisions::KvDtype::KvFp8
            }
            super::nemochonk::IndexerCacheFormat::Bf16 => {
                crate::decisions::KvDtype::KvBf16
            }
        });

        Self {
            family: ModelFamily::NemoChonk,
            architecture: "NemoChonkForConditionalGeneration".to_owned(),
            model_type: "nemochonk".to_owned(),
            hidden,
            intermediate,
            vocab,
            tokens: vocab,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            rms_eps,
            rope_theta: 0.0,
            rotary_dim: 0,
            rope_yarn: None,
            stated_ctx,
            tie_word_embeddings: false,
            text_prefix: String::new(),
            head_tensor: String::new(),
            attn_gate: false,
            norm_plus1: false,
            eos_token_ids: vec![2],
            layer_types,
            gdn_k_heads,
            gdn_v_heads,
            gdn_k_dim,
            gdn_v_dim,
            gdn_conv_k,
            n_experts,
            experts_per_tok,
            moe_intermediate,
            shared_expert_intermediate,
            norm_topk_prob: true,
            has_vision,
            fp8_quantized: false,
            unread_weights: None,
            fp8_weights: false,
            lbf16_weights: false,
            bf16_sites: Default::default(),
            fp8_moe_experts: false,
            lm_head: crate::engine::lm_head::LmHeadPrecision::Bf16,
            moe_routed: true,
            direct_experts: true,
            chunk_slots: 0,
            moe_slots: MoeSlots::default(),
            autoround: None,
            autoround_plan: None,
            kv_dtype,
            bf16_values: false,
            indexer_kv_dtype,
            fp8_values: false,
            gemma4: None,
            inkling2: None,
            qwen4: None,
            muse_glimmer: None,
            minicpm_o: None,
            nemochonk: Some(Box::new(nc)),
            is_embedding: false,
            pooling: PoolingType::Last,
            disk_format: None,
        }
    }
}
