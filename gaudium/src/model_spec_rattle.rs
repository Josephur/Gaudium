//! [`ModelSpec::from_config_json`], read by the library in Rattle.
use super::declared::{declared_weights, DeclaredWeights};
use super::*;
use crate::json::JsonError;
use gaudium_base::both::SameBits;
use gaudium_rattle::model_spec::{Spec, Wrong};

const FAMILIES: [ModelFamily; 9] = [
    ModelFamily::Inkling2,
    ModelFamily::MuseGlimmer,
    ModelFamily::Gemma4Assistant,
    ModelFamily::Gemma4,
    ModelFamily::Qwen4Moe,
    ModelFamily::Qwen35Moe,
    ModelFamily::Qwen3Moe,
    ModelFamily::Qwen35Dense,
    ModelFamily::Qwen3,
];

fn error(w: Wrong) -> SpecError {
    let key = |older| if older { "rope_scaling" } else { "rope_parameters" };
    match w {
        Wrong::Json(offset, message) => SpecError::Json(JsonError { offset, message }),
        Wrong::Family(architecture, model_type) => unknown_family(&architecture, &model_type),
        Wrong::Layers(n) => SpecError::InvalidDims(too_many_layers("num_hidden_layers", n)),
        Wrong::YarnFactor { older } => yarn_without_factor(key(older)),
        Wrong::YarnOriginal { older } => yarn_without_original(key(older)),
        Wrong::RopeType { older, name } => unknown_rope_type(key(older), &name),
        Wrong::NemoChonk => unreachable!("read in Rust"),
        Wrong::MiniCpmOText(name) => unknown_minicpm_o_text(&name),
    }
}

fn yarn(y: gaudium_rattle::model_spec::Yarn) -> Option<crate::engine::rope::Yarn> {
    y.there.then(|| {
        let mut own = crate::engine::rope::Yarn::new(y.factor, y.original);
        if y.beta_fast.there {
            own.beta_fast = y.beta_fast.value;
        }
        if y.beta_slow.there {
            own.beta_slow = y.beta_slow.value;
        }
        own.magnitude = y.magnitude.there.then_some(y.magnitude.value);
        own
    })
}

pub fn from_config_json(text: &str) -> Result<ModelSpec, SpecError> {
    // the bound is Rust's: the library gets it, and what it only passes on is checked here
    let s = match Spec::of(text, MAX_LAYERS) {
        Err(Wrong::NemoChonk) => return ModelSpec::of_params_json(text),
        other => other.map_err(error)?,
    };
    let t = &s.trunk;
    let family = *FAMILIES.get((t.family as usize).wrapping_sub(1)).ok_or_else(|| unknown_family(&s.architecture(), &s.model_type()))?;
    if family == ModelFamily::MuseGlimmer && t.has_vision {
        checked_layers("num_hidden_layers", s.muse_glimmer.v_num_hidden_layers).map_err(SpecError::InvalidDims)?;
    }
    // (the settings of a mixed-precision checkpoint are read in Rust)
    let (autoround, declared) = match t.has_quantization {
        true => {
            let root = parse_json(text)?;
            match crate::engine::moe_autoround::AutoRoundConfig::from_config_root(&root).map_err(SpecError::Unsupported)? {
                None => (None, declared_weights(family, &root)),
                own => (own, DeclaredWeights::Plain),
            }
        }
        false => (None, DeclaredWeights::Plain),
    };
    let gemma = matches!(family, ModelFamily::Gemma4 | ModelFamily::Gemma4Assistant);
    Ok(ModelSpec {
        family,
        architecture: s.architecture(),
        model_type: s.model_type(),
        norm_topk_prob: t.norm_topk_prob,
        has_vision: t.has_vision,
        is_embedding: t.is_embedding,
        hidden: t.hidden,
        intermediate: t.intermediate,
        vocab: families::vocab_rows(family, t.vocab),
        tokens: t.vocab,
        n_layers: t.n_layers,
        n_heads: t.n_heads,
        n_kv_heads: t.n_kv_heads,
        head_dim: t.head_dim,
        rms_eps: t.rms_eps,
        rope_theta: t.rope_theta,
        rotary_dim: t.rotary_dim,
        gdn_k_heads: t.gdn_k_heads,
        gdn_v_heads: t.gdn_v_heads,
        gdn_k_dim: t.gdn_k_dim,
        gdn_v_dim: t.gdn_v_dim,
        gdn_conv_k: t.gdn_conv_k,
        n_experts: t.n_experts,
        experts_per_tok: t.experts_per_tok,
        moe_intermediate: t.moe_intermediate,
        shared_expert_intermediate: t.shared_expert_intermediate,
        rope_yarn: yarn(t.yarn),
        stated_ctx: (t.stated_ctx > 0).then_some(t.stated_ctx),
        tie_word_embeddings: t.tied,
        text_prefix: match (t.minicpm_o, family, t.has_text_config) {
            (true, ..) => format!("{MINICPM_O_ROOT}model."),
            (_, ModelFamily::Inkling2, _) => INKLING2_PREFIX.to_owned(),
            (_, _, true) => "model.language_model.".to_owned(),
            (_, _, false) => "model.".to_owned(),
        },
        head_tensor: match t.minicpm_o {
            true => format!("{MINICPM_O_ROOT}lm_head.weight"),
            false => "lm_head.weight".to_owned(),
        },
        attn_gate: matches!(family, ModelFamily::Qwen35Dense | ModelFamily::Qwen35Moe | ModelFamily::Qwen4Moe),
        norm_plus1: matches!(family, ModelFamily::Qwen35Dense | ModelFamily::Qwen35Moe | ModelFamily::Qwen4Moe | ModelFamily::MuseGlimmer),
        eos_token_ids: s.numbers(t.eos).map(|id| id as i32).collect(),
        layer_types: s.strings(t.layers),
        fp8_quantized: declared == DeclaredWeights::Fp8,
        unread_weights: declared.unread(),
        fp8_weights: false,
        lbf16_weights: false,
        bf16_sites: Default::default(),
        fp8_moe_experts: false,
        lm_head: crate::engine::lm_head::LmHeadPrecision::Bf16,
        moe_routed: false,
        direct_experts: false,
        chunk_slots: 0,
        moe_slots: MoeSlots::default(),
        autoround,
        autoround_plan: None,
        kv_dtype: crate::decisions::KvDtype::KvBf16,
        bf16_values: false,
        indexer_kv_dtype: None,
        fp8_values: false,
        gemma4: gemma.then(|| gemma4(&s)),
        inkling2: (family == ModelFamily::Inkling2).then(|| Inkling2Spec {
            loop_start: s.inkling2.loop_start,
            loop_end: s.inkling2.loop_end,
            passes: s.inkling2.passes,
            gate_rank: s.inkling2.gate_rank,
            block: s.inkling2.block,
            d_rel: s.inkling2.d_rel,
            rel_extent: s.inkling2.rel_extent,
            window: s.inkling2.window,
            conv_taps: s.inkling2.conv_taps,
            log_floor: s.inkling2.log_floor,
            log_alpha: s.inkling2.log_alpha,
            qk_clip: s.inkling2.qk_clip,
            rel_clip: s.inkling2.rel_clip,
            gate_softcap: s.inkling2.gate_softcap,
            up_softcap: s.inkling2.up_softcap,
            logit_softcap: s.inkling2.logit_softcap,
            route_scale: s.inkling2.route_scale,
            unpadded_vocab: s.inkling2.unpadded_vocab,
            image_token_id: s.inkling2.image_token_id,
        }),
        qwen4: (family == ModelFamily::Qwen4Moe).then(|| Qwen4Spec {
            hc_count: s.qwen4.hc_count,
            hc_lowrank: s.qwen4.hc_lowrank,
            ple_embed_dim: s.qwen4.ple_embed_dim,
            ple_conv_kernel_size: s.qwen4.ple_conv_kernel_size,
            ngram_size: s.qwen4.ngram_size,
            heads_per_ngram: s.qwen4.heads_per_ngram,
            ngram_vocab_size_base: s.qwen4.ngram_vocab_size_base,
            make_ngram_vocab_size_divisible_by: s.qwen4.make_ngram_vocab_size_divisible_by,
            split_ngram_parts: s.qwen4.split_ngram_parts,
            seed: s.qwen4.seed,
            indexer_n_heads: s.qwen4.indexer_n_heads,
            indexer_kv_heads: s.qwen4.indexer_kv_heads,
            indexer_head_dim: s.qwen4.indexer_head_dim,
            indexer_budget: s.qwen4.indexer_budget,
            indexer_compress_ratio: s.qwen4.indexer_compress_ratio,
            output_gate_sigmoid: s.qwen4.output_gate_sigmoid,
            mtp_num_hidden_layers: s.qwen4.mtp_num_hidden_layers,
            mtp_rope_theta: s.qwen4.mtp_rope_theta,
            image_token_id: s.qwen4.image_token_id,
            video_token_id: s.qwen4.video_token_id,
            vision_start_token_id: s.qwen4.vision_start_token_id,
            vision_end_token_id: s.qwen4.vision_end_token_id,
            ple_layer_ids: s.numbers(s.qwen4.ple_layer_ids).collect(),
        }),
        nemochonk: None,
        minicpm_o: t.minicpm_o.then(|| MiniCpmOSpec {
            version: s.minicpm_o_version(),
            canvas_positions: s.minicpm_o.canvas_positions,
            has_audio: s.minicpm_o.has_audio,
            has_speech: s.minicpm_o.has_speech,
            audio_pool_step: s.minicpm_o.audio_pool_step,
            audio_chunk_seconds: s.minicpm_o.audio_chunk_seconds,
            duplex_slots: s.minicpm_o.duplex_slots,
        }),
        muse_glimmer: (family == ModelFamily::MuseGlimmer).then(|| muse_glimmer(&s)),
        pooling: PoolingType::parse(&s.pooling()).unwrap_or(PoolingType::Last),
        disk_format: None,
    })
}

fn gemma4(s: &Spec) -> Gemma4Spec {
    let [s_rope_type, g_rope_type] = s.rope_types();
    Gemma4Spec {
        unified: s.gemma4.unified,
        k_eq_v: s.gemma4.k_eq_v,
        double_wide_mlp: s.gemma4.double_wide_mlp,
        has_audio: s.gemma4.has_audio,
        bidirectional_vision: s.gemma4.bidirectional_vision,
        sliding_window: s.gemma4.sliding_window,
        global_head_dim: s.gemma4.global_head_dim,
        global_kv_heads: s.gemma4.global_kv_heads,
        softcap: s.gemma4.softcap,
        ple_dim: s.gemma4.ple_dim,
        ple_vocab: s.gemma4.ple_vocab,
        kv_shared: s.gemma4.kv_shared,
        s_theta: s.gemma4.s_theta,
        g_theta: s.gemma4.g_theta,
        s_partial: s.gemma4.s_partial,
        g_partial: s.gemma4.g_partial,
        a_left: s.gemma4.a_left,
        a_right: s.gemma4.a_right,
        v_heads: s.gemma4.v_heads,
        v_head_dim: s.gemma4.v_head_dim,
        v_hidden: s.gemma4.v_hidden,
        pad_id: s.gemma4.pad_id,
        audio_token_id: s.gemma4.audio_token_id,
        s_rope_type,
        g_rope_type,
    }
}

fn muse_glimmer(s: &Spec) -> MuseGlimmerSpec {
    let m = &s.muse_glimmer;
    MuseGlimmerSpec {
        sliding_window: m.sliding_window,
        max_position_embeddings: m.max_position_embeddings,
        qk_scale_factor: m.qk_scale_factor,
        post_norm_eps: m.post_norm_eps,
        output_multiplier: m.output_multiplier,
        final_logit_softcapping: m.final_logit_softcapping,
        bos_token_id: m.bos_token_id,
        pad_token_id: m.pad_token_id,
        image_token_id: m.image_token_id,
        video_token_id: m.video_token_id,
        out_hidden_size: m.out_hidden_size,
        projector_hidden_size: m.projector_hidden_size,
        layer_rope_theta: s.numbers(m.layer_rope_theta).map(f64::from_bits).collect(),
        projector_hidden_act: s.projector_hidden_act(),
        vision: s.trunk.has_vision.then(|| MuseGlimmerVisionSpec {
            hidden_size: m.v_hidden_size,
            intermediate_size: m.v_intermediate_size,
            num_attention_heads: m.v_num_attention_heads,
            num_hidden_layers: m.v_num_hidden_layers,
            patch_size: m.v_patch_size,
            patch_temporal: m.v_patch_temporal,
            merge_size: m.v_merge_size,
            pos_emb_height: m.v_pos_emb_height,
            pos_emb_width: m.v_pos_emb_width,
            use_ij_pos_encoding: m.v_use_ij_pos_encoding,
            video_compression_ratio: m.v_video_compression_ratio,
            layer_norm_eps: m.v_layer_norm_eps,
            rope_theta: m.v_rope_theta,
            layer_types: s.strings(m.v_layer_types),
        }),
    }
}

/// What one language says of a config.
pub struct Answer(pub Result<ModelSpec, SpecError>);

impl SameBits for Answer {
    /// Written out, two numbers are the same if and only if their bits are: a config holds no NaN.
    fn same_bits(&self, other: &Self) -> bool {
        format!("{:?}", self.0) == format!("{:?}", other.0)
    }
}
