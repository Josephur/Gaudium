//! Kernel-baked geometry validation for [`ModelSpec`] across all supported families.

use crate::core::gemma4::{
    validate_gemma4_audio_ctx, validate_gemma4_heads, validate_gemma4_kv_share,
    validate_gemma4_ple, validate_gemma4_vision_heads, Gemma4Rope,
};
use crate::core::qwen4::{validate_moe_shared, validate_q4_hc, validate_q4_ple, validate_q4_qsa};
use crate::core::shapes::{validate_gdn, validate_gqa, validate_hidden, validate_moe};

use super::types::{ModelFamily, ModelSpec, SpecError};

impl ModelSpec {
    /// Validates all kernel-baked dimensions against the verified Bend 2 guards (`core::shapes`,
    /// `core::gemma4` & `core::qwen4`).
    pub fn validate(&self) -> Result<(), SpecError> {
        match self.family {
            ModelFamily::Qwen3 => {
                validate_hidden(self.hidden, self.vocab)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                validate_gqa(self.n_heads, self.n_kv_heads, self.head_dim)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
            }
            ModelFamily::Qwen35Dense => {
                validate_hidden(self.hidden, self.vocab)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                validate_gqa(self.n_heads, self.n_kv_heads, self.head_dim)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                if self.gdn_k_heads > 0 {
                    validate_gdn(self.gdn_k_heads, self.gdn_v_heads, self.gdn_conv_k)
                        .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                }
            }
            ModelFamily::Qwen35Moe => {
                validate_hidden(self.hidden, self.vocab)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                validate_gqa(self.n_heads, self.n_kv_heads, self.head_dim)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                if self.gdn_k_heads > 0 {
                    validate_gdn(self.gdn_k_heads, self.gdn_v_heads, self.gdn_conv_k)
                        .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                }
                validate_moe(self.n_experts, self.experts_per_tok, self.moe_intermediate)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                validate_moe_shared(self.shared_expert_intermediate)
                    .map_err(SpecError::InvalidDims)?;
            }
            ModelFamily::Qwen3Moe => {
                validate_hidden(self.hidden, self.vocab)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                validate_gqa(self.n_heads, self.n_kv_heads, self.head_dim)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                validate_moe(self.n_experts, self.experts_per_tok, self.moe_intermediate)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                validate_moe_shared(self.shared_expert_intermediate)
                    .map_err(SpecError::InvalidDims)?;
            }
            ModelFamily::Qwen4Moe => {
                let q4 = self
                    .qwen4
                    .as_ref()
                    .ok_or_else(|| SpecError::InvalidDims("Qwen4 spec without its geometry".into()))?;
                validate_hidden(self.hidden, self.vocab)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                validate_gqa(self.n_heads, self.n_kv_heads, self.head_dim)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                if self.gdn_k_heads > 0 {
                    validate_gdn(self.gdn_k_heads, self.gdn_v_heads, self.gdn_conv_k)
                        .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                }
                // (a `qwen4_exp` checkpoint may have a dense MLP)
                if self.is_moe() {
                    validate_moe(self.n_experts, self.experts_per_tok, self.moe_intermediate)
                        .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                    validate_moe_shared(self.shared_expert_intermediate)
                        .map_err(SpecError::InvalidDims)?;
                }
                validate_q4_hc(q4.hc_count, q4.hc_lowrank, self.hidden)
                    .map_err(SpecError::InvalidDims)?;
                if !q4.ple_layer_ids.is_empty() {
                    validate_q4_ple(
                        q4.ple_embed_dim,
                        q4.ngram_size,
                        q4.heads_per_ngram,
                        q4.ple_conv_kernel_size,
                    )
                    .map_err(SpecError::InvalidDims)?;
                    for &ple_id in &q4.ple_layer_ids {
                        crate::core::qwen4::validate_q4_ple_layer_id(ple_id, self.n_layers)
                            .map_err(SpecError::InvalidDims)?;
                    }
                }
                validate_q4_qsa(
                    q4.indexer_n_heads,
                    q4.indexer_kv_heads,
                    q4.indexer_head_dim,
                    self.rotary_dim,
                    q4.indexer_budget,
                    q4.indexer_compress_ratio,
                )
                .map_err(SpecError::InvalidDims)?;
            }
            ModelFamily::Gemma4 => {
                let g4 = self
                    .gemma4
                    .as_ref()
                    .ok_or_else(|| SpecError::InvalidDims("missing gemma4 spec".into()))?;
                validate_hidden(self.hidden, self.vocab)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                let s_pairs =
                    Gemma4Rope::rotated_pairs(&g4.s_rope_type, g4.s_partial, self.head_dim);
                let g_pairs =
                    Gemma4Rope::rotated_pairs(&g4.g_rope_type, g4.g_partial, g4.global_head_dim);
                validate_gemma4_heads(
                    "sliding",
                    self.n_heads,
                    self.n_kv_heads,
                    self.head_dim,
                    s_pairs,
                )
                .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                validate_gemma4_heads(
                    "global",
                    self.n_heads,
                    g4.global_kv_heads,
                    g4.global_head_dim,
                    g_pairs,
                )
                .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                validate_gemma4_ple(g4.ple_dim, g4.ple_vocab, self.vocab)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                validate_gemma4_kv_share(self.n_layers, g4.kv_shared)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                if g4.has_audio && !g4.unified {
                    validate_gemma4_audio_ctx(g4.a_left, g4.a_right)
                        .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                }
                if self.has_vision && !g4.unified {
                    validate_gemma4_vision_heads(g4.v_heads, g4.v_head_dim, g4.v_hidden)
                        .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                }
            }
            ModelFamily::Gemma4Assistant => {
                validate_hidden(self.hidden, self.vocab)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
            }
            ModelFamily::Inkling2 => {
                // the family has a shape guard of its own (`verified/inkling2.bend`)
                let ik = self.inkling2.as_ref().ok_or_else(|| {
                    SpecError::InvalidDims("Inkling 2 spec without its geometry".into())
                })?;
                crate::core::inkling2::validate_inkling2(self, ik)
                    .map_err(SpecError::InvalidDims)?;
            }
            ModelFamily::MuseGlimmer => {
                // TODO(rusty-bends-overhaul): prove Muse Glimmer shape, SWA/NoPE layer schedule,
                // and projector/vision geometry invariants when re-enabling Bend.
                let mg = self.muse_glimmer.as_ref().ok_or_else(|| {
                    SpecError::InvalidDims("Muse Glimmer spec without its geometry".into())
                })?;
                // TODO(rusty-bends-overhaul): extend verified hidden_dims_valid beyond the legacy
                // 6144 hidden cap and 128-aligned vocab cap (Muse Glimmer 1.5 uses hidden=6656,
                // vocab=202048 which is 64-aligned).
                if self.hidden == 0 || !self.hidden.is_multiple_of(256) {
                    return Err(SpecError::InvalidDims(format!(
                        "Muse Glimmer hidden_size={} must be a positive multiple of 256",
                        self.hidden
                    )));
                }
                if self.vocab == 0 || !self.vocab.is_multiple_of(64) {
                    return Err(SpecError::InvalidDims(format!(
                        "Muse Glimmer vocab_size={} must be a positive multiple of 64",
                        self.vocab
                    )));
                }
                validate_gqa(self.n_heads, self.n_kv_heads, self.head_dim)
                    .map_err(|e| SpecError::InvalidDims(format!("{e:?}")))?;
                if self.intermediate == 0 || !self.intermediate.is_multiple_of(128) {
                    return Err(SpecError::InvalidDims(format!(
                        "Muse Glimmer intermediate_size={} must be a positive multiple of 128",
                        self.intermediate
                    )));
                }
                if self.layer_types.len() != self.n_layers as usize
                    || mg.layer_rope_theta.len() != self.n_layers as usize
                {
                    return Err(SpecError::InvalidDims(
                        "Muse Glimmer layer_types / layer_rope_theta length mismatch".into(),
                    ));
                }
                if mg.sliding_window == 0 {
                    return Err(SpecError::InvalidDims(
                        "Muse Glimmer sliding_window must be > 0".into(),
                    ));
                }
                for (l, (lt, &theta)) in self
                    .layer_types
                    .iter()
                    .zip(mg.layer_rope_theta.iter())
                    .enumerate()
                {
                    match lt.as_str() {
                        "sliding_attention" if theta > 0.0 => {}
                        "full_attention" if theta == 0.0 => {}
                        other => {
                            return Err(SpecError::InvalidDims(format!(
                                "Muse Glimmer layer {l}: unsupported layer_type={other:?} with layer_rope_theta={theta}"
                            )));
                        }
                    }
                }
                if !(mg.qk_scale_factor > 0.0
                    && mg.output_multiplier > 0.0
                    && mg.final_logit_softcapping >= 0.0
                    && mg.post_norm_eps > 0.0
                    && self.rms_eps > 0.0)
                {
                    return Err(SpecError::InvalidDims(
                        "Muse Glimmer scaling / softcap parameters out of range".into(),
                    ));
                }
            }
            ModelFamily::NemoChonk => {
                // Geometry and block layout invariants are already validated by `NemoChonkSpec::from_params_json`.
                if self.nemochonk.is_none() || self.hidden == 0 || self.vocab == 0 {
                    return Err(SpecError::InvalidDims(
                        "NemoChonk spec missing parsed params.json geometry".into(),
                    ));
                }
            }
        }
        Ok(())
    }
}
