//! Unified model checkpoint spec parser & validator.
//!
//! Parses Hugging Face `config.json` for Qwen3 (dense and MoE), Qwen3.5/3.6/3.8 (dense, MoE,
//! Gated DeltaNet, MTP, ViT), Qwen4 MoE (hyper-connections, n-gram PLE, QSA) and Gemma 4
//! (E2B/E4B/12B/31B, sliding/global dual RoPE, K=V, PLE, KV-sharing, vision, audio), and
//! validates all kernel-baked dimensions through `core::shapes`, `core::gemma4` and `core::qwen4`.

use std::fs;
use std::path::Path;

use crate::json::{parse_json, JsonValue};

mod declared;
mod families;
mod helpers;
pub mod nemochonk;
mod parse;
mod types;
mod validate;

#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
#[path = "../model_spec_rattle.rs"]
pub mod rattle;

#[cfg(test)]
mod tests;

pub use helpers::MAX_LAYERS;
#[cfg(test)]
pub(crate) use helpers::assert_layers_bounded;
pub(crate) use helpers::checked_layers;
pub use types::{
    Gemma4Spec, Inkling2Spec, MiniCpmOSpec, ModelFamily, ModelSpec, MoeSlots, MuseGlimmerSpec,
    MuseGlimmerVisionSpec, PoolingType, Qwen4Spec, SamplerDefaults, SpecError, INKLING2_PREFIX,
    MINICPM_O_ROOT,
};

#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
use helpers::{
    too_many_layers, unknown_family, unknown_rope_type, yarn_without_factor, yarn_without_original,
};
#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
use families::unknown_minicpm_o_text;

impl ModelSpec {
    pub fn from_config_file(path: impl AsRef<Path>) -> Result<Self, SpecError> {
        let path = path.as_ref();
        let txt = fs::read_to_string(path)
            .map_err(|e| SpecError::Io(format!("{}: {e}", path.display())))?;
        Self::from_config_json(&txt)?.pooled_as(path.parent().unwrap_or(Path::new("")))
    }

    /// This model as the pooling file of its checkpoint `dir` says: with one it is an embedding
    /// model. The file names the mode (`pooling_mode`), or in older ones sets a flag for each.
    // TODO(proof #1217): a mode this engine does not pool is refused, never replaced.
    pub fn pooled_as(mut self, dir: &Path) -> Result<Self, SpecError> {
        let read = || parse_json(&fs::read_to_string(dir.join("1_Pooling/config.json")).ok()?).ok();
        let Some(file) = (!self.is_embedding).then(read).flatten() else {
            return Ok(self);
        };
        self.is_embedding = true;
        self.pooling = match file.get("pooling_mode").and_then(JsonValue::as_str) {
            Some(mode) => PoolingType::parse(mode).ok_or_else(|| {
                SpecError::Unsupported(format!(
                    "1_Pooling/config.json: pooling_mode '{mode}' (lasttoken, mean and cls are supported)"
                ))
            })?,
            None if helpers::bool_field(&file, "pooling_mode_mean_tokens", false) => {
                PoolingType::Mean
            }
            None if helpers::bool_field(&file, "pooling_mode_cls_token", false) => PoolingType::Cls,
            None => PoolingType::Last,
        };
        Ok(self)
    }

    #[cfg_attr(feature = "rattle", track_caller)]
    pub fn from_config_json(text: &str) -> Result<Self, SpecError> {
        #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
        return gaudium_base::both::run(
            gaudium_base::both::Part::ModelSpec,
            text.len(),
            || rattle::Answer(Self::from_config_json_in_rust(text)),
            || rattle::Answer(rattle::from_config_json(text)),
        )
        .0;
        #[cfg(not(all(feature = "rattle", target_os = "linux", target_arch = "x86_64")))]
        Self::from_config_json_in_rust(text)
    }

    pub fn n_full_attention_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|t| t.as_str() == "full_attention")
            .count()
    }

    pub fn n_linear_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|t| t.as_str() == "linear_attention")
            .count()
    }

    /// What this checkpoint and its model's card say about positions (`engine/rope.rs`).
    pub fn rope_facts(&self) -> crate::engine::rope::RopeFacts {
        crate::engine::rope::RopeFacts {
            theta: self.rope_theta,
            dim: self.rotary_dim as usize,
            own_yarn: self.rope_yarn,
            // (the card of a model around a text decoder is its own, and names no extension)
            card: match self.minicpm_o {
                Some(_) => None,
                None => crate::engine::rope::card_extension(self.family, self.stated_ctx),
            },
            stated: self.stated_ctx,
        }
    }

    /// The frequencies every position of the checkpoint takes unless a load extends it.
    pub fn own_rope(&self) -> crate::engine::rope::Rope {
        use crate::engine::rope::Rope;
        match &self.rope_yarn {
            Some(y) => Rope::yarn(self.rope_theta, self.rotary_dim as usize, y),
            None => Rope::native(self.rope_theta, self.rotary_dim as usize),
        }
    }

    pub fn is_moe(&self) -> bool {
        self.n_experts > 0
    }

    /// Whether routed MoE experts run as per-output-channel FP8 (`--precision fp8` or
    /// `--precision hybrid-moe-fp8`).
    pub fn has_fp8_moe(&self) -> bool {
        self.fp8_weights || self.fp8_moe_experts
    }

    /// Whether an FP8 load runs the feed-forward block of the layer named by `prefix` (`L6_`) in
    /// BF16.
    pub fn mlp_in_bf16(&self, prefix: &str) -> bool {
        matches!(
            crate::engine::fp8_graph::split_layer_name(prefix),
            Some((Some(l), _)) if self.bf16_sites.contains(&format!("L{l}_h2"))
        )
    }

    /// Whether the routed experts of layer `l` run as FP8.
    // TODO(proof #1217): the graph, the memory plan and the packed bytes of a layer all
    // follow this one answer.
    pub fn fp8_experts_at(&self, l: usize) -> bool {
        self.has_fp8_moe() && !self.bf16_sites.contains(&format!("L{l}_me"))
    }

    /// This model as the routed experts of the layer named by `prefix` (`L6_`) see it: in BF16
    /// where the load keeps them there.
    pub fn at_experts_of(&self, prefix: &str) -> std::borrow::Cow<'_, Self> {
        match crate::engine::fp8_graph::split_layer_name(prefix) {
            Some((Some(l), _)) if self.has_fp8_moe() && !self.fp8_experts_at(l) => {
                std::borrow::Cow::Owned(Self {
                    fp8_weights: false,
                    lbf16_weights: false,
                    fp8_moe_experts: false,
                    ..self.clone()
                })
            }
            _ => std::borrow::Cow::Borrowed(self),
        }
    }

    /// Whether the load runs hybrid MoE precision: BF16 dense projections/MLP with FP8 routed
    /// experts (`--precision hybrid-moe-fp8`).
    pub fn is_hybrid_moe_fp8(&self) -> bool {
        !self.fp8_weights && self.fp8_moe_experts
    }

    /// Output dimension of `q_proj`: `NH * DH` (plain Qwen3) or `2 * NH * DH` (gated Qwen3.5).
    pub fn qg_dim(&self) -> u64 {
        if self.attn_gate {
            2 * self.n_heads * self.head_dim
        } else {
            self.n_heads * self.head_dim
        }
    }

    /// Output dimension of `k_proj` / `v_proj`: `NKV * DH`.
    pub fn kv_dim(&self) -> u64 {
        self.n_kv_heads * self.head_dim
    }

    pub fn is_full_attention_layer(&self, layer: usize) -> bool {
        self.layer_types
            .get(layer)
            .map(|t| t.as_str() == "full_attention")
            .unwrap_or(true)
    }

    /// Gated DeltaNet `QKV = 2 * HK * DK + HV * DV` (e.g. `10240` for Qwen3.8-27B).
    pub fn gdn_qkv_dim(&self) -> u64 {
        2 * self.gdn_k_heads * self.gdn_k_dim + self.gdn_v_heads * self.gdn_v_dim
    }

    /// Gated DeltaNet `QKVZ = QKV + HV * DV` (e.g. `16384` for Qwen3.8-27B).
    pub fn gdn_qkvz_dim(&self) -> u64 {
        self.gdn_qkv_dim() + self.gdn_v_heads * self.gdn_v_dim
    }

    /// Padded gate-kernel lane count `HVP = ceil(HV / 64) * 64` (e.g. `64` for `HV = 48`).
    pub fn gdn_hvp(&self) -> u64 {
        self.gdn_v_heads.div_ceil(64) * 64
    }

    /// Gated DeltaNet `W_ba` output width `BA = 2 * HVP` (interleaved `[b, a]`, zero-padded).
    pub fn gdn_ba_dim(&self) -> u64 {
        2 * self.gdn_hvp()
    }
}
