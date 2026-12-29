//! Unified model description for the NemoChonk (Mistral 5) hybrid architecture.
//!
//! Reads `params.json` and (optionally) `consolidated.safetensors.index.json` (or
//! `model.safetensors.index.json`) into a single validated [`NemoChonkSpec`] covering:
//!
//! - Decoder block sequence derived from `hybrid_layer_pattern` (`M` = Gated DeltaProduct
//!   linear recurrence, `*` = sparse multi-query attention with lightning indexer, `-` = dense
//!   clamped squared-ReLU FFN, `E` = shortcut latent MoE with packed MXFP4 routed experts).
//! - Exact checkpoint tensor names, shapes, element dtypes, weight formats (BF16, BF16 with
//!   per-32 UE8M0 FP8 weight scales, packed MXFP4 E2M1 + UE8M0 scales, FP32 router biases),
//!   and byte counts for every trunk block, embedding/head, MTP drafter, and vision tower.
//! - The wide-residual stream contract (`num_residuals` streams, 3 in published checkpoints):
//!   explicit per-block read and write operations naming the exact `read_logit`, `write_logit`,
//!   `retention_logit`, and RMSNorm weight tensors and the stage (`BlockInput` vs `PostMixer`)
//!   each sublayer reads or updates.
//! - Per-block and per-lane mutable state sizes (GDP recurrent matrix, GDP causal convolution
//!   ring, sparse MQA KV cache, indexer key cache, and MTP caches) and byte budgets for any
//!   requested context length, lane count, and cache format.
//!
//! Nothing in this module hardcodes Nano or Flash dimensions; every geometry parameter is parsed
//! from `params.json`, and any unknown key, unsupported option, or mismatched checkpoint tensor
//! is refused with a clear error before a device is opened.

mod block;
mod build;
mod build_tensors;
mod config;
mod drafter_vision;
mod fields;
mod index;
mod params;
mod partition;
mod residual;
mod sections;
mod state;
mod tensor;
mod totals;
#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
mod rattle;
#[cfg(test)]
pub(crate) mod tests;

pub use block::{
    BlockKind, BlockSpec, DenseFfnTensors, FfnSpec, GdpBlockTensors, IndexerTensors, MixerSpec,
    MoeBlockTensors, SparseMqaBlockTensors,
};
pub use config::{
    DsaConfig, DsaSharing, GdpConfig, ModuleScalePresence, MoeConfig, MtpConfig, QuantizationConfig,
    RouterBiasSpace, VisionConfig, WideResidualConfig,
};
pub use drafter_vision::{MtpLayerTensors, MtpWeightsSpec, VisionLayerTensors, VisionWeightsSpec};
pub use index::IndexInfo;
pub use partition::{
    expected_unique_routed_factor, fullfp8_block_decode_reads, fullfp8_drafter_step_reads,
    fullfp8_stage_summary, fullfp8_target_head_bytes, BlockFullFp8Reads, DrafterStepReads,
    StageFullFp8Summary,
};
pub use residual::{
    BlockResidualFlow, ResidualConsumer, ResidualProducer, ResidualReadRef, ResidualStage,
    ResidualWriteRef,
};
pub use state::{BlockStateBytes, IndexerCacheFormat, KvCacheFormat, ModelStateBytes, StatePlanOpts};
pub use tensor::{LinearWeightSpec, RoutedExpertsSpec, TensorDtype, TensorSpec, WeightFormat};
#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
use params::{ParsedParams, RawBlock, RawFfn, RawMixer};
#[cfg(all(test, feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
use params::parse_params_in_rust;

use build::build_spec;
use index::parse_index_json;
use params::parse_params;
use std::{fmt, fs};
use std::collections::BTreeMap;
use std::path::Path;

/// Number of unpacked weights per MXFP4 UE8M0 scale block (OCP MX specification).
pub const MXFP4_BLOCK_SIZE: u64 = 32;

/// Number of elements per group for FP8 KV-cache and indexer-key power-of-two scaling.
pub const FP8_CACHE_GROUP_SIZE: u64 = 128;

/// Error returned when `params.json` or the safetensors index is malformed, incomplete,
/// inconsistent, or asks for an unsupported feature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecError(pub String);

impl fmt::Display for SpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SpecError {}

impl From<String> for SpecError {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl From<&str> for SpecError {
    fn from(s: &str) -> Self {
        Self(s.to_owned())
    }
}

// ---------------------------------------------------------------------------
// Overflow-checked arithmetic helpers
// ---------------------------------------------------------------------------

// TODO(rusty-bends-overhaul): prove checked_mul/checked_add/shape_bytes never wrap on any
// accepted NemoChonkSpec dimension, lane count, or context length up to max_position_embeddings.
#[inline]
fn cmul(a: u64, b: u64, what: &str) -> Result<u64, SpecError> {
    a.checked_mul(b)
        .ok_or_else(|| SpecError(format!("integer overflow computing {what}: {a} * {b}")))
}

#[inline]
fn cadd(a: u64, b: u64, what: &str) -> Result<u64, SpecError> {
    a.checked_add(b)
        .ok_or_else(|| SpecError(format!("integer overflow computing {what}: {a} + {b}")))
}

fn checked_product(dims: &[u64], what: &str) -> Result<u64, SpecError> {
    let mut acc = 1u64;
    for &d in dims {
        acc = cmul(acc, d, what)?;
    }
    Ok(acc)
}

type SizeIndex = Result<BTreeMap<String, (u64, u64)>, String>;

/// Keep the lazy index in spec comparisons, including the uninitialized state.
/// Comparing snapshots never starts a checkpoint scan.
#[derive(Debug, Clone, Default)]
pub(crate) struct LosslessSizes(std::sync::OnceLock<SizeIndex>);

impl std::ops::Deref for LosslessSizes {
    type Target = std::sync::OnceLock<SizeIndex>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl PartialEq for LosslessSizes {
    fn eq(&self, other: &Self) -> bool {
        self.get() == other.get()
    }
}

/// Opaque engine-owned attachment carried on [`NemoChonkSpec`] (for example the load-time V2
/// expert census) so `model_spec::nemochonk` stays independent of `engine::nemochonk`.
pub(crate) trait SpecAttachment: std::any::Any + fmt::Debug + Send + Sync {
    fn as_any(&self) -> &dyn std::any::Any;
    fn eq_attachment(&self, other: &dyn SpecAttachment) -> bool;
}

#[derive(Clone, Debug)]
struct OpaqueAttachment(std::sync::Arc<dyn SpecAttachment>);

impl PartialEq for OpaqueAttachment {
    fn eq(&self, other: &Self) -> bool {
        self.0.eq_attachment(other.0.as_ref())
    }
}

/// Complete, validated description of a NemoChonk (Mistral 5) checkpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct NemoChonkSpec {
    // Core dimensions
    pub dim: u64,
    /// Number of sublayers in `hybrid_layer_pattern` (`params.json["n_layers"]`: 72 Nano, 92 Flash).
    pub n_sublayers: usize,
    /// Number of logical decoder blocks (`M` + `*` count: 40 Nano, 52 Flash).
    pub num_blocks: usize,
    pub head_dim: u64,
    pub hidden_dim: u64,
    pub n_heads: u64,
    pub n_kv_heads: u64,
    pub rope_theta: f64,
    pub norm_eps: f64,
    pub vocab_size: u64,
    pub max_position_embeddings: u64,
    pub squared_relu_tanh_clamp_scale: f64,
    pub unemb_logits_in_fp32: bool,
    pub hybrid_layer_pattern: String,

    // Sub-configs
    pub gdp: GdpConfig,
    pub dsa: DsaConfig,
    pub moe: MoeConfig,
    pub wide_residual: WideResidualConfig,
    pub quantization: Option<QuantizationConfig>,
    pub scale_presence: ModuleScalePresence,
    pub vision: Option<VisionConfig>,
    pub mtp: Option<MtpConfig>,

    // Top-level tensors
    pub tok_embeddings: TensorSpec,
    pub final_readout: ResidualReadRef,
    pub output: TensorSpec,

    // Per-block and auxiliary catalogs
    pub blocks: Vec<BlockSpec>,
    pub mtp_weights: Option<MtpWeightsSpec>,
    pub vision_weights: Option<VisionWeightsSpec>,

    // Index verification facts
    pub index_total_size: Option<u64>,
    pub shards: Vec<String>,
    pub total_tensor_count: usize,
    /// Aligned v7 bytes and active bytes per projection. Filled once before placement.
    pub(crate) lossless_sizes: LosslessSizes,
    pub(crate) checkpoint_dir: Option<std::path::PathBuf>,
    v2_census: Option<OpaqueAttachment>,
    weight_shards: BTreeMap<String, String>,
}

impl NemoChonkSpec {
    pub(crate) fn v2_census_attachment<T: SpecAttachment>(&self) -> Option<&T> {
        self.v2_census
            .as_ref()
            .and_then(|slot| slot.0.as_any().downcast_ref::<T>())
    }

    pub(crate) fn set_v2_census_attachment<T: SpecAttachment>(
        &mut self,
        attachment: Option<std::sync::Arc<T>>,
    ) {
        self.v2_census = attachment.map(|value| OpaqueAttachment(value));
    }
    /// Loads and validates `params.json` and the safetensors index (`consolidated.safetensors.index.json`,
    /// falling back to `model.safetensors.index.json`) from a checkpoint directory.
    pub fn from_dir(dir: &Path) -> Result<Self, SpecError> {
        let params_path = dir.join("params.json");
        let params_text = fs::read_to_string(&params_path).map_err(|e| {
            SpecError(format!("read {}: {e}", params_path.display()))
        })?;
        let consolidated = dir.join("consolidated.safetensors.index.json");
        let model_idx = dir.join("model.safetensors.index.json");
        let index_path = if consolidated.is_file() {
            consolidated
        } else if model_idx.is_file() {
            model_idx
        } else {
            return Err(SpecError(format!(
                "no safetensors index found in {} (expected consolidated.safetensors.index.json \
                 or model.safetensors.index.json)",
                dir.display()
            )));
        };
        let index_text = fs::read_to_string(&index_path).map_err(|e| {
            SpecError(format!("read {}: {e}", index_path.display()))
        })?;
        let mut spec = Self::from_params_and_index_json(&params_text, Some(&index_text))?;
        spec.checkpoint_dir = Some(dir.to_owned());
        Ok(spec)
    }

    /// Parses and validates `params.json` without a safetensors index (uses default scale
    /// presence inferred from `params.json["quantization"]`).
    pub fn from_params_json(params_json: &str) -> Result<Self, SpecError> {
        Self::from_params_and_index_json(params_json, None)
    }

    /// Parses and validates `params.json` together with an optional safetensors index JSON.
    ///
    /// When `index_json` is `Some`, every expected tensor is verified present, scale presence is
    /// discovered and checked for all-or-none consistency per module family, any extra/unknown
    /// tensor in `weight_map` is refused, and `metadata.total_size` (if present) is verified to
    /// match [`Self::total_weight_bytes`] byte-for-byte.
    pub fn from_params_and_index_json(
        params_json: &str,
        index_json: Option<&str>,
    ) -> Result<Self, SpecError> {
        let parsed = parse_params(params_json)?;
        let index = match index_json {
            Some(txt) => Some(parse_index_json(txt)?),
            None => None,
        };
        build_spec(parsed, index.as_ref())
    }
}
