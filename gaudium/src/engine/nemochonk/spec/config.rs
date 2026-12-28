//! The parts of `params.json` as they are read: recurrence, attention, experts, residuals, formats, vision and drafter.

use super::{cadd, cmul, SpecError};
use super::tensor::TensorDtype;

/// Gated DeltaProduct (GDP) linear-recurrence geometry from `params.json["gdp"]`.
#[derive(Debug, Clone, PartialEq)]
pub struct GdpConfig {
    pub n_qk_heads: u64,
    pub n_v_heads: u64,
    pub qk_head_dim: u64,
    pub v_head_dim: u64,
    pub conv_kernel_size: u64,
    pub num_householder: u64,
    /// Optional lower clamp on per-head log-decay (`None` on Nano, `Some(-20.0)` on Flash).
    pub decay_lower_bound: Option<f64>,
}

impl GdpConfig {
    /// Width of the query projection (`n_qk_heads * qk_head_dim`).
    pub fn q_dim(&self) -> Result<u64, SpecError> {
        cmul(self.n_qk_heads, self.qk_head_dim, "gdp.q_dim")
    }

    /// Width of the Householder key projection (`n_qk_heads * num_householder * qk_head_dim`).
    pub fn k_dim(&self) -> Result<u64, SpecError> {
        let q = self.q_dim()?;
        cmul(q, self.num_householder, "gdp.k_dim")
    }

    /// Width of the output gate and gated-norm output (`n_v_heads * v_head_dim`).
    pub fn output_dim(&self) -> Result<u64, SpecError> {
        cmul(self.n_v_heads, self.v_head_dim, "gdp.output_dim")
    }

    /// Width of the Householder value projection (`n_v_heads * num_householder * v_head_dim`).
    pub fn v_dim(&self) -> Result<u64, SpecError> {
        let o = self.output_dim()?;
        cmul(o, self.num_householder, "gdp.v_dim")
    }

    /// Total depthwise causal conv1d channels (`q_dim + k_dim + v_dim`).
    pub fn conv_dim(&self) -> Result<u64, SpecError> {
        let qk = cadd(self.q_dim()?, self.k_dim()?, "gdp.q_dim + k_dim")?;
        cadd(qk, self.v_dim()?, "gdp.conv_dim")
    }

    /// Width of the Householder step-strength projection (`n_v_heads * num_householder`).
    pub fn beta_dim(&self) -> Result<u64, SpecError> {
        cmul(self.n_v_heads, self.num_householder, "gdp.beta_dim")
    }

    /// History positions retained in the causal convolution ring (`conv_kernel_size - 1`).
    pub const fn conv_state_len(&self) -> u64 {
        self.conv_kernel_size - 1
    }
}

/// Per-sublayer sparse-indexer sharing mode from `dsa.sharing`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DsaSharing {
    Off,
    Full,
    Shared,
}

/// Deep/Dynamic Sparse Attention (DSA) lightning indexer settings from `dsa` / `mtp.dsa`.
#[derive(Debug, Clone, PartialEq)]
pub struct DsaConfig {
    pub topk: u64,
    pub n_heads: u64,
    pub head_dim: u64,
    pub norm_eps: f64,
    pub fp8_indexer: bool,
    pub fp8_kv_cache: bool,
    /// Per-sublayer sharing vector when explicitly present in `params.json`.
    pub sharing: Option<Vec<DsaSharing>>,
}

impl DsaConfig {
    /// Width of `indexer.wq_b` (`n_heads * head_dim`).
    pub fn q_dim(&self) -> Result<u64, SpecError> {
        cmul(self.n_heads, self.head_dim, "dsa.q_dim")
    }

    /// Fixed scalar factor applied to indexer head weights: `head_dim^(-0.5) * n_heads^(-0.5)`.
    pub fn weights_scale(&self) -> f64 {
        (self.head_dim as f64).powf(-0.5) * (self.n_heads as f64).powf(-0.5)
    }
}

/// Space in which the MoE load-balancing bias is added before top-k expert selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RouterBiasSpace {
    /// `keys = sigmoid(logits) + router_biases` (Nano).
    Score,
    /// `keys = logits + router_biases` (Flash).
    Logit,
}

/// Shortcut latent Mixture-of-Experts geometry from `params.json["moe"]`.
#[derive(Debug, Clone, PartialEq)]
pub struct MoeConfig {
    pub num_experts: u64,
    pub num_experts_per_tok: u64,
    pub num_shared_experts: u64,
    pub expert_hidden_dim: u64,
    pub expert_latent_dim: u64,
    pub routed_scale: f64,
    pub expert_latent_rms_norm: bool,
    pub shortcut_moe_pos1: bool,
    pub use_load_balancing_bias: bool,
    pub router_bias_space: RouterBiasSpace,
}

impl MoeConfig {
    /// Shared-expert intermediate width (`expert_hidden_dim * num_shared_experts`).
    pub fn shared_hidden_dim(&self) -> Result<u64, SpecError> {
        cmul(
            self.expert_hidden_dim,
            self.num_shared_experts,
            "moe.shared_hidden_dim",
        )
    }
}

/// Wide residual stream geometry from `params.json["residual"]["wide_residual"]`.
#[derive(Debug, Clone, PartialEq)]
pub struct WideResidualConfig {
    pub num_residuals: u64,
    pub wide_embedding: bool,
    pub write_init_scale: f64,
    pub retention_init: f64,
    pub max_forget: f64,
}

impl WideResidualConfig {
    /// Bytes per token to represent all `num_residuals` residual streams at width `dim`.
    // TODO(rusty-bends-overhaul): prove stream_bytes_per_token equals inter-card activation bytes.
    pub fn stream_bytes_per_token(&self, dim: u64, dtype: TensorDtype) -> Result<u64, SpecError> {
        let elems = cmul(self.num_residuals, dim, "wide_residual elems/token")?;
        cmul(elems, dtype.elem_bytes(), "wide_residual bytes/token")
    }
}

/// Optional OCP MXFP8 trunk quantization settings from `params.json["quantization"]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantizationConfig {
    pub block_size_out: u64,
    pub block_size_in: u64,
    pub use_ue8m0_for_qscales: bool,
    pub quantize_attn_projections: bool,
    pub quantize_indexer_q_projection: bool,
}

/// Resolved per-module presence of FP8 `qscale_weight` tensors.
///
/// `params.json["quantization"]` enables block FP8 scales on the trunk, while the checkpoint
/// index determines which module families actually ship `qscale_weight` tensors (for example,
/// Nano ships `qscale_weight` on dense FFNs, sparse MQA, indexer `wq_b`, shared experts, and
/// MTP linear/attention/shared-experts, while keeping GDP and latent MoE down/up projections in
/// pure BF16; Flash ships no `qscale_weight` tensors at all).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ModuleScalePresence {
    pub dense_ffn: bool,
    pub sparse_attn: bool,
    pub indexer_q: bool,
    pub shared_experts: bool,
    pub gdp: bool,
    pub latent_moe_proj: bool,
    pub mtp_attn: bool,
    pub mtp_indexer_q: bool,
    pub mtp_shared_experts: bool,
    pub mtp_linear: bool,
}

impl ModuleScalePresence {
    /// Default scale layout when `params.json` declares OCP MXFP8 quantization and no safetensors
    /// index is provided (matches published Nano checkpoints).
    pub fn default_for_quant(quant: Option<&QuantizationConfig>) -> Self {
        match quant {
            None => Self::default(),
            Some(q) => Self {
                dense_ffn: true,
                sparse_attn: q.quantize_attn_projections,
                indexer_q: q.quantize_indexer_q_projection,
                shared_experts: true,
                gdp: false,
                latent_moe_proj: false,
                mtp_attn: q.quantize_attn_projections,
                mtp_indexer_q: q.quantize_indexer_q_projection,
                mtp_shared_experts: true,
                mtp_linear: true,
            },
        }
    }
}

/// Vision encoder and patch-merger projector geometry from `params.json["vision_encoder"]`.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionConfig {
    pub image_token_id: u32,
    pub image_break_token_id: u32,
    pub image_end_token_id: u32,
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub num_hidden_layers: u64,
    pub num_attention_heads: u64,
    pub num_channels: u64,
    pub image_size: u64,
    pub max_image_size: u64,
    pub patch_size: u64,
    pub spatial_merge_size: u64,
    pub rope_theta: f64,
    pub add_pre_mm_projector_layer_norm: bool,
    pub adapter_bias: bool,
    pub projector_gelu_tanh_approximate: bool,
}

impl VisionConfig {
    pub const fn head_dim(&self) -> u64 {
        self.hidden_size / self.num_attention_heads
    }

    /// Input feature width of `patch_merger.merging_layer` (`hidden_size * spatial_merge_size^2`).
    pub fn merge_in_dim(&self) -> Result<u64, SpecError> {
        let sq = cmul(
            self.spatial_merge_size,
            self.spatial_merge_size,
            "vision spatial_merge_size^2",
        )?;
        cmul(self.hidden_size, sq, "vision merge_in_dim")
    }

    /// Maximum patches along one image side (`max_image_size / patch_size`).
    pub const fn max_grid_side(&self) -> u64 {
        self.max_image_size / self.patch_size
    }

    /// Maximum merged visual tokens for a square `max_image_size x max_image_size` image.
    pub fn max_merged_tokens(&self) -> Result<u64, SpecError> {
        let side = self.max_grid_side() / self.spatial_merge_size;
        cmul(side, side, "vision max_merged_tokens")
    }
}

/// Multi-Token Prediction (MTP) drafter configuration from `params.json["mtp"]`.
#[derive(Debug, Clone, PartialEq)]
pub struct MtpConfig {
    pub n_layers: u64,
    pub depth: u64,
    pub is_moe: bool,
    /// When `true` (Nano), MTP routed experts read the pre-attention residual through
    /// `mtp_layers.{i}.shortcut_moe_pre_norm`. When `false` (Flash), they read `ffn_norm`.
    pub shortcut_moe: bool,
    pub dsa: DsaConfig,
}
