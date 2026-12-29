//! Element types, and the names, shapes and bytes of a tensor, a linear weight and the packed experts of a block.

use super::{cadd, checked_product, cmul, SpecError, MXFP4_BLOCK_SIZE};
use super::config::QuantizationConfig;
use super::index::IndexInfo;

/// Physical element storage dtype in a safetensors checkpoint or device state buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorDtype {
    Bf16,
    F32,
    U8,
    Fp8E4m3,
}

impl TensorDtype {
    /// Bytes occupied by one stored element.
    pub const fn elem_bytes(self) -> u64 {
        match self {
            Self::Bf16 => 2,
            Self::F32 => 4,
            Self::U8 | Self::Fp8E4m3 => 1,
        }
    }

    /// Canonical safetensors header dtype tag.
    pub const fn safetensors_tag(self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
            Self::U8 => "U8",
            Self::Fp8E4m3 => "F8_E4M3",
        }
    }
}

/// Number format of a logical weight matrix in the checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WeightFormat {
    /// Plain BF16 matrix (`*.weight: BF16 [out, in]`).
    Bf16,
    /// BF16 weights paired with per-block FP32 power-of-two (UE8M0) FP8 quantization scales
    /// (`*.weight: BF16 [out, in]` + `*.qscale_weight: F32 [out / block_out, in / block_in]`).
    Bf16WithFp8BlockScale {
        block_out: u64,
        block_in: u64,
        ue8m0_scales: bool,
    },
    /// Packed MXFP4 E2M1 codes (`*.weight: U8 [out, in / 2]`, low nibble = even column, high
    /// nibble = odd column) paired with per-32 UE8M0 exponents (`*.weight_scale: U8 [out, in / 32]`).
    Mxfp4 { block_size: u64 },
    /// Plain FP32 tensor (e.g. `router_biases`).
    F32,
}

/// Exact description of one checkpoint tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub dtype: TensorDtype,
    pub shape: Vec<u64>,
    /// Shard filename from the safetensors index, when constructed with an index.
    pub shard: Option<String>,
}

impl TensorSpec {
    pub(super) fn new(
        name: impl Into<String>,
        dtype: TensorDtype,
        shape: Vec<u64>,
        index: Option<&IndexInfo>,
    ) -> Self {
        let name = name.into();
        let shard = index.and_then(|idx| idx.weight_map.get(&name).cloned());
        Self {
            name,
            dtype,
            shape,
            shard,
        }
    }

    /// Total stored elements (product of `shape`).
    pub fn numel(&self) -> Result<u64, SpecError> {
        checked_product(&self.shape, &self.name)
    }

    /// Exact byte size in the safetensors checkpoint.
    pub fn bytes(&self) -> Result<u64, SpecError> {
        cmul(self.numel()?, self.dtype.elem_bytes(), &self.name)
    }
}

/// A linear projection weight and its optional companion scale tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinearWeightSpec {
    pub weight: TensorSpec,
    pub scale: Option<TensorSpec>,
    pub format: WeightFormat,
    pub out_features: u64,
    pub in_features: u64,
}

impl LinearWeightSpec {
    pub(super) fn bf16(
        prefix: &str,
        out_features: u64,
        in_features: u64,
        index: Option<&IndexInfo>,
    ) -> Self {
        Self {
            weight: TensorSpec::new(
                format!("{prefix}.weight"),
                TensorDtype::Bf16,
                vec![out_features, in_features],
                index,
            ),
            scale: None,
            format: WeightFormat::Bf16,
            out_features,
            in_features,
        }
    }

    pub(super) fn maybe_fp8_scaled(
        prefix: &str,
        out_features: u64,
        in_features: u64,
        scaled: bool,
        quant: Option<&QuantizationConfig>,
        index: Option<&IndexInfo>,
    ) -> Result<Self, SpecError> {
        if !scaled {
            return Ok(Self::bf16(prefix, out_features, in_features, index));
        }
        let q = quant.ok_or_else(|| {
            SpecError(format!(
                "internal error: FP8 scale requested for {prefix} without quantization config"
            ))
        })?;
        if out_features % q.block_size_out != 0 || in_features % q.block_size_in != 0 {
            return Err(SpecError(format!(
                "linear weight {prefix} shape [{out_features}, {in_features}] is not divisible by \
                 quantization block [{}, {}]",
                q.block_size_out, q.block_size_in
            )));
        }
        let scale_rows = out_features / q.block_size_out;
        let scale_cols = in_features / q.block_size_in;
        Ok(Self {
            weight: TensorSpec::new(
                format!("{prefix}.weight"),
                TensorDtype::Bf16,
                vec![out_features, in_features],
                index,
            ),
            scale: Some(TensorSpec::new(
                format!("{prefix}.qscale_weight"),
                TensorDtype::F32,
                vec![scale_rows, scale_cols],
                index,
            )),
            format: WeightFormat::Bf16WithFp8BlockScale {
                block_out: q.block_size_out,
                block_in: q.block_size_in,
                ue8m0_scales: q.use_ue8m0_for_qscales,
            },
            out_features,
            in_features,
        })
    }

    /// Total checkpoint bytes for weight + companion scale (if present).
    pub fn bytes(&self) -> Result<u64, SpecError> {
        let w = self.weight.bytes()?;
        match &self.scale {
            Some(s) => cadd(w, s.bytes()?, &self.weight.name),
            None => Ok(w),
        }
    }

    pub(super) fn push_tensors(&self, out: &mut Vec<TensorSpec>) {
        out.push(self.weight.clone());
        if let Some(s) = &self.scale {
            out.push(s.clone());
        }
    }
}

/// Compact description of all `num_experts` routed MXFP4 expert pairs (`w1` and `w2`) in one MoE
/// block or MTP layer.
///
/// Each expert `e` stores four `U8` tensors:
/// - `{prefix}.{e}.w1.weight`: `U8 [expert_hidden_dim, latent_dim / 2]` (E2M1, low nibble = even)
/// - `{prefix}.{e}.w1.weight_scale`: `U8 [expert_hidden_dim, latent_dim / 32]` (UE8M0)
/// - `{prefix}.{e}.w2.weight`: `U8 [latent_dim, expert_hidden_dim / 2]` (E2M1, low nibble = even)
/// - `{prefix}.{e}.w2.weight_scale`: `U8 [latent_dim, expert_hidden_dim / 32]` (UE8M0)
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoutedExpertsSpec {
    pub prefix: String,
    pub num_experts: u64,
    pub latent_dim: u64,
    pub expert_hidden_dim: u64,
    pub format: WeightFormat,
}

impl RoutedExpertsSpec {
    pub fn w1_weight_name(&self, expert: u64) -> String {
        format!("{}.{expert}.w1.weight", self.prefix)
    }

    pub fn w1_scale_name(&self, expert: u64) -> String {
        format!("{}.{expert}.w1.weight_scale", self.prefix)
    }

    pub fn w2_weight_name(&self, expert: u64) -> String {
        format!("{}.{expert}.w2.weight", self.prefix)
    }

    pub fn w2_scale_name(&self, expert: u64) -> String {
        format!("{}.{expert}.w2.weight_scale", self.prefix)
    }

    pub fn w1_weight_shape(&self) -> [u64; 2] {
        [self.expert_hidden_dim, self.latent_dim / 2]
    }

    pub fn w1_scale_shape(&self) -> [u64; 2] {
        [self.expert_hidden_dim, self.latent_dim / MXFP4_BLOCK_SIZE]
    }

    pub fn w2_weight_shape(&self) -> [u64; 2] {
        [self.latent_dim, self.expert_hidden_dim / 2]
    }

    pub fn w2_scale_shape(&self) -> [u64; 2] {
        [self.latent_dim, self.expert_hidden_dim / MXFP4_BLOCK_SIZE]
    }

    /// Bytes for one expert's `w1` and `w2` packed codes plus UE8M0 scales.
    pub fn bytes_per_expert(&self) -> Result<u64, SpecError> {
        let w1_w = checked_product(&self.w1_weight_shape(), "expert w1.weight")?;
        let w1_s = checked_product(&self.w1_scale_shape(), "expert w1.weight_scale")?;
        let w2_w = checked_product(&self.w2_weight_shape(), "expert w2.weight")?;
        let w2_s = checked_product(&self.w2_scale_shape(), "expert w2.weight_scale")?;
        let b1 = cadd(w1_w, w1_s, "expert w1 bytes")?;
        let b2 = cadd(w2_w, w2_s, "expert w2 bytes")?;
        cadd(b1, b2, "expert total bytes")
    }

    /// Total checkpoint bytes across all `num_experts` routed experts in this layer.
    pub fn total_bytes(&self) -> Result<u64, SpecError> {
        cmul(self.num_experts, self.bytes_per_expert()?, "routed experts total bytes")
    }

    /// Number of individual safetensors entries (`num_experts * 4`).
    pub fn tensor_count(&self) -> Result<usize, SpecError> {
        let n = cmul(self.num_experts, 4, "routed experts tensor count")?;
        usize::try_from(n)
            .map_err(|_| SpecError(format!("expert tensor count {n} overflows usize")))
    }

    /// Materializes every expert tensor spec (`num_experts * 4` entries).
    pub fn tensor_specs(&self, index: Option<&IndexInfo>) -> Vec<TensorSpec> {
        let mut out = Vec::with_capacity((self.num_experts as usize) * 4);
        let w1_w_shape = self.w1_weight_shape().to_vec();
        let w1_s_shape = self.w1_scale_shape().to_vec();
        let w2_w_shape = self.w2_weight_shape().to_vec();
        let w2_s_shape = self.w2_scale_shape().to_vec();
        for e in 0..self.num_experts {
            out.push(TensorSpec::new(
                self.w1_weight_name(e),
                TensorDtype::U8,
                w1_w_shape.clone(),
                index,
            ));
            out.push(TensorSpec::new(
                self.w1_scale_name(e),
                TensorDtype::U8,
                w1_s_shape.clone(),
                index,
            ));
            out.push(TensorSpec::new(
                self.w2_weight_name(e),
                TensorDtype::U8,
                w2_w_shape.clone(),
                index,
            ));
            out.push(TensorSpec::new(
                self.w2_scale_name(e),
                TensorDtype::U8,
                w2_s_shape.clone(),
                index,
            ));
        }
        out
    }
}
