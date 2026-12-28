//! The tensors of the MTP drafter and of the vision tower.

use super::{cadd, SpecError};
use super::block::{MoeBlockTensors, SparseMqaBlockTensors, TensorGroup};
use super::tensor::{LinearWeightSpec, TensorSpec};

/// Tensors of one MTP decoder layer (`mtp_layers.{layer_idx}.*`).
///
/// Unlike trunk blocks, MTP uses a single residual stream of width `dim` (no wide residual
/// logits). When `shortcut_moe_pre_norm` is `Some` (Nano), routed experts read the pre-attention
/// residual through it; when `None` (Flash), they read `ffn_norm`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpLayerTensors {
    pub layer_idx: usize,
    pub attention_norm: TensorSpec,
    pub attention: SparseMqaBlockTensors,
    pub ffn_norm: TensorSpec,
    pub shortcut_moe_pre_norm: Option<TensorSpec>,
    pub moe: MoeBlockTensors,
}

impl MtpLayerTensors {
    pub fn weight_bytes(&self) -> Result<u64, SpecError> {
        let mut t = cadd(
            self.attention_norm.bytes()?,
            self.attention.bytes()?,
            "mtp layer attn",
        )?;
        t = cadd(t, self.ffn_norm.bytes()?, "mtp layer ffn_norm")?;
        if let Some(sn) = &self.shortcut_moe_pre_norm {
            t = cadd(t, sn.bytes()?, "mtp shortcut norm")?;
        }
        cadd(t, self.moe.total_bytes()?, "mtp layer total")
    }

    /// As [`BlockSpec::group`].
    pub(super) fn group(&self) -> TensorGroup<'_> {
        let mut out = vec![self.attention_norm.clone()];
        self.attention.push_tensors(&mut out);
        out.push(self.ffn_norm.clone());
        out.extend(self.shortcut_moe_pre_norm.clone());
        self.moe.push_non_expert_tensors(&mut out);
        (out, Some(&self.moe.experts))
    }
}

/// Complete tensor catalog of the built-in MTP drafter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpWeightsSpec {
    pub norm_e: TensorSpec,
    pub norm_h: TensorSpec,
    /// Input projection `[dim, 2 * dim]` taking `[RMSNorm(embed) || RMSNorm(hidden)]`.
    pub linear: LinearWeightSpec,
    pub layers: Vec<MtpLayerTensors>,
    pub norm: TensorSpec,
}

impl MtpWeightsSpec {
    pub fn weight_bytes(&self) -> Result<u64, SpecError> {
        let mut t = cadd(self.norm_e.bytes()?, self.norm_h.bytes()?, "mtp input norms")?;
        t = cadd(t, self.linear.bytes()?, "mtp linear")?;
        t = cadd(t, self.norm.bytes()?, "mtp final norm")?;
        for l in &self.layers {
            t = cadd(t, l.weight_bytes()?, "mtp layers total")?;
        }
        Ok(t)
    }

    /// The tensors outside the layers.
    pub(super) fn push_shared_tensors(&self, out: &mut Vec<TensorSpec>) {
        out.push(self.norm_e.clone());
        out.push(self.norm_h.clone());
        self.linear.push_tensors(out);
        out.push(self.norm.clone());
    }
}

/// Tensors of one Pixtral-style vision transformer layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionLayerTensors {
    pub layer_idx: usize,
    pub attention_norm: TensorSpec,
    pub wq: TensorSpec,
    pub wk: TensorSpec,
    pub wv: TensorSpec,
    pub wo: TensorSpec,
    pub ffn_norm: TensorSpec,
    pub w1: TensorSpec,
    pub w2: TensorSpec,
    pub w3: TensorSpec,
}

impl VisionLayerTensors {
    pub fn weight_bytes(&self) -> Result<u64, SpecError> {
        let mut t = 0u64;
        for s in [
            &self.attention_norm,
            &self.wq,
            &self.wk,
            &self.wv,
            &self.wo,
            &self.ffn_norm,
            &self.w1,
            &self.w2,
            &self.w3,
        ] {
            t = cadd(t, s.bytes()?, "vision layer bytes")?;
        }
        Ok(t)
    }

    fn push_tensors(&self, out: &mut Vec<TensorSpec>) {
        out.push(self.attention_norm.clone());
        out.push(self.wq.clone());
        out.push(self.wk.clone());
        out.push(self.wv.clone());
        out.push(self.wo.clone());
        out.push(self.ffn_norm.clone());
        out.push(self.w1.clone());
        out.push(self.w2.clone());
        out.push(self.w3.clone());
    }
}

/// Complete tensor catalog of the vision encoder, patch merger, and language adapter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionWeightsSpec {
    pub patch_conv: TensorSpec,
    pub ln_pre: TensorSpec,
    pub layers: Vec<VisionLayerTensors>,
    pub pre_mm_projector_norm: TensorSpec,
    pub patch_merger: TensorSpec,
    pub adapter_w_in: TensorSpec,
    pub adapter_w_out: TensorSpec,
}

impl VisionWeightsSpec {
    pub fn weight_bytes(&self) -> Result<u64, SpecError> {
        let mut t = cadd(
            self.patch_conv.bytes()?,
            self.ln_pre.bytes()?,
            "vision stem bytes",
        )?;
        for l in &self.layers {
            t = cadd(t, l.weight_bytes()?, "vision transformer bytes")?;
        }
        for s in [
            &self.pre_mm_projector_norm,
            &self.patch_merger,
            &self.adapter_w_in,
            &self.adapter_w_out,
        ] {
            t = cadd(t, s.bytes()?, "vision projector bytes")?;
        }
        Ok(t)
    }

    pub(super) fn push_tensors(&self, out: &mut Vec<TensorSpec>) {
        out.push(self.patch_conv.clone());
        out.push(self.ln_pre.clone());
        for l in &self.layers {
            l.push_tensors(out);
        }
        out.push(self.pre_mm_projector_norm.clone());
        out.push(self.patch_merger.clone());
        out.push(self.adapter_w_in.clone());
        out.push(self.adapter_w_out.clone());
    }
}
