//! MTP MoE, dense FFN, and final LM head weight plans and HBM span binding.

use super::*;
use crate::engine::nemochonk::cards::fp8_linear::fits_fp8_linear;

/// Exact HBM layout of one single-stream MTP MoE layer (`mtp_layers.{i}`), sharing the same
/// MXFP4 expert pools and dense router/latent/shared projections as trunk MoE blocks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MtpMoeWeightsPlan {
    pub layer_idx: usize,
    pub dim: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub latent_dim: u32,
    pub expert_hidden_dim: u32,
    pub shared_hidden_dim: u32,
    pub shortcut_moe: bool,
    pub proj_precision: DensePrecision,
    pub w1_extents: W4TiledExtents,
    pub w2_extents: W4TiledExtents,

    pub shortcut_norm_w: Option<SpanSlice>,
    pub ffn_norm_w: SpanSlice,
    pub gate_w: SpanSlice,
    pub router_biases: SpanSlice,
    pub down_proj_w: SpanSlice,
    pub down_proj_scale: Option<SpanSlice>,
    pub latent_norm_w: SpanSlice,
    pub up_proj_w: SpanSlice,
    pub up_proj_scale: Option<SpanSlice>,
    pub shared_w1: SpanSlice,
    pub shared_w1_scale: Option<SpanSlice>,
    pub shared_w2: SpanSlice,
    pub shared_w2_scale: Option<SpanSlice>,
    pub w1_codes: SpanSlice,
    pub w1_scales: SpanSlice,
    pub w2_codes: SpanSlice,
    pub w2_scales: SpanSlice,

    pub total_bytes: u64,
    pub host_upload_scratch: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct MtpMoeWeightSpans {
    pub shortcut_norm_w: Option<Span>,
    pub ffn_norm_w: Span,
    pub gate_w: Span,
    pub router_biases: Span,
    pub down_proj_w: Span,
    pub down_proj_scale: Option<Span>,
    pub latent_norm_w: Span,
    pub up_proj_w: Span,
    pub up_proj_scale: Option<Span>,
    pub shared_w1: Span,
    pub shared_w1_scale: Option<Span>,
    pub shared_w2: Span,
    pub shared_w2_scale: Option<Span>,
    pub w1_codes: Span,
    pub w1_scales: Span,
    pub w2_codes: Span,
    pub w2_scales: Span,
}

impl MtpMoeWeightsPlan {
    pub fn from_spec(spec: &NemoChonkSpec, layer_idx: usize) -> Result<Self, String> {
        Self::from_spec_with_precision(spec, layer_idx, DensePrecision::Bf16)
    }

    // TODO(rusty-bends-overhaul): when proj_precision == Fp8, down_proj/up_proj/shared_w1/shared_w2
    // satisfy fits_fp8_linear(k, n), every scale slice is 128B-aligned, and all slices are pairwise
    // disjoint within total_bytes.
    pub fn from_spec_with_precision(
        spec: &NemoChonkSpec,
        layer_idx: usize,
        proj_precision: DensePrecision,
    ) -> Result<Self, String> {
        let mtp = spec
            .mtp
            .as_ref()
            .ok_or("model spec has no MTP configuration")?;
        let mtp_w = spec
            .mtp_weights
            .as_ref()
            .ok_or("model spec has no MTP weight catalog")?;
        let layer = mtp_w
            .layers
            .get(layer_idx)
            .ok_or_else(|| format!("MTP layer {layer_idx} out of range"))?;
        if !mtp.is_moe {
            return Err(format!("MTP layer {layer_idx} is not an MoE layer"));
        }
        let d = spec.dim;
        let e = spec.moe.num_experts;
        let k = spec.moe.num_experts_per_tok;
        let d_lat = spec.moe.expert_latent_dim;
        let d_exp = spec.moe.expert_hidden_dim;
        let d_sh = spec.moe.shared_hidden_dim().map_err(|err| err.to_string())?;
        let du = u32::try_from(d).map_err(|_| "dim exceeds u32")?;
        let d_lat_u = u32::try_from(d_lat).map_err(|_| "latent_dim exceeds u32")?;
        let d_sh_u = u32::try_from(d_sh).map_err(|_| "shared_hidden_dim exceeds u32")?;
        if proj_precision == DensePrecision::Fp8
            && (!fits_fp8_linear(du, d_lat_u)
                || !fits_fp8_linear(d_lat_u, du)
                || !fits_fp8_linear(du, d_sh_u)
                || !fits_fp8_linear(d_sh_u, du))
        {
            return Err(format!(
                "FP8 MTP MoE layer {layer_idx} dims (dim={d}, latent_dim={d_lat}, shared_hidden_dim={d_sh}) incompatible with Gaudi 2 FP8 linear walks"
            ));
        }
        let w1_extents = W4Format::MXFP4.tiled_extents(d_exp, d_lat, e)?;
        let w2_extents = W4Format::MXFP4.tiled_extents(d_lat, d_exp, e)?;

        let mut cur = LayoutCursor::new();
        let mut take = |bytes: u64| -> Result<SpanSlice, String> {
            let (offset, bytes) = cur.alloc(bytes)?;
            Ok(SpanSlice { offset, bytes })
        };
        let d_bf16 = d.checked_mul(2).ok_or("dim bf16 overflow")?;
        let elem = match proj_precision {
            DensePrecision::Bf16 => 2u64,
            DensePrecision::Fp8 => 1u64,
        };
        let shortcut_norm_w = if layer.shortcut_moe_pre_norm.is_some() {
            Some(take(d_bf16)?)
        } else {
            None
        };
        let ffn_norm_w = take(d_bf16)?;
        let gate_w = take(e.checked_mul(d).and_then(|v| v.checked_mul(2)).ok_or("gate bytes")?)?;
        let router_biases = take(e.checked_mul(4).ok_or("router_biases bytes")?)?;
        let down_proj_w = take(d_lat.checked_mul(d).and_then(|v| v.checked_mul(elem)).ok_or("down_proj bytes")?)?;
        let down_proj_scale = match proj_precision {
            DensePrecision::Bf16 => None,
            DensePrecision::Fp8 => Some(take(d_lat.checked_mul(2).ok_or("down_proj_scale bytes")?)?),
        };
        let latent_norm_w = take(d_lat.checked_mul(2).ok_or("latent_norm bytes")?)?;
        let up_proj_w = take(d.checked_mul(d_lat).and_then(|v| v.checked_mul(elem)).ok_or("up_proj bytes")?)?;
        let up_proj_scale = match proj_precision {
            DensePrecision::Bf16 => None,
            DensePrecision::Fp8 => Some(take(d_bf16)?),
        };
        let shared_w1 = take(d_sh.checked_mul(d).and_then(|v| v.checked_mul(elem)).ok_or("shared_w1 bytes")?)?;
        let shared_w1_scale = match proj_precision {
            DensePrecision::Bf16 => None,
            DensePrecision::Fp8 => Some(take(d_sh.checked_mul(2).ok_or("shared_w1_scale bytes")?)?),
        };
        let shared_w2 = take(d.checked_mul(d_sh).and_then(|v| v.checked_mul(elem)).ok_or("shared_w2 bytes")?)?;
        let shared_w2_scale = match proj_precision {
            DensePrecision::Bf16 => None,
            DensePrecision::Fp8 => Some(take(d_bf16)?),
        };
        let w1_codes = take(w1_extents.code_bytes)?;
        let w1_scales = take(w1_extents.scale_bytes)?;
        let w2_codes = take(w2_extents.code_bytes)?;
        let w2_scales = take(w2_extents.scale_bytes)?;

        let chunk_e = e.min(16);
        let packed_chunk = (w1_extents.expert_code_bytes() + w1_extents.expert_scale_bytes())
            .max(w2_extents.expert_code_bytes() + w2_extents.expert_scale_bytes())
            .saturating_mul(chunk_e);
        let bf16_shared = d_sh.checked_mul(d).and_then(|v| v.checked_mul(2)).ok_or("bf16 shared bytes")?;
        let host_upload_scratch = bf16_shared.max(packed_chunk);

        Ok(Self {
            layer_idx,
            dim: du,
            num_experts: u32::try_from(e).map_err(|_| "num_experts exceeds u32")?,
            top_k: u32::try_from(k).map_err(|_| "top_k exceeds u32")?,
            latent_dim: d_lat_u,
            expert_hidden_dim: u32::try_from(d_exp).map_err(|_| "expert_hidden_dim exceeds u32")?,
            shared_hidden_dim: d_sh_u,
            shortcut_moe: mtp.shortcut_moe,
            proj_precision,
            w1_extents,
            w2_extents,
            shortcut_norm_w,
            ffn_norm_w,
            gate_w,
            router_biases,
            down_proj_w,
            down_proj_scale,
            latent_norm_w,
            up_proj_w,
            up_proj_scale,
            shared_w1,
            shared_w1_scale,
            shared_w2,
            shared_w2_scale,
            w1_codes,
            w1_scales,
            w2_codes,
            w2_scales,
            total_bytes: cur.total_bytes(),
            host_upload_scratch,
        })
    }

    pub fn bind(&self, base: Span) -> Result<MtpMoeWeightSpans, String> {
        Ok(MtpMoeWeightSpans {
            shortcut_norm_w: self.shortcut_norm_w.map(|sl| sl.bind(base)).transpose()?,
            ffn_norm_w: self.ffn_norm_w.bind(base)?,
            gate_w: self.gate_w.bind(base)?,
            router_biases: self.router_biases.bind(base)?,
            down_proj_w: self.down_proj_w.bind(base)?,
            down_proj_scale: self.down_proj_scale.map(|sl| sl.bind(base)).transpose()?,
            latent_norm_w: self.latent_norm_w.bind(base)?,
            up_proj_w: self.up_proj_w.bind(base)?,
            up_proj_scale: self.up_proj_scale.map(|sl| sl.bind(base)).transpose()?,
            shared_w1: self.shared_w1.bind(base)?,
            shared_w1_scale: self.shared_w1_scale.map(|sl| sl.bind(base)).transpose()?,
            shared_w2: self.shared_w2.bind(base)?,
            shared_w2_scale: self.shared_w2_scale.map(|sl| sl.bind(base)).transpose()?,
            w1_codes: self.w1_codes.bind(base)?,
            w1_scales: self.w1_scales.bind(base)?,
            w2_codes: self.w2_codes.bind(base)?,
            w2_scales: self.w2_scales.bind(base)?,
        })
    }
}

/// Exact HBM layout of one Dense clamped squared-ReLU FFN block (`-`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseFfnWeightsPlan {
    pub block_idx: usize,
    pub dim: u32,
    pub hidden_dim: u32,
    pub num_streams: u32,
    pub dense_precision: DensePrecision,
    pub ffn_read_logit: SpanSlice,
    pub ffn_norm_w: SpanSlice,
    pub ffn_write_logit: SpanSlice,
    pub ffn_retention_logit: SpanSlice,
    pub w1: SpanSlice,
    pub w1_scale: Option<SpanSlice>,
    pub w2: SpanSlice,
    pub w2_scale: Option<SpanSlice>,
    pub total_bytes: u64,
    pub host_upload_scratch: u64,
}

pub mod dense_keys {
    pub const FFN_READ_LOGIT: &str = "ffn_read_logit";
    pub const FFN_NORM_W: &str = "ffn_norm_w";
    pub const FFN_WRITE_LOGIT: &str = "ffn_write_logit";
    pub const FFN_RETENTION_LOGIT: &str = "ffn_retention_logit";
    pub const W1: &str = "w1";
    pub const W1_SCALE: &str = "w1_scale";
    pub const W2: &str = "w2";
    pub const W2_SCALE: &str = "w2_scale";
}

#[derive(Clone, Copy, Debug)]
pub struct DenseFfnWeightSpans {
    pub ffn_read_logit: Span,
    pub ffn_norm_w: Span,
    pub ffn_write_logit: Span,
    pub ffn_retention_logit: Span,
    pub w1: Span,
    pub w1_scale: Option<Span>,
    pub w2: Span,
    pub w2_scale: Option<Span>,
}

impl DenseFfnWeightsPlan {
    pub fn from_block(spec: &NemoChonkSpec, block: &BlockSpec) -> Result<Self, String> {
        Self::from_block_with_precision(spec, block, DensePrecision::Bf16)
    }

    pub fn from_block_with_precision(
        spec: &NemoChonkSpec,
        block: &BlockSpec,
        dense_precision: DensePrecision,
    ) -> Result<Self, String> {
        let Some(FfnSpec::Dense(_)) = &block.ffn else {
            return Err(format!("block {} is not a Dense FFN block", block.block_idx));
        };
        let d = spec.dim;
        let h = spec.hidden_dim;
        let s = spec.wide_residual.num_residuals;
        if d == 0 || d % 128 != 0 || h == 0 || h % 128 != 0 {
            return Err(format!(
                "Dense FFN dims (dim={d}, hidden_dim={h}) must be positive multiples of 128"
            ));
        }
        if dense_precision == DensePrecision::Fp8 && (d % 256 != 0 || h % 256 != 0) {
            return Err(format!(
                "FP8 Dense FFN requires dim ({d}) and hidden_dim ({h}) divisible by 256"
            ));
        }
        let mut cur = LayoutCursor::new();
        let mut take = |bytes: u64| -> Result<SpanSlice, String> {
            let (offset, bytes) = cur.alloc(bytes)?;
            Ok(SpanSlice { offset, bytes })
        };
        let s_f32 = s.checked_mul(4).ok_or("stream f32 overflow")?;
        let d_bf16 = d.checked_mul(2).ok_or("dim bf16 overflow")?;
        let elem = match dense_precision {
            DensePrecision::Bf16 => 2u64,
            DensePrecision::Fp8 => 1u64,
        };
        let mat_bytes = h.checked_mul(d).and_then(|v| v.checked_mul(elem)).ok_or("dense mat bytes")?;
        let ffn_read_logit = take(s_f32)?;
        let ffn_norm_w = take(d_bf16)?;
        let ffn_write_logit = take(s_f32)?;
        let ffn_retention_logit = take(s_f32)?;
        let w1 = take(mat_bytes)?;
        let w1_scale = match dense_precision {
            DensePrecision::Bf16 => None,
            DensePrecision::Fp8 => Some(take(h.checked_mul(2).ok_or("w1_scale bytes")?)?),
        };
        let w2 = take(mat_bytes)?;
        let w2_scale = match dense_precision {
            DensePrecision::Bf16 => None,
            DensePrecision::Fp8 => Some(take(d_bf16)?),
        };
        let bf16_mat = h.checked_mul(d).and_then(|v| v.checked_mul(2)).ok_or("bf16 mat")?;
        Ok(Self {
            block_idx: block.block_idx,
            dim: u32::try_from(d).map_err(|_| "dim exceeds u32")?,
            hidden_dim: u32::try_from(h).map_err(|_| "hidden_dim exceeds u32")?,
            num_streams: u32::try_from(s).map_err(|_| "num_streams exceeds u32")?,
            dense_precision,
            ffn_read_logit,
            ffn_norm_w,
            ffn_write_logit,
            ffn_retention_logit,
            w1,
            w1_scale,
            w2,
            w2_scale,
            total_bytes: cur.total_bytes(),
            host_upload_scratch: bf16_mat,
        })
    }

    pub fn bind(&self, base: Span) -> Result<DenseFfnWeightSpans, String> {
        Ok(DenseFfnWeightSpans {
            ffn_read_logit: self.ffn_read_logit.bind(base)?,
            ffn_norm_w: self.ffn_norm_w.bind(base)?,
            ffn_write_logit: self.ffn_write_logit.bind(base)?,
            ffn_retention_logit: self.ffn_retention_logit.bind(base)?,
            w1: self.w1.bind(base)?,
            w1_scale: self.w1_scale.map(|sl| sl.bind(base)).transpose()?,
            w2: self.w2.bind(base)?,
            w2_scale: self.w2_scale.map(|sl| sl.bind(base)).transpose()?,
        })
    }

    pub fn bind_map(&self, base: Span) -> Result<BTreeMap<String, Span>, String> {
        let s = self.bind(base)?;
        let mut m = BTreeMap::new();
        for (k, v) in [
            (dense_keys::FFN_READ_LOGIT, s.ffn_read_logit),
            (dense_keys::FFN_NORM_W, s.ffn_norm_w),
            (dense_keys::FFN_WRITE_LOGIT, s.ffn_write_logit),
            (dense_keys::FFN_RETENTION_LOGIT, s.ffn_retention_logit),
            (dense_keys::W1, s.w1),
            (dense_keys::W2, s.w2),
        ] {
            m.insert(k.to_owned(), v);
        }
        if let Some(sc) = s.w1_scale {
            m.insert(dense_keys::W1_SCALE.to_owned(), sc);
        }
        if let Some(sc) = s.w2_scale {
            m.insert(dense_keys::W2_SCALE.to_owned(), sc);
        }
        Ok(m)
    }
}

impl DenseFfnWeightSpans {
    pub fn from_map(weights: &BTreeMap<String, Span>, block_idx: usize) -> Result<Self, String> {
        let get = |name: &str| -> Result<Span, String> {
            weights
                .get(name)
                .copied()
                .ok_or_else(|| format!("Dense FFN block {block_idx} missing weight span '{name}'"))
        };
        Ok(Self {
            ffn_read_logit: get(dense_keys::FFN_READ_LOGIT)?,
            ffn_norm_w: get(dense_keys::FFN_NORM_W)?,
            ffn_write_logit: get(dense_keys::FFN_WRITE_LOGIT)?,
            ffn_retention_logit: get(dense_keys::FFN_RETENTION_LOGIT)?,
            w1: get(dense_keys::W1)?,
            w1_scale: weights.get(dense_keys::W1_SCALE).copied(),
            w2: get(dense_keys::W2)?,
            w2_scale: weights.get(dense_keys::W2_SCALE).copied(),
        })
    }
}

/// Exact HBM layout for final readout + norm + LM head (last card).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeadWeightsPlan {
    pub dim: u32,
    pub vocab_size: u32,
    pub num_streams: u32,
    pub unemb_logits_in_fp32: bool,
    pub precision: DensePrecision,
    pub final_read_logit: SpanSlice,
    pub final_norm_w: SpanSlice,
    pub output_w: SpanSlice,
    pub output_w_scale: Option<SpanSlice>,
    pub total_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct HeadWeightSpans {
    pub final_read_logit: Span,
    pub final_norm_w: Span,
    pub output_w: Span,
    pub output_w_scale: Option<Span>,
}

impl HeadWeightsPlan {
    pub fn from_spec(spec: &NemoChonkSpec) -> Result<Self, String> {
        Self::from_spec_with_precision(spec, DensePrecision::Bf16)
    }

    // TODO(rusty-bends-overhaul): when precision == Fp8, fits_fp8_linear(dim, vocab_size) holds,
    // output_w is vocab_size * dim bytes, output_w_scale is vocab_size * 2 bytes (128B-aligned),
    // and all slices are pairwise disjoint within total_bytes.
    pub fn from_spec_with_precision(
        spec: &NemoChonkSpec,
        precision: DensePrecision,
    ) -> Result<Self, String> {
        let d = spec.dim;
        let v = spec.vocab_size;
        let s = spec.wide_residual.num_residuals;
        if d == 0 || d % 128 != 0 || v == 0 || v % 128 != 0 {
            return Err(format!(
                "Head dims (dim={d}, vocab={v}) must be positive multiples of 128"
            ));
        }
        let du = u32::try_from(d).map_err(|_| "dim exceeds u32")?;
        let vu = u32::try_from(v).map_err(|_| "vocab_size exceeds u32")?;
        if precision == DensePrecision::Fp8 && !fits_fp8_linear(du, vu) {
            return Err(format!(
                "FP8 target LM head dims (dim={d}, vocab={v}) incompatible with Gaudi 2 FP8 linear walks"
            ));
        }
        let mut cur = LayoutCursor::new();
        let mut take = |bytes: u64| -> Result<SpanSlice, String> {
            let (offset, bytes) = cur.alloc(bytes)?;
            Ok(SpanSlice { offset, bytes })
        };
        let elem = match precision {
            DensePrecision::Bf16 => 2u64,
            DensePrecision::Fp8 => 1u64,
        };
        let final_read_logit = take(s.checked_mul(4).ok_or("final_read_logit bytes")?)?;
        let final_norm_w = take(d.checked_mul(2).ok_or("final_norm_w bytes")?)?;
        let output_w = take(v.checked_mul(d).and_then(|x| x.checked_mul(elem)).ok_or("output_w bytes")?)?;
        let output_w_scale = match precision {
            DensePrecision::Bf16 => None,
            DensePrecision::Fp8 => Some(take(v.checked_mul(2).ok_or("output_w_scale bytes")?)?),
        };
        Ok(Self {
            dim: du,
            vocab_size: vu,
            num_streams: u32::try_from(s).map_err(|_| "num_streams exceeds u32")?,
            unemb_logits_in_fp32: spec.unemb_logits_in_fp32,
            precision,
            final_read_logit,
            final_norm_w,
            output_w,
            output_w_scale,
            total_bytes: cur.total_bytes(),
        })
    }

    /// Whether the target LM head produces FP32 logits (`true` for BF16 head with
    /// `unemb_logits_in_fp32`, `false` for BF16-output FP8 target LM head).
    #[inline]
    pub const fn logits_in_fp32(&self) -> bool {
        self.unemb_logits_in_fp32 && matches!(self.precision, DensePrecision::Bf16)
    }

    /// Bytes per target logit element (`4` for FP32, `2` for BF16).
    #[inline]
    pub const fn logit_elem_bytes(&self) -> u64 {
        if self.logits_in_fp32() { 4 } else { 2 }
    }

    pub fn bind(&self, base: Span) -> Result<HeadWeightSpans, String> {
        Ok(HeadWeightSpans {
            final_read_logit: self.final_read_logit.bind(base)?,
            final_norm_w: self.final_norm_w.bind(base)?,
            output_w: self.output_w.bind(base)?,
            output_w_scale: self.output_w_scale.map(|sl| sl.bind(base)).transpose()?,
        })
    }
}

