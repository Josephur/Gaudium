//! Where every weight and buffer of a card stage lies: sizes, offsets and the arena plan.

use crate::engine::nemochonk::cards::decode_stage_join::listable;
use crate::engine::nemochonk::cards::fp8_linear::fits_fp8_linear;
use super::formats::StageFormats;
use crate::engine::draft_shortlist::{groups, DraftShortlistConfig};
use crate::engine::nemochonk::cards::placement::{CardStagePlan, PlacementPlan};
use crate::engine::nemochonk::experts::weights::{
    DenseFfnWeightsPlan, DensePrecision, HeadWeightsPlan, LayoutCursor, MoeWeightsPlan,
    MtpMoeWeightSpans, MtpMoeWeightsPlan, SpanSlice,
};
use crate::engine::nemochonk::recurrent::GdpGeometry;
use crate::engine::nemochonk::spec::{
    BlockSpec, FfnSpec, MixerSpec, MtpLayerTensors, NemoChonkSpec, StatePlanOpts,
};
use crate::engine::nemochonk::state::{LaneStatePlan, StateLayoutConfig};
use g2cf_exec::arena::Span;

/// Rounds `n` up to a positive multiple of 128 for packed MME `direct_dense::bf16_nk` outputs.
#[inline]
pub const fn mme_pad_128(n: u64) -> u64 {
    if n == 0 {
        128
    } else {
        n.next_multiple_of(128)
    }
}

/// Exact HBM layout of one Gated DeltaProduct (GDP) mixer's resident weights and wide-residual
/// mixer reader/writer parameters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GdpWeightsPlan {
    pub block_idx: usize,
    pub dim: u32,
    pub heads: u32,
    pub num_streams: u32,
    pub decay_pad_rows: u32,
    pub beta_pad_rows: u32,
    /// Storage and execution precision for the large linear projections (`wqkv`, `wo_gate`, `wo`).
    /// `w_decay_pad`, `w_beta_pad`, `conv_w`, `a_log`, `dt_bias`, `o_norm`, and residual norms/logits stay BF16/FP32.
    pub proj_precision: DensePrecision,

    pub mixer_read_logit: SpanSlice,
    pub mixer_norm_w: SpanSlice,
    pub mixer_write_logit: SpanSlice,
    pub mixer_retention_logit: SpanSlice,

    /// Contiguous `[704 * H, dim]` stack `[wq; wk; wv]` (BF16 or FP8-143) for a single fused QKV MME GEMM.
    pub wqkv: SpanSlice,
    pub wq: SpanSlice,
    pub wk: SpanSlice,
    pub wv: SpanSlice,
    /// Contiguous `[704 * H]` BF16 per-output-row FP8 scales `[wq_scale; wk_scale; wv_scale]` when `Fp8`.
    pub wqkv_scale: Option<SpanSlice>,
    pub wq_scale: Option<SpanSlice>,
    pub wk_scale: Option<SpanSlice>,
    pub wv_scale: Option<SpanSlice>,

    pub wo_gate: SpanSlice,
    pub wo_gate_scale: Option<SpanSlice>,
    pub wo: SpanSlice,
    pub wo_scale: Option<SpanSlice>,
    /// Zero-padded `[decay_pad_rows, dim]` BF16 (`rows 0..H` real).
    pub w_decay_pad: SpanSlice,
    /// Zero-padded `[beta_pad_rows, dim]` BF16 (`rows 0..3*H` real).
    pub w_beta_pad: SpanSlice,
    /// Transposed `[4, 704 * H]` BF16 matching `gdp_prep`/`gdp_preps`/`gdp_prepj`.
    pub conv_w: SpanSlice,
    /// Zero-padded `[64]` FP32 matching `gdp_gate`.
    pub a_log: SpanSlice,
    /// Zero-padded `[64]` FP32 matching `gdp_gate`.
    pub dt_bias: SpanSlice,
    /// `[64 * H]` BF16 matching `gdp_post`.
    pub o_norm: SpanSlice,

    pub total_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct GdpWeightSpans {
    pub proj_precision: DensePrecision,
    pub mixer_read_logit: Span,
    pub mixer_norm_w: Span,
    pub mixer_write_logit: Span,
    pub mixer_retention_logit: Span,
    pub wqkv: Span,
    pub wq: Span,
    pub wk: Span,
    pub wv: Span,
    pub wqkv_scale: Option<Span>,
    pub wo_gate: Span,
    pub wo_gate_scale: Option<Span>,
    pub wo: Span,
    pub wo_scale: Option<Span>,
    pub w_decay_pad: Span,
    pub w_beta_pad: Span,
    pub conv_w: Span,
    pub a_log: Span,
    pub dt_bias: Span,
    pub o_norm: Span,
}

impl GdpWeightsPlan {
    pub fn from_block(spec: &NemoChonkSpec, block: &BlockSpec) -> Result<Self, String> {
        Self::from_block_with_precision(spec, block, DensePrecision::Bf16)
    }

    // TODO(proof #1217): when proj_precision == Fp8, every large projection (wqkv, wo_gate, wo)
    // satisfies fits_fp8_linear(k, n), sub-slices wq/wk/wv and wq_scale/wk_scale/wv_scale are 128B-aligned
    // and partition wqkv / wqkv_scale without overlap, and all slices fit in total_bytes.
    pub fn from_block_with_precision(
        spec: &NemoChonkSpec,
        block: &BlockSpec,
        proj_precision: DensePrecision,
    ) -> Result<Self, String> {
        let MixerSpec::Gdp(_) = &block.mixer else {
            return Err(format!("block {} is not a GDP mixer", block.block_idx));
        };
        let geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps)
            .map_err(|e| format!("GDP block {}: {e}", block.block_idx))?;
        let d = spec.dim;
        let s = spec.wide_residual.num_residuals;
        let h = u64::from(geom.heads);
        let q_dim = spec.gdp.q_dim().map_err(|e| e.to_string())?;
        let k_dim = spec.gdp.k_dim().map_err(|e| e.to_string())?;
        let v_dim = spec.gdp.v_dim().map_err(|e| e.to_string())?;
        let conv_dim = spec.gdp.conv_dim().map_err(|e| e.to_string())?;
        let out_dim = spec.gdp.output_dim().map_err(|e| e.to_string())?;
        let decay_pad = mme_pad_128(h);
        let beta_pad = mme_pad_128(spec.gdp.beta_dim().map_err(|e| e.to_string())?);

        if proj_precision == DensePrecision::Fp8 {
            let (du, cu, ou) = (d as u32, conv_dim as u32, out_dim as u32);
            if !fits_fp8_linear(du, cu) || !fits_fp8_linear(du, ou) || !fits_fp8_linear(ou, du) {
                return Err(format!(
                    "FP8 GDP block {} dims (dim={d}, conv_dim={conv_dim}, out_dim={out_dim}) incompatible with Gaudi 2 FP8 linear walks",
                    block.block_idx
                ));
            }
            if !(q_dim * d).is_multiple_of(128)
                || !(k_dim * d).is_multiple_of(128)
                || !(q_dim * 2).is_multiple_of(128)
                || !(k_dim * 2).is_multiple_of(128)
                || !(v_dim * 2).is_multiple_of(128)
            {
                return Err(format!(
                    "FP8 GDP block {} QKV sub-slice sizes not 128B-aligned (q={q_dim}, k={k_dim}, v={v_dim}, d={d})",
                    block.block_idx
                ));
            }
        }

        let mut cur = LayoutCursor::new();
        let mut take = |bytes: u64| -> Result<SpanSlice, String> {
            let (offset, bytes) = cur.alloc(bytes)?;
            Ok(SpanSlice { offset, bytes })
        };

        let mixer_read_logit = take(s * 4)?;
        let mixer_norm_w = take(d * 2)?;
        let mixer_write_logit = take(s * 4)?;
        let mixer_retention_logit = take(s * 4)?;

        let elem = match proj_precision {
            DensePrecision::Bf16 => 2u64,
            DensePrecision::Fp8 => 1u64,
        };
        let q_bytes = q_dim * d * elem;
        let k_bytes = k_dim * d * elem;
        let v_bytes = v_dim * d * elem;
        let wqkv = take(q_bytes + k_bytes + v_bytes)?;
        let wq = SpanSlice { offset: wqkv.offset, bytes: q_bytes };
        let wk = SpanSlice { offset: wqkv.offset + q_bytes, bytes: k_bytes };
        let wv = SpanSlice { offset: wqkv.offset + q_bytes + k_bytes, bytes: v_bytes };
        let (wqkv_scale, wq_scale, wk_scale, wv_scale) = match proj_precision {
            DensePrecision::Bf16 => (None, None, None, None),
            DensePrecision::Fp8 => {
                let qs = q_dim * 2;
                let ks = k_dim * 2;
                let vs = v_dim * 2;
                let all = take(qs + ks + vs)?;
                (
                    Some(all),
                    Some(SpanSlice { offset: all.offset, bytes: qs }),
                    Some(SpanSlice { offset: all.offset + qs, bytes: ks }),
                    Some(SpanSlice { offset: all.offset + qs + ks, bytes: vs }),
                )
            }
        };

        let wo_gate = take(out_dim * d * elem)?;
        let wo_gate_scale = match proj_precision {
            DensePrecision::Bf16 => None,
            DensePrecision::Fp8 => Some(take(out_dim * 2)?),
        };
        let wo = take(d * out_dim * elem)?;
        let wo_scale = match proj_precision {
            DensePrecision::Bf16 => None,
            DensePrecision::Fp8 => Some(take(d * 2)?),
        };
        let w_decay_pad = take(decay_pad * d * 2)?;
        let w_beta_pad = take(beta_pad * d * 2)?;
        let conv_w = take(4 * conv_dim * 2)?;
        let a_log = take(64 * 4)?;
        let dt_bias = take(64 * 4)?;
        let o_norm = take(out_dim * 2)?;

        Ok(Self {
            block_idx: block.block_idx,
            dim: d as u32,
            heads: geom.heads,
            num_streams: s as u32,
            decay_pad_rows: decay_pad as u32,
            beta_pad_rows: beta_pad as u32,
            proj_precision,
            mixer_read_logit,
            mixer_norm_w,
            mixer_write_logit,
            mixer_retention_logit,
            wqkv,
            wq,
            wk,
            wv,
            wqkv_scale,
            wq_scale,
            wk_scale,
            wv_scale,
            wo_gate,
            wo_gate_scale,
            wo,
            wo_scale,
            w_decay_pad,
            w_beta_pad,
            conv_w,
            a_log,
            dt_bias,
            o_norm,
            total_bytes: cur.total_bytes(),
        })
    }

    pub fn bind(&self, base: Span) -> Result<GdpWeightSpans, String> {
        Ok(GdpWeightSpans {
            proj_precision: self.proj_precision,
            mixer_read_logit: self.mixer_read_logit.bind(base)?,
            mixer_norm_w: self.mixer_norm_w.bind(base)?,
            mixer_write_logit: self.mixer_write_logit.bind(base)?,
            mixer_retention_logit: self.mixer_retention_logit.bind(base)?,
            wqkv: self.wqkv.bind(base)?,
            wq: self.wq.bind(base)?,
            wk: self.wk.bind(base)?,
            wv: self.wv.bind(base)?,
            wqkv_scale: self.wqkv_scale.map(|s| s.bind(base)).transpose()?,
            wo_gate: self.wo_gate.bind(base)?,
            wo_gate_scale: self.wo_gate_scale.map(|s| s.bind(base)).transpose()?,
            wo: self.wo.bind(base)?,
            wo_scale: self.wo_scale.map(|s| s.bind(base)).transpose()?,
            w_decay_pad: self.w_decay_pad.bind(base)?,
            w_beta_pad: self.w_beta_pad.bind(base)?,
            conv_w: self.conv_w.bind(base)?,
            a_log: self.a_log.bind(base)?,
            dt_bias: self.dt_bias.bind(base)?,
            o_norm: self.o_norm.bind(base)?,
        })
    }
}

/// Exact HBM layout of one DSA lightning indexer's weights.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexerWeightsPlan {
    pub dim: u32,
    pub index_heads: u32,
    pub index_head_dim: u32,
    pub weights_proj_pad_rows: u32,
    pub q_input_norm_w: SpanSlice,
    pub q_input_norm_b: SpanSlice,
    pub wq_b: SpanSlice,
    pub wk: SpanSlice,
    pub weights_proj_pad: SpanSlice,
    pub k_norm_w: SpanSlice,
    pub k_norm_b: SpanSlice,
    pub total_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct IndexerWeightSpans {
    pub q_input_norm_w: Span,
    pub q_input_norm_b: Span,
    pub wq_b: Span,
    pub wk: Span,
    pub weights_proj_pad: Span,
    pub k_norm_w: Span,
    pub k_norm_b: Span,
}

impl IndexerWeightsPlan {
    pub fn from_dims(dim: u64, index_heads: u64, index_head_dim: u64) -> Result<Self, String> {
        let wp_pad = mme_pad_128(index_heads);
        let mut cur = LayoutCursor::new();
        let mut take = |bytes: u64| -> Result<SpanSlice, String> {
            let (offset, bytes) = cur.alloc(bytes)?;
            Ok(SpanSlice { offset, bytes })
        };
        let q_input_norm_w = take(dim * 2)?;
        let q_input_norm_b = take(dim * 2)?;
        let wq_b = take(index_heads * index_head_dim * dim * 2)?;
        let wk = take(index_head_dim * dim * 2)?;
        let weights_proj_pad = take(wp_pad * dim * 2)?;
        let k_norm_w = take(index_head_dim * 2)?;
        let k_norm_b = take(index_head_dim * 2)?;
        Ok(Self {
            dim: dim as u32,
            index_heads: index_heads as u32,
            index_head_dim: index_head_dim as u32,
            weights_proj_pad_rows: wp_pad as u32,
            q_input_norm_w,
            q_input_norm_b,
            wq_b,
            wk,
            weights_proj_pad,
            k_norm_w,
            k_norm_b,
            total_bytes: cur.total_bytes(),
        })
    }

    pub fn bind(&self, base: Span) -> Result<IndexerWeightSpans, String> {
        Ok(IndexerWeightSpans {
            q_input_norm_w: self.q_input_norm_w.bind(base)?,
            q_input_norm_b: self.q_input_norm_b.bind(base)?,
            wq_b: self.wq_b.bind(base)?,
            wk: self.wk.bind(base)?,
            weights_proj_pad: self.weights_proj_pad.bind(base)?,
            k_norm_w: self.k_norm_w.bind(base)?,
            k_norm_b: self.k_norm_b.bind(base)?,
        })
    }
}

/// Exact HBM layout of one Sparse MQA (`*`) mixer's weights (trunk or MTP).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparseMqaWeightsPlan {
    pub block_idx: usize,
    pub dim: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    /// Storage and execution precision for `wq`, `wk`, `wv`, `wo` (trunk blocks only; MTP stays BF16).
    /// Lightning indexer weights (`wq_b`, `wk`, `weights_proj_pad`) and norms/logits always stay BF16/FP32.
    pub proj_precision: DensePrecision,
    /// Wide-residual logits (`Some` for trunk blocks, `None` for single-stream MTP layers).
    pub mixer_read_logit: Option<SpanSlice>,
    pub mixer_norm_w: SpanSlice,
    pub mixer_write_logit: Option<SpanSlice>,
    pub mixer_retention_logit: Option<SpanSlice>,

    pub wq: SpanSlice,
    pub wq_scale: Option<SpanSlice>,
    pub wk: SpanSlice,
    pub wk_scale: Option<SpanSlice>,
    pub wv: SpanSlice,
    pub wv_scale: Option<SpanSlice>,
    pub wo: SpanSlice,
    pub wo_scale: Option<SpanSlice>,
    pub indexer_slice: Option<SpanSlice>,
    pub indexer: Option<IndexerWeightsPlan>,
    pub total_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct SparseMqaWeightSpans {
    pub proj_precision: DensePrecision,
    pub mixer_read_logit: Option<Span>,
    pub mixer_norm_w: Span,
    pub mixer_write_logit: Option<Span>,
    pub mixer_retention_logit: Option<Span>,
    pub wq: Span,
    pub wq_scale: Option<Span>,
    pub wk: Span,
    pub wk_scale: Option<Span>,
    pub wv: Span,
    pub wv_scale: Option<Span>,
    pub wo: Span,
    pub wo_scale: Option<Span>,
    pub indexer: Option<IndexerWeightSpans>,
}

impl SparseMqaWeightsPlan {
    pub fn from_trunk_block(spec: &NemoChonkSpec, block: &BlockSpec) -> Result<Self, String> {
        Self::from_trunk_block_with_precision(spec, block, DensePrecision::Bf16)
    }

    pub fn from_trunk_block_with_precision(
        spec: &NemoChonkSpec,
        block: &BlockSpec,
        proj_precision: DensePrecision,
    ) -> Result<Self, String> {
        let MixerSpec::SparseMqa(mqa) = &block.mixer else {
            return Err(format!("block {} is not SparseMqa", block.block_idx));
        };
        Self::build(
            block.block_idx,
            spec.dim,
            spec.n_heads,
            spec.n_kv_heads,
            spec.head_dim,
            proj_precision,
            Some(spec.wide_residual.num_residuals),
            mqa.indexer
                .as_ref()
                .map(|_| (spec.dsa.n_heads, spec.dsa.head_dim)),
        )
    }

    pub fn from_mtp_layer(
        spec: &NemoChonkSpec,
        layer: &MtpLayerTensors,
        index_heads: u64,
        index_head_dim: u64,
    ) -> Result<Self, String> {
        Self::from_mtp_layer_with_precision(
            spec,
            layer,
            index_heads,
            index_head_dim,
            DensePrecision::Bf16,
        )
    }

    pub fn from_mtp_layer_with_precision(
        spec: &NemoChonkSpec,
        layer: &MtpLayerTensors,
        index_heads: u64,
        index_head_dim: u64,
        proj_precision: DensePrecision,
    ) -> Result<Self, String> {
        Self::build(
            layer.layer_idx,
            spec.dim,
            spec.n_heads,
            spec.n_kv_heads,
            spec.head_dim,
            proj_precision,
            None,
            layer.attention.indexer.as_ref().map(|_| (index_heads, index_head_dim)),
        )
    }

    // TODO(proof #1217): when proj_precision == Fp8, wq/wk/wv/wo satisfy fits_fp8_linear(k, n),
    // every scale slice is 128B-aligned, and all slices are pairwise disjoint within total_bytes.
    #[allow(clippy::too_many_arguments)]
    fn build(
        block_idx: usize,
        dim: u64,
        n_heads: u64,
        n_kv_heads: u64,
        head_dim: u64,
        proj_precision: DensePrecision,
        wide_streams: Option<u64>,
        indexer_dims: Option<(u64, u64)>,
    ) -> Result<Self, String> {
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        if proj_precision == DensePrecision::Fp8 {
            let (du, qu, kvu) = (dim as u32, q_dim as u32, kv_dim as u32);
            if !fits_fp8_linear(du, qu) || !fits_fp8_linear(du, kvu) || !fits_fp8_linear(qu, du) {
                return Err(format!(
                    "FP8 SparseMqa block {block_idx} dims (dim={dim}, q_dim={q_dim}, kv_dim={kv_dim}) incompatible with Gaudi 2 FP8 linear walks"
                ));
            }
        }
        let mut cur = LayoutCursor::new();
        let mut take = |bytes: u64| -> Result<SpanSlice, String> {
            let (offset, bytes) = cur.alloc(bytes)?;
            Ok(SpanSlice { offset, bytes })
        };
        let (mixer_read_logit, mixer_norm_w, mixer_write_logit, mixer_retention_logit) =
            if let Some(s) = wide_streams {
                (Some(take(s * 4)?), take(dim * 2)?, Some(take(s * 4)?), Some(take(s * 4)?))
            } else {
                (None, take(dim * 2)?, None, None)
            };

        let elem = match proj_precision {
            DensePrecision::Bf16 => 2u64,
            DensePrecision::Fp8 => 1u64,
        };
        let wq = take(q_dim * dim * elem)?;
        let wq_scale = match proj_precision {
            DensePrecision::Bf16 => None,
            DensePrecision::Fp8 => Some(take(q_dim * 2)?),
        };
        let wk = take(kv_dim * dim * elem)?;
        let wk_scale = match proj_precision {
            DensePrecision::Bf16 => None,
            DensePrecision::Fp8 => Some(take(kv_dim * 2)?),
        };
        let wv = take(kv_dim * dim * elem)?;
        let wv_scale = match proj_precision {
            DensePrecision::Bf16 => None,
            DensePrecision::Fp8 => Some(take(kv_dim * 2)?),
        };
        let wo = take(dim * q_dim * elem)?;
        let wo_scale = match proj_precision {
            DensePrecision::Bf16 => None,
            DensePrecision::Fp8 => Some(take(dim * 2)?),
        };

        let (indexer_slice, indexer) = if let Some((ih, id)) = indexer_dims {
            let plan = IndexerWeightsPlan::from_dims(dim, ih, id)?;
            let slice = take(plan.total_bytes)?;
            (Some(slice), Some(plan))
        } else {
            (None, None)
        };

        Ok(Self {
            block_idx,
            dim: dim as u32,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            proj_precision,
            mixer_read_logit,
            mixer_norm_w,
            mixer_write_logit,
            mixer_retention_logit,
            wq,
            wq_scale,
            wk,
            wk_scale,
            wv,
            wv_scale,
            wo,
            wo_scale,
            indexer_slice,
            indexer,
            total_bytes: cur.total_bytes(),
        })
    }

    pub fn bind(&self, base: Span) -> Result<SparseMqaWeightSpans, String> {
        let indexer = match (&self.indexer_slice, &self.indexer) {
            (Some(sl), Some(pl)) => Some(pl.bind(sl.bind(base)?)?),
            _ => None,
        };
        Ok(SparseMqaWeightSpans {
            proj_precision: self.proj_precision,
            mixer_read_logit: self.mixer_read_logit.map(|s| s.bind(base)).transpose()?,
            mixer_norm_w: self.mixer_norm_w.bind(base)?,
            mixer_write_logit: self.mixer_write_logit.map(|s| s.bind(base)).transpose()?,
            mixer_retention_logit: self.mixer_retention_logit.map(|s| s.bind(base)).transpose()?,
            wq: self.wq.bind(base)?,
            wq_scale: self.wq_scale.map(|s| s.bind(base)).transpose()?,
            wk: self.wk.bind(base)?,
            wk_scale: self.wk_scale.map(|s| s.bind(base)).transpose()?,
            wv: self.wv.bind(base)?,
            wv_scale: self.wv_scale.map(|s| s.bind(base)).transpose()?,
            wo: self.wo.bind(base)?,
            wo_scale: self.wo_scale.map(|s| s.bind(base)).transpose()?,
            indexer,
        })
    }
}

/// Exact HBM layout of one MTP layer's resident weights (single-stream Sparse MQA + shared
/// N2 [`MtpMoeWeightsPlan`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MtpLayerWeightsPlan {
    pub layer_idx: usize,
    pub attn_slice: SpanSlice,
    pub attn: SparseMqaWeightsPlan,
    pub moe_slice: SpanSlice,
    pub moe: MtpMoeWeightsPlan,
    pub total_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct MtpLayerWeightSpans {
    pub attn: SparseMqaWeightSpans,
    pub moe: MtpMoeWeightSpans,
}

impl MtpLayerWeightsPlan {
    pub fn from_layer(spec: &NemoChonkSpec, layer: &MtpLayerTensors) -> Result<Self, String> {
        Self::from_layer_with_precision(spec, layer, DensePrecision::Bf16)
    }

    pub fn from_layer_with_precision(
        spec: &NemoChonkSpec,
        layer: &MtpLayerTensors,
        proj_precision: DensePrecision,
    ) -> Result<Self, String> {
        let mtp = spec.mtp.as_ref().ok_or("spec has no MTP config")?;
        let attn = SparseMqaWeightsPlan::from_mtp_layer_with_precision(
            spec,
            layer,
            mtp.dsa.n_heads,
            mtp.dsa.head_dim,
            proj_precision,
        )?;
        let moe = MtpMoeWeightsPlan::from_spec_with_precision(spec, layer.layer_idx, proj_precision)?;

        let mut cur = LayoutCursor::new();
        let mut take = |bytes: u64| -> Result<SpanSlice, String> {
            let (offset, bytes) = cur.alloc(bytes)?;
            Ok(SpanSlice { offset, bytes })
        };

        let attn_slice = take(attn.total_bytes)?;
        let moe_slice = take(
            moe.total_bytes.saturating_add(v2_moe_meta_headroom_dims(
                moe.num_experts,
                moe.expert_hidden_dim,
                moe.latent_dim,
            )),
        )?;

        Ok(Self {
            layer_idx: layer.layer_idx,
            attn_slice,
            attn,
            moe_slice,
            moe,
            total_bytes: cur.total_bytes(),
        })
    }

    pub fn bind(&self, base: Span) -> Result<MtpLayerWeightSpans, String> {
        Ok(MtpLayerWeightSpans {
            attn: self.attn.bind(self.attn_slice.bind(base)?)?,
            moe: self.moe.bind(self.moe_slice.bind(base)?)?,
        })
    }
}

/// Resident HBM slices for an optional draft-only FP8 shortlist (or full-vocab FP8 prefix) LM head
/// pinned beside the MTP weights on rank `N - 1`. Target verification keeps its untouched full head.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftShortlistHeadPlan {
    /// Active shortlist prefix length (`<= resident_vocab`).
    pub shortlist_vocab: u32,
    /// Total rows packed in `w_fp8` / `w_scale` / `vocab_map` (`shortlist_vocab` or `full_vocab`).
    pub resident_vocab: u32,
    pub dim: u32,
    pub w_fp8: SpanSlice,
    pub w_scale: SpanSlice,
    pub vocab_map: SpanSlice,
    pub total_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct DraftShortlistHeadSpans {
    pub shortlist_vocab: u32,
    pub resident_vocab: u32,
    pub dim: u32,
    pub w_fp8: Span,
    pub w_scale: Span,
    pub vocab_map: Span,
}

impl DraftShortlistHeadPlan {
    pub fn plan(dim: u64, shortlist_vocab: u32, resident_vocab: u32) -> Result<Self, String> {
        if shortlist_vocab == 0
            || resident_vocab < shortlist_vocab
            || !shortlist_vocab.is_multiple_of(256)
            || !resident_vocab.is_multiple_of(256)
            || dim == 0
            || !dim.is_multiple_of(256)
        {
            return Err(format!(
                "DraftShortlistHeadPlan invalid dim={dim} shortlist={shortlist_vocab} resident={resident_vocab}"
            ));
        }
        let v = u64::from(resident_vocab);
        let mut cur = LayoutCursor::new();
        let mut take = |bytes: u64| -> Result<SpanSlice, String> {
            let (offset, bytes) = cur.alloc(bytes)?;
            Ok(SpanSlice { offset, bytes })
        };
        let w_fp8 = take(v.checked_mul(dim).ok_or("draft shortlist w_fp8 overflow")?)?;
        let w_scale = take(v.checked_mul(2).ok_or("draft shortlist w_scale overflow")?)?;
        let vocab_map = take(v.checked_mul(4).ok_or("draft shortlist vocab_map overflow")?)?;
        Ok(Self {
            shortlist_vocab,
            resident_vocab,
            dim: u32::try_from(dim).map_err(|_| "dim exceeds u32")?,
            w_fp8,
            w_scale,
            vocab_map,
            total_bytes: cur.total_bytes(),
        })
    }

    pub fn bind(&self, base: Span) -> Result<DraftShortlistHeadSpans, String> {
        Ok(DraftShortlistHeadSpans {
            shortlist_vocab: self.shortlist_vocab,
            resident_vocab: self.resident_vocab,
            dim: self.dim,
            w_fp8: self.w_fp8.bind(base)?,
            w_scale: self.w_scale.bind(base)?,
            vocab_map: self.vocab_map.bind(base)?,
        })
    }
}

/// Complete resident weight layout for the built-in MTP drafter (pinned to the last stage).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MtpWeightsPlan {
    pub proj_precision: DensePrecision,
    pub norm_e: SpanSlice,
    pub norm_h: SpanSlice,
    pub linear: SpanSlice,
    pub linear_scale: Option<SpanSlice>,
    pub norm: SpanSlice,
    pub layers: Vec<(SpanSlice, MtpLayerWeightsPlan)>,
    pub draft_shortlist: Option<(SpanSlice, DraftShortlistHeadPlan)>,
    pub draft_groups: Option<(SpanSlice, groups::GroupsPlan)>,
    pub total_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct MtpWeightSpans {
    pub proj_precision: DensePrecision,
    pub norm_e: Span,
    pub norm_h: Span,
    pub linear: Span,
    pub linear_scale: Option<Span>,
    pub norm: Span,
    pub layers: Vec<MtpLayerWeightSpans>,
    pub draft_shortlist: Option<DraftShortlistHeadSpans>,
    pub draft_groups: Option<groups::GroupsSpans>,
}

impl MtpWeightsPlan {
    /// Every draft head at once, for tests that only plan programs: the tables lie on other weights, which programs only read.
    #[cfg(test)]
    pub(in crate::engine::nemochonk::cards) fn add_every_draft_head(&mut self, spec: &NemoChonkSpec) {
        let grouped = groups::GroupsPlan::new(groups::GroupShape::DEFAULT, spec.dim, spec.vocab_size as usize).unwrap();
        let fp8 = DraftShortlistHeadPlan::plan(spec.dim, 65_536, spec.vocab_size as u32).unwrap();
        for bytes in [grouped.total_bytes, fp8.total_bytes] {
            assert!(bytes <= self.total_bytes, "a draft head of {bytes} bytes on {} bytes of weights", self.total_bytes);
        }
        self.draft_groups = Some((SpanSlice { offset: 0, bytes: grouped.total_bytes }, grouped));
        self.draft_shortlist = Some((SpanSlice { offset: 0, bytes: fp8.total_bytes }, fp8));
    }

    pub fn from_spec(spec: &NemoChonkSpec) -> Result<Self, String> {
        let fmts = StageFormats::from_env(spec)?;
        Self::with_formats(spec, fmts.draft_head, fmts.drafter_layers)
    }

    pub fn with_draft_head(spec: &NemoChonkSpec, ds_cfg: DraftShortlistConfig) -> Result<Self, String> {
        Self::with_formats(spec, ds_cfg, DensePrecision::Bf16)
    }

    // TODO(proof #1217): when proj_precision == Fp8, fits_fp8_linear(2*dim, dim) and all
    // per-layer FP8 attention/MoE constraints hold, every scale slice is 128B-aligned, and all
    // slices are pairwise disjoint within total_bytes.
    pub fn with_formats(
        spec: &NemoChonkSpec,
        ds_cfg: DraftShortlistConfig,
        proj_precision: DensePrecision,
    ) -> Result<Self, String> {
        let mtp_w = spec.mtp_weights.as_ref().ok_or("spec has no MTP weights")?;
        let d = spec.dim;
        if proj_precision == DensePrecision::Fp8 {
            let du = u32::try_from(d).map_err(|_| "dim exceeds u32")?;
            let two_du = du.checked_mul(2).ok_or("2*dim exceeds u32")?;
            if !fits_fp8_linear(two_du, du) {
                return Err(format!(
                    "FP8 MTP linear dims (in={}, out={d}) incompatible with Gaudi 2 FP8 linear walks",
                    2 * d
                ));
            }
        }
        let mut cur = LayoutCursor::new();
        let mut take = |bytes: u64| -> Result<SpanSlice, String> {
            let (offset, bytes) = cur.alloc(bytes)?;
            Ok(SpanSlice { offset, bytes })
        };
        let elem = match proj_precision {
            DensePrecision::Bf16 => 2u64,
            DensePrecision::Fp8 => 1u64,
        };
        let norm_e = take(d * 2)?;
        let norm_h = take(d * 2)?;
        let linear = take(d * (2 * d) * elem)?;
        let linear_scale = match proj_precision {
            DensePrecision::Bf16 => None,
            DensePrecision::Fp8 => Some(take(d * 2)?),
        };
        let norm = take(d * 2)?;
        let mut layers = Vec::with_capacity(mtp_w.layers.len());
        for l in &mtp_w.layers {
            let lp = MtpLayerWeightsPlan::from_layer_with_precision(spec, l, proj_precision)?;
            let sl = take(lp.total_bytes)?;
            layers.push((sl, lp));
        }
        let draft_shortlist = if ds_cfg.resident_fp8_vocab > 0 {
            let dp = DraftShortlistHeadPlan::plan(
                d,
                u32::try_from(ds_cfg.shortlist_vocab).map_err(|_| "shortlist_vocab > u32")?,
                u32::try_from(ds_cfg.resident_fp8_vocab).map_err(|_| "resident_vocab > u32")?,
            )?;
            let sl = take(dp.total_bytes)?;
            Some((sl, dp))
        } else {
            None
        };
        let draft_groups = match ds_cfg.groups {
            Some(shape) => {
                let plan = groups::GroupsPlan::new(shape, d, spec.vocab_size as usize)?;
                Some((take(plan.total_bytes)?, plan))
            }
            None => None,
        };
        Ok(Self {
            proj_precision,
            norm_e,
            norm_h,
            linear,
            linear_scale,
            norm,
            layers,
            draft_shortlist,
            draft_groups,
            total_bytes: cur.total_bytes(),
        })
    }

    pub fn bind(&self, base: Span) -> Result<MtpWeightSpans, String> {
        let mut layers = Vec::with_capacity(self.layers.len());
        for (sl, lp) in &self.layers {
            layers.push(lp.bind(sl.bind(base)?)?);
        }
        let draft_shortlist = match &self.draft_shortlist {
            Some((sl, dp)) => Some(dp.bind(sl.bind(base)?)?),
            None => None,
        };
        let draft_groups = match &self.draft_groups {
            Some((slice, plan)) => Some(plan.bind(slice.bind(base)?)?),
            None => None,
        };
        Ok(MtpWeightSpans {
            proj_precision: self.proj_precision,
            norm_e: self.norm_e.bind(base)?,
            norm_h: self.norm_h.bind(base)?,
            linear: self.linear.bind(base)?,
            linear_scale: self.linear_scale.map(|sl| sl.bind(base)).transpose()?,
            norm: self.norm.bind(base)?,
            layers,
            draft_shortlist,
            draft_groups,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MixerWeightsPlan {
    Gdp(GdpWeightsPlan),
    SparseMqa(SparseMqaWeightsPlan),
}

impl MixerWeightsPlan {
    pub fn total_bytes(&self) -> u64 {
        match self {
            Self::Gdp(g) => g.total_bytes,
            Self::SparseMqa(s) => s.total_bytes,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FfnWeightsPlan {
    None,
    Dense(DenseFfnWeightsPlan),
    ShortcutMoe(MoeWeightsPlan),
}

impl FfnWeightsPlan {
    pub fn total_bytes(&self) -> u64 {
        match self {
            Self::None => 0,
            Self::Dense(d) => d.total_bytes,
            Self::ShortcutMoe(m) => m.total_bytes,
        }
    }
}

/// Resident weight layout of one trunk block on a card stage (mutable per-lane state is
/// planned uniformly by N3's [`LaneStatePlan`] in `StageArenaPlan::lane_state`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageBlockPlan {
    pub block_idx: usize,
    pub mixer_slice: SpanSlice,
    pub mixer: MixerWeightsPlan,
    pub ffn_slice: Option<SpanSlice>,
    pub ffn: FfnWeightsPlan,
}

impl StageBlockPlan {
    pub(super) fn weights(
        spec: &NemoChonkSpec, blk: &BlockSpec, formats: &StageFormats,
    ) -> Result<(MixerWeightsPlan, FfnWeightsPlan), String> {
        let mixer = match &blk.mixer {
            MixerSpec::Gdp(_) => MixerWeightsPlan::Gdp(GdpWeightsPlan::from_block_with_precision(
                spec,
                blk,
                formats.recurrent_for(blk.block_idx),
            )?),
            MixerSpec::SparseMqa(_) => MixerWeightsPlan::SparseMqa(
                SparseMqaWeightsPlan::from_trunk_block_with_precision(
                    spec,
                    blk,
                    formats.attention_for(blk.block_idx),
                )?,
            ),
        };
        let ffn = match &blk.ffn {
            None => FfnWeightsPlan::None,
            Some(FfnSpec::Dense(_)) => FfnWeightsPlan::Dense(
                DenseFfnWeightsPlan::from_block_with_precision(spec, blk, formats.dense)?,
            ),
            Some(FfnSpec::ShortcutMoe(_)) => {
                let mp = match spec.v2_census() {
                    Some(cache) => {
                        let packed = cache.plans.get(&blk.block_idx).ok_or("missing V2 block scan")?;
                        if !formats.v2_experts || packed.base.shared_precision != formats.dense
                            || packed.base.latent_precision != formats.moe_latent
                            || packed.base.block_idx != blk.block_idx || packed.base.total_bytes != packed.total_bytes
                        {
                            return Err("V2 scan does not match stage format or extent".into());
                        }
                        packed.base.clone()
                    }
                    None => MoeWeightsPlan::from_block_with_precisions(spec, blk, formats.dense, formats.moe_latent)?,
                };
                FfnWeightsPlan::ShortcutMoe(mp)
            }
        };
        Ok((mixer, ffn))
    }
}

/// Complete single-buffer HBM arena layout for one card stage (`rank in 0..world_size`).
#[derive(Clone, Debug, PartialEq)]
pub struct StageArenaPlan {
    pub rank: usize,
    pub world_size: usize,
    pub block_start: usize,
    pub block_end: usize,
    pub lanes: usize,
    pub max_ctx: u64,
    pub border_rows: u32,
    pub border_token_bytes: u64,

    /// Resident `tok_embeddings` (always present on rank 0; also present on rank N-1 when MTP
    /// is enabled so all 3 MTP draft depths run locally with zero inter-card roundtrips).
    pub tok_embeddings: Option<SpanSlice>,
    pub blocks: Vec<StageBlockPlan>,
    pub(crate) trunk: Vec<super::super::lossless::trunk::Entry>,
    pub(crate) packed: Option<std::sync::Arc<super::super::lossless::Packed>>,
    pub(crate) packed_join: Option<SpanSlice>,
    pub head: Option<(SpanSlice, HeadWeightsPlan)>,
    pub mtp: Option<(SpanSlice, MtpWeightsPlan)>,

    /// Unified multi-lane device state layout planned by N3's [`LaneStatePlan`].
    pub lane_state: LaneStatePlan,
    pub state_arena: SpanSlice,

    pub border_rx: SpanSlice,
    pub border_tx: SpanSlice,
    pub scratch: SpanSlice,
    /// Work memory of writing steps, apart from the three spans above, so that a step can run
    /// between two programs of a prompt tile. `None` with one lane.
    pub step_mem: Option<StepWorkMemory>,
    /// The width charged by placement, independent of the prefill border size.
    pub(in crate::engine::nemochonk::cards) reader_rows: u32,
    /// Outputs that must outlive the last block of a prepared writing program.
    /// Chosen once before prewarming any entry in this stage's cache.
    pub(in crate::engine::nemochonk::cards) step_readers: Option<super::super::decode_stage_join::StepReaders>,
    /// The BF16 scores of each lane's last writing step on rank `N - 1`: [`KEPT_SCORE_ROWS`] rows
    /// a lane. The host reads them where the lists of the best scores do not decide a token.
    pub kept_scores: Option<SpanSlice>,

    pub weight_bytes: u64,
    pub state_bytes: u64,
    pub border_bytes: u64,
    pub scratch_bytes: u64,
    /// End of the last aligned span, before rounding the whole arena to a page.
    pub(in crate::engine::nemochonk) layout_hbm_bytes: u64,
    pub total_hbm_bytes: u64,
    /// The formats the weights above were planned in. The stage uploads and runs these.
    pub formats: StageFormats,
    /// Whether the parent admitted the measured four-card single-lane Flash wide route (`#1245`),
    /// passed explicitly to each worker so stages agree on 4,096-row chaining without heuristics.
    pub(crate) flash_single_wide: bool,
    /// Session-fixed transient FFN placement. Does not change any HBM offsets.
    pub(crate) moe_sram: bool,
    pub(crate) moe_extra: Option<Span>,
}

/// Rows of a step whose scores stay on the card for the host. A wider step sends its scores.
pub const KEPT_SCORE_ROWS: u32 = 8;

/// Borders and scratch that only writing steps use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepWorkMemory {
    pub border_rows: u32,
    pub border_rx: SpanSlice,
    pub border_tx: SpanSlice,
    pub scratch: SpanSlice,
}

/// Worst-case extra HBM bytes needed by V2 FP8-143 metadata over uncompacted MXFP4 when a layer
/// has 0% dead rows (`w1_r1_scale + w2_r2_scale + w2_blk_meta + exp_meta + align`).
pub fn v2_moe_meta_headroom_dims(num_experts: u32, expert_hidden_dim: u32, latent_dim: u32) -> u64 {
    let e = u64::from(num_experts);
    let d_exp = u64::from(expert_hidden_dim);
    let d_lat = u64::from(latent_dim);
    d_exp
        .saturating_mul(e)
        .saturating_mul(2)
        .saturating_add(d_lat.saturating_mul(e).saturating_mul(2))
        .saturating_add((3 * (d_exp / 32)).saturating_mul(e).saturating_mul(4))
        .saturating_add(4u64.saturating_mul(e).saturating_mul(4))
        .saturating_add(64 << 10)
}

/// Worst-case extra HBM bytes needed by [`V2Fp8WeightsPlan`] over uncompacted [`MoeWeightsPlan`]
/// when a block has 0% dead rows (`w1_r1_scale + w2_r2_scale + w2_blk_meta + exp_meta + align`).
pub fn v2_moe_meta_headroom(mp: &MoeWeightsPlan) -> u64 {
    v2_moe_meta_headroom_dims(mp.num_experts, mp.expert_hidden_dim, mp.latent_dim)
}

impl StageArenaPlan {
    // TODO(proof #1217): cached prompt pieces must use the same FP8 index score width as wide prefill.
    /// Plans the exact cache-line-aligned HBM arena for one stage of `placement` and verifies
    /// that `total_hbm_bytes + session_reserve <= usable_hbm_bytes` before opening any card.
    // TODO(proof #1217): prove all slices in StageArenaPlan are pairwise disjoint,
    // 128-byte aligned, and strictly below total_hbm_bytes <= usable_hbm - session_reserve.
    pub fn plan(
        spec: &NemoChonkSpec,
        placement: &PlacementPlan,
        stage: &CardStagePlan,
        state_opts: StatePlanOpts,
        border_rows: u32,
        gdp_state_slots: u32,
        gdp_max_draft_rows: u32,
    ) -> Result<Self, String> {
        let formats = StageFormats::from_env(spec)?;
        Self::plan_with_formats(spec, placement, stage, state_opts, border_rows, gdp_state_slots, gdp_max_draft_rows, &formats)
    }

    /// [`Self::plan`] in the given formats: the dense feed-forward blocks, the shared experts and
    /// the drafter's head take the bytes of their format, everything else is as in a BF16 load.
    // TODO(proof #1217): every weight slice has the size of its format in `formats`, and
    // the plan differs from the BF16 one in no other size.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_with_formats(
        spec: &NemoChonkSpec,
        placement: &PlacementPlan,
        stage: &CardStagePlan,
        state_opts: StatePlanOpts,
        border_rows: u32,
        gdp_state_slots: u32,
        gdp_max_draft_rows: u32,
        formats: &StageFormats,
    ) -> Result<Self, String> {
        super::compact::require_scan(spec, formats)?;
        let mut opts = state_opts;
        opts.include_mtp = stage.has_drafter && spec.mtp.is_some();
        let lanes = usize::try_from(opts.lanes).map_err(|_| "lanes exceeds usize")?;

        let mut cur = LayoutCursor::new();
        fn take(cur: &mut LayoutCursor, bytes: u64) -> Result<SpanSlice, String> {
            let (offset, bytes) = cur.alloc(bytes)?;
            Ok(SpanSlice { offset, bytes })
        }

        // 1. Resident weights (embeddings, contiguous trunk blocks, final head, MTP drafter).
        let need_embed = stage.has_embedding || (stage.has_drafter && spec.mtp_weights.is_some());
        let tok_embeddings = if need_embed {
            Some(take(&mut cur, spec.tok_embeddings.bytes().map_err(|e| e.to_string())?)?)
        } else {
            None
        };

        let mut trunk = Vec::new();
        let mut blocks = Vec::with_capacity(stage.block_end - stage.block_start);
        for b_idx in stage.block_start..stage.block_end {
            let blk = spec
                .blocks
                .get(b_idx)
                .ok_or_else(|| format!("block index {b_idx} out of range"))?;
            if formats.lbf16_trunk {
                blocks.push(super::super::lossless::trunk::block(spec, blk, formats.raw_ffn, &mut cur, &mut trunk, false)?);
                continue;
            }
            let (mixer, ffn) = StageBlockPlan::weights(spec, blk, formats)?;
            let mixer_slice = take(&mut cur, mixer.total_bytes())?;
            // TODO(proof #1217): packed slices include metadata and growth exactly once.
            let ffn_slice = match &ffn {
                FfnWeightsPlan::None => None,
                FfnWeightsPlan::ShortcutMoe(mp) if spec.v2_census().is_none() => {
                    Some(take(&mut cur, mp.total_bytes.saturating_add(v2_moe_meta_headroom(mp)))?)
                }
                _ => Some(take(&mut cur, ffn.total_bytes())?),
            };
            blocks.push(StageBlockPlan {
                block_idx: b_idx,
                mixer_slice,
                mixer,
                ffn_slice,
                ffn,
            });
        }

        let head = if stage.has_final_head {
            let hp = super::super::lossless::head_plan(spec, formats)?;
            let sl = take(&mut cur, hp.total_bytes)?;
            Some((sl, hp))
        } else {
            None
        };

        let mtp = if stage.has_drafter && spec.mtp_weights.is_some() {
            let mp = super::super::lossless::mtp_plan(spec, formats)?;
            let sl = take(&mut cur, mp.total_bytes)?;
            Some((sl, mp))
        } else {
            None
        };

        let weight_bytes = cur.total_bytes();
        if spec.v2_census().is_some() && weight_bytes > stage.weights_bytes {
            return Err(format!("compact V2 arena {weight_bytes} exceeds admitted weights {}", stage.weights_bytes));
        }

        // 2. Unified mutable per-lane state (GDP recurrent/conv/grid + Sparse MQA KV/indexer + MTP),
        //    planned via N3's `LaneStatePlan` so every span matches `recurrent` and `sparse` kernels.
        let state_start = cur.total_bytes();
        let state_cfg = StateLayoutConfig {
            context_len: u32::try_from(opts.context_len).map_err(|_| "context_len exceeds u32")?,
            lanes: u32::try_from(opts.lanes).map_err(|_| "lanes exceeds u32")?,
            rollback_slots: u32::from(gdp_state_slots > 1),
            kv_format: opts.kv_format,
            indexer_format: opts.indexer_format,
            mtp_kv_format: opts.mtp_kv_format,
            mtp_indexer_format: opts.mtp_indexer_format,
            include_mtp: mtp.is_some(),
            block_range: stage.block_start..stage.block_end,
        };
        let conv_side = if gdp_state_slots > 1 {
            gdp_max_draft_rows.max(1)
        } else {
            0
        };
        let lane_state = LaneStatePlan::plan_with_conv_side(spec, &state_cfg, conv_side)
            .map_err(|e| format!("LaneStatePlan stage {}: {e}", stage.rank))?;
        let state_arena = take(&mut cur, lane_state.total_lanes_bytes)?;
        let state_bytes = cur.total_bytes() - state_start;
        if spec.v2_census().is_some() && state_bytes > stage.kv_cache_bytes.saturating_add(stage.state_bytes) {
            return Err("compact V2 lane layout exceeds admitted state".into());
        }

        // 3. Inter-card border RX / TX spans (aligned for PDMA / NIC RDMA transfers).
        let border_start = cur.total_bytes();
        let border_span_bytes = placement
            .border_token_bytes
            .checked_mul(u64::from(border_rows.max(1)))
            .ok_or("border span overflow")?;
        let border_rx = take(&mut cur, border_span_bytes)?;
        let border_tx = take(&mut cur, border_span_bytes)?;
        let border_bytes = cur.total_bytes() - border_start;

        // 4. Shared transient scratch (sized from the placement plan's conservative scratch bound).
        let scratch_start = cur.total_bytes();
        let scratch_want = if formats.lbf16_trunk {
            // TODO(proof #1217): split the admitted peak into disjoint work and join allocations.
            stage.scratch_bytes.checked_sub(super::super::lossless::join_bytes(spec, formats)?)
                .filter(|&bytes| bytes >= 16 << 20).ok_or("missing trunk join reserve")?
        } else {
            stage.scratch_bytes.max(16 << 20)
        };
        let scratch = take(&mut cur, scratch_want)?;
        let packed_join = if formats.lbf16_trunk || stage.has_final_head && (formats.lbf16_head || formats.lbf16_drafter) {
            if stage.has_final_head && formats.lbf16_drafter && mtp.is_none() {
                return Err("LBF16 drafter requested without MTP placement".into());
            }
            Some(take(&mut cur, super::super::lossless::join_bytes(spec, formats)?)?)
        } else {
            None
        };
        let scratch_bytes = cur.total_bytes() - scratch_start;
        let avail = stage
            .usable_hbm_bytes
            .saturating_sub(stage.session_reserve_bytes);

        // (scores that the card can list, see `decode_stage_join`)
        let kept_scores = match &head {
            Some((_, hp))
                if (hp.unemb_logits_in_fp32 || hp.precision == DensePrecision::Fp8)
                    && listable(hp.vocab_size) =>
            {
                let row = u64::from(hp.vocab_size) * 2;
                Some(take(&mut cur, row * u64::from(KEPT_SCORE_ROWS) * lanes as u64)?)
            }
            _ => None,
        };

        // 5. The same for writing steps. The planned size holds any one block; more lets a stage
        //    join more blocks into one program, so half of what is free goes there, up to the
        //    size a tile has.
        let step_start = cur.total_bytes();
        let step_mem = if stage.step_work_bytes > 0 {
            let rows = stage.step_rows.max(1);
            let border = placement
                .border_token_bytes
                .checked_mul(u64::from(rows))
                .ok_or("step border overflow")?;
            let border_rx = take(&mut cur, border)?;
            let border_tx = take(&mut cur, border)?;
            let least = stage.step_work_bytes.max(16 << 20);
            let spare = avail.saturating_sub(cur.total_bytes()) / 2;
            let want = least.max(spare.min(scratch_want)) / 4096 * 4096;
            let scratch = take(&mut cur, want)?;
            Some(StepWorkMemory { border_rows: rows, border_rx, border_tx, scratch })
        } else {
            None
        };
        let step_bytes = cur.total_bytes() - step_start;

        let layout_hbm_bytes = cur.total_bytes();
        let total_hbm_bytes = layout_hbm_bytes.next_multiple_of(4096);
        if total_hbm_bytes > avail {
            return Err(format!(
                "stage {} [{}] arena {:.2} GiB (weights {:.2} + state {:.2} + border {:.3} + scratch {:.2} + step work {:.2}) \
                 exceeds available card HBM {:.2} GiB (usable {:.2} - reserve {:.2}, {total_hbm_bytes} bytes needed vs {avail} available)",
                stage.rank,
                stage.pci,
                total_hbm_bytes as f64 / (1u64 << 30) as f64,
                weight_bytes as f64 / (1u64 << 30) as f64,
                state_bytes as f64 / (1u64 << 30) as f64,
                border_bytes as f64 / (1u64 << 30) as f64,
                scratch_bytes as f64 / (1u64 << 30) as f64,
                step_bytes as f64 / (1u64 << 30) as f64,
                avail as f64 / (1u64 << 30) as f64,
                stage.usable_hbm_bytes as f64 / (1u64 << 30) as f64,
                stage.session_reserve_bytes as f64 / (1u64 << 30) as f64,
            ));
        }

        Ok(Self {
            rank: stage.rank,
            world_size: placement.stages.len(),
            block_start: stage.block_start,
            block_end: stage.block_end,
            lanes,
            max_ctx: opts.context_len,
            border_rows: border_rows.max(1),
            border_token_bytes: placement.border_token_bytes,
            tok_embeddings,
            blocks,
            trunk,
            packed: None,
            packed_join,
            head,
            mtp,
            lane_state,
            state_arena,
            border_rx,
            border_tx,
            scratch,
            step_mem,
            reader_rows: stage.step_rows,
            step_readers: None,
            kept_scores,
            weight_bytes,
            state_bytes,
            border_bytes,
            scratch_bytes,
            layout_hbm_bytes,
            total_hbm_bytes,
            formats: *formats,
            flash_single_wide: false,
            moe_sram: false,
            moe_extra: None,
        })
    }

    pub(crate) fn with_flash_single_wide(mut self, active: bool) -> Self {
        self.flash_single_wide = active;
        self
    }
}

// ===========================================================================
// Live Direct-SCAL streaming uploader & multi-card load qualification command
// ===========================================================================
