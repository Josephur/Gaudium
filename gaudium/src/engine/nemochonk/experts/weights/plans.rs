//! MoE and live-compacted MoE weight plans, key helpers, and HBM span binding.

use super::*;

/// Exact HBM layout of one Shortcut Latent MoE block's weights (routed MXFP4 pools + dense
/// projections + norms + wide-residual read/write/retention logits).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoeWeightsPlan {
    pub block_idx: usize,
    pub dim: u32,
    pub num_streams: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub latent_dim: u32,
    pub expert_hidden_dim: u32,
    pub shared_hidden_dim: u32,
    pub shared_precision: DensePrecision,
    pub latent_precision: DensePrecision,
    pub w1_extents: W4TiledExtents,
    pub w2_extents: W4TiledExtents,

    // Wide-residual + norm tensors (shortcut routed reader, shared-expert reader, combined writer)
    pub shortcut_read_logit: SpanSlice,
    pub shortcut_norm_w: SpanSlice,
    pub ffn_read_logit: SpanSlice,
    pub ffn_norm_w: SpanSlice,
    pub ffn_write_logit: SpanSlice,
    pub ffn_retention_logit: SpanSlice,

    // Router (BF16) & latent projections (BF16 or FP8-143 + per-output-channel BF16 scale)
    pub gate_w: SpanSlice,
    pub router_biases: SpanSlice,
    pub down_proj_w: SpanSlice,
    pub down_proj_scale: Option<SpanSlice>,
    pub latent_norm_w: SpanSlice,
    pub up_proj_w: SpanSlice,
    pub up_proj_scale: Option<SpanSlice>,

    // Shared expert (BF16 or FP8-143 + per-output-channel BF16 scale)
    pub shared_w1: SpanSlice,
    pub shared_w1_scale: Option<SpanSlice>,
    pub shared_w2: SpanSlice,
    pub shared_w2_scale: Option<SpanSlice>,

    // Packed MXFP4 routed experts (4.25 bits/weight resident in HBM)
    pub w1_codes: SpanSlice,
    pub w1_scales: SpanSlice,
    pub w2_codes: SpanSlice,
    pub w2_scales: SpanSlice,

    pub total_bytes: u64,
    pub host_upload_scratch: u64,
}

/// Canonical named keys stored in [`crate::engine::nemochonk::block::BlockExecCtx::weights`]
/// for a Shortcut Latent MoE block.
pub mod moe_keys {
    pub const SHORTCUT_READ_LOGIT: &str = "shortcut_read_logit";
    pub const SHORTCUT_NORM_W: &str = "shortcut_norm_w";
    pub const FFN_READ_LOGIT: &str = "ffn_read_logit";
    pub const FFN_NORM_W: &str = "ffn_norm_w";
    pub const FFN_WRITE_LOGIT: &str = "ffn_write_logit";
    pub const FFN_RETENTION_LOGIT: &str = "ffn_retention_logit";
    pub const GATE_W: &str = "gate_w";
    pub const ROUTER_BIASES: &str = "router_biases";
    pub const DOWN_PROJ_W: &str = "down_proj_w";
    pub const DOWN_PROJ_SCALE: &str = "down_proj_scale";
    pub const LATENT_NORM_W: &str = "latent_norm_w";
    pub const UP_PROJ_W: &str = "up_proj_w";
    pub const UP_PROJ_SCALE: &str = "up_proj_scale";
    pub const SHARED_W1: &str = "shared_w1";
    pub const SHARED_W1_SCALE: &str = "shared_w1_scale";
    pub const SHARED_W2: &str = "shared_w2";
    pub const SHARED_W2_SCALE: &str = "shared_w2_scale";
    pub const W1_CODES: &str = "w1_codes";
    pub const W1_SCALES: &str = "w1_scales";
    pub const W2_CODES: &str = "w2_codes";
    pub const W2_SCALES: &str = "w2_scales";
}

/// Bound device spans for one Shortcut Latent MoE block's weights.
#[derive(Clone, Copy, Debug)]
pub struct MoeWeightSpans {
    pub shortcut_read_logit: Span,
    pub shortcut_norm_w: Span,
    pub ffn_read_logit: Span,
    pub ffn_norm_w: Span,
    pub ffn_write_logit: Span,
    pub ffn_retention_logit: Span,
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

/// Bound device spans & static metadata for a load-time dead-channel-compacted MXFP4 MoE layer.
///
/// Drops ONLY channels where every `w1` row nibble or every `w2` column nibble is in `{0, 8}`
/// (`±0.0`) with all expert scales verified finite (`< 253`). Keeps all live 4-bit codes and
/// UE8M0 scales unmodified with zero re-quantization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveExpertSpans {
    /// Per-layer compacted hidden ceiling (`max_e ceil(n_live[e] / 256) * 256`, rounded to even
    /// tiles when `> 4,096` so `p_w1 = 2` divides evenly). Strictly `<= d_exp_orig`.
    pub d_exp_live: u32,
    /// Sum of `tiles_live[e]` across all `E` experts (`>= 1`).
    pub total_w1_tiles: u32,
    /// Sum of `ceil(n_live[e] / 2)` across all `E` experts (`>= 1`).
    pub total_w2_pairs: u32,
    /// Compacted `w1` packed codes `U8 [256, d_lat / 2, total_w1_tiles]`.
    pub w1_codes_live: Span,
    /// Compacted `w1` packed scales `U8 [256, d_lat / 32, total_w1_tiles]`.
    pub w1_scales_live: Span,
    /// Compacted `w2` packed codes `U8 [256, total_w2_pairs, d_lat / 256]` (contiguous per tile).
    pub w2_codes_live: Span,
    /// Original unmodified `w2` scales `U8 [256, d_exp_orig / 32, d_lat / 256, E]`.
    pub w2_scales: Span,
    /// Per-expert metadata `I32 [4, E]`: `[w1_tile_off, tiles_live, w2_pair_off, n_live]`.
    pub exp_meta: Span,
    /// Per-expert prefix live-channel counts `I32 [d_exp_orig / 32 + 1, E]`.
    pub blk_off: Span,
}

/// Result of load-time scanning all `E` experts of one Shortcut Latent MoE block for dead channels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoeLiveScan {
    pub block_idx: usize,
    pub d_exp_orig: u32,
    pub d_exp_live: u32,
    pub total_w1_tiles: u32,
    pub total_w2_pairs: u32,
    pub scales_normal: [bool; 2],
    pub min_live: u32,
    pub max_live: u32,
    pub sum_live: u64,
    pub experts: Vec<LiveExpertScan>,
    /// True iff dead-channel compaction saves HBM bytes (and has >= 1 live tile & pair).
    pub worth_compacting: bool,
}

impl MoeLiveScan {
    pub fn dead_fraction(&self) -> f64 {
        let total = u64::from(self.d_exp_orig) * (self.experts.len() as u64);
        if total == 0 {
            0.0
        } else {
            1.0 - (self.sum_live as f64) / (total as f64)
        }
    }
}

/// Compacted HBM weight layout of one Shortcut Latent MoE block (exact dense slices + compacted
/// live `w1`/`w2` pools + `exp_meta` + `blk_off`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoeLiveWeightsPlan {
    pub base: MoeWeightsPlan,
    pub d_exp_live: u32,
    pub total_w1_tiles: u32,
    pub total_w2_pairs: u32,
    pub w1_codes_live: SpanSlice,
    pub w1_scales_live: SpanSlice,
    pub w2_codes_live: SpanSlice,
    pub w2_scales: SpanSlice,
    pub exp_meta: SpanSlice,
    pub blk_off: SpanSlice,
    pub total_bytes: u64,
    pub saved_bytes: u64,
}

impl MoeLiveWeightsPlan {
    /// Plans exact HBM layout for a compacted MoE block from `base` and `scan`.
    // TODO(rusty-bends-overhaul): every slice is pairwise disjoint, 128-byte aligned, fits in
    // `total_bytes`, and `total_bytes + saved_bytes >= base.total_bytes` when compacted.
    pub fn from_scan(base: &MoeWeightsPlan, scan: &MoeLiveScan) -> Result<Self, String> {
        if scan.total_w1_tiles == 0 || scan.total_w2_pairs == 0 {
            return Err("MoeLiveWeightsPlan requires >= 1 live w1 tile and >= 1 live w2 pair".into());
        }
        let mut cur = LayoutCursor::new();
        let mut take = |bytes: u64| -> Result<SpanSlice, String> {
            let (offset, bytes) = cur.alloc(bytes)?;
            Ok(SpanSlice { offset, bytes })
        };

        // Re-plan the exact dense tensors first, then the compacted MXFP4 pools.
        let mut b = base.clone();
        b.shortcut_read_logit = take(base.shortcut_read_logit.bytes)?;
        b.shortcut_norm_w = take(base.shortcut_norm_w.bytes)?;
        b.ffn_read_logit = take(base.ffn_read_logit.bytes)?;
        b.ffn_norm_w = take(base.ffn_norm_w.bytes)?;
        b.ffn_write_logit = take(base.ffn_write_logit.bytes)?;
        b.ffn_retention_logit = take(base.ffn_retention_logit.bytes)?;
        b.gate_w = take(base.gate_w.bytes)?;
        b.router_biases = take(base.router_biases.bytes)?;
        b.down_proj_w = take(base.down_proj_w.bytes)?;
        if let Some(ds) = base.down_proj_scale {
            b.down_proj_scale = Some(take(ds.bytes)?);
        }
        b.latent_norm_w = take(base.latent_norm_w.bytes)?;
        b.up_proj_w = take(base.up_proj_w.bytes)?;
        if let Some(us) = base.up_proj_scale {
            b.up_proj_scale = Some(take(us.bytes)?);
        }
        b.shared_w1 = take(base.shared_w1.bytes)?;
        if let Some(s1) = base.shared_w1_scale {
            b.shared_w1_scale = Some(take(s1.bytes)?);
        }
        b.shared_w2 = take(base.shared_w2.bytes)?;
        if let Some(s2) = base.shared_w2_scale {
            b.shared_w2_scale = Some(take(s2.bytes)?);
        }

        let d_lat = u64::from(base.latent_dim);
        let nt2 = d_lat / 256;
        let e = u64::from(base.num_experts);
        let nblk2 = u64::from(base.expert_hidden_dim) / 32;

        let w1_c_bytes = 256u64
            .checked_mul(d_lat / 2)
            .and_then(|v| v.checked_mul(u64::from(scan.total_w1_tiles)))
            .ok_or("live w1_codes byte overflow")?;
        let w1_s_bytes = 256u64
            .checked_mul(d_lat / 32)
            .and_then(|v| v.checked_mul(u64::from(scan.total_w1_tiles)))
            .ok_or("live w1_scales byte overflow")?;
        let w2_c_bytes = 256u64
            .checked_mul(u64::from(scan.total_w2_pairs))
            .and_then(|v| v.checked_mul(nt2))
            .ok_or("live w2_codes byte overflow")?;
        let w2_s_bytes = base.w2_extents.scale_bytes;
        let exp_meta_bytes = 4u64 * e * 4;
        let blk_off_bytes = (nblk2 + 1) * e * 4;

        let w1_codes_live = take(w1_c_bytes)?;
        let w1_scales_live = take(w1_s_bytes)?;
        let w2_codes_live = take(w2_c_bytes)?;
        let w2_scales = take(w2_s_bytes)?;
        let exp_meta = take(exp_meta_bytes)?;
        let blk_off = take(blk_off_bytes)?;

        // Point base's w1/w2 slices at the compacted spans so `base.bind` stays in bounds;
        // callers execute compacted pools via `LiveExpertSpans`.
        b.w1_codes = w1_codes_live;
        b.w1_scales = w1_scales_live;
        b.w2_codes = w2_codes_live;
        b.w2_scales = w2_scales;
        b.total_bytes = cur.total_bytes();

        let total_bytes = cur.total_bytes();
        let saved_bytes = base.total_bytes.saturating_sub(total_bytes);
        Ok(Self {
            base: b,
            d_exp_live: scan.d_exp_live,
            total_w1_tiles: scan.total_w1_tiles,
            total_w2_pairs: scan.total_w2_pairs,
            w1_codes_live,
            w1_scales_live,
            w2_codes_live,
            w2_scales,
            exp_meta,
            blk_off,
            total_bytes,
            saved_bytes,
        })
    }

    pub fn bind(&self, base_span: Span) -> Result<(MoeWeightSpans, LiveExpertSpans), String> {
        let mw = self.base.bind(base_span)?;
        let live = LiveExpertSpans {
            d_exp_live: self.d_exp_live,
            total_w1_tiles: self.total_w1_tiles,
            total_w2_pairs: self.total_w2_pairs,
            w1_codes_live: self.w1_codes_live.bind(base_span)?,
            w1_scales_live: self.w1_scales_live.bind(base_span)?,
            w2_codes_live: self.w2_codes_live.bind(base_span)?,
            w2_scales: self.w2_scales.bind(base_span)?,
            exp_meta: self.exp_meta.bind(base_span)?,
            blk_off: self.blk_off.bind(base_span)?,
        };
        Ok((mw, live))
    }
}


impl MoeWeightsPlan {
    /// Plans exact HBM weight bytes for trunk MoE block `block` strictly from `spec` (BF16 shared expert & latent).
    pub fn from_block(spec: &NemoChonkSpec, block: &BlockSpec) -> Result<Self, String> {
        Self::from_block_with_precisions(spec, block, DensePrecision::Bf16, DensePrecision::Bf16)
    }

    /// Plans exact HBM weight bytes for trunk MoE block `block` with selectable shared-expert precision.
    pub fn from_block_with_precision(
        spec: &NemoChonkSpec,
        block: &BlockSpec,
        shared_precision: DensePrecision,
    ) -> Result<Self, String> {
        Self::from_block_with_precisions(spec, block, shared_precision, DensePrecision::Bf16)
    }

    /// Plans exact HBM weight bytes for trunk MoE block `block` with selectable shared-expert and
    /// latent (`down_proj`/`up_proj`) precisions.
    // TODO(rusty-bends-overhaul): when latent_precision == Fp8, dim and latent_dim are divisible by 256
    // and down_proj_scale/up_proj_scale are 128B-aligned and disjoint from every other slice.
    pub fn from_block_with_precisions(
        spec: &NemoChonkSpec,
        block: &BlockSpec,
        shared_precision: DensePrecision,
        latent_precision: DensePrecision,
    ) -> Result<Self, String> {
        let Some(FfnSpec::ShortcutMoe(_)) = &block.ffn else {
            return Err(format!("block {} is not a ShortcutMoe block", block.block_idx));
        };
        let d = spec.dim;
        let s = spec.wide_residual.num_residuals;
        let e = spec.moe.num_experts;
        let k = spec.moe.num_experts_per_tok;
        let d_lat = spec.moe.expert_latent_dim;
        let d_exp = spec.moe.expert_hidden_dim;
        let d_sh = spec.moe.shared_hidden_dim().map_err(|err| err.to_string())?;

        if d == 0 || d % 128 != 0 {
            return Err(format!("NemoChonk dim {d} must be a positive multiple of 128"));
        }
        if d_lat == 0 || d_lat % 256 != 0 {
            return Err(format!("MoE latent_dim {d_lat} must be a positive multiple of 256"));
        }
        if d_exp == 0 || d_exp % 256 != 0 {
            return Err(format!("MoE expert_hidden_dim {d_exp} must be a positive multiple of 256"));
        }
        if d_sh == 0 || d_sh % 128 != 0 {
            return Err(format!("MoE shared_hidden_dim {d_sh} must be a positive multiple of 128"));
        }
        if shared_precision == DensePrecision::Fp8 && (d % 256 != 0 || d_sh % 256 != 0) {
            return Err(format!(
                "FP8 shared expert requires dim ({d}) and shared_hidden_dim ({d_sh}) divisible by 256"
            ));
        }
        if latent_precision == DensePrecision::Fp8 && (d % 256 != 0 || d_lat % 256 != 0) {
            return Err(format!(
                "FP8 MoE latent projections require dim ({d}) and latent_dim ({d_lat}) divisible by 256"
            ));
        }
        if e == 0 || e > 512 || e % 64 != 0 {
            return Err(format!("MoE num_experts {e} must be a multiple of 64 in 64..=512"));
        }
        if k == 0 || k > 12 || k > e {
            return Err(format!("MoE top_k {k} must be in 1..=min(12, {e})"));
        }

        let w1_extents = W4Format::MXFP4.tiled_extents(d_exp, d_lat, e)?;
        let w2_extents = W4Format::MXFP4.tiled_extents(d_lat, d_exp, e)?;

        let mut cur = LayoutCursor::new();
        let mut take = |bytes: u64| -> Result<SpanSlice, String> {
            let (offset, bytes) = cur.alloc(bytes)?;
            Ok(SpanSlice { offset, bytes })
        };

        let s_f32 = s.checked_mul(4).ok_or("stream f32 overflow")?;
        let d_bf16 = d.checked_mul(2).ok_or("dim bf16 overflow")?;
        let d_lat_bf16 = d_lat.checked_mul(2).ok_or("latent bf16 overflow")?;

        let shortcut_read_logit = take(s_f32)?;
        let shortcut_norm_w = take(d_bf16)?;
        let ffn_read_logit = take(s_f32)?;
        let ffn_norm_w = take(d_bf16)?;
        let ffn_write_logit = take(s_f32)?;
        let ffn_retention_logit = take(s_f32)?;

        let gate_w = take(e.checked_mul(d).and_then(|v| v.checked_mul(2)).ok_or("gate bytes")?)?;
        let router_biases = take(e.checked_mul(4).ok_or("router_biases bytes")?)?;
        let lat_elem = match latent_precision {
            DensePrecision::Bf16 => 2u64,
            DensePrecision::Fp8 => 1u64,
        };
        let down_proj_w = take(d_lat.checked_mul(d).and_then(|v| v.checked_mul(lat_elem)).ok_or("down_proj bytes")?)?;
        let down_proj_scale = match latent_precision {
            DensePrecision::Bf16 => None,
            DensePrecision::Fp8 => Some(take(d_lat_bf16)?),
        };
        let latent_norm_w = take(d_lat_bf16)?;
        let up_proj_w = take(d.checked_mul(d_lat).and_then(|v| v.checked_mul(lat_elem)).ok_or("up_proj bytes")?)?;
        let up_proj_scale = match latent_precision {
            DensePrecision::Bf16 => None,
            DensePrecision::Fp8 => Some(take(d_bf16)?),
        };

        let sh_elem = match shared_precision {
            DensePrecision::Bf16 => 2u64,
            DensePrecision::Fp8 => 1u64,
        };
        let shared_w1 = take(d_sh.checked_mul(d).and_then(|v| v.checked_mul(sh_elem)).ok_or("shared_w1 bytes")?)?;
        let shared_w1_scale = match shared_precision {
            DensePrecision::Bf16 => None,
            DensePrecision::Fp8 => Some(take(d_sh.checked_mul(2).ok_or("shared_w1_scale bytes")?)?),
        };
        let shared_w2 = take(d.checked_mul(d_sh).and_then(|v| v.checked_mul(sh_elem)).ok_or("shared_w2 bytes")?)?;
        let shared_w2_scale = match shared_precision {
            DensePrecision::Bf16 => None,
            DensePrecision::Fp8 => Some(take(d_bf16)?),
        };

        let w1_codes = take(w1_extents.code_bytes)?;
        let w1_scales = take(w1_extents.scale_bytes)?;
        let w2_codes = take(w2_extents.code_bytes)?;
        let w2_scales = take(w2_extents.scale_bytes)?;

        // Peak host staging during streaming upload: largest dense matrix OR 16 experts of w1/w2 packed.
        let chunk_e = e.min(16);
        let packed_chunk = (w1_extents.expert_code_bytes() + w1_extents.expert_scale_bytes())
            .max(w2_extents.expert_code_bytes() + w2_extents.expert_scale_bytes())
            .saturating_mul(chunk_e);
        let sh_bf16_bytes = d_sh.saturating_mul(d).saturating_mul(2);
        let host_upload_scratch = sh_bf16_bytes.max(packed_chunk);

        Ok(Self {
            block_idx: block.block_idx,
            dim: u32::try_from(d).map_err(|_| "dim exceeds u32")?,
            num_streams: u32::try_from(s).map_err(|_| "num_streams exceeds u32")?,
            num_experts: u32::try_from(e).map_err(|_| "num_experts exceeds u32")?,
            top_k: u32::try_from(k).map_err(|_| "top_k exceeds u32")?,
            latent_dim: u32::try_from(d_lat).map_err(|_| "latent_dim exceeds u32")?,
            expert_hidden_dim: u32::try_from(d_exp).map_err(|_| "expert_hidden_dim exceeds u32")?,
            shared_hidden_dim: u32::try_from(d_sh).map_err(|_| "shared_hidden_dim exceeds u32")?,
            shared_precision,
            latent_precision,
            w1_extents,
            w2_extents,
            shortcut_read_logit,
            shortcut_norm_w,
            ffn_read_logit,
            ffn_norm_w,
            ffn_write_logit,
            ffn_retention_logit,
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

    pub fn bind(&self, base: Span) -> Result<MoeWeightSpans, String> {
        Ok(MoeWeightSpans {
            shortcut_read_logit: self.shortcut_read_logit.bind(base)?,
            shortcut_norm_w: self.shortcut_norm_w.bind(base)?,
            ffn_read_logit: self.ffn_read_logit.bind(base)?,
            ffn_norm_w: self.ffn_norm_w.bind(base)?,
            ffn_write_logit: self.ffn_write_logit.bind(base)?,
            ffn_retention_logit: self.ffn_retention_logit.bind(base)?,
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

    pub fn bind_map(&self, base: Span) -> Result<BTreeMap<String, Span>, String> {
        let s = self.bind(base)?;
        let mut m = BTreeMap::new();
        for (k, v) in [
            (moe_keys::SHORTCUT_READ_LOGIT, s.shortcut_read_logit),
            (moe_keys::SHORTCUT_NORM_W, s.shortcut_norm_w),
            (moe_keys::FFN_READ_LOGIT, s.ffn_read_logit),
            (moe_keys::FFN_NORM_W, s.ffn_norm_w),
            (moe_keys::FFN_WRITE_LOGIT, s.ffn_write_logit),
            (moe_keys::FFN_RETENTION_LOGIT, s.ffn_retention_logit),
            (moe_keys::GATE_W, s.gate_w),
            (moe_keys::ROUTER_BIASES, s.router_biases),
            (moe_keys::DOWN_PROJ_W, s.down_proj_w),
            (moe_keys::LATENT_NORM_W, s.latent_norm_w),
            (moe_keys::UP_PROJ_W, s.up_proj_w),
            (moe_keys::SHARED_W1, s.shared_w1),
            (moe_keys::SHARED_W2, s.shared_w2),
            (moe_keys::W1_CODES, s.w1_codes),
            (moe_keys::W1_SCALES, s.w1_scales),
            (moe_keys::W2_CODES, s.w2_codes),
            (moe_keys::W2_SCALES, s.w2_scales),
        ] {
            m.insert(k.to_owned(), v);
        }
        if let Some(sc) = s.down_proj_scale {
            m.insert(moe_keys::DOWN_PROJ_SCALE.to_owned(), sc);
        }
        if let Some(sc) = s.up_proj_scale {
            m.insert(moe_keys::UP_PROJ_SCALE.to_owned(), sc);
        }
        if let Some(sc) = s.shared_w1_scale {
            m.insert(moe_keys::SHARED_W1_SCALE.to_owned(), sc);
        }
        if let Some(sc) = s.shared_w2_scale {
            m.insert(moe_keys::SHARED_W2_SCALE.to_owned(), sc);
        }
        Ok(m)
    }
}

impl MoeWeightSpans {
    pub fn from_map(weights: &BTreeMap<String, Span>, block_idx: usize) -> Result<Self, String> {
        let get = |name: &str| -> Result<Span, String> {
            weights
                .get(name)
                .copied()
                .ok_or_else(|| format!("MoE block {block_idx} missing weight span '{name}'"))
        };
        Ok(Self {
            shortcut_read_logit: get(moe_keys::SHORTCUT_READ_LOGIT)?,
            shortcut_norm_w: get(moe_keys::SHORTCUT_NORM_W)?,
            ffn_read_logit: get(moe_keys::FFN_READ_LOGIT)?,
            ffn_norm_w: get(moe_keys::FFN_NORM_W)?,
            ffn_write_logit: get(moe_keys::FFN_WRITE_LOGIT)?,
            ffn_retention_logit: get(moe_keys::FFN_RETENTION_LOGIT)?,
            gate_w: get(moe_keys::GATE_W)?,
            router_biases: get(moe_keys::ROUTER_BIASES)?,
            down_proj_w: get(moe_keys::DOWN_PROJ_W)?,
            down_proj_scale: weights.get(moe_keys::DOWN_PROJ_SCALE).copied(),
            latent_norm_w: get(moe_keys::LATENT_NORM_W)?,
            up_proj_w: get(moe_keys::UP_PROJ_W)?,
            up_proj_scale: weights.get(moe_keys::UP_PROJ_SCALE).copied(),
            shared_w1: get(moe_keys::SHARED_W1)?,
            shared_w1_scale: weights.get(moe_keys::SHARED_W1_SCALE).copied(),
            shared_w2: get(moe_keys::SHARED_W2)?,
            shared_w2_scale: weights.get(moe_keys::SHARED_W2_SCALE).copied(),
            w1_codes: get(moe_keys::W1_CODES)?,
            w1_scales: get(moe_keys::W1_SCALES)?,
            w2_codes: get(moe_keys::W2_CODES)?,
            w2_scales: get(moe_keys::W2_SCALES)?,
        })
    }
}

