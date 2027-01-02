//! V2 FP8-143 expert weight plans, matrix layouts, expanded binding, and upload stats.

use super::*;

/// Only the matrix payload varies. Both layouts use the same route metadata,
/// row scales, FP32 overflow residuals and rotating bank schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V2Matrices<S> {
    Packed {
        w1_codes_lo: S,
        w1_codes_hi: S,
        w1_dshifts: S,
        w2_codes_lo: S,
        w2_codes_hi: S,
        w2_dshifts: S,
        w2_blk_meta: S,
    },
    /// One contiguous Kn matrix per expert, addressed in 256-byte lines.
    Expanded { w1: S, w2: S },
}

pub(super) const EXPANDED_BATCH: usize = 8;

/// Bound device spans & static metadata for V2 Pass 4b FP8-143 4-aligned living-row compacted
/// MXFP4 experts (`v2_mxfp4_deq_fp8` + `v2_mxfp4_deq_fp8_w2` + `v2_act_ops` + `v2_route_plan`).
///
/// Drops dead channels at load time, pads each non-empty `w2` 32-block to 4 cols (`l_live4`),
/// factors per-row power-of-two scales `R1`/`R2` using ONLY non-zero blocks, stores `dist_shift =
/// ((5 - d) << 3)` (`0xFF` for zero/overflow), carries 100% of `>10`-octave `w2` blocks at exact
/// FP32 in `w2_ovf_*` (**0 weights changed across all layers**), and splits `w1` tiles and `w2`
/// experts into `lo`/`hi` halves strictly `<= i32::MAX` bytes (+4 zero tail pairs on `w2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V2Fp8WeightSpans {
    pub matrices: V2Matrices<Span>,
    /// Per-layer compacted hidden ceiling (`max_e ceil256(l_live4[e]).max(256)` <= `min(d_exp_orig, 8192)`).
    pub d_exp_live: u32,
    pub w1_total_tiles: u32,
    pub w1_tiles_lo: u32,
    pub w1_tiles_hi: u32,
    pub w2_pairs_lo: u32,
    pub w2_pairs_hi: u32,
    /// Number of exact FP32 `w2` overflow entries (`>= 1` allocated; dummy entry when `has_ovf == false`).
    pub w2_ovf_entries: u32,
    /// True iff this layer has at least one `>10`-octave `w2` overflow block (`false` -> 0.0 us in Comb2Row).
    pub has_ovf: bool,
    /// `BF16 [256, w1_total_tiles]`.
    pub w1_r1_scale: Span,
    /// `BF16 [d_lat, E]`.
    pub w2_r2_scale: Span,
    /// `I32 [2, d_lat / 128, E]`: `{start, count}` into `w2_ovf_meta` / `w2_ovf_w`.
    pub w2_ovf_idx: Span,
    /// `I32 [4, w2_ovf_entries]`: `{local_n, ti, q, 0}`, or a grouped pair (`append_w2_corrections`).
    pub w2_ovf_meta: Span,
    /// `F32 [64, w2_ovf_entries]`: exact FP32 weights for `>10`-octave `w2` overflow 64-groups.
    pub w2_ovf_w: Span,
    /// `I32 [4, E]`: `{w1_tile_base, tiles_w1, (p_base_w2 << 1) | w2_use_hi, l_live4}`.
    pub exp_meta: Span,
}

/// Exact HBM layout of one V2 Pass 4b FP8-143 living-row Shortcut Latent MoE block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct V2Fp8WeightsPlan {
    pub matrices: V2Matrices<SpanSlice>,
    pub base: MoeWeightsPlan,
    pub d_exp_live: u32,
    pub w1_total_tiles: u32,
    pub w1_tiles_lo: u32,
    pub w1_tiles_hi: u32,
    pub w2_pairs_lo: u32,
    pub w2_pairs_hi: u32,
    pub w2_ovf_entries: u32,
    pub has_ovf: bool,
    pub w1_r1_scale: SpanSlice,
    pub w2_r2_scale: SpanSlice,
    pub w2_ovf_idx: SpanSlice,
    pub w2_ovf_meta: SpanSlice,
    pub w2_ovf_w: SpanSlice,
    pub exp_meta: SpanSlice,
    pub total_bytes: u64,
    pub saved_bytes: u64,
}

/// Summary statistics returned by [`upload_moe_block_weights_v2`].
#[derive(Clone, Copy, Debug)]
pub struct V2UploadStats {
    pub d_exp_live: u32,
    pub w1_total_tiles: u32,
    pub w2_pairs_total: u32,
    /// Always `0` in Pass 4b (refuses `w1` span > 10; carries 100% of `w2` >10-octave blocks at FP32).
    pub w1_flushed_blks: usize,
    pub w2_flushed_blks: usize,
    pub max_flushed_abs: f32,
    /// Number of `>10`-octave `w2` blocks preserved losslessly in `w2_ovf_*`.
    pub w2_ovf_blks: usize,
    /// Outputs whose first entry is part of a grouped pair, and the pairs (#1667).
    pub w2_grouped_rows: usize,
    pub w2_grouped_pairs: usize,
    pub w2_ovf_entries: u32,
    pub saved_bytes: u64,
}

/// Shared V2 Pass 4b FP8-143 living-row pool metadata and HBM slices, reused by both trunk
/// [`V2Fp8WeightsPlan`] and single-stream MTP [`V2Fp8MtpWeightsPlan`].
struct V2PoolLayout {
    matrices: V2Matrices<SpanSlice>,
    d_exp_live: u32,
    w1_total_tiles: u32,
    w1_tiles_lo: u32,
    w1_tiles_hi: u32,
    w2_pairs_lo: u32,
    w2_pairs_hi: u32,
    w2_ovf_entries: u32,
    has_ovf: bool,
    w1_r1_scale: SpanSlice,
    w2_r2_scale: SpanSlice,
    w2_ovf_idx: SpanSlice,
    w2_ovf_meta: SpanSlice,
    w2_ovf_w: SpanSlice,
    exp_meta: SpanSlice,
}

impl V2PoolLayout {
    fn alloc_from_scan(
        cur: &mut LayoutCursor,
        num_experts: u32,
        expert_hidden_dim: u32,
        latent_dim: u32,
        scan: &MoeLiveScan,
    ) -> Result<Self, String> {
        let e = num_experts as usize;
        if scan.d_exp_orig != expert_hidden_dim {
            return Err("V2 scan does not match expert dimension".into());
        }
        if e < 2 || scan.experts.len() != e {
            return Err(format!(
                "V2Fp8WeightsPlan requires E >= 2 matching scan ({} vs {e})",
                scan.experts.len()
            ));
        }
        if expert_hidden_dim as usize > V2_MAX_RELU2_DIM {
            return Err(format!(
                "V2Fp8WeightsPlan: expert_hidden_dim {expert_hidden_dim} exceeds VLM cap {V2_MAX_RELU2_DIM}"
            ));
        }
        let e_half = e / 2;
        let mut w1_total_tiles = 0u32;
        let mut w2_pairs_lo = 0u32;
        let mut w2_pairs_hi = 0u32;
        let mut max_l_pad = 256u32;
        let mut raw_ovf_entries = 0u32;
        for (ei, ex) in scan.experts.iter().enumerate() {
            let nl4 = ex.l_live4;
            if nl4 > expert_hidden_dim || nl4 % 4 != 0 {
                return Err(format!("invalid V2 live count {nl4} for expert {ei}"));
            }
            let lp = nl4.next_multiple_of(256).max(256);
            if lp as usize > V2_MAX_RELU2_DIM {
                return Err(format!(
                    "V2Fp8WeightsPlan expert {ei} l_pad {lp} exceeds {V2_MAX_RELU2_DIM}"
                ));
            }
            max_l_pad = max_l_pad.max(lp);
            let tw = lp / 256;
            let np = (nl4 / 2).max(2);
            w1_total_tiles = w1_total_tiles.checked_add(tw).ok_or("v2 w1_total_tiles overflow")?;
            raw_ovf_entries = raw_ovf_entries
                .checked_add(ex.w2_ovf_entries)
                .ok_or("v2 w2_ovf_entries overflow")?;
            if ei < e_half {
                w2_pairs_lo = w2_pairs_lo.checked_add(np).ok_or("v2 w2_pairs_lo overflow")?;
            } else {
                w2_pairs_hi = w2_pairs_hi.checked_add(np).ok_or("v2 w2_pairs_hi overflow")?;
            }
        }
        w2_pairs_lo = w2_pairs_lo
            .checked_add(V2_W2_TAIL_PAIRS)
            .ok_or("v2 w2_pairs_lo tail overflow")?;
        w2_pairs_hi = w2_pairs_hi
            .checked_add(V2_W2_TAIL_PAIRS)
            .ok_or("v2 w2_pairs_hi tail overflow")?;
        let d_exp_live = max_l_pad.min(expert_hidden_dim);
        let w1_tiles_lo = w1_total_tiles / 2;
        let w1_tiles_hi = w1_total_tiles - w1_tiles_lo;
        if w1_tiles_lo == 0 || w1_tiles_hi == 0 || w2_pairs_lo == 0 || w2_pairs_hi == 0 {
            return Err("V2Fp8WeightsPlan requires non-empty lo/hi code halves".into());
        }
        let has_ovf = raw_ovf_entries > 0;
        let w2_ovf_entries = raw_ovf_entries.max(1);

        let mut take = |bytes: u64| -> Result<SpanSlice, String> {
            let (offset, bytes) = cur.alloc(bytes)?;
            Ok(SpanSlice { offset, bytes })
        };
        let d_lat = u64::from(latent_dim);
        let nt2 = d_lat / 256;
        let n_c128 = d_lat / 128;
        let nblk1 = d_lat / 32;
        let nblk2 = u64::from(expert_hidden_dim) / 32;
        let n_chunks = 1u64 << v2_w2_chunks_shift(expert_hidden_dim);
        let eu = u64::from(num_experts);

        let w1_lo_bytes = 256u64 * (d_lat / 2) * u64::from(w1_tiles_lo);
        let w1_hi_bytes = 256u64 * (d_lat / 2) * u64::from(w1_tiles_hi);
        let w2_lo_bytes = 256u64 * u64::from(w2_pairs_lo) * nt2;
        let w2_hi_bytes = 256u64 * u64::from(w2_pairs_hi) * nt2;
        for (tag, len) in [
            ("w1_codes_lo", w1_lo_bytes),
            ("w1_codes_hi", w1_hi_bytes),
            ("w2_codes_lo", w2_lo_bytes),
            ("w2_codes_hi", w2_hi_bytes),
        ] {
            if len > i32::MAX as u64 {
                return Err(format!("V2Fp8WeightsPlan {tag} ({len} B) exceeds 2 GiB TPC U8 limit"));
            }
        }

        let w1_codes_lo = take(w1_lo_bytes)?;
        let w1_codes_hi = take(w1_hi_bytes)?;
        let w1_dshifts = take(256u64 * nblk1 * u64::from(w1_total_tiles))?;
        let w1_r1_scale = take(256u64 * u64::from(w1_total_tiles) * 2)?;
        let w2_codes_lo = take(w2_lo_bytes)?;
        let w2_codes_hi = take(w2_hi_bytes)?;
        let w2_dshifts = take(256u64 * nblk2 * nt2 * eu)?;
        let w2_r2_scale = take(d_lat * 2 * eu)?;
        let w2_blk_meta = take((nblk2 / 4 + n_chunks) * eu * 4)?;
        let w2_ovf_idx = take(2u64 * n_c128 * eu * 4)?;
        let w2_ovf_meta = take(4u64 * u64::from(w2_ovf_entries) * 4)?;
        let w2_ovf_w = take(64u64 * u64::from(w2_ovf_entries) * 4)?;
        let exp_meta = take(4u64 * eu * 4)?;

        Ok(Self {
            matrices: V2Matrices::Packed {
                w1_codes_lo,
                w1_codes_hi,
                w1_dshifts,
                w2_codes_lo,
                w2_codes_hi,
                w2_dshifts,
                w2_blk_meta,
            },
            d_exp_live,
            w1_total_tiles,
            w1_tiles_lo,
            w1_tiles_hi,
            w2_pairs_lo,
            w2_pairs_hi,
            w2_ovf_entries,
            has_ovf,
            w1_r1_scale,
            w2_r2_scale,
            w2_ovf_idx,
            w2_ovf_meta,
            w2_ovf_w,
            exp_meta,
        })
    }
}

fn bind_v2_matrices(matrices: V2Matrices<SpanSlice>, base_span: Span) -> Result<V2Matrices<Span>, String> {
    Ok(match matrices {
        V2Matrices::Expanded { w1, w2 } => V2Matrices::Expanded {
            w1: w1.bind(base_span)?,
            w2: w2.bind(base_span)?,
        },
        V2Matrices::Packed {
            w1_codes_lo,
            w1_codes_hi,
            w1_dshifts,
            w2_codes_lo,
            w2_codes_hi,
            w2_dshifts,
            w2_blk_meta,
        } => V2Matrices::Packed {
            w1_codes_lo: w1_codes_lo.bind(base_span)?,
            w1_codes_hi: w1_codes_hi.bind(base_span)?,
            w1_dshifts: w1_dshifts.bind(base_span)?,
            w2_codes_lo: w2_codes_lo.bind(base_span)?,
            w2_codes_hi: w2_codes_hi.bind(base_span)?,
            w2_dshifts: w2_dshifts.bind(base_span)?,
            w2_blk_meta: w2_blk_meta.bind(base_span)?,
        },
    })
}

/// Exact HBM layout of one V2 Pass 4b FP8-143 living-row single-stream MTP MoE layer
/// (`mtp_layers.{i}`), fitting cleanly inside `MtpLayerWeightsPlan::moe_slice`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct V2Fp8MtpWeightsPlan {
    pub matrices: V2Matrices<SpanSlice>,
    pub base: MtpMoeWeightsPlan,
    pub d_exp_live: u32,
    pub w1_total_tiles: u32,
    pub w1_tiles_lo: u32,
    pub w1_tiles_hi: u32,
    pub w2_pairs_lo: u32,
    pub w2_pairs_hi: u32,
    pub w2_ovf_entries: u32,
    pub has_ovf: bool,
    pub w1_r1_scale: SpanSlice,
    pub w2_r2_scale: SpanSlice,
    pub w2_ovf_idx: SpanSlice,
    pub w2_ovf_meta: SpanSlice,
    pub w2_ovf_w: SpanSlice,
    pub exp_meta: SpanSlice,
    pub total_bytes: u64,
    pub saved_bytes: u64,
}

impl V2Fp8MtpWeightsPlan {
    /// Plans exact HBM layout for a V2 Pass 4b FP8-143 living-row MTP MoE layer from `base` and `scan`.
    // TODO(proof #1217): every slice is pairwise disjoint, 128-byte aligned, every split
    // U8 code half is <= i32::MAX bytes, d_exp_live <= V2_MAX_RELU2_DIM, dense prefix offsets match
    // `base` verbatim, and `total_bytes` fits within `MtpLayerWeightsPlan::moe_slice`.
    pub fn from_scan(base: &MtpMoeWeightsPlan, scan: &MoeLiveScan) -> Result<Self, String> {
        if scan.block_idx != base.layer_idx {
            return Err(format!(
                "V2 MTP scan layer {} does not match plan layer {}",
                scan.block_idx, base.layer_idx
            ));
        }
        let mut cur = LayoutCursor::new();
        let mut take = |bytes: u64| -> Result<SpanSlice, String> {
            let (offset, bytes) = cur.alloc(bytes)?;
            Ok(SpanSlice { offset, bytes })
        };

        let mut b = base.clone();
        if let Some(sn) = base.shortcut_norm_w {
            b.shortcut_norm_w = Some(take(sn.bytes)?);
        }
        b.ffn_norm_w = take(base.ffn_norm_w.bytes)?;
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

        let pool = V2PoolLayout::alloc_from_scan(
            &mut cur,
            base.num_experts,
            base.expert_hidden_dim,
            base.latent_dim,
            scan,
        )?;
        let V2Matrices::Packed {
            w1_codes_lo,
            w1_dshifts,
            w2_codes_lo,
            w2_dshifts,
            ..
        } = pool.matrices
        else {
            return Err("expected packed V2 MTP matrix layout".into());
        };
        b.w1_codes = w1_codes_lo;
        b.w1_scales = w1_dshifts;
        b.w2_codes = w2_codes_lo;
        b.w2_scales = w2_dshifts;
        let total_bytes = cur.total_bytes();
        b.total_bytes = total_bytes;
        let saved_bytes = base.total_bytes.saturating_sub(total_bytes);

        Ok(Self {
            matrices: pool.matrices,
            base: b,
            d_exp_live: pool.d_exp_live,
            w1_total_tiles: pool.w1_total_tiles,
            w1_tiles_lo: pool.w1_tiles_lo,
            w1_tiles_hi: pool.w1_tiles_hi,
            w2_pairs_lo: pool.w2_pairs_lo,
            w2_pairs_hi: pool.w2_pairs_hi,
            w2_ovf_entries: pool.w2_ovf_entries,
            has_ovf: pool.has_ovf,
            w1_r1_scale: pool.w1_r1_scale,
            w2_r2_scale: pool.w2_r2_scale,
            w2_ovf_idx: pool.w2_ovf_idx,
            w2_ovf_meta: pool.w2_ovf_meta,
            w2_ovf_w: pool.w2_ovf_w,
            exp_meta: pool.exp_meta,
            total_bytes,
            saved_bytes,
        })
    }

    pub fn bind(&self, base_span: Span) -> Result<(MtpMoeWeightSpans, V2Fp8WeightSpans), String> {
        let mw = self.base.bind(base_span)?;
        let v2 = V2Fp8WeightSpans {
            matrices: bind_v2_matrices(self.matrices, base_span)?,
            d_exp_live: self.d_exp_live,
            w1_total_tiles: self.w1_total_tiles,
            w1_tiles_lo: self.w1_tiles_lo,
            w1_tiles_hi: self.w1_tiles_hi,
            w2_pairs_lo: self.w2_pairs_lo,
            w2_pairs_hi: self.w2_pairs_hi,
            w2_ovf_entries: self.w2_ovf_entries,
            has_ovf: self.has_ovf,
            w1_r1_scale: self.w1_r1_scale.bind(base_span)?,
            w2_r2_scale: self.w2_r2_scale.bind(base_span)?,
            w2_ovf_idx: self.w2_ovf_idx.bind(base_span)?,
            w2_ovf_meta: self.w2_ovf_meta.bind(base_span)?,
            w2_ovf_w: self.w2_ovf_w.bind(base_span)?,
            exp_meta: self.exp_meta.bind(base_span)?,
        };
        Ok((mw, v2))
    }
}

impl V2Fp8WeightsPlan {
    /// Plans exact HBM layout for a V2 Pass 4b FP8-143 living-row MoE block from `base` and `scan`.
    // TODO(proof #1217): every slice is pairwise disjoint, 128-byte aligned, every split
    // U8 code half is <= i32::MAX bytes, d_exp_live <= V2_MAX_RELU2_DIM, and `total_bytes` fits
    // all dense + V2 living + exact FP32 overflow pools.
    pub fn from_scan(base: &MoeWeightsPlan, scan: &MoeLiveScan) -> Result<Self, String> {
        if scan.block_idx != base.block_idx || scan.d_exp_orig != base.expert_hidden_dim {
            return Err("V2 scan does not match block or expert dimension".into());
        }

        let mut cur = LayoutCursor::new();
        let mut take = |bytes: u64| -> Result<SpanSlice, String> {
            let (offset, bytes) = cur.alloc(bytes)?;
            Ok(SpanSlice { offset, bytes })
        };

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

        let pool = V2PoolLayout::alloc_from_scan(
            &mut cur,
            base.num_experts,
            base.expert_hidden_dim,
            base.latent_dim,
            scan,
        )?;
        let V2Matrices::Packed {
            w1_codes_lo,
            w1_dshifts,
            w2_codes_lo,
            w2_dshifts,
            ..
        } = pool.matrices
        else {
            return Err("expected packed V2 matrix layout".into());
        };
        b.w1_codes = w1_codes_lo;
        b.w1_scales = w1_dshifts;
        b.w2_codes = w2_codes_lo;
        b.w2_scales = w2_dshifts;
        b.total_bytes = cur.total_bytes();

        let total_bytes = cur.total_bytes();
        let saved_bytes = base.total_bytes.saturating_sub(total_bytes);
        let mut plan_out = Self {
            matrices: pool.matrices,
            base: b,
            d_exp_live: pool.d_exp_live,
            w1_total_tiles: pool.w1_total_tiles,
            w1_tiles_lo: pool.w1_tiles_lo,
            w1_tiles_hi: pool.w1_tiles_hi,
            w2_pairs_lo: pool.w2_pairs_lo,
            w2_pairs_hi: pool.w2_pairs_hi,
            w2_ovf_entries: pool.w2_ovf_entries,
            has_ovf: pool.has_ovf,
            w1_r1_scale: pool.w1_r1_scale,
            w2_r2_scale: pool.w2_r2_scale,
            w2_ovf_idx: pool.w2_ovf_idx,
            w2_ovf_meta: pool.w2_ovf_meta,
            w2_ovf_w: pool.w2_ovf_w,
            exp_meta: pool.exp_meta,
            total_bytes,
            saved_bytes,
        };
        let scratch = super::v2_post_scan_host_scratch_bytes(&plan_out, scan, direct_load::packing::load_threads(), 0)?;
        plan_out.base.host_upload_scratch = plan_out.base.host_upload_scratch.max(scratch);
        Ok(plan_out)
    }

    /// Derive the alternative from a packed plan. The dense prefix ends at
    /// w1_codes. No packed pool or conversion workspace is allocated in HBM.
    // TODO(proof #1217): both Kn views fit signed I32 tensor indexing and all payloads are disjoint and aligned.
    pub fn expanded(&self) -> Result<Self, String> {
        if !matches!(self.matrices, V2Matrices::Packed { .. }) {
            return Err("expected packed V2 source layout".into());
        }
        let mut out = self.clone();
        let mut cur = LayoutCursor { used: self.base.w1_codes.offset };
        let mut take = |bytes| -> Result<SpanSlice, String> {
            let (offset, bytes) = cur.alloc(bytes)?;
            Ok(SpanSlice { offset, bytes })
        };
        let lines = u64::from(self.w1_total_tiles) * u64::from(self.base.latent_dim);
        if lines == 0 || lines > i32::MAX as u64 / 64 || self.base.latent_dim > u16::MAX as u32 {
            return Err("expanded V2 matrix exceeds TPC I32 view or packed dimension".into());
        }
        let w1 = take(lines * 256)?;
        let w2 = take(lines * 256)?;
        out.matrices = V2Matrices::Expanded { w1, w2 };
        out.w1_r1_scale = take(self.w1_r1_scale.bytes)?;
        out.w2_r2_scale = take(self.w2_r2_scale.bytes)?;
        out.w2_ovf_idx = take(self.w2_ovf_idx.bytes)?;
        out.w2_ovf_meta = take(self.w2_ovf_meta.bytes)?;
        out.w2_ovf_w = take(self.w2_ovf_w.bytes)?;
        out.exp_meta = take(self.exp_meta.bytes)?;
        out.base.w1_codes = w1;
        out.base.w2_codes = w2;
        out.base.w1_scales = out.w1_r1_scale;
        out.base.w2_scales = out.w2_r2_scale;
        out.total_bytes = cur.total_bytes();
        out.base.total_bytes = out.total_bytes;
        out.saved_bytes = self.total_bytes.saturating_add(self.saved_bytes).saturating_sub(out.total_bytes);
        // Bound concurrent source, packed, temporary row codes, expanded
        // matrices, staging and overflow vectors separately from device HBM.
        let matrix = u64::from(out.base.expert_hidden_dim) * u64::from(out.base.latent_dim);
        let staging = out.w2_ovf_w.bytes.checked_add(out.w2_ovf_meta.bytes)
            .and_then(|v| v.checked_add(out.w2_ovf_idx.bytes))
            .and_then(|v| v.checked_add(matrix.checked_mul(EXPANDED_BATCH as u64)?))
            .and_then(|v| v.checked_mul(8))
            .and_then(|v| v.checked_add(direct_load::UPLOAD_CHUNK as u64))
            .ok_or("expanded V2 host staging overflow")?;
        out.base.host_upload_scratch = out.base.host_upload_scratch.max(staging);
        Ok(out)
    }

    pub fn bind(&self, base_span: Span) -> Result<(MoeWeightSpans, V2Fp8WeightSpans), String> {
        let mw = self.base.bind(base_span)?;
        let matrices = bind_v2_matrices(self.matrices, base_span)?;
        let v2 = V2Fp8WeightSpans {
            matrices,
            d_exp_live: self.d_exp_live,
            w1_total_tiles: self.w1_total_tiles,
            w1_tiles_lo: self.w1_tiles_lo,
            w1_tiles_hi: self.w1_tiles_hi,
            w2_pairs_lo: self.w2_pairs_lo,
            w2_pairs_hi: self.w2_pairs_hi,
            w2_ovf_entries: self.w2_ovf_entries,
            has_ovf: self.has_ovf,
            w1_r1_scale: self.w1_r1_scale.bind(base_span)?,
            w2_r2_scale: self.w2_r2_scale.bind(base_span)?,
            w2_ovf_idx: self.w2_ovf_idx.bind(base_span)?,
            w2_ovf_meta: self.w2_ovf_meta.bind(base_span)?,
            w2_ovf_w: self.w2_ovf_w.bind(base_span)?,
            exp_meta: self.exp_meta.bind(base_span)?,
        };
        Ok((mw, v2))
    }
}
