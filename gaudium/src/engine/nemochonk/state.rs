//! Unified mutable sequence state, HBM layout, memory accounting, and prefix save/restore
//! for NemoChonk (Mistral 5) across Gated DeltaProduct (`M`) and Sparse MQA (`*`) blocks.
//!
//! # Layout Principles
//!
//! - **Derived entirely from [`NemoChonkSpec`]:** no hardcoded Nano or Flash counts, head counts,
//!   or block indices. Works identically for single-card Nano and multi-card pipeline-parallel
//!   Flash via `block_range` slicing.
//! - **128-byte HBM alignment (`CACHE_LINE`):** every tensor span starts on a 128-byte boundary
//!   and matches the exact dimensions lowered by `recurrent` (`gdp_*`) and `sparse` (`dsa_*`).
//! - **Prefix reuse contract (shared with `direct_prefix`):**
//!   - **Overwrite-in-place live state** (GDP recurrent `S` + causal `conv_ring` across every `M`
//!     block) is captured/restored at **16-token chunk boundaries (`prefix_len % 16 == 0`)** so
//!     `gdp_grid` intra-chunk buffers (`kp`, `p`, `valid == 0`) are never needed in a snapshot and
//!     resumption is bit-identical across tile sizes and draft widths.
//!   - **Append-only rows** (Sparse MQA `K`, `V`, optional `KV_scale`, and `Full` indexer `idx_K`
//!     + optional `idx_K_scale`) remain in place on-card for hot prefix slots, and copy only the
//!     live `[0, prefix_len)` rows when parking/unparking to host RAM or disk.
//!   - `Shared` Sparse MQA blocks allocate **zero** indexer cache bytes.

use crate::engine::{
    direct_graph::Result,
    nemochonk::{
        recurrent::{GdpGeometry, GdpLayerStateBytes, GDP_CHUNK_TOKENS},
        sparse::{DsaLayerCache, DSA_HEAD_DIM, DSA_IDX_HEAD_DIM, DSA_MAX_CONTEXT},
        spec::{
            DsaSharing, IndexerCacheFormat, KvCacheFormat, MixerSpec, NemoChonkSpec, TensorDtype,
        },
    },
};
use g2cf_exec::arena::{Span, CACHE_LINE};
use std::ops::Range;

/// Magic header for portable host/disk NemoChonk sequence prefix snapshots (`GNCS0001`).
pub const PREFIX_SNAPSHOT_MAGIC: [u8; 8] = *b"GNCS0001";
/// Prefix save/restore alignment quantum when GDP blocks are present (`16` tokens = 1 GDP chunk).
pub const PREFIX_TOKEN_QUANTUM: u32 = GDP_CHUNK_TOKENS;

/// Configuration for planning and binding NemoChonk sequence state on one card (or full model).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateLayoutConfig {
    /// Maximum context positions cached per lane (aligned up to 128 in device allocation, `<= 1,048,576`).
    pub context_len: u32,
    /// Number of concurrent serving lanes (`>= 1`).
    pub lanes: u32,
    /// Extra rollback slots for speculative decode (`0` for K=0, `1` for 2-slot drafted rollback).
    pub rollback_slots: u32,
    /// Storage format of Sparse MQA KV caches (`Bf16` default, or `Fp8Group128F32Scale` opt-in).
    pub kv_format: KvCacheFormat,
    /// Storage format of `Full` lightning-indexer key caches (`Fp8Group128` published, or `Bf16`).
    pub indexer_format: IndexerCacheFormat,
    /// Storage format of MTP drafter KV caches (`Bf16` default, or `Fp8Group128F32Scale` opt-in).
    pub mtp_kv_format: KvCacheFormat,
    /// Storage format of MTP drafter indexer key caches (`Fp8Group128` published, or `Bf16`).
    pub mtp_indexer_format: IndexerCacheFormat,
    /// Include MTP drafter Sparse MQA layers in this card's allocation (last PP stage or 1-card).
    pub include_mtp: bool,
    /// Subset of trunk blocks hosted on this card (`0..spec.num_blocks` for 1-card or total model).
    pub block_range: Range<usize>,
}

impl StateLayoutConfig {
    /// Default full-model state config: BF16 attention K/V + FP8 search (indexer) keys when
    /// enabled in `params.json` (both remain selectable).
    pub fn from_spec(spec: &NemoChonkSpec, context_len: u32, lanes: u32, drafted: bool) -> Self {
        let defaults = spec.default_state_opts(u64::from(context_len), u64::from(lanes));
        Self {
            context_len,
            lanes,
            rollback_slots: u32::from(drafted),
            kv_format: defaults.kv_format,
            indexer_format: defaults.indexer_format,
            mtp_kv_format: defaults.mtp_kv_format,
            mtp_indexer_format: defaults.mtp_indexer_format,
            include_mtp: spec.mtp.is_some(),
            block_range: 0..spec.blocks.len(),
        }
    }

    /// Applies explicit attention K/V and/or indexer format overrides uniformly to both trunk
    /// Sparse MQA blocks and built-in MTP layers (`None` preserves the existing format).
    // TODO(proof #1217): prove StateLayoutConfig::with_cache_formats mirrors
    // StatePlanOpts::with_cache_formats for both trunk and MTP cache layouts.
    pub const fn with_cache_formats(
        mut self,
        kv_format: Option<KvCacheFormat>,
        indexer_format: Option<IndexerCacheFormat>,
    ) -> Self {
        if let Some(kv) = kv_format {
            self.kv_format = kv;
            self.mtp_kv_format = kv;
        }
        if let Some(idx) = indexer_format {
            self.indexer_format = idx;
            self.mtp_indexer_format = idx;
        }
        self
    }

    /// Validated device cache capacity (multiple of 128, `<= max_position_embeddings`).
    pub fn capacity_len(&self, spec: &NemoChonkSpec) -> Result<u32> {
        let max_ctx = u32::try_from(spec.max_position_embeddings)
            .map_err(|_| "max_position_embeddings overflows u32")?
            .min(DSA_MAX_CONTEXT);
        if self.lanes == 0 {
            return Err("state layout requires lanes >= 1".into());
        }
        if self.context_len == 0 || self.context_len > max_ctx {
            return Err(format!(
                "requested context_len {} outside 1..={max_ctx}",
                self.context_len
            )
            .into());
        }
        if self.rollback_slots > 1 {
            return Err(format!(
                "Direct GDP supports rollback_slots in 0..=1 (1 or 2 slots), got {}",
                self.rollback_slots
            )
            .into());
        }
        if matches!(self.kv_format, KvCacheFormat::Fp8Group128Ue8m0)
            || matches!(self.mtp_kv_format, KvCacheFormat::Fp8Group128Ue8m0)
        {
            return Err(
                "Direct Sparse MQA supports Fp8Group128F32Scale (published) or Bf16 KV cache"
                    .into(),
            );
        }
        if self.block_range.start > self.block_range.end || self.block_range.end > spec.blocks.len()
        {
            return Err(format!(
                "block_range {:?} out of range 0..{}",
                self.block_range,
                spec.blocks.len()
            )
            .into());
        }
        let cap = self
            .context_len
            .checked_next_multiple_of(128)
            .ok_or("capacity_len overflow")?;
        if cap > DSA_MAX_CONTEXT {
            return Err(format!("aligned capacity_len {cap} exceeds {DSA_MAX_CONTEXT}").into());
        }
        Ok(cap)
    }
}

/// Byte offsets (relative to one lane's base) for one GDP block's device state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdpBlockOffsets {
    pub block_idx: usize,
    /// `[slots]` recurrent state matrices: F32 `{64, 128 * H * slots}`.
    pub state_off: u64,
    pub state_slot_bytes: u64,
    pub state_total_bytes: u64,
    /// `[slots]` causal conv1d rings: F32 `{conv_channels, 3 * slots}`.
    pub conv_off: u64,
    pub conv_slot_bytes: u64,
    pub conv_total_bytes: u64,
    /// Optional `gdp_grid` chunk-in-progress `kp` buffer: F32 `{64, 224 * H * slots}`.
    pub kp_off: Option<u64>,
    pub kp_total_bytes: u64,
    /// Optional `gdp_grid` chunk-in-progress `p` buffer: F32 `{64, 64 * H * slots}`.
    pub p_off: Option<u64>,
    pub p_total_bytes: u64,
    pub slots: u32,
}

/// Byte offsets (relative to one lane's base) for one Sparse MQA block (or MTP layer).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseBlockOffsets {
    pub block_idx: usize,
    pub is_mtp: bool,
    pub sharing: DsaSharing,
    pub indexer_source_block: usize,
    /// Attention K cache: FP8 `{256, cap}` or BF16 `{256, cap}`.
    pub k_off: u64,
    pub k_row_bytes: u64,
    pub k_bytes: u64,
    /// Attention V cache: FP8 `{256, cap}` or BF16 `{256, cap}`.
    pub v_off: u64,
    pub v_row_bytes: u64,
    pub v_bytes: u64,
    /// Optional FP8 KV per-128 F32 scales `{4, cap}` (`16 B/tok`).
    pub kv_scale_off: Option<u64>,
    pub kv_scale_row_bytes: u64,
    pub kv_scale_bytes: u64,
    /// Optional `Full` indexer K cache: FP8 `{128, cap}` or BF16 `{128, cap}`.
    pub idx_k_off: Option<u64>,
    pub idx_k_row_bytes: u64,
    pub idx_k_bytes: u64,
    /// Optional `Full` FP8 indexer K scales `{cap}` (`4 B/tok`).
    pub idx_k_scale_off: Option<u64>,
    pub idx_k_scale_row_bytes: u64,
    pub idx_k_scale_bytes: u64,
}

/// Complete per-lane device state layout plan for NemoChonk.
#[derive(Debug, Clone, PartialEq)]
pub struct LaneStatePlan {
    pub dim: u32,
    pub num_blocks_total: usize,
    pub block_range: Range<usize>,
    pub context_len: u32,
    pub capacity_len: u32,
    pub lanes: u32,
    pub slots: u32,
    pub kv_format: KvCacheFormat,
    pub indexer_format: IndexerCacheFormat,
    pub mtp_kv_format: KvCacheFormat,
    pub mtp_indexer_format: IndexerCacheFormat,
    pub gdp_geom: GdpGeometry,
    pub gdp_blocks: Vec<GdpBlockOffsets>,
    pub sparse_blocks: Vec<SparseBlockOffsets>,
    pub mtp_blocks: Vec<SparseBlockOffsets>,
    /// Total 128-byte-aligned HBM bytes for ONE lane.
    pub lane_stride_bytes: u64,
    /// Total HBM bytes across all `lanes`.
    pub total_lanes_bytes: u64,
    /// Bytes of overwrite-in-place live state saved in ONE hot on-card prefix slot (GDP `S` + `conv`).
    pub prefix_live_slot_bytes: u64,
    /// Summary breakdown for reporting & capacity admission.
    pub summary: StateMemorySummary,
}

/// Memory accounting breakdown (exact bytes) for admission, reporting, and capacity planning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateMemorySummary {
    pub context_len: u32,
    pub capacity_len: u32,
    pub lanes: u32,
    pub gdp_blocks: usize,
    pub sparse_full_blocks: usize,
    pub sparse_shared_blocks: usize,
    pub mtp_layers: usize,
    /// Live GDP `S` + `conv_ring` (1 slot, saved per prefix checkpoint), per lane.
    pub gdp_live_bytes_per_lane: u64,
    /// Extra GDP rollback + chunk-grid (`kp`/`p`) bytes per lane.
    pub gdp_rollback_and_grid_bytes_per_lane: u64,
    /// Sparse MQA KV cache bytes per token across all hosted trunk `*` blocks.
    pub trunk_kv_bytes_per_token: u64,
    /// Indexer key+scale cache bytes per token across all hosted trunk `Full` `*` blocks.
    pub trunk_indexer_bytes_per_token: u64,
    /// Trunk KV cache bytes per lane (at `capacity_len`).
    pub trunk_kv_bytes_per_lane: u64,
    /// Trunk indexer cache bytes per lane (at `capacity_len`).
    pub trunk_indexer_bytes_per_lane: u64,
    /// MTP KV + indexer cache bytes per lane (at `capacity_len`).
    pub mtp_bytes_per_lane: u64,
    /// Total 128B-aligned HBM bytes for 1 lane (including GDP, KV, indexer, optional MTP).
    pub total_bytes_per_lane: u64,
    /// Total 128B-aligned HBM bytes for all `lanes`.
    pub total_bytes_all_lanes: u64,
}

#[inline]
fn align128(n: u64) -> Result<u64> {
    n.checked_next_multiple_of(CACHE_LINE)
        .ok_or_else(|| format!("128B alignment overflow for {n}").into())
}

#[inline]
fn alloc(cursor: &mut u64, bytes: u64) -> Result<u64> {
    let off = align128(*cursor)?;
    *cursor = off
        .checked_add(bytes)
        .ok_or("lane state byte offset overflow")?;
    Ok(off)
}

impl LaneStatePlan {
    /// Plans the exact 128-byte-aligned per-lane device state layout from [`NemoChonkSpec`].
    // TODO(proof #1217): prove every planned block offset range lies strictly inside
    // [0, lane_stride_bytes), is 128-byte aligned, and pairwise disjoint across all blocks and lanes.
    pub fn plan(spec: &NemoChonkSpec, cfg: &StateLayoutConfig) -> Result<Self> {
        let default_conv_side = if cfg.rollback_slots > 0 { 1 } else { 0 };
        Self::plan_with_conv_side(spec, cfg, default_conv_side)
    }

    /// Plans the exact 128-byte-aligned per-lane device state layout with explicit two-sided
    /// `gdp_preps` conv rollback capacity `conv_side_rows` (`2 * conv_side_rows` conv slots when
    /// `cfg.rollback_slots > 0`, `0` -> single conv slot for K=0).
    // TODO(proof #1217): prove `conv_total_bytes == conv_slot_bytes * max(1, 2 * max_draft_rows)`
    // and every planned offset stays 128-byte aligned and pairwise disjoint.
    pub fn plan_with_conv_side(
        spec: &NemoChonkSpec,
        cfg: &StateLayoutConfig,
        conv_side_rows: u32,
    ) -> Result<Self> {
        let cap = cfg.capacity_len(spec)?;
        let gdp_geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps)?;
        let slots = 1 + cfg.rollback_slots;
        let max_draft_rows = if cfg.rollback_slots > 0 {
            conv_side_rows.max(1)
        } else {
            0
        };
        let has_grid_buffers = true; // gdp_grid always owns kp/p for single-row + drafted decode!
        let gdp_bytes = GdpLayerStateBytes::compute(gdp_geom.heads, slots, max_draft_rows);

        let kv_el = match cfg.kv_format {
            KvCacheFormat::Fp8Group128F32Scale => 1u64,
            KvCacheFormat::Bf16 => 2u64,
            KvCacheFormat::Fp8Group128Ue8m0 => unreachable!("rejected in capacity_len"),
        };
        let fp8_kv = matches!(cfg.kv_format, KvCacheFormat::Fp8Group128F32Scale);
        let idx_el = match cfg.indexer_format {
            IndexerCacheFormat::Fp8Group128 => 1u64,
            IndexerCacheFormat::Bf16 => 2u64,
        };
        let fp8_idx = matches!(cfg.indexer_format, IndexerCacheFormat::Fp8Group128);

        let mut cursor = 0u64;
        let mut gdp_blocks = Vec::new();
        let mut sparse_blocks = Vec::new();
        let mut mtp_blocks = Vec::new();

        let mut gdp_live = 0u64;
        let mut gdp_extra = 0u64;
        let mut trunk_kv_tok = 0u64;
        let mut trunk_idx_tok = 0u64;
        let mut trunk_kv_lane = 0u64;
        let mut trunk_idx_lane = 0u64;
        let mut sparse_full = 0usize;
        let mut sparse_shared = 0usize;

        for block in &spec.blocks[cfg.block_range.clone()] {
            match &block.mixer {
                MixerSpec::Gdp(_) => {
                    let s_slot = gdp_bytes.recurrent_bytes / u64::from(slots);
                    let c_slot = gdp_bytes.conv_bytes / u64::from(if max_draft_rows == 0 { 1 } else { 2 * max_draft_rows });
                    let state_off = alloc(&mut cursor, gdp_bytes.recurrent_bytes)?;
                    let conv_off = alloc(&mut cursor, gdp_bytes.conv_bytes)?;
                    let (kp_off, kp_bytes, p_off, p_bytes) = if has_grid_buffers {
                        let kp_o = alloc(&mut cursor, gdp_bytes.pending_k_bytes)?;
                        let p_o = alloc(&mut cursor, gdp_bytes.pending_d_bytes)?;
                        (
                            Some(kp_o),
                            gdp_bytes.pending_k_bytes,
                            Some(p_o),
                            gdp_bytes.pending_d_bytes,
                        )
                    } else {
                        (None, 0, None, 0)
                    };
                    gdp_live = gdp_live
                        .checked_add(s_slot + c_slot)
                        .ok_or("gdp_live overflow")?;
                    gdp_extra = gdp_extra
                        .checked_add(
                            (gdp_bytes.recurrent_bytes - s_slot)
                                + (gdp_bytes.conv_bytes - c_slot)
                                + kp_bytes
                                + p_bytes,
                        )
                        .ok_or("gdp_extra overflow")?;
                    gdp_blocks.push(GdpBlockOffsets {
                        block_idx: block.block_idx,
                        state_off,
                        state_slot_bytes: s_slot,
                        state_total_bytes: gdp_bytes.recurrent_bytes,
                        conv_off,
                        conv_slot_bytes: c_slot,
                        conv_total_bytes: gdp_bytes.conv_bytes,
                        kp_off,
                        kp_total_bytes: kp_bytes,
                        p_off,
                        p_total_bytes: p_bytes,
                        slots,
                    });
                }
                MixerSpec::SparseMqa(mqa) => {
                    let k_row = u64::from(DSA_HEAD_DIM) * kv_el;
                    let k_bytes = k_row * u64::from(cap);
                    let k_off = alloc(&mut cursor, k_bytes)?;
                    let v_off = alloc(&mut cursor, k_bytes)?;
                    let (kv_scale_off, kv_scale_row, kv_scale_bytes) = if fp8_kv {
                        let r = 16u64;
                        let b = r * u64::from(cap);
                        (Some(alloc(&mut cursor, b)?), r, b)
                    } else {
                        (None, 0, 0)
                    };
                    let has_idx = mqa.indexer.is_some();
                    if has_idx {
                        sparse_full += 1;
                    } else {
                        sparse_shared += 1;
                    }
                    let (idx_k_off, idx_k_row, idx_k_bytes, idx_ks_off, idx_ks_row, idx_ks_bytes) =
                        if has_idx {
                            let ir = u64::from(DSA_IDX_HEAD_DIM) * idx_el;
                            let ib = ir * u64::from(cap);
                            let io = alloc(&mut cursor, ib)?;
                            if fp8_idx {
                                let sr = 4u64;
                                let sb = sr * u64::from(cap);
                                (Some(io), ir, ib, Some(alloc(&mut cursor, sb)?), sr, sb)
                            } else {
                                (Some(io), ir, ib, None, 0, 0)
                            }
                        } else {
                            (None, 0, 0, None, 0, 0)
                        };
                    trunk_kv_tok += 2 * k_row + kv_scale_row;
                    trunk_idx_tok += idx_k_row + idx_ks_row;
                    trunk_kv_lane += 2 * k_bytes + kv_scale_bytes;
                    trunk_idx_lane += idx_k_bytes + idx_ks_bytes;
                    sparse_blocks.push(SparseBlockOffsets {
                        block_idx: block.block_idx,
                        is_mtp: false,
                        sharing: mqa.sharing,
                        indexer_source_block: mqa.indexer_source_block,
                        k_off,
                        k_row_bytes: k_row,
                        k_bytes,
                        v_off,
                        v_row_bytes: k_row,
                        v_bytes: k_bytes,
                        kv_scale_off,
                        kv_scale_row_bytes: kv_scale_row,
                        kv_scale_bytes,
                        idx_k_off,
                        idx_k_row_bytes: idx_k_row,
                        idx_k_bytes,
                        idx_k_scale_off: idx_ks_off,
                        idx_k_scale_row_bytes: idx_ks_row,
                        idx_k_scale_bytes: idx_ks_bytes,
                    });
                }
            }
        }

        let mut mtp_lane = 0u64;
        if cfg.include_mtp {
            if let Some(mtp) = &spec.mtp {
                // TODO(proof #1217): prove MTP cache offsets and row strides match
                // StatePlanOpts::mtp_kv_format and StatePlanOpts::mtp_indexer_format byte-for-byte
                // so PlacementPlan, StageArenaPlan, LaneStatePlan, and DsaGeometry never diverge.
                let mtp_fp8_kv = matches!(cfg.mtp_kv_format, KvCacheFormat::Fp8Group128F32Scale);
                let mtp_kv_el = if mtp_fp8_kv { 1u64 } else { 2u64 };
                let mtp_fp8_idx = matches!(cfg.mtp_indexer_format, IndexerCacheFormat::Fp8Group128);
                let mtp_idx_el = if mtp_fp8_idx { 1u64 } else { 2u64 };
                for idx in 0..(mtp.n_layers as usize) {
                    let k_row = u64::from(DSA_HEAD_DIM) * mtp_kv_el;
                    let k_bytes = k_row * u64::from(cap);
                    let k_off = alloc(&mut cursor, k_bytes)?;
                    let v_off = alloc(&mut cursor, k_bytes)?;
                    let (kv_scale_off, kv_scale_row, kv_scale_bytes) = if mtp_fp8_kv {
                        let r = 16u64;
                        let b = r * u64::from(cap);
                        (Some(alloc(&mut cursor, b)?), r, b)
                    } else {
                        (None, 0, 0)
                    };
                    let sharing = mtp
                        .dsa
                        .sharing
                        .as_ref()
                        .and_then(|v| v.get(idx).copied())
                        .unwrap_or(DsaSharing::Full);
                    let has_idx = matches!(sharing, DsaSharing::Full);
                    let (idx_k_off, idx_k_row, idx_k_bytes, idx_ks_off, idx_ks_row, idx_ks_bytes) =
                        if has_idx {
                            let ir = u64::from(DSA_IDX_HEAD_DIM) * mtp_idx_el;
                            let ib = ir * u64::from(cap);
                            let io = alloc(&mut cursor, ib)?;
                            if mtp_fp8_idx {
                                let sr = 4u64;
                                let sb = sr * u64::from(cap);
                                (Some(io), ir, ib, Some(alloc(&mut cursor, sb)?), sr, sb)
                            } else {
                                (Some(io), ir, ib, None, 0, 0)
                            }
                        } else {
                            (None, 0, 0, None, 0, 0)
                        };
                    mtp_lane += 2 * k_bytes + kv_scale_bytes + idx_k_bytes + idx_ks_bytes;
                    mtp_blocks.push(SparseBlockOffsets {
                        block_idx: idx,
                        is_mtp: true,
                        sharing,
                        indexer_source_block: 0,
                        k_off,
                        k_row_bytes: k_row,
                        k_bytes,
                        v_off,
                        v_row_bytes: k_row,
                        v_bytes: k_bytes,
                        kv_scale_off,
                        kv_scale_row_bytes: kv_scale_row,
                        kv_scale_bytes,
                        idx_k_off,
                        idx_k_row_bytes: idx_k_row,
                        idx_k_bytes,
                        idx_k_scale_off: idx_ks_off,
                        idx_k_scale_row_bytes: idx_ks_row,
                        idx_k_scale_bytes: idx_ks_bytes,
                    });
                }
            }
        }

        let lane_stride_bytes = align128(cursor)?;
        let total_lanes_bytes = lane_stride_bytes
            .checked_mul(u64::from(cfg.lanes))
            .ok_or("total_lanes_bytes overflow")?;
        let mut prefix_live_slot_bytes = 0u64;
        for g in &gdp_blocks {
            prefix_live_slot_bytes = align128(prefix_live_slot_bytes + g.state_slot_bytes)?;
            prefix_live_slot_bytes = align128(prefix_live_slot_bytes + g.conv_slot_bytes)?;
        }

        let summary = StateMemorySummary {
            context_len: cfg.context_len,
            capacity_len: cap,
            lanes: cfg.lanes,
            gdp_blocks: gdp_blocks.len(),
            sparse_full_blocks: sparse_full,
            sparse_shared_blocks: sparse_shared,
            mtp_layers: mtp_blocks.len(),
            gdp_live_bytes_per_lane: gdp_live,
            gdp_rollback_and_grid_bytes_per_lane: gdp_extra,
            trunk_kv_bytes_per_token: trunk_kv_tok,
            trunk_indexer_bytes_per_token: trunk_idx_tok,
            trunk_kv_bytes_per_lane: trunk_kv_lane,
            trunk_indexer_bytes_per_lane: trunk_idx_lane,
            mtp_bytes_per_lane: mtp_lane,
            total_bytes_per_lane: lane_stride_bytes,
            total_bytes_all_lanes: total_lanes_bytes,
        };

        Ok(Self {
            dim: u32::try_from(spec.dim).map_err(|_| "dim overflows u32")?,
            num_blocks_total: spec.blocks.len(),
            block_range: cfg.block_range.clone(),
            context_len: cfg.context_len,
            capacity_len: cap,
            lanes: cfg.lanes,
            slots,
            kv_format: cfg.kv_format,
            indexer_format: cfg.indexer_format,
            mtp_kv_format: cfg.mtp_kv_format,
            mtp_indexer_format: cfg.mtp_indexer_format,
            gdp_geom,
            gdp_blocks,
            sparse_blocks,
            mtp_blocks,
            lane_stride_bytes,
            total_lanes_bytes,
            prefix_live_slot_bytes,
            summary,
        })
    }

    /// Returns the `[start, len)` subspan of lane `lane_idx` inside a backing multi-lane buffer.
    pub fn lane_span(&self, backing: Span, lane_idx: u32) -> Result<Span> {
        if lane_idx >= self.lanes {
            return Err(format!("lane_idx {lane_idx} >= lanes {}", self.lanes).into());
        }
        let off = u64::from(lane_idx)
            .checked_mul(self.lane_stride_bytes)
            .ok_or("lane offset overflow")?;
        Ok(backing.subspan(off, self.lane_stride_bytes)?)
    }

    /// Binds one lane's backing span into concrete device `Span`s for every GDP and Sparse block.
    pub fn bind_lane(&self, lane_span: Span) -> Result<BoundLaneState> {
        if lane_span.bytes() < self.lane_stride_bytes {
            return Err(format!(
                "lane_span {} B < required {} B",
                lane_span.bytes(),
                self.lane_stride_bytes
            )
            .into());
        }
        let mut gdp = Vec::with_capacity(self.gdp_blocks.len());
        for g in &self.gdp_blocks {
            gdp.push(BoundGdpBlock {
                block_idx: g.block_idx,
                state: lane_span.subspan(g.state_off, g.state_total_bytes)?,
                state_slot_bytes: g.state_slot_bytes,
                conv: lane_span.subspan(g.conv_off, g.conv_total_bytes)?,
                conv_slot_bytes: g.conv_slot_bytes,
                kp: match g.kp_off {
                    Some(off) => Some(lane_span.subspan(off, g.kp_total_bytes)?),
                    None => None,
                },
                p: match g.p_off {
                    Some(off) => Some(lane_span.subspan(off, g.p_total_bytes)?),
                    None => None,
                },
                slots: g.slots,
            });
        }
        let bind_sparse = |s: &SparseBlockOffsets| -> Result<BoundSparseBlock> {
            let k_cache = lane_span.subspan(s.k_off, s.k_bytes)?;
            let v_cache = lane_span.subspan(s.v_off, s.v_bytes)?;
            let kv_scale = match s.kv_scale_off {
                Some(off) => Some(lane_span.subspan(off, s.kv_scale_bytes)?),
                None => None,
            };
            let idx_k_cache = match s.idx_k_off {
                Some(off) => Some(lane_span.subspan(off, s.idx_k_bytes)?),
                None => None,
            };
            let idx_k_scale = match s.idx_k_scale_off {
                Some(off) => Some(lane_span.subspan(off, s.idx_k_scale_bytes)?),
                None => None,
            };
            Ok(BoundSparseBlock {
                block_idx: s.block_idx,
                is_mtp: s.is_mtp,
                sharing: s.sharing,
                indexer_source_block: s.indexer_source_block,
                offsets: *s,
                cache: DsaLayerCache {
                    k_cache,
                    v_cache,
                    kv_scale,
                    idx_k_cache,
                    idx_k_scale,
                    max_len: self.capacity_len,
                },
            })
        };
        let sparse = self
            .sparse_blocks
            .iter()
            .map(bind_sparse)
            .collect::<Result<Vec<_>>>()?;
        let mtp = self
            .mtp_blocks
            .iter()
            .map(bind_sparse)
            .collect::<Result<Vec<_>>>()?;
        Ok(BoundLaneState {
            lane_span,
            gdp,
            sparse,
            mtp,
        })
    }

    /// Bytes required to park a full lane prefix of length `prefix_len` (GDP live state +
    /// `[0, prefix_len)` append-only KV & indexer rows across all hosted blocks).
    pub fn parked_prefix_bytes(&self, prefix_len: u32) -> Result<u64> {
        self.validate_prefix_len(prefix_len)?;
        let n = u64::from(prefix_len);
        let mut total = self.summary.gdp_live_bytes_per_lane;
        for s in self.sparse_blocks.iter().chain(&self.mtp_blocks) {
            total = total
                .checked_add(
                    n * (s.k_row_bytes
                        + s.v_row_bytes
                        + s.kv_scale_row_bytes
                        + s.idx_k_row_bytes
                        + s.idx_k_scale_row_bytes),
                )
                .ok_or("parked_prefix_bytes overflow")?;
        }
        Ok(total)
    }

    /// Validates that `prefix_len` is a legal prefix save/restore boundary:
    /// `<= context_len`, and a multiple of [`PREFIX_TOKEN_QUANTUM`] (`16`) whenever GDP blocks
    /// are hosted (ensuring `gdp_grid` intra-chunk state `valid == 0`).
    pub fn validate_prefix_len(&self, prefix_len: u32) -> Result<()> {
        if prefix_len > self.context_len {
            return Err(format!(
                "prefix_len {prefix_len} exceeds configured context_len {}",
                self.context_len
            )
            .into());
        }
        if !self.gdp_blocks.is_empty() && !prefix_len.is_multiple_of(PREFIX_TOKEN_QUANTUM) {
            return Err(format!(
                "prefix_len {prefix_len} must be a multiple of {PREFIX_TOKEN_QUANTUM} (GDP chunk boundary)"
            )
            .into());
        }
        Ok(())
    }
}

/// Concrete device spans for one GDP block inside a bound lane.
#[derive(Debug, Clone, Copy)]
pub struct BoundGdpBlock {
    pub block_idx: usize,
    pub state: Span,
    pub state_slot_bytes: u64,
    pub conv: Span,
    pub conv_slot_bytes: u64,
    pub kp: Option<Span>,
    pub p: Option<Span>,
    pub slots: u32,
}

/// Mutable rows that the first step after a checkpoint may read.
pub(super) struct GdpCheckpointSpans {
    pub state: Span,
    pub conv: Span,
    pub kp: Option<Span>,
    pub p: Option<Span>,
}

impl BoundGdpBlock {
    /// A completed chunk advances the matrix slot. Inside the chunk the grid
    /// kernel also resumes its pending columns from that same slot. After a
    /// rollback the convolution ring follows its own recorded cursor.
    pub(super) fn checkpoint(&self, pos: u64, conv_slot: u32) -> Result<GdpCheckpointSpans> {
        let slots = u64::from(self.slots);
        let (slot, rows) = crate::decisions::kv_chunk_slot(pos, slots, u64::from(GDP_CHUNK_TOKENS))
            .ok_or("unsupported GDP checkpoint slot count")?;
        if self.state_slot_bytes == 0
            || self.state_slot_bytes.checked_mul(slots) != Some(self.state.bytes())
            || self.conv_slot_bytes == 0 || !self.conv.bytes().is_multiple_of(self.conv_slot_bytes)
            || self.kp.is_some() != self.p.is_some()
        {
            return Err("inconsistent GDP checkpoint layout".into());
        }
        let pending = |grid: Option<Span>| -> Result<Option<Span>> {
            let Some(span) = grid else { return Ok(None) };
            if rows == 0 {
                return Ok(None);
            }
            let (offset, bytes) = crate::decisions::kv_slot_span(slot, slots, span.bytes())
                .ok_or("invalid GDP pending grid extent")?;
            Ok(Some(span.subspan(offset, bytes)?))
        };
        Ok(GdpCheckpointSpans {
            state: self.state_slot(slot as u32)?,
            conv: self.conv_slot(conv_slot)?,
            kp: pending(self.kp)?,
            p: pending(self.p)?,
        })
    }


    /// Active recurrent matrix `S` span for slot `slot` (`0` or `1`).
    pub fn state_slot(&self, slot: u32) -> Result<Span> {
        if slot >= self.slots {
            return Err(format!("GDP state slot {slot} >= {}", self.slots).into());
        }
        Ok(self
            .state
            .subspan(u64::from(slot) * self.state_slot_bytes, self.state_slot_bytes)?)
    }

    /// Total causal convolution ring slots (`1` for single-slot, or `2 * conv_side()` for two-sided
    /// rollback rings used by `gdp_preps`).
    pub fn conv_total_slots(&self) -> u32 {
        (self.conv.bytes() / self.conv_slot_bytes.max(1)) as u32
    }

    /// Half-ring rollback capacity `R` for `gdp_preps` (`2 * R` conv slots total; `0` if single-slot).
    pub fn conv_side(&self) -> u32 {
        let total = self.conv_total_slots();
        if total >= 2 { total / 2 } else { 0 }
    }

    /// Active causal convolution ring span for slot index `slot` (`0..conv_total_slots()`).
    pub fn conv_slot(&self, slot: u32) -> Result<Span> {
        let total = self.conv_total_slots();
        if slot >= total {
            return Err(format!("GDP conv slot {slot} >= {total}").into());
        }
        Ok(self
            .conv
            .subspan(u64::from(slot) * self.conv_slot_bytes, self.conv_slot_bytes)?)
    }
}

/// Concrete device spans for one Sparse MQA block (or MTP layer) inside a bound lane.
#[derive(Debug, Clone, Copy)]
pub struct BoundSparseBlock {
    pub block_idx: usize,
    pub is_mtp: bool,
    pub sharing: DsaSharing,
    pub indexer_source_block: usize,
    pub offsets: SparseBlockOffsets,
    pub cache: DsaLayerCache,
}

/// Concrete bound device spans for one serving lane.
#[derive(Debug, Clone)]
pub struct BoundLaneState {
    pub lane_span: Span,
    pub gdp: Vec<BoundGdpBlock>,
    pub sparse: Vec<BoundSparseBlock>,
    pub mtp: Vec<BoundSparseBlock>,
}

impl BoundLaneState {
    /// Returns the overwrite-in-place live spans (active GDP `S` and `conv_ring` per `M` block)
    /// in canonical order for `direct_prefix::Compact` / `Linear` on-card prefix slot save/restore.
    // TODO(proof #1217): prove every returned span lies inside lane_span, is pairwise
    // disjoint, and together captures 100% of mutable state overwritten by later tokens at a
    // 16-token boundary.
    pub fn live_prefix_spans(&self, active_rec_slot: u32, active_conv_side: u32) -> Result<Vec<Span>> {
        let mut spans = Vec::with_capacity(self.gdp.len() * 2);
        for g in &self.gdp {
            spans.push(g.state_slot(active_rec_slot)?);
            spans.push(g.conv_slot(active_conv_side)?);
        }
        Ok(spans)
    }

    /// Returns the exact `[0, prefix_len)` append-only spans (KV + KV scales + `Full` indexer
    /// keys + indexer scales) for host-RAM or disk parking/unparking of a lane.
    ///
    /// Note: byte lengths are `prefix_len * row_bytes` (aligned to 128B when `prefix_len % 32 == 0`,
    /// or 4B-aligned for every `prefix_len % 16 == 0` since `idx_k_scale_row_bytes == 4`).
    pub fn append_only_prefix_spans(&self, prefix_len: u32) -> Result<Vec<(usize, bool, Span)>> {
        self.append_only_range_spans(0, prefix_len)
    }

    /// Returns the exact `[start, start + count)` append-only spans (KV + KV scales + `Full`
    /// indexer keys + indexer scales) for one tile or step slice behind a resident prefix.
    pub fn append_only_range_spans(
        &self,
        start: u32,
        count: u32,
    ) -> Result<Vec<(usize, bool, Span)>> {
        let mut out = Vec::new();
        if count == 0 {
            return Ok(out);
        }
        let slice = |buf: Span, row_bytes: u64| -> Result<Span> {
            let (off, len) =
                crate::decisions::kv_rows_span(start.into(), count.into(), row_bytes, buf.bytes())?;
            buf.subspan(off, len).map_err(Into::into)
        };
        for s in self.sparse.iter().chain(&self.mtp) {
            let o = &s.offsets;
            out.push((s.block_idx, s.is_mtp, slice(s.cache.k_cache, o.k_row_bytes)?));
            out.push((s.block_idx, s.is_mtp, slice(s.cache.v_cache, o.v_row_bytes)?));
            if let Some(sc) = s.cache.kv_scale {
                out.push((s.block_idx, s.is_mtp, slice(sc, o.kv_scale_row_bytes)?));
            }
            if let Some(ik) = s.cache.idx_k_cache {
                out.push((s.block_idx, s.is_mtp, slice(ik, o.idx_k_row_bytes)?));
            }
            if let Some(iks) = s.cache.idx_k_scale {
                out.push((
                    s.block_idx,
                    s.is_mtp,
                    slice(iks, o.idx_k_scale_row_bytes)?,
                ));
            }
        }
        Ok(out)
    }
}

/// Portable, self-describing prefix snapshot for host RAM or disk save/restore across lanes/runs.
///
/// Always includes the exact GDP live state (`S`, `conv_ring`) at a 16-token boundary; optionally
/// includes the `[0, prefix_len)` append-only KV & indexer cache rows when parking off-card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixSnapshot {
    pub prefix_len: u32,
    pub dim: u32,
    pub num_blocks_total: usize,
    pub block_start: usize,
    pub block_end: usize,
    pub kv_format: KvCacheFormat,
    pub indexer_format: IndexerCacheFormat,
    pub token_hash: [u8; 32],
    /// Per hosted GDP block: `(block_idx, S_bytes, conv_bytes)`.
    pub gdp_live: Vec<(usize, Vec<u8>, Vec<u8>)>,
    /// Optional per hosted Sparse/MTP block append-only `[0, prefix_len)` slices:
    /// `(block_idx, is_mtp, k_bytes, v_bytes, kv_scale_bytes, idx_k_bytes, idx_k_scale_bytes)`.
    pub append_only: Option<Vec<ParkedSparsePrefix>>,
}

/// Parked `[0, prefix_len)` append-only buffers for one Sparse MQA block or MTP layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParkedSparsePrefix {
    pub block_idx: usize,
    pub is_mtp: bool,
    pub k: Vec<u8>,
    pub v: Vec<u8>,
    pub kv_scale: Vec<u8>,
    pub idx_k: Vec<u8>,
    pub idx_k_scale: Vec<u8>,
}

fn check_f32_finite(bytes: &[u8], what: &str) -> Result<()> {
    if !bytes.len().is_multiple_of(4) {
        return Err(format!("{what} length {} not divisible by 4", bytes.len()).into());
    }
    for c in bytes.chunks_exact(4) {
        let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        if !v.is_finite() {
            return Err(format!("non-finite f32 value in {what}").into());
        }
    }
    Ok(())
}

fn format_tag_kv(f: KvCacheFormat) -> u8 {
    match f {
        KvCacheFormat::Bf16 => 1,
        KvCacheFormat::Fp8Group128F32Scale => 2,
        KvCacheFormat::Fp8Group128Ue8m0 => 3,
    }
}

fn parse_tag_kv(t: u8) -> Result<KvCacheFormat> {
    match t {
        1 => Ok(KvCacheFormat::Bf16),
        2 => Ok(KvCacheFormat::Fp8Group128F32Scale),
        3 => Ok(KvCacheFormat::Fp8Group128Ue8m0),
        _ => Err(format!("unknown KvCacheFormat tag {t}").into()),
    }
}

fn format_tag_idx(f: IndexerCacheFormat) -> u8 {
    match f {
        IndexerCacheFormat::Bf16 => 1,
        IndexerCacheFormat::Fp8Group128 => 2,
    }
}

fn parse_tag_idx(t: u8) -> Result<IndexerCacheFormat> {
    match t {
        1 => Ok(IndexerCacheFormat::Bf16),
        2 => Ok(IndexerCacheFormat::Fp8Group128),
        _ => Err(format!("unknown IndexerCacheFormat tag {t}").into()),
    }
}

impl PrefixSnapshot {
    /// Validates every tensor length and FP32 finiteness against `plan`.
    // TODO(proof #1217): prove validate_against_plan guarantees restored bytes cannot
    // overwrite out-of-range slots or inject NaN/Inf into recurrent state or FP8 scale caches.
    pub fn validate_against_plan(&self, plan: &LaneStatePlan) -> Result<()> {
        plan.validate_prefix_len(self.prefix_len)?;
        if self.dim != plan.dim
            || self.num_blocks_total != plan.num_blocks_total
            || self.block_start != plan.block_range.start
            || self.block_end != plan.block_range.end
            || self.kv_format != plan.kv_format
            || self.indexer_format != plan.indexer_format
        {
            return Err("prefix snapshot geometry/format does not match active LaneStatePlan".into());
        }
        if self.gdp_live.len() != plan.gdp_blocks.len() {
            return Err(format!(
                "prefix snapshot has {} GDP blocks, expected {}",
                self.gdp_live.len(),
                plan.gdp_blocks.len()
            )
            .into());
        }
        for ((idx, s, c), exp) in self.gdp_live.iter().zip(&plan.gdp_blocks) {
            if *idx != exp.block_idx
                || s.len() as u64 != exp.state_slot_bytes
                || c.len() as u64 != exp.conv_slot_bytes
            {
                return Err(format!("GDP block {idx} snapshot size/index mismatch").into());
            }
            check_f32_finite(s, "GDP recurrent state")?;
            check_f32_finite(c, "GDP conv ring")?;
        }
        if let Some(ref parked) = self.append_only {
            let expected: Vec<&SparseBlockOffsets> = plan
                .sparse_blocks
                .iter()
                .chain(&plan.mtp_blocks)
                .collect();
            if parked.len() != expected.len() {
                return Err(format!(
                    "prefix snapshot has {} parked sparse blocks, expected {}",
                    parked.len(),
                    expected.len()
                )
                .into());
            }
            let n = u64::from(self.prefix_len);
            for (got, exp) in parked.iter().zip(expected) {
                if got.block_idx != exp.block_idx || got.is_mtp != exp.is_mtp {
                    return Err("parked sparse block index/kind mismatch".into());
                }
                if got.k.len() as u64 != n * exp.k_row_bytes
                    || got.v.len() as u64 != n * exp.v_row_bytes
                    || got.kv_scale.len() as u64 != n * exp.kv_scale_row_bytes
                    || got.idx_k.len() as u64 != n * exp.idx_k_row_bytes
                    || got.idx_k_scale.len() as u64 != n * exp.idx_k_scale_row_bytes
                {
                    return Err(format!(
                        "parked sparse block {} (mtp={}) byte length mismatch for prefix_len={}",
                        got.block_idx, got.is_mtp, self.prefix_len
                    )
                    .into());
                }
                check_f32_finite(&got.kv_scale, "KV FP8 scales")?;
                check_f32_finite(&got.idx_k_scale, "indexer FP8 scales")?;
            }
        }
        Ok(())
    }

    /// Serializes a validated snapshot into a compact binary stream.
    pub fn to_bytes(&self, plan: &LaneStatePlan) -> Result<Vec<u8>> {
        self.validate_against_plan(plan)?;
        let mut out = Vec::new();
        out.extend_from_slice(&PREFIX_SNAPSHOT_MAGIC);
        out.extend_from_slice(&self.prefix_len.to_le_bytes());
        out.extend_from_slice(&self.dim.to_le_bytes());
        out.extend_from_slice(&(self.num_blocks_total as u32).to_le_bytes());
        out.extend_from_slice(&(self.block_start as u32).to_le_bytes());
        out.extend_from_slice(&(self.block_end as u32).to_le_bytes());
        out.push(format_tag_kv(self.kv_format));
        out.push(format_tag_idx(self.indexer_format));
        out.push(u8::from(self.append_only.is_some()));
        out.push(0u8); // reserved
        out.extend_from_slice(&self.token_hash);
        out.extend_from_slice(&(self.gdp_live.len() as u32).to_le_bytes());
        let put_blob = |buf: &mut Vec<u8>, data: &[u8]| {
            buf.extend_from_slice(&(data.len() as u64).to_le_bytes());
            buf.extend_from_slice(data);
        };
        for (idx, s, c) in &self.gdp_live {
            out.extend_from_slice(&(*idx as u32).to_le_bytes());
            put_blob(&mut out, s);
            put_blob(&mut out, c);
        }
        if let Some(ref parked) = self.append_only {
            out.extend_from_slice(&(parked.len() as u32).to_le_bytes());
            for p in parked {
                out.extend_from_slice(&(p.block_idx as u32).to_le_bytes());
                out.push(u8::from(p.is_mtp));
                put_blob(&mut out, &p.k);
                put_blob(&mut out, &p.v);
                put_blob(&mut out, &p.kv_scale);
                put_blob(&mut out, &p.idx_k);
                put_blob(&mut out, &p.idx_k_scale);
            }
        }
        Ok(out)
    }

    /// Deserializes and validates a snapshot against `plan`.
    pub fn from_bytes(raw: &[u8], plan: &LaneStatePlan) -> Result<Self> {
        let mut at = 0usize;
        let take = |at: &mut usize, n: usize| -> Result<&[u8]> {
            let end = at.checked_add(n).ok_or("snapshot offset overflow")?;
            if end > raw.len() {
                return Err("truncated NemoChonk prefix snapshot".into());
            }
            let slice = &raw[*at..end];
            *at = end;
            Ok(slice)
        };
        let take_u32 = |at: &mut usize| -> Result<u32> {
            let b = take(at, 4)?;
            Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };
        let take_blob = |at: &mut usize| -> Result<Vec<u8>> {
            let b = take(at, 8)?;
            let n = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as usize;
            Ok(take(at, n)?.to_vec())
        };
        if take(&mut at, 8)? != PREFIX_SNAPSHOT_MAGIC {
            return Err("invalid NemoChonk prefix snapshot magic".into());
        }
        let prefix_len = take_u32(&mut at)?;
        let dim = take_u32(&mut at)?;
        let num_blocks_total = take_u32(&mut at)? as usize;
        let block_start = take_u32(&mut at)? as usize;
        let block_end = take_u32(&mut at)? as usize;
        let flags = take(&mut at, 4)?;
        let kv_format = parse_tag_kv(flags[0])?;
        let indexer_format = parse_tag_idx(flags[1])?;
        let has_append = flags[2] != 0;
        let mut token_hash = [0u8; 32];
        token_hash.copy_from_slice(take(&mut at, 32)?);

        let n_gdp = take_u32(&mut at)? as usize;
        let mut gdp_live = Vec::with_capacity(n_gdp);
        for _ in 0..n_gdp {
            let idx = take_u32(&mut at)? as usize;
            let s = take_blob(&mut at)?;
            let c = take_blob(&mut at)?;
            gdp_live.push((idx, s, c));
        }
        let append_only = if has_append {
            let n_sp = take_u32(&mut at)? as usize;
            let mut parked = Vec::with_capacity(n_sp);
            for _ in 0..n_sp {
                let block_idx = take_u32(&mut at)? as usize;
                let is_mtp = take(&mut at, 1)?[0] != 0;
                parked.push(ParkedSparsePrefix {
                    block_idx,
                    is_mtp,
                    k: take_blob(&mut at)?,
                    v: take_blob(&mut at)?,
                    kv_scale: take_blob(&mut at)?,
                    idx_k: take_blob(&mut at)?,
                    idx_k_scale: take_blob(&mut at)?,
                });
            }
            Some(parked)
        } else {
            None
        };
        if at != raw.len() {
            return Err("trailing bytes in NemoChonk prefix snapshot".into());
        }
        let snap = Self {
            prefix_len,
            dim,
            num_blocks_total,
            block_start,
            block_end,
            kv_format,
            indexer_format,
            token_hash,
            gdp_live,
            append_only,
        };
        snap.validate_against_plan(plan)?;
        Ok(snap)
    }
}

/// Ensures `TensorDtype::F32` / `Bf16` assumptions stay consistent with `spec.rs`.
pub const fn gdp_live_dtypes() -> (TensorDtype, TensorDtype) {
    (TensorDtype::F32, TensorDtype::F32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;

    fn published_params_json(
        dim: u64,
        n_heads: u64,
        gdp_heads: u64,
        idx_heads: u64,
        decay_lb: &str,
        pattern: &str,
        sharing: &str,
        n_layers: usize,
    ) -> String {
        format!(
            r#"{{
              "dim": {dim}, "n_layers": {n_layers}, "head_dim": 256, "hidden_dim": 1024,
              "n_heads": {n_heads}, "n_kv_heads": 1, "rope_theta": 10000.0, "norm_eps": 1e-5,
              "vocab_size": 262144, "max_position_embeddings": 1048576,
              "tied_embeddings": false,
              "ragged_attention": null, "nope": "nope", "softmax_tanh_gating": null,
              "llama_4_scaling": null, "q_lora_rank": null, "qk_rope_head_dim": null,
              "qk_nope_head_dim": null, "kv_lora_rank": null, "v_head_dim": null,
              "ssmax_scaling": false, "lerope": false, "yarn": null, "kv_sharing": null,
              "layer_naming_convention": "megatron", "ffn_type": "squared_relu",
              "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": true,
              "hybrid_layer_pattern": "{pattern}",
              "gdp": {{
                "n_qk_heads": {gdp_heads}, "n_v_heads": {gdp_heads}, "qk_head_dim": 128, "v_head_dim": 64,
                "conv_kernel_size": 4, "output_gate": "mamba2", "num_householder": 3,
                "decay": {{"activation": "softplus", "lower_bound": {decay_lb}}}
              }},
              "dsa": {{
                "topk": 2048, "n_heads": {idx_heads}, "head_dim": 128, "rope_head_dim": 0,
                "match_nope": true, "ssmax_scaling": false, "norm_eps": 1e-6,
                "sharing": "{sharing}", "fp8_indexer": true, "fp8_kv_cache": true
              }},
              "moe": {{
                "expert_parallel": 1, "expert_model_parallel": 1,
                "route_every_n": 1, "first_k_dense_replace": 0, "num_experts": 8,
                "num_experts_per_tok": 2, "num_expert_groups": 1, "num_expert_groups_per_tok": 1,
                "routed_scale": 3.16, "expert_hidden_dim": 256, "num_shared_experts": 1,
                "expert_latent_dim": 128, "expert_latent_rms_norm": true, "shortcut_moe_pos1": true,
                "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": true, "router_bias_space": "score"
              }},
              "residual": {{
                "residual_discount": null,
                "wide_residual": {{
                  "num_residuals": 3, "wide_embedding": false, "write_init_scale": 0.1,
                  "retention": {{"init": 0.99, "max_forget": 0.1}}
                }}
              }},
              "converted": {{
                "PackMxfp4RoutedExperts": true
              }}
            }}"#
        )
    }

    fn nano_published_spec() -> NemoChonkSpec {
        // Real Nano pattern: 72 sublayers = 32 M + 8 * (all Full) + 4 - + 28 E = 40 logical blocks!
        let pat = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
        let sh: Vec<&str> = pat
            .chars()
            .map(|c| if c == '*' { "full" } else { "off" })
            .collect();
        NemoChonkSpec::from_params_json(&published_params_json(
            3072,
            16,
            24,
            4,
            "null",
            pat,
            &sh.join(","),
            72,
        ))
        .unwrap()
    }

    fn flash_published_spec() -> NemoChonkSpec {
        // Real Flash pattern: 92 sublayers = 40 M + 12 * (all Full) + 4 - + 36 E = 52 logical blocks!
        let pat = "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
        let sh: Vec<&str> = pat
            .chars()
            .map(|c| if c == '*' { "full" } else { "off" })
            .collect();
        NemoChonkSpec::from_params_json(&published_params_json(
            5632,
            32,
            40,
            8,
            "-20.0",
            pat,
            &sh.join(","),
            92,
        ))
        .unwrap()
    }

    fn mixed_sharing_spec() -> NemoChonkSpec {
        // 8 blocks: 6 GDP ('M') + 2 Sparse MQA ('*', 1 Full + 1 Shared)
        NemoChonkSpec::from_params_json(&published_params_json(
            3072,
            16,
            24,
            4,
            "null",
            "MMM*MMM*",
            "off,off,off,full,off,off,off,shared",
            8,
        ))
        .unwrap()
    }

    #[test]
    fn memory_totals_for_1m_context_single_and_multi_lane_nano_and_flash() {
        let nano = nano_published_spec();
        let cfg1 = StateLayoutConfig::from_spec(&nano, 1_048_576, 1, true);
        let plan1 = LaneStatePlan::plan(&nano, &cfg1).unwrap();
        assert_eq!(plan1.summary.gdp_blocks, 32);
        assert_eq!(plan1.summary.sparse_full_blocks, 8);
        assert_eq!(plan1.summary.sparse_shared_blocks, 0);
        // Default: BF16 attention KV (8 * 1,024 B/tok) + FP8 indexer (8 * 132 B/tok) = 9,248 MiB at 1M!
        assert_eq!(plan1.summary.trunk_kv_bytes_per_token, 8 * 1024);
        assert_eq!(plan1.summary.trunk_indexer_bytes_per_token, 8 * 132);
        assert_eq!(
            plan1.summary.trunk_kv_bytes_per_lane + plan1.summary.trunk_indexer_bytes_per_lane,
            9_248u64 << 20
        );
        // 32 * (24*128*64*4 + 16896*3*4) = 32 * (786,432 + 202,752) = 31,653,888 B (~30.2 MiB) live GDP!
        assert_eq!(plan1.summary.gdp_live_bytes_per_lane, 32 * (786_432 + 202_752));

        // 4 concurrent lanes on Nano at 1M tokens (~40 GiB trunk+MTP state)
        let cfg4 = StateLayoutConfig::from_spec(&nano, 1_048_576, 4, true);
        let plan4 = LaneStatePlan::plan(&nano, &cfg4).unwrap();
        assert_eq!(plan4.total_lanes_bytes, 4 * plan1.lane_stride_bytes);
        assert!(plan4.total_lanes_bytes < (42u64 << 30));

        // Flash 52 blocks at 1M tokens (default BF16 KV + FP8 indexer):
        // 12 * 1,024 + 12 * 132 = 13,872 B/tok -> 13,872 MiB (~13.55 GiB) per lane across 4 cards!
        let flash = flash_published_spec();
        let fcfg = StateLayoutConfig::from_spec(&flash, 1_048_576, 4, true);
        let fplan = LaneStatePlan::plan(&flash, &fcfg).unwrap();
        assert_eq!(fplan.summary.gdp_blocks, 40);
        assert_eq!(fplan.summary.sparse_full_blocks, 12);
        assert_eq!(fplan.summary.trunk_kv_bytes_per_token, 12 * 1024);
        assert_eq!(fplan.summary.trunk_indexer_bytes_per_token, 12 * 132);
        assert_eq!(
            fplan.summary.trunk_kv_bytes_per_lane + fplan.summary.trunk_indexer_bytes_per_lane,
            13_872u64 << 20
        );
        // 4 lanes on 4-card PP Flash (< 60 GiB total across 4 cards = ~15 GiB/card!)
        assert!(fplan.total_lanes_bytes < (60u64 << 30));

        // Selectable FP8 KV + FP8 indexer cuts KV to 528 B/tok!
        let mut fp8_cfg = StateLayoutConfig::from_spec(&nano, 1_048_576, 1, false);
        fp8_cfg.kv_format = KvCacheFormat::Fp8Group128F32Scale;
        let fp8_plan = LaneStatePlan::plan(&nano, &fp8_cfg).unwrap();
        assert_eq!(fp8_plan.summary.trunk_kv_bytes_per_token, 8 * 528);
        assert_eq!(fp8_plan.summary.trunk_indexer_bytes_per_token, 8 * 132);

        // Selectable BF16 KV + BF16 indexer doubles indexer to 256 B/tok.
        let mut bf_cfg = StateLayoutConfig::from_spec(&nano, 1_048_576, 1, false);
        bf_cfg.kv_format = KvCacheFormat::Bf16;
        bf_cfg.indexer_format = IndexerCacheFormat::Bf16;
        let bf_plan = LaneStatePlan::plan(&nano, &bf_cfg).unwrap();
        assert_eq!(bf_plan.summary.trunk_kv_bytes_per_token, 8 * 1024);
        assert_eq!(bf_plan.summary.trunk_indexer_bytes_per_token, 8 * 256);

        // Shared indexer blocks allocate zero indexer bytes.
        let mixed = mixed_sharing_spec();
        let mcfg = StateLayoutConfig::from_spec(&mixed, 1_048_576, 1, false);
        let mplan = LaneStatePlan::plan(&mixed, &mcfg).unwrap();
        assert_eq!(mplan.summary.sparse_full_blocks, 1);
        assert_eq!(mplan.summary.sparse_shared_blocks, 1);
        assert_eq!(mplan.summary.trunk_kv_bytes_per_token, 2 * 1024);
        assert_eq!(mplan.summary.trunk_indexer_bytes_per_token, 132);
    }

    #[test]
    fn lane_binding_spans_are_aligned_disjoint_and_prefix_snapshot_roundtrips() {
        let mixed = mixed_sharing_spec();
        let cfg = StateLayoutConfig::from_spec(&mixed, 256, 2, true);
        let plan = LaneStatePlan::plan(&mixed, &cfg).unwrap();
        let backing = Arena::hbm(
            0x1001_6000_8000_0000,
            plan.total_lanes_bytes.next_multiple_of(4096),
        )
        .unwrap()
        .backing();

        let l0 = plan.bind_lane(plan.lane_span(backing, 0).unwrap()).unwrap();
        let l1 = plan.bind_lane(plan.lane_span(backing, 1).unwrap()).unwrap();
        assert!(!l0.lane_span.overlaps(l1.lane_span));

        // Live prefix spans (active slot 0, active conv side 1) are pairwise disjoint and 128B aligned.
        let live = l0.live_prefix_spans(0, 1).unwrap();
        assert_eq!(live.len(), 6 * 2);
        for (i, a) in live.iter().enumerate() {
            assert_eq!(a.address() % CACHE_LINE, 0);
            for b in &live[i + 1..] {
                assert!(!a.overlaps(*b));
            }
        }

        // Prefix length must be a multiple of 16 when GDP blocks are hosted.
        assert!(plan.validate_prefix_len(17).is_err());
        assert!(plan.validate_prefix_len(32).is_ok());

        // Full parked prefix snapshot round-trip at prefix_len = 32.
        let gdp_live = plan
            .gdp_blocks
            .iter()
            .map(|g| {
                let s: Vec<u8> = (0..g.state_slot_bytes / 4)
                    .flat_map(|i| ((i % 97) as f32 * 0.01).to_le_bytes())
                    .collect();
                let c: Vec<u8> = (0..g.conv_slot_bytes / 4)
                    .flat_map(|i| ((i % 53) as f32 * -0.02).to_le_bytes())
                    .collect();
                (g.block_idx, s, c)
            })
            .collect();
        let parked = plan
            .sparse_blocks
            .iter()
            .map(|s| ParkedSparsePrefix {
                block_idx: s.block_idx,
                is_mtp: false,
                k: vec![0x38u8; 32 * s.k_row_bytes as usize],
                v: vec![0x3cu8; 32 * s.v_row_bytes as usize],
                kv_scale: (0..32 * (s.kv_scale_row_bytes / 4))
                    .flat_map(|_| 1.0f32.to_le_bytes())
                    .collect(),
                idx_k: vec![0x20u8; 32 * s.idx_k_row_bytes as usize],
                idx_k_scale: (0..32 * (s.idx_k_scale_row_bytes / 4))
                    .flat_map(|_| 0.5f32.to_le_bytes())
                    .collect(),
            })
            .collect();
        let snap = PrefixSnapshot {
            prefix_len: 32,
            dim: plan.dim,
            num_blocks_total: plan.num_blocks_total,
            block_start: plan.block_range.start,
            block_end: plan.block_range.end,
            kv_format: plan.kv_format,
            indexer_format: plan.indexer_format,
            token_hash: [0xAB; 32],
            gdp_live,
            append_only: Some(parked),
        };
        let bytes = snap.to_bytes(&plan).unwrap();
        let decoded = PrefixSnapshot::from_bytes(&bytes, &plan).unwrap();
        assert_eq!(decoded, snap);

        // NaN injection in recurrent state must be rejected before touching the card!
        let mut bad = snap.clone();
        bad.gdp_live[0].1[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(bad.validate_against_plan(&plan).is_err());

        // Append-only prefix spans match parked block byte sizes.
        let app_spans = l0.append_only_prefix_spans(32).unwrap();
        // Default BF16 KV + FP8 indexer: Block 3 (Full): k, v, idx_k, idx_k_scale (4); Block 7 (Shared): k, v (2) -> 6 spans
        assert_eq!(app_spans.len(), 6);
        assert_eq!(
            plan.parked_prefix_bytes(32).unwrap(),
            plan.summary.gdp_live_bytes_per_lane + app_spans.iter().map(|s| s.2.bytes()).sum::<u64>()
        );

        // Selectable FP8 KV adds 2 kv_scale spans (8 total).
        let mut fp8_cfg = cfg.clone();
        fp8_cfg.kv_format = KvCacheFormat::Fp8Group128F32Scale;
        let fp8_plan = LaneStatePlan::plan(&mixed, &fp8_cfg).unwrap();
        let fp8_backing = Arena::hbm(
            0x1001_6000_8000_0000,
            fp8_plan.total_lanes_bytes.next_multiple_of(4096),
        )
        .unwrap()
        .backing();
        let fp8_l0 = fp8_plan
            .bind_lane(fp8_plan.lane_span(fp8_backing, 0).unwrap())
            .unwrap();
        assert_eq!(fp8_l0.append_only_prefix_spans(32).unwrap().len(), 8);
    }

    #[test]
    fn fp8_kv_and_indexer_trunk_and_mtp_prefix_snapshot_roundtrip_and_nan_rejection() {
        let flash = crate::engine::nemochonk::spec::tests::flash_spec_for_tests();
        // Stage-3-like slice hosting the final 13 blocks (3 trunk Sparse MQA + 10 GDP) + 1 MTP layer.
        let mut fp8_cfg = StateLayoutConfig::from_spec(&flash, 256, 2, true)
            .with_cache_formats(
                Some(KvCacheFormat::Fp8Group128F32Scale),
                Some(IndexerCacheFormat::Fp8Group128),
            );
        fp8_cfg.block_range = 39..flash.num_blocks;
        let fp8_plan = LaneStatePlan::plan(&flash, &fp8_cfg).unwrap();
        assert_eq!(fp8_plan.kv_format, KvCacheFormat::Fp8Group128F32Scale);
        assert_eq!(fp8_plan.indexer_format, IndexerCacheFormat::Fp8Group128);
        assert_eq!(fp8_plan.mtp_kv_format, KvCacheFormat::Fp8Group128F32Scale);
        assert_eq!(fp8_plan.mtp_indexer_format, IndexerCacheFormat::Fp8Group128);
        assert_eq!(fp8_plan.mtp_blocks.len(), 1);
        let mtp = fp8_plan.mtp_blocks[0];
        assert_eq!(mtp.k_row_bytes, 256);
        assert_eq!(mtp.v_row_bytes, 256);
        assert_eq!(mtp.kv_scale_row_bytes, 16);
        assert_eq!(mtp.idx_k_row_bytes, 128);
        assert_eq!(mtp.idx_k_scale_row_bytes, 4);
        assert_eq!(fp8_plan.summary.mtp_bytes_per_lane, 660 * 256);

        let backing = Arena::hbm(
            0x1001_6000_8000_0000,
            fp8_plan.total_lanes_bytes.next_multiple_of(4096),
        )
        .unwrap()
        .backing();
        let l0 = fp8_plan
            .bind_lane(fp8_plan.lane_span(backing, 0).unwrap())
            .unwrap();
        assert!(l0.mtp[0].cache.kv_scale.is_some());
        assert!(l0.mtp[0].cache.idx_k_scale.is_some());
        let app_spans = l0.append_only_prefix_spans(32).unwrap();
        let n_sparse_total = fp8_plan.sparse_blocks.len() + fp8_plan.mtp_blocks.len();
        // Every trunk Full '*' block and MTP layer has 5 append-only spans (k, v, kv_scale, idx_k, idx_k_scale).
        assert_eq!(app_spans.len(), n_sparse_total * 5);

        let gdp_live = fp8_plan
            .gdp_blocks
            .iter()
            .map(|g| {
                let s = vec![0u8; g.state_slot_bytes as usize];
                let c = vec![0u8; g.conv_slot_bytes as usize];
                (g.block_idx, s, c)
            })
            .collect();
        let parked: Vec<ParkedSparsePrefix> = fp8_plan
            .sparse_blocks
            .iter()
            .chain(&fp8_plan.mtp_blocks)
            .map(|s| ParkedSparsePrefix {
                block_idx: s.block_idx,
                is_mtp: s.is_mtp,
                k: vec![0x34u8; 32 * s.k_row_bytes as usize],
                v: vec![0x38u8; 32 * s.v_row_bytes as usize],
                kv_scale: (0..32 * (s.kv_scale_row_bytes / 4))
                    .flat_map(|_| 0.25f32.to_le_bytes())
                    .collect(),
                idx_k: vec![0x24u8; 32 * s.idx_k_row_bytes as usize],
                idx_k_scale: (0..32 * (s.idx_k_scale_row_bytes / 4))
                    .flat_map(|_| 0.125f32.to_le_bytes())
                    .collect(),
            })
            .collect();
        let snap = PrefixSnapshot {
            prefix_len: 32,
            dim: fp8_plan.dim,
            num_blocks_total: fp8_plan.num_blocks_total,
            block_start: fp8_plan.block_range.start,
            block_end: fp8_plan.block_range.end,
            kv_format: fp8_plan.kv_format,
            indexer_format: fp8_plan.indexer_format,
            token_hash: [0x5A; 32],
            gdp_live,
            append_only: Some(parked),
        };
        let bytes = snap.to_bytes(&fp8_plan).unwrap();
        let decoded = PrefixSnapshot::from_bytes(&bytes, &fp8_plan).unwrap();
        assert_eq!(decoded, snap);

        // NaN or Inf in either kv_scale or idx_k_scale (including on MTP) must be rejected pre-card.
        let mtp_idx = snap.append_only.as_ref().unwrap().len() - 1;
        let mut bad_kv_nan = snap.clone();
        bad_kv_nan.append_only.as_mut().unwrap()[mtp_idx].kv_scale[0..4]
            .copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(bad_kv_nan.validate_against_plan(&fp8_plan).is_err());

        let mut bad_idx_inf = snap.clone();
        bad_idx_inf.append_only.as_mut().unwrap()[mtp_idx].idx_k_scale[0..4]
            .copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(bad_idx_inf.validate_against_plan(&fp8_plan).is_err());

        // Cross-format restore (FP8 KV snapshot into default BF16 KV plan) must be rejected cleanly.
        let mut bf16_cfg = StateLayoutConfig::from_spec(&flash, 256, 2, true);
        bf16_cfg.block_range = 39..flash.num_blocks;
        let bf16_plan = LaneStatePlan::plan(&flash, &bf16_cfg).unwrap();
        assert!(PrefixSnapshot::from_bytes(&bytes, &bf16_plan).is_err());

        // Range spans behind a non-zero prefix stay contiguous, disjoint, and bounded by max_ctx.
        let head = l0.append_only_range_spans(0, 32).unwrap();
        let tail = l0.append_only_range_spans(32, 32).unwrap();
        let both = l0.append_only_prefix_spans(64).unwrap();
        assert_eq!(head.len(), tail.len());
        for ((h, t), b) in head.iter().zip(&tail).zip(&both) {
            assert_eq!(h.2.address() + h.2.bytes(), t.2.address());
            assert_eq!(h.2.bytes() + t.2.bytes(), b.2.bytes());
        }
        assert!(l0.append_only_range_spans(256, 1).is_err());
        assert!(l0.append_only_range_spans(u32::MAX, 1).is_err());
    }
}
