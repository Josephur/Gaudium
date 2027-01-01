//! Batched Stage-3 MTP drafting (`M = 2..=4` concurrent lanes in ONE `DraftChain(depth)` DAG).
//!
//! On 4-card Flash-422B, 96.75% (`10.61 GB`) of Stage 3's `DraftChain(3)` reads fixed weights
//! (`output.weight` `8.86 GB` in `FullBf16` / `4.43 GB` in `FullFp8`, `mtp.linear`, attention
//! projections, and dense/shared MTP MoE weights) that are identical across concurrent lanes at
//! the same draft depth. Packing `M` lanes (`2..=4`) into one `DraftChain(depth)` program runs
//! every shared weight GEMM **once across all `M` packed rows** per depth while dispatching
//! stateful per-lane `lower_idx_prep + decode_indexer_scan + lower_sparse_attention` against each
//! lane's own MTP KV/indexer cache & `ctx_bucket`, and per-lane on-card sampling against each
//! lane's own `DevSampleParams` and sequence position.
//!
//! Safety & parity invariants:
//! - Distinct lanes enforced at key construction (zero cross-lane KV/indexer/carry aliasing).
//! - Every lane's control line, position cursor, sampler state, recent-tile list, and picked token
//!   output resides on its own 128-byte cache line with pairwise-disjoint spans.
//! - Target verifier is untouched; greedy and coupled Gumbel-max draws match `B=1` bit-for-bit.

use super::indexer::{append_dsa_steps_dataflow, decode_indexer_scan, push_unique_span};
use super::mtp_compile::bind_mtp_v2;
use super::mtp::{
    pinned_row_cat, CachedMtpProgram, MtpDecodeUnit, MtpDraftHeadMode, MtpProgramCtrl,
    MTP_CACHE_MAX_DEPTH,
};
use super::stage_compile::ProbeLauncher;
use super::stage_plan::{JoinedNodeGroup, PinnedLauncher};
use crate::engine::direct_abi::Pinned;
use crate::engine::direct_dense;
use crate::engine::direct_prefix::release;
use crate::engine::draft_shortlist::{
    draft_sampler_scratch_bytes, emit_draft_sample_nodes, groups, pinned_draft_rmsnorm_fp8,
    DraftScaleSpans, DRAFT_SAMP_CTRL_BYTES,
};
use crate::engine::nemochonk::cards::decode_stage_join::StageOrder;
use crate::engine::nemochonk::cards::direct_stage::{BankLauncher, KernelBank, ScratchBump};
use crate::engine::nemochonk::cards::fp8_linear::{emit_fp8_linear_bf16, emit_row_projections_bump};
use crate::engine::nemochonk::cards::stage_loader::StageArenaPlan;
use crate::engine::nemochonk::cards::window_fit::{Admission, PrepareError};
use crate::engine::nemochonk::experts::dense::emit_fp8_nk_rows;
use crate::engine::nemochonk::experts::direct_kernels::{
    space_1d, space_2d, space_3d_balanced, split_mxfp4_codes, KernelLauncher, K,
    MXFP4_FAST_NORMAL_FLAG, MXFP4_MME_ZERO_FLAG,
};
use crate::engine::nemochonk::experts::moe::{
    emit_bf16_nk_rows, emit_mtp_moe, emit_shared_fp8_bf16, MtpMoeConfig, MtpMoeScratchLayout,
};
use crate::engine::nemochonk::experts::weights::{
    DensePrecision, MtpMoeWeightSpans, V2Fp8MtpWeightsPlan, V2Fp8WeightSpans,
};
use crate::engine::nemochonk::experts::wide::{
    ExpertSramMap, ExpertSramUser, SramPhase, WideMtpSchedule, SRAM_BANK_BUDGET_BYTES,
};
use crate::engine::nemochonk::sparse::{
    lower_idx_prep, lower_layernorm, lower_sparse_attention_decode, DsaAttnDecodeWork, DsaGeometry,
    DsaStep, DSA_HEAD_DIM, DSA_IDX_HEAD_DIM,
};
use crate::engine::nemochonk::spec::NemoChonkSpec;
use crate::engine::nemochonk::state::BoundLaneState;
use g2cf_exec::arena::{Span, CACHE_LINE};
use g2cf_exec::packets::dag::{Node, Operation};
use g2cf_exec::runtime::dag::DagSession;
use g2cf_exec::tpc::{KernelSpec, Tensor};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Gemm};
use std::collections::{BTreeSet, HashMap};

/// Minimum concurrent lanes handled by batched `MtpDraft` (single-lane stays on `MtpProgramKind::DraftChain`).
pub(crate) const MTP_BATCH_MIN_LANES: usize = 2;
/// Maximum concurrent lanes packed into one batched Stage-3 `DraftChain(depth)` DAG, matching
/// the hardware single-chunk ceiling of `WideMtpSchedule::emit_v2_fp8_inline` (`1..=16` rows).
pub(crate) const MTP_BATCH_MAX_ROWS: usize = 16;

/// Per-lane static descriptor inside a cached [`MtpBatchKey`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct MtpBatchLaneKey {
    pub lane: u16,
    pub ctx_bucket: u32,
    pub searched: bool,
}

/// Cache key for one compiled batched Stage-3 `DraftChain(depth)` program (`M >= 2`, up to
/// [`MTP_BATCH_MAX_ROWS`]).
///
/// Inline fixed storage sized by the per-program hardware row bound [`MTP_BATCH_MAX_ROWS`] keeps
/// cache lookups (`keep`, `get_hit`, `pin`) `Copy` and allocation-free without capping the
/// scheduler's concurrent slot count.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct MtpBatchKey {
    pub depth: u32,
    pub head_mode: MtpDraftHeadMode,
    pub count: u8,
    pub lanes: [MtpBatchLaneKey; MTP_BATCH_MAX_ROWS],
}

impl MtpBatchKey {
    /// Validates and constructs a batched MTP cache key (`2..=MTP_BATCH_MAX_ROWS` strictly
    /// distinct lanes, `depth` in `1..=3`, non-zero per-lane `ctx_bucket`).
    // TODO(proof #1217): prove MtpBatchKey::new enforces count in 2..=MTP_BATCH_MAX_ROWS,
    // depth in 1..=3, strictly distinct lane indices, and positive ctx_bucket for active lanes.
    pub(crate) fn new(
        active_lanes: &[MtpBatchLaneKey],
        depth: u32,
        head_mode: MtpDraftHeadMode,
    ) -> Result<Self, String> {
        let count = active_lanes.len();
        if !(MTP_BATCH_MIN_LANES..=MTP_BATCH_MAX_ROWS).contains(&count) {
            return Err(format!(
                "MtpBatchKey lane count {count} outside {MTP_BATCH_MIN_LANES}..={MTP_BATCH_MAX_ROWS}"
            ));
        }
        if depth == 0 || depth > MTP_CACHE_MAX_DEPTH {
            return Err(format!(
                "MtpBatchKey depth {depth} outside 1..={MTP_CACHE_MAX_DEPTH}"
            ));
        }
        let mut lanes = [MtpBatchLaneKey::default(); MTP_BATCH_MAX_ROWS];
        for (i, &entry) in active_lanes.iter().enumerate() {
            if entry.ctx_bucket == 0 {
                return Err(format!("MtpBatchKey lane[{}]={} has ctx_bucket=0", i, entry.lane));
            }
            if active_lanes[..i].iter().any(|prev| prev.lane == entry.lane) {
                return Err(format!(
                    "MtpBatchKey duplicate lane {} at slot {i}",
                    entry.lane
                ));
            }
            lanes[i] = entry;
        }
        Ok(Self {
            depth,
            head_mode,
            count: count as u8,
            lanes,
        })
    }

    pub(crate) fn count(&self) -> usize {
        self.count as usize
    }

    pub(crate) fn active(&self) -> &[MtpBatchLaneKey] {
        &self.lanes[..self.count as usize]
    }
}

/// Per-lane dynamic inputs packed into [`MtpBatchCtrlLayout::draft_slab`] before launching.
pub(crate) struct MtpBatchDraftInput<'a> {
    pub anchor_pos: u64,
    pub ctx_bucket: u32,
    pub anchor_token: i32,
    pub anchor_h_bf16: &'a [u16],
    pub sample_ctrl: &'a [u8; 128],
    pub recent: &'a groups::RecentTiles,
}

/// Fixed HBM control, carry, and token-output layout for a batched `M ∈ 2..=MTP_BATCH_MAX_ROWS`
/// `DraftChain(depth)`.
#[derive(Clone, Debug)]
pub(crate) struct MtpBatchCtrlLayout {
    pub count: usize,
    pub dim: u32,
    pub depth: u32,
    /// Single contiguous host->device upload slab:
    /// `[s_draft_tok0 | s_draft_cur_4[d][m] | s_draft_samp_ctrl[m] | s_draft_h0 | s_draft_recent[m]]`.
    pub draft_slab: Span,
    pub draft_cur_off: [Vec<usize>; MTP_CACHE_MAX_DEPTH as usize],
    pub draft_samp_ctrl_off: Vec<usize>,
    pub draft_h0_off: usize,
    pub draft_recent_off: Vec<usize>,
    /// Contiguous `[M]` `I32` anchor tokens for depth-0 shared `K::Embed`.
    pub s_draft_tok0: Span,
    /// Per-depth, per-lane 4-byte sequence position cursors (each on its own 128 B cache line).
    pub s_draft_cur_4: [Vec<Span>; MTP_CACHE_MAX_DEPTH as usize],
    /// Per-lane 128-byte sampler control lines (`DevSampleParams + base_seq_pos`).
    pub s_draft_samp_ctrl: Vec<Span>,
    /// Packed `[dim, M]` BF16 depth-0 anchor hidden states (row `m` is 256-byte aligned).
    pub s_draft_h0: Span,
    /// Per-lane `RecentTiles` buffers for `MtpDraftHeadMode::Grouped`.
    pub s_draft_recent: Vec<Span>,
    /// Single contiguous device->host download slab holding `depth * count` 128-byte-spaced tokens.
    pub draft_tok_out_slab: Span,
    pub s_draft_tok_out: [Vec<Span>; MTP_CACHE_MAX_DEPTH as usize],
    /// Disjoint packed `[dim, M]` BF16 normalized carry hidden states across depths `0..depth`.
    pub s_h_carry: [Span; MTP_CACHE_MAX_DEPTH as usize],
    /// Remaining disjoint transient work region after all control/carry/output slabs.
    pub work_base: Span,
}

impl MtpBatchCtrlLayout {
    /// Allocates pairwise-disjoint, 128-byte-aligned control, carry, and token-output slabs from
    /// `scratch_base` for `count ∈ 2..=MTP_BATCH_MAX_ROWS` lanes and `depth ∈ 1..=3` draft steps.
    // TODO(proof #1217): prove every span in MtpBatchCtrlLayout is 128-byte aligned,
    // strictly inside scratch_base, and pairwise disjoint across all active lanes and depths.
    pub(crate) fn allocate(
        scratch_base: Span,
        dim: u32,
        count: usize,
        depth: u32,
    ) -> Result<Self, String> {
        if !(MTP_BATCH_MIN_LANES..=MTP_BATCH_MAX_ROWS).contains(&count) {
            return Err(format!(
                "MtpBatchCtrlLayout count {count} outside {MTP_BATCH_MIN_LANES}..={MTP_BATCH_MAX_ROWS}"
            ));
        }
        if depth == 0 || depth > MTP_CACHE_MAX_DEPTH {
            return Err(format!(
                "MtpBatchCtrlLayout depth {depth} outside 1..={MTP_CACHE_MAX_DEPTH}"
            ));
        }
        if dim == 0 || !dim.is_multiple_of(128) {
            return Err(format!("MtpBatchCtrlLayout invalid dim={dim}"));
        }

        let line = CACHE_LINE as usize;
        let max_d = MTP_CACHE_MAX_DEPTH as usize;
        let mut sc = ScratchBump::new(scratch_base);

        // Upload slab layout:
        // [0..aligned(count*4)): s_draft_tok0 ([count] i32 contiguous)
        // [.. + depth*count*line): s_draft_cur_4[d][m]
        // [.. + count*samp_stride): s_draft_samp_ctrl[m]
        // [.. + aligned(count*dim*2)): s_draft_h0
        // [.. + count*recent_stride): s_draft_recent[m]
        let mut off = (count * 4).max(4).next_multiple_of(line);
        let mut draft_cur_off = std::array::from_fn(|_| vec![0usize; count]);
        for row in draft_cur_off.iter_mut().take(depth as usize) {
            for slot in row.iter_mut() {
                *slot = off;
                off += line;
            }
        }
        let samp_stride = (DRAFT_SAMP_CTRL_BYTES as usize).next_multiple_of(line);
        let mut draft_samp_ctrl_off = vec![0usize; count];
        for slot in &mut draft_samp_ctrl_off {
            *slot = off;
            off += samp_stride;
        }
        let draft_h0_off = off;
        let h0_bytes = count
            .checked_mul(dim as usize)
            .and_then(|n| n.checked_mul(2))
            .ok_or("MtpBatchCtrlLayout h0 size overflow")?;
        off += h0_bytes.next_multiple_of(line);
        let recent_bytes = groups::GroupShape::DEFAULT.recent / groups::TILE * 4;
        let recent_stride = recent_bytes.next_multiple_of(line);
        let mut draft_recent_off = vec![0usize; count];
        for slot in &mut draft_recent_off {
            *slot = off;
            off += recent_stride;
        }
        let draft_slab = sc.alloc(off as u64)?;

        let s_draft_tok0 = draft_slab
            .subspan(0, (count * 4) as u64)
            .map_err(|e| format!("mtp_batch s_draft_tok0: {e}"))?;
        let placeholder = s_draft_tok0;
        let mut s_draft_cur_4 = std::array::from_fn(|_| vec![placeholder; count]);
        for d in 0..(depth as usize) {
            for m in 0..count {
                s_draft_cur_4[d][m] = draft_slab
                    .subspan(draft_cur_off[d][m] as u64, 4)
                    .map_err(|e| format!("mtp_batch cur[{d}][{m}]: {e}"))?;
            }
        }
        let mut s_draft_samp_ctrl = vec![placeholder; count];
        for m in 0..count {
            s_draft_samp_ctrl[m] = draft_slab
                .subspan(draft_samp_ctrl_off[m] as u64, DRAFT_SAMP_CTRL_BYTES)
                .map_err(|e| format!("mtp_batch samp_ctrl[{m}]: {e}"))?;
        }
        let s_draft_h0 = draft_slab
            .subspan(draft_h0_off as u64, h0_bytes as u64)
            .map_err(|e| format!("mtp_batch s_draft_h0: {e}"))?;
        let mut s_draft_recent = vec![placeholder; count];
        for m in 0..count {
            s_draft_recent[m] = draft_slab
                .subspan(draft_recent_off[m] as u64, recent_bytes as u64)
                .map_err(|e| format!("mtp_batch recent[{m}]: {e}"))?;
        }

        let tok_out_bytes = (depth as usize)
            .checked_mul(count)
            .and_then(|n| n.checked_mul(line))
            .ok_or("MtpBatchCtrlLayout tok_out size overflow")?;
        let draft_tok_out_slab = sc.alloc(tok_out_bytes as u64)?;
        let mut s_draft_tok_out = std::array::from_fn(|_| vec![placeholder; count]);
        for d in 0..(depth as usize) {
            for m in 0..count {
                let tok_off = ((d * count + m) * line) as u64;
                s_draft_tok_out[d][m] = draft_tok_out_slab
                    .subspan(tok_off, 4)
                    .map_err(|e| format!("mtp_batch tok_out[{d}][{m}]: {e}"))?;
            }
        }

        let mut s_h_carry = [placeholder; MTP_CACHE_MAX_DEPTH as usize];
        for slot in s_h_carry.iter_mut().take(max_d) {
            *slot = sc.take(dim, count as u32, 2)?;
        }
        let work_base = sc.remaining_span()?;

        Ok(Self {
            count,
            dim,
            depth,
            draft_slab,
            draft_cur_off,
            draft_samp_ctrl_off,
            draft_h0_off,
            draft_recent_off,
            s_draft_tok0,
            s_draft_cur_4,
            s_draft_samp_ctrl,
            s_draft_h0,
            s_draft_recent,
            draft_tok_out_slab,
            s_draft_tok_out,
            s_h_carry,
            work_base,
        })
    }

    /// Validates and packs all `M` lanes' depth-0 anchor tokens, per-depth sequence cursors,
    /// per-lane sampler control lines, packed `[dim, M]` hidden states, and per-lane recent-tile
    /// tables into ONE contiguous host buffer for a single PDMA upload.
    // TODO(proof #1217): prove pack_batch_draft enforces inputs.len() == self.count,
    // `(anchor_pos - 1) + depth <= ctx_bucket <= max_ctx`, `anchor_token in 0..vocab_size`, and
    // exact `anchor_h_bf16.len() == dim` for every lane with zero cross-lane overwrite.
    pub(crate) fn pack_batch_draft(
        &self,
        max_ctx: u64,
        vocab_size: u64,
        inputs: &[MtpBatchDraftInput<'_>],
    ) -> Result<Vec<u8>, String> {
        if inputs.len() != self.count {
            return Err(format!(
                "MTP batch pack_batch_draft inputs len {} != count {}",
                inputs.len(),
                self.count
            ));
        }
        let dim = self.dim as usize;
        let mut buf = vec![0u8; self.draft_slab.bytes() as usize];
        let recent_bytes = groups::GroupShape::DEFAULT.recent / groups::TILE * 4;

        for (m, inp) in inputs.iter().enumerate() {
            if inp.anchor_pos == 0 {
                return Err(format!("MTP batch lane slot {m} invalid anchor_pos=0"));
            }
            let base_pos = inp.anchor_pos - 1;
            let end_pos = base_pos
                .checked_add(u64::from(self.depth))
                .ok_or("MTP batch draft pos overflow")?;
            if end_pos > u64::from(inp.ctx_bucket) || end_pos > max_ctx {
                return Err(format!(
                    "MTP batch lane slot {m} end_pos {end_pos} exceeds ctx_bucket {} / max_ctx {max_ctx}",
                    inp.ctx_bucket
                ));
            }
            if inp.anchor_token < 0 || (inp.anchor_token as u64) >= vocab_size {
                return Err(format!(
                    "MTP batch lane slot {m} anchor_token {} out of 0..{vocab_size}",
                    inp.anchor_token
                ));
            }
            if inp.anchor_h_bf16.len() != dim {
                return Err(format!(
                    "MTP batch lane slot {m} anchor_h len {} != {dim}",
                    inp.anchor_h_bf16.len()
                ));
            }

            // Contiguous depth-0 anchor token ID for shared `K::Embed(M)`.
            buf[m * 4..(m + 1) * 4].copy_from_slice(&inp.anchor_token.to_le_bytes());

            // Per-depth sequence position cursor.
            for d in 0..(self.depth as usize) {
                let off = self.draft_cur_off[d][m];
                buf[off..off + 4]
                    .copy_from_slice(&((base_pos as u32) + (d as u32)).to_le_bytes());
            }

            // Per-lane 128-byte sampler control line.
            let sc_off = self.draft_samp_ctrl_off[m];
            buf[sc_off..sc_off + 128].copy_from_slice(inp.sample_ctrl);

            // Row `m` of packed `[dim, M]` BF16 anchor hidden state.
            let row_off = self.draft_h0_off + m * dim * 2;
            for (i, &v) in inp.anchor_h_bf16.iter().enumerate() {
                let off = row_off + i * 2;
                buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
            }

            // Per-lane `RecentTiles` for `Grouped` head.
            let rec_off = self.draft_recent_off[m];
            for (to, tile) in buf[rec_off..rec_off + recent_bytes]
                .chunks_exact_mut(4)
                .zip(inp.recent.words(groups::GroupShape::DEFAULT))
            {
                to.copy_from_slice(&tile.to_le_bytes());
            }
        }
        Ok(buf)
    }

    /// Extracts `count` per-lane vectors of `depth` picked full-vocab token IDs from the
    /// downloaded `draft_tok_out_slab` (`out[m][d]`).
    pub(crate) fn unpack_draft_tokens(
        raw: &[u8],
        count: usize,
        depth: u32,
    ) -> Result<Vec<Vec<i32>>, String> {
        let line = CACHE_LINE as usize;
        let need = (depth as usize)
            .checked_mul(count)
            .and_then(|n| n.checked_mul(line))
            .ok_or("MTP batch unpack size overflow")?;
        if raw.len() < need {
            return Err(format!(
                "MTP batch draft_tok_out_slab short download: {} < {need}",
                raw.len()
            ));
        }
        let mut out = vec![Vec::with_capacity(depth as usize); count];
        for d in 0..(depth as usize) {
            for (m, lane_out) in out.iter_mut().enumerate() {
                let off = (d * count + m) * line;
                lane_out.push(i32::from_le_bytes([
                    raw[off],
                    raw[off + 1],
                    raw[off + 2],
                    raw[off + 3],
                ]));
            }
        }
        Ok(out)
    }
}

/// Pure offline/live batched MTP program plan (1 `Plain` unit fusing all `depth` steps).
pub(crate) struct PlannedMtpBatchProgram {
    pub ctrl: MtpBatchCtrlLayout,
    pub units: Vec<MtpDecodeUnit>,
}

/// Partitions an expert weight output width `n` into `1..=max_p` single-tile BF16 pieces fitting
/// inside one transient SRAM bank (`SRAM_BANK_BUDGET_BYTES`), matching `WidePlan`.
fn pick_mtp_pieces(n: u32, k: u32, max_p: u32) -> Result<u32, String> {
    let tiles = n / 256;
    let max_n = if k <= 2048 { 4096 } else { 1024 };
    for p in 1..=tiles.min(max_p) {
        if tiles % p == 0 {
            let np = n / p;
            let bytes = u64::from(np) * u64::from(k) * 2;
            if np <= max_n && bytes <= SRAM_BANK_BUDGET_BYTES {
                return Ok(p);
            }
        }
    }
    Err(format!(
        "batched MTP MoE cannot partition N={n} K={k} into <= {max_p} pieces fitting {SRAM_BANK_BUDGET_BYTES} B"
    ))
}

fn dedup_after(mut deps: Vec<usize>) -> Vec<usize> {
    deps.sort_unstable();
    deps.dedup();
    deps
}

fn row_slice(span: Span, row_idx: usize, row_bytes: u64, tag: &str) -> Result<Span, String> {
    let off = (row_idx as u64)
        .checked_mul(row_bytes)
        .ok_or_else(|| format!("{tag} offset overflow"))?;
    span.subspan(off, row_bytes)
        .map_err(|e| format!("{tag}[{row_idx}]: {e}"))
}

/// Emits one complete `M`-row (`2..=4`) inline **exact BF16 SRAM-B** MTP MoE layer directly into
/// `(nodes, reuse)` so all `depth` autoregressive steps stay inside ONE single `PreparedDag`!
///
/// - Reads all dense MTP MoE weights (`gate_w`, `down_proj_w`, `up_proj_w`, `shared_w1`,
///   `shared_w2` = `201.87 MB`) **once across all `M` packed rows**.
/// - Executes each row `m`'s routed MXFP4 `10/512` experts (`NcRoute`, `NcWavePlan`,
///   `Mxfp4DeqSel` into rotating 42 MiB SRAM banks + exact `Gemm::bf16(1, ...)`, `NcRelu2`,
///   `DirectMcombPieces`) identically to single-lane `B=1` while chaining bank WAR edges smoothly
///   across rows `0..M`.
// TODO(proof #1217): prove every scratch slice fits in `scratch`, both SRAM banks fit
// inside `sram_arena` without overlap, and every bank overwrite across rows `0..rows` carries
// explicit WAR edges from all prior MME readers plus the row's own `NcWavePlan`.
#[allow(clippy::too_many_arguments)]
fn emit_batched_bf16_sram_mtp_moe_inline(
    launcher: &dyn KernelLauncher,
    cfg: &MtpMoeConfig,
    w: &MtpMoeWeightSpans,
    sram_arena: Span,
    l_sc: &mut ScratchBump,
    scales_normal: [bool; 2],
    rows: u32,
    x_block_in: Span,
    x_post_attn: Span,
    x_out: Span,
    after_block_in: &[usize],
    after_post_attn: &[usize],
    nodes: &mut Vec<Node>,
    reuse: &mut Vec<Span>,
    seen: &mut BTreeSet<(u64, u64)>,
) -> Result<usize, String> {
    if x_post_attn.overlaps(x_out) {
        return Err("batched bf16-sram mtp moe requires disjoint x_post_attn and x_out".into());
    }
    let m_rows = rows as usize;
    if !(MTP_BATCH_MIN_LANES..=MTP_BATCH_MAX_ROWS).contains(&m_rows) {
        return Err(format!(
            "batched bf16-sram mtp moe rows {rows} outside {MTP_BATCH_MIN_LANES}..={MTP_BATCH_MAX_ROWS}"
        ));
    }
    let (d, e, kr, d_lat, d_exp, d_sh) = (
        cfg.dim,
        cfg.num_experts,
        cfg.top_k,
        cfg.latent_dim,
        cfg.expert_hidden_dim,
        cfg.shared_hidden_dim,
    );
    let p_w1 = pick_mtp_pieces(d_exp, d_lat, 2)?;
    let p_w2 = pick_mtp_pieces(d_lat, d_exp, 2)?;
    let hp1 = d_exp / p_w1;
    let hp2 = d_lat / p_w2;
    let w1_piece_bytes = u64::from(hp1) * u64::from(d_lat) * 2;
    let w2_piece_bytes = u64::from(hp2) * u64::from(d_exp) * 2;
    let exp_piece_bytes = w1_piece_bytes.max(w2_piece_bytes);
    let max_w_bank = (SRAM_BANK_BUDGET_BYTES / exp_piece_bytes) as u32;
    if max_w_bank == 0 {
        return Err(format!(
            "batched bf16-sram mtp moe piece {exp_piece_bytes} B exceeds {SRAM_BANK_BUDGET_BYTES} B"
        ));
    }
    let w_exp = if kr % 2 == 0 && max_w_bank >= 2 { 2u32 } else { 1u32 };
    let n_waves = kr / w_exp;
    let bank_bytes = (u64::from(w_exp) * exp_piece_bytes).next_multiple_of(CACHE_LINE);

    let mut sram_map = ExpertSramMap::new(sram_arena)?;
    let bank0 = sram_map.reserve(
        ExpertSramUser::Bf16Bank0,
        SramPhase::ExpertMoe,
        0,
        bank_bytes,
    )?;
    let bank1 = sram_map.reserve(
        ExpertSramUser::Bf16Bank1,
        SramPhase::ExpertMoe,
        bank_bytes,
        bank_bytes,
    )?;
    let banks = [bank0, bank1];
    for b in banks {
        push_unique_span(reuse, seen, b);
    }

    let mut take = |bytes: u64| -> Result<Span, String> { l_sc.alloc(bytes) };
    let r64 = u64::from(rows);
    let h_shortcut = take(u64::from(d) * r64 * 2)?;
    let logits = take(u64::from(e) * r64 * 4)?;
    let z_lat = take(u64::from(d_lat) * r64 * 2)?;
    let y_lat = take(u64::from(d_lat) * r64 * 2)?;
    let y_lat_norm = take(u64::from(d_lat) * r64 * 2)?;
    let u_routed = take(u64::from(d) * r64 * 2)?;
    let h_shared = take(u64::from(d) * r64 * 2)?;
    let sh_h = take(u64::from(d_sh) * r64 * 2)?;
    let sh_a = take(u64::from(d_sh) * r64 * 2)?;
    let u_shared = take(u64::from(d) * r64 * 2)?;
    let u_sum = take(u64::from(d) * r64 * 2)?;
    // Per product with FP8 weights: the FP8 input, its row scales and the raw output.
    let fp8 = cfg.proj_precision == DensePrecision::Fp8;
    let mut fp8_tmp = |k: u32, n: u32| -> Result<Option<[Span; 3]>, String> {
        if !fp8 {
            return Ok(None);
        }
        Ok(Some([take(u64::from(k) * r64)?, take(64 * r64 * 4)?, take(u64::from(n) * r64 * 2)?]))
    };
    let down_tmp = fp8_tmp(d, d_lat)?;
    let up_tmp = fp8_tmp(d_lat, d)?;
    let shared_tmp = fp8_tmp(d, d)?;
    let sh_sa = if fp8 { Some(take(64 * r64 * 4)?) } else { None };

    // 1. Shared pre-norm + router (`gate_w` read ONCE) + `down_proj_w` (read ONCE) across M rows.
    let (routed_src, norm_w, rn_after) = if cfg.shortcut_moe {
        (
            x_block_in,
            w.shortcut_norm_w
                .ok_or("MTP shortcut_moe missing shortcut_norm_w")?,
            after_block_in,
        )
    } else {
        (x_post_attn, w.ffn_norm_w, after_post_attn)
    };
    let l_sc_rn = launcher.launch(
        K::GaRmsNorm,
        &[(routed_src, &[d, rows]), (norm_w, &[d]), (h_shortcut, &[d, rows])],
        &[cfg.norm_eps.to_bits()],
        space_1d(rows)?,
    )?;
    let n_sc_rn = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_sc_rn), after: dedup_after(rn_after.to_vec()) });

    let router_ops = direct_dense::f32_rows(rows, d, e, BLayout::Nk, [h_shortcut, w.gate_w, logits])
        .map_err(|err| format!("batched mtp router f32_rows: {err:?}"))?;
    let mut n_router = Vec::with_capacity(router_ops.len());
    for op in router_ops {
        let idx = nodes.len();
        nodes.push(Node { op, after: vec![n_sc_rn] });
        n_router.push(idx);
    }
    let n_down = match down_tmp {
        None => emit_bf16_nk_rows(rows, d, d_lat, [h_shortcut, w.down_proj_w, z_lat], &[n_sc_rn], nodes)?,
        Some([x_fp8, x_scale, raw]) => {
            let scale = w.down_proj_scale.ok_or("batched FP8 mtp moe missing down_proj_scale")?;
            emit_fp8_linear_bf16(
                launcher, rows, d, d_lat, h_shortcut, w.down_proj_w, scale, x_fp8, x_scale, raw, z_lat,
                &[n_sc_rn], nodes,
            )?
        }
    };

    // 2. Per-row exact BF16 MXFP4 routed experts (`w1` + `NcRelu2` + `w2` + `DirectMcombPieces`),
    //    continuing rotating SRAM-bank alternation across all `M` rows.
    let (w1_lo, e1_lo, w1_hi, e1_hi) = split_mxfp4_codes(w.w1_codes, cfg.weights_plan.w1_extents)?;
    let (w2_lo, e2_lo, w2_hi, e2_hi) = split_mxfp4_codes(w.w2_codes, cfg.weights_plan.w2_extents)?;
    let nt1 = d_exp / 256;
    let nblk1 = d_lat / 32;
    let nt2 = d_lat / 256;
    let nblk2 = d_exp / 32;
    let w1_flags = if scales_normal[0] {
        MXFP4_FAST_NORMAL_FLAG | MXFP4_MME_ZERO_FLAG
    } else {
        0
    };
    let w2_flags = if scales_normal[1] {
        MXFP4_FAST_NORMAL_FLAG | MXFP4_MME_ZERO_FLAG
    } else {
        0
    };
    let pack_wh = w_exp | (w_exp << 8) | (1u32 << 16);
    let pack_p = p_w1 | (p_w2 << 8);
    let routed_words = n_waves * (p_w1 + p_w2) * w_exp;
    let h_row_bytes = u64::from(hp1) * 2;
    let act_row_bytes = u64::from(d_exp) * 2;
    let yb_row_bytes = u64::from(hp2) * 2;
    let yb_piece_bytes = u64::from(kr) * yb_row_bytes;

    let mut prev_readers: HashMap<u64, Vec<usize>> = HashMap::new();
    let mut bank_parity = 0usize;
    let mut all_comb = Vec::with_capacity(m_rows);
    let mut last_w2_mme: Option<usize> = None;

    for m in 0..m_rows {
        let logits_m = row_slice(logits, m, u64::from(e) * 4, "mtp_moe logits")?;
        let z_lat_m = row_slice(z_lat, m, u64::from(d_lat) * 2, "mtp_moe z_lat")?;
        let y_lat_m = row_slice(y_lat, m, u64::from(d_lat) * 2, "mtp_moe y_lat")?;

        let ids_m = take(u64::from(kr) * 4)?;
        let rw_m = take(u64::from(kr) * 4)?;
        let pos_m = take(u64::from(kr) * 4)?;
        let who_m = take(u64::from(n_waves) * 128)?;
        let routed_dummy_m = take(u64::from(routed_words) * 4)?;
        let mut h_bufs_m: [Option<Span>; 2] = [None; 2];
        for q in 0..p_w1 as usize {
            h_bufs_m[q] = Some(take(u64::from(kr) * u64::from(hp1) * 2)?);
        }
        let act_buf_m = take(u64::from(kr) * u64::from(d_exp) * 2)?;
        let yb_m = take(u64::from(p_w2) * u64::from(kr) * u64::from(hp2) * 2)?;

        let l_rt = launcher.launch(
            K::NcRoute,
            &[(logits_m, &[e, 1]), (w.router_biases, &[e]), (ids_m, &[kr, 1]), (rw_m, &[kr, 1])],
            &[kr, cfg.routed_scale.to_bits(), cfg.router_flags()],
            space_1d(1)?,
        )?;
        let n_route = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l_rt), after: n_router.clone() });

        let l_pl = launcher.launch(
            K::NcWavePlan,
            &[
                (ids_m, &[kr, 1]),
                (pos_m, &[kr, 1]),
                (who_m, &[32, n_waves]),
                (routed_dummy_m, &[routed_words]),
            ],
            &[e, pack_wh, pack_p],
            space_1d(1)?,
        )?;
        let n_plan = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l_pl), after: vec![n_route] });

        let mut w1_mme = Vec::with_capacity((p_w1 * kr) as usize);
        for q in 0..p_w1 {
            let p_q = w1_flags | p_w1 | ((q + 1) << 16);
            let h_base = h_bufs_m[q as usize].ok_or("missing h_buf")?;
            for wi in 0..n_waves {
                let bank = banks[bank_parity & 1];
                bank_parity += 1;
                let bank_w1 = bank
                    .subspan(0, u64::from(w_exp) * w1_piece_bytes)
                    .map_err(|err| format!("batched mtp bank_w1: {err}"))?;
                let who_w = who_m
                    .subspan(u64::from(wi) * 128, u64::from(w_exp) * 4)
                    .map_err(|err| format!("batched mtp who_w: {err}"))?;
                let l_deq = launcher.launch(
                    K::Mxfp4DeqSel,
                    &[
                        (w1_lo, &[256, d_lat / 2, nt1, e1_lo]),
                        (w1_hi, &[256, d_lat / 2, nt1, e1_hi]),
                        (w.w1_scales, &[256, nblk1, nt1, e]),
                        (who_w, &[w_exp]),
                        (bank_w1, &[hp1, d_lat, w_exp, 1]),
                    ],
                    &[p_q],
                    space_3d_balanced(nt1 / p_w1, w_exp, nblk1)?,
                )?;
                let n_deq = nodes.len();
                let mut after_deq = prev_readers.remove(&bank.address()).unwrap_or_default();
                after_deq.push(n_plan);
                nodes.push(Node { op: Operation::Tpc(l_deq), after: dedup_after(after_deq) });

                let mut readers = Vec::with_capacity(w_exp as usize);
                for u in 0..w_exp {
                    let s_idx = wi * w_exp + u;
                    let b_sub = bank_w1
                        .subspan(u64::from(u) * w1_piece_bytes, w1_piece_bytes)
                        .map_err(|err| format!("batched mtp w1 b_sub: {err}"))?;
                    let c_sub = h_base
                        .subspan(u64::from(s_idx) * h_row_bytes, h_row_bytes)
                        .map_err(|err| format!("batched mtp w1 c_sub: {err}"))?;
                    let g = Gemm::bf16(
                        1,
                        d_lat,
                        hp1,
                        Bf16Matrix::new(z_lat_m.address(), z_lat_m.bytes(), d_lat),
                        Bf16Matrix::new(b_sub.address(), b_sub.bytes(), hp1),
                        Bf16Matrix::new(c_sub.address(), c_sub.bytes(), hp1),
                    )
                    .map_err(|err| format!("batched mtp w1 Gemm(1,{d_lat},{hp1}): {err:?}"))?;
                    let mut mme_after = vec![n_deq];
                    mme_after.extend_from_slice(&n_down);
                    let nid = nodes.len();
                    // TODO(proof #1217): the unpack is later than every down product, and stays first for the burst order.
                    nodes.push(Node { op: Operation::Gemm(g), after: mme_after });
                    readers.push(nid);
                    w1_mme.push(nid);
                }
                prev_readers.insert(bank.address(), readers);
            }
        }

        let l_relu = if p_w1 == 1 {
            let h0 = h_bufs_m[0].ok_or("missing h0")?;
            launcher.launch(
                K::NcRelu2,
                &[(h0, &[d_exp, kr]), (act_buf_m, &[d_exp, kr])],
                &[cfg.clamp_scale.to_bits()],
                space_2d(d_exp / 128, kr)?,
            )?
        } else {
            let h0 = h_bufs_m[0].ok_or("missing h0")?;
            let h1 = h_bufs_m[1].ok_or("missing h1")?;
            launcher.launch(
                K::NcRelu2P2,
                &[(h0, &[hp1, kr]), (h1, &[hp1, kr]), (act_buf_m, &[d_exp, kr])],
                &[cfg.clamp_scale.to_bits()],
                space_2d(d_exp / 128, kr)?,
            )?
        };
        let n_relu = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l_relu), after: w1_mme });

        let mut w2_mme = Vec::with_capacity((p_w2 * kr) as usize);
        for q in 0..p_w2 {
            let p_q = w2_flags | p_w2 | ((q + 1) << 16);
            for wi in 0..n_waves {
                let bank = banks[bank_parity & 1];
                bank_parity += 1;
                let bank_w2 = bank
                    .subspan(0, u64::from(w_exp) * w2_piece_bytes)
                    .map_err(|err| format!("batched mtp bank_w2: {err}"))?;
                let who_w = who_m
                    .subspan(u64::from(wi) * 128, u64::from(w_exp) * 4)
                    .map_err(|err| format!("batched mtp who_w2: {err}"))?;
                let l_deq = launcher.launch(
                    K::Mxfp4DeqSel,
                    &[
                        (w2_lo, &[256, d_exp / 2, nt2, e2_lo]),
                        (w2_hi, &[256, d_exp / 2, nt2, e2_hi]),
                        (w.w2_scales, &[256, nblk2, nt2, e]),
                        (who_w, &[w_exp]),
                        (bank_w2, &[hp2, d_exp, w_exp, 1]),
                    ],
                    &[p_q],
                    space_3d_balanced(nt2 / p_w2, w_exp, nblk2)?,
                )?;
                let n_deq = nodes.len();
                let mut after_deq = prev_readers.remove(&bank.address()).unwrap_or_default();
                after_deq.push(n_plan);
                nodes.push(Node { op: Operation::Tpc(l_deq), after: dedup_after(after_deq) });

                let mut readers = Vec::with_capacity(w_exp as usize);
                for u in 0..w_exp {
                    let s_idx = wi * w_exp + u;
                    let a_sub = act_buf_m
                        .subspan(u64::from(s_idx) * act_row_bytes, act_row_bytes)
                        .map_err(|err| format!("batched mtp w2 a_sub: {err}"))?;
                    let b_sub = bank_w2
                        .subspan(u64::from(u) * w2_piece_bytes, w2_piece_bytes)
                        .map_err(|err| format!("batched mtp w2 b_sub: {err}"))?;
                    let c_sub = yb_m
                        .subspan(
                            u64::from(q) * yb_piece_bytes + u64::from(s_idx) * yb_row_bytes,
                            yb_row_bytes,
                        )
                        .map_err(|err| format!("batched mtp w2 c_sub: {err}"))?;
                    let g = Gemm::bf16(
                        1,
                        d_exp,
                        hp2,
                        Bf16Matrix::new(a_sub.address(), a_sub.bytes(), d_exp),
                        Bf16Matrix::new(b_sub.address(), b_sub.bytes(), hp2),
                        Bf16Matrix::new(c_sub.address(), c_sub.bytes(), hp2),
                    )
                    .map_err(|err| format!("batched mtp w2 Gemm(1,{d_exp},{hp2}): {err:?}"))?;
                    let nid = nodes.len();
                    nodes.push(Node { op: Operation::Gemm(g), after: vec![n_deq, n_relu] });
                    readers.push(nid);
                    w2_mme.push(nid);
                    last_w2_mme = Some(nid);
                }
                prev_readers.insert(bank.address(), readers);
            }
        }

        let l_comb = launcher.launch(
            K::DirectMcombPieces,
            &[
                (yb_m, &[hp2, kr, p_w2]),
                (pos_m, &[kr, 1]),
                (rw_m, &[kr, 1]),
                (y_lat_m, &[d_lat, 1]),
            ],
            &[kr],
            space_1d(1)?,
        )?;
        let n_comb = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l_comb), after: w2_mme });
        all_comb.push(n_comb);
    }

    // 3. Shared latent norm + `up_proj_w` + shared expert (`shared_w1`, `shared_w2`) + residuals
    //    executed ONCE across all `M` packed rows.
    let l_lnorm = launcher.launch(
        K::GaRmsNorm,
        &[(y_lat, &[d_lat, rows]), (w.latent_norm_w, &[d_lat]), (y_lat_norm, &[d_lat, rows])],
        &[cfg.norm_eps.to_bits()],
        space_1d(rows)?,
    )?;
    let n_lnorm = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_lnorm), after: all_comb });
    let n_up = match up_tmp {
        None => emit_bf16_nk_rows(rows, d_lat, d, [y_lat_norm, w.up_proj_w, u_routed], &[n_lnorm], nodes)?,
        Some([x_fp8, x_scale, raw]) => {
            let scale = w.up_proj_scale.ok_or("batched FP8 mtp moe missing up_proj_scale")?;
            emit_fp8_linear_bf16(
                launcher, rows, d_lat, d, y_lat_norm, w.up_proj_w, scale, x_fp8, x_scale, raw, u_routed,
                &[n_lnorm], nodes,
            )?
        }
    };

    let l_sh_rn = launcher.launch(
        K::GaRmsNorm,
        &[(x_post_attn, &[d, rows]), (w.ffn_norm_w, &[d]), (h_shared, &[d, rows])],
        &[cfg.norm_eps.to_bits()],
        space_1d(rows)?,
    )?;
    let n_sh_rn = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_sh_rn), after: dedup_after(after_post_attn.to_vec()) });

    let n_sh2 = if let (Some([x_fp8, x_scale, raw]), Some(sh_sa)) = (shared_tmp, sh_sa) {
        emit_shared_fp8_bf16(
            launcher,
            d,
            d_sh,
            cfg.clamp_scale,
            h_shared,
            w.shared_w1,
            w.shared_w1_scale.ok_or("batched FP8 mtp moe missing shared_w1_scale")?,
            w.shared_w2,
            w.shared_w2_scale.ok_or("batched FP8 mtp moe missing shared_w2_scale")?,
            x_fp8,
            x_scale,
            sh_h,
            sh_a,
            sh_sa,
            raw,
            u_shared,
            rows,
            &[n_sh_rn],
            last_w2_mme.as_slice(),
            nodes,
        )?
    } else {
        let mut sh1_deps = vec![n_sh_rn];
        sh1_deps.extend(last_w2_mme);
        let n_sh1 = emit_bf16_nk_rows(rows, d, d_sh, [h_shared, w.shared_w1, sh_h], &dedup_after(sh1_deps), nodes)?;
        let l_act = launcher.launch(
            K::NcRelu2,
            &[(sh_h, &[d_sh, rows]), (sh_a, &[d_sh, rows])],
            &[cfg.clamp_scale.to_bits()],
            space_2d(d_sh / 128, rows)?,
        )?;
        let n_act = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l_act), after: n_sh1 });
        emit_bf16_nk_rows(rows, d_sh, d, [sh_a, w.shared_w2, u_shared], &[n_act], nodes)?
    };

    let flat = d.checked_mul(rows).ok_or("batched mtp moe flat size overflow")?;
    let mut s_deps = n_up;
    s_deps.extend(n_sh2);
    let l_sum = launcher.launch(
        K::Bf16Add,
        &[(u_routed, &[flat]), (u_shared, &[flat]), (u_sum, &[flat])],
        &[],
        space_1d(flat / 128)?,
    )?;
    let n_sum = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_sum), after: dedup_after(s_deps) });

    let mut out_deps = after_post_attn.to_vec();
    out_deps.push(n_sum);
    let l_out = launcher.launch(
        K::Bf16Add,
        &[(x_post_attn, &[flat]), (u_sum, &[flat]), (x_out, &[flat])],
        &[],
        space_1d(flat / 128)?,
    )?;
    let n_out = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_out), after: dedup_after(out_deps) });
    Ok(n_out)
}

/// Emits one complete batched MTP draft depth (`rows = M ∈ 2..=4`) into `(nodes, reuse, seen)`.
///
/// Returns `(tok_out_tails, h_out_tail)` for chaining depth `d -> d + 1`.
#[allow(clippy::too_many_arguments)]
fn emit_batched_mtp_step_into<L: PinnedLauncher>(
    launcher: &L,
    spec: &NemoChonkSpec,
    arena: &StageArenaPlan,
    arena_base: Span,
    sram_arena: Option<Span>,
    mtp_scales_normal: &[[bool; 2]],
    bound_lanes: &[BoundLaneState],
    mtp_geom: DsaGeometry,
    mtp_moe_cfgs: &[MtpMoeConfig],
    mtp_v2_weights: &[(MtpMoeWeightSpans, V2Fp8WeightSpans)],
    key: &MtpBatchKey,
    ctrl: &MtpBatchCtrlLayout,
    step_d: usize,
    step_work: Span,
    prev_tok_tails: &[Option<usize>],
    prev_h_tail: Option<usize>,
    is_identity_map: bool,
    nodes: &mut Vec<Node>,
    reuse: &mut Vec<Span>,
    seen: &mut BTreeSet<(u64, u64)>,
    on_pinned: &mut impl FnMut(&Pinned) -> Result<(), String>,
) -> Result<(Vec<Option<usize>>, Option<usize>), String> {
    let count = key.count();
    let rows = count as u32;
    let (msl, mp) = arena
        .mtp
        .as_ref()
        .ok_or("plan_cached_mtp_batch_program requires MTP on stage")?;
    let emb_span = arena
        .tok_embeddings
        .ok_or("plan_cached_mtp_batch_program requires tok_embeddings on stage")?
        .bind(arena_base)?;
    let mtp_base = msl.bind(arena_base)?;
    let mut mw = mp.bind(mtp_base)?;
    if arena.formats.lbf16_drafter {
        arena
            .packed
            .as_ref()
            .ok_or("missing packed drafter")?
            .logical_mtp(arena_base, &mut mw)?;
    }
    let d = spec.dim as u32;
    let vocab = spec.vocab_size as u32;
    let norm_eps = spec.norm_eps as f32;

    let s_h_in = if step_d == 0 {
        ctrl.s_draft_h0
    } else {
        ctrl.s_h_carry[step_d - 1]
    };
    let s_h_out = ctrl.s_h_carry[step_d];

    let mut sc = ScratchBump::new(step_work);
    let s_emb = sc.take(d, rows, 2)?;
    let s_e_n = sc.take(d, rows, 2)?;
    let s_h_n = sc.take(d, rows, 2)?;
    let s_cat = sc.take(2 * d, rows, 2)?;
    let s_r0 = sc.take(d, rows, 2)?;
    let s_h_attn = sc.take(d, rows, 2)?;
    let s_attn_out = sc.take(d, rows, 2)?;
    let s_r1 = sc.take(d, rows, 2)?;
    let s_r2 = sc.take(d, rows, 2)?;
    let layer_work = sc.remaining_span()?;

    // 1. Token embedding + shared RMSNorm(e) + RMSNorm(h) + direct_row_cat + mtp.linear (`M` rows).
    //    Depth 0 gathers all `M` contiguous anchor tokens in one `K::Embed(M)`; depths >= 1 gather
    //    each lane's own cache-line-aligned `s_draft_tok_out[step_d - 1][m]` into row `m` of `s_emb`.
    let emb_tails: Vec<usize> = if step_d == 0 {
        let l_emb = launcher.launch(
            K::Embed,
            &[(emb_span, &[d, vocab]), (ctrl.s_draft_tok0, &[rows]), (s_emb, &[d, rows])],
            &[],
            space_1d(rows)?,
        )?;
        let n_emb = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l_emb), after: Vec::new() });
        vec![n_emb]
    } else {
        let mut tails = Vec::with_capacity(count);
        for m in 0..count {
            let s_emb_m = row_slice(s_emb, m, u64::from(d) * 2, "mtp_batch s_emb")?;
            let l_emb = launcher.launch(
                K::Embed,
                &[
                    (emb_span, &[d, vocab]),
                    (ctrl.s_draft_tok_out[step_d - 1][m], &[1]),
                    (s_emb_m, &[d, 1]),
                ],
                &[],
                space_1d(1)?,
            )?;
            let after: Vec<usize> = prev_tok_tails[m].into_iter().collect();
            let idx = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_emb), after });
            tails.push(idx);
        }
        tails
    };

    let l_en = launcher.launch(
        K::GaRmsNorm,
        &[(s_emb, &[d, rows]), (mw.norm_e, &[d]), (s_e_n, &[d, rows])],
        &[norm_eps.to_bits()],
        space_1d(rows)?,
    )?;
    let n_en = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_en), after: emb_tails });

    let hn_after: Vec<usize> = prev_h_tail.into_iter().collect();
    let l_hn = launcher.launch(
        K::GaRmsNorm,
        &[(s_h_in, &[d, rows]), (mw.norm_h, &[d]), (s_h_n, &[d, rows])],
        &[norm_eps.to_bits()],
        space_1d(rows)?,
    )?;
    let n_hn = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_hn), after: hn_after });

    let p_cat = pinned_row_cat(d, rows)?;
    on_pinned(&p_cat)?;
    let t_cat = [
        Tensor::dense(s_e_n, &[d, rows]).map_err(|e| e.to_string())?,
        Tensor::dense(s_h_n, &[d, rows]).map_err(|e| e.to_string())?,
        Tensor::dense(s_cat, &[2 * d, rows]).map_err(|e| e.to_string())?,
    ];
    let l_cat = launcher.launch_pinned(&p_cat, &t_cat, &[])?;
    let n_cat = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_cat), after: vec![n_en, n_hn] });

    let mut l_sc = ScratchBump::new(layer_work);
    let mut cur_after = emit_row_projections_bump(
        launcher, mp.proj_precision, rows, 2 * d, s_cat, &[(d, mw.linear, mw.linear_scale, s_r0)],
        &[n_cat], &mut l_sc, nodes,
    )?;
    let mut cur_x = s_r0;

    // 2. Each MTP layer: shared projections across all `M` packed rows, per-lane stateful
    //    `lower_idx_prep + decode_indexer_scan + lower_sparse_attention`, shared `wo` + MoE.
    for (li, (_l_slice, l_plan)) in mp.layers.iter().enumerate() {
        let lw = &mw.layers[li];
        let h_q = mtp_geom.q_heads;
        let h_idx = mtp_geom.idx_heads;
        let block_in_tails = cur_after.clone();

        let l_an = launcher.launch(
            K::GaRmsNorm,
            &[(cur_x, &[d, rows]), (lw.attn.mixer_norm_w, &[d]), (s_h_attn, &[d, rows])],
            &[norm_eps.to_bits()],
            space_1d(rows)?,
        )?;
        let n_an = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l_an), after: cur_after });

        let idx_p = l_plan
            .attn
            .indexer
            .as_ref()
            .ok_or("MTP Sparse MQA missing IndexerWeightsPlan")?;
        let idx_w = lw
            .attn
            .indexer
            .ok_or("MTP Sparse MQA missing IndexerWeightSpans")?;

        // Shared Lightning Indexer + Q/K/V input projections across all `M` packed rows ONCE!
        let s_qin = l_sc.take(d, rows, 2)?;
        let s_iq_raw = l_sc.take(h_idx * DSA_IDX_HEAD_DIM, rows, 2)?;
        let s_ik_raw = l_sc.take(DSA_IDX_HEAD_DIM, rows, 2)?;
        let s_iw_raw = l_sc.take(idx_p.weights_proj_pad_rows, rows, 2)?;
        let s_q = l_sc.take(h_q * DSA_HEAD_DIM, rows, 2)?;
        let s_ki = l_sc.take(DSA_HEAD_DIM, rows, 2)?;
        let s_vi = l_sc.take(DSA_HEAD_DIM, rows, 2)?;
        let s_ao = l_sc.take(h_q * DSA_HEAD_DIM, rows, 2)?;

        let ln_step = lower_layernorm(
            mtp_geom,
            rows,
            s_h_attn,
            idx_w.q_input_norm_w,
            idx_w.q_input_norm_b,
            s_qin,
        )
        .map_err(|e| e.to_string())?;
        let n_ln = match &ln_step {
            DsaStep::Product(op) => {
                let idx = nodes.len();
                nodes.push(Node { op: op.clone(), after: vec![n_an] });
                idx
            }
            DsaStep::Kernel(pin, tensors, scalars) => {
                on_pinned(pin)?;
                let idx = nodes.len();
                nodes.push(Node {
                    op: Operation::Tpc(launcher.launch_pinned(pin, tensors, scalars)?),
                    after: vec![n_an],
                });
                idx
            }
        };

        let mut idx_proj_tails = Vec::new();
        idx_proj_tails.extend(emit_bf16_nk_rows(rows, d, h_idx * DSA_IDX_HEAD_DIM, [s_qin, idx_w.wq_b, s_iq_raw], &[n_ln], nodes)?);
        idx_proj_tails.extend(emit_bf16_nk_rows(rows, d, DSA_IDX_HEAD_DIM, [s_h_attn, idx_w.wk, s_ik_raw], &[n_an], nodes)?);
        idx_proj_tails.extend(emit_bf16_nk_rows(rows, d, idx_p.weights_proj_pad_rows, [s_h_attn, idx_w.weights_proj_pad, s_iw_raw], &[n_an], nodes)?);

        let qkv_projs = [
            (h_q * DSA_HEAD_DIM, lw.attn.wq, lw.attn.wq_scale, s_q),
            (DSA_HEAD_DIM, lw.attn.wk, lw.attn.wk_scale, s_ki),
            (DSA_HEAD_DIM, lw.attn.wv, lw.attn.wv_scale, s_vi),
        ];
        let qkv_tails = emit_row_projections_bump(
            launcher, l_plan.attn.proj_precision, rows, d, s_h_attn, &qkv_projs, &[n_an], &mut l_sc, nodes,
        )?;

        // Stateful per-lane indexer prep, indexer scan, and sparse attention (`m = 0..M`).
        let q_el = if mtp_geom.is_fp8_indexer() { 1u64 } else { 2u64 };
        let mut all_attn_tails = Vec::with_capacity(count);
        for (m, lane_key) in key.active().iter().enumerate() {
            let cache = bound_lanes[m].mtp[li].cache;
            let idx_k_cache = cache
                .idx_k_cache
                .ok_or("MTP Sparse MQA missing idx_k_cache")?;
            let active_keys = lane_key.ctx_bucket.min(cache.max_len);
            let s_cur_m = ctrl.s_draft_cur_4[step_d][m];

            let s_iq_raw_m = row_slice(s_iq_raw, m, u64::from(h_idx * DSA_IDX_HEAD_DIM) * 2, "s_iq_raw")?;
            let s_ik_raw_m = row_slice(s_ik_raw, m, u64::from(DSA_IDX_HEAD_DIM) * 2, "s_ik_raw")?;
            let s_iw_raw_m = row_slice(s_iw_raw, m, u64::from(idx_p.weights_proj_pad_rows) * 2, "s_iw_raw")?;
            let s_q_m = row_slice(s_q, m, u64::from(h_q * DSA_HEAD_DIM) * 2, "s_q")?;
            let s_ki_m = row_slice(s_ki, m, u64::from(DSA_HEAD_DIM) * 2, "s_ki")?;
            let s_vi_m = row_slice(s_vi, m, u64::from(DSA_HEAD_DIM) * 2, "s_vi")?;
            let s_ao_m = row_slice(s_ao, m, u64::from(h_q * DSA_HEAD_DIM) * 2, "s_ao")?;

            let s_iq_m = l_sc.take(DSA_IDX_HEAD_DIM, h_idx, q_el)?;
            let s_weff_m = l_sc.take(64, 1, 4)?;
            let s_opos_m = l_sc.take(mtp_geom.topk, 1, 4)?;

            let idx_prep_step = lower_idx_prep(
                mtp_geom,
                1,
                idx_p.weights_proj_pad_rows,
                cache.max_len,
                0,
                s_iq_raw_m,
                s_ik_raw_m,
                s_iw_raw_m,
                idx_w.k_norm_w,
                idx_w.k_norm_b,
                s_cur_m,
                s_iq_m,
                s_weff_m,
                idx_k_cache,
                cache.idx_k_scale,
            )
            .map_err(|e| e.to_string())?;
            push_unique_span(reuse, seen, idx_k_cache);
            if let Some(iks) = cache.idx_k_scale {
                push_unique_span(reuse, seen, iks);
            }
            let n_idx_prep = match &idx_prep_step {
                DsaStep::Product(op) => {
                    let idx = nodes.len();
                    nodes.push(Node { op: op.clone(), after: idx_proj_tails.clone() });
                    idx
                }
                DsaStep::Kernel(pin, tensors, scalars) => {
                    on_pinned(pin)?;
                    let idx = nodes.len();
                    nodes.push(Node {
                        op: Operation::Tpc(launcher.launch_pinned(pin, tensors, scalars)?),
                        after: idx_proj_tails.clone(),
                    });
                    idx
                }
            };

            push_unique_span(reuse, seen, s_opos_m);
            let scan_steps = decode_indexer_scan(
                mtp_geom,
                1,
                active_keys,
                mtp_geom.decode_raw_bf16(active_keys),
                s_iq_m,
                s_weff_m,
                cache,
                s_cur_m,
                s_opos_m,
                &mut l_sc,
                |span| push_unique_span(reuse, seen, span),
            )?;
            let lane_after = if mtp_geom.decode_idx_fastpath {
                append_dsa_steps_dataflow(
                    launcher,
                    &scan_steps,
                    &[n_idx_prep],
                    &[],
                    nodes,
                    &mut *on_pinned,
                )?
            } else {
                let mut cur = vec![n_idx_prep];
                for step in &scan_steps {
                    let op = match step {
                        DsaStep::Product(op) => op.clone(),
                        DsaStep::Kernel(pin, tensors, scalars) => {
                            on_pinned(pin)?;
                            Operation::Tpc(launcher.launch_pinned(pin, tensors, scalars)?)
                        }
                    };
                    let idx = nodes.len();
                    nodes.push(Node { op, after: cur });
                    cur = vec![idx];
                }
                cur
            };

            let need_attn = DsaAttnDecodeWork::bytes_needed(mtp_geom, 1);
            let attn_work = DsaAttnDecodeWork::bind(l_sc.alloc(need_attn)?, mtp_geom, 1)
                .map_err(|e| e.to_string())?;
            push_unique_span(reuse, seen, cache.k_cache);
            push_unique_span(reuse, seen, cache.v_cache);
            if let Some(kvs) = cache.kv_scale {
                push_unique_span(reuse, seen, kvs);
            }
            let attn_steps = lower_sparse_attention_decode(
                mtp_geom,
                1,
                0,
                s_q_m,
                s_ki_m,
                s_vi_m,
                &cache,
                s_cur_m,
                s_opos_m,
                &attn_work,
                s_ao_m,
            )
            .map_err(|e| e.to_string())?;
            let mut attn_after = qkv_tails.clone();
            attn_after.extend(lane_after);
            let mut attn_after = dedup_after(attn_after);
            for step in &attn_steps {
                let op = match step {
                    DsaStep::Product(op) => op.clone(),
                    DsaStep::Kernel(pin, tensors, scalars) => {
                        on_pinned(pin)?;
                        Operation::Tpc(launcher.launch_pinned(pin, tensors, scalars)?)
                    }
                };
                let idx = nodes.len();
                nodes.push(Node { op, after: attn_after });
                attn_after = vec![idx];
            }
            all_attn_tails.extend(attn_after);
        }

        // Shared `wo` (`M` rows) + residual add + batched MTP MoE (`M` rows).
        let wo_tails = emit_row_projections_bump(
            launcher, l_plan.attn.proj_precision, rows, h_q * DSA_HEAD_DIM, s_ao,
            &[(d, lw.attn.wo, lw.attn.wo_scale, s_attn_out)], &dedup_after(all_attn_tails), &mut l_sc, nodes,
        )?;
        let flat_n = d.checked_mul(rows).ok_or("MTP batch Bf16Add overflow")?;
        let l_add = launcher.launch(
            K::Bf16Add,
            &[(cur_x, &[flat_n]), (s_attn_out, &[flat_n]), (s_r1, &[flat_n])],
            &[],
            space_1d(flat_n / 128)?,
        )?;
        let n_add = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l_add), after: wo_tails });

        let moe_cfg = &mtp_moe_cfgs[li];
        let moe_tail = if let Some((v2_mw, v2_sp)) = mtp_v2_weights.get(li) {
            let need = WideMtpSchedule::v2_inline_scratch_bytes(moe_cfg, rows, sram_arena, v2_sp.d_exp_live)?;
            let s_moe_scratch = l_sc.alloc(need)?;
            let mut inline_reuse = Vec::new();
            let tail = WideMtpSchedule::emit_v2_fp8_inline(
                launcher,
                moe_cfg,
                v2_mw,
                v2_sp,
                sram_arena,
                s_moe_scratch,
                rows,
                cur_x,
                s_r1,
                s_r2,
                &block_in_tails,
                &[n_add],
                nodes,
                &mut inline_reuse,
            )?;
            for sp in inline_reuse {
                push_unique_span(reuse, seen, sp);
            }
            tail
        } else if let Some(sram) = sram_arena {
            let scales_normal = mtp_scales_normal.get(li).copied().unwrap_or([false, false]);
            emit_batched_bf16_sram_mtp_moe_inline(
                launcher,
                moe_cfg,
                &lw.moe,
                sram,
                &mut l_sc,
                scales_normal,
                rows,
                cur_x,
                s_r1,
                s_r2,
                &block_in_tails,
                &[n_add],
                nodes,
                reuse,
                seen,
            )?
        } else {
            let moe_sc = MtpMoeScratchLayout::plan(moe_cfg, rows)?;
            let s_moe_scratch = l_sc.alloc(moe_sc.total_bytes)?;
            emit_mtp_moe(
                launcher,
                moe_cfg,
                &lw.moe,
                cur_x,
                s_r1,
                s_r2,
                s_moe_scratch,
                rows,
                &block_in_tails,
                &[n_add],
                nodes,
            )?
        };
        cur_after = vec![moe_tail];
        cur_x = s_r2;
    }

    // 3. Shared LM head (`M` packed rows) + per-lane on-card coupled Gumbel-max / greedy sampler
    //    writing lane `m`'s picked full-vocab ID into its own cache line `ctrl.s_draft_tok_out[step_d][m]`.
    let mut launch_and_track = |p: &Pinned, ts: &[Tensor], scs: &[u32]| {
        on_pinned(p)?;
        launcher.launch_pinned(p, ts, scs)
    };
    // The FP8 readout in use, if any: the drafter's own, or the target's when that one is FP8.
    let fp8_head = match key.head_mode {
        MtpDraftHeadMode::Grouped => None,
        MtpDraftHeadMode::ShortlistFp8 | MtpDraftHeadMode::FullFp8 => {
            let ds = mw
                .draft_shortlist
                .ok_or("MTP batch FP8 draft head requested without resident draft_shortlist")?;
            let v_use = if key.head_mode == MtpDraftHeadMode::ShortlistFp8 {
                ds.shortlist_vocab
            } else {
                ds.resident_vocab
            };
            Some((v_use, ds.w_fp8, ds.w_scale, (!is_identity_map).then_some(ds.vocab_map)))
        }
        MtpDraftHeadMode::FullBf16 => {
            let (hsl, hp) = arena
                .head
                .as_ref()
                .ok_or("MTP batch DraftChain(FullBf16) requires LM head on stage")?;
            let hw = hp.bind(hsl.bind(arena_base)?)?;
            match hp.precision {
                DensePrecision::Bf16 => None,
                DensePrecision::Fp8 => {
                    let scale = hw.output_w_scale.ok_or("FP8 target LM head missing output_w_scale")?;
                    Some((hp.vocab_size, hw.output_w, scale, None))
                }
            }
        }
    };
    let mut tok_tails = vec![None; count];
    let h_tail = match key.head_mode {
        MtpDraftHeadMode::Grouped => {
            let head = mw
                .draft_groups
                .ok_or("MTP batch grouped draft head requested without its tables")?;
            let fp8_h_bytes = (u64::from(d) * u64::from(rows)).next_multiple_of(CACHE_LINE);
            let scale_bytes = (64 * u64::from(rows) * 4).next_multiple_of(CACHE_LINE);
            let s_h_fp8 = l_sc.alloc(fp8_h_bytes)?;
            let s_h_scale = l_sc.alloc(scale_bytes)?;
            let l_norm = launch_and_track(
                &pinned_draft_rmsnorm_fp8(rows)?,
                &[
                    Tensor::dense(cur_x, &[d, rows]).map_err(|e| e.to_string())?,
                    Tensor::dense(mw.norm, &[d]).map_err(|e| e.to_string())?,
                    Tensor::dense(s_h_out, &[d, rows]).map_err(|e| e.to_string())?,
                    Tensor::dense(s_h_fp8, &[d, rows]).map_err(|e| e.to_string())?,
                    Tensor::dense(s_h_scale, &[64, rows]).map_err(|e| e.to_string())?,
                ],
                &[norm_eps.to_bits()],
            )?;
            let n_norm = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_norm), after: cur_after });
            for (m, lane_key) in key.active().iter().enumerate() {
                let s_h_fp8_m = row_slice(s_h_fp8, m, u64::from(d), "grouped s_h_fp8")?;
                let s_h_scale_m = row_slice(s_h_scale, m, 64 * 4, "grouped s_h_scale")?;
                let s_work_m = l_sc.alloc(groups::scratch_bytes(head.shape, lane_key.searched)?)?;
                let mut samp_reuse = Vec::new();
                let n_fin = groups::emit(
                    &head,
                    [s_h_fp8_m, s_h_scale_m],
                    ctrl.s_draft_recent[m],
                    ctrl.s_draft_samp_ctrl[m],
                    ctrl.s_draft_tok_out[step_d][m],
                    s_work_m,
                    step_d as u32,
                    1,
                    lane_key.searched,
                    &[n_norm],
                    nodes,
                    &mut samp_reuse,
                    &mut launch_and_track,
                )?;
                for sp in samp_reuse {
                    push_unique_span(reuse, seen, sp);
                }
                tok_tails[m] = Some(n_fin);
            }
            Some(n_norm)
        }
        _ if fp8_head.is_some() => {
            let (v_use, head_w, head_scale, head_map) =
                fp8_head.ok_or("MTP batch FP8 draft head vanished")?;
            let fp8_h_bytes = (u64::from(d) * u64::from(rows)).next_multiple_of(CACHE_LINE);
            let scale_bytes = (64 * u64::from(rows) * 4).next_multiple_of(CACHE_LINE);
            let raw_bytes = (u64::from(v_use) * u64::from(rows) * 2).next_multiple_of(CACHE_LINE);
            let s_h_fp8 = l_sc.alloc(fp8_h_bytes)?;
            let s_h_scale = l_sc.alloc(scale_bytes)?;
            let s_raw_logits = l_sc.alloc(raw_bytes)?;

            let p_norm = pinned_draft_rmsnorm_fp8(rows)?;
            let t_norm = [
                Tensor::dense(cur_x, &[d, rows]).map_err(|e| e.to_string())?,
                Tensor::dense(mw.norm, &[d]).map_err(|e| e.to_string())?,
                Tensor::dense(s_h_out, &[d, rows]).map_err(|e| e.to_string())?,
                Tensor::dense(s_h_fp8, &[d, rows]).map_err(|e| e.to_string())?,
                Tensor::dense(s_h_scale, &[64, rows]).map_err(|e| e.to_string())?,
            ];
            let l_norm = launch_and_track(&p_norm, &t_norm, &[norm_eps.to_bits()])?;
            let n_norm = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_norm), after: cur_after });

            let w_fp8_use = head_w
                .subspan(0, u64::from(v_use) * u64::from(d))
                .map_err(|e| format!("MTP batch w_fp8 subspan: {e}"))?;
            let w_scale_use = head_scale
                .subspan(0, u64::from(v_use) * 2)
                .map_err(|e| format!("MTP batch w_scale subspan: {e}"))?;
            let vmap_opt = head_map
                .map(|map| map.subspan(0, u64::from(v_use) * 4))
                .transpose()
                .map_err(|e| format!("MTP batch vocab_map subspan: {e}"))?;
            // Single shared FP8 GEMM reads `w_fp8` ONCE across all `M` packed lanes!
            let head_tails = emit_fp8_nk_rows(
                rows,
                d,
                v_use,
                [s_h_fp8, w_fp8_use, s_raw_logits],
                &[n_norm],
                nodes,
            )?;
            for (m, lane_key) in key.active().iter().enumerate() {
                let s_raw_m = row_slice(s_raw_logits, m, u64::from(v_use) * 2, "fp8 s_raw_logits")?;
                let s_h_scale_m = row_slice(s_h_scale, m, 64 * 4, "fp8 s_h_scale")?;
                let samp_bytes = draft_sampler_scratch_bytes(v_use, 1, true, lane_key.searched)?;
                let s_samp_work = l_sc.alloc(samp_bytes)?;
                let mut samp_reuse = Vec::new();
                let n_fin = emit_draft_sample_nodes(
                    v_use,
                    1,
                    s_raw_m,
                    Some(DraftScaleSpans {
                        w_scale: w_scale_use,
                        act_scale: s_h_scale_m,
                    }),
                    vmap_opt,
                    ctrl.s_draft_samp_ctrl[m],
                    ctrl.s_draft_tok_out[step_d][m],
                    s_samp_work,
                    step_d as u32,
                    1,
                    lane_key.searched,
                    &head_tails,
                    nodes,
                    &mut samp_reuse,
                    &mut launch_and_track,
                )?;
                for sp in samp_reuse {
                    push_unique_span(reuse, seen, sp);
                }
                tok_tails[m] = Some(n_fin);
            }
            Some(n_norm)
        }
        _ => {
            let (hsl, hp) = arena
                .head
                .as_ref()
                .ok_or("MTP batch DraftChain(FullBf16) requires LM head on stage")?;
            let hw = hp.bind(hsl.bind(arena_base)?)?;
            let l_n = launcher.launch(
                K::GaRmsNorm,
                &[(cur_x, &[d, rows]), (mw.norm, &[d]), (s_h_out, &[d, rows])],
                &[norm_eps.to_bits()],
                space_1d(rows)?,
            )?;
            let n_norm = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_n), after: cur_after });

            let raw_bytes =
                (u64::from(hp.vocab_size) * u64::from(rows) * 2).next_multiple_of(CACHE_LINE);
            let s_raw_logits = l_sc.alloc(raw_bytes)?;
            // Single shared BF16 GEMM reads 2.95 GB `output.weight` ONCE across all `M` lanes!
            let head_tails = emit_bf16_nk_rows(
                rows,
                hp.dim,
                hp.vocab_size,
                [
                    s_h_out,
                    if arena.formats.lbf16_head {
                        arena
                            .packed
                            .as_ref()
                            .ok_or("missing packed head")?
                            .logical(arena_base, hw.output_w)?
                    } else {
                        hw.output_w
                    },
                    s_raw_logits,
                ],
                &[n_norm],
                nodes,
            )?;
            for (m, lane_key) in key.active().iter().enumerate() {
                let s_raw_m = row_slice(
                    s_raw_logits,
                    m,
                    u64::from(hp.vocab_size) * 2,
                    "bf16 s_raw_logits",
                )?;
                let samp_bytes =
                    draft_sampler_scratch_bytes(hp.vocab_size, 1, false, lane_key.searched)?;
                let s_samp_work = l_sc.alloc(samp_bytes)?;
                let mut samp_reuse = Vec::new();
                let n_fin = emit_draft_sample_nodes(
                    hp.vocab_size,
                    1,
                    s_raw_m,
                    None,
                    None,
                    ctrl.s_draft_samp_ctrl[m],
                    ctrl.s_draft_tok_out[step_d][m],
                    s_samp_work,
                    step_d as u32,
                    1,
                    lane_key.searched,
                    &head_tails,
                    nodes,
                    &mut samp_reuse,
                    &mut launch_and_track,
                )?;
                for sp in samp_reuse {
                    push_unique_span(reuse, seen, sp);
                }
                tok_tails[m] = Some(n_fin);
            }
            Some(n_norm)
        }
    };

    Ok((tok_tails, h_tail))
}

/// Maximum logical nodes admitted by `g2cf_exec::Dag::with_tiled_reuse` in one prepared DAG.
const MAX_BATCH_DAG_NODES: usize = 4096;

/// Plans one batched Stage-3 `DraftChain(depth)` (`M ∈ 2..=4`) completely offline without opening
/// a card.
///
/// Prefers **ONE single unified `PreparedDag`** covering all `depth` autoregressive steps using
/// disjoint per-depth `step_work` slices (always achieved on standard 4-card Flash-422B arenas).
/// When an arena's scratch is too tight to partition into `depth` disjoint slices (or if the
/// combined graph would exceed [`MAX_BATCH_DAG_NODES`]), automatically falls back to `depth`
/// sequential `Plain` units reusing the full `ctrl.work_base` while keeping all intermediate
/// carry hidden states and picked tokens resident on-card in `ctrl` (zero host round-trips).
// TODO(proof #1217): prove `bound_lanes.len() == key.count()`, every active lane index is
// valid and distinct, and either all `depth` steps occupy pairwise-disjoint `step_work` slices in
// one DAG (`nodes.len() <= MAX_BATCH_DAG_NODES`) or each depth runs as an independent sequential
// DAG over `ctrl.work_base` with carry spans strictly disjoint from `ctrl.work_base`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_cached_mtp_batch_program<L: PinnedLauncher>(
    launcher: &L,
    spec: &NemoChonkSpec,
    arena: &StageArenaPlan,
    arena_base: Span,
    sram_arena: Option<Span>,
    mtp_scales_normal: &[[bool; 2]],
    bound_lanes: &[BoundLaneState],
    mtp_geom: DsaGeometry,
    mtp_moe_cfgs: &[MtpMoeConfig],
    mtp_v2_weights: &[(MtpMoeWeightSpans, V2Fp8WeightSpans)],
    key: &MtpBatchKey,
    is_identity_map: bool,
    mut on_pinned: impl FnMut(&Pinned) -> Result<(), String>,
) -> Result<PlannedMtpBatchProgram, String> {
    let count = key.count();
    let n_layers = arena.mtp.as_ref().map_or(0, |(_, mp)| mp.layers.len());
    if !mtp_v2_weights.is_empty() && mtp_v2_weights.len() != n_layers {
        return Err(format!("batched MTP: V2 weights of {} layers for {n_layers}", mtp_v2_weights.len()));
    }
    if bound_lanes.len() != count {
        return Err(format!(
            "plan_cached_mtp_batch_program bound_lanes len {} != key count {count}",
            bound_lanes.len()
        ));
    }
    let scratch_base = arena.scratch.bind(arena_base)?;
    let d = spec.dim as u32;
    let ctrl = MtpBatchCtrlLayout::allocate(scratch_base, d, count, key.depth)?;

    // Attempt 1: unified single-DAG plan with `depth` disjoint `step_work` slices.
    let per_step = (ctrl.work_base.bytes() / u64::from(key.depth)) & !(CACHE_LINE - 1);
    let single_res: Result<Option<JoinedNodeGroup>, String> = (|| {
        if per_step == 0 {
            return Ok(None);
        }
        let mut nodes: Vec<Node> = Vec::new();
        let mut reuse: Vec<Span> = Vec::new();
        let mut seen: BTreeSet<(u64, u64)> = BTreeSet::new();
        let mut prev_tok_tails = vec![None; count];
        let mut prev_h_tail: Option<usize> = None;
        for step_d in 0..(key.depth as usize) {
            let step_work = ctrl
                .work_base
                .subspan(u64::from(step_d as u32) * per_step, per_step)
                .map_err(|e| format!("MTP batch step_work[{step_d}]: {e}"))?;
            match emit_batched_mtp_step_into(
                launcher,
                spec,
                arena,
                arena_base,
                sram_arena,
                mtp_scales_normal,
                bound_lanes,
                mtp_geom,
                mtp_moe_cfgs,
                mtp_v2_weights,
                key,
                &ctrl,
                step_d,
                step_work,
                &prev_tok_tails,
                prev_h_tail,
                is_identity_map,
                &mut nodes,
                &mut reuse,
                &mut seen,
                &mut on_pinned,
            ) {
                Ok((tt, ht)) => {
                    prev_tok_tails = tt;
                    prev_h_tail = ht;
                }
                Err(e) if key.depth > 1 && e.contains("stage scratch overflow") => {
                    return Ok(None);
                }
                Err(e) => return Err(e),
            }
            if key.depth > 1 && nodes.len() > MAX_BATCH_DAG_NODES {
                return Ok(None);
            }
        }
        Ok(Some(JoinedNodeGroup {
            nodes,
            reuse,
            block_count: key.depth as usize,
        }))
    })();

    if let Some(grp) = single_res? {
        return Ok(PlannedMtpBatchProgram {
            ctrl,
            units: super::mtp_compile::lower_products(launcher, arena, arena_base, vec![MtpDecodeUnit::Plain(grp)])?,
        });
    }

    // Attempt 2 (tight scratch or >MAX_BATCH_DAG_NODES fallback): one independent `Plain` DAG per
    // depth reusing the full `ctrl.work_base`, with carry hidden states & tokens kept on-card.
    let mut units: Vec<MtpDecodeUnit> = Vec::with_capacity(key.depth as usize);
    let empty_tok_tails = vec![None; count];
    for step_d in 0..(key.depth as usize) {
        let mut nodes: Vec<Node> = Vec::new();
        let mut reuse: Vec<Span> = Vec::new();
        let mut seen: BTreeSet<(u64, u64)> = BTreeSet::new();
        let _ = emit_batched_mtp_step_into(
            launcher,
            spec,
            arena,
            arena_base,
            sram_arena,
            mtp_scales_normal,
            bound_lanes,
            mtp_geom,
            mtp_moe_cfgs,
            mtp_v2_weights,
            key,
            &ctrl,
            step_d,
            ctrl.work_base,
            &empty_tok_tails,
            None,
            is_identity_map,
            &mut nodes,
            &mut reuse,
            &mut seen,
            &mut on_pinned,
        )?;
        units.push(MtpDecodeUnit::Plain(JoinedNodeGroup {
            nodes,
            reuse,
            block_count: 1,
        }));
    }
    let units = super::mtp_compile::lower_products(launcher, arena, arena_base, units)?;
    Ok(PlannedMtpBatchProgram { ctrl, units })
}

/// Compiles and caches one batched Stage-3 `DraftChain(depth)` (`M ∈ 2..=4`) into `PreparedDag`(s)
/// stored inside `DirectStageBackend::mtp_cache` (1 unified `PreparedDag` on normal arenas).
#[allow(clippy::too_many_arguments)]
pub(in crate::engine::nemochonk::cards) fn compile_cached_mtp_batch_program(
    session: &mut DagSession,
    admission: Admission,
    order: StageOrder,
    bank: &mut KernelBank,
    sram_arena: Option<Span>,
    mtp_scales_normal: &[[bool; 2]],
    spec: &NemoChonkSpec,
    arena: &StageArenaPlan,
    arena_base: Span,
    bound_lanes: &[BoundLaneState],
    mtp_geom: DsaGeometry,
    mtp_moe_cfgs: &[MtpMoeConfig],
    mtp_v2_plans: &[V2Fp8MtpWeightsPlan],
    key: &MtpBatchKey,
    is_identity_map: bool,
) -> Result<CachedMtpProgram, PrepareError> {
    let mtp_v2_weights = bind_mtp_v2(arena, arena_base, mtp_v2_plans)?;
    let mut to_stage: Vec<(&'static str, KernelSpec<'static>)> = Vec::new();
    let mut staged_seen: BTreeSet<&'static str> = BTreeSet::new();

    let (batch_ctrl, unit_reuses) = {
        let probe = ProbeLauncher::new()?;
        let planned = plan_cached_mtp_batch_program(
            &probe,
            spec,
            arena,
            arena_base,
            sram_arena,
            mtp_scales_normal,
            bound_lanes,
            mtp_geom,
            mtp_moe_cfgs,
            &mtp_v2_weights,
            key,
            is_identity_map,
            |pin| {
                if staged_seen.insert(pin.file) {
                    to_stage.push((pin.file, pin.spec));
                }
                Ok(())
            },
        )?;
        let mut reuses: Vec<(usize, Vec<Span>)> = Vec::with_capacity(planned.units.len());
        for (ui, u) in planned.units.into_iter().enumerate() {
            match u {
                MtpDecodeUnit::Plain(grp) => {
                    reuses.push((ui, grp.reuse));
                }
                MtpDecodeUnit::WideMtp { .. } => {
                    return Err("internal: batched MTP plan expected Plain units only"
                        .to_string()
                        .into());
                }
            }
        }
        (planned.ctrl, reuses)
    };

    admission.check(unit_reuses.len() == 1)?;
    for (file, kspec) in to_stage {
        bank.stage_for_program(session, file, &kspec)?;
    }

    let bank_ref: &KernelBank = bank;
    let mut products = super::mtp_compile::BoundProducts::default();
    let mut dags = Vec::with_capacity(unit_reuses.len());
    for (ui, reuse_spans) in &unit_reuses {
        let ui = *ui;
        let mut bound = false;
        let dag = session
            .prepare_tiled_windows_reusing(reuse_spans, |b| {
                let launcher = BankLauncher { binder: b, bank: bank_ref };
                let nodes = products.take(unit_reuses.len(), ui, reuse_spans, || plan_cached_mtp_batch_program(
                    &launcher,
                    spec,
                    arena,
                    arena_base,
                    sram_arena,
                    mtp_scales_normal,
                    bound_lanes,
                    mtp_geom,
                    mtp_moe_cfgs,
                    &mtp_v2_weights,
                    key,
                    is_identity_map,
                    |_| Ok(()),
                ).map(|p| p.units))?;
                let nodes = b.with_tiled_reuse(nodes, reuse_spans)?;
                let nodes = order.for_mtp().issue(nodes)?;
                bound = true;
                Ok(nodes)
            })
            .map_err(|e| {
                admission.refused(
                    bound,
                    e,
                    &format!(
                        "prepare cached batched MTP M={} d={} {:?} unit {ui}",
                        key.count(),
                        key.depth,
                        key.head_mode
                    ),
                )
                .rolled_back(release(session, dags.drain(..)))
            })?;
        dags.push(dag);
    }

    Ok(CachedMtpProgram {
        ctrl: MtpProgramCtrl::Batch(batch_ctrl),
        dags,
    })
}

/// Splits `total` ready lanes into balanced batched chunk sizes in `2..=max_batch` (never leaving
/// a singleton tail when `total >= 2`: e.g. at `max_batch = 16`, `17 -> [15, 2]`, `18 -> [16, 2]`).
pub(crate) fn batch_chunk_sizes(total: usize, max_batch: usize) -> Vec<usize> {
    let max_batch = max_batch.max(MTP_BATCH_MIN_LANES);
    let mut out = Vec::new();
    let mut rem = total;
    while rem > 0 {
        let take = if rem <= max_batch {
            rem
        } else if rem == max_batch + 1 {
            // Avoid a singleton tail so both batches amortize fixed weights.
            rem - MTP_BATCH_MIN_LANES
        } else {
            max_batch
        };
        out.push(take);
        rem -= take;
    }
    out
}
