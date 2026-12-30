//! What names a prompt program, and the control memory and parts of one.

use super::mask::Mask;
use super::page_budget::DirectOffsets;
use crate::engine::{direct_close::both, direct_prefix::release};
use crate::engine::nemochonk::cards::decode_cache::{ExpertClass, MixerFormats};
use crate::engine::nemochonk::cards::direct_stage::ScratchBump;
use crate::engine::nemochonk::cards::residual_write::NextRead;
use crate::engine::nemochonk::cards::stage_loader::{
    FfnWeightsPlan, MixerWeightsPlan, StageBlockPlan,
};
use crate::engine::nemochonk::experts::dense::DenseFfnConfig;
use crate::engine::nemochonk::experts::moe::MoeBlockConfig;
use crate::engine::nemochonk::experts::weights::DensePrecision;
use crate::engine::nemochonk::recurrent::GDP_CHUNK_TOKENS;
use crate::engine::nemochonk::sparse::{DsaLayerCache, KeyReach};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::dag::Node,
    runtime::dag::{DagSession, PreparedDag},
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Default maximum cached wide-prefill stage programs per card.
pub(crate) const DEFAULT_PREFILL_CACHE_CAPACITY: usize = 8;
/// Maximum number of `1,024`-row mixer sub-tiles supported by `SplitLoop`
/// (`V2_MAX_WIDE_MOE_ROWS / 1,024 = 8`, covering `T = 2,048`, `4,096`, and `8,192`).
pub(crate) const PREFILL_MAX_SPLIT_CHUNKS: usize = super::tile_options::MAX_PIECES;

/// Cache key for a compiled wide-prefill stage program (`sub_rows >= 32`, multiple of 16,
/// `cur_pos % 16 == 0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct PrefillProgramKey {
    pub full_only: bool,
    pub lane: usize,
    pub sub_rows: u32,
    pub border_row_offset: u32,
    pub ctx_bucket: u32,
    pub state_parity: u8,
    pub conv_slot_in: u32,
    pub want_all_hidden: bool,
    pub want_last_row_head: bool,
    pub expert_class: ExpertClass,
}

/// Fixed-address HBM control slab uploaded once per cached wide-prefill segment.
#[derive(Clone, Debug)]
pub(crate) struct PrefillCtrlLayout {
    pub slab: Span,
    pub(super) mask: Option<Mask>,
    pub toks_off: usize,
    pub cur_off: usize,
    pub slot_full_off: usize,
    /// Per-sub-chunk (`ci in 0..8`) cache-line offsets storing `(cur_pos + ci * 1024) as u32`
    /// so `GAUDIUM_NEMO_PREFILL_SPLIT_MIXER=1` updates `s_cur_4` purely on-card via eDMA with
    /// zero per-chunk host H2D uploads across up to `T = 8,192` (`8` chunks).
    pub chunk_cur_offs: [usize; PREFILL_MAX_SPLIT_CHUNKS],
    pub sub_rows: u32,
    pub s_toks: Span,
    pub s_cur_4: Span,
    /// Full 128-byte cache line housing `s_cur_4` (target of on-card eDMA cursor updates).
    pub s_cur_line: Span,
    pub s_slot_full: Span,
    /// Eight 128-byte cache lines housing `(cur_pos + ci * 1024) as u32` for `ci in 0..8`.
    pub s_chunk_cur_lines: [Span; PREFILL_MAX_SPLIT_CHUNKS],
}

impl PrefillCtrlLayout {
    pub(in crate::engine::nemochonk::cards) fn allocate(sc: &mut ScratchBump, sub_rows: u32, masked_slots: Option<u32>) -> Result<Self, String> {
        let line = CACHE_LINE as usize;
        let toks_bytes = ((sub_rows as usize) * 4).max(4).next_multiple_of(line);
        let cur_off = toks_bytes;
        let slot_full_off = cur_off + line;
        let mut chunk_cur_offs = [0usize; PREFILL_MAX_SPLIT_CHUNKS];
        for (ci, slot) in chunk_cur_offs.iter_mut().enumerate() {
            *slot = slot_full_off + line * (1 + ci);
        }
        let mask_off = (slot_full_off + line * (1 + PREFILL_MAX_SPLIT_CHUNKS)) as u64;
        let mask_bytes = masked_slots.map_or(0, |_| Mask::bytes(sub_rows));
        let slab_bytes = mask_off + mask_bytes;
        let slab = sc.alloc(slab_bytes)?;
        let s_toks = slab
            .subspan(0, u64::from(sub_rows) * 4)
            .map_err(|e| format!("prefill ctrl s_toks: {e}"))?;
        let s_cur_4 = slab
            .subspan(cur_off as u64, 4)
            .map_err(|e| format!("prefill ctrl s_cur_4: {e}"))?;
        let s_cur_line = slab
            .subspan(cur_off as u64, CACHE_LINE)
            .map_err(|e| format!("prefill ctrl s_cur_line: {e}"))?;
        let s_slot_full = slab
            .subspan(slot_full_off as u64, 8)
            .map_err(|e| format!("prefill ctrl s_slot_full: {e}"))?;
        let mut s_chunk_cur_lines = [s_cur_line; PREFILL_MAX_SPLIT_CHUNKS];
        for ci in 0..PREFILL_MAX_SPLIT_CHUNKS {
            s_chunk_cur_lines[ci] = slab
                .subspan(chunk_cur_offs[ci] as u64, CACHE_LINE)
                .map_err(|e| format!("prefill ctrl s_chunk_cur_lines[{ci}]: {e}"))?;
        }
        Ok(Self {
            mask: masked_slots.map(|slots| {
                Mask::new(slab.subspan(mask_off, mask_bytes).map_err(|e| e.to_string())?, slots)
            }).transpose()?,
            slab,
            toks_off: 0,
            cur_off,
            slot_full_off,
            chunk_cur_offs,
            sub_rows,
            s_toks,
            s_cur_4,
            s_cur_line,
            s_slot_full,
            s_chunk_cur_lines,
        })
    }

    /// Validates EVERY dynamic per-segment control value before packing ONE contiguous upload.
    // TODO(rusty-bends-overhaul): prove `cur_pos % 16 == 0`, `cur_pos + valid_rows <= min(ctx_bucket, max_ctx)`,
    // and every token ID on rank 0 lies in `0..vocab_size`.
    pub(crate) fn validate_and_pack(
        &self,
        cur_pos: u64,
        valid_rows: u32,
        max_ctx: u64,
        ctx_bucket: u32,
        vocab_size: u64,
        is_first_stage: bool,
        input_tokens: &[i32],
    ) -> Result<Vec<u8>, String> {
        if valid_rows == 0 || valid_rows > self.sub_rows || (self.mask.is_none() && valid_rows != self.sub_rows) {
            return Err(format!("invalid prefill extent {valid_rows}/{}", self.sub_rows));
        }
        if !cur_pos.is_multiple_of(u64::from(GDP_CHUNK_TOKENS)) {
            return Err(format!(
                "cached prefill requires chunk-aligned cur_pos, got {cur_pos}"
            ));
        }
        let pos_end = cur_pos
            .checked_add(u64::from(valid_rows))
            .ok_or("prefill cur_pos + valid_rows overflow")?;
        if pos_end > u64::from(ctx_bucket) {
            return Err(format!(
                "cached prefill cur_pos+rows ({pos_end}) exceeds ctx_bucket ({ctx_bucket})"
            ));
        }
        if pos_end > max_ctx {
            return Err(format!(
                "cached prefill cur_pos+rows ({pos_end}) exceeds max_ctx ({max_ctx})"
            ));
        }
        if pos_end > u64::from(u32::MAX) {
            return Err(format!("cached prefill cur_pos ({cur_pos}) overflows u32"));
        }
        if is_first_stage {
            if input_tokens.len() < valid_rows as usize {
                return Err(format!(
                    "cached prefill input_tokens len {} < valid_rows {valid_rows}",
                    input_tokens.len()
                ));
            }
            for (i, &tok) in input_tokens[..valid_rows as usize].iter().enumerate() {
                if tok < 0 || (tok as u64) >= vocab_size {
                    return Err(format!(
                        "cached prefill input token[{i}]={tok} out of vocab 0..{vocab_size}"
                    ));
                }
            }
        }
        let mut buf = vec![0u8; self.slab.bytes() as usize];
        if is_first_stage {
            for (i, &tok) in input_tokens[..valid_rows as usize].iter().enumerate() {
                let off = self.toks_off + i * 4;
                buf[off..off + 4].copy_from_slice(&tok.to_le_bytes());
            }
        }
        buf[self.cur_off..self.cur_off + 4].copy_from_slice(&(cur_pos as u32).to_le_bytes());
        // Pre-populate per-1024-row cursor lines (`cur_pos + ci * 1024`) for on-card eDMA updates
        // in `GAUDIUM_NEMO_PREFILL_SPLIT_MIXER=1`.
        // TODO(rusty-bends-overhaul): every active chunk cursor `cur_pos + ci * 1024` lies in
        // `cur_pos..cur_pos + sub_rows <= ctx_bucket <= max_ctx <= u32::MAX`.
        for (ci, &off) in self.chunk_cur_offs.iter().enumerate() {
            let chunk_pos = cur_pos.saturating_add(u64::from((ci as u32) * 1_024));
            let val = u32::try_from(chunk_pos).unwrap_or(u32::MAX);
            buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        if let Some(mask) = self.mask {
            mask.pack(self.slab, &mut buf, cur_pos as u32, valid_rows)?;
            buf[self.slot_full_off + 4..self.slot_full_off + 8].copy_from_slice(&valid_rows.to_le_bytes());
        }
        Ok(buf)
    }
}

/// Metadata for one unified routed [`WideMoeSchedule`] step executed via
/// `DirectStageBackend::run_cached_wide_moe` (lane- & `ctx_bucket`-independent `wide_moe_cache`,
/// avoiding command-page duplication across lanes and context-bucket transitions).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WideMoeStepSpec {
    pub stage_block_idx: usize,
    pub block_idx: usize,
    pub r_block_in: Span,
    pub r_post_mixer: Span,
    pub r_out: Span,
    pub work_base: Span,
}

/// One linear on-card eDMA copy inside a [`PlannedSplitLoop`] (`src` -> `dst`, 128B aligned,
/// equal sizes, strictly disjoint). Compiled directly into `Operation::Edma` via [`Self::to_node`],
/// guaranteeing host hazard/coverage audits inspect the exact hardware transfer spans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SplitCopySpec {
    pub src: Span,
    pub dst: Span,
    pub kind: g2cf_exec::tpc::Element,
}

impl SplitCopySpec {
    pub(crate) fn to_node(self) -> Result<Node, String> {
        if self.src.bytes() != self.dst.bytes() {
            return Err(format!(
                "SplitCopySpec size mismatch: {} != {}",
                self.src.bytes(),
                self.dst.bytes()
            ));
        }
        let len = u32::try_from(self.src.bytes())
            .map_err(|_| "SplitCopySpec bytes overflow u32")?;
        let edma = g2cf_exec::packets::dag::EdmaTransfer::linear(self.src, self.dst, len, self.kind)
            .map_err(|e| format!("SplitCopySpec EdmaTransfer::linear: {e:?}"))?;
        Ok(Node {
            op: g2cf_exec::packets::dag::Operation::Edma(edma),
            after: vec![],
        })
    }
}

/// One mixer or dense layer of a wide tile that runs piece after piece of
/// `PREFILL_MIXER_CHUNK_ROWS` rows with the same programs: for each piece `ci` the copies
/// `per_chunk_in_copies[ci]`, the body, then `per_chunk_out_copies[ci]`.
pub(crate) struct PlannedSplitLoop {
    #[cfg(test)]
    pub chunks: u32,
    pub per_chunk_in_copies: Vec<Vec<SplitCopySpec>>,
    pub body: Vec<PlannedPrefillDag>,
    pub per_chunk_out_copies: Vec<Vec<SplitCopySpec>>,
}

/// Lane-agnostic structural key for opt-in cross-lane fixed-DAG donor lookup
/// (`GAUDIUM_NEMO_CROSS_LANE_CACHE=1`). Matches any resident `CachedPrefillProgram` with the same
/// shape and output flags across ANY `lane`, `ctx_bucket`, `state_parity`, or `conv_slot_in`;
/// individual DAGs are then shared ONLY when BOTH their 128-bit structural digest matches AND
/// explicit span-disjointness proves zero overlap with `arena.state` / `bound_lane.lane_span`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct PrefillCrossLaneKey {
    pub full_only: bool,
    pub sub_rows: u32,
    pub border_row_offset: u32,
    pub want_all_hidden: bool,
    pub want_last_row_head: bool,
    pub expert_class: ExpertClass,
}

/// Base key (without `zero_edma_tiers`) for cross-tier fixed-DAG reuse (e.g. `8K -> 32K` under
/// `GAUDIUM_NEMO_PREFILL_ZERO_EDMA=auto` where GDP/Dense/Shared/Embed/Head DAGs remain identical
/// across a tier transition).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct PrefillBaseKey {
    pub full_only: bool,
    pub lane: usize,
    pub sub_rows: u32,
    pub border_row_offset: u32,
    pub state_parity: u8,
    pub conv_slot_in: u32,
    pub want_all_hidden: bool,
    pub want_last_row_head: bool,
    pub expert_class: ExpertClass,
}

/// Cache key for the `ctx_bucket`-independent portion of a [`CachedPrefillProgram`]
/// (Embed, GDP, Dense FFN, Shared Sparse, Full Sparse Pre/Attn/Post/eDMA, and Final Norm/Head).
/// Shared across context buckets (`8K -> 32K -> 131K -> 262K -> 1M`) via `Arc<CachedPrefillFixed>`
/// so cold context-bucket transitions compile ONLY the `ctx_bucket`-dependent Full Sparse
/// indexer-scan DAGs (zero byte change, zero extra command pages).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct PrefillFixedKey {
    pub full_only: bool,
    pub lane: usize,
    pub sub_rows: u32,
    pub border_row_offset: u32,
    pub state_parity: u8,
    pub conv_slot_in: u32,
    pub want_all_hidden: bool,
    pub want_last_row_head: bool,
    pub expert_class: ExpertClass,
    pub zero_edma_tiers: DirectOffsets,
}

impl PrefillFixedKey {
    pub(crate) const fn from_program_key(
        key: PrefillProgramKey,
        zero_edma_tiers: DirectOffsets,
    ) -> Self {
        Self {
            full_only: key.full_only,
            lane: key.lane,
            sub_rows: key.sub_rows,
            border_row_offset: key.border_row_offset,
            state_parity: key.state_parity,
            conv_slot_in: key.conv_slot_in,
            want_all_hidden: key.want_all_hidden,
            want_last_row_head: key.want_last_row_head,
            expert_class: key.expert_class,
            zero_edma_tiers,
        }
    }

    pub(crate) const fn base(self) -> PrefillBaseKey {
        PrefillBaseKey {
            full_only: self.full_only,
            lane: self.lane,
            sub_rows: self.sub_rows,
            border_row_offset: self.border_row_offset,
            state_parity: self.state_parity,
            conv_slot_in: self.conv_slot_in,
            want_all_hidden: self.want_all_hidden,
            want_last_row_head: self.want_last_row_head,
            expert_class: self.expert_class,
        }
    }

    pub(crate) const fn cross_lane(self) -> PrefillCrossLaneKey {
        PrefillCrossLaneKey {
            full_only: self.full_only,
            sub_rows: self.sub_rows,
            border_row_offset: self.border_row_offset,
            want_all_hidden: self.want_all_hidden,
            want_last_row_head: self.want_last_row_head,
            expert_class: self.expert_class,
        }
    }
}

/// Self-contained span descriptor for ONE `ctx_bucket`-dependent Full Sparse indexer-scan site
/// inside a hoisted wide-prefill stage program (`plan_dsa.rs` Phase 2a).
///
/// Re-emitting ONLY these sites on a cold `ctx_bucket` miss (8 sites on Nano, 1–2 on Flash)
/// produces the exact bit-for-bit identical indexer-scan DAGs without re-planning or recompiling
/// any GDP, Dense FFN, Shared Sparse, Full Sparse Pre/Attn/Post/eDMA, Embed, or Head DAGs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FullSparseScanSite {
    pub chunk_rows: u32,
    pub chunk_row_offset: u32,
    pub in_iq: Span,
    pub in_weff: Span,
    pub opos_sp: Span,
    pub work_span: Span,
    pub cache: DsaLayerCache,
    pub ctrl_s_cur_4: Span,
}

/// Reference to a compiled `PreparedDag` stored in either `CachedPrefillFixed::dags` or
/// `CachedPrefillProgram::ctx_dags`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum PrefillDagRef {
    Fixed(usize),
    Ctx(usize),
}

/// Template entry inside a `SplitLoop` body for splicing `ctx_bucket`-dependent indexer scans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SplitBodyTemplate {
    Fixed(usize),
    ScanSite(usize),
}

/// Step-level template stored in [`CachedPrefillFixed`] so cold context buckets materialize a
/// complete [`CachedPrefillProgram`] by compiling only `scan_sites`.
#[derive(Clone, Debug)]
pub(crate) enum FixedStepTemplate {
    Fixed(usize),
    ScanSite(usize),
    SplitLoop {
        edma_in: Vec<usize>,
        body: Vec<SplitBodyTemplate>,
        edma_out: Vec<usize>,
    },
    WideMoe(WideMoeStepSpec),
}

/// `ctx_bucket`-independent compiled DAGs and splicing template shared across context buckets
/// (`8K -> 32K -> 131K -> 262K -> 1M`) via `Arc<CachedPrefillFixed>` (and per-DAG `Arc<PreparedDag>`
/// across cross-tier transitions such as `8K -> 32K` under `GAUDIUM_NEMO_PREFILL_ZERO_EDMA=auto`).
pub(crate) struct CachedPrefillFixed {
    pub key: PrefillFixedKey,
    pub ctrl: PrefillCtrlLayout,
    pub dags: Vec<Arc<PreparedDag>>,
    /// Deterministic 128-bit structural content digest for each `dags[i]` enabling cross-tier reuse.
    pub dag_keys: Vec<u128>,
    /// `true` iff `dags[i]` is explicitly proven to reference ZERO bytes overlapping `arena.state`
    /// or `bound_lane.lane_span` (eligible for cross-lane sharing under
    /// `GAUDIUM_NEMO_CROSS_LANE_CACHE=1`).
    // TODO(rusty-bends-overhaul): lane_invariant[i] == true implies no tensor, matrix, eDMA, or
    // reuse span of dags[i] overlaps any lane's KV, indexer, GDP state/conv, or MTP cache.
    pub lane_invariant: Vec<bool>,
    pub template: Vec<FixedStepTemplate>,
    pub scan_sites: Vec<FullSparseScanSite>,
    pub next_conv_slot: u32,
    pub all_hidden: Option<Span>,
    pub last_head: Option<(Span, Span)>,
    pub block_work: Span,
    pub fixed_nodes: usize,
    pub can_splice: bool,
}

/// Releases all `PreparedDag`s owned by `fixed` on `session` if this `Arc` (and each inner
/// `Arc<PreparedDag>`) is the final owner.
// TODO(rusty-bends-overhaul): ensures every PreparedDag in a detached donor Arc<CachedPrefillFixed>
// is released on `session` exactly once when its final Arc owner drops without leaking command pages.
pub(crate) fn release_fixed_if_unique(fixed: Arc<CachedPrefillFixed>, session: &mut DagSession) -> Result<(), Box<dyn std::error::Error>> {
    let own = Arc::into_inner(fixed).map_or_else(Vec::new, |inner| inner.dags);
    release(session, own.into_iter().filter_map(Arc::into_inner))
}

/// Compiled `GAUDIUM_NEMO_PREFILL_SPLIT_MIXER=1` step ready for zero-host-sync sequence expansion.
pub(crate) struct CachedSplitLoop {
    pub per_chunk_edma_in: Vec<PrefillDagRef>,
    pub body: Vec<PrefillDagRef>,
    pub per_chunk_edma_out: Vec<PrefillDagRef>,
}

/// One sequential execution unit of a compiled [`CachedPrefillProgram`].
pub(crate) enum CachedPrefillStep {
    Prepared(PrefillDagRef),
    SplitLoop(CachedSplitLoop),
    WideMoe(WideMoeStepSpec),
}

/// Prepared reusable wide-prefill stage program (`Embed + all blocks + optional Final Norm/Head`).
pub(crate) struct CachedPrefillProgram {
    pub ctrl: PrefillCtrlLayout,
    /// Shared `ctx_bucket`-independent DAGs (released on `session` when final `Arc` owner drops).
    pub fixed: Arc<CachedPrefillFixed>,
    /// `ctx_bucket`-dependent Full Sparse indexer-scan DAGs owned exclusively by this bucket.
    pub ctx_dags: Vec<PreparedDag>,
    pub steps: Vec<CachedPrefillStep>,
    /// Final conv slot after executing all GDP waves on this segment.
    pub next_conv_slot: u32,
    /// Full-segment `[D, sub_rows]` BF16 final norm output when `want_all_hidden` is set on last stage.
    pub all_hidden: Option<Span>,
    /// Last-row `[D, 1]` BF16 + `[V, 1]` logits when `want_last_row_head` is set on last stage.
    pub last_head: Option<(Span, Span)>,
    /// Disjoint transient scratch following all fixed prefill spans (including `all_hidden`),
    /// reusable on rank `N - 1` for online HBM MTP priming after `last_head` is read back.
    pub block_work: Span,
    pub total_nodes: usize,
    /// The programs that run only for some tiles.
    pub reach: BTreeMap<PrefillDagRef, KeyReach>,
}

impl CachedPrefillProgram {
    /// Whether program `dag` runs for a tile after which the lane holds `keys` keys.
    pub(crate) fn runs(&self, dag: PrefillDagRef, keys: u64) -> bool {
        self.reach.get(&dag).is_none_or(|r| r.holds(keys))
    }

    /// A program that shares nothing with another one, not even across context lengths.
    pub(in crate::engine::nemochonk::cards) fn alone(plan: PlannedStagePrefill, key: PrefillProgramKey, dags: Vec<PreparedDag>) -> Self {
        let mut at = 0;
        let mut reach = BTreeMap::new();
        let steps = plan.dags.iter().map(|d| match &d.kind {
            PrefillDagKind::WideMoe(wide) => CachedPrefillStep::WideMoe(*wide),
            _ => {
                let dag = PrefillDagRef::Fixed(at);
                at += 1;
                reach.extend(d.reach.map(|r| (dag, r)));
                CachedPrefillStep::Prepared(dag)
            }
        });
        let steps: Vec<_> = steps.collect();
        let n = dags.len();
        debug_assert_eq!(at, n);
        Self {
            fixed: Arc::new(CachedPrefillFixed {
                key: PrefillFixedKey::from_program_key(key, plan.zero_edma_tiers),
                ctrl: plan.ctrl.clone(),
                dags: dags.into_iter().map(Arc::new).collect(),
                dag_keys: vec![0; n],
                lane_invariant: vec![false; n],
                template: Vec::new(),
                scan_sites: Vec::new(),
                next_conv_slot: plan.next_conv_slot,
                all_hidden: plan.all_hidden,
                last_head: plan.last_head,
                block_work: plan.block_work,
                fixed_nodes: plan.total_nodes,
                can_splice: false,
            }),
            ctrl: plan.ctrl,
            ctx_dags: Vec::new(),
            steps,
            next_conv_slot: plan.next_conv_slot,
            all_hidden: plan.all_hidden,
            last_head: plan.last_head,
            block_work: plan.block_work,
            total_nodes: plan.total_nodes,
            reach,
        }
    }

    /// The programs of `steps`, none of them wide experts, in the order they run for a tile after
    /// which the lane holds `keys` keys: a loop runs its copies and body once for each piece.
    pub(crate) fn sequence(&self, steps: &[CachedPrefillStep], keys: u64) -> Vec<PrefillDagRef> {
        let mut out = Vec::with_capacity(steps.len());
        for step in steps {
            match step {
                CachedPrefillStep::Prepared(dag) => out.push(*dag),
                CachedPrefillStep::SplitLoop(l) => {
                    for (copy_in, copy_out) in l.per_chunk_edma_in.iter().zip(&l.per_chunk_edma_out) {
                        out.push(*copy_in);
                        out.extend(&l.body);
                        out.push(*copy_out);
                    }
                }
                CachedPrefillStep::WideMoe(_) => {}
            }
        }
        out.retain(|&dag| self.runs(dag, keys));
        out
    }

    #[inline]
    pub(crate) fn dag_ref(&self, r: PrefillDagRef) -> &PreparedDag {
        match r {
            PrefillDagRef::Fixed(i) => &self.fixed.dags[i],
            PrefillDagRef::Ctx(i) => &self.ctx_dags[i],
        }
    }

    pub(crate) fn prepared_dag_count(&self) -> usize {
        self.fixed.dags.len() + self.ctx_dags.len()
    }

    // TODO(rusty-bends-overhaul): every ctx_dag is released unconditionally, and every fixed
    // PreparedDag is released on `session` exactly once when its final Arc owner drops.
    fn release_with(self, mut release_one: impl FnMut(PreparedDag)) {
        for d in self.ctx_dags {
            release_one(d);
        }
        if let Ok(fixed) = Arc::try_unwrap(self.fixed) {
            for d_arc in fixed.dags {
                if let Ok(d) = Arc::try_unwrap(d_arc) {
                    release_one(d);
                }
            }
        }
    }

    pub(crate) fn release(self, session: &mut DagSession) -> Result<(), Box<dyn std::error::Error>> {
        let mut ended = Ok(());
        self.release_with(|dag| ended = both(std::mem::replace(&mut ended, Ok(())), session.release(dag)));
        ended
    }
}

pub(crate) enum PrefillDagKind {
    Compute,
    /// One wave of the sparse attention, the only program [`super::WaveOrder`] applies to.
    AttentionWave,
    Edma,
    SplitLoop(PlannedSplitLoop),
    WideMoe(WideMoeStepSpec),
}

/// One planned DAG inside a wide-prefill stage program.
pub(crate) struct PlannedPrefillDag {
    pub kind: PrefillDagKind,
    pub first_sram_panel: bool,
    pub nodes: Vec<Node>,
    pub reuse: Vec<Span>,
    /// The prompt tiles it runs for, all without one.
    pub reach: Option<KeyReach>,
    /// True iff this DAG depends on `key.ctx_bucket` (Full Sparse indexer scan).
    pub ctx_dependent: bool,
    /// Present on the first DAG of a hoisted Full Sparse indexer-scan site for template splicing.
    pub scan_site: Option<FullSparseScanSite>,
}

impl PlannedPrefillDag {
    pub(in crate::engine::nemochonk::cards) fn of(kind: PrefillDagKind, nodes: Vec<Node>, reuse: Vec<Span>) -> Self {
        Self { kind, first_sram_panel: false, nodes, reuse, reach: None, ctx_dependent: false, scan_site: None }
    }

    pub(super) fn compute(nodes: Vec<Node>, reuse: Vec<Span>) -> Self {
        Self::of(PrefillDagKind::Compute, nodes, reuse)
    }

    /// The steps it holds, those of a loop once for its body and once for each copy.
    pub(super) fn node_count(&self) -> usize {
        match &self.kind {
            PrefillDagKind::SplitLoop(l) => {
                let copies = l.per_chunk_in_copies.iter().chain(&l.per_chunk_out_copies).map(Vec::len);
                copies.sum::<usize>() + l.body.iter().map(|b| b.nodes.len()).sum::<usize>()
            }
            _ => self.nodes.len(),
        }
    }
}

/// Complete offline/live wide-prefill stage plan.
pub(crate) struct PlannedStagePrefill {
    pub ctrl: PrefillCtrlLayout,
    pub dags: Vec<PlannedPrefillDag>,
    pub zero_edma_tiers: DirectOffsets,
    pub can_splice_ctx_scans: bool,
    pub next_conv_slot: u32,
    pub all_hidden: Option<Span>,
    pub last_head: Option<(Span, Span)>,
    pub block_work: Span,
    pub total_nodes: usize,
}

pub(super) fn push_unique(reuse: &mut Vec<Span>, seen: &mut BTreeSet<(u64, u64)>, sp: Span) {
    if seen.insert((sp.address(), sp.bytes())) {
        reuse.push(sp);
    }
}

/// What the consumer immediately following a block's Mixer or FFN needs pre-normed from `target_out`.
#[derive(Clone, Copy)]
pub(super) enum NextReadSpec {
    None,
    One {
        read1_logit: Span,
        norm1_w: Span,
        out1: Span,
    },
    OneFp8 {
        read1_logit: Span,
        norm1_w: Span,
        out1_fp8: Span,
        act_scale: Span,
    },
    OneDual {
        read1_logit: Span,
        norm1_w: Span,
        out1: Span,
        out1_fp8: Span,
        act_scale: Span,
    },
    Two {
        read1_logit: Span,
        norm1_w: Span,
        out1: Span,
        read2_logit: Span,
        norm2_w: Span,
        out2: Span,
    },
    TwoDual {
        read1_logit: Span,
        norm1_w: Span,
        out1: Span,
        read2_logit: Span,
        norm2_w: Span,
        out2: Span,
        out1_fp8: Span,
        act_scale: Span,
    },
}

impl NextReadSpec {
    /// The reads and norms the launch of a write takes along.
    pub(super) fn read(self) -> Option<NextRead> {
        let (logit, norm_w, bf16, fp8, second) = match self {
            Self::None => return None,
            Self::One { read1_logit, norm1_w, out1 } => (read1_logit, norm1_w, Some(out1), None, None),
            Self::OneFp8 { read1_logit, norm1_w, out1_fp8, act_scale } => {
                (read1_logit, norm1_w, None, Some([out1_fp8, act_scale]), None)
            }
            Self::OneDual { read1_logit, norm1_w, out1, out1_fp8, act_scale } => {
                (read1_logit, norm1_w, Some(out1), Some([out1_fp8, act_scale]), None)
            }
            Self::Two { read1_logit, norm1_w, out1, read2_logit, norm2_w, out2 } => {
                (read1_logit, norm1_w, Some(out1), None, Some([read2_logit, norm2_w, out2]))
            }
            Self::TwoDual { read1_logit, norm1_w, out1, read2_logit, norm2_w, out2, out1_fp8, act_scale } => {
                (read1_logit, norm1_w, Some(out1), Some([out1_fp8, act_scale]), Some([read2_logit, norm2_w, out2]))
            }
        };
        Some(NextRead { logit, norm_w, bf16, fp8, second })
    }

    /// Slices the output spans for a contiguous row sub-wave `[row_off .. row_off + rows)`.
    // TODO(rusty-bends-overhaul): every sliced output subspan stays within its parent prefill handoff span.
    pub(super) fn slice(self, row_off: u32, rows: u32, dim: u32) -> Result<Self, String> {
        let off_bf16 = u64::from(row_off) * u64::from(dim) * 2;
        let len_bf16 = u64::from(rows) * u64::from(dim) * 2;
        let off_f8 = u64::from(row_off) * u64::from(dim);
        let len_f8 = u64::from(rows) * u64::from(dim);
        let off_sc = u64::from(row_off) * 64 * 4;
        let len_sc = u64::from(rows) * 64 * 4;
        match self {
            Self::None => Ok(Self::None),
            Self::One { read1_logit, norm1_w, out1 } => Ok(Self::One {
                read1_logit,
                norm1_w,
                out1: out1.subspan(off_bf16, len_bf16).map_err(|e| e.to_string())?,
            }),
            Self::OneFp8 { read1_logit, norm1_w, out1_fp8, act_scale } => Ok(Self::OneFp8 {
                read1_logit,
                norm1_w,
                out1_fp8: out1_fp8.subspan(off_f8, len_f8).map_err(|e| e.to_string())?,
                act_scale: act_scale.subspan(off_sc, len_sc).map_err(|e| e.to_string())?,
            }),
            Self::OneDual {
                read1_logit,
                norm1_w,
                out1,
                out1_fp8,
                act_scale,
            } => Ok(Self::OneDual {
                read1_logit,
                norm1_w,
                out1: out1.subspan(off_bf16, len_bf16).map_err(|e| e.to_string())?,
                out1_fp8: out1_fp8.subspan(off_f8, len_f8).map_err(|e| e.to_string())?,
                act_scale: act_scale.subspan(off_sc, len_sc).map_err(|e| e.to_string())?,
            }),
            Self::Two {
                read1_logit,
                norm1_w,
                out1,
                read2_logit,
                norm2_w,
                out2,
            } => Ok(Self::Two {
                read1_logit,
                norm1_w,
                out1: out1.subspan(off_bf16, len_bf16).map_err(|e| e.to_string())?,
                read2_logit,
                norm2_w,
                out2: out2.subspan(off_bf16, len_bf16).map_err(|e| e.to_string())?,
            }),
            Self::TwoDual {
                read1_logit,
                norm1_w,
                out1,
                read2_logit,
                norm2_w,
                out2,
                out1_fp8,
                act_scale,
            } => Ok(Self::TwoDual {
                read1_logit,
                norm1_w,
                out1: out1.subspan(off_bf16, len_bf16).map_err(|e| e.to_string())?,
                read2_logit,
                norm2_w,
                out2: out2.subspan(off_bf16, len_bf16).map_err(|e| e.to_string())?,
                out1_fp8: out1_fp8.subspan(off_f8, len_f8).map_err(|e| e.to_string())?,
                act_scale: act_scale.subspan(off_sc, len_sc).map_err(|e| e.to_string())?,
            }),
        }
    }
}

/// The formats the mixer of `blk` reads its normed input in.
pub(super) fn block_mixer_formats(blk: &StageBlockPlan) -> MixerFormats {
    match &blk.mixer {
        MixerWeightsPlan::Gdp(gp) => MixerFormats::of(gp.proj_precision == DensePrecision::Fp8, true),
        MixerWeightsPlan::SparseMqa(sp) => MixerFormats::of(sp.proj_precision == DensePrecision::Fp8, sp.indexer.is_some()),
    }
}

pub(super) fn block_mixer_read_spans(
    blk: &StageBlockPlan,
    arena_base: Span,
) -> Result<(Span, Span), String> {
    let sl = arena_base
        .subspan(blk.mixer_slice.offset, blk.mixer_slice.bytes)
        .map_err(|e| e.to_string())?;
    match &blk.mixer {
        MixerWeightsPlan::Gdp(gp) => {
            let gw = gp.bind(sl)?;
            Ok((gw.mixer_read_logit, gw.mixer_norm_w))
        }
        MixerWeightsPlan::SparseMqa(sp) => {
            let sw = sp.bind(sl)?;
            let rd = sw
                .mixer_read_logit
                .ok_or("trunk Sparse MQA missing mixer_read_logit")?;
            Ok((rd, sw.mixer_norm_w))
        }
    }
}

pub(super) fn block_shortcut_read_spans(
    blk: &StageBlockPlan,
    arena_base: Span,
    _moe_cfgs: &BTreeMap<usize, MoeBlockConfig>,
    use_wide_moe: bool,
) -> Result<Option<(Span, Span)>, String> {
    if use_wide_moe {
        return Ok(None);
    }
    match (&blk.ffn_slice, &blk.ffn) {
        (Some(fsl), FfnWeightsPlan::ShortcutMoe(mp)) => {
            let mw = mp.bind(fsl.bind(arena_base)?)?;
            Ok(Some((mw.shortcut_read_logit, mw.shortcut_norm_w)))
        }
        _ => Ok(None),
    }
}

pub(super) fn block_ffn_read_spans(
    blk: &StageBlockPlan,
    arena_base: Span,
    dense_cfgs: &BTreeMap<usize, DenseFfnConfig>,
    moe_cfgs: &BTreeMap<usize, MoeBlockConfig>,
    use_wide_moe: bool,
) -> Result<Option<(Span, Span, DensePrecision)>, String> {
    match (&blk.ffn_slice, &blk.ffn) {
        (Some(fsl), FfnWeightsPlan::Dense(dp)) => {
            let cfg = &dense_cfgs[&blk.block_idx];
            let dw = dp.bind(fsl.bind(arena_base)?)?;
            Ok(Some((dw.ffn_read_logit, dw.ffn_norm_w, cfg.dense_precision)))
        }
        (Some(fsl), FfnWeightsPlan::ShortcutMoe(mp)) => {
            if use_wide_moe {
                return Ok(None);
            }
            let cfg = &moe_cfgs[&blk.block_idx];
            let mw = mp.bind(fsl.bind(arena_base)?)?;
            Ok(Some((mw.ffn_read_logit, mw.ffn_norm_w, cfg.shared_precision)))
        }
        _ => Ok(None),
    }
}

pub(super) fn push_compute(dags: &mut Vec<PlannedPrefillDag>, nodes: Vec<Node>, reuse: Vec<Span>) {
    if !nodes.is_empty() {
        dags.push(PlannedPrefillDag::compute(nodes, reuse));
    }
}

/// Like [`push_compute`] for a program of one context length that only some tiles may run. `site`
/// marks the first program of an index scan that another context length can rebuild alone.
pub(super) fn push_ctx_compute(
    dags: &mut Vec<PlannedPrefillDag>,
    nodes: Vec<Node>,
    reuse: Vec<Span>,
    site: Option<FullSparseScanSite>,
    reach: Option<KeyReach>,
) {
    if !nodes.is_empty() {
        let dag = PlannedPrefillDag::compute(nodes, reuse);
        dags.push(PlannedPrefillDag { reach, ctx_dependent: true, scan_site: site, ..dag });
    }
}
