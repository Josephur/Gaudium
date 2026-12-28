//! Guarded executable B=2 K=3 DFlash2 drafter with shared immutable weights,
//! disjoint per-lane context/block histories, 8-row target tap capture adapter,
//! and synchronized real-prompt initialization.
//!
//! # Architecture
//! - **Shared weights**: 95 read-only tensors (all drafter weights, RoPE tables,
//!   selector codebooks, and draft-vocabulary head/ids; excludes per-lane
//!   `df_nofix`) live in one HBM buffer and are read **once** per B=2 step across
//!   both lanes.
//! - **Disjoint per-lane slabs**: Lane 0 and Lane 1 each own an identical,
//!   pairwise-disjoint HBM buffer (`[caches | block_state | df_nofix]`).
//!   Resetting one lane clears only `[caches | block_state)` and sets its
//!   `df_nofix` bound without touching the shared weights or the other lane.
//! - **Single-DAG B=2 execution (`BLK = 8`, `K = 3`)**: One `PreparedDag` runs
//!   8-row tap reduction (`direct_q4_taps_gaudi2.o`), shared context projection
//!   and norm, per-lane ring updates (`ds_ctxr_gaudi2.o`), per-lane `df_ids` +
//!   aligned 8-row `direct_df_embed`, five shared-weight layers using
//!   `df_convb_gaudi2.o` (`blk = 8` boundary reset) with per-lane causal ring
//!   attention (`ds_softr_gaudi2.o`), shared draft-vocab readout + 16-row top-k,
//!   and per-lane selector score/walk/`next_ids`. Keeping `BLK = 8` preserves
//!   exact causal identity with single-lane DFlash2 while returning both the
//!   full 8-token chain and its `K = 3` (`4`-token) verify prefix per lane.
use super::super::super::draft::{
    self,
    batch::{
        parse_slot_prefix, BatchGeometry, BatchedBindings, BatchedDraftPlan, LaneStorage,
        WeightsStorage, B2_K3_TOTAL_ROWS, BATCH_LANES, DIRECT_LMAX, K3_ROWS_PER_LANE,
    },
    store::{self, Checkpoint, Options},
    Layout,
};
use super::{
    exact, tap_bytes, taps_program, Handles, Images, Mode, ProgramSet, LAYERS_OF_INTEREST,
    NV,
};

/// The paired drafter is pinned to one 4096-position KV chunk.
const LMAX: u64 = DIRECT_LMAX;
use super::super::*;
use crate::engine::{direct_close::Failed, qwen4::direct::device::STOPPED_BETWEEN_PROGRAMS};
use crate::engine::shared::drafts::dflash2;
use crate::engine::ModelSpec;
use crate::safetensors::SafetensorsStore;
use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE},
    packets::dag::{Node, Operation},
    runtime::dag::{DagSession, ResidentBuffer},
    tpc::{Cache, Element as TpcElement, Tensor},
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Vocabulary size of Qwen4-35B-A3B.
pub const VOCAB: usize = 248_320;
/// Hidden channels of Qwen4-35B-A3B and its DFlash2 drafter.
pub const HIDDEN: usize = 2048;
/// Causal draft block width kept for bit-exact identity with single-lane DFlash2.
pub const BLOCK: usize = 8;
/// K=3 next-verify block length (`anchor + 3 drafts`).
pub const K3_VERIFY_LEN: usize = 4;
/// Sliding attention window of the pinned Qwen4-35B-A3B DFlash2 drafter.
pub const WINDOW: usize = 2048;
/// Context ring rows of the pinned Direct Qwen4-35B-A3B DFlash2 drafter.
pub const RING: usize = 2432;
/// RoPE table padding past `LMAX` (`4096 + 256 = 4352`).
pub const ROPE_PAD: usize = dflash2::ROPE_PAD as usize;
/// Default single-lane prompt widths that can initialize either lane against shared weights.
#[cfg(test)]
pub const DEFAULT_PROMPT_WIDTHS: [u64; 5] = [2, 4, 8, 32, 64];

/// Maximum single-lane prompt width supported in the aligned handoff buffer.
const MAX_HANDOFF_ROWS: u64 = 64;
/// Maximum DAG nodes allowed in one stock tiled graph (`g2cf-exec` `MAX_NODES`).
const MAX_DAG_NODES: usize = 1165;
/// Maximum direct predecessors per DAG node (`g2cf-exec` `MAX_EDGES`).
const MAX_DAG_EDGES: usize = 64;

/// Cache-line aligned layout of the drafter-owned control/handoff HBM buffer.
/// Holds shared `sp_depth[0..64]` plus per-lane `cursor`, `a_out`, `cursor_out`,
/// and `tokens[0..64]`, each starting on a distinct 128-byte cache line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HandoffLayout;

impl HandoffLayout {
    const DEPTH_OFF: u64 = 0;
    const DEPTH_CAP: u64 = MAX_HANDOFF_ROWS * 4; // 256 bytes (2 cache lines)
    const SLOT_STRIDE: u64 = 640; // 128 + 128 + 128 + 256
    const CURSOR_REL: u64 = 0;
    const A_OUT_REL: u64 = CACHE_LINE;
    const CURSOR_OUT_REL: u64 = 2 * CACHE_LINE;
    const TOKENS_REL: u64 = 3 * CACHE_LINE;

    /// Total bytes of the aligned handoff buffer (1536 bytes).
    pub const BYTES: u64 = Self::DEPTH_CAP + BATCH_LANES as u64 * Self::SLOT_STRIDE;

    // TODO(rusty-bends-overhaul): Every handoff view is cache-line aligned, strictly inside `handoff`, and pairwise disjoint across lanes.
    fn own(handoff: Span) -> Result<Span> {
        exact(handoff, Self::BYTES)
    }

    /// `sp_depth` view for `rows` (`1..=64`).
    pub fn depth(handoff: Span, rows: u64) -> Result<Span> {
        let h = Self::own(handoff)?;
        if rows == 0 || rows > MAX_HANDOFF_ROWS {
            return Err(format!("invalid handoff depth rows {rows}").into());
        }
        Ok(h.subspan(Self::DEPTH_OFF, 4 * rows)?)
    }

    fn slot_base(lane: usize) -> Result<u64> {
        if lane >= BATCH_LANES {
            return Err(format!("invalid drafter lane {lane}").into());
        }
        Ok(Self::DEPTH_CAP + lane as u64 * Self::SLOT_STRIDE)
    }

    /// Per-lane scalar `cursor` (`[1]` I32 = 4 bytes).
    pub fn cursor(handoff: Span, lane: usize) -> Result<Span> {
        let h = Self::own(handoff)?;
        Ok(h.subspan(Self::slot_base(lane)? + Self::CURSOR_REL, 4)?)
    }

    /// Per-lane scalar `a_out` (`[1]` I32 = 4 bytes).
    pub fn a_out(handoff: Span, lane: usize) -> Result<Span> {
        let h = Self::own(handoff)?;
        Ok(h.subspan(Self::slot_base(lane)? + Self::A_OUT_REL, 4)?)
    }

    /// Per-lane scalar `cursor_out` (`[1]` I32 = 4 bytes).
    pub fn cursor_out(handoff: Span, lane: usize) -> Result<Span> {
        let h = Self::own(handoff)?;
        Ok(h.subspan(Self::slot_base(lane)? + Self::CURSOR_OUT_REL, 4)?)
    }

    /// Per-lane `tokens` (`[1, rows]` I32 = `4 * rows` bytes).
    pub fn tokens(handoff: Span, lane: usize, rows: u64) -> Result<Span> {
        let h = Self::own(handoff)?;
        if rows == 0 || rows > MAX_HANDOFF_ROWS {
            return Err(format!("invalid handoff token rows {rows}").into());
        }
        Ok(h.subspan(Self::slot_base(lane)? + Self::TOKENS_REL, 4 * rows)?)
    }

    /// Canonical `[0, 1, ..., 63]` bytes for one-time initialization of `sp_depth`.
    pub fn depth_init_bytes() -> Vec<u8> {
        (0..MAX_HANDOFF_ROWS as i32)
            .flat_map(i32::to_le_bytes)
            .collect()
    }
}

/// Optional target-owned device spans for one slot's control/handoff inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(test)]
pub struct SlotHandoffSpans {
    pub cursor: Span,
    pub tokens: Span,
    pub a_out: Span,
    pub cursor_out: Span,
}

/// How step control/handoff scalars (`sp_depth`, per-slot `cursor`/`tokens`/`a_out`/`cursor_out`)
/// are bound into the B=2 drafter DAG.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchHandoff {
    /// Bind against the drafter's own aligned [`HandoffLayout`] buffer (uploaded per step).
    Owned,
    /// Bind directly against target-owned, cache-line-aligned device spans.
    #[cfg(test)]
    External {
        sp_depth: Span,
        slots: [SlotHandoffSpans; BATCH_LANES],
    },
}

/// Target residual tap sources (`L19`, `L23`, `L27`, `L31`, `L35` 4-stream HC outputs
/// `[8192, rows]` BF16) and the shared target `embed_table` (`[2048, 248320]` BF16).
///
/// Decoupled from `RowsBindings` so any B=2 target planner layout can adapt cleanly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetTapSources {
    pub rows: u64,
    pub layers: [Span; 5],
    pub embed_table: Span,
}

impl TargetTapSources {
    /// Construct and validate explicit device spans for the five tap layers and `embed_table`.
    // TODO(rusty-bends-overhaul): All five 4-stream tap inputs and embed_table have exact extents, cache-line alignment and pairwise disjointness.
    pub fn from_spans(rows: u64, layers: [Span; 5], embed_table: Span) -> Result<Self> {
        if !matches!(rows, 2 | 4 | 8 | 32 | 64) {
            return Err(format!("unsupported target tap width {rows}").into());
        }
        let want_layer = 4 * tap_bytes(rows);
        let want_embed = 2 * HIDDEN as u64 * VOCAB as u64;
        for (i, &span) in layers.iter().enumerate() {
            exact(span, want_layer)
                .map_err(|e| format!("target tap layer {} ({}): {e}", LAYERS_OF_INTEREST[i], i))?;
        }
        exact(embed_table, want_embed).map_err(|e| format!("target embed_table: {e}"))?;
        let mut all = [layers[0], layers[1], layers[2], layers[3], layers[4], embed_table];
        for i in 0..all.len() {
            for j in 0..i {
                if all[i].overlaps(all[j]) {
                    return Err("target tap sources overlap each other or embed_table".into());
                }
            }
        }
        let _ = &mut all;
        Ok(Self {
            rows,
            layers,
            embed_table,
        })
    }

    /// Extract parity-invariant tap sources directly from a target [`RowsBindings`].
    pub fn from_rows_bindings(verify: &RowsBindings<'_>, rows: u64) -> Result<Self> {
        let get = |name: &str| -> Result<Span> {
            let a = verify.tensor(name, false)?;
            if a != verify.tensor(name, true)? {
                return Err(format!("parity-dependent target tap {name}").into());
            }
            Ok(a)
        };
        let mut layers = [Span::default_zero(); 5];
        for (i, &l) in LAYERS_OF_INTEREST.iter().enumerate() {
            layers[i] = get(&format!("L{l}_R_out"))?;
        }
        let embed_table = verify.bank("embed_table")?;
        Self::from_spans(rows, layers, embed_table)
    }

    /// Split an 8-row B=2 target tap source into two disjoint, cache-line-aligned
    /// 4-row per-lane tap sources (`lane 0` = rows `0..4`, `lane 1` = rows `4..8`).
    // TODO(rusty-bends-overhaul): Each 4-row lane slice is 65536 bytes (cache-line aligned) and pairwise disjoint across lanes.
    #[cfg(test)]
    pub fn split_b2_lanes(&self) -> Result<[TargetTapSources; BATCH_LANES]> {
        if self.rows != B2_K3_TOTAL_ROWS {
            return Err(format!(
                "split_b2_lanes requires {B2_K3_TOTAL_ROWS}-row target taps, got {}",
                self.rows
            )
            .into());
        }
        let half = 4 * tap_bytes(K3_ROWS_PER_LANE);
        let mut out = Vec::with_capacity(BATCH_LANES);
        for lane in 0..BATCH_LANES {
            let mut layers = [Span::default_zero(); 5];
            for i in 0..5 {
                layers[i] = exact(self.layers[i].subspan(lane as u64 * half, half)?, half)?;
            }
            out.push(Self::from_spans(K3_ROWS_PER_LANE, layers, self.embed_table)?);
        }
        Ok([out[0], out[1]])
    }
}

/// Checked adapter capturing the five 4-stream HC-mean taps (`df_tap_0..4`) from
/// `rows` target rows (`rows = 8` for two independent 4-row sequences, or `2/4/8/32/64`
/// for single-lane prompt initialization) via the pinned `direct_q4_taps_gaudi2.o` kernel.
pub struct TapAdapter {
    #[cfg(test)]
    rows: u64,
    tap_views: [Span; 5],
    embed_table: Span,
    work: Work,
}

impl TapAdapter {
    /// Validate `sources` and `taps_out` against `forbidden` spans (drafter weights,
    /// lanes, scratch, handoff) and lower the 5-tap 4-stream HC-mean reduction kernel.
    // TODO(rusty-bends-overhaul): Tap reduction writes only its five disjoint [2048, rows] views and never aliases target inputs or drafter state.
    pub fn bind(sources: TargetTapSources, taps_out: Span, forbidden: &[Span]) -> Result<Self> {
        let rows = sources.rows;
        let each = tap_bytes(rows);
        let need = 5 * each;
        if !taps_out.address().is_multiple_of(CACHE_LINE) || taps_out.bytes() < need {
            return Err(format!(
                "taps buffer must be cache-line aligned with at least {need} bytes, got {taps_out:?}"
            )
            .into());
        }
        let active = taps_out.subspan(0, need)?;
        for &s in sources.layers.iter().chain(std::iter::once(&sources.embed_table)) {
            if s.overlaps(active) || forbidden.iter().any(|f| s.overlaps(*f)) {
                return Err("target tap source overlaps drafter storage".into());
            }
        }
        if forbidden.iter().any(|f| active.overlaps(*f)) {
            return Err("taps output overlaps drafter storage".into());
        }
        let mut args = Vec::with_capacity(10);
        for &src in &sources.layers {
            args.push(Tensor::dense(src, &[8192, rows as u32])?);
        }
        let mut tap_views = [Span::default_zero(); 5];
        for i in 0..5 {
            let dst = exact(active.subspan(i as u64 * each, each)?, each)?;
            tap_views[i] = dst;
            args.push(Tensor::dense(dst, &[HIDDEN as u32, rows as u32])?);
        }
        let work = Work::kernel(taps_program(rows)?, args)?;
        Ok(Self {
            #[cfg(test)]
            rows,
            tap_views,
            embed_table: sources.embed_table,
            work,
        })
    }

    /// The five `[2048, rows]` BF16 output views (`df_tap_0..4`).
    pub fn tap_views(&self) -> [Span; 5] {
        self.tap_views
    }

    /// For an 8-row B=2 capture, return lane `lane`'s 4-row `[2048, 4]` BF16 sub-views
    /// (`lane = 0`: rows `0..4`, `lane = 1`: rows `4..8`), guaranteed cache-line aligned and disjoint.
    // TODO(rusty-bends-overhaul): Lane 0 occupies rows 0..4 and Lane 1 occupies rows 4..8 of each 8-row tap view with zero overlap.
    #[cfg(test)]
    pub fn lane_tap_views(&self, lane: usize) -> Result<[Span; 5]> {
        if self.rows != B2_K3_TOTAL_ROWS {
            return Err(format!(
                "lane_tap_views requires {B2_K3_TOTAL_ROWS}-row B=2 capture, got {}",
                self.rows
            )
            .into());
        }
        if lane >= BATCH_LANES {
            return Err(format!("invalid drafter lane {lane}").into());
        }
        let lane_bytes = tap_bytes(K3_ROWS_PER_LANE);
        let offset = lane as u64 * lane_bytes;
        let mut out = [Span::default_zero(); 5];
        for i in 0..5 {
            out[i] = exact(self.tap_views[i].subspan(offset, lane_bytes)?, lane_bytes)?;
        }
        Ok(out)
    }

    pub fn embed_table(&self) -> Span {
        self.embed_table
    }
}

/// Complete HBM footprint plan for the B=2 shared-weight DFlash2 drafter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchMemoryPlan {
    /// Shared immutable drafter weights (`WeightsStorage::bytes`).
    pub weights: u64,
    /// Mutable storage of one lane (`LaneStorage::bytes`: caches + block state + `df_nofix`).
    pub lane_bytes: u64,
    /// Number of lanes (`2`).
    pub lanes: usize,
    /// Whole-step scratch slab (max across B=2 `[4, 4]` and configured single-lane prompt widths).
    pub scratch: u64,
    /// 5-layer HC-mean tap staging (max across B=2 8 rows and configured single-lane prompt widths).
    pub taps: u64,
    /// Aligned handoff buffer (`HandoffLayout::BYTES`).
    pub handoff: u64,
}

impl BatchMemoryPlan {
    /// Total HBM bytes across all six drafter allocations (checked against overflow).
    // TODO(rusty-bends-overhaul): Total HBM extent equals weights + lanes * lane_bytes + scratch + taps + handoff with no overflow.
    pub fn total_bytes(&self) -> Result<u64> {
        let all_lanes = self
            .lane_bytes
            .checked_mul(self.lanes as u64)
            .ok_or("batched drafter lane HBM overflow")?;
        [self.weights, all_lanes, self.scratch, self.taps, self.handoff]
            .into_iter()
            .try_fold(0u64, u64::checked_add)
            .ok_or_else(|| "batched drafter total HBM overflow".into())
    }

    /// `[weights, lane_state_total, scratch_taps_handoff]` matching `speculate::Plans::memory`.
    pub fn categories(&self) -> Result<[u64; 3]> {
        let state = self
            .lane_bytes
            .checked_mul(self.lanes as u64)
            .ok_or("batched drafter state overflow")?;
        let temp = self
            .scratch
            .checked_add(self.taps)
            .and_then(|v| v.checked_add(self.handoff))
            .ok_or("batched drafter scratch overflow")?;
        Ok([self.weights, state, temp])
    }
}

/// Concrete device spans carved for the B=2 shared-weight drafter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchCarve {
    pub weights: Span,
    pub lanes: [Span; BATCH_LANES],
    pub scratch: Span,
    pub taps: Span,
    pub handoff: Span,
}

impl BatchCarve {
    /// Verify all six allocations have exact/sufficient size, cache-line alignment,
    /// and pairwise disjointness.
    // TODO(rusty-bends-overhaul): Shared weights, both lane slabs, scratch, taps and handoff are cache-line aligned and pairwise disjoint.
    pub fn validate(&self, mem: &BatchMemoryPlan) -> Result<()> {
        exact(self.weights, mem.weights)?;
        for (j, &lane) in self.lanes.iter().enumerate() {
            exact(lane, mem.lane_bytes).map_err(|e| format!("lane {j} slab: {e}"))?;
        }
        if !self.scratch.address().is_multiple_of(CACHE_LINE) || self.scratch.bytes() < mem.scratch {
            return Err(format!(
                "batched drafter scratch must be aligned and >= {} bytes",
                mem.scratch
            )
            .into());
        }
        if !self.taps.address().is_multiple_of(CACHE_LINE) || self.taps.bytes() < mem.taps {
            return Err(format!(
                "batched drafter taps must be aligned and >= {} bytes",
                mem.taps
            )
            .into());
        }
        exact(self.handoff, mem.handoff)?;
        let all = self.all_spans();
        for i in 0..all.len() {
            for j in 0..i {
                if all[i].overlaps(all[j]) {
                    return Err("batched drafter carve allocations overlap".into());
                }
            }
        }
        Ok(())
    }

    fn all_spans(&self) -> [Span; 6] {
        [
            self.weights,
            self.lanes[0],
            self.lanes[1],
            self.scratch,
            self.taps,
            self.handoff,
        ]
    }
}

/// Per-lane input for one guarded drafter step (verify or prompt initialization).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaneStepInput {
    /// Context position of row 0 of this lane's step (`0..LMAX`).
    pub cursor: usize,
    /// Target tokens for all `rows` rows of this lane (every ID in `0..VOCAB`).
    pub tokens: Vec<i32>,
    /// Number of accepted / committed real rows (`1..=rows`).
    /// Sets `a_out = accepted - 1` and `cursor_out = cursor + accepted`.
    pub accepted: usize,
    /// First valid context position in this lane's ring (`<= cursor`, `0` if unbounded).
    pub floor: usize,
}

/// Validated per-lane scalar control words derived from [`LaneStepInput`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValidatedLaneStep {
    pub lane: usize,
    pub cursor: usize,
    pub a_out: usize,
    pub cursor_out: usize,
    pub anchor: i32,
    pub floor: usize,
}

/// Validated per-lane output of a `Mode::Full` draft step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaneDraftOutput {
    /// Anchor token (`tokens[accepted - 1]`).
    pub anchor: i32,
    /// Full 8-token drafted block (`[anchor, d0, ..., d6]`, `BLK = 8`).
    pub block_ids: [i32; BLOCK],
    /// K=3 verify block (`[anchor, d0, d1, d2]`, exact prefix of `block_ids`).
    pub k3_ids: [i32; K3_VERIFY_LEN],
    /// Next context cursor after accepted rows (`cursor + accepted`).
    pub next_cursor: usize,
}

/// Host-side per-lane cursor & ring-floor state tracked by [`BatchedDrafter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LaneStateTracker {
    pub pos: usize,
    pub floor: usize,
    pub ready: bool,
}

/// Validate one lane's cursor, slot, accepted count, tokens, and wrapping-ring safety.
// TODO(rusty-bends-overhaul): Reject bad lane indices, uninitialized lanes, out-of-range cursors, invalid tokens, and accepted counts that could alias the active attention window across a ring wrap.
pub fn validate_lane_step(
    lane: usize,
    rows: usize,
    lmax: usize,
    ring: usize,
    window: usize,
    state: &LaneStateTracker,
    input: &LaneStepInput,
) -> Result<ValidatedLaneStep> {
    if lane >= BATCH_LANES {
        return Err(format!("invalid drafter lane {lane} (expected 0..{BATCH_LANES})").into());
    }
    if !state.ready {
        return Err(format!("drafter lane {lane} is not reset/initialized").into());
    }
    if rows == 0 || !matches!(rows as u64, 2 | 4 | 8 | 32 | 64) {
        return Err(format!("invalid drafter step width {rows} for lane {lane}").into());
    }
    if input.tokens.len() != rows {
        return Err(format!(
            "lane {lane} expected {rows} tokens, got {}",
            input.tokens.len()
        )
        .into());
    }
    if input.accepted == 0 || input.accepted > rows {
        return Err(format!(
            "lane {lane} accepted count {} outside 1..={rows}",
            input.accepted
        )
        .into());
    }
    if input.floor != state.floor || input.floor > input.cursor || input.floor > lmax {
        return Err(format!(
            "lane {lane} floor {} inconsistent with state floor {} / cursor {} / lmax {lmax}",
            input.floor, state.floor, input.cursor
        )
        .into());
    }
    if ring == 0 && input.floor != 0 {
        return Err(format!("lane {lane} non-zero floor {} requires ring caches", input.floor).into());
    }
    if input.cursor != state.pos {
        return Err(format!(
            "lane {lane} cursor {} does not match tracked position {}",
            input.cursor, state.pos
        )
        .into());
    }
    let end = input
        .cursor
        .checked_add(rows)
        .ok_or("drafter cursor overflow")?;
    if end > lmax {
        return Err(format!(
            "lane {lane} step [{}, {}) exceeds context limit {lmax}",
            input.cursor, end
        )
        .into());
    }
    let cursor_out = input
        .cursor
        .checked_add(input.accepted)
        .ok_or("drafter cursor_out overflow")?;
    if cursor_out > lmax || cursor_out + BLOCK > lmax + ROPE_PAD {
        return Err(format!(
            "lane {lane} cursor_out {cursor_out} exceeds context/RoPE bounds ({lmax}/{})",
            lmax + ROPE_PAD
        )
        .into());
    }
    if ring > 0 {
        // Uncommitted speculative/padded tail rows written past `cursor_out` must never wrap
        // into the active sliding window `[max(floor, cursor_out - (window - 1)), cursor_out)`.
        let uncommitted = rows - input.accepted;
        if rows > ring
            || ring < window + 256
            || uncommitted.checked_add(window).is_none_or(|span| span > ring)
        {
            return Err(format!(
                "lane {lane} ring {ring} cannot isolate window {window} from {uncommitted} uncommitted rows"
            )
            .into());
        }
    }
    for (row, &tok) in input.tokens.iter().enumerate() {
        if !(0..VOCAB as i32).contains(&tok) {
            return Err(format!("lane {lane} row {row} token {tok} outside 0..{VOCAB}").into());
        }
    }
    let a_out = input.accepted - 1;
    let anchor = input.tokens[a_out];
    Ok(ValidatedLaneStep {
        lane,
        cursor: input.cursor,
        a_out,
        cursor_out,
        anchor,
        floor: input.floor,
    })
}

/// Validate raw `next_ids` (`[8]` I32) read back from a lane after `Mode::Full`.
// TODO(rusty-bends-overhaul): Output block starts with the exact lane anchor and every drafted token lies in 0..VOCAB.
pub fn validate_lane_output(
    lane: usize,
    expected_anchor: i32,
    next_cursor: usize,
    raw_next_ids: &[i32],
) -> Result<LaneDraftOutput> {
    if lane >= BATCH_LANES {
        return Err(format!("invalid drafter lane {lane}").into());
    }
    if raw_next_ids.len() != BLOCK {
        return Err(format!(
            "lane {lane} expected {BLOCK} next_ids, got {}",
            raw_next_ids.len()
        )
        .into());
    }
    if raw_next_ids[0] != expected_anchor {
        return Err(format!(
            "lane {lane} next_ids anchor {} does not match expected {}",
            raw_next_ids[0], expected_anchor
        )
        .into());
    }
    if raw_next_ids.iter().any(|&t| !(0..VOCAB as i32).contains(&t)) {
        return Err(format!("lane {lane} next_ids contains out-of-vocab token: {raw_next_ids:?}").into());
    }
    let mut block_ids = [0i32; BLOCK];
    block_ids.copy_from_slice(raw_next_ids);
    let k3_ids = [block_ids[0], block_ids[1], block_ids[2], block_ids[3]];
    Ok(LaneDraftOutput {
        anchor: expected_anchor,
        block_ids,
        k3_ids,
        next_cursor,
    })
}

/// Validate a `df_nofix` floor reset for one lane.
pub fn validate_lane_floor(lane: usize, floor: usize, lmax: usize, ring: usize) -> Result<()> {
    if lane >= BATCH_LANES {
        return Err(format!("invalid drafter lane {lane}").into());
    }
    if floor > lmax {
        return Err(format!("lane {lane} floor {floor} exceeds context {lmax}").into());
    }
    if ring == 0 && floor != 0 {
        return Err(format!("lane {lane} non-zero floor {floor} requires ring caches").into());
    }
    Ok(())
}

/// Context-pass filter supporting both unprefixed (`ctx_*`) and per-slot (`s{j}_ctx_*`) nodes.
fn is_context_node(node: &str, lanes: usize) -> bool {
    if node.starts_with("ctx_") {
        return true;
    }
    if lanes > 1 {
        if let Ok((Some(_), rest)) = parse_slot_prefix(node, lanes) {
            return rest.starts_with("ctx_");
        }
    }
    false
}

struct ConnectedBatch<'a> {
    b: BatchedBindings<'a>,
    taps: Work,
    all_buffers: Vec<Span>,
}

/// Connect a B=2 [`BatchedDraftPlan`] onto `carve`, `sources`, and `handoff`.
// TODO(rusty-bends-overhaul): Every external input, tap view, shared weight, lane slab and scratch buffer is disjoint, exact and cache-line aligned.
fn connect_b2<'a>(
    plan: &'a BatchedDraftPlan,
    sources: TargetTapSources,
    carve: BatchCarve,
    handoff_mode: BatchHandoff,
) -> Result<ConnectedBatch<'a>> {
    if plan.geometry != BatchGeometry::b2_k3() {
        return Err("connect_b2 requires B=2 K=3 geometry".into());
    }
    if sources.rows != B2_K3_TOTAL_ROWS {
        return Err(format!(
            "connect_b2 requires {B2_K3_TOTAL_ROWS} target rows, got {}",
            sources.rows
        )
        .into());
    }
    let forbidden = [
        carve.weights,
        carve.lanes[0],
        carve.lanes[1],
        carve.scratch,
        carve.handoff,
    ];
    let adapter = TapAdapter::bind(sources, carve.taps, &forbidden)?;
    let mut external = BTreeMap::new();
    for (i, span) in adapter.tap_views().into_iter().enumerate() {
        external.insert(format!("df_tap_{i}"), span);
    }
    external.insert("embed_table".to_owned(), adapter.embed_table());
    let mut all_buffers = vec![
        carve.weights,
        carve.lanes[0],
        carve.lanes[1],
        carve.scratch,
        carve.taps,
        carve.handoff,
        sources.embed_table,
    ];
    all_buffers.extend(sources.layers);

    match handoff_mode {
        BatchHandoff::Owned => {
            external.insert(
                "sp_depth".to_owned(),
                HandoffLayout::depth(carve.handoff, K3_ROWS_PER_LANE)?,
            );
            for j in 0..BATCH_LANES {
                external.insert(format!("s{j}_cursor"), HandoffLayout::cursor(carve.handoff, j)?);
                external.insert(
                    format!("s{j}_tokens"),
                    HandoffLayout::tokens(carve.handoff, j, K3_ROWS_PER_LANE)?,
                );
                external.insert(format!("s{j}_a_out"), HandoffLayout::a_out(carve.handoff, j)?);
                external.insert(
                    format!("s{j}_cursor_out"),
                    HandoffLayout::cursor_out(carve.handoff, j)?,
                );
            }
        }
        #[cfg(test)]
        BatchHandoff::External { sp_depth, slots } => {
            let ext_spans = [
                sp_depth,
                slots[0].cursor,
                slots[0].tokens,
                slots[0].a_out,
                slots[0].cursor_out,
                slots[1].cursor,
                slots[1].tokens,
                slots[1].a_out,
                slots[1].cursor_out,
            ];
            for ext in ext_spans {
                if ext.overlaps(carve.handoff)
                    || sources.layers.iter().any(|l| ext.overlaps(*l))
                {
                    return Err("external handoff span overlaps taps or drafter handoff".into());
                }
            }
            external.insert("sp_depth".to_owned(), exact(sp_depth, 4 * K3_ROWS_PER_LANE)?);
            all_buffers.push(sp_depth);
            for (j, sl) in slots.iter().enumerate() {
                external.insert(format!("s{j}_cursor"), exact(sl.cursor, 4)?);
                external.insert(
                    format!("s{j}_tokens"),
                    exact(sl.tokens, 4 * K3_ROWS_PER_LANE)?,
                );
                external.insert(format!("s{j}_a_out"), exact(sl.a_out, 4)?);
                external.insert(format!("s{j}_cursor_out"), exact(sl.cursor_out, 4)?);
                all_buffers.extend([sl.cursor, sl.tokens, sl.a_out, sl.cursor_out]);
            }
        }
    }
    let tmp = carve.scratch.subspan(0, plan.scratch_bytes(Layout::Whole))?;
    let b = plan.bind(carve.weights, &carve.lanes, tmp, Layout::Whole, &external)?;
    Ok(ConnectedBatch {
        b,
        taps: adapter.work,
        all_buffers,
    })
}

/// Connect a single-lane prompt-init [`BatchedDraftPlan`] (`lanes == 1`) directly onto
/// `carve.weights` and `carve.lanes[lane]`, leaving the sibling lane completely untouched.
// TODO(rusty-bends-overhaul): Single-lane prompt init binds only the target lane's slab and never exposes or accesses the sibling lane's memory.
fn connect_single_lane<'a>(
    plan: &'a BatchedDraftPlan,
    lane: usize,
    sources: TargetTapSources,
    carve: BatchCarve,
) -> Result<ConnectedBatch<'a>> {
    if plan.geometry.lanes != 1 {
        return Err("connect_single_lane requires a 1-lane shared-weight plan".into());
    }
    if lane >= BATCH_LANES {
        return Err(format!("invalid drafter lane {lane}").into());
    }
    let rows = plan.geometry.rows_per_lane;
    if sources.rows != rows {
        return Err(format!(
            "connect_single_lane width mismatch: plan {rows} vs sources {}",
            sources.rows
        )
        .into());
    }
    let forbidden = [
        carve.weights,
        carve.lanes[0],
        carve.lanes[1],
        carve.scratch,
        carve.handoff,
    ];
    let adapter = TapAdapter::bind(sources, carve.taps, &forbidden)?;
    let mut external = BTreeMap::new();
    for (i, span) in adapter.tap_views().into_iter().enumerate() {
        external.insert(format!("df_tap_{i}"), span);
    }
    external.insert("embed_table".to_owned(), adapter.embed_table());
    external.insert("sp_depth".to_owned(), HandoffLayout::depth(carve.handoff, rows)?);
    external.insert("cursor".to_owned(), HandoffLayout::cursor(carve.handoff, lane)?);
    external.insert(
        "tokens".to_owned(),
        HandoffLayout::tokens(carve.handoff, lane, rows)?,
    );
    external.insert("a_out".to_owned(), HandoffLayout::a_out(carve.handoff, lane)?);
    external.insert(
        "cursor_out".to_owned(),
        HandoffLayout::cursor_out(carve.handoff, lane)?,
    );
    let tmp = carve.scratch.subspan(0, plan.scratch_bytes(Layout::Whole))?;
    let b = plan.bind(
        carve.weights,
        &[carve.lanes[lane]],
        tmp,
        Layout::Whole,
        &external,
    )?;
    let mut all_buffers = vec![
        carve.weights,
        carve.lanes[lane],
        carve.scratch,
        carve.taps,
        carve.handoff,
        sources.embed_table,
    ];
    all_buffers.extend(sources.layers);
    Ok(ConnectedBatch {
        b,
        taps: adapter.work,
        all_buffers,
    })
}

fn kernel_work_batched(
    k: &draft::Kernel,
    g: BatchGeometry,
    b: &BatchedBindings<'_>,
) -> Result<Work> {
    if let Some(launch) = draft::ops::launch_batched(k, g)? {
        let tensors = launch.tensors_batched(b)?;
        if draft::custom::contract_batched(k, g)?.is_some() {
            return Err("ambiguous batched drafter contract".into());
        }
        return Work::kernel(launch.program, tensors);
    }
    let Some(p) = draft::custom::contract_batched(k, g)? else {
        return Err(format!("missing batched Direct contract {} {}", k.node, k.guid).into());
    };
    let args = k
        .inputs
        .iter()
        .chain(&k.outputs)
        .map(|o| -> Result<Tensor> {
            let dims = o
                .dims
                .iter()
                .map(|&v| v.try_into())
                .collect::<std::result::Result<Vec<u32>, _>>()?;
            let d = o
                .dims
                .iter()
                .try_fold(o.element.bytes(), |s, &n| s.checked_mul(n))
                .ok_or("batched drafter tensor overflow")?;
            let part = exact(b.tensor(&o.name)?, d)?;
            Ok(Tensor::dense(part, &dims)?)
        })
        .collect::<Result<Vec<_>>>()?;
    Work::kernel(p, args)
        .map_err(|e| format!("batched drafter {} {}: {e}", k.guid, k.node).into())
}

#[derive(Clone, Copy)]
struct OpAccess {
    span: Span,
    write: bool,
    kind: TpcElement,
}

fn work_accesses(w: &Work, owned_buffers: &[Span]) -> Result<Vec<OpAccess>> {
    let resolve = |addr: u64, len: u64| -> Result<Span> {
        owned_buffers
            .iter()
            .find_map(|b| b.subspan(addr.checked_sub(b.address())?, len).ok())
            .ok_or_else(|| format!("matrix span ({addr:#x}, {len}) escapes owned buffers").into())
    };
    match w {
        Work::Matrix(Operation::Gemm(g)) => {
            let spans = g.matrix_spans();
            let mut out = Vec::with_capacity(3);
            for (i, (addr, len)) in spans.into_iter().enumerate() {
                out.push(OpAccess {
                    span: resolve(addr, len)?,
                    write: i == 2,
                    kind: TpcElement::Bf16,
                });
            }
            Ok(out)
        }
        Work::Matrix(Operation::Fp32(g)) => {
            let spans = g.matrix_spans();
            let mut out = Vec::with_capacity(3);
            for (i, (addr, len)) in spans.into_iter().enumerate() {
                out.push(OpAccess {
                    span: resolve(addr, len)?,
                    write: i == 2,
                    kind: if i == 2 {
                        TpcElement::F32
                    } else {
                        TpcElement::Bf16
                    },
                });
            }
            Ok(out)
        }
        Work::Kernel(p, args, _) => {
            if args.len() != p.spec.operands.len() {
                return Err("kernel operand count mismatch".into());
            }
            let mut out = Vec::with_capacity(args.len());
            for (arg, op) in args.iter().zip(p.spec.operands) {
                if !owned_buffers.iter().any(|b| b.contains(arg.buffer)) {
                    return Err(format!("kernel span {:?} escapes owned buffers", arg.buffer).into());
                }
                let (write, kind) = match *op {
                    g2cf_exec::tpc::Operand::Input(k) => (false, k),
                    g2cf_exec::tpc::Operand::Output(k) => (true, k),
                };
                out.push(OpAccess {
                    span: arg.buffer,
                    write,
                    kind,
                });
            }
            Ok(out)
        }
        _ => Err("unexpected work type in batched drafter".into()),
    }
}

/// Offline dataflow & single-assignment verifier mirroring `g2cf-exec/src/packets/dag/validate.rs`.
// TODO(rusty-bends-overhaul): Every byte written in the DAG is single-assignment, every read is completely covered by prior dense writers of matching dtype, and node/edge counts stay within g2cf-exec limits.
fn infer_and_verify_dataflow(ops: &[Work], owned_buffers: &[Span]) -> Result<Vec<Vec<usize>>> {
    if ops.is_empty() || ops.len() > MAX_DAG_NODES {
        return Err(format!("batched drafter op count {} outside 1..={MAX_DAG_NODES}", ops.len()).into());
    }
    let mut previous: Vec<(usize, OpAccess)> = Vec::new();
    let mut known: Vec<Vec<bool>> = Vec::with_capacity(ops.len());
    let mut edges: Vec<Vec<usize>> = Vec::with_capacity(ops.len());

    for (id, w) in ops.iter().enumerate() {
        let views = work_accesses(w, owned_buffers)?;
        // Single-op self-overlap check: a write may not overlap another access of the same op.
        for (i, a) in views.iter().enumerate() {
            if !a.write {
                continue;
            }
            for (j, b) in views.iter().enumerate() {
                if i != j && a.span.overlaps(b.span) {
                    return Err(format!("batched drafter op {id} write overlaps another operand").into());
                }
            }
        }
        let mut covered = vec![false; id];
        let mut inferred = Vec::new();
        for &(producer, old) in previous.iter().rev() {
            if !old.write {
                continue;
            }
            for v in &views {
                if v.write {
                    // Single assignment: no plain write may overlap an earlier read or write.
                    continue;
                }
                if old.span.overlaps(v.span) && !covered[producer] {
                    inferred.push(producer);
                    covered[producer] = true;
                    for (flag, &anc) in covered.iter_mut().zip(&known[producer]) {
                        *flag |= anc;
                    }
                }
            }
        }
        if inferred.len() > MAX_DAG_EDGES {
            return Err(format!("batched drafter op {id} exceeds {MAX_DAG_EDGES} edges").into());
        }
        // Check single assignment for writes and exact gapless coverage for reads.
        for v in &views {
            if v.write {
                if previous.iter().any(|(_, old)| old.span.overlaps(v.span)) {
                    return Err(format!(
                        "batched drafter op {id} violates single-assignment on {:?}",
                        v.span
                    )
                    .into());
                }
            } else {
                let mut writers: Vec<(usize, OpAccess)> = previous
                    .iter()
                    .copied()
                    .filter(|(_, old)| old.write && old.span.overlaps(v.span))
                    .collect();
                if writers.is_empty() {
                    continue;
                }
                let start = v.span.address();
                let end = start + v.span.bytes();
                for &(prod, old) in &writers {
                    if !covered[prod] || old.kind != v.kind {
                        return Err(format!(
                            "batched drafter op {id} read has unordered or mismatched writer {prod}"
                        )
                        .into());
                    }
                }
                writers.sort_unstable_by_key(|(_, old)| old.span.address());
                let mut cur = start;
                for (_, old) in writers {
                    let o_start = old.span.address();
                    let o_end = o_start + old.span.bytes();
                    if o_start > cur {
                        return Err(format!(
                            "batched drafter op {id} read has uncovered gap [{cur:#x}, {o_start:#x})"
                        )
                        .into());
                    }
                    cur = cur.max(o_end);
                }
                if cur < end {
                    return Err(format!(
                        "batched drafter op {id} read uncovered tail [{cur:#x}, {end:#x})"
                    )
                    .into());
                }
            }
        }
        inferred.reverse();
        edges.push(inferred);
        previous.extend(views.into_iter().map(|v| (id, v)));
        known.push(covered);
    }
    Ok(edges)
}

pub(super) struct BatchedStep {
    pub(super) ops: Vec<(Work, Vec<usize>)>,
    #[cfg(test)]
    pub(super) labels: Vec<String>,
    pub(super) stock: u32,
}

impl BatchedStep {
    // TODO(rusty-bends-overhaul): Every visible node is lowered once with verified dataflow edges, and every lane publishes all five context K/V ring layers.
    fn lower(plan: &BatchedDraftPlan, connected: ConnectedBatch<'_>, mode: Mode) -> Result<Self> {
        let mut work = vec![connected.taps];
        let mut labels = vec!["direct_q4_taps".to_owned()];
        let lanes = plan.geometry.lanes;
        let mut caches = vec![0usize; lanes];
        let mut nodes = 0usize;
        let mut seen = BTreeSet::new();

        if mode != Mode::Taps {
            draft::ops::section_batched(plan)?;
            for layer in &plan.levels {
                for node in layer {
                    if mode == Mode::Context && !is_context_node(node, lanes) {
                        continue;
                    }
                    if !seen.insert(node.as_str()) {
                        return Err(format!("duplicate batched draft node {node}").into());
                    }
                    nodes += 1;
                    match (
                        plan.kernels.iter().find(|k| k.node == *node),
                        plan.products.iter().find(|x| x.node == *node),
                    ) {
                        (Some(k), None) => {
                            if k.guid == "gaudium_ds_ctxr" {
                                let slot = if lanes == 1 {
                                    0
                                } else {
                                    parse_slot_prefix(&k.node, lanes)?
                                        .0
                                        .ok_or("missing slot prefix on batched ctxr")?
                                };
                                caches[slot] += 1;
                            }
                            work.push(kernel_work_batched(k, plan.geometry, &connected.b)?);
                            labels.push(node.clone());
                        }
                        (None, Some(v)) => match connected.b.product(v)? {
                            draft::Bound::Bf16(gs) => {
                                for (idx, g) in gs.into_iter().enumerate() {
                                    work.push(Work::Matrix(Operation::Gemm(g)));
                                    labels.push(format!("{node}_{idx}"));
                                }
                            }
                            draft::Bound::Fp32(gs) => {
                                for (idx, g) in gs.into_iter().enumerate() {
                                    work.push(Work::Matrix(Operation::Fp32(g)));
                                    labels.push(format!("{node}_{idx}"));
                                }
                            }
                        },
                        _ => return Err(format!("no unique batched work for {node}").into()),
                    }
                }
            }
            let expected_nodes = if mode == Mode::Context {
                13 + 5 * lanes
            } else {
                plan.kernels.len() + plan.products.len()
            };
            if nodes != expected_nodes || caches.iter().any(|&c| c != 5) {
                return Err(format!(
                    "batched draft coverage {nodes}/{expected_nodes}, caches={caches:?}"
                )
                .into());
            }
        }
        let edges = infer_and_verify_dataflow(&work, &connected.all_buffers)?;
        let stock = work.iter().map(Work::stock).sum();
        let work_count = work.len();
        let ops = work.into_iter().zip(edges).collect();
        if labels.len() != work_count {
            return Err("mismatched batched draft work labels".into());
        }
        Ok(Self { ops, #[cfg(test)] labels, stock })
    }

    fn prove(&self, images: &mut Images, pins: &Path) -> Result<()> {
        for (i, (op, after)) in self.ops.iter().enumerate() {
            if after.iter().any(|&j| j >= i) {
                return Err("unresolved predecessor in batched drafter".into());
            }
            if let Work::Kernel(p, _, _) = op {
                if !images.0.contains_key(p.file) {
                    images.0.insert(p.file, experts::object(pins, p.file)?);
                }
                images.check(p)?;
            }
        }
        Ok(())
    }
}

struct PreparedProgram<P> {
    dag: P,
    stock: u32,
}

trait DrafterPrepareOps {
    type Program;

    fn verify_lease(&mut self) -> Result<()>;
    fn prepare_dag(&mut self, step: BatchedStep) -> Result<Self::Program>;
    fn check_non_compact(&self, program: &Self::Program) -> Result<()>;
    fn verify_program(&mut self, program: &Self::Program) -> Result<()>;
    fn init_depth(&mut self, depth_bytes: &[u8]) -> Result<()>;
    fn release_program(&mut self, program: Self::Program) -> Result<()>;
}

struct LiveDrafterPrepareOps<'a> {
    session: &'a mut DagSession,
    lease: &'a Lease,
    images: &'a Images,
    handles: &'a mut Handles,
    handoff_buf: ResidentBuffer,
}

impl DrafterPrepareOps for LiveDrafterPrepareOps<'_> {
    type Program = PreparedDag;

    fn verify_lease(&mut self) -> Result<()> {
        self.lease.before_program()?;
        Ok(())
    }

    fn prepare_dag(&mut self, step: BatchedStep) -> Result<PreparedDag> {
        for (op, _) in &step.ops {
            if let Work::Kernel(p, _, _) = op {
                let k = self.images.check(p)?;
                if !self.handles.contains_key(p.file) {
                    self.handles.insert(
                        p.file,
                        self.session
                            .stage_kernel(&k)
                            .map_err(|e| format!("batched draft stage {}: {e}", p.file))?,
                    );
                }
            }
        }
        let images = self.images;
        let handles = &self.handles;
        self.session.prepare_tiled_mixed_pipeline(|binder| {
            let operations = step
                .ops
                .into_iter()
                .enumerate()
                .map(|(i, (w, _))| {
                    let op = match w {
                        Work::Matrix(op) => op,
                        Work::Kernel(p, args, params) => {
                            let k = images.check(&p)?;
                            let handle =
                                handles.get(p.file).ok_or("missing batched drafter kernel")?;
                            Operation::Tpc(
                                binder
                                    .tpc_launch(
                                        *handle,
                                        &k,
                                        &args,
                                        &params,
                                        p.space,
                                        Cache::Prefetch,
                                    )
                                    .map_err(|e| format!("batched draft op {i} {}: {e}", p.file))?,
                            )
                        }
                        Work::Routed(_, _) => return Err("unexpected routed drafter work".into()),
                    };
                    Ok(Node { op, after: vec![] })
                })
                .collect::<Result<Vec<_>>>()?;
            binder
                .with_tiled_dependencies(operations)
                .map_err(|e| format!("batched draft dependencies: {e}").into())
        })
    }

    fn check_non_compact(&self, dag: &PreparedDag) -> Result<()> {
        if dag.uses_compact_mme() {
            return Err("unexpected compact MME table in batched drafter".into());
        }
        Ok(())
    }

    fn verify_program(&mut self, dag: &PreparedDag) -> Result<()> {
        self.session.verify_program(dag)
    }

    fn init_depth(&mut self, depth_bytes: &[u8]) -> Result<()> {
        self.session.upload_range(self.handoff_buf, 0, depth_bytes)?;
        if self
            .session
            .download_range(self.handoff_buf, 0, depth_bytes.len() as u64)?
            != depth_bytes
        {
            return Err("batched drafter sp_depth readback mismatch".into());
        }
        Ok(())
    }

    fn release_program(&mut self, dag: PreparedDag) -> Result<()> {
        self.session.release(dag)
    }
}

fn release_programs<P>(
    programs: impl IntoIterator<Item = P>,
    mut release: impl FnMut(P) -> Result<()>,
) -> Vec<String> {
    let mut errs = Vec::new();
    for p in programs {
        if let Err(e) = release(p) {
            errs.push(e.to_string());
        }
    }
    errs
}

fn combine_prepare_errors(
    orig: Box<dyn std::error::Error>,
    teardown: Vec<String>,
) -> Box<dyn std::error::Error> {
    if teardown.is_empty() {
        orig
    } else {
        format!("{orig}; teardown release failed: {}", teardown.join("; ")).into()
    }
}

// TODO(rusty-bends-overhaul): a freshly prepared drafter DAG is released immediately if
// non-compact or verify_program checks fail, preserving both original and release errors.
fn prepare_checked_step<O: DrafterPrepareOps>(
    ops: &mut O,
    step: BatchedStep,
) -> Result<PreparedProgram<O::Program>> {
    let stock = step.stock;
    let dag = ops.prepare_dag(step)?;
    let check = (|| -> Result<()> {
        ops.check_non_compact(&dag)?;
        ops.verify_program(&dag)?;
        Ok(())
    })();
    match check {
        Ok(()) => Ok(PreparedProgram { dag, stock }),
        Err(orig) => {
            let teardown = release_programs([dag], |p| ops.release_program(p));
            Err(combine_prepare_errors(orig, teardown))
        }
    }
}

// TODO(rusty-bends-overhaul): any failure during B=2 drafter preparation (second DAG,
// sp_depth upload/readback, or final verify) releases every already-prepared DAG in LIFO
// order before returning, preserving both original and teardown errors.
fn prepare_b2_programs<O: DrafterPrepareOps>(
    ops: &mut O,
    b2_full_step: BatchedStep,
    b2_context_step: BatchedStep,
) -> Result<(PreparedProgram<O::Program>, PreparedProgram<O::Program>)> {
    let mut b2_full: Option<PreparedProgram<O::Program>> = None;
    let mut b2_context: Option<PreparedProgram<O::Program>> = None;

    let res = (|| -> Result<()> {
        ops.verify_lease()?;
        b2_full = Some(prepare_checked_step(ops, b2_full_step)?);
        ops.verify_lease()?;
        b2_context = Some(prepare_checked_step(ops, b2_context_step)?);
        let depth_bytes = HandoffLayout::depth_init_bytes();
        ops.init_depth(&depth_bytes)?;
        ops.verify_lease()?;
        ops.verify_program(&b2_full.as_ref().unwrap().dag)?;
        ops.verify_program(&b2_context.as_ref().unwrap().dag)?;
        Ok(())
    })();

    match res {
        Ok(()) => Ok((b2_full.unwrap(), b2_context.unwrap())),
        Err(orig) => {
            let mut to_release = Vec::with_capacity(2);
            if let Some(ctx) = b2_context.take() {
                to_release.push(ctx.dag);
            }
            if let Some(full) = b2_full.take() {
                to_release.push(full.dag);
            }
            let teardown = release_programs(to_release, |p| ops.release_program(p));
            Err(combine_prepare_errors(orig, teardown))
        }
    }
}

/// Offline-audited plans and authenticated kernel images for the B=2 K=3 shared-weight
/// drafter plus optional single-lane prompt initialization widths.
pub struct BatchedPlans {
    checkpoint: Checkpoint,
    b2: BatchedDraftPlan,
    prompt_plans: BTreeMap<u64, BatchedDraftPlan>,
    images: Images,
    memory: BatchMemoryPlan,
}

impl BatchedPlans {
    /// Open the DFlash2 checkpoint at `draft_dir`, plan B=2 K=3 + `prompt_widths`,
    /// verify shared-weight / per-lane layout compatibility, and authenticate all
    /// release kernel objects in `kernels_dir` before opening the device.
    pub fn create(
        draft_dir: &Path,
        kernels_dir: &Path,
        spec: &ModelSpec,
        prompt_widths: &[u64],
    ) -> Result<Self> {
        let ckpt = Checkpoint::open(draft_dir, spec, Options::direct())?;
        let reference = super::config(spec, draft_dir, LMAX)?;
        if ckpt.config() != &reference {
            return Err("unexpected B=2 DFlash2 checkpoint geometry".into());
        }
        let mut plans = Self::from_checkpoint(ckpt, spec, prompt_widths)?;
        plans.audit_images(kernels_dir)?;
        Ok(plans)
    }

    /// Build and offline-verify all graph, memory, and lowering invariants from an
    /// already-opened [`Checkpoint`] (does not require kernel binaries on disk until
    /// [`Self::audit_images`] is called).
    pub fn from_checkpoint(
        checkpoint: Checkpoint,
        spec: &ModelSpec,
        prompt_widths: &[u64],
    ) -> Result<Self> {
        let dc = checkpoint.config();
        if dc.taps != LAYERS_OF_INTEREST
            || dc.window != WINDOW as u64
            || dc.ring != RING as u64
            || dc.nvd != NV
            || checkpoint.lmax() != DIRECT_LMAX
            || dc.block != BLOCK as u64
            || !dc.is_causal
            || dc.lookup.rows != 0
        {
            return Err(format!(
                "unexpected B=2 DFlash2 geometry: lmax={} block={} window={} ring={} nvd={} causal={}",
                checkpoint.lmax(),
                dc.block,
                dc.window,
                dc.ring,
                dc.nvd,
                dc.is_causal
            )
            .into());
        }
        let b2 = checkpoint.plan_batched(spec, BatchGeometry::b2_k3())?;
        let mut prompt_plans = BTreeMap::new();
        for &rows in prompt_widths {
            let p = checkpoint.plan_batched(spec, BatchGeometry::single_lane(rows, DIRECT_LMAX))?;
            if p.weights != b2.weights || p.lane != b2.lane {
                return Err(format!(
                    "single-lane prompt width {rows} storage diverges from B=2 shared layout"
                )
                .into());
            }
            prompt_plans.insert(rows, p);
        }
        let mut scratch = b2.scratch_bytes(Layout::Whole);
        let mut taps = 5 * tap_bytes(B2_K3_TOTAL_ROWS);
        for (&rows, p) in &prompt_plans {
            scratch = scratch.max(p.scratch_bytes(Layout::Whole));
            taps = taps.max(5 * tap_bytes(rows));
        }
        let memory = BatchMemoryPlan {
            weights: b2.weights.bytes(),
            lane_bytes: b2.lane.bytes(),
            lanes: BATCH_LANES,
            scratch,
            taps,
            handoff: HandoffLayout::BYTES,
        };
        let _ = memory.total_bytes()?;

        let plans = Self {
            checkpoint,
            b2,
            prompt_plans,
            images: Images::default(),
            memory,
        };
        // Offline dry-run lowering check on a synthetic HBM arena (proves disjointness,
        // tap bindings, dataflow, single-assignment and alignment before opening hardware).
        plans.audit_lowering_offline(None)?;
        Ok(plans)
    }

    /// Authenticate every kernel object used by B=2 and configured prompt plans against `kernels_dir`.
    pub fn audit_images(&mut self, kernels_dir: &Path) -> Result<()> {
        let mut images = Images::default();
        self.audit_lowering_offline(Some((&mut images, kernels_dir)))?;
        self.images = images;
        Ok(())
    }

    fn audit_lowering_offline(&self, mut prove: Option<(&mut Images, &Path)>) -> Result<()> {
        let mut arena = Arena::hbm(0x1001_6000_0000_0000, 16 << 30)?;
        let carve = BatchCarve {
            weights: arena.persistent(self.memory.weights, CACHE_LINE)?,
            lanes: [
                arena.persistent(self.memory.lane_bytes, CACHE_LINE)?,
                arena.persistent(self.memory.lane_bytes, CACHE_LINE)?,
            ],
            scratch: arena.persistent(self.memory.scratch, CACHE_LINE)?,
            taps: arena.persistent(self.memory.taps, CACHE_LINE)?,
            handoff: arena.persistent(self.memory.handoff, CACHE_LINE)?,
        };
        carve.validate(&self.memory)?;
        let embed = arena.persistent(2 * HIDDEN as u64 * VOCAB as u64, CACHE_LINE)?;
        let max_rows = self
            .prompt_plans
            .keys()
            .copied()
            .chain(std::iter::once(B2_K3_TOTAL_ROWS))
            .max()
            .unwrap();
        let tap_backing: [Span; 5] = std::array::from_fn(|_| {
            arena
                .persistent(4 * tap_bytes(max_rows), CACHE_LINE)
                .expect("synthetic audit arena fits tap inputs")
        });
        let sources_for = |rows: u64| -> Result<TargetTapSources> {
            let mut layers = [Span::default_zero(); 5];
            for i in 0..5 {
                layers[i] = tap_backing[i].subspan(0, 4 * tap_bytes(rows))?;
            }
            TargetTapSources::from_spans(rows, layers, embed)
        };

        for mode in [Mode::Taps, Mode::Context, Mode::Full] {
            let step = BatchedStep::lower(
                &self.b2,
                connect_b2(&self.b2, sources_for(B2_K3_TOTAL_ROWS)?, carve, BatchHandoff::Owned)?,
                mode,
            )?;
            if let Some((ref mut imgs, dir)) = prove {
                step.prove(imgs, dir)?;
            }
        }
        for (&rows, plan) in &self.prompt_plans {
            for lane in 0..BATCH_LANES {
                for mode in [Mode::Context, Mode::Full] {
                    let step = BatchedStep::lower(
                        plan,
                        connect_single_lane(plan, lane, sources_for(rows)?, carve)?,
                        mode,
                    )?;
                    if let Some((ref mut imgs, dir)) = prove {
                        step.prove(imgs, dir)?;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn checkpoint(&self) -> &Checkpoint {
        &self.checkpoint
    }

    #[cfg(test)]
    pub fn b2_plan(&self) -> &BatchedDraftPlan {
        &self.b2
    }

    #[cfg(test)]
    pub fn prompt_plan(&self, rows: u64) -> Option<&BatchedDraftPlan> {
        self.prompt_plans.get(&rows)
    }

    #[cfg(test)]
    pub fn prompt_widths(&self) -> Vec<u64> {
        self.prompt_plans.keys().copied().collect()
    }

    pub fn memory(&self) -> BatchMemoryPlan {
        self.memory
    }

    /// Prepare only the synchronized four-row and context-only programs.
    pub fn prepare(
        &self,
        session: &mut DagSession,
        lease: &Lease,
        b2_taps: TargetTapSources,
        b2_handoff: BatchHandoff,
    ) -> Result<BatchedDrafter> {
        lease.verify()?;
        if !self.prompt_plans.is_empty() {
            return Err("single-lane prompt programs are offline only".into());
        }
        if b2_taps.rows != B2_K3_TOTAL_ROWS {
            return Err(format!(
                "B=2 drafter requires {B2_K3_TOTAL_ROWS}-row target taps, got {}",
                b2_taps.rows
            )
            .into());
        }
        let weights_buf = session.alloc_hbm(self.memory.weights)?;
        let lane0_buf = session.alloc_hbm(self.memory.lane_bytes)?;
        let lane1_buf = session.alloc_hbm(self.memory.lane_bytes)?;
        let scratch_buf = session.alloc_hbm(self.memory.scratch)?;
        let taps_buf = session.alloc_hbm(self.memory.taps)?;
        let handoff_buf = session.alloc_hbm(self.memory.handoff)?;
        let carve = BatchCarve {
            weights: weights_buf.span(),
            lanes: [lane0_buf.span(), lane1_buf.span()],
            scratch: scratch_buf.span(),
            taps: taps_buf.span(),
            handoff: handoff_buf.span(),
        };
        carve.validate(&self.memory)?;

        let mut handles = Handles::new();
        let b2_full_step = BatchedStep::lower(
            &self.b2,
            connect_b2(&self.b2, b2_taps, carve, b2_handoff)?,
            Mode::Full,
        )?;
        let b2_context_step = BatchedStep::lower(
            &self.b2,
            connect_b2(&self.b2, b2_taps, carve, b2_handoff)?,
            Mode::Context,
        )?;
        let mut ops = LiveDrafterPrepareOps {
            session,
            lease,
            images: &self.images,
            handles: &mut handles,
            handoff_buf,
        };
        let (b2_full, b2_context) = prepare_b2_programs(&mut ops, b2_full_step, b2_context_step)?;
        let b2_full = ProgramSet {
            dag: b2_full.dag,
            stock: b2_full.stock,
        };
        let b2_context = ProgramSet {
            dag: b2_context.dag,
            stock: b2_context.stock,
        };

        Ok(BatchedDrafter {
            weights_buf,
            lane_bufs: [lane0_buf, lane1_buf],
            scratch_buf,
            taps_buf,
            handoff_buf,
            carve,
            weights_storage: self.b2.weights.clone(),
            lane_storage: self.b2.lane.clone(),
            b2_handoff,
            b2_full,
            b2_context,
            states: [LaneStateTracker::default(); BATCH_LANES],
            weights_loaded: false,
        })
    }

    /// Upload all 95 shared immutable weights once with readback checks, verify
    /// `df_dv_ids`, and reset both lanes to clean empty state (`floor = 0`).
    pub fn load_weights(
        &self,
        session: &mut DagSession,
        lease: &Lease,
        dev: &mut BatchedDrafter,
        spec: &ModelSpec,
        target: &SafetensorsStore,
    ) -> Result<()> {
        let readout = store::readout(target, spec)?;
        let mut seen = BTreeSet::new();
        let loaded = self.checkpoint.stream_shared(
            &self.b2,
            spec,
            Some(readout),
            dev.carve.weights,
            |name, dst, bytes| {
                let mut write = || -> Result<()> {
                    lease.verify()?;
                    if !seen.insert(name.to_owned())
                        || bytes.len() as u64 != dst.bytes()
                        || !dev.carve.weights.contains(dst)
                    {
                        return Err("invalid shared drafter weight target".into());
                    }
                    let base = dst.address() - dev.carve.weights.address();
                    for (i, part) in bytes.chunks(8 << 20).enumerate() {
                        lease.before_program()?;
                        let at = base + ((i as u64) << 23);
                        session.upload_range(dev.weights_buf, at, part)?;
                        for off in [0, part.len().saturating_sub(128)] {
                            let expected = &part[off..][..(part.len() - off).min(128)];
                            if session.download_range(
                                dev.weights_buf,
                                at + off as u64,
                                expected.len() as u64,
                            )? != expected
                            {
                                return Err(format!("shared drafter weight mismatch {name}").into());
                            }
                        }
                    }
                    Ok(())
                };
                write().map_err(|e| format!("B=2 DFlash2 load {name}: {e}"))
            },
        )?;
        let want_count = self.b2.weights.regions().count();
        if loaded.tensors != 95 || loaded.bytes == 0 || loaded.tensors != want_count {
            return Err(format!(
                "shared drafter weights incomplete: loaded {} expected {want_count}",
                loaded.tensors
            )
            .into());
        }
        let dv_span = dev
            .weights_storage
            .tensor(dev.carve.weights, dflash2::DV_IDS)?;
        let dv_raw = session.download_range(
            dev.weights_buf,
            dv_span.address() - dev.weights_buf.address(),
            dv_span.bytes(),
        )?;
        let vocab = decode_i32s(&dv_raw)?;
        if vocab != self.checkpoint.draft_vocab(spec)
            || vocab.iter().any(|&id| !(0..VOCAB as i32).contains(&id))
        {
            return Err("invalid shared draft vocabulary readback".into());
        }
        dev.weights_loaded = true;
        for lane in 0..BATCH_LANES {
            dev.reset_lane(session, lease, &self.checkpoint, lane, 0)?;
        }
        dev.verify(session, lease)
    }
}

/// Live device owner for the B=2 K=3 shared-weight DFlash2 drafter.
pub struct BatchedDrafter {
    weights_buf: ResidentBuffer,
    lane_bufs: [ResidentBuffer; BATCH_LANES],
    scratch_buf: ResidentBuffer,
    taps_buf: ResidentBuffer,
    handoff_buf: ResidentBuffer,
    carve: BatchCarve,
    weights_storage: WeightsStorage,
    lane_storage: LaneStorage,
    b2_handoff: BatchHandoff,
    b2_full: ProgramSet,
    b2_context: ProgramSet,
    states: [LaneStateTracker; BATCH_LANES],
    weights_loaded: bool,
}

impl BatchedDrafter {
    /// All six resident HBM buffers owned by this drafter:
    /// `[weights, lane0, lane1, scratch, taps, handoff]`.
    pub fn resident_buffers(&self) -> [ResidentBuffer; 6] {
        [
            self.weights_buf,
            self.lane_bufs[0],
            self.lane_bufs[1],
            self.scratch_buf,
            self.taps_buf,
            self.handoff_buf,
        ]
    }

    pub fn lane_state(&self, lane: usize) -> Result<LaneStateTracker> {
        self.states
            .get(lane)
            .copied()
            .ok_or_else(|| format!("invalid drafter lane {lane}").into())
    }

    /// Verify every prepared DAG on `session`.
    pub fn verify(&self, session: &mut DagSession, lease: &Lease) -> Result<()> {
        lease.verify()?;
        session.verify_program(&self.b2_full.dag)?;
        session.verify_program(&self.b2_context.dag)?;
        Ok(())
    }

    /// Clear ONLY lane `lane`'s context caches and block state (never touching shared
    /// weights or the sibling lane) and write its `df_nofix` ring bound for `floor`.
    // TODO(rusty-bends-overhaul): Resetting one lane zeroes only its own [caches | state) prefix and installs a valid df_nofix bound without mutating shared weights or the other lane.
    pub fn reset_lane(
        &mut self,
        session: &mut DagSession,
        lease: &Lease,
        checkpoint: &Checkpoint,
        lane: usize,
        floor: usize,
    ) -> Result<()> {
        validate_lane_floor(lane, floor, LMAX as usize, RING)?;
        let buf = self.lane_bufs[lane];
        let slab = self.carve.lanes[lane];
        let clear = self.lane_storage.cleared(slab)?;
        let zeros = vec![0u8; 2 << 20];
        let mut off = clear.address() - slab.address();
        let end = off + clear.bytes();
        while off < end {
            lease.before_program()?;
            let len = (end - off).min(zeros.len() as u64);
            session.upload_range(buf, off, &zeros[..len as usize])?;
            off += len;
        }
        let bound_bytes = checkpoint.bound(floor as u64)?;
        let bound_span = self.lane_storage.bound_span(slab)?;
        let bound_off = bound_span.address() - slab.address();
        lease.verify()?;
        session.upload_range(buf, bound_off, &bound_bytes)?;
        if session.download_range(buf, bound_off, bound_span.bytes())? != bound_bytes {
            return Err(format!("lane {lane} df_nofix bound readback mismatch").into());
        }
        self.states[lane] = LaneStateTracker {
            pos: floor,
            floor,
            ready: true,
        };
        Ok(())
    }

    fn upload_lane_handoff(
        &self,
        session: &mut DagSession,
        lease: &Lease,
        step: ValidatedLaneStep,
        tokens: &[i32],
    ) -> Result<()> {
        let lane = step.lane;
        let rows = tokens.len() as u64;
        let base = self.carve.handoff.address();
        let put = |s: &mut DagSession, span: Span, bytes: &[u8]| -> Result<()> {
            lease.verify()?;
            if span.bytes() != bytes.len() as u64 {
                return Err("handoff transfer size mismatch".into());
            }
            s.upload_range(self.handoff_buf, span.address() - base, bytes)
        };
        put(
            session,
            HandoffLayout::cursor(self.carve.handoff, lane)?,
            &i32::try_from(step.cursor)?.to_le_bytes(),
        )?;
        put(
            session,
            HandoffLayout::a_out(self.carve.handoff, lane)?,
            &i32::try_from(step.a_out)?.to_le_bytes(),
        )?;
        put(
            session,
            HandoffLayout::cursor_out(self.carve.handoff, lane)?,
            &i32::try_from(step.cursor_out)?.to_le_bytes(),
        )?;
        let tok_bytes: Vec<u8> = tokens.iter().flat_map(|v| v.to_le_bytes()).collect();
        put(
            session,
            HandoffLayout::tokens(self.carve.handoff, lane, rows)?,
            &tok_bytes,
        )?;
        Ok(())
    }

    fn run_program(&self, session: &mut DagSession, lease: &Lease, p: &ProgramSet) -> Result<()> {
        lease.verify()?;
        if crate::signals::term_requested() {
            return Err(STOPPED_BETWEEN_PROGRAMS.into());
        }
        let r = session.run(&p.dag)?;
        if (r.mme_passthrough, r.mme_patched, r.mme_skipped) != (p.stock, 0, 0) {
            return Err(Failed::step_refused(format!(
                "batched draft dispatch reports {}/{}/{} expected {}",
                r.mme_passthrough, r.mme_patched, r.mme_skipped, p.stock
            ))
            .into());
        }
        Ok(())
    }

    fn read_lane_next_ids(
        &self,
        session: &mut DagSession,
        lease: &Lease,
        lane: usize,
    ) -> Result<Vec<i32>> {
        lease.verify()?;
        let slab = self.carve.lanes[lane];
        let span = self.lane_storage.tensor(slab, "next_ids")?;
        let raw = session.download_range(
            self.lane_bufs[lane],
            span.address() - slab.address(),
            span.bytes(),
        )?;
        decode_i32s(&raw)
    }

    /// Execute one B=2 K=3 drafter step across BOTH lanes in a single shared-weight DAG.
    ///
    /// - `context_only == true`: updates both lanes' 5 context KV rings (`Mode::Context`)
    ///   without running the block pass (returns `Ok(None)`).
    /// - `context_only == false`: updates both lanes' context rings AND drafts both lanes'
    ///   next `BLK = 8` blocks (`Mode::Full`), returning validated [`LaneDraftOutput`]
    ///   (including both `block_ids: [i32; 8]` and `k3_ids: [i32; 4]`) for each lane.
    pub fn run_b2_step(
        &mut self,
        session: &mut DagSession,
        lease: &Lease,
        inputs: [&LaneStepInput; BATCH_LANES],
        context_only: bool,
    ) -> Result<Option<[LaneDraftOutput; BATCH_LANES]>> {
        if !self.weights_loaded {
            return Err("batched drafter weights are not loaded".into());
        }
        let v0 = validate_lane_step(
            0,
            K3_ROWS_PER_LANE as usize,
            LMAX as usize,
            RING,
            WINDOW,
            &self.states[0],
            inputs[0],
        )?;
        let v1 = validate_lane_step(
            1,
            K3_ROWS_PER_LANE as usize,
            LMAX as usize,
            RING,
            WINDOW,
            &self.states[1],
            inputs[1],
        )?;
        if matches!(self.b2_handoff, BatchHandoff::Owned) {
            self.upload_lane_handoff(session, lease, v0, &inputs[0].tokens)?;
            self.upload_lane_handoff(session, lease, v1, &inputs[1].tokens)?;
        }
        let program = if context_only {
            &self.b2_context
        } else {
            &self.b2_full
        };
        self.run_program(session, lease, program)?;
        self.states[0].pos = v0.cursor_out;
        self.states[1].pos = v1.cursor_out;
        if context_only {
            return Ok(None);
        }
        let raw0 = self.read_lane_next_ids(session, lease, 0)?;
        let raw1 = self.read_lane_next_ids(session, lease, 1)?;
        let out0 = validate_lane_output(0, v0.anchor, v0.cursor_out, &raw0)?;
        let out1 = validate_lane_output(1, v1.anchor, v1.cursor_out, &raw1)?;
        Ok(Some([out0, out1]))
    }

    /// Release all prepared DAGs on `session` before device teardown.
    pub fn release(self, session: &mut DagSession) -> Result<()> {
        let errs = release_programs([self.b2_context.dag, self.b2_full.dag], |dag| {
            session.release(dag)
        });
        if errs.is_empty() {
            Ok(())
        } else {
            Err(format!("batched drafter release failed: {}", errs.join("; ")).into())
        }
    }
}

fn decode_i32s(bytes: &[u8]) -> Result<Vec<i32>> {
    let (chunks, rem) = bytes.as_chunks::<4>();
    if !rem.is_empty() {
        return Err("truncated i32 drafter readback".into());
    }
    Ok(chunks.iter().copied().map(i32::from_le_bytes).collect())
}

// Helper for fixed-size Span array initialization before filling every slot.
trait SpanExt {
    fn default_zero() -> Self;
}

impl SpanExt for Span {
    fn default_zero() -> Self {
        Arena::hbm(0x1001_6000_0000_0000, CACHE_LINE)
            .expect("valid sentinel span")
            .backing()
    }
}

#[cfg(test)]
mod tests;
