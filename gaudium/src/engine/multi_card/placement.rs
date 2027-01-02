//! Model-agnostic N-card contiguous block placement planner (all Direct families, 1..=8 cards).
//!
//! Assigns any model's sequential block range `0..B` across `N >= 1` cards using exact minimax
//! dynamic programming over measured byte counts ([`BlockBytes`], [`BoundaryBytes`]).
//!
//! - `N = 1` is the base case of the exact same code.
//! - Card `0` carries the embedding table. Every card carries the optional vision tower.
//! - Card `N - 1` always carries the final readout / LM head (and optional drafter).
//! - Blocks execute sequentially on each card, so transient scratch HBM is shared (`max`) across
//!   blocks placed on the same card while weights, per-lane KV/state, prefix slots, and route
//!   tables sum.
//! - When no contiguous placement fits within card HBM or command-pool limits, [`plan_placement`]
//!   refuses before any card is opened and reports exact byte/GiB numbers and the tightest card.

use super::describe::{BlockBytes, BoundaryBytes, ModelClusterDesc, ResidualContract};
use super::pci::PciAddr;
use crate::engine::direct_hbm::{self, gib, no_room};
use std::fmt;

/// Default Direct-SCAL session overhead per card.
pub const DEFAULT_SESSION_RESERVE_BYTES: u64 = crate::engine::shared::session_size::STOCK_RESERVE;

/// Default SCAL `hbm_shared` command capacity per card (128 MiB stock/compact).
pub const DEFAULT_COMMAND_POOL_BYTES: u64 = g2cf_exec::runtime::dag::MAX_STOCK_SHARED_BYTES;

/// Wide SCAL `hbm_shared` command capacity per card (224 MiB routed/wide override).
pub const WIDE_COMMAND_POOL_BYTES: u64 = g2cf_exec::runtime::dag::MAX_COMPACT_WIDE_SHARED_BYTES;

/// One block's measured memory and relative compute description handed to the placement planner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockPlacementItem {
    pub block_index: usize,
    pub kind_label: &'static str,
    pub bytes: BlockBytes,
    /// Relative decode compute cost weight (`0` = HBM-only placement).
    pub compute_cost: u64,
}

/// Hardware capacity of one candidate card in the chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CardBudget {
    /// Canonical PCI address of this card (stage order matches caller order).
    pub pci: PciAddr,
    /// Usable Direct-SCAL HBM budget (`direct_hbm::limit_of(dram_size_bytes)`).
    pub usable_hbm_bytes: u64,
    /// Per-card SCAL session reserve (headroom + command pool + setup pages + H6).
    pub session_reserve_bytes: u64,
    /// Maximum prepared command + staged kernel bytes allowed in SCAL `hbm_shared`.
    pub command_pool_bytes: u64,
}

impl CardBudget {
    /// Standard HL-225 budget from a card's probed total DRAM size.
    pub fn from_dram_bytes(pci: PciAddr, dram_size_bytes: u64, wide_commands: bool) -> Self {
        let cmd_pool = if wide_commands {
            WIDE_COMMAND_POOL_BYTES
        } else {
            DEFAULT_COMMAND_POOL_BYTES
        };
        let extra_cmd = cmd_pool.saturating_sub(DEFAULT_COMMAND_POOL_BYTES);
        Self {
            pci,
            usable_hbm_bytes: direct_hbm::limit_of(dram_size_bytes),
            session_reserve_bytes: DEFAULT_SESSION_RESERVE_BYTES.saturating_add(extra_cmd),
            command_pool_bytes: cmd_pool,
        }
    }

    /// Host-test budget matching a standard HL-225 (`direct_hbm::TEST_CARD_BYTES`).
    pub fn test_hl225(pci: PciAddr) -> Self {
        Self::from_dram_bytes(pci, direct_hbm::TEST_CARD_BYTES, false)
    }
}

/// Full model-agnostic input to [`plan_placement`].
#[derive(Clone, Debug)]
pub struct PlacementRequest {
    /// Short model label shown in memory reports and refusal messages.
    pub label: String,
    pub residual: ResidualContract,
    pub max_ctx: u64,
    pub lanes: usize,
    pub max_step_rows: u32,
    pub tile_rows: u32,
    pub prefix_slots: usize,
    /// Per-card deduplicated staged TPC kernel bytes (counted against `command_pool_bytes`).
    pub kernel_code_bytes_per_card: u64,
    /// Number of pipeline border staging buffers per card edge when `N > 1` (e.g. 2 for double buffering).
    pub border_buffers: u32,
    /// Measured bytes of every transformer block in sequential order `0..B`.
    pub blocks: Vec<BlockPlacementItem>,
    /// Embedding table pinned to card `0`.
    pub embedding: BoundaryBytes,
    /// Optional on-card vision tower replicated on every stage.
    pub vision: BoundaryBytes,
    /// Final norm / readout / LM head pinned to card `N - 1`.
    pub final_head: BoundaryBytes,
    /// Optional drafter pinned to card `N - 1`.
    pub drafter: BoundaryBytes,
    /// Ordered candidate cards (`len() >= 1`).
    pub cards: Vec<CardBudget>,
}

impl PlacementRequest {
    /// Builds a [`PlacementRequest`] directly from any family's [`ModelClusterDesc`].
    pub fn from_desc(desc: &ModelClusterDesc, cards: Vec<CardBudget>) -> Self {
        let blocks = desc
            .blocks
            .iter()
            .map(|b| BlockPlacementItem {
                block_index: b.block_index,
                kind_label: b.kind_label,
                bytes: b.bytes,
                compute_cost: b.compute_cost,
            })
            .collect();
        Self {
            label: desc.label.clone(),
            residual: desc.residual,
            max_ctx: desc.max_ctx,
            lanes: desc.lanes,
            max_step_rows: desc.max_step_rows,
            tile_rows: desc.tile_rows,
            prefix_slots: desc.prefix_slots,
            kernel_code_bytes_per_card: desc.kernel_code_bytes_per_card,
            border_buffers: desc.border_buffers,
            blocks,
            embedding: desc.embedding,
            vision: desc.vision,
            final_head: desc.final_head,
            drafter: desc.drafter,
            cards,
        }
    }
}

/// Detailed per-category HBM accounting for one placed card stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CardStagePlan {
    pub rank: usize,
    pub pci: PciAddr,
    /// Contiguous block range `[block_start, block_end)` owned by this card.
    pub block_start: usize,
    pub block_end: usize,
    pub has_embedding: bool,
    pub has_vision: bool,
    pub has_final_head: bool,
    pub has_drafter: bool,
    /// Resident weights of the stage's blocks and boundaries, with `shared_resident_bytes`.
    pub weights_bytes: u64,
    /// The part of `weights_bytes` the stage holds once for all of its blocks that need it
    /// (`BlockBytes::shared_resident`): the largest of its blocks'.
    pub shared_resident_bytes: u64,
    pub kv_cache_bytes: u64,
    pub state_bytes: u64,
    pub route_bytes: u64,
    pub activation_bytes: u64,
    pub scratch_bytes: u64,
    /// Rows of the widest writing step, and the work memory such steps have for themselves
    /// (scratch and borders) so that one can run while a prompt tile is half done. `0` bytes with
    /// one lane: then a step never meets a tile.
    pub step_rows: u32,
    pub step_work_bytes: u64,
    pub command_bytes: u64,
    pub session_reserve_bytes: u64,
    /// Total HBM bytes planned on this card (page-aligned arena + session reserve).
    pub total_hbm_bytes: u64,
    pub usable_hbm_bytes: u64,
    pub command_pool_bytes: u64,
    /// Peak host staging RAM needed while loading this card's weights.
    pub host_upload_scratch_bytes: u64,
    /// Sum of relative decode compute cost weights across blocks + boundary ops on this stage.
    pub compute_cost: u64,
}

impl CardStagePlan {
    /// Free HBM headroom left on this card after all planned allocations.
    pub fn headroom_bytes(&self) -> u64 {
        self.usable_hbm_bytes.saturating_sub(self.total_hbm_bytes)
    }

    /// Number of transformer blocks placed on this card.
    pub fn block_count(&self) -> usize {
        self.block_end - self.block_start
    }

    /// Whether this stage fits both HBM and SCAL command pool limits.
    pub fn fits(&self) -> bool {
        self.total_hbm_bytes <= self.usable_hbm_bytes
            && self.command_bytes <= self.command_pool_bytes
    }

    /// Excess HBM bytes over budget (`0` if it fits).
    pub fn hbm_overflow_bytes(&self) -> u64 {
        self.total_hbm_bytes.saturating_sub(self.usable_hbm_bytes)
    }

    /// Excess command bytes over SCAL shared pool (`0` if it fits).
    pub fn command_overflow_bytes(&self) -> u64 {
        self.command_bytes.saturating_sub(self.command_pool_bytes)
    }
}

/// Complete placement solution across `N` cards.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlacementPlan {
    pub label: String,
    pub stages: Vec<CardStagePlan>,
    pub max_ctx: u64,
    pub lanes: usize,
    pub tile_rows: u32,
    /// Bytes transferred per single-token residual border hop (`num_streams * hidden * elem_bytes`).
    pub border_token_bytes: u64,
    /// Bytes transferred per full prompt tile border hop (`tile_rows * border_token_bytes`).
    pub border_tile_bytes: u64,
    /// Sum of `total_hbm_bytes` across all cards.
    pub total_hbm_bytes: u64,
    /// Sum of `usable_hbm_bytes` across all cards.
    pub total_usable_hbm_bytes: u64,
    /// Peak host RAM needed if all cards load sequentially (`max_c host_upload_scratch_bytes`).
    pub host_upload_serial_bytes: u64,
    /// Peak host RAM needed if all cards load in parallel (`sum_c host_upload_scratch_bytes`).
    pub host_upload_parallel_bytes: u64,
}

impl fmt::Display for PlacementPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "{} placement across {} card(s) (ctx={}, lanes={}, tile={}, total {:.2}/{:.2} GiB):",
            self.label,
            self.stages.len(),
            self.max_ctx,
            self.lanes,
            self.tile_rows,
            gib(self.total_hbm_bytes),
            gib(self.total_usable_hbm_bytes)
        )?;
        for s in &self.stages {
            writeln!(
                f,
                "  card {} [{}]: blocks {}..{} ({}) | weights {:.2} + kv {:.2} + state {:.2} + scratch {:.2} + step work {:.2} + act/rt {:.2} + res {:.2} = {:.2}/{:.2} GiB (headroom {:.2} GiB, cmd {:.1}/{:.1} MiB)",
                s.rank,
                s.pci,
                s.block_start,
                s.block_end,
                s.block_count(),
                gib(s.weights_bytes),
                gib(s.kv_cache_bytes),
                gib(s.state_bytes),
                gib(s.scratch_bytes),
                gib(s.step_work_bytes),
                gib(s.activation_bytes + s.route_bytes),
                gib(s.session_reserve_bytes),
                gib(s.total_hbm_bytes),
                gib(s.usable_hbm_bytes),
                gib(s.headroom_bytes()),
                s.command_bytes as f64 / (1u64 << 20) as f64,
                s.command_pool_bytes as f64 / (1u64 << 20) as f64,
            )?;
        }
        Ok(())
    }
}

pub fn add(a: u64, b: u64) -> Result<u64, String> {
    a.checked_add(b)
        .ok_or_else(|| "multi-card placement byte calculation overflowed u64".to_string())
}

pub fn mul(a: u64, b: u64) -> Result<u64, String> {
    a.checked_mul(b)
        .ok_or_else(|| "multi-card placement byte multiplication overflowed u64".to_string())
}

pub fn page_align(bytes: u64) -> Result<u64, String> {
    bytes
        .checked_add(4095)
        .map(|n| n & !4095)
        .ok_or_else(|| "multi-card placement page alignment overflowed u64".to_string())
}

/// Evaluates the exact HBM and command footprint of assigning `block_start..block_end` to stage
/// `rank` out of `world_size` cards.
// TODO(proof #1217): every weight, KV cache, fixed state, prefix slot, route table,
// activation ping-pong buffer, border staging buffer, shared peak scratch, and SCAL reserve of
// `block_start..block_end` is counted in `total_hbm_bytes` without overflow.
// TODO(proof #1217): a stage counts the largest `shared_resident` of its blocks once, however
// many of them name it, and nothing when none does: never their sum, never less than any one of them.
fn eval_stage(
    req: &PlacementRequest,
    rank: usize,
    block_start: usize,
    block_end: usize,
    workspace: Option<BlockWorkspace>,
) -> Result<CardStagePlan, String> {
    let world_size = req.cards.len();
    let card = &req.cards[rank];
    let has_embedding = rank == 0;
    // Replicate the vision tower across every stage when enabled so multi-image requests encode
    // one whole image per card in parallel with zero inter-card exchanges inside the vision layers.
    let has_vision = req.vision.weights > 0 || req.vision.peak_scratch() > 0;
    let has_final_head = rank + 1 == world_size;
    let has_drafter = rank + 1 == world_size
        && (req.drafter.weights > 0
            || req.drafter.kv_cache_per_lane > 0
            || req.drafter.state_per_lane > 0);

    let mut weights_bytes = 0u64;
    let mut shared_resident_bytes = 0u64;
    let mut kv_per_lane = 0u64;
    let mut state_per_lane = 0u64;
    let mut prefix_per_slot = 0u64;
    let mut route_bytes = 0u64;
    let mut scratch_bytes = 0u64;
    let mut step_scratch = 0u64;
    let mut command_bytes = req.kernel_code_bytes_per_card;
    let mut host_upload_scratch_bytes = 0u64;
    let mut compute_cost = 0u64;

    for item in &req.blocks[block_start..block_end] {
        let b = &item.bytes;
        weights_bytes = add(weights_bytes, b.weights)?;
        shared_resident_bytes = shared_resident_bytes.max(b.shared_resident);
        kv_per_lane = add(kv_per_lane, b.kv_cache_per_lane)?;
        state_per_lane = add(state_per_lane, b.state_per_lane)?;
        prefix_per_slot = add(prefix_per_slot, b.prefix_state_per_slot)?;
        route_bytes = add(route_bytes, b.route_bytes)?;
        scratch_bytes = scratch_bytes.max(b.peak_scratch());
        step_scratch = step_scratch.max(b.step_scratch);
        command_bytes = add(command_bytes, b.command_bytes)?;
        host_upload_scratch_bytes = host_upload_scratch_bytes.max(b.host_upload_scratch);
        compute_cost = add(compute_cost, item.compute_cost)?;
    }
    weights_bytes = add(weights_bytes, shared_resident_bytes)?;

    let mut add_boundary = |bd: &BoundaryBytes| -> Result<(), String> {
        weights_bytes = add(weights_bytes, bd.weights)?;
        kv_per_lane = add(kv_per_lane, bd.kv_cache_per_lane)?;
        state_per_lane = add(state_per_lane, bd.state_per_lane)?;
        route_bytes = add(route_bytes, bd.route_bytes)?;
        scratch_bytes = scratch_bytes.max(bd.peak_scratch());
        step_scratch = step_scratch.max(bd.step_scratch);
        command_bytes = add(command_bytes, bd.command_bytes)?;
        host_upload_scratch_bytes = host_upload_scratch_bytes.max(bd.host_upload_scratch);
        compute_cost = add(compute_cost, bd.step_cost)?;
        Ok(())
    };

    if has_embedding {
        add_boundary(&req.embedding)?;
    }
    if has_vision {
        add_boundary(&req.vision)?;
    }
    if has_final_head {
        add_boundary(&req.final_head)?;
        add_boundary(&req.drafter)?;
    }

    if let Some(w) = workspace {
        // Writing keeps the residuals and optional query until the end of
        // the step. Peers keep their local layers even without a reader core.
        let kept = w.step_bytes(req, block_start..block_end, has_final_head)?;
        if kept != 0 {
            step_scratch = page_align(add(step_scratch.max(16 << 20), kept)?)?;
            if req.lanes == 1 {
                scratch_bytes = scratch_bytes.max(step_scratch);
            }
        }
    }
    let kv_cache_bytes = mul(kv_per_lane, req.lanes as u64)?;
    let lane_state = mul(state_per_lane, req.lanes as u64)?;
    let prefix_state = mul(prefix_per_slot, req.prefix_slots as u64)?;
    let state_bytes = add(lane_state, prefix_state)?;

    let max_rows = req.max_step_rows.max(req.tile_rows);
    let stream_buf = page_align(req.residual.bytes_for_rows(max_rows)?)?;
    let mut activation_bytes = mul(stream_buf, 2)?;
    if world_size > 1 {
        let borders = u64::from(rank > 0) + u64::from(rank + 1 < world_size);
        let border_slots = mul(borders, u64::from(req.border_buffers.max(1)))?;
        let border_bytes = mul(stream_buf, border_slots)?;
        activation_bytes = add(activation_bytes, border_bytes)?;
    }

    let step_work_bytes = if req.lanes > 1 {
        let border = page_align(req.residual.bytes_for_rows(req.max_step_rows)?)?;
        add(page_align(step_scratch)?, mul(border, if world_size > 1 { 2 } else { 0 })?)?
    } else {
        0
    };

    let arena = page_align(add(
        add(add(weights_bytes, kv_cache_bytes)?, add(state_bytes, route_bytes)?)?,
        add(add(activation_bytes, scratch_bytes)?, step_work_bytes)?,
    )?)?;
    let total_hbm_bytes = add(arena, card.session_reserve_bytes)?;

    Ok(CardStagePlan {
        rank,
        pci: card.pci.clone(),
        block_start,
        block_end,
        has_embedding,
        has_vision,
        has_final_head,
        has_drafter,
        weights_bytes,
        shared_resident_bytes,
        kv_cache_bytes,
        state_bytes,
        route_bytes,
        activation_bytes,
        scratch_bytes,
        step_rows: req.max_step_rows,
        step_work_bytes,
        command_bytes,
        session_reserve_bytes: card.session_reserve_bytes,
        total_hbm_bytes,
        usable_hbm_bytes: card.usable_hbm_bytes,
        command_pool_bytes: card.command_pool_bytes,
        host_upload_scratch_bytes,
        compute_cost,
    })
}

/// Computes the optimal contiguous block placement across `req.cards` (`N >= 1`).
///
/// Refuses with exact byte/GiB numbers (tagged via `direct_hbm::no_room`) when no contiguous
/// placement fits.
// TODO(proof #1217): every returned PlacementPlan covers blocks 0..B contiguously and
// disjointly, and every stage satisfies total_hbm_bytes <= usable_hbm_bytes and command_bytes <= command_pool_bytes.
pub fn plan_placement(req: &PlacementRequest) -> Result<PlacementPlan, String> {
    plan_placement_in(req, None, None)
}

/// The owner keeps a mirror and reader buffers. Every stage may also
/// have local outputs that must survive the last block of a writing step.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct BlockWorkspace {
    pub block: usize,
    pub bytes: u64,
    pub keep_all: bool,
    pub keep_one: Option<usize>,
    pub owner_row_bytes: u64,
}

impl BlockWorkspace {
    fn step_bytes(self, req: &PlacementRequest, blocks: std::ops::Range<usize>, last: bool) -> Result<u64, String> {
        let rows = req.max_step_rows;
        // The last output on a transmitting stage already lives in the border buffer.
        let local = blocks.start..blocks.end.saturating_sub(usize::from(!last));
        let planes = if self.keep_all { local.len() } else { usize::from(self.keep_one.is_some_and(|i| local.contains(&i))) };
        let tail = if blocks.contains(&self.block) { mul(u64::from(rows), self.owner_row_bytes)? } else { 0 };
        crate::decisions::rd_plane_extent(planes as u64, req.residual.bytes_for_rows(rows)?, tail, u64::MAX)
            .ok_or_else(|| "step reader extent overflow".into())
    }
}

/// [`plan_placement`] with session memory beside one block, and with a wish of the caller's own: a
/// supplied stage score minimizes its worst value across all fitting partitions. Ordinary requests
/// keep the compute comfort threshold and capacity fallback.
// TODO(proof #1217): every candidate and reconstructed range pays exactly its local workspace.
pub(crate) fn plan_placement_in(
    req: &PlacementRequest,
    workspace: Option<BlockWorkspace>,
    score: Option<&dyn Fn(&CardStagePlan) -> u64>,
) -> Result<PlacementPlan, String> {
    if workspace.is_some_and(|w| {
        w.block >= req.blocks.len() || w.bytes == 0 || w.keep_one.is_some_and(|i| i >= req.blocks.len())
    }) {
        return Err("invalid block workspace".into());
    }
    let evaluate = |rank, start, end| -> Result<CardStagePlan, String> {
        let mut s = eval_stage(req, rank, start, end, workspace)?;
        if let Some(w) = workspace.filter(|w| (start..end).contains(&w.block)) {
            s.session_reserve_bytes = add(s.session_reserve_bytes, w.bytes)?;
            s.total_hbm_bytes = add(s.total_hbm_bytes, w.bytes)?;
        }
        if let Some(score) = score {
            s.compute_cost = score(&s);
        }
        Ok(s)
    };
    let n = req.cards.len();
    let b = req.blocks.len();
    if n == 0 {
        return Err("placement requires at least one card".into());
    }
    if b == 0 {
        return Err("placement requires at least one model block".into());
    }
    if req.lanes == 0 || req.max_ctx == 0 || req.max_step_rows == 0 || req.tile_rows == 0 {
        return Err("placement requires nonzero lanes, max_ctx, max_step_rows, and tile_rows".into());
    }
    if n > b {
        return Err(format!(
            "cannot place {b} model blocks across {n} cards (more cards than blocks)"
        ));
    }
    for (idx, item) in req.blocks.iter().enumerate() {
        if item.block_index != idx {
            return Err(format!(
                "blocks must be ordered 0..{b}, found block_index {} at position {idx}",
                item.block_index
            ));
        }
    }

    let border_token_bytes = req.residual.bytes_per_row()?;
    let border_tile_bytes = req.residual.bytes_for_rows(req.tile_rows)?;

    const INF_PPM: u64 = u64::MAX;
    const COMFORTABLE_HBM_PPM: u64 = 950_000; // >= 5% extra headroom on top of usable_hbm_bytes before prioritizing compute balance
    let has_compute_costs = req.blocks.iter().any(|blk| blk.compute_cost > 0);
    // Prefix count of routed-expert blocks (`route_bytes > 0`) so compute-balanced DP can prefer
    // placing >= 1 routed block per stage whenever the model has at least `n` routed blocks.
    let mut routed_prefix = vec![0usize; b + 1];
    for (idx, blk) in req.blocks.iter().enumerate() {
        routed_prefix[idx + 1] = routed_prefix[idx] + usize::from(blk.bytes.route_bytes > 0);
    }
    let prefer_routed_per_stage = has_compute_costs && routed_prefix[b] >= n;
    let optimize = |u| score.is_some() || (has_compute_costs && u <= COMFORTABLE_HBM_PPM);

    let mut dp_feas = vec![vec![(INF_PPM, 0usize); b + 1]; n];
    let mut dp_any = vec![vec![(INF_PPM, 0usize); b + 1]; n];
    // Compute-balanced DP over HBM-comfortable placements: minimizes `(max_compute_cost, max_util_ppm)`.
    let mut dp_comp = vec![vec![((u64::MAX, INF_PPM), 0usize); b + 1]; n];
    // Same as `dp_comp`, additionally keeping >= 1 routed block on every stage so per-stage routed
    // schedules (e.g. `GAUDIUM_NEMO_STAGE_ORDER=time`) never encounter a 0-expert stage.
    // TODO(proof #1217): dp_comp_routed preserves contiguous 0..B coverage, fits(), and
    // routed_prefix[end] > routed_prefix[start] on every stage, falling back cleanly if infeasible.
    let mut dp_comp_routed = vec![vec![((u64::MAX, INF_PPM), 0usize); b + 1]; n];

    let util_ppm = |used: u64, budget: u64| -> u64 {
        if budget == 0 {
            return u64::MAX - 1;
        }
        ((u128::from(used) * 1_000_000) / u128::from(budget)).min(u128::from(u64::MAX - 1)) as u64
    };

    let max_first = b - (n - 1);
    for j in 1..=max_first {
        let st = evaluate(0, 0, j)?;
        let u = util_ppm(st.total_hbm_bytes, st.usable_hbm_bytes);
        dp_any[0][j] = (u, 0);
        if st.fits() {
            dp_feas[0][j] = (u, 0);
            if optimize(u) {
                dp_comp[0][j] = ((st.compute_cost, u), 0);
                if prefer_routed_per_stage && routed_prefix[j] > 0 {
                    dp_comp_routed[0][j] = ((st.compute_cost, u), 0);
                }
            }
        }
    }

    for c in 1..n {
        let min_j = c + 1;
        let max_j = b - (n - 1 - c);
        for j in min_j..=max_j {
            let mut best_f = (INF_PPM, 0usize);
            let mut best_a = (INF_PPM, 0usize);
            let mut best_c = ((u64::MAX, INF_PPM), 0usize);
            let mut best_cr = ((u64::MAX, INF_PPM), 0usize);
            for i in c..j {
                let st = evaluate(c, i, j)?;
                let u = util_ppm(st.total_hbm_bytes, st.usable_hbm_bytes);

                let prev_a = dp_any[c - 1][i].0;
                if prev_a != INF_PPM {
                    let cand_a = prev_a.max(u);
                    if cand_a < best_a.0 {
                        best_a = (cand_a, i);
                    }
                }

                if st.fits() {
                    let prev_f = dp_feas[c - 1][i].0;
                    if prev_f != INF_PPM {
                        let cand_f = prev_f.max(u);
                        if cand_f < best_f.0 {
                            best_f = (cand_f, i);
                        }
                    }
                    if optimize(u) {
                        let (prev_cc, prev_cu) = dp_comp[c - 1][i].0;
                        if prev_cc != u64::MAX {
                            let cand_c = (prev_cc.max(st.compute_cost), prev_cu.max(u));
                            if cand_c < best_c.0 {
                                best_c = (cand_c, i);
                            }
                        }
                        if prefer_routed_per_stage && routed_prefix[j] > routed_prefix[i] {
                            let (prev_rc, prev_ru) = dp_comp_routed[c - 1][i].0;
                            if prev_rc != u64::MAX {
                                let cand_r = (prev_rc.max(st.compute_cost), prev_ru.max(u));
                                if cand_r < best_cr.0 {
                                    best_cr = (cand_r, i);
                                }
                            }
                        }
                    }
                }
            }
            dp_feas[c][j] = best_f;
            dp_any[c][j] = best_a;
            dp_comp[c][j] = best_c;
            dp_comp_routed[c][j] = best_cr;
        }
    }

    let reconstruct = |starts: &[Vec<usize>]| -> Result<Vec<CardStagePlan>, String> {
        let mut ranges = vec![(0usize, 0usize); n];
        let mut cur = b;
        for c in (0..n).rev() {
            let start = starts[c][cur];
            ranges[c] = (start, cur);
            cur = start;
        }
        let mut stages = Vec::with_capacity(n);
        for (c, (start, end)) in ranges.into_iter().enumerate() {
            stages.push(evaluate(c, start, end)?);
        }
        Ok(stages)
    };

    if dp_feas[n - 1][b].0 == INF_PPM {
        let starts: Vec<Vec<usize>> = dp_any
            .iter()
            .map(|row| row.iter().map(|&(_, s)| s).collect())
            .collect();
        let closest = reconstruct(&starts)?;
        return Err(no_room(format_refusal(req, &closest)));
    }

    // (a supplied score is the whole wish of its caller; the routed preference goes with the usual costs)
    let stages = if score.is_none() && prefer_routed_per_stage && dp_comp_routed[n - 1][b].0 .0 != u64::MAX {
        let starts: Vec<Vec<usize>> = dp_comp_routed
            .iter()
            .map(|row| row.iter().map(|&(_, s)| s).collect())
            .collect();
        reconstruct(&starts)?
    } else if (has_compute_costs || score.is_some()) && dp_comp[n - 1][b].0 .0 != u64::MAX {
        let starts: Vec<Vec<usize>> = dp_comp
            .iter()
            .map(|row| row.iter().map(|&(_, s)| s).collect())
            .collect();
        reconstruct(&starts)?
    } else {
        let starts: Vec<Vec<usize>> = dp_feas
            .iter()
            .map(|row| row.iter().map(|&(_, s)| s).collect())
            .collect();
        reconstruct(&starts)?
    };
    if let Some(w) = workspace {
        let mut owners = 0;
        for s in &stages {
            let owns = (s.block_start..s.block_end).contains(&w.block);
            owners += usize::from(owns);
            let expected = add(req.cards[s.rank].session_reserve_bytes, if owns { w.bytes } else { 0 })?;
            if !s.fits() || s.session_reserve_bytes != expected {
                return Err("invalid solved stage workspace".into());
            }
        }
        if owners != 1 {
            return Err("missing or ambiguous workspace owner".into());
        }
    }
    debug_assert_eq!(stages.first().unwrap().block_start, 0);
    debug_assert_eq!(stages.last().unwrap().block_end, b);
    for w in stages.windows(2) {
        debug_assert_eq!(w[0].block_end, w[1].block_start);
    }

    let mut total_hbm_bytes = 0u64;
    let mut total_usable_hbm_bytes = 0u64;
    let mut host_upload_serial_bytes = 0u64;
    let mut host_upload_parallel_bytes = 0u64;
    for s in &stages {
        debug_assert!(s.fits());
        total_hbm_bytes = add(total_hbm_bytes, s.total_hbm_bytes)?;
        total_usable_hbm_bytes = add(total_usable_hbm_bytes, s.usable_hbm_bytes)?;
        host_upload_serial_bytes = host_upload_serial_bytes.max(s.host_upload_scratch_bytes);
        host_upload_parallel_bytes = add(host_upload_parallel_bytes, s.host_upload_scratch_bytes)?;
    }

    Ok(PlacementPlan {
        label: req.label.clone(),
        stages,
        max_ctx: req.max_ctx,
        lanes: req.lanes,
        tile_rows: req.tile_rows,
        border_token_bytes,
        border_tile_bytes,
        total_hbm_bytes,
        total_usable_hbm_bytes,
        host_upload_serial_bytes,
        host_upload_parallel_bytes,
    })
}

/// Optional replacement of a resident weight tensor. Savings are supplied by
/// the workload profile, in nanoseconds per step, never inferred from bytes.
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct WeightUpgrade {
    pub block: usize,
    pub extra_bytes: u64,
    pub saved_ns: u64,
    pub host_staging: u64,
    pub upload_hbm: u64,
}

/// Fix the ordinary placement first. A more expensive format cannot reclaim
/// context, move a stage boundary or borrow memory from another device.
/// Uploads within a stage are serial. Different cards may load concurrently.
// TODO(proof #1217): accepted resident bytes plus the largest transient upload fit each card, and concurrent staging fits the host.
#[cfg(test)]
pub(crate) fn plan_weight_upgrades(
    req: &PlacementRequest,
    mut candidates: Vec<WeightUpgrade>,
    host_available: u64,
) -> Result<(PlacementPlan, Vec<usize>), String> {
    let mut plan = plan_placement(req)?;
    if plan.host_upload_parallel_bytes > host_available {
        return Err("packed placement exceeds available host upload memory".into());
    }
    let mut seen = vec![false; req.blocks.len()];
    for item in &candidates {
        if item.block >= seen.len() || std::mem::replace(&mut seen[item.block], true) {
            return Err(format!("invalid or duplicate weight choice for block {}", item.block));
        }
    }
    candidates.retain(|c| c.saved_ns != 0);
    candidates.sort_by(|a, b| {
        let cost = |x: &WeightUpgrade, y: &WeightUpgrade| u128::from(x.extra_bytes) * u128::from(y.saved_ns);
        cost(a, b).cmp(&cost(b, a)).then(a.block.cmp(&b.block))
    });

    let mut trial = req.clone();
    let mut peak = vec![0; plan.stages.len()];
    let mut chosen = Vec::new();
    for item in candidates {
        let rank = plan.stages.partition_point(|s| s.block_end <= item.block);
        let stage = &plan.stages[rank];
        let before = trial.blocks[item.block].bytes;
        let bytes = &mut trial.blocks[item.block].bytes;
        bytes.weights = add(bytes.weights, item.extra_bytes)?;
        bytes.host_upload_scratch = before.host_upload_scratch.max(item.host_staging);

        let next = eval_stage(&trial, rank, stage.block_start, stage.block_end, None)?;
        let upload = peak[rank].max(item.upload_hbm);
        let host = add(
            plan.host_upload_parallel_bytes - stage.host_upload_scratch_bytes,
            next.host_upload_scratch_bytes,
        )?;
        if !next.fits() || upload > next.headroom_bytes() || host > host_available {
            trial.blocks[item.block].bytes = before;
            continue;
        }
        plan.total_hbm_bytes = add(plan.total_hbm_bytes - stage.total_hbm_bytes, next.total_hbm_bytes)?;
        plan.host_upload_parallel_bytes = host;
        plan.host_upload_serial_bytes = plan.host_upload_serial_bytes.max(next.host_upload_scratch_bytes);
        plan.stages[rank] = next;
        peak[rank] = upload;
        chosen.push(item.block);
    }
    Ok((plan, chosen))
}

fn format_refusal(req: &PlacementRequest, closest: &[CardStagePlan]) -> String {
    let total_need: u64 = closest.iter().map(|s| s.total_hbm_bytes).fold(0, u64::saturating_add);
    let total_cap: u64 = closest.iter().map(|s| s.usable_hbm_bytes).fold(0, u64::saturating_add);
    let sum_w: u64 = closest.iter().map(|s| s.weights_bytes).fold(0, u64::saturating_add);
    let sum_kv: u64 = closest.iter().map(|s| s.kv_cache_bytes).fold(0, u64::saturating_add);
    let sum_st: u64 = closest.iter().map(|s| s.state_bytes).fold(0, u64::saturating_add);
    let sum_sc: u64 = closest.iter().map(|s| s.scratch_bytes).fold(0, u64::saturating_add);
    let sum_res: u64 = closest
        .iter()
        .map(|s| s.session_reserve_bytes.saturating_add(s.activation_bytes).saturating_add(s.route_bytes))
        .fold(0, u64::saturating_add);

    let worst_hbm = closest.iter().max_by_key(|s| s.hbm_overflow_bytes());
    let worst_cmd = closest.iter().max_by_key(|s| s.command_overflow_bytes());

    let mut msg = format!(
        "{} does not fit on {} card(s) at ctx={}, lanes={}, tile={}: closest split needs {:.2} GiB total vs {:.2} GiB usable (weights {:.2} GiB, kv {:.2} GiB, state {:.2} GiB, scratch {:.2} GiB, acts/routes/reserves {:.2} GiB)",
        req.label,
        closest.len(),
        req.max_ctx,
        req.lanes,
        req.tile_rows,
        gib(total_need),
        gib(total_cap),
        gib(sum_w),
        gib(sum_kv),
        gib(sum_st),
        gib(sum_sc),
        gib(sum_res),
    );
    if let Some(s) = worst_hbm.filter(|s| s.hbm_overflow_bytes() > 0) {
        msg.push_str(&format!(
            "; tightest card {} [{}] (blocks {}..{}) needs {:.2} GiB vs {:.2} GiB budget (+{:.2} GiB over, {} bytes needed vs {} available)",
            s.rank,
            s.pci,
            s.block_start,
            s.block_end,
            gib(s.total_hbm_bytes),
            gib(s.usable_hbm_bytes),
            gib(s.hbm_overflow_bytes()),
            s.total_hbm_bytes, s.usable_hbm_bytes,
        ));
    }
    if let Some(s) = worst_cmd.filter(|s| s.command_overflow_bytes() > 0) {
        msg.push_str(&format!(
            "; card {} [{}] command pool needs {:.2} MiB vs {:.2} MiB limit (+{:.2} MiB over, {} bytes needed vs {} available)",
            s.rank,
            s.pci,
            s.command_bytes as f64 / (1u64 << 20) as f64,
            s.command_pool_bytes as f64 / (1u64 << 20) as f64,
            s.command_overflow_bytes() as f64 / (1u64 << 20) as f64,
            s.command_bytes, s.command_pool_bytes,
        ));
    }
    msg
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::multi_card::describe::{
        validate_tensor_split, BlockDesc, ExchangeOp, TensorDesc, TensorShardSpec,
    };

    /// Proves that any non-hardcoded transformer family (e.g. a 48-layer GQA+MoE model) flows
    /// cleanly through `ModelClusterDesc` -> `plan_placement` (1..=8 cards) AND `validate_tensor_split`.
    #[test]
    fn generic_second_family_plans_pipeline_and_validates_tensor_split() {
        let blocks: Vec<BlockDesc> = (0..48)
            .map(|i| BlockDesc {
                block_index: i,
                kind_label: "gqa_moe",
                bytes: BlockBytes {
                    weights: 2_800 << 20, // ~2.73 GiB/layer -> ~131 GiB total -> fits 2, 4, 8 cards
                    kv_cache_per_lane: 256 << 20,
                    state_per_lane: 0,
                    prefix_state_per_slot: 0,
                    step_scratch: 256 << 20,
                    tile_scratch: 512 << 20,
                    command_bytes: 512 << 10,
                    route_bytes: 16 << 20,
                    host_upload_scratch: 256 << 20,
                    shared_resident: 0,
                },
                compute_cost: 2_800 << 20,
                tensors: vec![
                    TensorDesc {
                        name: format!("L{i}.q_proj"),
                        total_bytes: 32 << 20,
                        shard: TensorShardSpec::HeadShard {
                            total_heads: 32,
                            min_heads_per_card: 1,
                        },
                        post_op_exchange: ExchangeOp::AllGather,
                        exchange_bytes_per_token: 8_192,
                    },
                    TensorDesc {
                        name: format!("L{i}.o_proj"),
                        total_bytes: 32 << 20,
                        shard: TensorShardSpec::RowShard {
                            total_rows: 4_096,
                            tile_align: 128,
                        },
                        post_op_exchange: ExchangeOp::AllGather,
                        exchange_bytes_per_token: 8_192,
                    },
                    TensorDesc {
                        name: format!("L{i}.moe.w1"),
                        total_bytes: 1_300 << 20,
                        shard: TensorShardSpec::ExpertSlice {
                            num_experts: 128,
                            hidden_dim: 2_048,
                            tile_align: 128,
                        },
                        post_op_exchange: ExchangeOp::AllGather,
                        exchange_bytes_per_token: 16_384,
                    },
                ],
            })
            .collect();

        let desc = ModelClusterDesc {
            label: "generic-48l-moe".into(),
            residual: ResidualContract::new(1, 4_096, 2).unwrap(),
            max_ctx: 131_072,
            lanes: 2,
            max_step_rows: 8,
            tile_rows: 256,
            prefix_slots: 0,
            kernel_code_bytes_per_card: 8 << 20,
            border_buffers: 2,
            blocks,
            embedding: BoundaryBytes {
                weights: 1_200 << 20,
                command_bytes: 256 << 10,
                ..Default::default()
            },
            vision: BoundaryBytes::default(),
            final_head: BoundaryBytes {
                weights: 1_200 << 20,
                command_bytes: 256 << 10,
                ..Default::default()
            },
            drafter: BoundaryBytes::default(),
            boundary_tensors: vec![],
        };

        // 1 card must refuse with exact numbers (131 GiB weights > 95 GiB).
        let c1 = vec![CardBudget::test_hl225(PciAddr { domain: 0, bus: 0x10, device: 0, function: 0 })];
        let err1 = plan_placement(&PlacementRequest::from_desc(&desc, c1)).unwrap_err();
        assert!(direct_hbm::is_no_room(&err1) && err1.contains("generic-48l-moe"), "{err1}");

        // 2, 4, and 8 cards place cleanly for Pipeline AND validate strictly for TensorSplit!
        for n in [2usize, 4, 8] {
            let cards: Vec<_> = (0..n)
                .map(|r| {
                    CardBudget::test_hl225(PciAddr {
                        domain: 0,
                        bus: 0x10 + r as u8,
                        device: 0,
                        function: 0,
                    })
                })
                .collect();
            let plan = plan_placement(&PlacementRequest::from_desc(&desc, cards)).unwrap();
            assert_eq!(plan.stages.len(), n);
            assert!(plan.stages.iter().all(|s| s.fits()));
            let tp = validate_tensor_split(&desc, n, true).unwrap();
            assert_eq!(tp.world_size, n);
            assert!(tp.strict_bit_equal);
        }
    }

    /// What the blocks of a stage share is counted once a stage: the largest any of them names,
    /// however many name it, and nothing on a card none of whose blocks does. It is memory like any
    /// other: it decides whether a stage fits and where the cut falls.
    #[test]
    fn a_stage_counts_what_its_blocks_share_once() {
        const GIB: u64 = 1 << 30;
        let req = |weights: u64, shared: &[u64], cards: u8| PlacementRequest {
            label: "shared".into(),
            residual: ResidualContract::new(1, 1024, 2).unwrap(),
            max_ctx: 4096,
            lanes: 1,
            max_step_rows: 1,
            tile_rows: 64,
            prefix_slots: 0,
            kernel_code_bytes_per_card: 0,
            border_buffers: 2,
            blocks: shared
                .iter()
                .enumerate()
                .map(|(block_index, &shared_resident)| BlockPlacementItem {
                    block_index,
                    kind_label: "block",
                    bytes: BlockBytes { weights, shared_resident, ..BlockBytes::default() },
                    compute_cost: 0,
                })
                .collect(),
            embedding: BoundaryBytes::default(),
            vision: BoundaryBytes::default(),
            final_head: BoundaryBytes::default(),
            drafter: BoundaryBytes::default(),
            cards: (0..cards).map(|r| CardBudget::test_hl225(PciAddr { domain: 0, bus: 0x10 + r, device: 0, function: 0 })).collect(),
        };
        let stage = |shared: &[u64]| plan_placement(&req(GIB, shared, 1)).unwrap().stages.remove(0);
        let none = stage(&[0; 6]);
        assert_eq!((none.shared_resident_bytes, none.weights_bytes), (0, 6 * GIB));
        // one block or all six: the same stage
        for shared in [[0, 0, 3 * GIB, 0, 0, 0], [3 * GIB; 6], [GIB, 3 * GIB, 2 * GIB, 0, 3 * GIB, 1]] {
            let s = stage(&shared);
            assert_eq!((s.shared_resident_bytes, s.weights_bytes), (3 * GIB, 9 * GIB), "{shared:?}");
            assert_eq!(s.total_hbm_bytes - none.total_hbm_bytes, 3 * GIB, "{shared:?}");
        }
        // each stage for itself: the card without such a block holds none
        let two = plan_placement(&req(GIB, &[0, 0, 0, 2 * GIB, 2 * GIB, 2 * GIB], 2)).unwrap();
        assert_eq!(two.stages.iter().map(|s| (s.block_count(), s.shared_resident_bytes, s.weights_bytes)).collect::<Vec<_>>(), [(3, 0, 3 * GIB), (3, 2 * GIB, 5 * GIB)]);
        let apart = plan_placement(&req(GIB, &[2 * GIB, 0, 0, 0, 0, 0], 2)).unwrap();
        assert_eq!(apart.stages.iter().map(|s| s.shared_resident_bytes).collect::<Vec<_>>(), [2 * GIB, 0]);
        // Six blocks of 14 GiB that share 6 GiB fit one card counted once (90 GiB); counted for
        // every block (120 GiB) they would not. One more gibibyte shared and the card refuses.
        let usable = CardBudget::test_hl225(PciAddr { domain: 0, bus: 0x10, device: 0, function: 0 });
        let room = usable.usable_hbm_bytes - usable.session_reserve_bytes;
        assert!((91 * GIB..120 * GIB).contains(&room), "{room}");
        let full = plan_placement(&req(14 * GIB, &[6 * GIB; 6], 1)).unwrap();
        assert_eq!(full.stages[0].weights_bytes, 90 * GIB);
        let over = plan_placement(&req(14 * GIB, &[room - 84 * GIB + GIB; 6], 1)).unwrap_err();
        assert!(direct_hbm::is_no_room(&over), "{over}");
    }
}
