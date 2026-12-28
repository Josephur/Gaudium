//! Batched B=2 and shared-weight single-lane DFlash2 drafter plans and bindings.
//!
//! Splits the drafter's HBM storage cleanly into:
//! - [`WeightsStorage`]: read-only drafter weights shared across all lanes (excludes
//!   per-lane `df_nofix`), loaded once and read once per batched step across both lanes;
//! - [`LaneStorage`]: one lane's mutable context caches, block K/V + output state, and
//!   context bound (`df_nofix`), identically laid out for every lane (`s0_`, `s1_`) and
//!   for single-lane prompt initialization (`lanes = 1`).
//!
//! All zero-copy last-axis `split`/`concat` views are checked for cache-line alignment.
//! Because `s0_df_ids_blk` and `s1_df_ids_blk` are 32 bytes each (not 128-byte aligned
//! when concatenated), the batched block embedding is lowered directly as two aligned
//! per-slot 8-row gathers into the two 32 KiB halves of `blk_x0`.
use super::super::transpose_bf16;
use super::lower::lower_product;
use super::{
    block_state, place, reduction, shape, tap_name, Block, Bound, Element, Form, Kernel, Layout,
    Matrix, Operand, Product, Region, Result, FOLD_SUM, TPC_TENSORS, WIDTHS,
};
use crate::engine::lm_head::{self, LmHeadPrecision};
use crate::engine::shared::drafts::dflash2;
use crate::engine::shared::drafts::dflash2::DFlash2Cfg;
use crate::engine::shared::drafts::dspine::StepSlot;
use crate::model_spec::{ModelFamily, ModelSpec};
use crate::synapse::ffi::SynDataType;
use crate::synapse::graph::{GraphBuilder, NodeId, TensorId, TensorView};
use g2cf_exec::arena::{Span, CACHE_LINE};
use g2cf_mme_desc::MAX_BF16_K;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Supported lane count for the batched B=2 K=3 drafter.
pub const BATCH_LANES: usize = 2;
/// Verify rows per lane for K=3 speculative decoding (`K + 1 = 4`).
pub const K3_ROWS_PER_LANE: u64 = 4;
/// Total target rows for B=2 K=3 (`2 * 4 = 8`).
pub const B2_K3_TOTAL_ROWS: u64 = BATCH_LANES as u64 * K3_ROWS_PER_LANE;
/// Context positions for the pinned Direct B=2 drafter.
pub const DIRECT_LMAX: u64 = 4096;

/// Geometry of a shared-weight drafter step (`lanes = 1` for single-lane prompt init,
/// `lanes = 2` for B=2 K=3 batched decoding / synchronized prompt priming).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchGeometry {
    pub lanes: usize,
    pub rows_per_lane: u64,
    pub lmax: u64,
}

impl BatchGeometry {
    /// Pinned B=2 K=3 geometry at 4096 context (two independent 4-row sequences = 8 target rows).
    pub const fn b2_k3() -> Self {
        Self {
            lanes: BATCH_LANES,
            rows_per_lane: K3_ROWS_PER_LANE,
            lmax: DIRECT_LMAX,
        }
    }

    /// Single-lane prompt/priming geometry sharing the exact same weight and lane storage layout.
    pub const fn single_lane(rows: u64, lmax: u64) -> Self {
        Self {
            lanes: 1,
            rows_per_lane: rows,
            lmax,
        }
    }

    /// Total target rows presented to the context pass (`lanes * rows_per_lane`).
    pub const fn total_rows(self) -> u64 {
        self.lanes as u64 * self.rows_per_lane
    }

    /// Total block rows drafted side-by-side (`lanes * block`, keeping `BLK = 8` per lane).
    pub const fn block_rows(self, block: u64) -> u64 {
        self.lanes as u64 * block
    }
}

/// Read-only drafter weights shared across all lanes (excludes per-lane `df_nofix`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WeightsStorage {
    regions: BTreeMap<String, Region>,
    bytes: u64,
}

impl WeightsStorage {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Every weight tensor with its unpadded byte size.
    #[cfg(test)]
    pub fn tensors(&self) -> impl Iterator<Item = (&str, u64)> {
        self.regions.iter().map(|(n, r)| (n.as_str(), r.bytes))
    }

    /// Every weight tensor in address order: `(name, offset, unpadded_bytes)`.
    pub fn regions(&self) -> impl Iterator<Item = (&str, u64, u64)> {
        let mut list: Vec<_> = self
            .regions
            .iter()
            .map(|(n, r)| (n.as_str(), r.offset, r.bytes))
            .collect();
        list.sort_unstable_by_key(|&(_, off, _)| off);
        list.into_iter()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.regions.contains_key(name)
    }

    // TODO(rusty-bends-overhaul): Every shared weight is nonempty, cache-line aligned and disjoint.
    fn reserve(&mut self, name: &str, bytes: u64) -> Result<()> {
        if bytes == 0 {
            return Err(format!("empty shared drafter weight {name}"));
        }
        let offset = self.bytes;
        self.bytes = offset
            .checked_add(bytes)
            .and_then(|n| n.checked_next_multiple_of(CACHE_LINE))
            .ok_or("shared drafter weights overflow")?;
        if self
            .regions
            .insert(name.to_owned(), Region { offset, bytes })
            .is_some()
        {
            return Err(format!("duplicate shared drafter weight {name}"));
        }
        Ok(())
    }

    /// Resolve a weight tensor inside `weights_slab`.
    pub fn tensor(&self, weights_slab: Span, name: &str) -> Result<Span> {
        self.own(weights_slab)?;
        let r = self
            .regions
            .get(name)
            .ok_or_else(|| format!("unknown shared drafter weight {name}"))?;
        weights_slab
            .subspan(r.offset, r.bytes)
            .map_err(|e| e.to_string())
    }

    pub(super) fn own(&self, slab: Span) -> Result<()> {
        if slab.bytes() != self.bytes || !slab.address().is_multiple_of(CACHE_LINE) {
            return Err(format!(
                "the shared drafter weights slab must be {} cache-line aligned bytes",
                self.bytes
            ));
        }
        Ok(())
    }
}

/// One lane's mutable HBM state, laid out identically for every lane:
/// `[0 .. caches)` context caches (zeroed on reset),
/// `[caches .. caches + state)` block K/V + drafts + next_ids (zeroed on reset),
/// `[caches + state .. bytes)` `df_nofix` context bound (initialized to `[-1, -1]` or `[floor, -1]`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LaneStorage {
    regions: BTreeMap<String, Region>,
    pub caches: u64,
    pub state: u64,
    pub bound: u64,
}

impl LaneStorage {
    pub fn bytes(&self) -> u64 {
        self.caches + self.state + self.bound
    }

    /// The contiguous prefix of `lane_slab` that must be zeroed at load and on lane reset:
    /// context caches and block state. Excludes `df_nofix` so a zero clear never sets floor = 0.
    // TODO(rusty-bends-overhaul): Cleared range covers caches and block state without touching df_nofix.
    pub fn cleared(&self, lane_slab: Span) -> Result<Span> {
        self.own(lane_slab)?;
        lane_slab
            .subspan(0, self.caches + self.state)
            .map_err(|e| e.to_string())
    }

    /// The 8-byte `df_nofix` context bound inside `lane_slab` (128-byte aligned).
    // TODO(rusty-bends-overhaul): Context bound sits outside the zeroed prefix and holds 8 bytes.
    pub fn bound_span(&self, lane_slab: Span) -> Result<Span> {
        self.tensor(lane_slab, "df_nofix")
    }

    /// Resolve an unprefixed per-lane tensor (e.g. `"next_ids"`, `"D0_kcache"`, `"df_nofix"`).
    pub fn tensor(&self, lane_slab: Span, base_name: &str) -> Result<Span> {
        self.own(lane_slab)?;
        let r = self
            .regions
            .get(base_name)
            .ok_or_else(|| format!("unknown per-lane drafter tensor {base_name}"))?;
        lane_slab
            .subspan(r.offset, r.bytes)
            .map_err(|e| e.to_string())
    }

    fn own(&self, slab: Span) -> Result<()> {
        if slab.bytes() != self.bytes() || !slab.address().is_multiple_of(CACHE_LINE) {
            return Err(format!(
                "a drafter lane slab must be {} cache-line aligned bytes",
                self.bytes()
            ));
        }
        Ok(())
    }

    // TODO(rusty-bends-overhaul): Every per-lane region is nonempty, cache-line aligned and disjoint.
    fn reserve(&mut self, end: &mut u64, name: &str, bytes: u64) -> Result<()> {
        if bytes == 0 {
            return Err(format!("empty per-lane drafter buffer {name}"));
        }
        let offset = *end;
        *end = offset
            .checked_add(bytes)
            .and_then(|n| n.checked_next_multiple_of(CACHE_LINE))
            .ok_or("per-lane drafter storage overflow")?;
        if self
            .regions
            .insert(name.to_owned(), Region { offset, bytes })
            .is_some()
        {
            return Err(format!("duplicate per-lane drafter buffer {name}"));
        }
        Ok(())
    }
}

/// One scratch tensor (or sub-view of a split/concat group), relative to the scratch slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScratchAllocation {
    /// Offset when bytes are reused after the group's last reader level.
    pub offset: u64,
    /// Offset when every group keeps its bytes for the whole step.
    pub slot: u64,
    pub bytes: u64,
    /// Inclusive lifetime in levels across every alias/sub-view in this group.
    pub first: usize,
    pub last: usize,
}

/// Compiled shared-weight drafter plan for `lanes = 1` (single-lane prompt init) or
/// `lanes = 2` (B=2 K=3 batched decode/priming).
#[derive(Debug, PartialEq, Eq)]
pub struct BatchedDraftPlan {
    pub geometry: BatchGeometry,
    pub levels: Vec<Vec<String>>,
    pub products: Vec<Product>,
    pub kernels: Vec<Kernel>,
    pub views: usize,
    /// Step handoff tensors (`df_tap_0..4`, `sp_depth`, per-slot `cursor`/`tokens`/`a_out`/`cursor_out`).
    pub inputs: BTreeMap<String, u64>,
    /// Read-only target matrices (`embed_table`, and `W_lm` when `nvd == 0`).
    pub shared: BTreeMap<String, u64>,
    pub weights: WeightsStorage,
    pub lane: LaneStorage,
    pub scratch: BTreeMap<String, ScratchAllocation>,
    pub scratch_peak: u64,
    pub scratch_total: u64,
    /// Logical graph tensor name -> `(lane_index, unprefixed_name_in_LaneStorage)`.
    lane_tensors: BTreeMap<String, (usize, String)>,
    matrices: BTreeMap<String, Matrix>,
}

/// Concrete device bindings for a [`BatchedDraftPlan`].
#[derive(Debug)]
pub struct BatchedBindings<'a> {
    plan: &'a BatchedDraftPlan,
    weights: Span,
    lanes: Vec<Span>,
    scratch: Span,
    layout: Layout,
    external: BTreeMap<String, Span>,
}

impl BatchedDraftPlan {
    /// Build a checked shared-weight drafter plan for `geometry`.
    pub fn build(spec: &ModelSpec, dc: &DFlash2Cfg, geometry: BatchGeometry) -> Result<Self> {
        admit_batch(spec, dc, geometry)?;
        let g = batch_graph(spec, dc, geometry);
        compile_batched(&g, lm_head::weight_name(spec), dc, geometry)
    }

    /// Bytes of the scratch slab in `layout`.
    pub fn scratch_bytes(&self, layout: Layout) -> u64 {
        match layout {
            #[cfg(test)]
            Layout::Reused => self.scratch_peak,
            Layout::Whole => self.scratch_total,
        }
    }

    /// Device bytes of one shared weight in [`Self::weights`].
    // TODO(rusty-bends-overhaul): Packed bytes permute exactly the planned shared weight region.
    pub fn pack<'a>(&self, name: &str, source: &'a [u8]) -> Result<Cow<'a, [u8]>> {
        let region = self
            .weights
            .regions
            .get(name)
            .ok_or_else(|| format!("{name} is not a shared weight of the batched drafter"))?;
        if source.len() as u64 != region.bytes {
            return Err(format!(
                "{name}: {} source bytes, planned {}",
                source.len(),
                region.bytes
            ));
        }
        Ok(match self.matrices.get(name) {
            Some(m) => {
                let row = 2 * (m.k * m.parts) as usize;
                Cow::Owned(transpose_bf16(source, row, 2 * m.n as usize))
            }
            None => Cow::Borrowed(source),
        })
    }

    /// Element type of a shared weight, as declared by its readers in the plan.
    pub(super) fn weight_element(&self, name: &str) -> Result<Element> {
        if !self.weights.contains(name) {
            return Err(format!("{name} is not a shared weight of the batched drafter"));
        }
        if self.products.iter().any(|p| p.b == name) {
            return Ok(Element::Bf16);
        }
        self.kernels
            .iter()
            .flat_map(|k| &k.inputs)
            .find(|o| o.name == name)
            .map(|o| o.element)
            .ok_or_else(|| format!("no reader of the shared drafter weight {name}"))
    }

    /// Names of all per-lane tensors (e.g. `s0_D0_kcache`, `s1_next_ids`) mapped to `(lane, base)`.
    #[cfg(test)]
    pub fn lane_tensor_map(&self) -> &BTreeMap<String, (usize, String)> {
        &self.lane_tensors
    }

    /// Bind the plan onto disjoint, cache-line-aligned device spans:
    /// one shared `weights` slab, `geometry.lanes` disjoint `lanes` slabs,
    /// one `scratch` slab, and exact `external` input/shared spans.
    // TODO(rusty-bends-overhaul): Shared weights, every lane slab, scratch and every external buffer are exact, cache-line aligned and pairwise disjoint.
    pub fn bind(
        &self,
        weights: Span,
        lanes: &[Span],
        scratch: Span,
        layout: Layout,
        external: &BTreeMap<String, Span>,
    ) -> Result<BatchedBindings<'_>> {
        let aligned = |s: Span| s.address().is_multiple_of(CACHE_LINE);
        self.weights.own(weights)?;
        if lanes.len() != self.geometry.lanes {
            return Err(format!(
                "expected {} drafter lane slabs, got {}",
                self.geometry.lanes,
                lanes.len()
            ));
        }
        for (j, &lane_slab) in lanes.iter().enumerate() {
            self.lane
                .own(lane_slab)
                .map_err(|e| format!("lane {j}: {e}"))?;
        }
        if scratch.bytes() != self.scratch_bytes(layout) || !aligned(scratch) {
            return Err(format!(
                "the batched drafter's scratch must be {} cache-line aligned bytes",
                self.scratch_bytes(layout)
            ));
        }
        let wanted = || self.inputs.iter().chain(&self.shared);
        if external.len() != self.inputs.len() + self.shared.len() {
            return Err("the batched drafter's external buffers do not match its plan".into());
        }
        let mut spans = Vec::with_capacity(2 + lanes.len() + external.len());
        spans.push(weights);
        spans.extend_from_slice(lanes);
        spans.push(scratch);
        for (name, &bytes) in wanted() {
            let span = *external
                .get(name)
                .ok_or_else(|| format!("missing external batched drafter buffer {name}"))?;
            if span.bytes() != bytes || !aligned(span) {
                return Err(format!(
                    "external batched drafter buffer {name} must be {bytes} cache-line aligned bytes"
                ));
            }
            spans.push(span);
        }
        for (i, a) in spans.iter().enumerate() {
            if spans[..i].iter().any(|b| a.overlaps(*b)) {
                return Err("the batched drafter's buffers overlap".into());
            }
        }
        Ok(BatchedBindings {
            plan: self,
            weights,
            lanes: lanes.to_vec(),
            scratch,
            layout,
            external: external.clone(),
        })
    }
}

impl BatchedBindings<'_> {
    #[cfg(test)]
    pub fn layout(&self) -> Layout {
        self.layout
    }

    pub fn lane_span(&self, lane: usize) -> Result<Span> {
        self.lanes
            .get(lane)
            .copied()
            .ok_or_else(|| format!("invalid drafter lane {lane}"))
    }

    /// Resolve any logical tensor named by a product or kernel of the plan.
    // TODO(rusty-bends-overhaul): Every resolved span stays within its owner and is cache-line aligned.
    pub fn tensor(&self, name: &str) -> Result<Span> {
        if let Some(a) = self.plan.scratch.get(name) {
            let offset = match self.layout {
                #[cfg(test)]
                Layout::Reused => a.offset,
                Layout::Whole => a.slot,
            };
            let span = self
                .scratch
                .subspan(offset, a.bytes)
                .map_err(|e| e.to_string())?;
            if !span.address().is_multiple_of(CACHE_LINE) {
                return Err(format!("unaligned scratch view {name}"));
            }
            return Ok(span);
        }
        if let Some(r) = self.plan.weights.regions.get(name) {
            return self
                .weights
                .subspan(r.offset, r.bytes)
                .map_err(|e| e.to_string());
        }
        if let Some((lane, base)) = self.plan.lane_tensors.get(name) {
            let slab = self.lane_span(*lane)?;
            return self.plan.lane.tensor(slab, base);
        }
        self.external
            .get(name)
            .copied()
            .ok_or_else(|| format!("unknown batched drafter tensor {name}"))
    }

    /// Checked MME plans for one product. Every output store must stay inside `scratch`.
    pub fn product(&self, p: &Product) -> Result<Bound> {
        lower_product(p, self.scratch, |name| self.tensor(name))
    }

    /// Every product of the plan with its checked MME plans.
    #[cfg(test)]
    pub fn products(&self) -> Result<Vec<(&Product, Bound)>> {
        self.plan
            .products
            .iter()
            .map(|p| Ok((p, self.product(p)?)))
            .collect()
    }
}

// TODO(rusty-bends-overhaul): Only the pinned Qwen4-35B-A3B BF16 target, causal 16/2-head BLK=8 drafter and B=2 K=3 or single-lane prompt widths enter this plan.
fn admit_batch(spec: &ModelSpec, dc: &DFlash2Cfg, g: BatchGeometry) -> Result<()> {
    spec.validate().map_err(|e| e.to_string())?;
    if spec.family != ModelFamily::Qwen4Moe
        || spec.qwen4.is_none()
        || spec.fp8_weights
        || spec.has_fp8_moe()
        || spec.lm_head != LmHeadPrecision::Bf16
        || (spec.hidden, spec.vocab) != (2048, 248320)
    {
        return Err("Direct batched DFlash2 drafter requires Qwen4-35B-A3B BF16".into());
    }
    dc.check_target(spec)?;
    if (
        dc.hidden,
        dc.nl,
        dc.intermediate,
        dc.n_heads,
        dc.n_kv_heads,
        dc.block,
        dc.kp,
        dc.taps.len(),
        dc.is_causal,
    ) != (2048, 5, 6144, 16, 2, 8, 512, 5, true)
    {
        return Err(
            "Direct batched DFlash2 drafter covers only the five-layer causal 16/2-head BLK=8 drafter of Qwen4-35B-A3B"
                .into(),
        );
    }
    if dc.lookup.rows != 0 {
        return Err("Direct batched DFlash2 drafter does not cover prompt-lookup rows".into());
    }
    match g.lanes {
        1 => {
            if !WIDTHS.contains(&g.rows_per_lane) {
                return Err(format!(
                    "Direct shared-weight single-lane DFlash2 covers rows in {:?}, not {}",
                    WIDTHS, g.rows_per_lane
                ));
            }
        }
        BATCH_LANES => {
            if g.rows_per_lane != K3_ROWS_PER_LANE {
                return Err(format!(
                    "Direct B=2 DFlash2 drafter covers K=3 ({K3_ROWS_PER_LANE} rows per lane, {B2_K3_TOTAL_ROWS} total), not {}",
                    g.rows_per_lane
                ));
            }
        }
        other => {
            return Err(format!(
                "Direct batched DFlash2 drafter covers 1 or {BATCH_LANES} lanes, not {other}"
            ));
        }
    }
    if dc.nvd != 0 && (dc.nvd >= spec.vocab || !dc.nvd.is_multiple_of(128)) {
        return Err(format!(
            "Direct batched DFlash2 drafter: draft vocabulary of {} rows",
            dc.nvd
        ));
    }
    let rows = dc.ctx_rows(g.lmax);
    if g.lmax == 0 || rows > u64::from(MAX_BF16_K) || !rows.is_multiple_of(64) {
        return Err(format!(
            "Direct batched DFlash2 drafter: {rows} context rows do not fit one reduction of at most {MAX_BF16_K} in steps of 64"
        ));
    }
    Ok(())
}

/// Build the drafter graph via `dflash2::append_step_drafter_slots` for `lanes = 1` or `2`.
pub(super) fn batch_graph(spec: &ModelSpec, dc: &DFlash2Cfg, g: BatchGeometry) -> GraphBuilder {
    let total_rows = g.total_rows();
    let mut gb = GraphBuilder::new(format!("direct_df2_B{}_T{}", g.lanes, g.rows_per_lane));
    let i32s = SynDataType::Int32;
    let taps: Vec<TensorId> = (0..dc.taps.len())
        .map(|i| gb.add_persistent_tensor(tap_name(i), SynDataType::Bf16, &[spec.hidden, total_rows]))
        .collect();
    let depth = gb.add_persistent_tensor("sp_depth", i32s, &[g.rows_per_lane]);
    let mut slots = Vec::with_capacity(g.lanes);
    for j in 0..g.lanes {
        let pfx = if g.lanes == 1 {
            String::new()
        } else {
            format!("s{j}_")
        };
        let cursor = gb.add_persistent_tensor(format!("{pfx}cursor"), i32s, &[1]);
        let tokens = gb.add_persistent_tensor(format!("{pfx}tokens"), i32s, &[1, g.rows_per_lane]);
        let a_out = gb.add_persistent_tensor(format!("{pfx}a_out"), i32s, &[1]);
        let cursor_out = gb.add_persistent_tensor(format!("{pfx}cursor_out"), i32s, &[1]);
        slots.push(StepSlot {
            pfx,
            samp: Default::default(),
            t: g.rows_per_lane,
            cursor,
            tokens,
            a_out,
            cursor_out,
        });
    }
    dflash2::append_step_drafter_slots(&mut gb, spec, dc, &taps, &slots, depth, g.lmax);
    gb
}

/// Parse an optional `s{j}_` slot prefix and reject any slot index `>= lanes`.
pub fn parse_slot_prefix(name: &str, lanes: usize) -> Result<(Option<usize>, &str)> {
    if let Some((j, rest)) = crate::core::lanes::slot_bound(name) {
        if j >= lanes || lanes == 1 {
            return Err(format!(
                "invalid slot prefix s{j}_ in {name} for {lanes}-lane drafter"
            ));
        }
        return Ok((Some(j), rest));
    }
    Ok((None, name))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum BatchedHome {
    Input,
    Shared,
    Weight,
    LaneCache(usize, String),
    LaneState(usize, String),
    LaneBound(usize, String),
    Scratch,
}

// TODO(rusty-bends-overhaul): Every persistent tensor has exactly one owner: step input, shared target matrix, shared immutable weight, one lane's mutable storage, or step-local scratch.
fn classify_batched(
    name: &str,
    head: &str,
    dc: &DFlash2Cfg,
    lanes: usize,
) -> Result<BatchedHome> {
    let (slot, base) = parse_slot_prefix(name, lanes)?;
    let is_tap = slot.is_none()
        && name
            .strip_prefix("df_tap_")
            .and_then(|i| i.parse::<usize>().ok())
            .is_some_and(|i| i < dc.taps.len());
    if is_tap || (slot.is_none() && name == "sp_depth") {
        return Ok(BatchedHome::Input);
    }
    if matches!(base, "cursor" | "tokens" | "a_out" | "cursor_out") {
        if (lanes > 1) != slot.is_some() {
            return Err(format!(
                "unexpected slot scoping for handoff {name} in {lanes}-lane drafter"
            ));
        }
        return Ok(BatchedHome::Input);
    }
    if slot.is_none() && (name == "embed_table" || (dc.nvd == 0 && name == head)) {
        return Ok(BatchedHome::Shared);
    }
    // `append_dv_map` marks `blk_cand` persistent, but it is rewritten every step and split across slots.
    if slot.is_none() && name == "blk_cand" {
        return Ok(BatchedHome::Scratch);
    }
    if base == "df_nofix" {
        let lane = match (lanes, slot) {
            (1, None) => 0,
            (n, Some(j)) if n > 1 && j < n => j,
            _ => return Err(format!("unexpected slot scoping for context bound {name}")),
        };
        return Ok(BatchedHome::LaneBound(lane, "df_nofix".to_owned()));
    }
    if slot.is_none()
        && (dflash2::is_drafter_weight(name) || matches!(name, dflash2::DV_HEAD | dflash2::DV_IDS))
    {
        return Ok(BatchedHome::Weight);
    }
    if dflash2::is_drafter_kv(base) {
        let lane = match (lanes, slot) {
            (1, None) => 0,
            (n, Some(j)) if n > 1 && j < n => j,
            _ => return Err(format!("unexpected slot scoping for cache {name}")),
        };
        return Ok(BatchedHome::LaneCache(lane, base.to_owned()));
    }
    if block_state(base) || matches!(base, "blk_drafts" | "next_ids") {
        let lane = match (lanes, slot) {
            (1, None) => 0,
            (n, Some(j)) if n > 1 && j < n => j,
            _ => return Err(format!("unexpected slot scoping for lane state {name}")),
        };
        return Ok(BatchedHome::LaneState(lane, base.to_owned()));
    }
    Err(format!("unclassified batched drafter tensor {name}"))
}

fn compile_batched(
    g: &GraphBuilder,
    head: &str,
    dc: &DFlash2Cfg,
    geometry: BatchGeometry,
) -> Result<BatchedDraftPlan> {
    if !g.direct_dependencies()?.is_empty() || !g.dep_groups().is_empty() {
        return Err("unexpected control dependency in the batched drafter section".into());
    }
    let nodes = g.node_io_views();
    let count = nodes.len();
    let lanes = geometry.lanes;

    let mut tensors = BTreeMap::<usize, (&str, Element, &[u64], u64, bool)>::new();
    let mut names = BTreeMap::<&str, usize>::new();
    let mut writers = BTreeMap::<usize, usize>::new();
    let mut readers = BTreeMap::<usize, Vec<usize>>::new();
    for (i, node) in nodes.iter().enumerate() {
        for t in node.inputs.iter().chain(&node.outputs) {
            let element = Element::of(g.tensor_dtype(TensorId(t.id)))?;
            tensors.insert(t.id, (t.name, element, t.dims, t.bytes, t.persistent));
            if names.insert(t.name, t.id).is_some_and(|id| id != t.id) {
                return Err(format!("ambiguous batched drafter tensor {}", t.name));
            }
        }
        for t in &node.inputs {
            readers.entry(t.id).or_default().push(i);
        }
        for t in &node.outputs {
            if writers.insert(t.id, i).is_some() {
                return Err(format!("multiple producers for {}", t.name));
            }
        }
    }

    let mut homes = BTreeMap::<usize, BatchedHome>::new();
    for (&id, &(name, _, _, bytes, persistent)) in &tensors {
        if bytes == 0 {
            return Err(format!("empty batched drafter tensor {name}"));
        }
        if persistent {
            homes.insert(id, classify_batched(name, head, dc, lanes)?);
        }
    }
    let is_scratch_tensor = |id: usize| {
        !tensors[&id].4 || matches!(homes.get(&id), Some(BatchedHome::Scratch))
    };

    // Zero-copy views (`reshape`, aligned last-axis `split`/`concat`), folded `ctx_concat`,
    // and split per-slot block embedding (`blk_ids_all_cat` -> per-slot `blk_embed`).
    // TODO(rusty-bends-overhaul): Every zero-copy view stays cache-line aligned and partitions its parent with zero gaps or overlaps.
    let mut views = BTreeSet::new();
    let mut links = BTreeMap::<usize, Vec<(usize, i128)>>::new();
    let mut folds = BTreeMap::<usize, usize>::new();
    let mut embed_splits = BTreeMap::<usize, usize>::new();
    let mut add_link = |a: usize, b: usize, delta: i128| {
        links.entry(a).or_default().push((b, delta));
        links.entry(b).or_default().push((a, -delta));
    };

    for (i, node) in nodes.iter().enumerate() {
        match (node.guid, node.inputs.as_slice(), node.outputs.as_slice()) {
            ("reshape", [a], [b]) => {
                if a.bytes != b.bytes
                    || tensors[&a.id].1 != tensors[&b.id].1
                    || !is_scratch_tensor(a.id)
                    || !is_scratch_tensor(b.id)
                {
                    return Err(format!("unsupported batched reshape {}", node.name));
                }
                views.insert(i);
                add_link(a.id, b.id, 0);
            }
            ("split", [parent], parts) => {
                let last = parent
                    .dims
                    .len()
                    .checked_sub(1)
                    .ok_or("missing split axis")?;
                let distinct = parts.iter().map(|p| p.id).collect::<BTreeSet<_>>().len() == parts.len();
                if lanes <= 1
                    || parts.len() != lanes
                    || !distinct
                    || !is_scratch_tensor(parent.id)
                    || parts.iter().any(|p| !is_scratch_tensor(p.id))
                    || g.node_attributes(NodeId(i)) != (last as u32).to_le_bytes()
                    || parts.iter().any(|p| {
                        p.dims.len() != parent.dims.len()
                            || p.dims[..last] != parent.dims[..last]
                            || tensors[&p.id].1 != tensors[&parent.id].1
                    })
                {
                    return Err(format!("unsupported batched split {}", node.name));
                }
                let mut off = 0u64;
                for p in parts {
                    if !off.is_multiple_of(CACHE_LINE) {
                        return Err(format!(
                            "unaligned batched split {} part {} at offset {off}",
                            node.name, p.name
                        ));
                    }
                    add_link(parent.id, p.id, i128::from(off));
                    off = off
                        .checked_add(p.bytes)
                        .ok_or("batched split size overflow")?;
                }
                if off != parent.bytes {
                    return Err(format!("split {} size mismatch", node.name));
                }
                views.insert(i);
            }
            ("concat", parts, [out]) => {
                // Case 1: first-axis `ctx_concat` feeding folded `df_W_fc` GEMM.
                let is_ctx_fold = match readers.get(&out.id).map(Vec::as_slice) {
                    Some([user]) if nodes[*user].guid == "gemm" => {
                        let whole = parts.iter().all(|p| {
                            p.dims.len() == 2 && p.dims == parts[0].dims && p.bytes == parts[0].bytes
                        });
                        g.node_attributes(NodeId(i)) == 0u32.to_le_bytes()
                            && !out.persistent
                            && nodes[*user].inputs[0].id == out.id
                            && parts.len() >= 2
                            && whole
                            && out.dims.first().copied() > Some(u64::from(MAX_BF16_K))
                            && parts.iter().map(|p| p.id).collect::<BTreeSet<_>>().len() == parts.len()
                    }
                    _ => false,
                };
                if is_ctx_fold {
                    let user = readers[&out.id][0];
                    folds.insert(user, i);
                    continue;
                }
                // Case 2: `blk_ids_all_cat` feeding `blk_embed` (`gather_fwd_bf16`):
                // keep per-slot 32-byte ID buffers separate and split `blk_embed` per slot.
                let is_embed_ids = match readers.get(&out.id).map(Vec::as_slice) {
                    Some([user]) if nodes[*user].guid == "gather_fwd_bf16" => {
                        let embed = &nodes[*user];
                        lanes > 1
                            && parts.len() == lanes
                            && g.node_attributes(NodeId(i)) == 0u32.to_le_bytes()
                            && !out.persistent
                            && parts.iter().all(|p| {
                                !p.persistent
                                    && tensors[&p.id].1 == Element::I32
                                    && p.dims == [dc.block]
                            })
                            && parts.iter().map(|p| p.id).collect::<BTreeSet<_>>().len() == parts.len()
                            && out.dims == [geometry.block_rows(dc.block)]
                            && embed.inputs.len() == 2
                            && embed.outputs.len() == 1
                            && embed.inputs[1].id == out.id
                            && !embed.outputs[0].persistent
                            && embed.outputs[0].dims == [dc.hidden, geometry.block_rows(dc.block)]
                            && g.node_attributes(NodeId(*user)) == 1u32.to_le_bytes()
                    }
                    _ => false,
                };
                if is_embed_ids {
                    let user = readers[&out.id][0];
                    embed_splits.insert(user, i);
                    views.insert(i);
                    continue;
                }
                // Case 3: aligned last-axis `concat` (e.g. `D{l}_core_all_cat`).
                let last = out
                    .dims
                    .len()
                    .checked_sub(1)
                    .ok_or("missing concat axis")?;
                let distinct = parts.iter().map(|p| p.id).collect::<BTreeSet<_>>().len() == parts.len();
                if lanes <= 1
                    || parts.len() != lanes
                    || !distinct
                    || !is_scratch_tensor(out.id)
                    || parts.iter().any(|p| !is_scratch_tensor(p.id))
                    || g.node_attributes(NodeId(i)) != (last as u32).to_le_bytes()
                    || parts.iter().any(|p| {
                        p.dims.len() != out.dims.len()
                            || p.dims[..last] != out.dims[..last]
                            || tensors[&p.id].1 != tensors[&out.id].1
                    })
                {
                    return Err(format!("unsupported batched concatenation {}", node.name));
                }
                let mut off = 0u64;
                for p in parts {
                    if !off.is_multiple_of(CACHE_LINE) {
                        return Err(format!(
                            "unaligned batched concat {} part {} at offset {off}",
                            node.name, p.name
                        ));
                    }
                    add_link(out.id, p.id, i128::from(off));
                    off = off
                        .checked_add(p.bytes)
                        .ok_or("batched concat size overflow")?;
                }
                if off != out.bytes {
                    return Err(format!("concat {} size mismatch", node.name));
                }
                views.insert(i);
            }
            ("reshape" | "concat" | "split", ..) => {
                return Err(format!("unsupported batched view {}", node.name));
            }
            _ => {}
        }
    }

    // Topological levels (zero-copy views take no level of their own).
    // TODO(rusty-bends-overhaul): Every producer retires in an earlier level than each of its readers.
    let mut after = vec![BTreeSet::new(); count];
    let mut pending = vec![0usize; count];
    for (i, node) in nodes.iter().enumerate() {
        for t in &node.inputs {
            match writers.get(&t.id) {
                Some(&from) if from == i => {
                    return Err(format!("{} reads its own output", node.name));
                }
                Some(&from) => {
                    if after[from].insert(i) {
                        pending[i] += 1;
                    }
                }
                None if t.persistent => {}
                None => return Err(format!("no producer for {}", t.name)),
            }
        }
    }
    let mut level = vec![0usize; count];
    let mut levels = Vec::<Vec<usize>>::new();
    let mut ready: Vec<usize> = (0..count).filter(|&i| pending[i] == 0).collect();
    let mut done = 0;
    while !ready.is_empty() {
        ready.sort_unstable();
        for i in std::mem::take(&mut ready) {
            let work = !views.contains(&i);
            if work {
                if levels.len() <= level[i] {
                    levels.resize(level[i] + 1, vec![]);
                }
                levels[level[i]].push(i);
            }
            done += 1;
            for &j in &after[i] {
                level[j] = level[j].max(level[i] + usize::from(work));
                pending[j] -= 1;
                if pending[j] == 0 {
                    ready.push(j);
                }
            }
        }
    }
    if done != count {
        return Err("cycle in the batched drafter section".into());
    }

    // Lower products and kernels.
    let operand = |t: &TensorView<'_>| Operand {
        name: t.name.to_owned(),
        element: tensors[&t.id].1,
        dims: t.dims.to_vec(),
    };
    let mut plan = BatchedDraftPlan {
        geometry,
        levels: vec![],
        products: vec![],
        kernels: vec![],
        views: views.len(),
        inputs: BTreeMap::new(),
        shared: BTreeMap::new(),
        weights: WeightsStorage::default(),
        lane: LaneStorage::default(),
        scratch: BTreeMap::new(),
        scratch_peak: 0,
        scratch_total: 0,
        lane_tensors: BTreeMap::new(),
        matrices: BTreeMap::new(),
    };

    // Track synthetic per-slot outputs of split `blk_embed`: `(parent_id, sub_name, delta, bytes, level)`.
    let mut embed_aliases = Vec::<(usize, String, u64, u64, usize)>::new();
    let mut split_node_names = BTreeMap::<usize, Vec<String>>::new();
    let mut sums = Vec::<(String, u64, usize, usize)>::new();
    let mut dropped = BTreeSet::new();

    for (i, node) in nodes.iter().enumerate() {
        if views.contains(&i) {
            continue;
        }
        if node.guid == "concat" {
            // Only `ctx_concat` reaches here (as a non-view); handled at its GEMM consumer.
            continue;
        }
        if let Some(&cat) = embed_splits.get(&i) {
            let parts = &nodes[cat].inputs;
            let table = operand(&node.inputs[0]);
            let out_parent = &node.outputs[0];
            let slot_bytes = 2 * dc.hidden * dc.block;
            if !slot_bytes.is_multiple_of(CACHE_LINE)
                || slot_bytes * lanes as u64 != out_parent.bytes
            {
                return Err("unaligned per-slot block embedding".into());
            }
            dropped.insert(nodes[cat].outputs[0].id);
            let mut emitted = Vec::with_capacity(lanes);
            for (j, part) in parts.iter().enumerate() {
                let kname = format!("s{j}_{}", node.name);
                let out_name = format!("s{j}_{}", out_parent.name);
                let delta = j as u64 * slot_bytes;
                embed_aliases.push((out_parent.id, out_name.clone(), delta, slot_bytes, level[i]));
                plan.kernels.push(Kernel {
                    node: kname.clone(),
                    guid: node.guid.to_owned(),
                    inputs: vec![table.clone(), operand(part)],
                    outputs: vec![Operand {
                        name: out_name,
                        element: Element::Bf16,
                        dims: vec![dc.hidden, dc.block],
                    }],
                    params: g.node_attributes(NodeId(i)).to_vec(),
                });
                emitted.push(kname);
            }
            split_node_names.insert(i, emitted);
            continue;
        }
        if !matches!(node.guid, "gemm" | "batch_gemm") {
            if node.inputs.len() + node.outputs.len() > TPC_TENSORS {
                return Err(format!(
                    "{} binds more than {TPC_TENSORS} tensors",
                    node.name
                ));
            }
            plan.kernels.push(Kernel {
                node: node.name.to_owned(),
                guid: node.guid.to_owned(),
                inputs: node.inputs.iter().map(operand).collect(),
                outputs: node.outputs.iter().map(operand).collect(),
                params: g.node_attributes(NodeId(i)).to_vec(),
            });
            continue;
        }
        let s = shape(g, i, node)?;
        let (a, b, c) = (&node.inputs[0], &node.inputs[1], &node.outputs[0]);
        let unsupported = || format!("unsupported batched matrix product {}", node.name);
        if !is_scratch_tensor(c.id)
            || homes
                .get(&a.id)
                .is_some_and(|h| !matches!(h, BatchedHome::Input | BatchedHome::Scratch))
        {
            return Err(unsupported());
        }
        let product = |form, m, k, n| Product {
            node: node.name.to_owned(),
            form,
            batch: s.batch as u32,
            m,
            k,
            n,
            a: a.name.to_owned(),
            b: b.name.to_owned(),
            c: c.name.to_owned(),
        };
        let weight = homes.get(&b.id);
        match (node.guid, s.transpose_b, s.output, weight) {
            ("gemm", true, Element::Bf16, Some(BatchedHome::Shared)) if b.name == head => {
                let (m, k, n) = reduction(node.name, s.m, s.k, s.n)?;
                plan.products.push(product(Form::Head, m, k, n));
            }
            ("gemm", true, Element::Bf16, Some(BatchedHome::Weight)) => {
                let parts = match folds.get(&i) {
                    Some(&cat) => nodes[cat].inputs.as_slice(),
                    None => &[],
                };
                let pieces = parts.len().max(1) as u64;
                let (m, k, n) = reduction(node.name, s.m, s.k / pieces, s.n)?;
                let matrix = Matrix {
                    k,
                    n,
                    parts: pieces as u32,
                };
                if plan
                    .matrices
                    .insert(b.name.to_owned(), matrix)
                    .is_some_and(|old| old != matrix)
                {
                    return Err(format!("{} is read in two layouts", b.name));
                }
                if parts.is_empty() {
                    plan.products.push(product(Form::Dense, m, k, n));
                    continue;
                }
                let cat = folds[&i];
                let sum_names: Vec<String> = (0..parts.len())
                    .map(|p| format!("{}.sum{p}", c.name))
                    .collect();
                for name in &sum_names {
                    sums.push((name.clone(), 4 * s.m * s.n, level[cat], level[i]));
                }
                dropped.insert(a.id);
                plan.products.push(Product {
                    node: nodes[cat].name.to_owned(),
                    form: Form::Folded {
                        parts: parts.iter().map(|p| p.name.to_owned()).collect(),
                        sums: sum_names.clone(),
                    },
                    ..product(Form::Dense, m, k, n)
                });
                if sum_names.len() + 1 > TPC_TENSORS {
                    return Err(format!(
                        "{} sums more than {} parts",
                        node.name,
                        TPC_TENSORS - 1
                    ));
                }
                plan.kernels.push(Kernel {
                    node: node.name.to_owned(),
                    guid: FOLD_SUM.to_owned(),
                    inputs: sum_names
                        .into_iter()
                        .map(|name| Operand {
                            name,
                            element: Element::F32,
                            dims: c.dims.to_vec(),
                        })
                        .collect(),
                    outputs: vec![operand(c)],
                    params: vec![],
                });
            }
            (
                "batch_gemm",
                true,
                Element::F32,
                Some(BatchedHome::LaneCache(..) | BatchedHome::LaneState(..)),
            ) if is_scratch_tensor(a.id) => {
                let (m, k, n) = reduction(node.name, s.m, s.k, s.n)?;
                plan.products.push(product(Form::Scores, m, k, n));
            }
            (
                "batch_gemm",
                false,
                Element::Bf16,
                Some(BatchedHome::LaneCache(..) | BatchedHome::LaneState(..)),
            ) if is_scratch_tensor(a.id) => {
                let (m, k, n) = reduction(node.name, s.m, s.k, s.n)?;
                plan.products.push(product(Form::Mix, m, k, n));
            }
            _ => return Err(unsupported()),
        }
    }
    if folds.len() + embed_splits.len() != dropped.len() {
        return Err("a batched concatenation does not feed its lowered consumer".into());
    }

    // Build level node-name lists, expanding split `blk_embed` in place.
    plan.levels = levels
        .iter()
        .map(|l| {
            let mut row = Vec::with_capacity(l.len());
            for &i in l {
                if let Some(names) = split_node_names.get(&i) {
                    row.extend(names.iter().cloned());
                } else {
                    row.push(nodes[i].name.to_owned());
                }
            }
            row
        })
        .collect();

    // Lay out shared weights and symmetric per-lane storage.
    let mut weight_list = Vec::<(&str, u64)>::new();
    let mut lane_caches: Vec<BTreeMap<String, u64>> = vec![BTreeMap::new(); lanes];
    let mut lane_states: Vec<BTreeMap<String, u64>> = vec![BTreeMap::new(); lanes];
    let mut lane_bounds: Vec<BTreeMap<String, u64>> = vec![BTreeMap::new(); lanes];

    for (&id, home) in &homes {
        let (name, _, _, bytes, _) = tensors[&id];
        match home {
            BatchedHome::Input => {
                plan.inputs.insert(name.to_owned(), bytes);
            }
            BatchedHome::Shared => {
                plan.shared.insert(name.to_owned(), bytes);
            }
            BatchedHome::Weight => {
                weight_list.push((name, bytes));
            }
            BatchedHome::LaneCache(j, base) => {
                lane_caches[*j].insert(base.clone(), bytes);
                plan.lane_tensors
                    .insert(name.to_owned(), (*j, base.clone()));
            }
            BatchedHome::LaneState(j, base) => {
                lane_states[*j].insert(base.clone(), bytes);
                plan.lane_tensors
                    .insert(name.to_owned(), (*j, base.clone()));
            }
            BatchedHome::LaneBound(j, base) => {
                lane_bounds[*j].insert(base.clone(), bytes);
                plan.lane_tensors
                    .insert(name.to_owned(), (*j, base.clone()));
            }
            BatchedHome::Scratch => {}
        }
    }
    weight_list.sort_unstable();
    for (name, bytes) in weight_list {
        plan.weights.reserve(name, bytes)?;
    }
    for (name, matrix) in &plan.matrices {
        let want = 2 * u64::from(matrix.k) * u64::from(matrix.n) * u64::from(matrix.parts);
        if plan.weights.regions.get(name).map(|r| r.bytes) != Some(want) {
            return Err(format!("incomplete shared weight bank {name}"));
        }
    }
    // Every lane must declare the exact same set of caches, states, and context bound.
    for j in 1..lanes {
        if lane_caches[j] != lane_caches[0]
            || lane_states[j] != lane_states[0]
            || lane_bounds[j] != lane_bounds[0]
        {
            return Err(format!("asymmetric per-lane storage on lane {j}"));
        }
    }
    let mut end = 0u64;
    let caches_start = end;
    for (name, &bytes) in &lane_caches[0] {
        plan.lane.reserve(&mut end, name, bytes)?;
    }
    plan.lane.caches = end - caches_start;
    let state_start = end;
    for (name, &bytes) in &lane_states[0] {
        plan.lane.reserve(&mut end, name, bytes)?;
    }
    plan.lane.state = end - state_start;
    let bound_start = end;
    for (name, &bytes) in &lane_bounds[0] {
        plan.lane.reserve(&mut end, name, bytes)?;
    }
    plan.lane.bound = end - bound_start;
    if plan.lane.bound == 0 || !plan.lane.regions.contains_key("df_nofix") {
        return Err("missing per-lane df_nofix bound in batched drafter plan".into());
    }

    // Scratch groups over connected components of `links` (zero-copy reshapes/splits/concats).
    let mut uses = BTreeMap::<usize, (&str, u64, usize, usize)>::new();
    for (i, node) in nodes.iter().enumerate() {
        for t in node.inputs.iter().chain(&node.outputs) {
            if dropped.contains(&t.id) || !is_scratch_tensor(t.id) {
                continue;
            }
            let e = uses
                .entry(t.id)
                .or_insert((t.name, t.bytes, usize::MAX, 0));
            if !views.contains(&i) {
                e.2 = e.2.min(level[i]);
                e.3 = e.3.max(level[i]);
            }
        }
    }

    struct GroupBlock {
        members: Vec<(String, u64, u64)>, // (name, delta, bytes)
        bytes: u64,
        first: usize,
        last: usize,
    }
    let mut groups = Vec::<GroupBlock>::new();
    while let Some((&root, _)) = uses.first_key_value() {
        let mut offsets = BTreeMap::from([(root, 0i128)]);
        let mut q = VecDeque::from([root]);
        while let Some(id) = q.pop_front() {
            for &(other, delta) in links.get(&id).into_iter().flatten() {
                if dropped.contains(&other) || !is_scratch_tensor(other) {
                    return Err("zero-copy view escapes scratch storage".into());
                }
                let off = offsets[&id] + delta;
                match offsets.insert(other, off) {
                    None => q.push_back(other),
                    Some(prev) if prev != off => {
                        return Err("inconsistent batched drafter view offsets".into())
                    }
                    _ => {}
                }
            }
        }
        let min = *offsets.values().min().unwrap();
        let mut gb = GroupBlock {
            members: vec![],
            bytes: 0,
            first: usize::MAX,
            last: 0,
        };
        for (id, pos) in offsets {
            let (name, bytes, first, last) = uses
                .remove(&id)
                .ok_or("batched drafter view outside scratch")?;
            let delta = u64::try_from(pos - min).map_err(|_| "view delta overflow")?;
            if !delta.is_multiple_of(CACHE_LINE) {
                return Err(format!("unaligned scratch view {name} at delta {delta}"));
            }
            gb.bytes = gb
                .bytes
                .max(delta.checked_add(bytes).ok_or("scratch group overflow")?);
            gb.first = gb.first.min(first);
            gb.last = gb.last.max(last);
            gb.members.push((name.to_owned(), delta, bytes));
            for &(parent_id, ref sub_name, sub_delta, sub_bytes, sub_level) in &embed_aliases {
                if parent_id == id {
                    let full_delta = delta
                        .checked_add(sub_delta)
                        .ok_or("embed subview overflow")?;
                    if !full_delta.is_multiple_of(CACHE_LINE) {
                        return Err(format!("unaligned embed subview {sub_name}"));
                    }
                    gb.bytes = gb.bytes.max(
                        full_delta
                            .checked_add(sub_bytes)
                            .ok_or("embed subview end overflow")?,
                    );
                    gb.first = gb.first.min(sub_level);
                    gb.last = gb.last.max(sub_level);
                    gb.members.push((sub_name.clone(), full_delta, sub_bytes));
                }
            }
        }
        if gb.first > gb.last {
            return Err("unused scratch group in batched drafter".into());
        }
        groups.push(gb);
    }
    for (name, bytes, first, last) in sums {
        groups.push(GroupBlock {
            members: vec![(name, 0, bytes)],
            bytes,
            first,
            last,
        });
    }

    let blocks: Vec<Block> = groups
        .iter()
        .map(|gb| Block {
            members: gb
                .members
                .iter()
                .map(|(n, _, b)| (n.clone(), *b))
                .collect(),
            bytes: gb.bytes,
            first: gb.first,
            last: gb.last,
        })
        .collect();
    let (offsets, peak) = place(&blocks)?;
    let mut slot = 0u64;
    for (gb, base_off) in groups.iter().zip(offsets) {
        for (name, delta, bytes) in &gb.members {
            let offset = base_off
                .checked_add(*delta)
                .ok_or("batched scratch offset overflow")?;
            let whole_slot = slot
                .checked_add(*delta)
                .ok_or("batched scratch slot overflow")?;
            if !offset.is_multiple_of(CACHE_LINE) || !whole_slot.is_multiple_of(CACHE_LINE) {
                return Err(format!("unaligned scratch allocation {name}"));
            }
            let alloc = ScratchAllocation {
                offset,
                slot: whole_slot,
                bytes: *bytes,
                first: gb.first,
                last: gb.last,
            };
            if plan.scratch.insert(name.clone(), alloc).is_some() {
                return Err(format!("ambiguous batched scratch tensor {name}"));
            }
        }
        slot = slot
            .checked_add(gb.bytes)
            .and_then(|n| n.checked_next_multiple_of(CACHE_LINE))
            .ok_or("batched drafter scratch overflow")?;
    }
    plan.scratch_peak = peak;
    plan.scratch_total = slot;
    Ok(plan)
}

#[cfg(test)]
mod tests;
