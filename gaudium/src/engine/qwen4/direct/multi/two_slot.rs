//! Two-slot (`B = 2`) Direct-SCAL BF16 Qwen4-35B-A3B speculative verification
//! and 1-row/slot replay target lowering.
//!
//! Shares one persistent model [`Layout`] across two executable step shapes at
//! `4096`-token context:
//! - [`TwoSlotStep::Verify4`] (`widths = [4, 4]`, 8 packed target rows):
//!   two independent `K = 3` speculative verification slots amortizing all dense
//!   BF16 MME projections, deduplicated 8-row Compact-MME routed MoE (`64` slots),
//!   and the final `248,320`-vocab LM head across both lanes.
//! - [`TwoSlotStep::Single1`] (`widths = [1, 1]`, 2 packed target rows):
//!   two independent 1-row/slot replay slots sharing the exact same persistent
//!   weights, KV caches, replay rings (`ns = 4`), checkpoints, and I/O layout for
//!   exact short tails (up to position `4095`), 1-row/slot prefill, and per-slot
//!   `K = 0` transitions without any state-conversion pass.
//!
//! This module is intentionally decoupled from `batch_worker`, live serving,
//! CLI flags, and drafter orchestration so `multi::batch` (or a dedicated B=2
//! speculative runner) can consume the planner, bindings, state machine, and
//! executable [`TwoSlotPanel`] directly.

use super::{
    abi, edges, line_bytes,
    live::{Buffers, Part},
    packed, proof_with_taps, route_batches, rows, window, Active, Bound, Lease, Library, Result,
    RowsBindings, RowsPlan, Section, Work, LAYERS, ROUTES,
};
use crate::engine::qwen4::{
    direct::{
        planner::{Layout, TWO_SLOT_LANES, TWO_SLOT_RING},
        Program,
    },
    KV_CHUNK,
};
use crate::model_spec::ModelSpec;
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::dag::Node,
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer},
    tpc::{
        Element::Bf16,
        Operand::{Input, Output},
        Tensor,
    },
};
use crate::engine::direct_hbm::gib;
use std::collections::BTreeMap;
#[cfg(test)]
use {super::Sequence, std::collections::BTreeSet};
use std::path::Path;

/// Independent verification lanes owned by this target layout.
pub const LANES: usize = TWO_SLOT_LANES as usize;
/// Supported context length per lane (one 4096-token QSA chunk).
pub const MAX_CTX: u64 = KV_CHUNK;
/// Replay and checkpoint ring depth per lane (`K = 3` -> 4 verify rows).
pub const RING: u64 = TWO_SLOT_RING;
/// Verify rows per lane in the `K = 3` two-slot step (`[4, 4]`, 8 packed rows).
pub const VERIFY_ROWS: u64 = 4;
/// Rows per lane in the exact 1-row/slot tail / prefill step (`[1, 1]`, 2 packed rows).
pub const TAIL_ROWS: u64 = 1;
/// Qwen4-35B-A3B vocabulary size.
pub const VOCAB: usize = 248_320;
/// Qwen4-35B-A3B hidden dimension.
#[cfg(test)]
pub const HIDDEN: usize = 2048;
/// Four-stream residual tap layers captured for optional DFlash2 target handoff.
pub const TAP_LAYERS: [usize; 5] = [19, 23, 27, 31, 35];
/// Device reserve matching `multi::batch::panels`.
pub const RESERVE_BYTES: u64 = 160 << 20;

const TAPS_FILE: &str = "direct_q4_taps_gaudi2.o";
const TAPS_PIN: &str = "46a3f3aa579ad711ef8a55717883251050e3a2e4f869bddc1d299d0e1cde9726f32b1972ee7e1feb0d89e7c3b06685ae";
const RESIDUAL_ROW_BYTES: u64 = 8192 * 2;
const TAP_ROW_BYTES: u64 = 2048 * 2;
const PLE_ROW_BYTES: u64 = 2048 * 2;

/// Total bytes of five `[2048, total_rows]` BF16 tap planes (4096-byte aligned per lane).
pub const fn tap_bytes(total_rows: u64) -> u64 {
    5 * TAP_ROW_BYTES * total_rows
}

fn check_slot(slot: usize) -> Result<()> {
    if slot >= LANES {
        return Err(format!("two-slot lane {slot} out of range (lanes={LANES})").into());
    }
    Ok(())
}

/// Which of the two layout-compatible two-slot steps to plan, bind, or launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TwoSlotStep {
    /// Two independent 1-row/slot replay slots (`widths = [1, 1]`, 2 packed rows).
    Single1,
    /// Two independent 4-row (`K = 3`) verify slots (`widths = [4, 4]`, 8 packed rows).
    Verify4,
}

impl TwoSlotStep {
    /// Target rows processed per slot in this step (`1` or `4`).
    pub const fn slot_rows(self) -> u64 {
        match self {
            Self::Single1 => TAIL_ROWS,
            Self::Verify4 => VERIFY_ROWS,
        }
    }

    /// Packed target rows across both slots (`2` or `8`).
    pub const fn total_rows(self) -> u64 {
        TWO_SLOT_LANES * self.slot_rows()
    }

    /// Map a per-slot row width back to its checked step variant.
    pub const fn from_slot_rows(slot_rows: u64) -> Option<Self> {
        match slot_rows {
            TAIL_ROWS => Some(Self::Single1),
            VERIFY_ROWS => Some(Self::Verify4),
            _ => None,
        }
    }
}

/// Pinned contract for optional five-tap 4-stream HC mean capture across both slots.
// TODO(rusty-bends-overhaul): `direct_q4_taps_gaudi2.o` computes each row's 4-stream
// mean strictly independently, so rows `0..slot_rows` depend only on slot 0 and rows
// `slot_rows..2*slot_rows` depend only on slot 1.
fn taps_program(total_rows: u64) -> Result<Program> {
    macro_rules! fixed {
        ($t:literal) => {{
            const ABI: abi::Signature = abi::Signature::new(
                &[
                    Input(Bf16),
                    Input(Bf16),
                    Input(Bf16),
                    Input(Bf16),
                    Input(Bf16),
                    Output(Bf16),
                    Output(Bf16),
                    Output(Bf16),
                    Output(Bf16),
                    Output(Bf16),
                ],
                &[
                    &[8192, $t],
                    &[8192, $t],
                    &[8192, $t],
                    &[8192, $t],
                    &[8192, $t],
                    &[2048, $t],
                    &[2048, $t],
                    &[2048, $t],
                    &[2048, $t],
                    &[2048, $t],
                ],
                &[$t],
                abi::grid([16, 1], 1),
            );
            ABI.program(TAPS_FILE, const { abi::pin(TAPS_PIN) }, |a, s, g| {
                ABI.check(a, s, g)
            })
        }};
    }
    match total_rows {
        2 => Ok(fixed!(2)),
        8 => Ok(fixed!(8)),
        _ => Err(format!("unsupported two-slot tap width {total_rows}").into()),
    }
}

/// Lower the optional five-tap capture kernel reading `L{19,23,27,31,35}_R_out`
/// and writing five contiguous `[2048, total_rows]` BF16 planes into `taps_span`.
pub(super) fn lower_taps(b: &RowsBindings<'_>, total_rows: u64, taps_span: Span) -> Result<Work> {
    let expected = tap_bytes(total_rows);
    if taps_span.bytes() != expected || !taps_span.address().is_multiple_of(CACHE_LINE) {
        return Err(format!(
            "invalid two-slot tap slab: got {} bytes at {:#x}, expected {expected} aligned to {CACHE_LINE}",
            taps_span.bytes(),
            taps_span.address()
        )
        .into());
    }
    let plane_bytes = TAP_ROW_BYTES * total_rows;
    let src_bytes = RESIDUAL_ROW_BYTES * total_rows;
    let rows_u32 = u32::try_from(total_rows)?;
    let mut args = Vec::with_capacity(10);
    for l in TAP_LAYERS {
        let name = format!("L{l}_R_out");
        let s0 = b.tensor(&name, false)?;
        let s1 = b.tensor(&name, true)?;
        if s0 != s1 || s0.bytes() != src_bytes || !s0.address().is_multiple_of(CACHE_LINE) {
            return Err(format!("unstable or mis-sized tap source {name}").into());
        }
        if s0.overlaps(taps_span) {
            return Err(format!("tap slab overlaps {name}").into());
        }
        args.push(Tensor::dense(s0, &[8192, rows_u32])?);
    }
    for i in 0..TAP_LAYERS.len() as u64 {
        let dst = taps_span.subspan(i * plane_bytes, plane_bytes)?;
        args.push(Tensor::dense(dst, &[2048, rows_u32])?);
    }
    Work::kernel(taps_program(total_rows)?, args)
}

/// Host-only plans for both [`TwoSlotStep::Verify4`] and [`TwoSlotStep::Single1`]
/// verified to share one identical persistent model [`Layout`] and weight catalog.
pub struct TwoSlotPlans {
    pub verify: RowsPlan,
    pub single: RowsPlan,
    /// Shared activation slab size covering both steps (only one DAG executes at a time).
    pub scratch_bytes: u64,
    /// Token ID line + 8-row route mirror staging bytes covering both steps.
    pub id_line_bytes: u64,
    /// Compact MME route storage bytes (allocated in the SDK's compact route pool).
    #[cfg(test)]
    pub route_bytes: u64,
    /// Optional five-tap capture slab bytes (`160 KiB` when enabled, `0` when disabled).
    pub tap_bytes: u64,
    capture_taps: bool,
}

/// Offline-authenticated TPC kernel libraries for both two-slot step widths.
pub struct TwoSlotLibraries {
    pub verify: Library,
    pub single: Library,
}

impl TwoSlotPlans {
    /// Build guarded two-slot (`B = 2, K = 3`, context `4096`) plans without five-tap capture.
    pub fn build(spec: &ModelSpec) -> Result<Self> {
        Self::build_with_taps(spec, false)
    }

    /// Build guarded two-slot (`B = 2, K = 3`, context `4096`) plans with optional
    /// five-tap capture (`TAP_LAYERS = [19, 23, 27, 31, 35]`).
    // TODO(rusty-bends-overhaul): prove `verify` and `single` own identical persistent
    // regions and weight catalogs, and that total HBM plus reserve stays within the card's budget (`super::hbm_limit`).
    pub fn build_with_taps(spec: &ModelSpec, capture_taps: bool) -> Result<Self> {
        // The paired steps have BF16 programs only so far.
        if spec.fp8_weights || spec.fp8_moe_experts || spec.lm_head != crate::engine::lm_head::LmHeadPrecision::Bf16 {
            return Err("two-lane Direct Qwen4 runs BF16 weights only".into());
        }
        let verify = RowsPlan::build_two_slot_replay(spec, VERIFY_ROWS)?;
        let single = RowsPlan::build_two_slot_replay(spec, TAIL_ROWS)?;
        if verify.layout != single.layout {
            return Err("incompatible two-slot verify and 1-row layouts".into());
        }
        let verify_weights = packed::catalog(&verify)?;
        let single_weights = packed::catalog(&single)?;
        if verify_weights != single_weights {
            return Err("incompatible two-slot verify and 1-row weight catalogs".into());
        }
        let scratch_bytes = verify.scratch_bytes.max(single.scratch_bytes);
        let id_line_bytes = line_bytes(TwoSlotStep::Verify4.total_rows())
            .max(line_bytes(TwoSlotStep::Single1.total_rows()));
        let taps = if capture_taps {
            tap_bytes(TwoSlotStep::Verify4.total_rows())
        } else {
            0
        };
        let plans = Self {
            verify,
            single,
            scratch_bytes,
            id_line_bytes,
            #[cfg(test)]
            route_bytes: ROUTES,
            tap_bytes: taps,
            capture_taps,
        };
        let reserved = plans.reserved_bytes()?;
        let limit = super::hbm_limit()?;
        if reserved > limit {
            return Err(format!(
                "q4 direct two-slot replay needs {:.2} GiB including reserve, exceeds the card's {:.2} GiB budget",
                gib(reserved),
                gib(limit),
            )
            .into());
        }
        Ok(plans)
    }

    /// The persistent model layout shared by both [`TwoSlotStep::Verify4`] and [`TwoSlotStep::Single1`].
    pub fn layout(&self) -> &Layout {
        &self.verify.layout
    }

    /// The [`RowsPlan`] for `step`.
    #[cfg(test)]
    pub fn step_plan(&self, step: TwoSlotStep) -> &RowsPlan {
        match step {
            TwoSlotStep::Single1 => &self.single,
            TwoSlotStep::Verify4 => &self.verify,
        }
    }

    /// Whether optional five-tap capture is enabled on this plan bundle.
    pub fn capture_taps(&self) -> bool {
        self.capture_taps
    }

    /// Page-aligned HBM bytes required for model, shared scratch, ID lines, and optional taps.
    /// Compact route storage lives in the SDK's compact route pool (`alloc_compact_routes`).
    // TODO(rusty-bends-overhaul): checked addition and 4 KiB rounding cannot overflow.
    pub fn hbm_bytes(&self) -> Result<u64> {
        [
            self.layout().bytes(),
            self.scratch_bytes,
            self.id_line_bytes,
            self.tap_bytes,
        ]
        .into_iter()
        .try_fold(0u64, u64::checked_add)
        .and_then(|v| v.checked_next_multiple_of(4096))
        .ok_or_else(|| "two-slot HBM size overflow".into())
    }

    /// Total HBM bytes including [`RESERVE_BYTES`].
    pub fn reserved_bytes(&self) -> Result<u64> {
        self.hbm_bytes()?
            .checked_add(RESERVE_BYTES)
            .ok_or_else(|| "two-slot reserved HBM overflow".into())
    }

    /// Bind `step` against caller-owned disjoint HBM slabs.
    // TODO(rusty-bends-overhaul): model, scratch, id_lines, and optional taps are aligned,
    // sufficiently sized, and pairwise disjoint.
    #[cfg(test)]
    pub fn bind<'a>(
        &'a self,
        step: TwoSlotStep,
        model: Span,
        scratch: Span,
        id_lines: Span,
        taps: Option<Span>,
    ) -> Result<TwoSlotBindings<'a>> {
        let plan = self.step_plan(step);
        let need_ids = line_bytes(step.total_rows());
        if id_lines.bytes() < need_ids || !id_lines.address().is_multiple_of(CACHE_LINE) {
            return Err("invalid two-slot id_lines slab".into());
        }
        let id_slice = id_lines.subspan(0, need_ids)?;
        let bindings = plan.bind(model, scratch)?;
        if !bindings.disjoint(id_slice) {
            return Err("two-slot id_lines overlaps model or scratch".into());
        }
        let tap_slice = match (self.capture_taps, taps) {
            (true, Some(slab)) => {
                let need = tap_bytes(step.total_rows());
                if slab.bytes() < need || !slab.address().is_multiple_of(CACHE_LINE) {
                    return Err("invalid two-slot tap slab".into());
                }
                let s = slab.subspan(0, need)?;
                if !bindings.disjoint(s) || s.overlaps(id_slice) {
                    return Err("two-slot tap slab overlaps model, scratch, or id_lines".into());
                }
                Some(s)
            }
            (false, None) => None,
            (true, None) => {
                return Err("two-slot plan has tap capture enabled but no tap slab was bound".into())
            }
            (false, Some(_)) => {
                return Err("two-slot plan has tap capture disabled; unexpected tap slab".into())
            }
        };
        Ok(TwoSlotBindings {
            step,
            #[cfg(test)]
            plan,
            bindings,
            id_lines: id_slice,
            #[cfg(test)]
            taps: tap_slice,
        })
    }

    /// Offline proof and SHA-384 ELF authentication for both step widths on both parities.
    pub fn audit(&self, kernels_dir: &Path) -> Result<TwoSlotLibraries> {
        Ok(TwoSlotLibraries {
            verify: proof_with_taps(&self.verify, kernels_dir, false, self.capture_taps)?,
            single: proof_with_taps(&self.single, kernels_dir, false, self.capture_taps)?,
        })
    }
}

/// Per-slot host-written inputs for one step launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotInputs {
    /// `s{j}_ids`: `[slot_rows]` I32 (read by `s{j}_accept`).
    pub ids: Span,
    /// `slot_rows` cache-line-aligned 128-byte lines in `id_lines` (read by `direct_embed`).
    pub id_lines: Vec<Span>,
    /// `s{j}_cursor`: `[1]` I32.
    pub cursor: Span,
    /// `s{j}_a_in`: `[1]` I32 (previous accepted slot index `0..slot_rows_prev`).
    pub a_in: Span,
    /// `s{j}_rp_first`: `[1]` I32 (first replay cursor; `cursor == rp_first` skips GDN replay).
    pub rp_first: Span,
    /// Slice of `L1_ple_emb` for this slot: `[2048, slot_rows]` BF16, 4096-byte aligned.
    pub ple_emb: Span,
}

/// Per-slot device-written target outputs for one step launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotOutputs {
    /// `s{j}_tokens`: `[1, slot_rows]` I32 (per-slot greedy argmax predictions).
    pub tokens: Span,
    /// `s{j}_logit_col`: `[248320, slot_rows]` BF16 (gathered final head rows, cache-aligned).
    pub logits: Span,
    /// `s{j}_a_out`: `[1]` I32 (last accepted row index in `0..slot_rows`).
    pub a_out: Span,
    /// `s{j}_cursor_out`: `[1]` I32 (`cursor + accepted_count`).
    pub cursor_out: Span,
    /// `s{j}_emitted`: `[slot_rows]` I32 (accepted prefix + bonus token, `-1` padded).
    pub emitted: Span,
    /// `s{j}_fix_out`: `[2]` I32 (unused leaf fix-up for chain verify; `(-1, -1)`).
    pub fix_out: Span,
}

/// Summary of one lowered two-slot target step for verification and scheduling audits.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg(test)]
pub struct LoweredSummary {
    pub step: TwoSlotStep,
    pub ops: usize,
    pub sections: usize,
    pub stock_wds: u32,
    pub routed_wds: u32,
    pub total_route_words: u32,
    pub published_layers: usize,
    pub max_section_ops: usize,
    pub max_control_deps: usize,
    pub has_taps: bool,
    pub kernel_files: BTreeSet<&'static str>,
}

/// Executable offline lowering result for one parity of a [`TwoSlotStep`].
#[cfg(test)]
pub struct LoweredStep {
    step: TwoSlotStep,
    sequence: Sequence,
    summary: LoweredSummary,
}

#[cfg(test)]
impl LoweredStep {
    #[cfg(test)]
    pub fn step(&self) -> TwoSlotStep {
        self.step
    }

    pub fn summary(&self) -> &LoweredSummary {
        &self.summary
    }

    pub fn published(&self) -> &[u32] {
        &self.sequence.published
    }

    pub fn labels(&self) -> &[String] {
        &self.sequence.labels
    }

    pub fn stock_wds(&self) -> u32 {
        self.sequence.stock
    }

    pub fn op_count(&self) -> usize {
        self.sequence.ops.len()
    }
}

/// Typed, bounds-checked bindings for one [`TwoSlotStep`] over caller-owned HBM spans.
pub struct TwoSlotBindings<'a> {
    step: TwoSlotStep,
    #[cfg(test)]
    plan: &'a RowsPlan,
    bindings: RowsBindings<'a>,
    id_lines: Span,
    #[cfg(test)]
    taps: Option<Span>,
}

impl<'a> TwoSlotBindings<'a> {
    #[cfg(test)]
    pub fn step(&self) -> TwoSlotStep {
        self.step
    }

    #[cfg(test)]
    pub fn plan(&self) -> &'a RowsPlan {
        self.plan
    }

    /// Resolve a raw tensor name from the underlying [`RowsBindings`].
    pub fn tensor(&self, name: &str, parity: bool) -> Result<Span> {
        Ok(self.bindings.tensor(name, parity)?)
    }

    /// Resolve a plain one-row `K = 0` handoff tensor (`L{l}_S_out`, `L{l}_cs_out`,
    /// `L1_ps_out`, `L{l}_{k,v,ik,ib}cache`) for `slot`.
    #[cfg(test)]
    pub fn plain_handoff(&self, slot: usize, plain_name: &str, parity: bool) -> Result<Span> {
        Ok(self.bindings.plain_slot(slot, plain_name, parity)?)
    }

    /// Host-written input views for `slot` (`0` or `1`).
    pub fn slot_inputs(&self, slot: usize, parity: bool) -> Result<SlotInputs> {
        check_slot(slot)?;
        let w = self.step.slot_rows();
        let pfx = format!("s{slot}_");
        let ple_all = self.bindings.tensor("L1_ple_emb", parity)?;
        let ple_slice = ple_all.subspan(slot as u64 * w * PLE_ROW_BYTES, w * PLE_ROW_BYTES)?;
        let mut lines = Vec::with_capacity(w as usize);
        for r in 0..w {
            let line = self
                .id_lines
                .subspan((slot as u64 * w + r) * CACHE_LINE, CACHE_LINE)?;
            lines.push(line);
        }
        Ok(SlotInputs {
            ids: self.bindings.tensor(&format!("{pfx}ids"), parity)?,
            id_lines: lines,
            cursor: self.bindings.tensor(&format!("{pfx}cursor"), parity)?,
            a_in: self.bindings.tensor(&format!("{pfx}a_in"), parity)?,
            rp_first: self.bindings.tensor(&format!("{pfx}rp_first"), parity)?,
            ple_emb: ple_slice,
        })
    }

    /// Target output views for `slot` (`0` or `1`), including gathered head logits,
    /// greedy argmax tokens, and on-device chain-accept outputs.
    pub fn slot_outputs(&self, slot: usize, parity: bool) -> Result<SlotOutputs> {
        check_slot(slot)?;
        let pfx = format!("s{slot}_");
        Ok(SlotOutputs {
            tokens: self.bindings.tensor(&format!("{pfx}tokens"), parity)?,
            logits: self.bindings.tensor(&format!("{pfx}logit_col"), parity)?,
            a_out: self.bindings.tensor(&format!("{pfx}a_out"), parity)?,
            cursor_out: self.bindings.tensor(&format!("{pfx}cursor_out"), parity)?,
            emitted: self.bindings.tensor(&format!("{pfx}emitted"), parity)?,
            fix_out: self.bindings.tensor(&format!("{pfx}fix_out"), parity)?,
        })
    }

    /// Per-slot `[8192, slot_rows]` BF16 residual slices from the five DFlash2 tap layers
    /// (`L{19,23,27,31,35}_R_out`). Parity-invariant and pairwise disjoint across slots.
    #[cfg(test)]
    pub fn slot_tap_sources(&self, slot: usize) -> Result<[Span; 5]> {
        check_slot(slot)?;
        let w = self.step.slot_rows();
        let bytes = RESIDUAL_ROW_BYTES * w;
        let off = slot as u64 * bytes;
        let mut out = Vec::with_capacity(TAP_LAYERS.len());
        for &l in &TAP_LAYERS {
            let name = format!("L{l}_R_out");
            let a = self.bindings.tensor(&name, false)?;
            let b = self.bindings.tensor(&name, true)?;
            if a != b {
                return Err(format!("parity-dependent tap source {name}").into());
            }
            out.push(a.subspan(off, bytes)?);
        }
        out.try_into()
            .map_err(|_| "unexpected tap source count".into())
    }

    /// Per-slot `[2048, slot_rows]` BF16 captured 4-stream mean tap planes when optional
    /// five-tap capture is bound, or `None` when disabled.
    #[cfg(test)]
    pub fn slot_taps(&self, slot: usize) -> Result<Option<[Span; 5]>> {
        check_slot(slot)?;
        let Some(slab) = self.taps else {
            return Ok(None);
        };
        let w = self.step.slot_rows();
        let total_rows = self.step.total_rows();
        let plane_bytes = TAP_ROW_BYTES * total_rows;
        let slot_bytes = TAP_ROW_BYTES * w;
        let slot_off = slot as u64 * slot_bytes;
        let mut out = Vec::with_capacity(TAP_LAYERS.len());
        for i in 0..TAP_LAYERS.len() as u64 {
            let plane = slab.subspan(i * plane_bytes, plane_bytes)?;
            out.push(plane.subspan(slot_off, slot_bytes)?);
        }
        Ok(Some(
            out.try_into()
                .map_err(|_| "unexpected tap output count")?,
        ))
    }

    /// All mutable HBM spans belonging exclusively to `slot` that must be zeroed when
    /// admitting a fresh request on `slot` at shared step parity `parity`, without
    /// disturbing the sibling slot.
    // TODO(rusty-bends-overhaul): every returned span belongs solely to `slot` and is
    // disjoint from every weight, shared table, and sibling-slot span.
    pub fn slot_reset_spans(&self, slot: usize, parity: bool) -> Result<Vec<Span>> {
        check_slot(slot)?;
        let pfx = format!("s{slot}_");
        let mut spans = Vec::with_capacity(40 + 30 * 2 + 1);
        for l in 0..LAYERS {
            if (l + 1) % 4 == 0 {
                for cache in ["kcache", "vcache", "ikcache", "ibcache"] {
                    spans.push(self.bindings.tensor(&format!("{pfx}L{l}_{cache}"), parity)?);
                }
            } else {
                // (the first chunk of a request reads the state in `gs`, and of the keys and rows
                // beside it only those the request itself wrote)
                for state in ["gs", "cs_in"] {
                    spans.push(self.bindings.tensor(&format!("{pfx}L{l}_{state}"), parity)?);
                }
            }
        }
        spans.push(self.bindings.tensor(&format!("{pfx}L1_ps_in"), parity)?);
        Ok(spans)
    }

    /// Lower the complete 40-layer step (+ optional five-tap capture) for `parity`
    /// into validated hardware operations, sections, and DAG control dependencies.
    #[cfg(test)]
    pub fn lower(&self, storage: Span, parity: bool) -> Result<LoweredStep> {
        let bound = Bound {
            p: self.plan,
            b: self.bindings,
            odd: parity,
            id_lines: self.id_lines,
            prefill_commit: false,
        };
        let sequence = bound.lower_with_taps(storage, self.taps)?;
        let sections = sequence.sections(self.plan)?;
        let mut max_section_ops = 0usize;
        let mut max_control_deps = 0usize;
        for section in &sections {
            let deps = section.controls();
            max_section_ops = max_section_ops.max(section.ops.len());
            max_control_deps = max_control_deps.max(deps.iter().map(Vec::len).max().unwrap_or(0));
            if section.ops.len() > 4096 || max_control_deps > 64 {
                return Err("two-slot section exceeds Direct DAG limits".into());
            }
        }
        let mut routed_wds = 0u32;
        let mut kernel_files = BTreeSet::new();
        for op in &sequence.ops {
            match op {
                Work::Routed(_, n) => {
                    routed_wds = routed_wds
                        .checked_add(*n)
                        .ok_or("two-slot routed WD overflow")?;
                }
                Work::Kernel(p, _, _) => {
                    kernel_files.insert(p.file);
                }
                Work::Matrix(_) => {}
            }
        }
        let total_route_words = sequence
            .stock
            .checked_add(routed_wds)
            .ok_or("two-slot route word overflow")?;
        if u64::from(total_route_words) * 4 > storage.bytes() {
            return Err("two-slot route words exceed Compact storage".into());
        }
        let summary = LoweredSummary {
            step: self.step,
            ops: sequence.ops.len(),
            sections: sections.len(),
            stock_wds: sequence.stock,
            routed_wds,
            total_route_words,
            published_layers: sequence.published.len(),
            max_section_ops,
            max_control_deps,
            has_taps: self.taps.is_some(),
            kernel_files,
        };
        Ok(LoweredStep {
            step: self.step,
            sequence,
            summary,
        })
    }
}

/// Prepared executable Direct-SCAL panel for one [`TwoSlotStep`] (both state parities),
/// mirroring `multi::batch::panels::Panel` so `multi::batch` can launch it directly.
pub struct TwoSlotPanel {
    pub step: TwoSlotStep,
    pub plan: RowsPlan,
    pub(super) programs: [Vec<Part>; 2],
    _routes: ResidentBuffer,
    pub(super) widths: rows::Rows,
    #[cfg(test)]
    pub taps: Option<Span>,
}

struct BuiltPart<P> {
    program: P,
    stock: u32,
    batches: u32,
}

trait TwoSlotBuildOps {
    type Program;

    fn verify_lease(&mut self) -> Result<()>;
    fn reset_routes(&mut self) -> Result<()>;
    fn prepare_section(
        &mut self,
        odd: bool,
        part_idx: usize,
        section: &Section<'_>,
    ) -> Result<Self::Program>;
    fn check_and_verify(&mut self, program: &Self::Program) -> Result<()>;
    fn release_program(&mut self, program: Self::Program) -> Result<()>;
}

struct LiveTwoSlotOps<'a> {
    s: &'a mut DagSession,
    lease: &'a Lease,
    storage: ResidentBuffer,
    step: TwoSlotStep,
    set: &'a Active<'a>,
}

impl TwoSlotBuildOps for LiveTwoSlotOps<'_> {
    type Program = PreparedDag;

    fn verify_lease(&mut self) -> Result<()> {
        self.lease.before_program()?;
        Ok(())
    }

    fn reset_routes(&mut self) -> Result<()> {
        let clear = vec![0u8; self.storage.bytes() as usize];
        self.s.upload(self.storage, &clear)?;
        if self.s.download(self.storage)? != clear {
            return Err("two-slot route init drift".into());
        }
        Ok(())
    }

    fn prepare_section(
        &mut self,
        odd: bool,
        part_idx: usize,
        section: &Section<'_>,
    ) -> Result<PreparedDag> {
        let mandatory = section.controls();
        let set = self.set;
        self.s
            .prepare_tiled_mixed_pipeline(|binder| {
                let operations = section
                    .ops
                    .iter()
                    .zip(mandatory)
                    .enumerate()
                    .map(|(i, (op, after))| {
                        Ok(Node {
                            op: op
                                .bind(binder, set)
                                .map_err(|e| format!("node {i}: {e}"))?,
                            after,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(binder
                    .with_tiled_dependencies(operations)
                    .map_err(|e| format!("dependencies: {e}"))?)
            })
            .map_err(|e| {
                format!(
                    "prepare two-slot {:?} odd={odd} part {part_idx} ({} nodes): {e}",
                    self.step,
                    section.ops.len(),
                )
                .into()
            })
    }

    fn check_and_verify(&mut self, dag: &PreparedDag) -> Result<()> {
        let wins = dag.window_increments();
        if !dag.uses_compact_mme()
            || wins.is_empty()
            || wins.iter().any(|&n| n == 0 || n >= 128)
            || wins.iter().sum::<u32>() != dag.increments()
        {
            return Err(format!("unexpected two-slot completion plan: {wins:?}").into());
        }
        self.s.verify_program(dag)?;
        Ok(())
    }

    fn release_program(&mut self, dag: PreparedDag) -> Result<()> {
        self.s.release(dag)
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

fn combine_build_errors(
    orig: Box<dyn std::error::Error>,
    teardown: Vec<String>,
) -> Box<dyn std::error::Error> {
    if teardown.is_empty() {
        orig
    } else {
        format!("{orig}; teardown release failed: {}", teardown.join("; ")).into()
    }
}

// TODO(rusty-bends-overhaul): every prepared program across both parities and all sections
// is released in LIFO order on any partial-build failure, preserving original and teardown errors.
fn prepare_sections_into<O: TwoSlotBuildOps>(
    ops: &mut O,
    odd: bool,
    t: u64,
    sections: &[Section<'_>],
    parts: &mut Vec<BuiltPart<O::Program>>,
    pending: &mut Option<O::Program>,
) -> Result<()> {
    for section in sections {
        let dag = ops.prepare_section(odd, parts.len(), section)?;
        *pending = Some(dag);
        ops.check_and_verify(pending.as_ref().unwrap())?;
        let dag = pending.take().unwrap();
        parts.push(BuiltPart {
            program: dag,
            stock: section.ops.iter().map(Work::stock).sum(),
            batches: section.layers * route_batches(t) as u32,
        });
    }
    Ok(())
}

// TODO(rusty-bends-overhaul): partial-build errors in either parity release every already-prepared
// program before returning, preserving both the original error and all release errors.
fn build_two_slot_programs<O: TwoSlotBuildOps>(
    ops: &mut O,
    plan: &RowsPlan,
    model_span: Span,
    scratch_span: Span,
    id_lines: Span,
    storage_span: Span,
    taps: Option<Span>,
) -> Result<[Vec<BuiltPart<O::Program>>; 2]> {
    let mut pairs: Vec<Vec<BuiltPart<O::Program>>> = Vec::with_capacity(2);
    let mut current_parts: Vec<BuiltPart<O::Program>> = Vec::new();
    let mut pending: Option<O::Program> = None;

    let res: Result<[Vec<BuiltPart<O::Program>>; 2]> = (|| {
        let t = plan.rows;
        let mut counts = None;
        for odd in [false, true] {
            ops.verify_lease()?;
            let seq = Bound {
                p: plan,
                b: plan.bind(model_span, scratch_span)?,
                odd,
                id_lines,
                prefill_commit: false,
            }
            .lower_with_taps(storage_span, taps)?;
            let curr = (seq.stock, seq.published.clone(), edges(&seq.ops));
            if counts.as_ref().is_some_and(|c| c != &curr) {
                return Err("two-slot parity changed schedule or route offsets".into());
            }
            counts = Some(curr);
            ops.reset_routes()?;
            let sections = seq.sections(plan)?;
            if plan.slot_spec().is_some_and(|c| c.slot_rows == VERIFY_ROWS) && sections.len() != 1 {
                return Err(format!(
                    "Verify4 odd={odd} must lower to exactly one section (got {})",
                    sections.len()
                )
                .into());
            }
            prepare_sections_into(ops, odd, t, &sections, &mut current_parts, &mut pending)?;
            pairs.push(std::mem::take(&mut current_parts));
        }
        counts.ok_or("missing two-slot programs")?;
        if pairs.len() != 2 {
            return Err("missing two-slot program parity".into());
        }
        let odd_parts = pairs.pop().unwrap();
        let even_parts = pairs.pop().unwrap();
        Ok([even_parts, odd_parts])
    })();

    match res {
        Ok(built) => Ok(built),
        Err(orig) => {
            let mut to_release = Vec::new();
            if let Some(p) = pending.take() {
                to_release.push(p);
            }
            to_release.extend(current_parts.into_iter().rev().map(|p| p.program));
            for parts in pairs.into_iter().rev() {
                to_release.extend(parts.into_iter().rev().map(|p| p.program));
            }
            let teardown = release_programs(to_release, |p| ops.release_program(p));
            Err(combine_build_errors(orig, teardown))
        }
    }
}

impl TwoSlotPanel {
    /// Stage kernels, lower both parities, verify route-table invariance, and prepare
    /// executable Compact-MME DAGs on `session`.
    // TODO(rusty-bends-overhaul): both parities prepare identical stock/routed counts,
    // verify cleared compact route storage, pass `verify_program`, and release every
    // already-prepared program on any partial-build error.
    pub(super) fn build(
        s: &mut DagSession,
        lease: &Lease,
        buf: Buffers,
        plan: RowsPlan,
        lib: &Library,
        taps: Option<Span>,
    ) -> Result<Self> {
        let cfg = plan
            .slot_spec()
            .ok_or("TwoSlotPanel requires a two-slot replay RowsPlan")?;
        let step = TwoSlotStep::from_slot_rows(cfg.slot_rows)
            .ok_or("unsupported two-slot panel width")?;
        let t = plan.rows;
        let width = rows::Rows::new(t.min(8).try_into()?)?;
        let auth = lib.authenticate(width)?;
        let storage = s.alloc_compact_routes(ROUTES)?;
        let id_lines = buf.ids.span().subspan(0, line_bytes(t))?;
        let taps = match taps {
            Some(slab) => {
                let need = tap_bytes(t);
                if slab.bytes() < need || !slab.address().is_multiple_of(CACHE_LINE) {
                    return Err("invalid two-slot panel tap slab".into());
                }
                Some(slab.subspan(0, need)?)
            }
            None => None,
        };
        let first_seq = Bound {
            p: &plan,
            b: plan.bind(buf.model.span(), buf.scratch.span())?,
            odd: false,
            id_lines,
            prefill_commit: false,
        }
        .lower_with_taps(storage.span(), taps)?;
        let layout = window::pack(&first_seq.ops, &auth)?;
        let entries = window::entries(&layout, &auth)?;
        let mut set = Active::new();
        let mut slots = BTreeMap::new();
        for (&name, k) in &auth {
            lease.before_program()?;
            let (handle, entry) = if let Some((index, entry)) = entries.get(name) {
                let handle = if let Some(&h) = slots.get(index) {
                    h
                } else {
                    let h = s.stage_kernel(entry)?;
                    slots.insert(*index, h);
                    h
                };
                (handle, entry)
            } else {
                (s.stage_kernel(k)?, k)
            };
            set.insert(name, (handle, entry));
        }

        let mut ops = LiveTwoSlotOps {
            s,
            lease,
            storage,
            step,
            set: &set,
        };
        let [even, odd] = build_two_slot_programs(
            &mut ops,
            &plan,
            buf.model.span(),
            buf.scratch.span(),
            id_lines,
            storage.span(),
            taps,
        )?;
        let to_parts = |built: Vec<BuiltPart<PreparedDag>>| -> Vec<Part> {
            built
                .into_iter()
                .map(|p| Part {
                    program: p.program,
                    stock: p.stock,
                    batches: p.batches,
                    trimmed: 0,
                    names: vec![],
                })
                .collect()
        };
        Ok(Self {
            step,
            plan,
            programs: [to_parts(even), to_parts(odd)],
            _routes: storage,
            widths: width,
            #[cfg(test)]
            taps,
        })
    }

    pub(super) fn routes_span(&self) -> Span {
        self._routes.span()
    }

    pub(super) fn bind(&self, buf: Buffers) -> Result<TwoSlotBindings<'_>> {
        let need_ids = line_bytes(self.step.total_rows());
        let id_lines = buf.ids.span().subspan(0, need_ids)?;
        let bindings = self.plan.bind(buf.model.span(), buf.scratch.span())?;
        if !bindings.disjoint(id_lines) {
            return Err("two-slot panel id_lines overlaps model or scratch".into());
        }
        Ok(TwoSlotBindings {
            step: self.step,
            #[cfg(test)]
            plan: &self.plan,
            bindings,
            id_lines,
            #[cfg(test)]
            taps: self.taps,
        })
    }

    pub fn verify(&self, s: &mut DagSession) -> Result<()> {
        for part in self.programs.iter().flatten() {
            s.verify_program(&part.program)?;
        }
        Ok(())
    }

    pub fn release(self, s: &mut DagSession) -> Result<()> {
        let all: Vec<PreparedDag> = self
            .programs
            .into_iter()
            .flatten()
            .map(|part| part.program)
            .collect();
        let errs = release_programs(all.into_iter().rev(), |dag| s.release(dag));
        if errs.is_empty() {
            Ok(())
        } else {
            Err(format!("two-slot panel release failed: {}", errs.join("; ")).into())
        }
    }
}

/// Independent per-slot cursor and replay-ring state tracked on the host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotReplayState {
    pub cursor: usize,
    pub rp_first: usize,
    pub a_in: usize,
    pub prev_rows: usize,
    pub active: bool,
}

impl SlotReplayState {
    /// Parked idle slot: safe dummy cursor `0`, `NR = 0` replay on every launch.
    pub const fn idle() -> Self {
        Self {
            cursor: 0,
            rp_first: 0,
            a_in: 0,
            prev_rows: 1,
            active: false,
        }
    }

    /// Freshly admitted slot after zeroing its KV and current-parity recurrent inputs.
    pub const fn fresh() -> Self {
        Self {
            cursor: 0,
            rp_first: 0,
            a_in: 0,
            prev_rows: 1,
            active: true,
        }
    }

    /// Hand off a slot from a plain `K = 0` pass whose state was written to row 0 of
    /// this slot's state pairs at `!parity` (see [`TwoSlotBindings::plain_handoff`]).
    /// Sets `rp_first = cursor` and `a_in = 0` so the first replay step runs `NR = 0`
    /// without replaying stale ring rows.
    // TODO(rusty-bends-overhaul): K=0 handoff cursor stays within `0..=MAX_CTX` and
    // skips replay (`cursor == rp_first`) on its first replay launch.
    #[cfg(test)]
    pub fn from_k0_handoff(cursor: usize) -> Result<Self> {
        if cursor > MAX_CTX as usize {
            return Err(format!("K=0 handoff cursor {cursor} exceeds {MAX_CTX}").into());
        }
        Ok(Self {
            cursor,
            rp_first: cursor,
            a_in: 0,
            prev_rows: 1,
            active: true,
        })
    }

    /// Number of prior ring rows `gaudium_gdn_f32r` will replay on the next step (`0..=RING`).
    #[cfg(test)]
    pub const fn replayed_rows(&self) -> usize {
        if self.cursor == self.rp_first {
            0
        } else {
            self.a_in + 1
        }
    }

    /// Validate that this slot can safely execute `step_rows` target rows (`1` or `4`)
    /// with `token_ids` without overflowing `MAX_CTX` or reading unwritten ring rows.
    // TODO(rusty-bends-overhaul): cursor + step_rows <= MAX_CTX, a_in < prev_rows <= RING,
    // every token is a real vocabulary ID, and cursor == rp_first requires a_in == 0.
    pub fn validate_step(&self, step_rows: usize, token_ids: &[i32]) -> Result<()> {
        if !matches!(step_rows, 1 | 4) || token_ids.len() != step_rows {
            return Err(format!(
                "invalid slot step width {step_rows} with {} ids",
                token_ids.len()
            )
            .into());
        }
        if token_ids.iter().any(|&id| !(0..VOCAB as i32).contains(&id)) {
            return Err("two-slot token id outside vocabulary".into());
        }
        if self.rp_first > self.cursor
            || self.prev_rows == 0
            || self.prev_rows > RING as usize
            || self.a_in >= self.prev_rows
            || (self.cursor == self.rp_first && self.a_in != 0)
        {
            return Err(format!("invalid slot replay state {self:?}").into());
        }
        if self
            .cursor
            .checked_add(step_rows)
            .is_none_or(|end| end > MAX_CTX as usize)
        {
            return Err(format!(
                "slot step overflows context: cursor={} + rows={} > {MAX_CTX}",
                self.cursor, step_rows
            )
            .into());
        }
        Ok(())
    }

    /// Commit `accepted` rows (`1..=step_rows`) after a completed step, keeping `rp_first`
    /// anchored for subsequent replay launches.
    // TODO(rusty-bends-overhaul): accepted prefix is nonempty, bounded by step_rows and
    // context, and sets a_in = accepted - 1 < prev_rows = step_rows.
    pub fn commit(&mut self, step_rows: usize, accepted: usize) -> Result<()> {
        if !self.active {
            return Err("cannot commit tokens on an idle slot".into());
        }
        if !matches!(step_rows, 1 | 4)
            || accepted == 0
            || accepted > step_rows
            || self
                .cursor
                .checked_add(accepted)
                .is_none_or(|end| end > MAX_CTX as usize)
        {
            return Err(format!(
                "invalid slot commit: cursor={} step_rows={step_rows} accepted={accepted}",
                self.cursor
            )
            .into());
        }
        self.cursor += accepted;
        self.a_in = accepted - 1;
        self.prev_rows = step_rows;
        Ok(())
    }
}

/// Host-formatted control words for one slot ready for H2D upload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotStagedInputs {
    pub ids: Vec<u8>,
    pub cursor: [u8; 4],
    pub a_in: [u8; 4],
    pub rp_first: [u8; 4],
}

/// Complete host-formatted control and `id_lines` payload for one physical launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TwoSlotStaging {
    pub step: TwoSlotStep,
    pub slots: [SlotStagedInputs; LANES],
    /// Packed cache-aligned token lines (`total_rows * 128` bytes), slot 0 then slot 1.
    pub id_lines: Vec<u8>,
}

/// Coordinated host state for two independent replay slots sharing one step parity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TwoSlotState {
    slots: [SlotReplayState; LANES],
    odd: bool,
}

impl Default for TwoSlotState {
    fn default() -> Self {
        Self::new()
    }
}

impl TwoSlotState {
    pub const fn new() -> Self {
        Self {
            slots: [SlotReplayState::idle(); LANES],
            odd: false,
        }
    }

    pub const fn odd(&self) -> bool {
        self.odd
    }

    pub fn slot(&self, slot: usize) -> Result<&SlotReplayState> {
        check_slot(slot)?;
        Ok(&self.slots[slot])
    }

    /// Admit a fresh request on `slot` (caller must zero `slot_reset_spans(slot, self.odd())`).
    /// Does not disturb the sibling slot or the shared parity.
    pub fn admit_fresh(&mut self, slot: usize) -> Result<()> {
        check_slot(slot)?;
        self.slots[slot] = SlotReplayState::fresh();
        Ok(())
    }

    /// Hand off `slot` from a plain `K = 0` pass at `cursor` without disturbing the sibling
    /// slot or the shared parity.
    #[cfg(test)]
    pub fn admit_k0_handoff(&mut self, slot: usize, cursor: usize) -> Result<()> {
        check_slot(slot)?;
        self.slots[slot] = SlotReplayState::from_k0_handoff(cursor)?;
        Ok(())
    }

    /// Park `slot` idle after its request finishes or is cancelled.
    pub fn park_idle(&mut self, slot: usize) -> Result<()> {
        check_slot(slot)?;
        self.slots[slot] = SlotReplayState::idle();
        Ok(())
    }

    /// Choose [`TwoSlotStep::Verify4`] when at least one active slot requests 4-row
    /// speculation and both slots fit `cursor + 4 <= MAX_CTX`; otherwise fall back to
    /// [`TwoSlotStep::Single1`] if both fit `cursor + 1 <= MAX_CTX`, or fail closed.
    pub fn select_step(&self, want_verify: [bool; LANES]) -> Result<TwoSlotStep> {
        if !self.slots.iter().any(|s| s.active) {
            return Err("no active slot in two-slot batch".into());
        }
        let wants_4 = self
            .slots
            .iter()
            .zip(want_verify)
            .any(|(s, want)| s.active && want);
        let fits = |w: usize| {
            self.slots
                .iter()
                .all(|s| !s.active || s.cursor.checked_add(w).is_some_and(|e| e <= MAX_CTX as usize))
        };
        if wants_4 && fits(VERIFY_ROWS as usize) {
            Ok(TwoSlotStep::Verify4)
        } else if fits(TAIL_ROWS as usize) {
            Ok(TwoSlotStep::Single1)
        } else {
            Err("two-slot active cursor reached MAX_CTX; cannot step".into())
        }
    }

    /// Validate both slots fail-closed and serialize per-slot controls + packed `id_lines`.
    pub fn stage_step(&self, step: TwoSlotStep, ids: [&[i32]; LANES]) -> Result<TwoSlotStaging> {
        let w = step.slot_rows() as usize;
        let total = step.total_rows() as usize;
        let mut id_lines = vec![0u8; total * CACHE_LINE as usize];
        let mut staged = Vec::with_capacity(LANES);
        for (j, (&slot, &toks)) in self.slots.iter().zip(&ids).enumerate() {
            slot.validate_step(w, toks)?;
            for (r, &tok) in toks.iter().enumerate() {
                let line = (j * w + r) * CACHE_LINE as usize;
                id_lines[line..line + 4].copy_from_slice(&tok.to_le_bytes());
            }
            staged.push(SlotStagedInputs {
                ids: toks.iter().flat_map(|v| v.to_le_bytes()).collect(),
                cursor: i32::try_from(slot.cursor)?.to_le_bytes(),
                a_in: i32::try_from(slot.a_in)?.to_le_bytes(),
                rp_first: i32::try_from(slot.rp_first)?.to_le_bytes(),
            });
        }
        Ok(TwoSlotStaging {
            step,
            slots: staged.try_into().map_err(|_| "slot staging arity")?,
            id_lines,
        })
    }

    /// Advance both slots after one physical step completes, flipping shared parity once.
    /// Active slots must supply `Some(accepted)` in `1..=step.slot_rows()`; idle slots must
    /// supply `None` and stay safely parked at `(cursor=0, rp_first=0, a_in=0)`.
    pub fn advance(&mut self, step: TwoSlotStep, accepted: [Option<usize>; LANES]) -> Result<()> {
        let w = step.slot_rows() as usize;
        // Validate both slots before mutating either so failed calls leave state untouched.
        let mut next = self.slots;
        for (slot, acc) in next.iter_mut().zip(accepted) {
            match (slot.active, acc) {
                (true, Some(n)) => slot.commit(w, n)?,
                (false, None) => *slot = SlotReplayState::idle(),
                (true, None) => return Err("missing accepted count for active slot".into()),
                (false, Some(_)) => return Err("unexpected accepted count for idle slot".into()),
            }
        }
        self.slots = next;
        self.odd = !self.odd;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
