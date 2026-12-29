//! Shared activation steering (`--steer`) for Direct-SCAL engines.
//!
//! Every Direct family reuses the same authenticated TPC kernel (`kernels/tpc/steer_gaudi2.c`),
//! HBM buffer accounting, lane-ordered direction encoding, per-lane dose cells, and prefix-cache
//! mark isolation:
//! - When `--steer` is not configured at load, no steer node is emitted and no HBM is allocated
//!   (zero cost in launches, command pages, HBM and host transfers).
//! - When `--steer` is configured, one `gaudium_steer` node is placed right after trigger layer
//!   `layer` writes `L{layer}_out`, writing the projected rows into a dedicated `steer_out` span
//!   so unsteered `L{layer}_out` remains intact for step taps and future auto-mode readings.
//! - Each lane has its own 256-byte dose cell (`f32 {64, 1}`); multi-lane shared steps place
//!   `S` slots' cells side by side (`f32 {64, S}`), with `0.0` for unsteered/idle lanes.
//! - Prefix reuse isolation uses a synthetic `ImageId` mark at `start: 0` (after any RoPE mark,
//!   before images): none at fixed dose 0, a deterministic digest at fixed non-zero dose, and
//!   tainting/clearing the held card state whenever the live dose changes during a request.

use crate::engine::direct_abi::{dense, pin, split, TableKernel, TableKernels, TableTexts, CORES};
use crate::engine::mem_report::MemReport;
use crate::engine::qwen3::prefix_cache::ImageId;
#[cfg(test)]
use crate::steer::Ask;
#[cfg(test)]
use crate::steer::Control;
use crate::steer::{self, Mode, Source as SteerSource, Steering};
use crate::synapse::recipe_cache::Sha256;
use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE},
    packets::{dag::Operation, PacketError},
    runtime::dag::{DagBinder, DagSession, ResidentBuffer},
    tpc::{
        Element::{Bf16, F32},
        IndexSpace,
        Operand::{Input, Output},
        Tensor,
    },
};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Elements of one lane's dose cell (`f32 {64, 1}`, all 64 lanes hold the same scalar dose).
pub(crate) const DOSE_ELEMS: u64 = 64;
/// Bytes of one lane's dose cell (`256` bytes, 2 cache lines).
pub(crate) const DOSE_CELL_BYTES: u64 = DOSE_ELEMS * 4;

/// Verified TPC contract for `kernels/tpc/steer_gaudi2.c` (`gaudium_steer`).
///
/// Operands:
/// - `0`: `x` BF16 `[C, P]` where `C > 0`, `C % 128 == 0`, `P = R * S`
/// - `1`: `r` F32 `[C]` (unit direction in lane order inside each block of 128)
/// - `2`: `dose` F32 `[64, S]` (column `s` holds slot `s`'s dose)
/// - `3`: `y` BF16 `[C, P]` (projected output, disjoint from all inputs)
pub(crate) const STEER_KERNEL: TableKernel = TableKernel {
    file: "steer_gaudi2.o",
    pin: pin("fcc119dfdcc79da790015d6ccfbad831bb468f5062ae912dbda835b04002608821df032736f51f3d964b200a32352381"),
    operands: &[Input(Bf16), Input(F32), Input(F32), Output(Bf16)],
    scalars: 0,
    validate: validate_steer,
};

/// Returns the [`g2cf_exec::tpc::KernelSpec`] for `steer_gaudi2.o` so Direct families using
/// [`g2cf_exec::tpc::KernelSpec`] directly share the exact same pin, operands and validator.
pub(crate) fn steer_kernel_spec() -> g2cf_exec::tpc::KernelSpec<'static> {
    g2cf_exec::tpc::KernelSpec {
        text_sha384: STEER_KERNEL.pin,
        operands: STEER_KERNEL.operands,
        scalar_words: STEER_KERNEL.scalars,
        validate: STEER_KERNEL.validate,
    }
}

const STEER_KERNELS: [TableKernel; 1] = [STEER_KERNEL];

/// Index space `{R, S}` cut into at most `CORES` (24) boxes, covering every `(row, slot)` once.
// TODO(rusty-bends-overhaul): every `(row, slot)` in `[0..rows_per_slot) x [0..slots)` is covered
// exactly once and the total box count is in `1..=24`.
pub(crate) fn steer_space(rows_per_slot: u32, slots: u32) -> Result<IndexSpace> {
    if rows_per_slot == 0 || slots == 0 {
        return Err("steering launch requires at least one row and one slot".into());
    }
    let s_boxes = slots.min(CORES);
    let s_box = slots.div_ceil(s_boxes);
    let s_actual = slots.div_ceil(s_box);
    let r_boxes = (CORES / s_actual).max(1).min(rows_per_slot);
    let r_box = rows_per_slot.div_ceil(r_boxes);
    Ok(split([rows_per_slot, slots], [r_box, s_box]))
}

// TODO(rusty-bends-overhaul): every operand is dense and cache-line aligned, output `y` overlaps
// no input, `C % 128 == 0`, `P == R * S`, and `space` covers `{R, S}` once on `<= 24` cores.
fn validate_steer(args: &[Tensor], scalars: &[u32], space: &IndexSpace) -> std::result::Result<(), PacketError> {
    if args.len() != 4 || !scalars.is_empty() || space.first_tpc != 0 || space.base != [0; 5] {
        return Err(PacketError::Job);
    }
    let c = args[0].size[0];
    let p = args[0].size[1];
    let slots = args[2].size[1];
    if c == 0 || !c.is_multiple_of(128) || p == 0 || slots == 0 || !p.is_multiple_of(slots) {
        return Err(PacketError::Job);
    }
    let rows_per_slot = p / slots;
    dense(&args[0], &[c, p], 2)?;
    dense(&args[1], &[c], 4)?;
    dense(&args[2], &[DOSE_ELEMS as u32, slots], 4)?;
    dense(&args[3], &[c, p], 2)?;
    let out = args[3].buffer;
    if args[..3].iter().any(|t| out.overlaps(t.buffer)) {
        return Err(PacketError::Job);
    }
    let want = steer_space(rows_per_slot, slots).map_err(|_| PacketError::Job)?;
    if *space != want {
        return Err(PacketError::Job);
    }
    Ok(())
}

/// Authenticated `steer_gaudi2.o` text loaded from the kernels directory.
pub(crate) struct SteerText {
    texts: TableTexts,
}

impl SteerText {
    pub(crate) fn load(kernels_dir: &Path) -> Result<Self> {
        Ok(Self { texts: TableTexts::load(&STEER_KERNELS, kernels_dir)? })
    }

    pub(crate) fn stage(&self, session: &mut DagSession) -> Result<SteerKernel<'_>> {
        Ok(SteerKernel { kernels: self.texts.stage(session)? })
    }
}

/// Staged `gaudium_steer` kernel ready to bind into any Direct DAG program.
pub(crate) struct SteerKernel<'k> {
    kernels: TableKernels<'k>,
}

impl SteerKernel<'_> {
    /// Emits `y = bf16(x - dose * (x . r) * r)` for `slots` groups of `rows_per_slot` rows
    /// (`P = rows_per_slot * slots`) of width `hid` (`hid % 128 == 0`).
    pub(crate) fn launch(
        &self,
        b: &DagBinder<'_>,
        [x, r, dose, y]: [Span; 4],
        hid: u32,
        rows_per_slot: u32,
        slots: u32,
    ) -> Result<Operation> {
        let p = rows_per_slot.checked_mul(slots).ok_or("steering row count overflow")?;
        let space = steer_space(rows_per_slot, slots)?;
        let launch = self.kernels.launch(
            b,
            0,
            &[
                (x, &[hid, p]),
                (r, &[hid]),
                (dose, &[DOSE_ELEMS as u32, slots]),
                (y, &[hid, p]),
            ],
            &[],
            space,
        )?;
        Ok(Operation::Tpc(launch))
    }
}

/// Validated load-time steering specification shared across Direct families.
#[derive(Clone, Debug)]
pub(crate) struct SteerPlan {
    pub(crate) steering: Arc<Steering>,
    /// Trigger layer index (`0..n_layers`).
    pub(crate) layer: usize,
    /// Model hidden width in elements (from the patch / checkpoint).
    #[allow(dead_code)]
    pub(crate) hidden: u64,
    /// Padded device hidden width in elements (`>= hidden`, multiple of 128).
    pub(crate) padded_hidden: u64,
    /// Number of lanes served (`>= 1`).
    pub(crate) lanes: u32,
    /// Maximum rows passed to `gaudium_steer` in one pass (for `steer_out` sizing).
    pub(crate) max_rows: u32,
    /// Stable 128-bit digest of the patch identity, trigger layer, and direction vector.
    pub(crate) digest: [u64; 2],
}

/// Exact HBM byte breakdown of a [`SteerPlan`], reported in [`MemReport`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SteerBytes {
    /// `steer_r` (`f32 {padded_hidden}`, `CatWeights`).
    pub(crate) direction: u64,
    /// `steer_dose` (`f32 {64, lanes}`, `CatScratch`).
    pub(crate) doses: u64,
    /// `steer_out` (`bf16 {padded_hidden, max_rows}`, `CatScratch`; 0 when the family allocates
    /// its own per-pass output buffers inside its layout).
    pub(crate) output: u64,
}

#[allow(dead_code)]
impl SteerBytes {
    pub(crate) fn total(self) -> u64 {
        self.direction + self.doses + self.output
    }

    pub(crate) fn scratch(self) -> u64 {
        self.doses + self.output
    }

    /// Records the steering allocations in `report` (`CatWeights` + `CatScratch`).
    pub(crate) fn add_to_report(self, report: &mut MemReport) {
        use crate::verified::HbmCat::{CatScratch, CatWeights};
        if self.direction > 0 {
            report.add(CatWeights, "steer direction", "unit steering vector (f32)", self.direction);
        }
        if self.scratch() > 0 {
            report.add(CatScratch, "steer workspace", "dose cells and projected residual", self.scratch());
        }
    }
}

/// HBM spans allocated for steering inside a Direct engine's arena.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SteerSpans {
    /// `f32 {padded_hidden}`, lane-ordered unit direction.
    pub(crate) r: Span,
    /// `f32 {64, lanes}`, one contiguous 256-byte cell per lane.
    pub(crate) doses: Span,
    /// Optional shared `bf16 {padded_hidden, max_rows}` projected residual buffer.
    #[allow(dead_code)]
    pub(crate) out: Option<Span>,
    /// Optional single-lane dose cell (`f32 {64, 1}`) used by a batched engine's shared 1-lane
    /// prompt-tile programs; [`SteerRuntime::prepare_prefill`] mirrors the active lane's dose here.
    pub(crate) prefill_dose: Option<Span>,
    pub(crate) lanes: u32,
}

#[allow(dead_code)]
impl SteerSpans {
    /// Allocates `r`, `doses`, and (if `include_out`) `out` from `arena`.
    // TODO(rusty-bends-overhaul): allocated spans are disjoint, cache-line aligned, and total
    // bytes equal `plan.bytes(include_out).total()`.
    pub(crate) fn alloc(arena: &mut Arena, plan: &SteerPlan, include_out: bool) -> Result<Self> {
        let b = plan.bytes(include_out);
        let r = arena.persistent(b.direction, CACHE_LINE)?;
        let doses = arena.persistent(b.doses, CACHE_LINE)?;
        let out = if include_out {
            Some(arena.persistent(b.output, CACHE_LINE)?)
        } else {
            None
        };
        Ok(Self { r, doses, out, prefill_dose: None, lanes: plan.lanes })
    }

    /// The 256-byte dose cell (`f32 {64, 1}`) of `lane`.
    pub(crate) fn lane_dose(&self, lane: usize) -> Result<Span> {
        if lane >= self.lanes as usize {
            return Err(format!("steering lane {lane} out of range ({})", self.lanes).into());
        }
        Ok(self.doses.subspan(lane as u64 * DOSE_CELL_BYTES, DOSE_CELL_BYTES)?)
    }

    /// The leading `rows` rows of the shared `out` buffer (`bf16 {padded_hidden, rows}`).
    pub(crate) fn out_rows(&self, padded_hidden: u64, rows: u32) -> Result<Span> {
        let out = self.out.ok_or("steering layout has no shared output buffer")?;
        let bytes = padded_hidden
            .checked_mul(2)
            .and_then(|n| n.checked_mul(u64::from(rows)))
            .ok_or("steering output size overflow")?;
        Ok(out.subspan(0, bytes)?)
    }
}

/// Computes a stable 128-bit digest of the patch identity, trigger layer, and direction vector.
pub(crate) fn patch_digest(st: &Steering) -> [u64; 2] {
    let p = &st.patch;
    let trigger = &p.layers[p.trigger];
    let mut h = Sha256::new();
    h.update(b"gaudium-direct-steer-v1:");
    h.update(p.name.as_bytes());
    h.update_u64(p.hidden);
    h.update_u64(trigger.layer);
    for &x in &trigger.dir.direction {
        h.update(&x.to_le_bytes());
    }
    let bytes = h.finalize();
    [
        u64::from_le_bytes(bytes[0..8].try_into().unwrap()),
        u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
    ]
}

/// Encodes `r` (`f32 {hidden}`, zero-padded to `padded_hidden`) into the lane order expected by
/// `kernels/tpc/steer_gaudi2.c`: inside each block of 128 channels, even `c` maps to `c / 2` and
/// odd `c` maps to `64 + c / 2`.
// TODO(rusty-bends-overhaul): every element of `r` is written once to a distinct f32 slot in
// `[0..padded_hidden)`, and any padding channels `[hidden..padded_hidden)` are exact `0.0f32`.
pub(crate) fn direction_bytes(r: &[f32], padded_hidden: u64) -> std::result::Result<Vec<u8>, String> {
    if padded_hidden == 0 || !padded_hidden.is_multiple_of(128) || (r.len() as u64) > padded_hidden {
        return Err(format!(
            "invalid steering direction length {} for padded hidden width {padded_hidden}",
            r.len()
        ));
    }
    let mut out = vec![0u8; (padded_hidden * 4) as usize];
    for (c, &x) in r.iter().enumerate() {
        let at = crate::engine::gemma4_packer::lane_order_row(c as u64) as usize * 4;
        out[at..at + 4].copy_from_slice(&x.to_le_bytes());
    }
    Ok(out)
}

/// Encodes one lane's scalar `dose` into a 256-byte (`f32 {64}`) cell.
pub(crate) fn dose_cell_bytes(dose: f32) -> [u8; DOSE_CELL_BYTES as usize] {
    let mut buf = [0u8; DOSE_CELL_BYTES as usize];
    let bits = dose.to_le_bytes();
    for chunk in buf.chunks_exact_mut(4) {
        chunk.copy_from_slice(&bits);
    }
    buf
}

/// What a request asks the Direct engine to do for activation steering on this run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum SteerStart {
    /// Fixed dose (off -> `0.0`, manual -> `clean_dose`, or resumed `Mode::Auto` run whose
    /// prompt-boundary verdict was already taken via [`steer::Request::begin_run`]).
    Fixed(f32),
    /// First run under `Mode::Auto`: evaluate the prompt-boundary verdict on `verdict_row`
    /// against `reading` (`None` = trigger layer's direction, `Some(i)` = `patch.prompt[i]`).
    /// Runs Phase 1 unsteered (`0.0`); if armed (`verdict.dose != 0.0`), restarts the request
    /// from row 0 at `verdict.dose` with `fixed_dose_mark`.
    Auto {
        reading: Option<usize>,
        verdict_row: usize,
    },
}

/// Result of evaluating one prompt-boundary BF16 residual row under `Mode::Auto`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AutoVerdict {
    pub(crate) armed: bool,
    /// Prompt reading index (`None` = trigger layer's own direction, `Some(i)` = `patch.prompt[i]`).
    pub(crate) reading: Option<usize>,
    pub(crate) dose: f32,
    pub(crate) raw_dot: i32,
    pub(crate) threshold: i32,
    /// Trigger layer's real `h . r` on the verdict row (always populated, even when `reading` is `Some`).
    pub(crate) trigger_dot: f32,
    /// Real `h . r` along `patch.prompt_dir(reading)` that decided `armed`.
    pub(crate) reading_dot: f32,
    /// Real `|h|` of the verdict row.
    pub(crate) norm: f32,
    /// Count of fixed-point saturations seen while scoring the verdict row.
    pub(crate) saturated: u32,
}

#[cfg(test)]
impl AutoVerdict {
    /// Synthetic verdict helper for host unit tests that exercise worker/lane transport.
    pub(crate) fn test(armed: bool, dose: f32) -> Self {
        Self {
            armed,
            reading: None,
            dose,
            raw_dot: if armed { 100 } else { -100 },
            threshold: 0,
            trigger_dot: if armed { 5.0 } else { -5.0 },
            reading_dot: if armed { 5.0 } else { -5.0 },
            norm: 20.0,
            saturated: 0,
        }
    }
}

/// Resolves a manual control's exact fixed-point dose (`0.0` when disabled).
// TODO(rusty-bends-overhaul): disabled control yields exact `0.0`, enabled manual control yields
// a finite value inside `[-DOSE_LIMIT, +DOSE_LIMIT]` on the fixed-point grid.
#[cfg(test)]
pub(crate) fn manual_dose(ctl: &Control) -> std::result::Result<f32, String> {
    if !ctl.enabled {
        return Ok(0.0);
    }
    match ctl.mode {
        Mode::Manual => Ok(steer::dose_real(steer::dose_fixed(ctl.alpha))),
        Mode::Auto => Err(
            "Direct steering currently supports manual mode only (\"mode\": \"manual\"); auto mode is not wired on Direct yet".into(),
        ),
    }
}

/// Starting steering plan returned by [`resolve_start`], carrying both the initial mode
/// (`Fixed` or `Auto`) and any prior prompt verdict from an earlier run of the same reply so
/// callers preserve that verdict across mid-reply live-control toggles (`Auto -> Off -> Auto`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ResolvedStart {
    pub(crate) start: SteerStart,
    pub(crate) prior_verdict: Option<bool>,
}

/// Resolves a request's starting steering plan (`Fixed` or `Auto`) from live control, optional
/// per-request [`steer::Request`], and `prompt`.
/// - Pinned asks (`req.ask.is_some()`) stay pinned across resumed runs (e.g. thinking-budget cut).
/// - Always calls `req.begin_run()` on Run 1 regardless of initial mode so a request that began
///   disabled or manual never evaluates `Mode::Auto` on an extended prompt after a restart
///   (matching `steer/mod.rs`), and preserves Run 1's armed verdict across Run 2+ live toggles.
// TODO(rusty-bends-overhaul): `req.begin_run()` is called on every run regardless of initial mode
// so at most Run 1 probes `Mode::Auto`; disabled control yields `Fixed(0.0)`; resumed runs carry
// `prior_verdict` from Run 1.
/// - Tells the request when it does not begin unsteered: it then goes on from no row that was only read
///   ahead for an unsteered one ([`Reuse::Asked`](crate::engine::qwen3::prefix_cache::Reuse::Asked)).
// TODO(rusty-bends-overhaul): a request whose start is anything but `Fixed(0.0)` is marked as steered
// before it is handed to a card.
pub(crate) fn resolve_start(
    st: &Steering,
    req: Option<&steer::Request>,
    prompt: &[i32],
) -> std::result::Result<ResolvedStart, String> {
    let start = resolve_plan(st, req, prompt)?;
    if let Some(r) = req.filter(|_| start.start != SteerStart::Fixed(0.0)) {
        r.set_steered();
    }
    Ok(start)
}

fn resolve_plan(st: &Steering, req: Option<&steer::Request>, prompt: &[i32]) -> std::result::Result<ResolvedStart, String> {
    let ctl = match req {
        Some(r) => r.resolve_control(st)?,
        None => st.control(),
    };
    let prior_verdict = req.and_then(|r| r.begin_run());
    if !ctl.enabled {
        return Ok(ResolvedStart { start: SteerStart::Fixed(0.0), prior_verdict });
    }
    match ctl.mode {
        Mode::Manual => Ok(ResolvedStart {
            start: SteerStart::Fixed(steer::dose_real(steer::dose_fixed(ctl.alpha))),
            prior_verdict,
        }),
        Mode::Auto => {
            if let Some(armed) = prior_verdict {
                return Ok(ResolvedStart {
                    start: SteerStart::Fixed(steer::verdict_dose(&st.patch.rule, armed)),
                    prior_verdict: Some(armed),
                });
            }
            let reading = st.patch.reading_of(prompt);
            let verdict_row = st.patch.verdict_row(reading, prompt.len() as u64) as usize;
            Ok(ResolvedStart {
                start: SteerStart::Auto { reading, verdict_row },
                prior_verdict: None,
            })
        }
    }
}

/// Resolves the live dose for an in-flight unpinned request when server control changes via
/// `POST /gaudium/patch`. When control is `Mode::Auto`, applies `verdict_dose(rule, armed)`
/// (defaulting to unarmed `0.0` if the request did not take a prompt verdict).
// TODO(rusty-bends-overhaul): disabled control always yields `0.0`; `Mode::Auto` without a prior
// armed verdict yields `0.0`.
pub(crate) fn resolve_live_dose(st: &Steering, armed: Option<bool>) -> f32 {
    let ctl = st.control();
    if !ctl.enabled {
        return 0.0;
    }
    match ctl.mode {
        Mode::Manual => steer::dose_real(steer::dose_fixed(ctl.alpha)),
        Mode::Auto => steer::verdict_dose(&st.patch.rule, armed.unwrap_or(false)),
    }
}

/// Evaluates the exact `Mode::Auto` prompt-boundary verdict on one unsteered BF16 residual row
/// (`bf16_row` of at least `patch.hidden * 2` bytes), using the exact same fixed-point arithmetic
/// (`nic::twin::steer_cells`, `reads_fixed` / `rule_fixed`, strict `dot > threshold`, and
/// `steer::verdict_dose`) as the NIC patcher twin.
// TODO(rusty-bends-overhaul): verdict matches `nic::twin::steer_cells` + `SteerLane` bit-for-bit;
// unarmed always produces exact `dose == 0.0`, and armed produces `verdict_dose(&patch.rule, true)`.
pub(crate) fn eval_prompt_verdict(
    patch: &steer::SteerPatch,
    reading: Option<usize>,
    bf16_row: &[u8],
) -> std::result::Result<AutoVerdict, String> {
    let hidden = patch.hidden as usize;
    let need = hidden * 2;
    if bf16_row.len() < need {
        return Err(format!(
            "auto steering residual row too short: {} bytes < {} needed for hidden={hidden}",
            bf16_row.len(),
            need
        ));
    }
    let dir = patch.prompt_dir(reading);
    let threshold = match reading {
        Some(i) if i < patch.prompt.len() => patch.reads_fixed()[i],
        Some(i) => {
            return Err(format!(
                "auto steering prompt reading index {i} out of range ({})",
                patch.prompt.len()
            ));
        }
        None => patch.rule_fixed().on,
    };
    let (cells, sat) = crate::nic::twin::steer_cells(
        &[vec![&bf16_row[..need]]],
        &dir.weights,
        hidden,
        patch.x_base as i32,
    );
    let cell = cells[0][0];
    let raw_dot = cell.dot;
    let armed = raw_dot > threshold;
    let dose = steer::verdict_dose(&patch.rule, armed);
    let reading_dot = patch.prompt_reading(reading, raw_dot);
    let norm = patch.norm(cell.norm);
    let (trigger_dot, saturated) = match reading {
        None => (reading_dot, sat),
        Some(_) => {
            let (tcells, tsat) = crate::nic::twin::steer_cells(
                &[vec![&bf16_row[..need]]],
                &patch.layers[patch.trigger].dir.weights,
                hidden,
                patch.x_base as i32,
            );
            (
                patch.reading(patch.trigger, tcells[0][0].dot),
                sat.saturating_add(tsat),
            )
        }
    };
    let verdict = AutoVerdict {
        armed,
        reading,
        dose,
        raw_dot,
        threshold,
        trigger_dot,
        reading_dot,
        norm,
        saturated,
    };
    crate::prompt_capture::steer_prompt(patch, reading, &bf16_row[..need], cell.norm, &verdict);
    Ok(verdict)
}

/// Exact fixed byte length of an encoded [`AutoVerdict`] body on the worker link.
pub(crate) const STEER_VERDICT_BODY_BYTES: usize = 37;

/// Encodes `verdict` into a fixed-size little-endian body with field validation.
// TODO(rusty-bends-overhaul): every finite `AutoVerdict` round-trips bit-for-bit through
// `encode_steer_verdict` / `decode_steer_verdict` in exactly `STEER_VERDICT_BODY_BYTES` bytes.
pub(crate) fn encode_steer_verdict(verdict: &AutoVerdict) -> std::io::Result<[u8; STEER_VERDICT_BODY_BYTES]> {
    if !verdict.dose.is_finite()
        || !verdict.trigger_dot.is_finite()
        || !verdict.reading_dot.is_finite()
        || !verdict.norm.is_finite()
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "non-finite float in AutoVerdict",
        ));
    }
    let reading_wire = match verdict.reading {
        None => u64::MAX,
        Some(i) => {
            let v = i as u64;
            if v == u64::MAX {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "prompt reading index collides with sentinel",
                ));
            }
            v
        }
    };
    let mut body = [0u8; STEER_VERDICT_BODY_BYTES];
    body[0] = u8::from(verdict.armed);
    body[1..9].copy_from_slice(&reading_wire.to_le_bytes());
    body[9..13].copy_from_slice(&verdict.dose.to_le_bytes());
    body[13..17].copy_from_slice(&verdict.raw_dot.to_le_bytes());
    body[17..21].copy_from_slice(&verdict.threshold.to_le_bytes());
    body[21..25].copy_from_slice(&verdict.trigger_dot.to_le_bytes());
    body[25..29].copy_from_slice(&verdict.reading_dot.to_le_bytes());
    body[29..33].copy_from_slice(&verdict.norm.to_le_bytes());
    body[33..37].copy_from_slice(&verdict.saturated.to_le_bytes());
    Ok(body)
}

/// Decodes an [`AutoVerdict`] from `body`, rejecting any wrong size, invalid flag, or non-finite float.
pub(crate) fn decode_steer_verdict(body: &[u8]) -> std::io::Result<AutoVerdict> {
    if body.len() != STEER_VERDICT_BODY_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "invalid steer verdict size {} (expected {STEER_VERDICT_BODY_BYTES})",
                body.len()
            ),
        ));
    }
    let armed = match body[0] {
        0 => false,
        1 => true,
        other => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("invalid steer verdict armed flag {other}"),
            ));
        }
    };
    let reading_wire = u64::from_le_bytes(body[1..9].try_into().unwrap());
    let reading = if reading_wire == u64::MAX {
        None
    } else {
        Some(usize::try_from(reading_wire).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("steer verdict reading index {reading_wire} out of range"),
            )
        })?)
    };
    let dose = f32::from_le_bytes(body[9..13].try_into().unwrap());
    let raw_dot = i32::from_le_bytes(body[13..17].try_into().unwrap());
    let threshold = i32::from_le_bytes(body[17..21].try_into().unwrap());
    let trigger_dot = f32::from_le_bytes(body[21..25].try_into().unwrap());
    let reading_dot = f32::from_le_bytes(body[25..29].try_into().unwrap());
    let norm = f32::from_le_bytes(body[29..33].try_into().unwrap());
    let saturated = u32::from_le_bytes(body[33..37].try_into().unwrap());
    if !dose.is_finite() || !trigger_dot.is_finite() || !reading_dot.is_finite() || !norm.is_finite() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "non-finite float in steer verdict payload",
        ));
    }
    Ok(AutoVerdict {
        armed,
        reading,
        dose,
        raw_dot,
        threshold,
        trigger_dot,
        reading_dot,
        norm,
        saturated,
    })
}

/// Writes a length-checked [`AutoVerdict`] payload to a Direct worker link.
pub(crate) fn write_steer_verdict(
    w: &mut impl std::io::Write,
    verdict: &AutoVerdict,
) -> std::io::Result<()> {
    let body = encode_steer_verdict(verdict)?;
    let len = u32::try_from(body.len()).map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, "steer verdict length overflow")
    })?;
    if len as usize != STEER_VERDICT_BODY_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("unexpected steer verdict write size {len}"),
        ));
    }
    w.write_all(&len.to_le_bytes())?;
    w.write_all(&body)
}

/// Reads a length-checked [`AutoVerdict`] payload from a Direct worker link.
pub(crate) fn read_steer_verdict(r: &mut impl std::io::Read) -> std::io::Result<AutoVerdict> {
    let mut len_buf = [0u8; 4];
    r.read_exact(&mut len_buf)?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len != STEER_VERDICT_BODY_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("invalid steer verdict wire length {len} (expected {STEER_VERDICT_BODY_BYTES})"),
        ));
    }
    let mut body = [0u8; STEER_VERDICT_BODY_BYTES];
    r.read_exact(&mut body)?;
    decode_steer_verdict(&body)
}

/// Wire encoding of `Mode::Auto` `(reading, verdict_row)` for `STEER_AUTO` frames.
pub(crate) fn write_steer_auto<C>(
    ctx: &mut C,
    reading: Option<usize>,
    verdict_row: usize,
    mut write_u64: impl FnMut(&mut C, u64) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let encoded_reading = reading.map_or(u64::MAX, |i| i as u64);
    write_u64(ctx, encoded_reading)?;
    write_u64(ctx, verdict_row as u64)
}

/// Wire decoding counterpart to [`write_steer_auto`].
pub(crate) fn read_steer_auto<C>(
    ctx: &mut C,
    mut read_u64: impl FnMut(&mut C) -> std::io::Result<u64>,
) -> std::io::Result<(Option<usize>, usize)> {
    let raw = read_u64(ctx)?;
    let reading = if raw == u64::MAX { None } else { Some(raw as usize) };
    let verdict_row = read_u64(ctx)? as usize;
    Ok((reading, verdict_row))
}

/// Resolves a request's effective manual dose using [`steer::Request::resolve_control`] so any
/// per-request `ask` (even partial) stays pinned across every resumed run of that reply.
#[cfg(test)]
pub(crate) fn effective_manual_dose_for(
    st: &Steering,
    req: Option<&steer::Request>,
) -> std::result::Result<f32, String> {
    let ctl = match req {
        Some(r) => r.resolve_control(st)?,
        None => st.control(),
    };
    manual_dose(&ctl)
}

/// Builds the `prompt: true` [`SteerFrame`] for a resolved `Mode::Auto` prompt-boundary verdict.
///
/// Matches the wire contract documented in `docs/steering.md` and emitted by `nic::steer`:
/// one row of length `patch.layers.len()`, with the trigger layer's `h . r` and `|h|` in
/// `patch.trigger` (unread non-trigger layers marked `None`, serialized as JSON `null`),
/// `applied = Some(verdict.dose)`, `mode = "auto"`, and `reading = Some((i, verdict.reading_dot))`
/// when a prompt-specific reading decided `armed`.
// TODO(rusty-bends-overhaul): every prompt-boundary steering frame on Direct has `prompt == true`,
// `step == 0`, `gen_from == 0`, `dot.len() == 1`, `dot[0].len() == patch.layers.len()`, and
// `applied == Some(verdict.dose)`.
pub(crate) fn prompt_steer_frame(
    patch: &steer::SteerPatch,
    verdict: &AutoVerdict,
    base: u64,
) -> crate::nic::insight::SteerFrame {
    let n_layers = patch.layers.len();
    let mut dot = vec![None; n_layers];
    let mut norm = vec![None; n_layers];
    if patch.trigger < n_layers {
        dot[patch.trigger] = Some(verdict.trigger_dot);
        norm[patch.trigger] = Some(verdict.norm);
    }
    let fired = u32::from(verdict.armed);
    crate::nic::insight::SteerFrame {
        step: 0,
        base,
        gen_from: 0,
        dot: vec![dot],
        norm: vec![norm],
        alpha_in: 0.0,
        alpha: vec![verdict.dose],
        armed: verdict.armed,
        fired,
        fired_all: fired,
        rows_all: 1,
        mode: "auto",
        saturated: verdict.saturated,
        core_us: 0.0,
        applied: Some(verdict.dose),
        prompt: true,
        reading: verdict.reading.map(|i| (i, verdict.reading_dot)),
    }
}

/// Persists `verdict.armed` onto `req` (for resumed runs) and—only when `tap` is `Some`—pushes
/// the prompt-boundary [`SteerFrame`] into that request's [`InsightTap`].
///
/// Requests without `gaudium_insight` (`tap.is_none()`) perform zero `SteerFrame` allocations.
pub(crate) fn record_prompt_verdict(
    st: &Steering,
    req: Option<&steer::Request>,
    tap: Option<&crate::nic::insight::InsightTap>,
    verdict: AutoVerdict,
) {
    if let Some(r) = req {
        r.set_verdict(verdict.armed);
    }
    if let Some(t) = tap {
        t.push(crate::nic::insight::Item::Steer(prompt_steer_frame(
            &st.patch,
            &verdict,
            t.base(),
        )));
    }
}

/// Records [`NO_READOUT_REASON`] on an untapped Direct load when a streamed request asked for
/// `gaudium_insight`, unless the request runs a `Mode::Auto` prompt-boundary probe or resumes a
/// reply that already recorded a `Mode::Auto` prompt verdict on Run 1 (so a resumed run never
/// appends a contradictory `unavailable` banner after the prompt frame).
pub(crate) fn note_untapped_insight(
    tap: Option<&crate::nic::insight::InsightTap>,
    resolved: Option<ResolvedStart>,
) {
    if let Some(t) = tap {
        let has_prompt_frame = resolved.is_some_and(|r| {
            matches!(r.start, SteerStart::Auto { .. }) || r.prior_verdict.is_some()
        });
        if !has_prompt_frame {
            t.no_readout(NO_READOUT_REASON);
        }
    }
}

/// Unavailable reason sent to `InsightTap::no_readout` when a streamed request asks for
/// `gaudium_insight=true` on a steered Direct engine loaded without NIC readouts.
pub(crate) const NO_READOUT_REASON: &str =
    "steering readouts are not collected on Direct engines without NIC taps (steering is still applied)";

/// Number of residual units a steering patch may target on `model`:
/// Inkling 2 targets applications of its looped trunk (`0..n_apps`), while all other families
/// target decoder layers (`0..n_layers`).
// TODO(rusty-bends-overhaul): returns `core::inkling2::schedule(model, ik).len()` for Inkling 2
// and `model.n_layers as usize` for all other families.
pub(crate) fn model_steer_units(model: &crate::model_spec::ModelSpec) -> usize {
    if model.family == crate::model_spec::ModelFamily::Inkling2 {
        if let Some(ik) = model.inkling2.as_ref() {
            return crate::core::inkling2::schedule(model, ik).len();
        }
    }
    model.n_layers as usize
}

/// Validates `source` against `model.hidden` and [`model_steer_units`] without requiring
/// `kernels_dir` on disk, returning a `SteerPlan` for planning/sizing (`lanes = 1`, `max_rows = 1`).
pub(crate) fn resolve_patch(
    source: Option<&SteerSource>,
    model: &crate::model_spec::ModelSpec,
) -> std::result::Result<Option<SteerPlan>, String> {
    let Some(src) = source else {
        return Ok(None);
    };
    let flag = crate::nic::options::STEER_FLAG;
    let hidden = crate::engine::insight::hidden_width(model);
    let padded_hidden = hidden.next_multiple_of(128);
    let n_layers = model_steer_units(model);
    let steering = steer::load(src)?;
    let p = &steering.patch;
    let layer = p.layers[p.trigger].layer as usize;
    if p.hidden != hidden || layer >= n_layers {
        return Err(format!(
            "{flag}: patch '{}' is for hidden={} at layer {layer}; this model has {n_layers} layers of hidden={hidden}",
            p.name, p.hidden
        ));
    }
    let digest = patch_digest(&steering);
    Ok(Some(SteerPlan {
        steering,
        layer,
        hidden,
        padded_hidden,
        lanes: 1,
        max_rows: 1,
        digest,
    }))
}

impl SteerPlan {
    /// Validates `source` (`cfg.steer_file`) against the model's dimensions and kernel directory
    /// BEFORE opening the card. Returns `Ok(None)` when steering is not configured.
    // TODO(rusty-bends-overhaul): an admitted plan has `padded_hidden % 128 == 0`,
    // `patch.hidden == hidden <= padded_hidden`, `layer < n_layers`, and `steer_gaudi2.o` present.
    pub(crate) fn validate(
        source: Option<&SteerSource>,
        hidden: u64,
        padded_hidden: u64,
        n_layers: usize,
        lanes: u32,
        max_rows: u32,
        kernels_dir: &Path,
        calibrating: bool,
    ) -> std::result::Result<Option<Self>, String> {
        let Some(src) = source else {
            return Ok(None);
        };
        let flag = crate::nic::options::STEER_FLAG;
        if calibrating {
            return Err(format!("{flag}: a calibration load takes no steering patch"));
        }
        if lanes == 0 || max_rows == 0 {
            return Err(format!("{flag}: invalid Direct steering geometry (lanes={lanes}, max_rows={max_rows})"));
        }
        if padded_hidden == 0 || !padded_hidden.is_multiple_of(128) || hidden > padded_hidden {
            return Err(format!(
                "{flag}: the steering kernel needs padded hidden width a multiple of 128; got hidden={hidden}, padded={padded_hidden}"
            ));
        }
        let steering = steer::load(src)?;
        let p = &steering.patch;
        let layer = p.layers[p.trigger].layer as usize;
        if p.hidden != hidden || layer >= n_layers {
            return Err(format!(
                "{flag}: patch '{}' is for hidden={} at layer {layer}; this model has {n_layers} layers of hidden={hidden}",
                p.name, p.hidden
            ));
        }
        let elf = kernels_dir.join(STEER_KERNEL.file);
        if !elf.is_file() {
            return Err(format!(
                "{flag}: steering kernel {} is missing from {}",
                STEER_KERNEL.file,
                kernels_dir.display()
            ));
        }
        let digest = patch_digest(&steering);
        Ok(Some(Self {
            steering,
            layer,
            hidden,
            padded_hidden,
            lanes,
            max_rows,
            digest,
        }))
    }

    /// Exact HBM bytes required for steering (`include_out`: whether `SteerSpans` allocates the
    /// shared `steer_out` buffer itself rather than the family allocating it per pass).
    // TODO(rusty-bends-overhaul): every component is cache-line aligned and non-overflowing.
    pub(crate) fn bytes(&self, include_out: bool) -> SteerBytes {
        let direction = (self.padded_hidden * 4).next_multiple_of(CACHE_LINE);
        let doses = (DOSE_CELL_BYTES * u64::from(self.lanes)).next_multiple_of(CACHE_LINE);
        let output = if include_out {
            (self.padded_hidden * 2 * u64::from(self.max_rows)).next_multiple_of(CACHE_LINE)
        } else {
            0
        };
        SteerBytes { direction, doses, output }
    }

    /// Encoded lane-ordered `steer_r` direction bytes ready for H2D upload.
    pub(crate) fn direction_bytes(&self) -> std::result::Result<Vec<u8>, String> {
        let dir = &self.steering.patch.layers[self.steering.patch.trigger].dir.direction;
        direction_bytes(dir, self.padded_hidden)
    }
}

/// Prefix-cache mark tag for a fixed non-zero manual steering dose.
const FIXED_TAG: u64 = 0x5354_4545_525F_4658; // "STEER_FX"
/// Prefix-cache mark tag for a tainted/auto request that must never share with any other request.
#[allow(dead_code)]
const UNIQUE_TAG: u64 = 0x5354_4545_525F_5551; // "STEER_UQ"

#[allow(dead_code)]
static UNIQUE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Returns a fresh unique per-request synthetic `ImageId` at `start: 0`.
#[allow(dead_code)]
pub(crate) fn unique_mark() -> ImageId {
    let seq = UNIQUE_SEQ.fetch_add(1, Ordering::Relaxed);
    ImageId { start: 0, len: 0, rows: 0, cols: 0, pixels: [UNIQUE_TAG, seq] }
}

/// Whether a request follows live `POST /gaudium/patch` control updates while in flight.
/// A request that names its own `gaudium_steer` keeps that setting until it ends; live control
/// changes affect only requests that did not supply an override.
// TODO(rusty-bends-overhaul): `ask.is_some()` never follows live `POST /gaudium/patch` updates.
pub(crate) fn follows_live_control(ask: Option<&crate::steer::Ask>) -> bool {
    ask.is_none()
}

/// Whether a prompt's cached state may be stored in card/host/disk prefix caches.
/// Any prompt whose rows were read under more than one dose (`steer_dirty == true`) must never
/// be stored or resumed under its starting dose mark.
// TODO(rusty-bends-overhaul): a prompt whose dose changed mid-read (`steer_dirty == true`) stores
// zero prefix rows on tile completion, cancellation, or normal finish.
pub(crate) fn prompt_may_store(steer_dirty: bool) -> bool {
    !steer_dirty
}

/// Single-read snapshot of a request's starting steering dose paired with its prefix-cache mark.
/// Both the prompt's computation (`steer_begin`) and its cache label (`steer_mark`) must come from
/// this one atomic read so a concurrent `STEER_DOSE` frame cannot split them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct InitialDose {
    pub(crate) dose: f32,
    pub(crate) mark: Option<ImageId>,
}

impl InitialDose {
    // TODO(rusty-bends-overhaul): `dose` and `mark` are derived from the same single atomic read.
    pub(crate) fn snapshot(
        cell: &std::sync::atomic::AtomicU32,
        plan: Option<&SteerPlan>,
    ) -> Self {
        let dose = f32::from_bits(cell.load(Ordering::Relaxed));
        let mark = plan.and_then(|p| fixed_dose_mark(p, dose));
        Self { dose, mark }
    }
}

/// Returns the synthetic `ImageId` mark (at `start: 0`, after any RoPE mark and before images)
/// that isolates prefix reuse for a fixed manual steering dose:
/// - `dose == 0.0` (exact zero on the fixed-point grid): `None` (full normal reuse across card,
///   host RAM and disk).
/// - `dose != 0.0`: deterministic digest of `(patch_digest, layer, dose_fixed, Mode::Manual)`
///   so identical fixed doses reuse on card & host RAM, while unsteered or differently dosed
///   requests share 0 rows and disk `--prompt-store` skips steered prompts.
// TODO(rusty-bends-overhaul): `dose == 0.0` produces `None` (normal reuse), and any two distinct
// non-zero fixed doses or patches produce distinct marks at `start: 0`.
pub(crate) fn fixed_dose_mark(plan: &SteerPlan, dose: f32) -> Option<ImageId> {
    let fixed = steer::dose_fixed(f64::from(dose));
    if fixed == 0 {
        return None;
    }
    let mut h = Sha256::new();
    h.update_u64(FIXED_TAG);
    h.update_u64(plan.digest[0]);
    h.update_u64(plan.digest[1]);
    h.update_u64(plan.layer as u64);
    h.update_u64(fixed as i64 as u64);
    h.update(&[1u8]); // Mode::Manual
    let b = h.finalize();
    let p0 = u64::from_le_bytes(b[0..8].try_into().unwrap());
    let p1 = u64::from_le_bytes(b[8..16].try_into().unwrap());
    Some(ImageId { start: 0, len: 0, rows: 0, cols: 0, pixels: [p0, p1] })
}

/// Uploads the lane-ordered direction vector `r` and zeros every lane's dose cell (`0.0`).
pub(crate) fn upload_initial(
    session: &mut DagSession,
    buffer: ResidentBuffer,
    plan: &SteerPlan,
    spans: &SteerSpans,
) -> Result<()> {
    let base = buffer.span().address();
    let r_bytes = plan.direction_bytes()?;
    let r_off = spans.r.address().checked_sub(base).ok_or("steer_r outside resident buffer")?;
    session.upload_range(buffer, r_off, &r_bytes)?;
    let zeros = vec![0u8; spans.doses.bytes() as usize];
    let d_off = spans.doses.address().checked_sub(base).ok_or("steer_dose outside resident buffer")?;
    session.upload_range(buffer, d_off, &zeros)?;
    if let Some(pf) = spans.prefill_dose {
        let pf_off = pf.address().checked_sub(base).ok_or("steer prefill_dose outside resident buffer")?;
        session.upload_range(buffer, pf_off, &[0u8; DOSE_CELL_BYTES as usize])?;
    }
    Ok(())
}

/// Live per-lane steering runtime held inside a Direct worker process.
pub(crate) struct SteerRuntime {
    pub(crate) plan: SteerPlan,
    pub(crate) spans: SteerSpans,
    buffer: ResidentBuffer,
    /// Dose currently written in each lane's HBM dose cell (`f32::NAN` after a failed upload).
    written: Vec<f32>,
    /// Dose currently mirrored into `spans.prefill_dose` (`None` if absent or after a failed upload).
    prefill_written: Option<f32>,
    /// Whether the active request on each lane experienced a mid-request dose change.
    dirty: Vec<bool>,
    /// Cached `GAUDIUM_STEER_VERIFY` flag (read once at runtime construction).
    verify: bool,
}

/// Updates a cached HBM dose slot around an upload closure.
/// Invalidates the slot (`f32::NAN`) BEFORE calling `upload` so a failed upload never leaves a
/// stale cached dose that could cause a future write for the old dose to be skipped.
// TODO(rusty-bends-overhaul): a failed dose upload invalidates the cached cell (`NaN`), so no
// subsequent request can skip writing its dose due to a stale cache.
fn update_cached_dose(
    slot: &mut f32,
    dose: f32,
    upload: impl FnOnce() -> std::result::Result<(), String>,
) -> std::result::Result<(), String> {
    if slot.to_bits() == dose.to_bits() {
        return Ok(());
    }
    *slot = f32::NAN;
    upload()?;
    *slot = dose;
    Ok(())
}

impl SteerRuntime {
    pub(crate) fn new(
        session: &mut DagSession,
        buffer: ResidentBuffer,
        plan: SteerPlan,
        spans: SteerSpans,
    ) -> Result<Self> {
        upload_initial(session, buffer, &plan, &spans)?;
        let lanes = plan.lanes as usize;
        Ok(Self {
            plan,
            spans,
            buffer,
            written: vec![0.0; lanes],
            prefill_written: spans.prefill_dose.map(|_| 0.0),
            dirty: vec![false; lanes],
            verify: verify_enabled(),
        })
    }

    /// Cached `GAUDIUM_STEER_VERIFY` flag (never queries env/OnceLock on the decode hot path).
    pub(crate) fn verify_enabled(&self) -> bool {
        self.verify
    }

    /// Begins a request on `lane` with `dose` (already validated via [`manual_dose`]).
    /// Returns the optional prefix-cache mark to prepend (after any RoPE mark, before images).
    /// Caller guarantees no launch reading `lane`'s dose cell is currently in flight.
    pub(crate) fn begin_request(
        &mut self,
        session: &mut DagSession,
        lane: usize,
        dose: f32,
        _has_media: bool,
    ) -> std::result::Result<Option<ImageId>, String> {
        let fixed = steer::dose_fixed(f64::from(dose));
        let clean_dose = steer::dose_real(fixed);
        self.write_dose(session, lane, clean_dose)?;
        self.dirty[lane] = false;
        Ok(fixed_dose_mark(&self.plan, clean_dose))
    }

    /// Updates `lane`'s dose cell mid-request (between drained launches).
    /// Returns `true` if the dose actually changed (in which case the caller MUST taint/drop the
    /// lane's held prefix state so rows written under mixed doses are never reused).
    // TODO(rusty-bends-overhaul): a non-zero dose change sets `dirty[lane]` and returns `true`,
    // and writes only `lane`'s own 256-byte cell.
    pub(crate) fn update_dose(
        &mut self,
        session: &mut DagSession,
        lane: usize,
        next_dose: f32,
    ) -> std::result::Result<bool, String> {
        let clean = steer::dose_real(steer::dose_fixed(f64::from(next_dose)));
        if self.written[lane].to_bits() == clean.to_bits() {
            return Ok(false);
        }
        self.write_dose(session, lane, clean)?;
        self.dirty[lane] = true;
        Ok(true)
    }

    /// Whether `lane`'s current request had its dose changed mid-request.
    pub(crate) fn is_dirty(&self, lane: usize) -> bool {
        self.dirty.get(lane).copied().unwrap_or(false)
    }

    /// Current dose written in `lane`'s HBM cell.
    pub(crate) fn current_dose(&self, lane: usize) -> f32 {
        self.written.get(lane).copied().unwrap_or(0.0)
    }

    /// Mirrors `lane`'s active dose into the shared 1-lane `prefill_dose` cell before a prompt
    /// tile runs for `lane` (no-op when `prefill_dose` is absent or already holds that dose).
    // TODO(rusty-bends-overhaul): `prefill_dose` holds `written[lane]` before any tile for `lane`
    // launches, and never touches any lane's own batched decode dose cell.
    pub(crate) fn prepare_prefill(
        &mut self,
        session: &mut DagSession,
        lane: usize,
    ) -> std::result::Result<(), String> {
        let Some(pf) = self.spans.prefill_dose else {
            return Ok(());
        };
        if lane >= self.written.len() {
            return Err(format!("steering lane {lane} out of range ({})", self.written.len()));
        }
        let dose = self.written[lane];
        if self.prefill_written.is_some_and(|w| w.to_bits() == dose.to_bits()) {
            return Ok(());
        }
        let off = pf
            .address()
            .checked_sub(self.buffer.span().address())
            .ok_or("steer prefill_dose outside resident buffer")?;
        let bytes = dose_cell_bytes(dose);
        self.prefill_written = None;
        session
            .upload_range(self.buffer, off, &bytes)
            .map_err(|e| format!("write steering prefill dose for lane {lane}: {e}"))?;
        self.prefill_written = Some(dose);
        Ok(())
    }

    /// Resets `lane`'s dose cell to `0.0` and clears its dirty flag when the lane finishes,
    /// cancels, or is cleared, so idle/parked lanes never retain a stale non-zero dose.
    // TODO(rusty-bends-overhaul): a retired lane holds exact `0.0` in its dose cell and `dirty == false`.
    pub(crate) fn retire_lane(
        &mut self,
        session: &mut DagSession,
        lane: usize,
    ) -> std::result::Result<(), String> {
        if lane >= self.written.len() {
            return Ok(());
        }
        self.dirty[lane] = false;
        self.write_dose(session, lane, 0.0)
    }

    /// Evaluates the `Mode::Auto` prompt-boundary verdict for `lane` on one unsteered BF16 residual
    /// row (`bf16_row`). If armed with a non-zero dose, writes `verdict.dose` to `lane`'s HBM dose
    /// cell and returns `(verdict, fixed_dose_mark)`. Otherwise leaves `lane` at `0.0` with `None`.
    pub(crate) fn eval_auto_verdict(
        &mut self,
        session: &mut DagSession,
        lane: usize,
        reading: Option<usize>,
        bf16_row: &[u8],
    ) -> std::result::Result<(AutoVerdict, Option<ImageId>), String> {
        let verdict = eval_prompt_verdict(&self.plan.steering.patch, reading, bf16_row)?;
        if verdict.armed && verdict.dose != 0.0 {
            let mark = self.begin_request(session, lane, verdict.dose, false)?;
            Ok((verdict, mark))
        } else {
            Ok((verdict, None))
        }
    }

    /// Writes `dose` to `lane`'s HBM dose cell if it differs from the currently written value.
    fn write_dose(&mut self, session: &mut DagSession, lane: usize, dose: f32) -> std::result::Result<(), String> {
        if lane >= self.written.len() {
            return Err(format!("steering lane {lane} out of range ({})", self.written.len()));
        }
        let cell = self.spans.lane_dose(lane).map_err(|e| e.to_string())?;
        let off = cell
            .address()
            .checked_sub(self.buffer.span().address())
            .ok_or("steer_dose outside resident buffer")?;
        let bytes = dose_cell_bytes(dose);
        let buffer = self.buffer;
        update_cached_dose(&mut self.written[lane], dose, || {
            session
                .upload_range(buffer, off, &bytes)
                .map_err(|e| format!("write steering dose for lane {lane}: {e}"))
        })
    }
}

/// Shared host-side per-lane steering state for multi-lane Direct engines.
/// Held as `Option<LaneSteerState>` so `--steer` off incurs zero allocations, zero per-admission
/// writes, and zero per-step diagnostic checks across every Direct family.
pub(crate) struct LaneSteerState {
    next: Vec<Option<SteerStart>>,
    active: Vec<f32>,
    mark: Vec<Option<ImageId>>,
    /// Active Phase-1 `Mode::Auto` probe `(reading, verdict_row)` for each lane (`None` once the
    /// verdict has been evaluated or for fixed-dose requests).
    auto_probe: Vec<Option<(Option<usize>, usize)>>,
    fault: Option<String>,
    verify: bool,
    verified_steps: u64,
}

impl LaneSteerState {
    pub(crate) fn new(lanes: usize) -> Self {
        Self {
            next: vec![None; lanes],
            active: vec![0.0; lanes],
            mark: vec![None; lanes],
            auto_probe: vec![None; lanes],
            fault: None,
            verify: verify_enabled(),
            verified_steps: 0,
        }
    }

    pub(crate) fn check_lane(&self, lane: usize) -> std::result::Result<(), String> {
        if lane >= self.active.len() {
            return Err(format!("steering lane {lane} out of range ({})", self.active.len()));
        }
        Ok(())
    }

    /// Returns any deferred steering device fault (prefixed with `family` when non-empty).
    pub(crate) fn check_fault(&self, family: &str) -> std::result::Result<(), String> {
        if let Some(err) = &self.fault {
            if family.is_empty() {
                return Err(err.clone());
            }
            return Err(format!("{family} steering device fault: {err}"));
        }
        Ok(())
    }

    /// Records the first deferred steering device fault so subsequent operations fail closed.
    pub(crate) fn record_fault(&mut self, err: String) {
        self.fault.get_or_insert(err);
    }

    pub(crate) fn set_next(&mut self, lane: usize, dose: f32) -> std::result::Result<(), String> {
        self.set_next_start(lane, SteerStart::Fixed(dose))
    }

    pub(crate) fn set_next_start(
        &mut self,
        lane: usize,
        start: SteerStart,
    ) -> std::result::Result<(), String> {
        self.check_lane(lane)?;
        self.next[lane] = Some(start);
        Ok(())
    }

    /// Clears a lane's queued next start, probe, and mark when admission is refused before device work.
    pub(crate) fn clear_pending(&mut self, lane: usize) {
        if let Some(slot) = self.next.get_mut(lane) {
            *slot = None;
        }
        if let Some(slot) = self.mark.get_mut(lane) {
            *slot = None;
        }
        if let Some(slot) = self.auto_probe.get_mut(lane) {
            *slot = None;
        }
    }

    /// Consumes the queued next start for `lane` (defaulting to `SteerStart::Fixed(0.0)`).
    pub(crate) fn take_next_start(&mut self, lane: usize) -> SteerStart {
        self.next
            .get_mut(lane)
            .and_then(Option::take)
            .unwrap_or(SteerStart::Fixed(0.0))
    }

    /// Consumes the queued next dose for `lane` (defaulting to `0.0`).
    #[cfg(test)]
    pub(crate) fn take_next(&mut self, lane: usize) -> f32 {
        match self.take_next_start(lane) {
            SteerStart::Fixed(d) => d,
            SteerStart::Auto { .. } => 0.0,
        }
    }

    /// Records the started dose and prefix-cache mark for `lane` (clearing any prior auto probe).
    pub(crate) fn set_started(&mut self, lane: usize, dose: f32, mark: Option<ImageId>) {
        if let Some(slot) = self.active.get_mut(lane) {
            *slot = dose;
        }
        if let Some(slot) = self.mark.get_mut(lane) {
            *slot = mark;
        }
        if let Some(slot) = self.auto_probe.get_mut(lane) {
            *slot = None;
        }
    }

    /// Records an active Phase-1 `Mode::Auto` probe on `lane` (running unsteered at `0.0`).
    pub(crate) fn set_auto_probe(&mut self, lane: usize, reading: Option<usize>, verdict_row: usize) {
        if let Some(slot) = self.active.get_mut(lane) {
            *slot = 0.0;
        }
        if let Some(slot) = self.mark.get_mut(lane) {
            *slot = None;
        }
        if let Some(slot) = self.auto_probe.get_mut(lane) {
            *slot = Some((reading, verdict_row));
        }
    }

    pub(crate) fn auto_probe_row(&self, lane: usize) -> Option<usize> {
        self.auto_probe.get(lane).and_then(|p| p.map(|(_, row)| row))
    }

    pub(crate) fn take_auto_probe(&mut self, lane: usize) -> Option<(Option<usize>, usize)> {
        self.auto_probe.get_mut(lane).and_then(Option::take)
    }

    /// Records a mid-request live dose change on `lane`, dropping any pending auto probe and its
    /// prefix-cache mark. Returns `true` if `clean_dose` differed from the lane's previously active dose.
    pub(crate) fn note_live_dose(&mut self, lane: usize, clean_dose: f32) -> bool {
        if let Some(p) = self.auto_probe.get_mut(lane) {
            *p = None;
        }
        let Some(slot) = self.active.get_mut(lane) else {
            return false;
        };
        if slot.to_bits() == clean_dose.to_bits() {
            return false;
        }
        *slot = clean_dose;
        if let Some(m) = self.mark.get_mut(lane) {
            *m = None;
        }
        true
    }

    pub(crate) fn active_dose(&self, lane: usize) -> f32 {
        self.active.get(lane).copied().unwrap_or(0.0)
    }

    pub(crate) fn active_doses(&self) -> &[f32] {
        &self.active
    }

    pub(crate) fn mark(&self, lane: usize) -> Option<ImageId> {
        self.mark.get(lane).and_then(|m| *m)
    }

    pub(crate) fn should_verify(&self) -> bool {
        self.verify
    }

    pub(crate) fn bump_verified(&mut self) {
        self.verified_steps += 1;
    }

    pub(crate) fn verified_steps(&self) -> u64 {
        self.verified_steps
    }

    /// Clears `lane`'s host state and invokes `reset_lane` to zero its device cell, recording any
    /// device error so the session fails before admitting another request.
    // TODO(rusty-bends-overhaul): a failed steering dose reset on retirement poisons the session
    // before another admission can proceed.
    pub(crate) fn retire_lane(
        &mut self,
        lane: usize,
        reset_lane: impl FnOnce() -> std::result::Result<(), String>,
    ) {
        self.clear_pending(lane);
        if let Some(slot) = self.active.get_mut(lane) {
            *slot = 0.0;
        }
        if let Err(e) = reset_lane() {
            self.fault.get_or_insert(e);
        }
    }

    /// Clears every lane's host state and resets each lane's device cell, stopping on the FIRST
    /// device error so subsequent lanes never submit H2D work after a device fault.
    // TODO(rusty-bends-overhaul): on session clear, stop issuing dose-reset uploads on the first
    // device error so subsequent lanes never submit H2D work after a device fault.
    pub(crate) fn reset_all(
        &mut self,
        mut reset_lane: impl FnMut(usize) -> std::result::Result<(), String>,
    ) {
        self.next.fill(None);
        self.mark.fill(None);
        self.active.fill(0.0);
        self.auto_probe.fill(None);
        for lane in 0..self.active.len() {
            if let Err(e) = reset_lane(lane) {
                self.fault.get_or_insert(e);
                break;
            }
        }
    }
}

/// Wire encoding of an optional [`SteerSource`] for the worker init handshake.
/// Empty path encodes `None` (no steering loaded).
pub(crate) fn write_worker_source<C>(
    ctx: &mut C,
    src: Option<&SteerSource>,
    mut write_text: impl FnMut(&mut C, &str) -> std::io::Result<()>,
) -> std::io::Result<()> {
    match src {
        None => {
            write_text(ctx, "")?;
            write_text(ctx, "")
        }
        Some(s) => {
            write_text(ctx, &s.path.to_string_lossy())?;
            write_text(ctx, s.model.as_deref().unwrap_or(""))
        }
    }
}

/// Wire decoding counterpart to [`write_worker_source`].
pub(crate) fn read_worker_source<C>(
    ctx: &mut C,
    mut read_text: impl FnMut(&mut C) -> std::io::Result<String>,
) -> std::io::Result<Option<SteerSource>> {
    let path = read_text(ctx)?;
    let model = read_text(ctx)?;
    if path.is_empty() {
        return Ok(None);
    }
    Ok(Some(SteerSource {
        path: path.into(),
        model: (!model.is_empty()).then_some(model),
    }))
}

/// Wire encoding of the worker's loaded steering patch digest during the `READY` handshake.
pub(crate) fn write_worker_digest<C>(
    ctx: &mut C,
    digest: Option<[u64; 2]>,
    mut write_tag: impl FnMut(&mut C, u8) -> std::io::Result<()>,
    mut write_u64: impl FnMut(&mut C, u64) -> std::io::Result<()>,
) -> std::io::Result<()> {
    match digest {
        None => write_tag(ctx, 0),
        Some([a, b]) => {
            write_tag(ctx, 1)?;
            write_u64(ctx, a)?;
            write_u64(ctx, b)
        }
    }
}

/// Wire decoding counterpart to [`write_worker_digest`].
pub(crate) fn read_worker_digest<C>(
    ctx: &mut C,
    mut read_tag: impl FnMut(&mut C) -> std::io::Result<u8>,
    mut read_u64: impl FnMut(&mut C) -> std::io::Result<u64>,
) -> std::io::Result<Option<[u64; 2]>> {
    match read_tag(ctx)? {
        0 => Ok(None),
        1 => Ok(Some([read_u64(ctx)?, read_u64(ctx)?])),
        other => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("invalid worker steer digest tag {other}"),
        )),
    }
}

/// Checks that the worker loaded the exact same steering patch content as the parent process.
// TODO(rusty-bends-overhaul): a worker with a different patch digest than its parent is never
// accepted into serving, even when the HBM ledger matches.
pub(crate) fn verify_worker_digest(
    parent: Option<&Steering>,
    worker: Option<[u64; 2]>,
) -> std::result::Result<(), String> {
    let expected = parent.map(patch_digest);
    if worker != expected {
        return Err(
            "Direct worker loaded a different steering patch than the server (patch file changed on disk; restart the server to load the new patch)".into(),
        );
    }
    Ok(())
}

/// Environment variable enabling host-side bit-exact verification of each steered step.
pub(crate) const VERIFY_ENV: &str = "GAUDIUM_STEER_VERIFY";

/// Whether `GAUDIUM_STEER_VERIFY=1` is set to read back and verify each steered step on host.
pub(crate) fn verify_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var(VERIFY_ENV).is_ok_and(|v| v.trim() == "1"))
}

/// Bit-exact host BF16 check of `y[r] = bf16(x[r] - doses[r] * (x[r] . dir) * dir)` for every
/// row in a drained decode/verify launch (`GAUDIUM_STEER_VERIFY=1`).
pub(crate) fn verify_rows_exact(
    label: &str,
    raw_bytes: &[u8],
    out_bytes: &[u8],
    hidden: usize,
    dir: &[f32],
    doses: &[f32],
) -> std::result::Result<(), String> {
    let row_bytes = hidden * 2;
    let rows = doses.len();
    if raw_bytes.len() != rows * row_bytes || out_bytes.len() != rows * row_bytes {
        return Err(format!(
            "{label}: GAUDIUM_STEER_VERIFY size mismatch (raw={}, out={}, expected={})",
            raw_bytes.len(),
            out_bytes.len(),
            rows * row_bytes
        ));
    }
    let mut r_pad = vec![0.0f32; hidden];
    r_pad[..dir.len()].copy_from_slice(dir);
    for (row, &dose) in doses.iter().enumerate() {
        let base = row * row_bytes;
        let x: Vec<u16> = raw_bytes[base..base + row_bytes]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let got: Vec<u16> = out_bytes[base..base + row_bytes]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let expected = reference_bf16_row(&x, &r_pad, dose);
        for (ch, (&g, &w)) in got.iter().zip(&expected).enumerate() {
            if g != w && !(g & 0x7fff == 0 && w & 0x7fff == 0) {
                return Err(format!(
                    "{label}: GAUDIUM_STEER_VERIFY mismatch at row={row} ch={ch} dose={dose}: got=0x{g:04x} expected=0x{w:04x}"
                ));
            }
        }
    }
    Ok(())
}

/// Host arithmetic reference matching `kernels/tpc/steer_gaudi2.c` bit-for-bit (even/odd block
/// accumulation in f32, one bf16 rounding back).
pub(crate) fn reference_bf16_row(x: &[u16], r: &[f32], dose: f32) -> Vec<u16> {
    use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
    assert_eq!(x.len(), r.len());
    assert!(x.len().is_multiple_of(128));
    let mut a1 = [0.0f32; 64];
    let mut a2 = [0.0f32; 64];
    for blk in (0..x.len()).step_by(128) {
        for j in 0..64 {
            let x_even = bf16_to_f32(x[blk + 2 * j]);
            let x_odd = bf16_to_f32(x[blk + 2 * j + 1]);
            a1[j] += x_even * r[blk + 2 * j];
            a2[j] += x_odd * r[blk + 2 * j + 1];
        }
    }
    // Same pairwise tree reduction order as REDUCE64 in steer_gaudi2.c.
    let mut s = [0.0f32; 64];
    for j in 0..64 {
        s[j] = a1[j] + a2[j];
    }
    // Dual-group reductions (stride 16, then 32 across the 4 groups of 16 lanes).
    let mut t = [0.0f32; 64];
    for j in 0..64 {
        t[j] = s[j] + s[(j + 16) % 64];
    }
    for j in 0..64 {
        s[j] = t[j] + t[(j + 32) % 64];
    }
    // Intra-group xor butterfly (8, 4, 2, 1).
    for step in [8usize, 4, 2, 1] {
        for j in 0..64 {
            t[j] = s[j] + s[j ^ step];
        }
        s = t;
    }
    let mut out = vec![0u16; x.len()];
    for i in 0..x.len() {
        // Each block of 128 channels maps even channel 2*j and odd channel 2*j+1 to TPC lane j;
        // dual-group reduction order differs slightly between {DG0,DG2} and {DG1,DG3}, so use lane j's sum.
        let lane = (i % 128) / 2;
        let g = s[lane] * dose;
        out[i] = f32_to_bf16_rne(bf16_to_f32(x[i]) - g * r[i]);
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::engine::qwen3::prefix_cache::PrefixCache;
    use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
    use crate::steer::{Direction, Layer, RuleSpec, SteerPatch};

    pub(crate) fn dummy_plan(hidden: u64, padded: u64, layer: usize, lanes: u32, max_rows: u32) -> SteerPlan {
        let mut dir = vec![0.0f32; hidden as usize];
        dir[0] = 1.0;
        let (weights, w_unit, quant_cos) = steer::quantise(&dir);
        let d = Direction {
            direction: dir,
            weights,
            w_unit,
            quant_cos,
            threshold: 0.5,
            mean_base: 0.0,
            std_base: 1.0,
            mean_target: 1.0,
        };
        let patch = SteerPatch {
            name: "test-steer".into(),
            title: "Test".into(),
            what: "unit test".into(),
            base_label: "base".into(),
            target_label: "target".into(),
            model: "test".into(),
            hidden,
            x_base: 127,
            layers: vec![Layer { layer: layer as u64, dir: d }],
            trigger: 0,
            prompt: vec![],
            rule: RuleSpec { alpha: 1.0, release: 0.2, ramp: 0.0, hold: None },
            alpha_min: -2.0,
            alpha_max: 2.0,
        };
        let steering = Arc::new(Steering::new(patch));
        let digest = patch_digest(&steering);
        SteerPlan { steering, layer, hidden, padded_hidden: padded, lanes, max_rows, digest }
    }

    #[test]
    fn steer_contract_validates_shapes_alignment_and_disjoint_output() {
        let arena = Arena::hbm(0x1001_6000_8000_0000, 16 << 20).unwrap().backing();
        let c = 256u32;
        let r_rows = 4u32;
        let slots = 2u32;
        let p = r_rows * slots;
        let x = arena.subspan(0, u64::from(c) * u64::from(p) * 2).unwrap();
        let r = arena.subspan(8192, u64::from(c) * 4).unwrap();
        let dose = arena.subspan(16384, DOSE_CELL_BYTES * u64::from(slots)).unwrap();
        let y = arena.subspan(24576, u64::from(c) * u64::from(p) * 2).unwrap();
        let tensors = vec![
            Tensor::dense(x, &[c, p]).unwrap(),
            Tensor::dense(r, &[c]).unwrap(),
            Tensor::dense(dose, &[64, slots]).unwrap(),
            Tensor::dense(y, &[c, p]).unwrap(),
        ];
        let sp = steer_space(r_rows, slots).unwrap();
        assert!(validate_steer(&tensors, &[], &sp).is_ok());

        // Overlapping output must be refused.
        let bad_y = vec![
            tensors[0].clone(),
            tensors[1].clone(),
            tensors[2].clone(),
            Tensor::dense(x, &[c, p]).unwrap(),
        ];
        assert!(validate_steer(&bad_y, &[], &sp).is_err());

        // Non-empty scalars must be refused.
        assert!(validate_steer(&tensors, &[1], &sp).is_err());

        // C not multiple of 128 must be refused.
        let bad_c = 192u32;
        let xb = arena.subspan(0, u64::from(bad_c) * 2).unwrap();
        let rb = arena.subspan(8192, u64::from(bad_c) * 4).unwrap();
        let db = arena.subspan(16384, DOSE_CELL_BYTES).unwrap();
        let yb = arena.subspan(24576, u64::from(bad_c) * 2).unwrap();
        let bad_t = vec![
            Tensor::dense(xb, &[bad_c, 1]).unwrap(),
            Tensor::dense(rb, &[bad_c]).unwrap(),
            Tensor::dense(db, &[64, 1]).unwrap(),
            Tensor::dense(yb, &[bad_c, 1]).unwrap(),
        ];
        assert!(validate_steer(&bad_t, &[], &steer_space(1, 1).unwrap()).is_err());
    }

    #[test]
    fn steer_bytes_and_alloc_match_mem_report() {
        let plan = dummy_plan(5376, 5376, 18, 4, 512);
        let b = plan.bytes(true);
        assert_eq!(b.direction, 5376 * 4);
        assert_eq!(b.doses, 256 * 4);
        assert_eq!(b.output, 5376 * 2 * 512);
        let mut arena = Arena::hbm(0x1001_6000_8000_0000, b.total().next_multiple_of(4096)).unwrap();
        let spans = SteerSpans::alloc(&mut arena, &plan, true).unwrap();
        assert_eq!(spans.r.bytes(), b.direction);
        assert_eq!(spans.doses.bytes(), b.doses);
        assert_eq!(spans.out.unwrap().bytes(), b.output);
        assert_eq!(spans.lane_dose(3).unwrap().address(), spans.doses.address() + 3 * 256);
        assert!(spans.lane_dose(4).is_err());

        let mut rep = MemReport::new();
        b.add_to_report(&mut rep);
        assert_eq!(rep.total_bytes(), b.total());
    }

    #[test]
    fn manual_dose_refuses_auto_and_zero_when_disabled() {
        let mut c = Control { enabled: false, mode: Mode::Auto, alpha: 1.5 };
        assert_eq!(manual_dose(&c).unwrap(), 0.0);
        c.enabled = true;
        assert!(manual_dose(&c).is_err());
        c.mode = Mode::Manual;
        assert_eq!(manual_dose(&c).unwrap(), 1.5);
    }

    #[test]
    fn prefix_cache_isolates_fixed_doses_and_mid_reply_dose_change() {
        let plan = dummy_plan(256, 256, 4, 1, 64);
        let tile = 512u64;
        let mut pc = PrefixCache::new(tile, 4, 1024, true, 0);
        let prompt: Vec<i32> = (1..=1600).collect();
        let full_tiles = prompt.len() as u64 / tile;

        // 1. Unsteered (dose == 0) has no mark and reuses normally.
        assert!(fixed_dose_mark(&plan, 0.0).is_none());
        let p0 = pc.plan(&prompt, &[], true, false);
        assert_eq!(p0.resume, 0);
        assert!(!p0.captures.is_empty(), "cold prompt must schedule prefix captures");
        pc.tiles_done(&prompt, &[], full_tiles);
        pc.prefill_end(&prompt, &[], prompt.len() as u64);
        pc.request_end(true, prompt.len() as u64 + 16);

        let p1 = pc.plan(&prompt, &[], true, false);
        assert!(p1.resume > 0, "unsteered follow-up must reuse unsteered prefix");
        pc.prefill_end(&prompt, &[], prompt.len() as u64);
        pc.request_end(true, prompt.len() as u64 + 16);

        // 2. Fixed dose 1.0 gets a mark at start=0 -> does NOT reuse unsteered prefix.
        let m1 = fixed_dose_mark(&plan, 1.0).unwrap();
        assert_eq!(m1.start, 0);
        let p2 = pc.plan(&prompt, &[m1], true, false);
        assert_eq!(p2.resume, 0, "steered request must never reuse unsteered prefix");
        pc.tiles_done(&prompt, &[m1], full_tiles);
        pc.prefill_end(&prompt, &[m1], prompt.len() as u64);
        pc.request_end(true, prompt.len() as u64 + 16);

        // Same fixed dose 1.0 reuses!
        let p3 = pc.plan(&prompt, &[m1], true, false);
        assert_eq!(p3.resume, p1.resume, "same fixed dose must reuse its own prefix");
        pc.prefill_end(&prompt, &[m1], prompt.len() as u64);
        pc.request_end(true, prompt.len() as u64 + 16);

        // Different fixed dose 0.5 does NOT reuse dose 1.0!
        let m2 = fixed_dose_mark(&plan, 0.5).unwrap();
        assert_ne!(m1.pixels, m2.pixels);
        let p4 = pc.plan(&prompt, &[m2], true, false);
        assert_eq!(p4.resume, 0, "different dose must share 0 rows");
        pc.tiles_done(&prompt, &[m2], full_tiles);
        pc.prefill_end(&prompt, &[m2], prompt.len() as u64);

        // 3. Mid-reply dose change taints/clears the held state so even the SAME dose 0.5
        //    cannot reuse what a mixed-dose request left behind.
        pc.clear();
        let p5 = pc.plan(&prompt, &[m2], true, false);
        assert_eq!(p5.resume, 0, "mid-reply dose change must prevent reuse under fixed-dose mark");

        // Unsteered follow-up after cleared state also starts cold.
        let p6 = pc.plan(&prompt, &[], true, false);
        assert_eq!(p6.resume, 0);
    }

    #[test]
    fn reference_bf16_row_is_identity_at_zero_and_projects_at_one() {
        let c = 256usize;
        let mut r = vec![0.0f32; c];
        let inv = (1.0f64 / (c as f64).sqrt()) as f32;
        r.fill(inv);
        let x: Vec<u16> = (0..c).map(|i| f32_to_bf16_rne((i as f32 - 100.0) * 0.05)).collect();
        // Dose 0.0 must be bit-identical.
        assert_eq!(reference_bf16_row(&x, &r, 0.0), x);
        // Dose 1.0 removes the component along r: (y . r) ~ 0.
        let y = reference_bf16_row(&x, &r, 1.0);
        let dot: f64 = y.iter().zip(&r).map(|(&b, &ri)| f64::from(bf16_to_f32(b)) * f64::from(ri)).sum();
        assert!(dot.abs() < 0.05, "residual dot along r should vanish, got {dot}");
    }

    #[test]
    fn worker_source_round_trips_some_and_none() {
        for src in [
            None,
            Some(SteerSource::new(Path::new("/tmp/patch.json"), None)),
            Some(SteerSource::new(Path::new("/tmp/patch.json"), Some("gemma4"))),
        ] {
            let mut buf = Vec::<String>::new();
            write_worker_source(&mut buf, src.as_ref(), |v, s| {
                v.push(s.to_owned());
                Ok(())
            })
            .unwrap();
            let mut it = buf.into_iter();
            let got = read_worker_source(&mut it, |i| Ok(i.next().unwrap())).unwrap();
            assert_eq!(got, src);
        }
    }

    #[test]
    fn per_request_steer_does_not_follow_live_control() {
        assert!(follows_live_control(None));
        let with_alpha = crate::steer::Ask { alpha: Some(2.0), ..Default::default() };
        let with_off = crate::steer::Ask { enabled: Some(false), ..Default::default() };
        assert!(!follows_live_control(Some(&with_alpha)));
        assert!(!follows_live_control(Some(&with_off)));
    }

    #[test]
    fn initial_dose_snapshot_keeps_dose_and_mark_paired_after_cell_change() {
        let plan = dummy_plan(256, 256, 12, 1, 16);
        let cell = std::sync::atomic::AtomicU32::new(0.0f32.to_bits());
        let snap = InitialDose::snapshot(&cell, Some(&plan));
        assert_eq!(snap.dose, 0.0);
        assert_eq!(snap.mark, None);
        // Simulate a STEER_DOSE frame arriving on the link thread before steer_begin runs.
        cell.store(2.0f32.to_bits(), Ordering::Relaxed);
        // The snapshotted initial dose still matches its mark (0.0 -> None), while the live read
        // sees 2.0 != 0.0 so steer_update detects the change and taints the request.
        assert_eq!(snap.dose, 0.0);
        let live = f32::from_bits(cell.load(Ordering::Relaxed));
        assert_ne!(live.to_bits(), snap.dose.to_bits());

        // Opposite direction (2.0 -> 0.0).
        let snap2 = InitialDose::snapshot(&cell, Some(&plan));
        assert_eq!(snap2.dose, 2.0);
        assert_eq!(snap2.mark, fixed_dose_mark(&plan, 2.0));
        cell.store(0.0f32.to_bits(), Ordering::Relaxed);
        assert_eq!(snap2.dose, 2.0);
        assert_eq!(snap2.mark, fixed_dose_mark(&plan, 2.0));
    }

    #[test]
    fn prompt_dose_change_then_cancel_or_finish_stores_no_rows() {
        let plan = dummy_plan(256, 256, 12, 1, 16);
        let prompt: Vec<i32> = (1..=1600).collect();
        for &(start_dose, mid_dose) in &[(0.0f32, 2.0f32), (2.0f32, 0.0f32)] {
            let mut cache = PrefixCache::new(512, 4, 1024, true, 0);
            let m_start: Vec<ImageId> = fixed_dose_mark(&plan, start_dose).into_iter().collect();
            let _ = cache.plan(&prompt, &m_start, true, false);
            // First tile read at start_dose.
            cache.tiles_done(&prompt, &m_start, 1);
            // Mid-prompt dose flip (start_dose -> mid_dose): dirty = true, table cleared.
            let dirty = start_dose.to_bits() != mid_dose.to_bits();
            assert!(dirty);
            cache.clear();
            // Second tile read at mid_dose, then request cancelled: guarded by prompt_may_store.
            if prompt_may_store(dirty) {
                cache.tiles_done(&prompt, &m_start, 2);
                let _ = cache.keep_stop(&prompt, &m_start);
            }
            // Next request with the same start (both at start_dose and unsteered) reuses 0 rows.
            assert_eq!(cache.plan(&prompt, &m_start, true, false).resume, 0);
            assert_eq!(cache.plan(&prompt, &[], true, false).resume, 0);
            // Same guard on normal finish: dirty prompt must never repopulate held rows.
            cache.clear();
            if prompt_may_store(dirty) {
                cache.tiles_done(&prompt, &m_start, 3);
                cache.prefill_end(&prompt, &m_start, prompt.len() as u64);
                cache.request_end(true, prompt.len() as u64 + 8);
            }
            assert_eq!(cache.plan(&prompt, &m_start, true, false).resume, 0);
        }
    }

    #[test]
    fn steer_cached_dose_invalidated_on_upload_failure() {
        let mut slot = 0.0f32;
        let mut calls = 0usize;
        // Same dose skips upload.
        update_cached_dose(&mut slot, 0.0, || {
            calls += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(calls, 0);
        // Failed upload for a new dose must invalidate the cached slot.
        let err = update_cached_dose(&mut slot, 1.5, || {
            calls += 1;
            Err("simulated H2D failure".into())
        })
        .unwrap_err();
        assert!(err.contains("simulated H2D failure"));
        assert_eq!(calls, 1);
        assert!(slot.is_nan(), "cached dose must be invalidated on failed upload");
        // Re-requesting the PREVIOUS dose (0.0) must NOT skip upload after a failure.
        update_cached_dose(&mut slot, 0.0, || {
            calls += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(calls, 2);
        assert_eq!(slot, 0.0);
    }

    #[test]
    fn lane_steer_state_reset_all_stops_on_first_fault() {
        let mut st = LaneSteerState::new(3);
        st.set_next(0, 1.0).unwrap();
        st.set_next(1, 2.0).unwrap();
        st.set_next(2, 3.0).unwrap();
        assert!(st.set_next(3, 1.0).is_err());

        let plan = dummy_plan(256, 256, 12, 3, 16);
        let m1 = fixed_dose_mark(&plan, 2.0);
        st.set_started(0, 1.0, fixed_dose_mark(&plan, 1.0));
        st.set_started(1, 2.0, m1);
        assert_eq!(st.mark(1), m1);
        assert!(st.note_live_dose(1, 3.0));
        assert_eq!(st.active_dose(1), 3.0);
        assert_eq!(st.mark(1), None);
        assert!(!st.note_live_dose(1, 3.0));

        let mut touched = Vec::new();
        st.reset_all(|lane| {
            touched.push(lane);
            if lane == 0 {
                Err("simulated H2D fault on lane 0".into())
            } else {
                Ok(())
            }
        });
        assert_eq!(touched, vec![0], "reset_all must stop immediately on first H2D error");
        assert!(st.check_fault("test").unwrap_err().contains("simulated H2D fault on lane 0"));
        assert_eq!(st.active_doses(), &[0.0, 0.0, 0.0]);
        assert_eq!(st.take_next(0), 0.0);
        assert_eq!(st.take_next(1), 0.0);
        assert_eq!(st.take_next(2), 0.0);
        assert_eq!(st.mark(0), None);
    }

    #[test]
    fn eval_prompt_verdict_matches_twin_bit_for_bit() {
        use crate::fp8::f32_to_bf16_rne;
        use crate::nic::layout as fw;
        use crate::nic::twin::{SteerLane, SteerRule};
        use crate::steer::SteerPatch;

        let hidden = 128usize;
        let mut dir = vec![0.0f32; hidden];
        dir[0] = 1.0;
        let mut prompt_dir = vec![0.0f32; hidden];
        prompt_dir[1] = 1.0;
        let enc = |v: &[f32]| {
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            crate::vision::media::base64_encode(&bytes)
        };
        let json = format!(
            r#"{{
              "format": "gaudium-patch-1",
              "name": "auto-verdict-test",
              "hidden": {hidden},
              "x_base": 127,
              "steer": {{
                "layers": [{{"layer": 4, "direction": "{}", "mean_base": 0.0, "std_base": 1.0, "mean_target": 2.0, "threshold": 1.0}}],
                "trigger_layer": 4,
                "alpha_range": [-4.0, 4.0],
                "rule": {{"alpha": 2.5, "release": 0.5, "ramp": 0.0, "hold": "request"}},
                "prompt": [
                  {{"name": "turn-end", "ends_with": [10, 20, 30], "back": 2, "direction": "{}", "mean_base": 0.0, "std_base": 1.0, "mean_target": 4.0, "threshold": 2.0}}
                ]
              }}
            }}"#,
            enc(&dir),
            enc(&prompt_dir)
        );
        let patch = SteerPatch::parse(&json).unwrap();
        let rule: SteerRule = patch.rule_fixed();

        // Check default trigger reading (None) on unarmed (0.5 <= 1.0) and armed (1.5 > 1.0).
        for &(val, want_armed) in &[(0.5f32, false), (1.0f32, false), (1.5f32, true)] {
            let mut row = vec![0u8; hidden * 2];
            row[0..2].copy_from_slice(&f32_to_bf16_rne(val).to_le_bytes());
            let v = eval_prompt_verdict(&patch, None, &row).unwrap();
            let mut twin_lane = SteerLane::default();
            twin_lane.ctl(&rule, fw::SM_AUTO, 0, true);
            twin_lane.step(&rule, &[v.raw_dot], true);
            assert_eq!(v.armed, twin_lane.armed, "val={val} must match SteerLane bit-for-bit");
            assert_eq!(v.armed, want_armed, "val={val}");
            assert_eq!(v.dose, if want_armed { 2.5 } else { 0.0 });
        }

        // Check prompt reading Some(0) (ch 1, threshold 2.0, back 2) alongside a distinct trigger
        // channel value (ch 0 = 0.75) so trigger_dot and reading_dot are verified independently.
        for &(val, want_armed) in &[(1.5f32, false), (2.0f32, false), (2.5f32, true)] {
            let mut row = vec![0u8; (hidden + 64) * 2]; // padded row also accepted
            row[0..2].copy_from_slice(&f32_to_bf16_rne(0.75).to_le_bytes());
            row[2..4].copy_from_slice(&f32_to_bf16_rne(val).to_le_bytes());
            let v = eval_prompt_verdict(&patch, Some(0), &row).unwrap();
            assert_eq!(v.armed, want_armed, "prompt reading val={val}");
            assert_eq!(v.reading, Some(0));
            assert_eq!(v.dose, if want_armed { 2.5 } else { 0.0 });
            assert!((v.reading_dot - val).abs() < 0.05, "reading_dot={} want~{val}", v.reading_dot);
            assert!((v.trigger_dot - 0.75).abs() < 0.05, "trigger_dot={} want~0.75", v.trigger_dot);
            assert!(v.norm > 0.0 && v.norm.is_finite(), "norm={}", v.norm);
        }

        // Check resolve_start & verdict reuse across thinking-budget cuts.
        let st = Steering::new(patch);
        st.set(&Ask { enabled: Some(true), mode: Some(Mode::Auto), alpha: None }).unwrap();
        let req = steer::Request::new(Some(Ask { enabled: Some(true), mode: Some(Mode::Auto), alpha: None }));
        let prompt = vec![1, 2, 10, 20, 30];
        assert_eq!(
            resolve_start(&st, Some(&req), &prompt).unwrap(),
            ResolvedStart { start: SteerStart::Auto { reading: Some(0), verdict_row: 2 }, prior_verdict: None }
        );
        req.set_verdict(true);
        // Resumed run (thinking-budget cut) reuses the first run's verdict without re-probing!
        let r2 = resolve_start(&st, Some(&req), &[1, 2, 10, 20, 30, 99, 100]).unwrap();
        assert_eq!(r2, ResolvedStart { start: SteerStart::Fixed(2.5), prior_verdict: Some(true) });
        // Live dose under Mode::Auto reflects the verdict (and 0.0 if none taken).
        assert_eq!(resolve_live_dose(&st, r2.prior_verdict), 2.5);
        assert_eq!(resolve_live_dose(&st, Some(false)), 0.0);
        assert_eq!(resolve_live_dose(&st, None), 0.0);
        st.set(&Ask { enabled: Some(false), mode: None, alpha: None }).unwrap();
        assert_eq!(resolve_live_dose(&st, r2.prior_verdict), 0.0);
        // Finding 5b: toggling live control Off -> Auto on a resumed armed run preserves prior_verdict.
        st.set(&Ask { enabled: Some(true), mode: Some(Mode::Auto), alpha: None }).unwrap();
        assert_eq!(resolve_live_dose(&st, r2.prior_verdict), 2.5);

        // Finding 5a: an unpinned request starting disabled/manual MUST call begin_run on Run 1 so
        // switching live control to Mode::Auto before a thinking-budget restart never probes the
        // extended prompt.
        st.set(&Ask { enabled: Some(false), mode: None, alpha: None }).unwrap();
        let unpinned = steer::Request::new(None);
        assert_eq!(
            resolve_start(&st, Some(&unpinned), &prompt).unwrap(),
            ResolvedStart { start: SteerStart::Fixed(0.0), prior_verdict: None }
        );
        st.set(&Ask { enabled: Some(true), mode: Some(Mode::Auto), alpha: None }).unwrap();
        assert_eq!(
            resolve_start(&st, Some(&unpinned), &[1, 2, 10, 20, 30, 99, 100]).unwrap(),
            ResolvedStart { start: SteerStart::Fixed(0.0), prior_verdict: Some(false) }
        );
    }

    #[test]
    fn live_zero_dose_cancels_active_auto_probe_without_taint() {
        let mut st = LaneSteerState::new(2);
        st.set_auto_probe(0, None, 15);
        assert_eq!(st.auto_probe_row(0), Some(15));
        // Live Auto -> Off (0.0 -> 0.0) cancels the probe cleanly even though active dose stays 0.0.
        assert!(!st.note_live_dose(0, 0.0));
        assert_eq!(st.auto_probe_row(0), None);
        assert_eq!(st.active_dose(0), 0.0);
    }

    #[test]
    fn steer_verdict_codec_round_trips_and_checks_size_and_values() {
        let cases = [
            AutoVerdict {
                armed: false,
                reading: None,
                dose: 0.0,
                raw_dot: -42,
                threshold: 100,
                trigger_dot: -0.42,
                reading_dot: -0.42,
                norm: 12.5,
                saturated: 0,
            },
            AutoVerdict {
                armed: true,
                reading: Some(2),
                dose: 1.75,
                raw_dot: 512,
                threshold: 256,
                trigger_dot: 3.25,
                reading_dot: 5.5,
                norm: 41.25,
                saturated: 3,
            },
        ];
        for v in cases {
            let mut buf = Vec::new();
            write_steer_verdict(&mut buf, &v).unwrap();
            assert_eq!(buf.len(), 4 + STEER_VERDICT_BODY_BYTES);
            let got = read_steer_verdict(&mut buf.as_slice()).unwrap();
            assert_eq!(got, v);
        }

        // Wrong wire length prefix is refused immediately.
        let mut wrong_len = (STEER_VERDICT_BODY_BYTES as u32 + 1).to_le_bytes().to_vec();
        wrong_len.extend_from_slice(&[0u8; STEER_VERDICT_BODY_BYTES + 1]);
        assert!(read_steer_verdict(&mut wrong_len.as_slice()).is_err());

        // Short or long body slices are refused by decode_steer_verdict.
        assert!(decode_steer_verdict(&[0u8; STEER_VERDICT_BODY_BYTES - 1]).is_err());
        assert!(decode_steer_verdict(&[0u8; STEER_VERDICT_BODY_BYTES + 1]).is_err());

        // Invalid armed flag byte is refused.
        let mut bad_armed = encode_steer_verdict(&cases[0]).unwrap();
        bad_armed[0] = 2;
        assert!(decode_steer_verdict(&bad_armed).is_err());

        // Non-finite floats are refused on both encode and decode.
        let mut nan_v = cases[0];
        nan_v.trigger_dot = f32::NAN;
        assert!(encode_steer_verdict(&nan_v).is_err());
        let mut bad_float = encode_steer_verdict(&cases[0]).unwrap();
        bad_float[21..25].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(decode_steer_verdict(&bad_float).is_err());
    }

    #[test]
    fn prompt_steer_frame_and_record_match_wire_contract_and_skip_without_tap() {
        let hidden = 128usize;
        let enc = |v: &[f32]| -> String {
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            crate::vision::media::base64_encode(&bytes)
        };
        let mut d0 = vec![0.0f32; hidden];
        d0[0] = 1.0;
        let mut d1 = vec![0.0f32; hidden];
        d1[1] = 1.0;
        let json = format!(
            r#"{{
              "format": "gaudium-patch-1",
              "name": "frame-test",
              "hidden": {hidden},
              "x_base": 127,
              "steer": {{
                "layers": [
                  {{"layer": 10, "direction": "{}", "mean_base": 0.0, "std_base": 1.0, "mean_target": 2.0, "threshold": 1.0}},
                  {{"layer": 20, "direction": "{}", "mean_base": 0.0, "std_base": 1.0, "mean_target": 2.0, "threshold": 1.0}}
                ],
                "trigger_layer": 20,
                "alpha_range": [-2.0, 2.0],
                "rule": {{"alpha": 1.25, "release": 0.5, "ramp": 0.0, "hold": "request"}},
                "prompt": [
                  {{"name": "think", "ends_with": [7, 8], "back": 1, "direction": "{}", "mean_base": 0.0, "std_base": 1.0, "mean_target": 4.0, "threshold": 2.0}}
                ]
              }}
            }}"#,
            enc(&d0),
            enc(&d0),
            enc(&d1),
        );
        let patch = SteerPatch::parse(&json).unwrap();
        let st = Steering::new(patch);

        // Prompt reading Some(0) keeps trigger layer dot in `dot[0][trigger]` and reading dot in `reading`.
        let v_prompt = AutoVerdict {
            armed: true,
            reading: Some(0),
            dose: 1.25,
            raw_dot: 300,
            threshold: 200,
            trigger_dot: 0.75,
            reading_dot: 3.5,
            norm: 15.0,
            saturated: 1,
        };
        let req = steer::Request::new(None);
        assert_eq!(req.begin_run(), None);
        let tap = crate::nic::insight::InsightTap::new();
        record_prompt_verdict(&st, Some(&req), Some(&tap), v_prompt);
        assert_eq!(req.begin_run(), Some(true));
        let items = tap.drain();
        assert_eq!(items.len(), 1);
        match &items[0] {
            crate::nic::insight::Item::Steer(f) => {
                assert!(f.prompt);
                assert_eq!((f.step, f.gen_from, f.mode), (0, 0, "auto"));
                assert_eq!(f.dot, vec![vec![None, Some(0.75)]]);
                assert_eq!(f.norm, vec![vec![None, Some(15.0)]]);
                assert_eq!(f.applied, Some(1.25));
                assert_eq!(f.alpha, vec![1.25]);
                assert_eq!((f.armed, f.fired, f.fired_all, f.rows_all, f.saturated), (true, 1, 1, 1, 1));
                assert_eq!(f.reading, Some((0, 3.5)));
            }
            other => panic!("expected Item::Steer, got {other:?}"),
        }

        // Without an InsightTap, record_prompt_verdict persists only `req.set_verdict` and builds no frame.
        let req_no_tap = steer::Request::new(None);
        assert_eq!(req_no_tap.begin_run(), None);
        record_prompt_verdict(&st, Some(&req_no_tap), None, v_prompt);
        assert_eq!(req_no_tap.begin_run(), Some(true));

        // note_untapped_insight suppresses NO_READOUT_REASON for Mode::Auto probes and resumed Auto runs.
        let t_auto = crate::nic::insight::InsightTap::new();
        note_untapped_insight(
            Some(&t_auto),
            Some(ResolvedStart { start: SteerStart::Auto { reading: None, verdict_row: 3 }, prior_verdict: None }),
        );
        assert!(t_auto.take_no_readout().is_none());
        let t_resumed = crate::nic::insight::InsightTap::new();
        note_untapped_insight(
            Some(&t_resumed),
            Some(ResolvedStart { start: SteerStart::Fixed(1.25), prior_verdict: Some(true) }),
        );
        assert!(t_resumed.take_no_readout().is_none());
        let t_fixed = crate::nic::insight::InsightTap::new();
        note_untapped_insight(
            Some(&t_fixed),
            Some(ResolvedStart { start: SteerStart::Fixed(1.0), prior_verdict: None }),
        );
        assert_eq!(t_fixed.take_no_readout().as_deref(), Some(NO_READOUT_REASON));
    }
}
