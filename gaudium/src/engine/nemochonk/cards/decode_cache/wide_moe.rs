//! Opens and prepares the expert programs of a stage.

use crate::engine::direct_experts::routes::Routes;
use crate::engine::nemochonk::cards::direct_stage::{BankLauncher, KernelBank};
use crate::engine::nemochonk::experts::moe::MoeBlockConfig;
use crate::engine::nemochonk::experts::weights::{MoeWeightSpans, V2Fp8WeightSpans};
use crate::engine::nemochonk::experts::wide::{
    BankStorage, V2Dispatch, WideMoeBackend, WideMoeOptions, WideMoeSchedule,
};
use g2cf_exec::arena::Span;
use g2cf_exec::runtime::dag::{DagSession, PreparedDag};

/// Arithmetic class for routed MoE blocks (Main's two-arithmetic rule in `EXPERT-RACE.md`):
/// - `Reading`: EVERY prompt token (`exec_tile`, `T = 1..=1,024`, including a 1-row prompt tail).
/// - `Writing`: EVERY generated or drafted token (`exec_step` / `mtp_draft`, `T = 1..=64`).
///
/// Kept distinct in [`DecodeProgramKey`] and routed exclusively through [`open_wide_moe_schedule`]
/// so prompt reading and token writing never share a cached program or silently cross classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum ExpertClass {
    Reading,
    Writing,
}

/// Single entrance to N2's `experts/wide.rs` routed-MoE schedule for both [`ExpertClass::Reading`]
/// and [`ExpertClass::Writing`]. Keeps `experts/wide.rs` as the sole interface seam while passing
/// the stage's transient `sram_arena` (`0 B` persistent across phases — GDP and Sparse MQA keep
/// nothing in SRAM across experts).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(in crate::engine::nemochonk::cards) fn open_wide_moe_schedule(
    class: ExpertClass,
    cfg: &MoeBlockConfig,
    scratch: Span,
    routes: Option<&mut Routes>,
    rows: u32,
    sram_arena: Option<Span>,
    scales_normal: [bool; 2],
    v2_spans: Option<V2Fp8WeightSpans>,
    moe_sram: bool,
) -> Result<WideMoeSchedule, String> {
    let slot_h = match class {
        ExpertClass::Reading => {
            crate::engine::nemochonk::cards::prefill_cache::PrefillOptions::from_env()?
                .tiles
                .slot_rows(rows)
        }
        ExpertClass::Writing => crate::engine::nemochonk::experts::wide::DEFAULT_PREFILL_SLOT_H,
    };
    open_wide_moe_schedule_with_caps(
        class,
        cfg,
        scratch,
        routes,
        V2Dispatch::resolve(Some(true), false, false, false, rows, slot_h, [u32::MAX; 2]),
        slot_h,
        rows,
        sram_arena,
        scales_normal,
        v2_spans,
        moe_sram,
    )
}

/// [`open_wide_moe_schedule`] gated directly against `[caps0, caps1]` of both MME controllers
/// and the stage's resolved `slot_h` so schedule selection never defers a missing capability
/// (`CAP_COMPACT_SRAM_B`, `CAP_COMPACT_PITCHES`, or `CAP_COMPACT_ROWS_128` on `H = 64`) to launch.
#[allow(clippy::too_many_arguments)]
pub(in crate::engine::nemochonk::cards) fn open_wide_moe_schedule_with_caps(
    class: ExpertClass,
    cfg: &MoeBlockConfig,
    scratch: Span,
    routes: Option<&mut Routes>,
    dispatch: V2Dispatch,
    slot_h: u32,
    rows: u32,
    sram_arena: Option<Span>,
    scales_normal: [bool; 2],
    v2_spans: Option<V2Fp8WeightSpans>,
    moe_sram: bool,
) -> Result<WideMoeSchedule, String> {
    let (storage, backend) = match v2_spans {
        Some(v2) => {
            let arena = sram_arena.ok_or_else(|| {
                "V2Fp8 WideMoeSchedule requires transient SRAM arena".to_string()
            })?;
            (
                BankStorage::SramBDoubleBuffer { sram_arena: arena },
                WideMoeBackend::V2Fp8(v2),
            )
        }
        None => (BankStorage::HbmDoubleBuffer, WideMoeBackend::Bf16Fallback(None)),
    };
    let opts = WideMoeOptions { storage, scales_normal };
    let mme_pair_caps = dispatch.for_tile(class == ExpertClass::Reading, rows);
    let schedule = match (class, dispatch.narrow_read, backend) {
        (ExpertClass::Reading, Some(caps), WideMoeBackend::V2Fp8(v2))
            if rows == 1024 && slot_h == 32 =>
        {
            WideMoeSchedule::for_narrow_read(cfg, scratch, routes, caps, rows, opts, v2, slot_h)
        }
        (ExpertClass::Reading, _, _) => WideMoeSchedule::for_reading_with_caps_and_slot_h(
            cfg,
            scratch,
            routes,
            mme_pair_caps,
            rows,
            opts,
            backend,
            slot_h,
        )?
        .chain_reading(),
        (ExpertClass::Writing, _, _) => {
            let routes = if matches!(backend, WideMoeBackend::V2Fp8(_))
                && !crate::decisions::v2_moe_pair_supports_compact(
                    mme_pair_caps[0],
                    mme_pair_caps[1],
                    crate::engine::nemochonk::experts::wide::DEFAULT_PREFILL_SLOT_H,
                )
            {
                None
            } else {
                routes
            };
            WideMoeSchedule::for_writing(cfg, scratch, routes, rows, opts, backend)
        }
    }?;
    if moe_sram && schedule.v2_posts_alone() {
        // That program follows all bank readers, including after a yield.
        schedule.with_shared_activation(crate::engine::nemochonk::experts::activation::arena(true, sram_arena)?)
    } else {
        Ok(schedule)
    }
}

/// Compiles one [`WideMoeSchedule`] sub-program using [`BankLauncher`], selecting
/// windowed compute for plain prompt phases and V2, and the mixed compiler
/// with the declared bank readers for BF16 Compact trains.
#[allow(clippy::too_many_arguments)]
pub(in crate::engine::nemochonk::cards) fn prepare_wide_moe_program(
    session: &mut DagSession,
    bank: &KernelBank,
    sched: &WideMoeSchedule,
    prog_idx: usize,
    order: super::super::decode_stage_join::StageOrder,
    cfg: &MoeBlockConfig,
    mw: &MoeWeightSpans,
    r_block_in: Span,
    r_post_mixer: Span,
    r_out: Span,
) -> Result<PreparedDag, String> {
    let reuse = sched.reuse_spans(prog_idx);
    if sched.is_v2_edma_program(prog_idx) {
        session
            .prepare(|b| {
                let launcher = BankLauncher { binder: b, bank };
                sched
                    .emit_program(prog_idx, &launcher, cfg, mw, r_block_in, r_post_mixer, r_out)
                    .map_err(|e| -> Box<dyn std::error::Error> { e.into() })
            })
            .map_err(|e| format!("prepare route-copy WideMoe sub-program {prog_idx}: {e}"))
    } else if (sched.is_v2() && !sched.is_v2_compact_program(prog_idx)) || sched.plain_prompt(prog_idx) {
        session
            .prepare_tiled_windows_reusing(reuse, |b| {
                let launcher = BankLauncher { binder: b, bank };
                let nodes = sched
                    .emit_program(prog_idx, &launcher, cfg, mw, r_block_in, r_post_mixer, r_out)
                    .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
                let wired = b.with_tiled_reuse(nodes, reuse)?;
                #[cfg(feature = "rapid-stage")]
                return Ok(crate::engine::nemochonk::cards::direct_stage::rapid::issue(
                    if sched.is_v2() { wired } else { order.issue(wired)? },
                )?);
                #[cfg(not(feature = "rapid-stage"))]
                {
                    if sched.is_v2() { Ok(wired) } else { order.issue(wired).map_err(Into::into) }
                }
            })
            .map_err(|e| format!("prepare plain WideMoe sub-program {prog_idx}: {e}"))
    } else {
        let v2_compact = sched.is_v2_compact_program(prog_idx);
        session
            .prepare_tiled_mixed_pipeline_reusing(reuse, |b| {
                let launcher = BankLauncher { binder: b, bank };
                let nodes = sched
                    .emit_program(prog_idx, &launcher, cfg, mw, r_block_in, r_post_mixer, r_out)
                    .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
                if v2_compact {
                    let wired = b.with_tiled_reuse(nodes, reuse)?;
                    #[cfg(feature = "rapid-stage")]
                    return Ok(crate::engine::nemochonk::cards::direct_stage::rapid::issue(wired)?);
                    #[cfg(not(feature = "rapid-stage"))]
                    return Ok(wired);
                }
                Ok(nodes)
            })
            .map_err(|e| format!("prepare mixed WideMoe sub-program {prog_idx}: {e}"))
    }
}
