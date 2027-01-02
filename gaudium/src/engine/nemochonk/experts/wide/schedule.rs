//! Opens a schedule for a class of work and answers what it holds.

use super::{BankStorage, MoeExecClass, WideMoeBackend, WideMoeOptions, MAX_WIDE_MOE_ROWS};
use super::pieces::{
    build_subprogs, count_bf16_nk_tiles, count_f32_nk_tiles, count_fp8_nk_tiles, resolve_banks,
    resolve_sram_pair, SubProg,
};
use super::paired_v2::{paired_parts, v2_overlap};
use super::plan::{WideMoeScratchLayout, WidePlan};
use super::plan_v2::{
    max_rows, V2ScratchLayout, V2WidePlan, DEFAULT_PREFILL_SLOT_H, V2_SRAM_BANK_MAX_BYTES,
};
use super::programs_v2::V2ChunkPart;
use super::sram::ExpertSramUser;
use crate::engine::direct_abi::TableKernels;
use crate::engine::direct_experts::routes::Routes;
use crate::engine::nemochonk::experts::direct_kernels::{KernelLauncher, SessionLauncher};
use crate::engine::nemochonk::experts::moe::MoeBlockConfig;
use crate::engine::nemochonk::experts::weights::{
    DensePrecision, LiveExpertSpans, MoeWeightSpans, V2Fp8WeightSpans,
};
use g2cf_exec::arena::{Span, CACHE_LINE};
use g2cf_exec::packets::dag::Node;
use g2cf_exec::runtime::dag::{DagSession, PreparedDag};

/// Deferred end-of-block wide-residual two-term write returned by a joined V2 MoE block so the
/// caller can fuse it with the next block's read+norm(s) (or Final Head) in a single TPC launch.
#[derive(Clone, Debug)]
pub struct DeferredV2Write2 {
    pub u_routed: Span,
    pub u_shared: Span,
    /// When `Some((shared_w2_scale, sh_sa))`, `u_shared` is raw unscaled BF16 from the FP8 shared
    /// expert (`nc_wres_wr2_scaled_rn*` / `K::NcWresWrite2S`); when `None`, both terms are BF16.
    pub shared_scale: Option<(Span, Span)>,
    pub deps: Vec<usize>,
}

/// Stage-joining hooks for embedding a single-chunk V2 FP8-143 Shortcut Latent MoE block directly
/// inside a whole-stage `PreparedDag` (`prepare_tiled_windows_reusing`) alongside mixers, dense
/// FFNs, and other MoE blocks without any inter-block program borders.
#[derive(Clone, Debug)]
pub struct V2JoinedInput {
    /// Producer node indices that finished writing `r_block_in` (ignored when
    /// `precomputed_h_shortcut` is `Some`).
    pub block_in_tails: Vec<usize>,
    /// Optional precomputed `(h_shortcut, deps)` produced by a fused `nc_wres_wr[2][_scaled]_rn2`
    /// kernel on the previous block boundary (skips `NcWresReadNorm` on `r_block_in`).
    pub precomputed_h_shortcut: Option<(Span, Vec<usize>)>,
    /// Producer node indices that finished writing `r_post_mixer` (used by `NcWresReadNorm[Fp8]` on
    /// `r_post_mixer` and by `NcWresWrite2[S]` when precomputed shared input is `None`).
    pub mixer_tails: Vec<usize>,
    /// Optional precomputed `(h_shared, deps)` produced by a fused `nc_wres_wr_rn` kernel on the
    /// mixer boundary (BF16 shared expert only; skips `NcWresReadNorm` on `r_post_mixer`).
    pub precomputed_h_shared: Option<(Span, Vec<usize>)>,
    /// Optional precomputed `(h_shared_fp8, sh_sx, deps)` produced by a fused `nc_wres_wr_rn_fp8`
    /// kernel on the mixer boundary (FP8 shared expert only; skips `NcWresReadNormFp8`).
    pub precomputed_h_shared_fp8: Option<(Span, Span, Vec<usize>)>,
    /// Stage-uniform rotating FP8 bank pair (`[bank0, bank1]`, equal bytes >= `vp.bank_bytes`,
    /// 256-byte multiple, pairwise disjoint, e.g. `0..21 MiB` and `21..42 MiB` in SRAM) so every
    /// V2 block in the stage writes the exact same reuse span regardless of per-block `d_exp_live`.
    pub stage_banks: [Span; 2],
    /// When `true`, omits `NcWresWrite2` (BF16) or `NcWresWrite2S` (FP8) and returns
    /// [`DeferredV2Write2`] in [`V2JoinedOutput::deferred_write2`] so the caller can fuse the
    /// stream write with the next block's read+norm(s).
    pub defer_write2: bool,
}

/// Result of emitting one single-chunk V2 MoE block into a joined stage DAG.
#[derive(Clone, Debug)]
pub struct V2JoinedOutput {
    /// Tail node(s) that finished writing `r_out` (empty when `deferred_write2` is `Some`).
    pub out_tails: Vec<usize>,
    /// Populated iff `defer_write2` was requested: ready for fused `nc_wres_wr2[_scaled]_rn*`.
    pub deferred_write2: Option<DeferredV2Write2>,
}

/// Routed V2 FP8-143 `CompactTrain::fp32_with_layout` geometry active when a session provides
/// `Routes` on `MmeImage::SramB` (`CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct V2CompactPlan {
    pub(super) c_waves: u32,
    pub(super) w1_cols: u32,
    pub(super) w2_cols: u32,
    pub(super) max_waves_per_dag: u32,
    pub(super) total_route_words: u32,
    pub(super) staged_routes: Option<Span>,
}

impl V2CompactPlan {
    pub(super) const fn pack_wc(self, w_exp: u32) -> u32 {
        w_exp | (self.c_waves << 8) | (self.w1_cols << 20) | (self.w2_cols << 26)
    }

    pub(super) const fn runs_per_wave(self) -> u32 {
        self.w1_cols + self.w2_cols
    }
}

/// Prepared multi-program schedule for one unified Shortcut Latent MoE block (`T = 1..=1,024`),
/// supporting both the winning V2 FP8-143 SRAM-B living-row backend (`WideMoeBackend::V2Fp8`)
/// and the BF16 `CompactTrain` fallback switch (`WideMoeBackend::Bf16Fallback`), with explicit
/// `Reading` / `Writing` class seams.
///
/// Usage with `DagSession` (opened via `open_compact_mme_reports` or `open_compact_mme_sram_b`
/// and wrapped in `direct_experts::routes::opened`):
/// 1. Construct `WideMoeSchedule::for_reading(...)` / `for_writing(...)` / `new_v2(...)` / `new(...)`.
/// 2. Prepare each sub-program `pi in 0..sched.program_count()` via `sched.prepare_program(...)`
///    (automatically selects `prepare_tiled_windows_reusing` for V2 and `prepare_tiled_mixed_pipeline`
///    for the BF16 fallback) and verify via `session.verify_program(&dag)`.
/// 3. Execute all prepared sub-programs back-to-back via `session.run_sequence_streamed(&refs)`.
#[derive(Clone, Debug)]
pub struct WideMoeSchedule {
    pub plan: WidePlan,
    pub scratch_layout: WideMoeScratchLayout,
    pub scratch: Span,
    pub opts: WideMoeOptions,
    /// Execution class seam (`Reading` for prompt tiles, `Writing` for decode/draft/lanes).
    pub exec_class: MoeExecClass,
    /// Optional load-time dead-channel-compacted BF16 spans (`None` unless BF16 live fallback).
    pub live: Option<LiveExpertSpans>,
    /// Active V2 FP8-143 backend plan, scratch layout, and weight spans (`Some` iff V2 mode).
    pub v2: Option<(V2WidePlan, V2ScratchLayout, V2Fp8WeightSpans)>,
    pub(super) v2_compact: Option<V2CompactPlan>,
    pub route_table_offset: u64,
    pub(super) routed_span: Span,
    pub(super) banks: Vec<Span>,
    pub(super) shared_activation: Option<Span>,
    pub(super) routed_activation: [Option<Span>; 2],
    pub(super) subprogs: Vec<SubProg>,
}

impl WideMoeSchedule {
    /// Builds the unified `Reading`-class schedule for prompt tokens (`T = 1..=4,096`) at default `H = 32`.
    pub(crate) fn for_reading(
        cfg: &MoeBlockConfig,
        scratch: Span,
        routes: Option<&mut Routes>,
        rows: u32,
        opts: WideMoeOptions,
        backend: WideMoeBackend,
    ) -> Result<Self, String> {
        Self::for_reading_with_slot_h(cfg, scratch, routes, rows, opts, backend, DEFAULT_PREFILL_SLOT_H)
    }

    /// Builds the unified `Reading`-class schedule for prompt tokens (`T = 1..=4,096`) with
    /// explicit V2 slot height cap `max_slot_rows` in `{32, 64}`.
    pub(crate) fn for_reading_with_slot_h(
        cfg: &MoeBlockConfig,
        scratch: Span,
        routes: Option<&mut Routes>,
        rows: u32,
        opts: WideMoeOptions,
        backend: WideMoeBackend,
        max_slot_rows: u32,
    ) -> Result<Self, String> {
        Self::for_reading_with_caps_and_slot_h(
            cfg,
            scratch,
            routes,
            [u32::MAX, u32::MAX],
            rows,
            opts,
            backend,
            max_slot_rows,
        )
    }

    /// Builds the unified `Reading`-class schedule gated directly against `[caps0, caps1]` of both
    /// MME controllers so a missing `CAP_COMPACT_SRAM_B`, `CAP_COMPACT_PITCHES`, or (when
    /// `v2_plan.slot_rows == 64`) `CAP_COMPACT_ROWS_128` on either controller conservatively
    /// selects static `Operation::Fp32` before compilation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn for_reading_with_caps_and_slot_h(
        cfg: &MoeBlockConfig,
        scratch: Span,
        routes: Option<&mut Routes>,
        pair_caps: [u32; 2],
        rows: u32,
        opts: WideMoeOptions,
        backend: WideMoeBackend,
        max_slot_rows: u32,
    ) -> Result<Self, String> {
        Self::with_backend(
            cfg,
            scratch,
            routes,
            pair_caps,
            rows,
            opts,
            backend,
            MoeExecClass::Reading,
            max_slot_rows,
        )
    }

    /// Builds the unified `Writing`-class schedule for generated/drafted tokens (`T = 1..=64` or
    /// any supported decode/lane width). Kept separate from [`Self::for_reading`] so `Writing`
    /// can evolve independently behind the same `WideMoeSchedule` seam and always keeps `H <= 32`.
    pub(crate) fn for_writing(
        cfg: &MoeBlockConfig,
        scratch: Span,
        routes: Option<&mut Routes>,
        rows: u32,
        opts: WideMoeOptions,
        backend: WideMoeBackend,
    ) -> Result<Self, String> {
        Self::with_backend(
            cfg,
            scratch,
            routes,
            [u32::MAX, u32::MAX],
            rows,
            opts,
            backend,
            MoeExecClass::Writing,
            DEFAULT_PREFILL_SLOT_H,
        )
    }

    /// For short BF16 verification steps, give more trains separate
    /// banks in the step's existing scratch so they can share a mixed program. Preserve
    /// the original wave order, slot geometry, and whole-buffer read boundaries.
    pub(crate) fn for_batched_writing(
        cfg: &MoeBlockConfig,
        scratch: Span,
        routes: Option<&mut Routes>,
        rows: u32,
        opts: WideMoeOptions,
        backend: WideMoeBackend,
    ) -> Result<Self, String> {
        Self::for_batched_writing_with_caps(
            cfg,
            scratch,
            routes,
            [u32::MAX, u32::MAX],
            rows,
            opts,
            backend,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn for_batched_writing_with_caps(
        cfg: &MoeBlockConfig,
        scratch: Span,
        routes: Option<&mut Routes>,
        pair_caps: [u32; 2],
        rows: u32,
        opts: WideMoeOptions,
        backend: WideMoeBackend,
    ) -> Result<Self, String> {
        if !(2..=4).contains(&rows)
            || opts.storage != BankStorage::HbmDoubleBuffer
            || !matches!(backend, WideMoeBackend::Bf16Fallback(None))
        {
            return Self::with_backend(
                cfg,
                scratch,
                routes,
                pair_caps,
                rows,
                opts,
                backend,
                MoeExecClass::Writing,
                DEFAULT_PREFILL_SLOT_H,
            );
        }
        let routes = routes.ok_or("batched BF16 writing requires routes")?;
        let sc = WideMoeScratchLayout::plan(cfg, rows, false)?;
        let plan = sc.plan;
        // TODO(proof #1217): each extra bank fits entirely in this step's scratch.
        // The slab and every bank are cache-line multiples, so trailing slices move by
        // exactly the additional bank bytes. Rebind them before reserving route words.
        let spare = scratch.bytes().saturating_sub(sc.total_bytes);
        // Stop at one projection. Even a larger arena must keep the drain between W1 and W2.
        let phase = plan.n_waves * plan.p_w1.max(plan.p_w2);
        let extra = (spare / plan.bank_bytes).min(u64::from(phase.saturating_sub(plan.bank_count)));
        let bank_count = (plan.bank_count..=plan.bank_count + extra as u32)
            .min_by_key(|&bank_count| build_subprogs(&WidePlan { bank_count, ..plan }).len())
            .unwrap_or(plan.bank_count);
        let layout = WideMoeScratchLayout::from_plan(cfg, WidePlan { bank_count, ..plan })?;
        let mut sched = Self::from_bf16_layout(cfg, scratch, routes, layout, opts, None)?;
        sched.exec_class = MoeExecClass::Writing;
        Ok(sched)
    }

    #[allow(clippy::too_many_arguments)]
    fn with_backend(
        cfg: &MoeBlockConfig,
        scratch: Span,
        routes: Option<&mut Routes>,
        pair_caps: [u32; 2],
        rows: u32,
        opts: WideMoeOptions,
        backend: WideMoeBackend,
        exec_class: MoeExecClass,
        max_slot_rows: u32,
    ) -> Result<Self, String> {
        match backend {
            WideMoeBackend::V2Fp8(v2) => Self::new_v2_with_routes_and_caps_as(
                cfg,
                scratch,
                routes,
                pair_caps,
                rows,
                opts,
                v2,
                exec_class,
                v2_overlap()?,
                max_slot_rows,
            ),
            WideMoeBackend::Bf16Fallback(live) => {
                let r = routes.ok_or("Bf16Fallback WideMoeSchedule requires &mut Routes")?;
                let mut s = Self::new_with_live(cfg, scratch, r, rows, opts, live)?;
                s.exec_class = exec_class;
                Ok(s)
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn new_v2_with_slot_h(
        cfg: &MoeBlockConfig,
        scratch: Span,
        rows: u32,
        opts: WideMoeOptions,
        v2: V2Fp8WeightSpans,
        exec_class: MoeExecClass,
        max_slot_rows: u32,
    ) -> Result<Self, String> {
        Self::new_v2_as(cfg, scratch, rows, opts, v2, exec_class, v2_overlap()?, max_slot_rows)
    }

    /// [`Self::for_reading_with_slot_h`] without routes and with `overlap` given explicitly.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_v2_as(
        cfg: &MoeBlockConfig,
        scratch: Span,
        rows: u32,
        opts: WideMoeOptions,
        v2: V2Fp8WeightSpans,
        exec_class: MoeExecClass,
        overlap: bool,
        max_slot_rows: u32,
    ) -> Result<Self, String> {
        Self::new_v2_with_routes_as(
            cfg,
            scratch,
            None,
            rows,
            opts,
            v2,
            exec_class,
            overlap,
            max_slot_rows,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_v2_with_routes_as(
        cfg: &MoeBlockConfig,
        scratch: Span,
        routes: Option<&mut Routes>,
        rows: u32,
        opts: WideMoeOptions,
        v2: V2Fp8WeightSpans,
        exec_class: MoeExecClass,
        overlap: bool,
        max_slot_rows: u32,
    ) -> Result<Self, String> {
        Self::new_v2_with_routes_and_caps_as(
            cfg,
            scratch,
            routes,
            [u32::MAX, u32::MAX],
            rows,
            opts,
            v2,
            exec_class,
            overlap,
            max_slot_rows,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_v2_with_routes_and_caps_as(
        cfg: &MoeBlockConfig,
        scratch: Span,
        routes: Option<&mut Routes>,
        pair_caps: [u32; 2],
        rows: u32,
        opts: WideMoeOptions,
        v2: V2Fp8WeightSpans,
        exec_class: MoeExecClass,
        overlap: bool,
        max_slot_rows: u32,
    ) -> Result<Self, String> {
        let eff_slot_h = match exec_class {
            MoeExecClass::Reading => max_slot_rows,
            MoeExecClass::Writing => DEFAULT_PREFILL_SLOT_H,
        };
        let max_rows = max_rows(eff_slot_h);
        if rows == 0 || rows > max_rows {
            return Err(format!("WideMoeSchedule(V2) requires rows in 1..={max_rows}, got {rows}"));
        }
        let layout = Self::v2_layout(cfg, rows, opts, v2, overlap, eff_slot_h)?;
        Self::from_v2_layout(cfg, scratch, routes, pair_caps, rows, opts, v2, exec_class, layout)
    }

    fn v2_layout(
        cfg: &MoeBlockConfig, rows: u32, opts: WideMoeOptions, v2: V2Fp8WeightSpans,
        overlap: bool, eff_slot_h: u32,
    ) -> Result<V2ScratchLayout, String> {
        let bank_budget = match opts.storage {
            BankStorage::SramBDoubleBuffer { sram_arena } => (sram_arena.bytes() / 2).min(V2_SRAM_BANK_MAX_BYTES),
            BankStorage::HbmDoubleBuffer => V2_SRAM_BANK_MAX_BYTES,
        };
        V2ScratchLayout::plan_as(
            cfg,
            rows,
            opts.storage.wants_sram(),
            v2.d_exp_live,
            bank_budget,
            overlap,
            eff_slot_h,
        )
    }

    /// Try the shorter routed program inside the scratch already charged to the static tile.
    /// A failed optional layout or route reservation must never select static H64 or routed H32.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn for_narrow_read(
        cfg: &MoeBlockConfig, scratch: Span, routes: Option<&mut Routes>, caps: [u32; 2],
        rows: u32, opts: WideMoeOptions, v2: V2Fp8WeightSpans, slot_h: u32,
    ) -> Result<Self, String> {
        let original = || Self::for_reading_with_caps_and_slot_h(
            cfg, scratch, None, [0; 2], rows, opts, WideMoeBackend::V2Fp8(v2), slot_h,
        );
        if rows != 1024 || slot_h != DEFAULT_PREFILL_SLOT_H || routes.is_none()
            || !crate::decisions::v2_moe_pair_supports_compact(caps[0], caps[1], 64)
            || v2_overlap()?
        {
            return original();
        }
        let Ok(layout) = Self::v2_layout(cfg, rows, opts, v2, false, 64) else {
            return original();
        };
        let plan = layout.plan;
        if plan.paired || !plan.bank_in_sram || plan.slot_rows != 64 || layout.total_bytes > scratch.bytes() {
            return original();
        }
        let Ok(trial) = Self::from_v2_layout(
            cfg, scratch, routes, caps, rows, opts, v2, MoeExecClass::Reading, layout,
        ) else { return original() };
        let Some(compact) = trial.v2_compact else { return original() };
        // Staged windows execute individually. Other programs may chain the W1
        // results of every chunk, so charge all of those results together.
        let need = if compact.staged_routes.is_some() {
            layout.total_bytes
        } else {
            let Ok(bytes) = layout.chain_bytes() else { return original() };
            bytes
        };
        if crate::decisions::v2_moe_narrow_fits(rows, slot_h, plan.slot_rows, need, scratch.bytes()) {
            Ok(trial)
        } else {
            original()
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn from_v2_layout(
        cfg: &MoeBlockConfig, scratch: Span, routes: Option<&mut Routes>, pair_caps: [u32; 2],
        rows: u32, opts: WideMoeOptions, v2: V2Fp8WeightSpans, exec_class: MoeExecClass,
        v2_sc: V2ScratchLayout,
    ) -> Result<Self, String> {
        if scratch.bytes() < v2_sc.total_bytes {
            return Err(format!(
                "WideMoeSchedule(V2) scratch {} B < required {} B (T={rows})",
                scratch.bytes(),
                v2_sc.total_bytes
            ));
        }
        let v2_plan = v2_sc.plan;
        let hbm_slab = match v2_sc.hbm_banks_slab {
            Some(sl) => Some(sl.bind(scratch)?),
            None => None,
        };
        let banks = resolve_sram_pair(
            opts.storage,
            v2_plan.bank_bytes,
            v2_plan.bank_in_sram,
            hbm_slab,
            [ExpertSramUser::V2Bank0, ExpertSramUser::V2Bank1],
        )?
        .to_vec();

        let pair_ok = crate::decisions::v2_moe_pair_supports_compact(
            pair_caps[0],
            pair_caps[1],
            v2_plan.slot_rows,
        );
        let compact_cols = if routes.is_some()
            && pair_ok
            && rows >= super::plan_v2::V2_COMPACT_MIN_ROWS
            && !v2_plan.paired
        {
            super::plan_v2::v2_fp8_compact_col_tiles(
                v2_plan.slot_rows,
                v2_plan.w_exp,
                v2_plan.d_lat,
                v2_plan.d_exp_live,
                v2_plan.bank_in_sram,
            )
        } else {
            None
        };

        let compact_attempt = if let (Some(routes), Some([w1_cols, w2_cols])) = (routes, compact_cols)
        {
            let runs_pw = w1_cols + w2_cols;
            let words_pw = v2_plan
                .w_exp
                .checked_mul(runs_pw)
                .ok_or("V2 compact words_per_wave overflow")?;
            let max_waves_with_pre = crate::decisions::v2_moe_max_waves_per_dag(
                runs_pw,
                2,
                g2cf_proto::mme_indirect::COMPACT_MAX_RUNS,
            )
            .ok_or("V2 compact runs_per_wave exceeds run table")?;
            let max_waves_no_pre = crate::decisions::v2_moe_max_waves_per_dag(
                runs_pw,
                0,
                g2cf_proto::mme_indirect::COMPACT_MAX_RUNS,
            )
            .ok_or("V2 compact runs_per_wave exceeds run table")?;
            let total_route_words = crate::decisions::v2_moe_chunk_route_words(
                v2_plan.n_waves,
                v2_plan.w_exp,
                w1_cols,
                w2_cols,
            )
            .ok_or("V2 compact route words overflow")?;
            let raw_no_pre = (v2_plan.c_slots / v2_plan.w_exp).min(max_waves_no_pre).max(1);
            let staged_c_waves = if exec_class == MoeExecClass::Reading {
                crate::decisions::v2_moe_staged_chunk_waves(raw_no_pre, words_pw)
                    .filter(|&cw| v2_plan.n_waves >= 2 * cw)
            } else {
                None
            };
            if let Some(c_waves) = staged_c_waves {
                let max_chunk_words = crate::decisions::v2_moe_chunk_route_words(
                    c_waves,
                    v2_plan.w_exp,
                    w1_cols,
                    w2_cols,
                )
                .ok_or("V2 staged chunk route words overflow")?;
                if let (Ok(route_table_offset), Ok(staging_span)) = (
                    routes.trailing(0, max_chunk_words),
                    routes.staging(total_route_words),
                ) {
                    let route_storage =
                        routes.storage().map_err(|e| format!("routes.storage: {e}"))?;
                    if !route_table_offset.is_multiple_of(CACHE_LINE) {
                        return Err(format!(
                            "internal: V2 staged route_table_offset {route_table_offset} not cache-line aligned"
                        ));
                    }
                    let routed_span = route_storage
                        .subspan(route_table_offset, 4 * u64::from(max_chunk_words))
                        .map_err(|e| format!("V2 staged routed_span subspan: {e}"))?;
                    if routed_span.overlaps(staging_span) {
                        return Err("internal: V2 staged route window overlaps staging slab".into());
                    }
                    let eff_c_slots = c_waves * v2_plan.w_exp;
                    let n_eff_chunks = v2_plan.n_slots.div_ceil(eff_c_slots);
                    let mut subprogs = Vec::with_capacity(2 * n_eff_chunks as usize + 2);
                    subprogs.push(SubProg::V2Pre);
                    for ch in 0..n_eff_chunks {
                        let s0 = ch * eff_c_slots;
                        let s_cnt = eff_c_slots.min(v2_plan.n_slots - s0);
                        let w0 = s0 / v2_plan.w_exp;
                        let w_cnt = s_cnt / v2_plan.w_exp;
                        let word_off = crate::decisions::v2_moe_chunk_route_words(
                            w0,
                            v2_plan.w_exp,
                            w1_cols,
                            w2_cols,
                        )
                        .ok_or("V2 staged chunk route offset overflow")?;
                        let chunk_words = crate::decisions::v2_moe_chunk_route_words(
                            w_cnt,
                            v2_plan.w_exp,
                            w1_cols,
                            w2_cols,
                        )
                        .ok_or("V2 staged chunk route words overflow")?;
                        let copy_bytes = crate::decisions::v2_moe_staged_copy_bytes(
                            chunk_words,
                            max_chunk_words,
                        )
                        .ok_or("V2 staged copy_bytes alignment check failed")?;
                        subprogs.push(SubProg::V2RouteCopy { word_off, copy_bytes });
                        subprogs.push(SubProg::V2Chunk(V2ChunkPart {
                            s0,
                            s_cnt,
                            w0,
                            w_cnt,
                            with_pre: false,
                            with_post: false,
                        }));
                    }
                    subprogs.push(SubProg::V2Post);
                    Some((
                        Some(V2CompactPlan {
                            c_waves,
                            w1_cols,
                            w2_cols,
                            max_waves_per_dag: max_waves_no_pre,
                            total_route_words,
                            staged_routes: Some(staging_span),
                        }),
                        route_table_offset,
                        routed_span,
                        subprogs,
                    ))
                } else {
                    None
                }
            } else {
                let c_waves = (v2_plan.c_slots / v2_plan.w_exp).min(max_waves_with_pre).max(1);
                let eff_c_slots = c_waves * v2_plan.w_exp;
                let down = match cfg.latent_precision {
                    DensePrecision::Bf16 => count_bf16_nk_tiles(rows, cfg.dim, cfg.latent_dim)?,
                    DensePrecision::Fp8 => count_fp8_nk_tiles(rows, cfg.dim, cfg.latent_dim)?,
                };
                let before_plain = count_f32_nk_tiles(rows, cfg.dim, cfg.num_experts)? + down;
                if let Ok(route_table_offset) = routes.trailing(before_plain, total_route_words) {
                    let route_storage =
                        routes.storage().map_err(|e| format!("routes.storage: {e}"))?;
                    let routed_byte_off = route_table_offset + 4 * u64::from(before_plain);
                    if !routed_byte_off.is_multiple_of(CACHE_LINE) {
                        return Err(format!(
                            "internal: V2 routed_byte_off {routed_byte_off} not cache-line aligned"
                        ));
                    }
                    let routed_span = route_storage
                        .subspan(routed_byte_off, 4 * u64::from(total_route_words))
                        .map_err(|e| format!("V2 routed_span subspan: {e}"))?;

                    let n_eff_chunks = v2_plan.n_slots.div_ceil(eff_c_slots);
                    let mut subprogs = Vec::with_capacity(n_eff_chunks as usize + 1);
                    for ch in 0..n_eff_chunks {
                        let s0 = ch * eff_c_slots;
                        let s_cnt = eff_c_slots.min(v2_plan.n_slots - s0);
                        subprogs.push(SubProg::V2Chunk(V2ChunkPart {
                            s0,
                            s_cnt,
                            w0: s0 / v2_plan.w_exp,
                            w_cnt: s_cnt / v2_plan.w_exp,
                            with_pre: ch == 0,
                            with_post: false,
                        }));
                    }
                    subprogs.push(SubProg::V2Post);
                    Some((
                        Some(V2CompactPlan {
                            c_waves,
                            w1_cols,
                            w2_cols,
                            max_waves_per_dag: max_waves_with_pre,
                            total_route_words,
                            staged_routes: None,
                        }),
                        route_table_offset,
                        routed_span,
                        subprogs,
                    ))
                } else {
                    // Route arena is full: fall back cleanly to static Operation::Fp32 rather than
                    // failing mid-request compilation.
                    None
                }
            }
        } else {
            None
        };

        let (v2_compact, route_table_offset, routed_span, subprogs) = match compact_attempt {
            Some(built) => built,
            None => {
                let n_chunks = v2_plan.n_chunks();
                let mut subprogs =
                    Vec::with_capacity(n_chunks as usize + usize::from(n_chunks > 1));
                if v2_plan.paired {
                    subprogs.extend(paired_parts(&v2_plan).into_iter().map(SubProg::V2Paired));
                    subprogs.push(SubProg::V2PairedPost);
                } else {
                    for ch in 0..n_chunks {
                        let s0 = ch * v2_plan.c_slots;
                        let s_cnt = v2_plan.c_slots.min(v2_plan.n_slots - s0);
                        subprogs.push(SubProg::V2Chunk(V2ChunkPart {
                            s0,
                            s_cnt,
                            w0: s0 / v2_plan.w_exp,
                            w_cnt: s_cnt / v2_plan.w_exp,
                            with_pre: ch == 0,
                            with_post: n_chunks == 1,
                        }));
                    }
                    if n_chunks > 1 {
                        subprogs.push(SubProg::V2Post);
                    }
                }
                (None, 0, scratch, subprogs)
            }
        };

        // Populate legacy `plan`/`scratch_layout` fields with a benign placeholder matching rows
        // (never read when `self.v2.is_some()`, whose tiles may be wider than this layout goes).
        let placeholder_sc = WideMoeScratchLayout::plan(cfg, rows.min(MAX_WIDE_MOE_ROWS), false)?;
        let placeholder_plan = placeholder_sc.plan;
        Ok(Self {
            plan: placeholder_plan,
            scratch_layout: placeholder_sc,
            scratch,
            opts,
            exec_class,
            live: None,
            v2: Some((v2_plan, v2_sc, v2)),
            v2_compact,
            route_table_offset,
            routed_span,
            banks,
            shared_activation: None,
            routed_activation: [None; 2],
            subprogs,
        })
    }

    /// Whether this schedule selected routed V2 `CompactTrain::fp32_with_layout` programs.
    pub fn has_v2_compact(&self) -> bool {
        self.v2_compact.is_some()
    }

    /// Read-only view of the compact V2 route-words spans and layout for drained diagnostics.
    /// Returns `(source_span, active_window_if_staged, total_route_words, c_waves, w1_cols, w2_cols)`
    /// where `source_span` points to `staged_routes` when multi-chunk route staging is active or
    /// `routed_span` otherwise. Zero effect on normal execution.
    pub(crate) fn v2_compact_route_info(&self) -> Option<(Span, Option<Span>, u32, u32, u32, u32)> {
        let vc = self.v2_compact?;
        let src = vc.staged_routes.unwrap_or(self.routed_span);
        let active = vc.staged_routes.map(|_| self.routed_span);
        Some((src, active, vc.total_route_words, vc.c_waves, vc.w1_cols, vc.w2_cols))
    }

    /// The shared expert runs in a program without weight banks: neither with the only chunk nor
    /// beside paired ones.
    pub(crate) fn v2_posts_alone(&self) -> bool {
        self.v2.is_some_and(|(plan, ..)| !plan.paired) && !self.v2_is_single_chunk()
    }

    // TODO(proof #1217): only a separate post program may reclaim the rotating banks.
    pub(crate) fn with_shared_activation(mut self, space: Option<Span>) -> Result<Self, String> {
        if let Some(sp) = space {
            if !self.v2_posts_alone() {
                return Err("shared FFN activation overlaps a live bank or lacks a V2 schedule".into());
            }
            self.shared_activation = Some(sp);
        }
        Ok(self)
    }

    // TODO(proof #1217): both FP8 splits exclude all banks and each other, including
    // the W2 activation read a second time by the overflow correction.
    pub(crate) fn with_routed_activation(mut self, views: [Option<Span>; 2], banks: [Span; 2]) -> Result<Self, String> {
        let (_, sc, _) = self.v2.as_ref().ok_or("missing routed V2 plan")?;
        if !self.v2_is_single_chunk() || matches!(views, [Some(a), Some(b)] if a.overlaps(b)) {
            return Err("invalid joined V2 activation pair".into());
        }
        for (view, slice) in views.into_iter().zip([sc.a1_fp8, sc.s_a2]) {
            if let Some(sp) = view {
                if sp.bytes() != slice.bytes || banks.iter().any(|b| b.overlaps(sp)) {
                    return Err("invalid joined V2 activation window".into());
                }
            }
        }
        self.banks = banks.to_vec();
        self.routed_activation = views;
        Ok(self)
    }

    /// Returns true iff this schedule uses the V2 FP8-143 tiled-reuse backend.
    pub fn is_v2(&self) -> bool {
        self.v2.is_some()
    }

    /// Returns true iff sub-program `prog_idx` emits V2 `CompactTrain::fp32_with_layout` nodes.
    pub fn is_v2_compact_program(&self, prog_idx: usize) -> bool {
        self.v2_compact.is_some() && matches!(self.subprogs.get(prog_idx), Some(SubProg::V2Chunk(_)))
    }

    /// Returns true iff sub-program `prog_idx` is a pure 1-node compute eDMA route-staging copy.
    pub fn is_v2_edma_program(&self, prog_idx: usize) -> bool {
        matches!(self.subprogs.get(prog_idx), Some(SubProg::V2RouteCopy { .. }))
    }

    /// Returns true iff this V2 schedule fits in one single chunk (`n_chunks == 1`, all `T = 1..=8`)
    /// and can therefore be embedded directly into a whole-stage joined `PreparedDag`.
    pub fn v2_is_single_chunk(&self) -> bool {
        self.v2.is_some() && self.subprogs.len() == 1
    }

    /// Conservative upper bound on the number of DAG nodes emitted by [`Self::emit_v2_into_stage`]
    /// so stage builders stay strictly below `MAX_WINDOWED_NODES (4,096)`.
    pub fn v2_estimated_nodes(&self) -> usize {
        match self.v2 {
            Some((vp, _, _)) => {
                // pre (~6) + w1 waves (n_waves * (1 + w_exp)) + relu (1)
                // + w2 waves (n_waves * (1 + w_exp)) + post (~12).
                24 + 2 * (vp.n_waves as usize) * (1 + vp.w_exp as usize)
            }
            None => 0,
        }
    }

    /// Emits a single-chunk V2 FP8-143 Shortcut Latent MoE block directly into an existing
    /// whole-stage `nodes` vector using stage-uniform `input.stage_banks` and carrying
    /// `prev_bank_readers` WAR dependencies seamlessly across consecutive MoE blocks.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_v2_into_stage(
        &self,
        launcher: &dyn KernelLauncher,
        cfg: &MoeBlockConfig,
        w: &MoeWeightSpans,
        r_block_in: Span,
        r_post_mixer: Span,
        r_out: Span,
        input: &V2JoinedInput,
        prev_bank_readers: &mut [Vec<usize>; 2],
        nodes: &mut Vec<Node>,
    ) -> Result<V2JoinedOutput, String> {
        if r_post_mixer.overlaps(r_out) {
            return Err("WideMoeSchedule::emit_v2_into_stage requires disjoint r_post_mixer and r_out".into());
        }
        let Some((vp, _, _)) = self.v2 else {
            return Err("WideMoeSchedule::emit_v2_into_stage requires V2Fp8 backend".into());
        };
        let &[SubProg::V2Chunk(chunk @ V2ChunkPart { with_pre: true, with_post: true, .. })] =
            self.subprogs.as_slice()
        else {
            return Err(format!(
                "WideMoeSchedule::emit_v2_into_stage requires single-chunk V2 (got {} subprogs)",
                self.subprogs.len()
            ));
        };
        let b0 = input.stage_banks[0];
        let b1 = input.stage_banks[1];
        if b0.overlaps(b1)
            || self.routed_activation.iter().flatten().any(|&sp| b0.overlaps(sp) || b1.overlaps(sp))
            || b0.bytes() != b1.bytes()
            || b0.bytes() < vp.bank_bytes
            || !b0.bytes().is_multiple_of(256)
        {
            return Err(format!(
                "WideMoeSchedule::emit_v2_into_stage invalid stage_banks ({} B, {} B; need >= {} B, disjoint, 256B-aligned)",
                b0.bytes(),
                b1.bytes(),
                vp.bank_bytes
            ));
        }
        let residuals = [r_block_in, r_post_mixer, r_out];
        self.emit_v2_chunk(launcher, cfg, w, residuals, chunk, Some(input), prev_bank_readers, nodes)
    }

    /// Returns the reused bank spans for sub-program `prog_idx` (`&self.banks[..2]` for V2,
    /// two weight banks and activation for BF16 chains, empty for single waves).
    pub fn reuse_spans(&self, prog_idx: usize) -> &[Span] {
        match self.subprogs.get(prog_idx) {
            Some(SubProg::Chain { reuse, .. }) => reuse,
            Some(SubProg::V2Chunk(_) | SubProg::V2Paired(_)) => &self.banks[..2],
            _ => &[],
        }
    }

    /// Prepares sub-program `prog_idx` on `session` using the right compiler for its backend:
    /// `prepare_tiled_windows_reusing` + `with_tiled_reuse` for V2, or
    /// `prepare_tiled_mixed_pipeline` for the BF16 `CompactTrain` fallback.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_program(
        &self,
        session: &mut DagSession,
        kernels: &TableKernels<'_>,
        prog_idx: usize,
        cfg: &MoeBlockConfig,
        w: &MoeWeightSpans,
        r_block_in: Span,
        r_post_mixer: Span,
        r_out: Span,
    ) -> Result<PreparedDag, String> {
        self.prepare_program_as(session, kernels, prog_idx, cfg, w, r_block_in, r_post_mixer, r_out, false)
    }

    /// Diagnostic-only preparation reusing the exact V2 schedule from `place`/`split` onward with
    /// pre-uploaded `ids` and `rw_in` (skipping router GEMM and `NcRoute`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_forced_v2_program(
        &self,
        session: &mut DagSession,
        kernels: &TableKernels<'_>,
        prog_idx: usize,
        cfg: &MoeBlockConfig,
        w: &MoeWeightSpans,
        r_block_in: Span,
        r_post_mixer: Span,
        r_out: Span,
    ) -> Result<PreparedDag, String> {
        if !self.is_v2() {
            return Err("prepare_forced_v2_program requires a V2 schedule".into());
        }
        self.prepare_program_as(session, kernels, prog_idx, cfg, w, r_block_in, r_post_mixer, r_out, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_program_as(
        &self,
        session: &mut DagSession,
        kernels: &TableKernels<'_>,
        prog_idx: usize,
        cfg: &MoeBlockConfig,
        w: &MoeWeightSpans,
        r_block_in: Span,
        r_post_mixer: Span,
        r_out: Span,
        forced_routes: bool,
    ) -> Result<PreparedDag, String> {
        let reuse = self.reuse_spans(prog_idx);
        if self.is_v2_edma_program(prog_idx) {
            session
                .prepare(|b| {
                    let launcher = SessionLauncher { binder: b, kernels };
                    self.emit_program_as(prog_idx, &launcher, cfg, w, r_block_in, r_post_mixer, r_out, forced_routes)
                        .map_err(|e| -> Box<dyn std::error::Error> { e.into() })
                })
                .map_err(|e| format!("prepare route-copy sub-program {prog_idx}: {e}"))
        } else if (self.is_v2() && !self.is_v2_compact_program(prog_idx)) || self.plain_prompt(prog_idx) {
            session
                .prepare_tiled_windows_reusing(reuse, |b| {
                    let launcher = SessionLauncher { binder: b, kernels };
                    let nodes = self
                        .emit_program_as(prog_idx, &launcher, cfg, w, r_block_in, r_post_mixer, r_out, forced_routes)
                        .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
                    b.with_tiled_reuse(nodes, reuse)
                        .map_err(|e| -> Box<dyn std::error::Error> { format!("plain with_tiled_reuse: {e:?}").into() })
                })
                .map_err(|e| format!("prepare plain sub-program {prog_idx}: {e}"))
        } else {
            let v2_compact = self.is_v2_compact_program(prog_idx);
            session
                .prepare_tiled_mixed_pipeline_reusing(reuse, |b| {
                    let launcher = SessionLauncher { binder: b, kernels };
                    let nodes = self
                        .emit_program_as(prog_idx, &launcher, cfg, w, r_block_in, r_post_mixer, r_out, forced_routes)
                        .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
                    if v2_compact {
                        b.with_tiled_reuse(nodes, reuse)
                            .map_err(|e| -> Box<dyn std::error::Error> { format!("v2 compact with_tiled_reuse: {e:?}").into() })
                    } else {
                        Ok(nodes)
                    }
                })
                .map_err(|e| format!("prepare mixed sub-program {prog_idx}: {e}"))
        }
    }

    /// Builds the SSA-clean BF16 fallback sub-program schedule and reserves contiguous route words
    /// in `routes` for full uncompacted experts (`live = None`).
    pub(crate) fn new(
        cfg: &MoeBlockConfig,
        scratch: Span,
        routes: &mut Routes,
        rows: u32,
        opts: WideMoeOptions,
    ) -> Result<Self, String> {
        Self::new_with_live(cfg, scratch, routes, rows, opts, None)
    }

    /// Builds the SSA-clean BF16 fallback sub-program schedule with optional load-time
    /// dead-channel compaction (`live = Some(...)`).
    pub(crate) fn new_with_live(
        cfg: &MoeBlockConfig,
        scratch: Span,
        routes: &mut Routes,
        rows: u32,
        opts: WideMoeOptions,
        live: Option<LiveExpertSpans>,
    ) -> Result<Self, String> {
        if rows == 0 || rows > MAX_WIDE_MOE_ROWS {
            return Err(format!("WideMoeSchedule requires rows in 1..={MAX_WIDE_MOE_ROWS}, got {rows}"));
        }
        let d_exp_live = live.map(|l| l.d_exp_live);
        let sc = WideMoeScratchLayout::plan_with_live(cfg, rows, opts.storage.wants_sram(), d_exp_live)?;
        Self::from_bf16_layout(cfg, scratch, routes, sc, opts, live)
    }

    fn from_bf16_layout(
        cfg: &MoeBlockConfig,
        scratch: Span,
        routes: &mut Routes,
        sc: WideMoeScratchLayout,
        opts: WideMoeOptions,
        live: Option<LiveExpertSpans>,
    ) -> Result<Self, String> {
        let rows = sc.plan.rows;
        if scratch.bytes() < sc.total_bytes {
            return Err(format!(
                "WideMoeSchedule scratch {} B < required {} B (T={rows})",
                scratch.bytes(),
                sc.total_bytes
            ));
        }
        let plan = sc.plan;
        let hbm_slab = match sc.hbm_banks_slab {
            Some(sl) => Some(sl.bind(scratch)?),
            None => None,
        };
        let banks = resolve_banks(opts.storage, &plan, hbm_slab)?;

        let subprogs = build_subprogs(&plan);
        let (before_plain, behind_plain) = if plan.layout_mode == 0 {
            let down = match cfg.latent_precision {
                DensePrecision::Bf16 => count_bf16_nk_tiles(rows, cfg.dim, cfg.latent_dim)?,
                DensePrecision::Fp8 => count_fp8_nk_tiles(rows, cfg.dim, cfg.latent_dim)?,
            };
            let bp = count_f32_nk_tiles(rows, cfg.dim, cfg.num_experts)? + down;
            let last_has_post = matches!(
                subprogs.last(),
                Some(SubProg::Mode0 { with_post: true, .. })
            );
            let behind = if last_has_post {
                let up = match cfg.latent_precision {
                    DensePrecision::Bf16 => count_bf16_nk_tiles(rows, cfg.latent_dim, cfg.dim)?,
                    DensePrecision::Fp8 => count_fp8_nk_tiles(rows, cfg.latent_dim, cfg.dim)?,
                };
                let sh = match cfg.shared_precision {
                    DensePrecision::Bf16 => {
                        count_bf16_nk_tiles(rows, cfg.dim, cfg.shared_hidden_dim)?
                            + count_bf16_nk_tiles(rows, cfg.shared_hidden_dim, cfg.dim)?
                    }
                    DensePrecision::Fp8 => {
                        count_fp8_nk_tiles(rows, cfg.dim, cfg.shared_hidden_dim)?
                            + count_fp8_nk_tiles(rows, cfg.shared_hidden_dim, cfg.dim)?
                    }
                };
                up + sh
            } else {
                0
            };
            (bp, behind)
        } else if plan.whole_prompt() && live.is_none() && cfg.shared_precision == DensePrecision::Bf16 {
            // TODO(proof #1217): keep zero passthrough words before and after all live route words, including packed lowering.
            (super::prompt_train::PLAIN_MARGIN, super::prompt_train::PLAIN_MARGIN)
        } else {
            // Mode 1 puts plain pre/post GEMMs in separate non-Compact sub-programs -> 0 plain
            // MME descriptors inside any CompactTrain sub-program!
            (0, 0)
        };

        let routed_words = plan.total_route_words();
        let route_table_offset = routes
            .around(before_plain, routed_words, behind_plain)
            .map_err(|err| {
                format!("Routes::around({before_plain}, {routed_words}, {behind_plain}): {err}")
            })?;
        let route_storage = routes.storage().map_err(|err| format!("routes.storage: {err}"))?;
        let routed_byte_off = route_table_offset + 4 * u64::from(before_plain);
        if !routed_byte_off.is_multiple_of(CACHE_LINE) {
            return Err(format!(
                "internal: routed_byte_off {routed_byte_off} not cache-line aligned"
            ));
        }
        let routed_span = route_storage
            .subspan(routed_byte_off, 4 * u64::from(routed_words))
            .map_err(|err| format!("routed_span subspan: {err}"))?;

        Ok(Self {
            plan,
            scratch_layout: sc,
            scratch,
            opts,
            exec_class: MoeExecClass::Reading,
            live,
            v2: None,
            v2_compact: None,
            route_table_offset,
            routed_span,
            banks,
            shared_activation: None,
            routed_activation: [None; 2],
            subprogs,
        })
    }

    pub fn program_count(&self) -> usize {
        self.subprogs.len()
    }
}
