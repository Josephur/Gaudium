//! Plans and prepares the programs of the drafter.
//!
//! Eliminates per-cycle MTP host prepare (~7.5 ms across 40 DAGs + 8 eDMAs), inter-depth H2D/D2H
//! copies (~1.9 ms), and FP32 logits downloads + host argmax (~3.7 ms) by:
//! 1. Replacing the two pitched eDMAs (`[e_n, h_n] -> cat`) with `direct_row_cat_gaudi2.o` inside
//!    the compute DAG (0 eDMAs, 0 DAG breaks).
//! 2. Skipping unused final-layer `Bf16Add + emit_mtp_moe + mtp.norm` during `Prime` (when only
//!    MTP's Sparse MQA KV/indexer cache is populated).
//! 3. Running `BF16 LM head -> ga_argmax_gaudi2.o` on-card inside each draft depth and feeding
//!    `(s_tok_out[d], s_h_carry[d & 1])` directly into depth `d + 1` in HBM across ONE
//!    `DagSession::run_sequence`, downloading only 384 bytes (3 picked `i32` draft tokens) at end!

use super::mtp::{
    CachedMtpProgram, MtpCtrlLayout, MtpDecodeUnit, MtpProgramCtrl, MtpProgramKey, MtpProgramKind,
    PlannedMtpProgram, MTP_CACHE_MAX_DEPTH,
};
use super::mtp_prime::{plan_mtp_prime_only_dag, MtpPrimeCtrlLayout};
use super::mtp_step::{emit_one_mtp_step_into, MtpStepOutput};
use super::stage_compile::ProbeLauncher;
use super::stage_plan::{JoinedNodeGroup, PinnedLauncher};
use crate::engine::direct_abi::Pinned;
use crate::engine::direct_experts::routes::Routes;
use crate::engine::nemochonk::cards::decode_stage_join::StageOrder;
use crate::engine::nemochonk::cards::direct_stage::{BankLauncher, KernelBank};
use crate::engine::nemochonk::cards::stage_loader::StageArenaPlan;
use crate::engine::nemochonk::cards::window_fit::{Admission, PrepareError};
use crate::engine::nemochonk::experts::moe::MtpMoeConfig;
use crate::engine::nemochonk::experts::weights::{
    MtpMoeWeightSpans, V2Fp8MtpWeightsPlan, V2Fp8WeightSpans,
};
use crate::engine::nemochonk::experts::wide::{BankStorage, WideMoeOptions, WideMtpSchedule};
use crate::engine::nemochonk::sparse::DsaGeometry;
use crate::engine::nemochonk::spec::NemoChonkSpec;
use crate::engine::nemochonk::state::BoundLaneState;
use g2cf_exec::arena::{Span, CACHE_LINE};
use g2cf_exec::packets::dag::Node;
use g2cf_exec::runtime::dag::DagSession;
use g2cf_exec::tpc::KernelSpec;
use std::collections::BTreeSet;

/// All units have the same binder ownership and staged kernels. Rebuilding a
/// multi-depth chain per program would bind thousands of identical launches.
#[derive(Default)]
pub(super) struct BoundProducts(Option<Vec<MtpDecodeUnit>>);

impl BoundProducts {
    // TODO(rusty-bends-overhaul): consume a bound group exactly once, with the same count and scratch spans as discovery.
    pub(super) fn take(
        &mut self,
        count: usize,
        idx: usize,
        reuse: &[Span],
        build: impl FnOnce() -> Result<Vec<MtpDecodeUnit>, String>,
    ) -> Result<Vec<Node>, String> {
        let units = match &mut self.0 {
            Some(units) => units,
            None => self.0.insert(build()?),
        };
        if units.len() != count {
            return Err("MTP program count changed after probing".into());
        }
        match units.get_mut(idx) {
            Some(MtpDecodeUnit::Plain(g)) if g.reuse == reuse && !g.nodes.is_empty() => {
                Ok(std::mem::take(&mut g.nodes))
            }
            _ => Err(format!("MTP unit {idx} changed or was already consumed")),
        }
    }
}

pub(super) fn lower_products(
    launcher: &dyn PinnedLauncher,
    arena: &StageArenaPlan,
    base: Span,
    units: Vec<MtpDecodeUnit>,
) -> Result<Vec<MtpDecodeUnit>, String> {
    lower_products_for(launcher, arena, base, units, false)
}

fn lower_products_for(
    launcher: &dyn PinnedLauncher,
    arena: &StageArenaPlan,
    base: Span,
    units: Vec<MtpDecodeUnit>,
    draft: bool,
) -> Result<Vec<MtpDecodeUnit>, String> {
    let Some(p) = &arena.packed else { return Ok(units) };
    let mut out = Vec::new();
    for u in units {
        match u {
            MtpDecodeUnit::Plain(g) => {
                let groups = if draft {
                    p.lower(launcher, base, g, None)?
                } else {
                    p.lower_panels(launcher, base, g)?
                };
                out.extend(groups.into_iter().map(MtpDecodeUnit::Plain));
            }
            MtpDecodeUnit::WideMtp { .. } if arena.formats.lbf16_drafter => {
                return Err("LBF16 requires inline MTP experts".into());
            }
            other => out.push(other),
        }
    }
    Ok(out)
}

/// Plans a cached MTP program (`Prime`, `PrimeBatch`, `PrimeFromHbm`, or unified single-DAG
/// `DraftChain`) without touching a card (standard BF16/file-format MTP experts).
#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) fn plan_cached_mtp_program<L: PinnedLauncher>(
    launcher: &L,
    spec: &NemoChonkSpec,
    arena: &StageArenaPlan,
    arena_base: Span,
    sram_arena: Option<Span>,
    mtp_scales_normal: &[[bool; 2]],
    bound_lane: &BoundLaneState,
    mtp_geom: DsaGeometry,
    mtp_moe_cfgs: &[MtpMoeConfig],
    key: MtpProgramKey,
    use_wide_moe: bool,
    is_identity_map: bool,
    on_pinned: impl FnMut(&Pinned) -> Result<(), String>,
) -> Result<PlannedMtpProgram, String> {
    plan_cached_mtp_program_with_v2(
        launcher,
        spec,
        arena,
        arena_base,
        sram_arena,
        mtp_scales_normal,
        &[],
        bound_lane,
        mtp_geom,
        mtp_moe_cfgs,
        key,
        use_wide_moe,
        is_identity_map,
        on_pinned,
    )
}

/// Plans a cached MTP program (`Prime`, `PrimeBatch`, `PrimeFromHbm`, or unified single-DAG
/// `DraftChain`), optionally binding V2 FP8-143 living-row MTP experts (`mtp_v2_weights`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_cached_mtp_program_with_v2<L: PinnedLauncher>(
    launcher: &L,
    spec: &NemoChonkSpec,
    arena: &StageArenaPlan,
    arena_base: Span,
    sram_arena: Option<Span>,
    mtp_scales_normal: &[[bool; 2]],
    mtp_v2_weights: &[(MtpMoeWeightSpans, V2Fp8WeightSpans)],
    bound_lane: &BoundLaneState,
    mtp_geom: DsaGeometry,
    mtp_moe_cfgs: &[MtpMoeConfig],
    key: MtpProgramKey,
    use_wide_moe: bool,
    is_identity_map: bool,
    mut on_pinned: impl FnMut(&Pinned) -> Result<(), String>,
) -> Result<PlannedMtpProgram, String> {
    if !mtp_v2_weights.is_empty() {
        let n_layers = arena.mtp.as_ref().map_or(0, |(_, mp)| mp.layers.len());
        if mtp_v2_weights.len() != n_layers {
            return Err(format!(
                "plan_cached_mtp_program_with_v2: mtp_v2_weights len {} != MTP layers {n_layers}",
                mtp_v2_weights.len()
            ));
        }
    }
    let scratch_base = arena.scratch.bind(arena_base)?;
    let d = spec.dim as u32;
    let mut units: Vec<MtpDecodeUnit> = Vec::new();
    let mut nodes: Vec<Node> = Vec::new();
    let mut reuse: Vec<Span> = Vec::new();
    let mut seen: BTreeSet<(u64, u64)> = BTreeSet::new();

    let ctrl_out = match key.kind {
        MtpProgramKind::PrimeBatch { rows } => {
            if rows == 0 {
                return Err("MTP PrimeBatch rows must be >= 1".into());
            }
            if key.ctx_bucket != 0 {
                return Err(format!(
                    "MTP PrimeBatch requires ctx_bucket == 0, got {}",
                    key.ctx_bucket
                ));
            }
            let prime_ctrl = MtpPrimeCtrlLayout::allocate_batch(scratch_base, d, rows)?;
            let (pnodes, preuse) = plan_mtp_prime_only_dag(
                launcher,
                spec,
                arena,
                arena_base,
                bound_lane,
                mtp_geom,
                &prime_ctrl,
                &mut on_pinned,
            )?;
            nodes = pnodes;
            reuse = preuse;
            MtpProgramCtrl::PrimeOnly(prime_ctrl)
        }
        MtpProgramKind::PrimeFromHbm {
            masked,
            rows,
            h_in_addr,
            work_base_addr,
        } => {
            if rows == 0 {
                return Err("MTP PrimeFromHbm rows must be >= 1".into());
            }
            if key.ctx_bucket != 0 {
                return Err(format!(
                    "MTP PrimeFromHbm requires ctx_bucket == 0, got {}",
                    key.ctx_bucket
                ));
            }
            let mut prime_ctrl = MtpPrimeCtrlLayout::allocate_from_hbm(
                scratch_base,
                d,
                rows,
                h_in_addr,
                work_base_addr,
            )?;
            prime_ctrl.masked = masked;
            let mut work = super::super::direct_stage::ScratchBump::new(prime_ctrl.work_base);
            let mut commits = Vec::new();
            let mut staged;
            let bound_lane = if prime_ctrl.masked {
                // TODO(rusty-bends-overhaul): the masked prime writes only scratch until the
                // two producers finish. A commit covers exactly the shifted prompt tokens.
                let control = prime_ctrl.upload_slab.subspan(prime_ctrl.cur_off as u64, 12).map_err(|e| e.to_string())?;
                staged = bound_lane.clone();
                let layer = staged.mtp.first_mut().ok_or("missing MTP cache")?;
                let (cache, idx, kv) = super::super::prefill_cache::stage_cache(&mut work, layer.cache, prime_ctrl.rows, control)?;
                layer.cache = cache;
                commits.extend(idx);
                commits.extend(kv);
                &staged
            } else {
                bound_lane
            };
            if masked {
                prime_ctrl.work_base = work.remaining_span()?;
            }
            let (pnodes, preuse) = plan_mtp_prime_only_dag(
                launcher,
                spec,
                arena,
                arena_base,
                bound_lane,
                mtp_geom,
                &prime_ctrl,
                &mut on_pinned,
            )?;
            if masked {
                units.push(MtpDecodeUnit::Plain(JoinedNodeGroup {
                    nodes: pnodes, reuse: preuse, block_count: 1,
                }));
                super::indexer::append_dsa_steps_dataflow(launcher, &commits, &[], &[], &mut nodes, &mut on_pinned)?;
            } else {
                nodes = pnodes;
                reuse = preuse;
            }
            MtpProgramCtrl::PrimeOnly(prime_ctrl)
        }
        MtpProgramKind::Prime { rows } => {
            if rows == 0 || rows > MTP_CACHE_MAX_DEPTH {
                return Err(format!("MTP Prime rows {rows} outside 1..={MTP_CACHE_MAX_DEPTH}"));
            }
            let ctrl = MtpCtrlLayout::allocate(scratch_base, d)?;
            let s_toks = ctrl
                .s_prime_toks
                .subspan(0, u64::from(rows) * 4)
                .map_err(|e| format!("mtp prime toks subspan: {e}"))?;
            let s_h_in = ctrl
                .s_prime_h_in
                .subspan(0, u64::from(rows) * u64::from(d) * 2)
                .map_err(|e| format!("mtp prime h subspan: {e}"))?;
            let _ = emit_one_mtp_step_into(
                launcher,
                spec,
                arena,
                arena_base,
                sram_arena,
                mtp_scales_normal,
                mtp_v2_weights,
                bound_lane,
                mtp_geom,
                mtp_moe_cfgs,
                ctrl.work_base,
                rows,
                key.ctx_bucket,
                s_toks,
                s_h_in,
                ctrl.s_prime_cur_4,
                None,
                None,
                MtpStepOutput::PrimeOnly,
                use_wide_moe,
                &mut units,
                &mut nodes,
                &mut reuse,
                &mut seen,
                &mut on_pinned,
            )?;
            MtpProgramCtrl::Standard(ctrl)
        }
        MtpProgramKind::DraftChain {
            depth,
            head_mode,
            searched,
        } => {
            if depth == 0 || depth > MTP_CACHE_MAX_DEPTH {
                return Err(format!("MTP DraftChain depth {depth} outside 1..={MTP_CACHE_MAX_DEPTH}"));
            }
            let ctrl = MtpCtrlLayout::allocate(scratch_base, d)?;
            let single_dag_inline =
                sram_arena.is_some() || !mtp_v2_weights.is_empty() || !use_wide_moe;
            let per_step = (ctrl.work_base.bytes() / u64::from(depth)) & !(CACHE_LINE - 1);
            let mut prev_tok_tail: Option<usize> = None;
            let mut prev_h_tail: Option<usize> = None;
            for step_d in 0..(depth as usize) {
                let s_tok_in = if step_d == 0 {
                    ctrl.s_draft_tok0
                } else {
                    ctrl.s_draft_tok_out[step_d - 1]
                };
                let s_h_in = if step_d == 0 {
                    ctrl.s_draft_h0
                } else {
                    ctrl.s_h_carry[step_d - 1]
                };
                let s_h_out = ctrl.s_h_carry[step_d];
                let s_tok_out = ctrl.s_draft_tok_out[step_d];
                let step_work = if single_dag_inline {
                    ctrl.work_base
                        .subspan(u64::from(step_d as u32) * per_step, per_step)
                        .map_err(|e| format!("MTP step_work[{step_d}]: {e}"))?
                } else {
                    ctrl.work_base
                };
                let (tt, ht) = emit_one_mtp_step_into(
                    launcher,
                    spec,
                    arena,
                    arena_base,
                    sram_arena,
                    mtp_scales_normal,
                    mtp_v2_weights,
                    bound_lane,
                    mtp_geom,
                    mtp_moe_cfgs,
                    step_work,
                    1,
                    key.ctx_bucket,
                    s_tok_in,
                    s_h_in,
                    ctrl.s_draft_cur_4[step_d],
                    prev_tok_tail,
                    prev_h_tail,
                    MtpStepOutput::DraftSample {
                        s_h_out,
                        s_tok_out,
                        s_samp_ctrl: ctrl.s_draft_samp_ctrl,
                        s_recent: ctrl.s_draft_recent,
                        head_mode,
                        step_off: step_d as u32,
                        searched,
                        is_identity_map,
                    },
                    use_wide_moe,
                    &mut units,
                    &mut nodes,
                    &mut reuse,
                    &mut seen,
                    &mut on_pinned,
                )?;
                if single_dag_inline {
                    prev_tok_tail = tt;
                    prev_h_tail = ht;
                } else {
                    if !nodes.is_empty() {
                        units.push(MtpDecodeUnit::Plain(JoinedNodeGroup {
                            nodes: std::mem::take(&mut nodes),
                            reuse: std::mem::take(&mut reuse),
                            block_count: 1,
                        }));
                        seen.clear();
                    }
                    prev_tok_tail = None;
                    prev_h_tail = None;
                }
            }
            MtpProgramCtrl::Standard(ctrl)
        }
        MtpProgramKind::BatchDraftChain(_) => {
            return Err("BatchDraftChain must be planned via plan_cached_mtp_batch_program".into());
        }
    };

    if !nodes.is_empty() {
        units.push(MtpDecodeUnit::Plain(JoinedNodeGroup {
            nodes,
            reuse,
            block_count: 1,
        }));
    }

    let units = lower_products_for(launcher, arena, arena_base, units, matches!(key.kind, MtpProgramKind::DraftChain { .. }))?;
    Ok(PlannedMtpProgram { ctrl: ctrl_out, units })
}

/// Binds the FP8 experts of every drafter layer to the stage's memory. Empty without such experts.
// TODO(rusty-bends-overhaul): one plan per drafter layer, each inside its layer's expert slice.
pub(super) fn bind_mtp_v2(
    arena: &StageArenaPlan,
    arena_base: Span,
    mtp_v2_plans: &[V2Fp8MtpWeightsPlan],
) -> Result<Vec<(MtpMoeWeightSpans, V2Fp8WeightSpans)>, String> {
    if mtp_v2_plans.is_empty() {
        return Ok(Vec::new());
    }
    let (msl, mp) = arena.mtp.as_ref().ok_or("FP8 drafter experts without a drafter on this stage")?;
    if mtp_v2_plans.len() != mp.layers.len() {
        return Err(format!(
            "FP8 drafter experts for {} layers, the drafter has {}",
            mtp_v2_plans.len(),
            mp.layers.len()
        ));
    }
    let mtp_base = msl.bind(arena_base)?;
    let mut bound = Vec::with_capacity(mtp_v2_plans.len());
    for ((l_slice, l_plan), v2_plan) in mp.layers.iter().zip(mtp_v2_plans) {
        let moe_span = l_plan.moe_slice.bind(l_slice.bind(mtp_base)?)?;
        bound.push(v2_plan.bind(moe_span)?);
    }
    Ok(bound)
}

/// Compiles and caches one MTP program (`Prime` or single-DAG `DraftChain`) into `PreparedDag`s.
#[allow(clippy::too_many_arguments)]
pub(in crate::engine::nemochonk::cards) fn compile_cached_mtp_program(
    session: &mut DagSession,
    admission: Admission,
    order: StageOrder,
    bank: &mut KernelBank,
    mut routes: Option<&mut Routes>,
    sram_arena: Option<Span>,
    mtp_scales_normal: &[[bool; 2]],
    mtp_v2_plans: &[V2Fp8MtpWeightsPlan],
    spec: &NemoChonkSpec,
    arena: &StageArenaPlan,
    arena_base: Span,
    bound_lane: &BoundLaneState,
    mtp_geom: DsaGeometry,
    mtp_moe_cfgs: &[MtpMoeConfig],
    key: MtpProgramKey,
    is_identity_map: bool,
) -> Result<CachedMtpProgram, PrepareError> {
    enum MtpCompileUnit {
        Plain {
            unit_idx: usize,
            reuse: Vec<Span>,
        },
        WideMtp {
            layer_idx: usize,
            rows: u32,
            x_block_in: Span,
            x_post_attn: Span,
            x_out: Span,
            scratch: Span,
        },
    }

    let use_wide_moe = routes.is_some();
    let mtp_v2_weights = bind_mtp_v2(arena, arena_base, mtp_v2_plans)?;
    // Pass 1: discover required Pinned kernels + unit sequence without submitting.
    let mut to_stage: Vec<(&'static str, KernelSpec<'static>)> = Vec::new();
    let mut staged_seen: BTreeSet<&'static str> = BTreeSet::new();
    let mut compile_units: Vec<MtpCompileUnit> = Vec::new();

    let ctrl_out = {
        let probe = ProbeLauncher::new()?;
        let planned = plan_cached_mtp_program_with_v2(
            &probe,
            spec,
            arena,
            arena_base,
            sram_arena,
            mtp_scales_normal,
            &mtp_v2_weights,
            bound_lane,
            mtp_geom,
            mtp_moe_cfgs,
            key,
            use_wide_moe,
            is_identity_map,
            |pin| {
                if staged_seen.insert(pin.file) {
                    to_stage.push((pin.file, pin.spec));
                }
                Ok(())
            },
        )?;
        for (ui, u) in planned.units.into_iter().enumerate() {
            match u {
                MtpDecodeUnit::Plain(g) => {
                    compile_units.push(MtpCompileUnit::Plain {
                        unit_idx: ui,
                        reuse: g.reuse,
                    });
                }
                MtpDecodeUnit::WideMtp {
                    layer_idx,
                    rows,
                    x_block_in,
                    x_post_attn,
                    x_out,
                    scratch,
                } => {
                    compile_units.push(MtpCompileUnit::WideMtp {
                        layer_idx,
                        rows,
                        x_block_in,
                        x_post_attn,
                        x_out,
                        scratch,
                    });
                }
            }
        }
        planned.ctrl
    };

    admission.check(matches!(compile_units.as_slice(), [MtpCompileUnit::Plain { .. }]))?;
    for (file, kspec) in to_stage {
        bank.stage_for_program(session, file, &kspec)?;
    }

    let bank_ref: &KernelBank = bank;
    let mut products = BoundProducts::default();
    let mut dags = Vec::with_capacity(compile_units.len());
    for cu in &compile_units {
        match cu {
            MtpCompileUnit::Plain { unit_idx, reuse } => {
                let ui = *unit_idx;
                let mut bound = false;
                let dag = session
                    .prepare_tiled_windows_reusing(reuse, |b| {
                        let launcher = BankLauncher { binder: b, bank: bank_ref };
                        let nodes = products.take(compile_units.len(), ui, reuse, || plan_cached_mtp_program_with_v2(
                            &launcher,
                            spec,
                            arena,
                            arena_base,
                            sram_arena,
                            mtp_scales_normal,
                            &mtp_v2_weights,
                            bound_lane,
                            mtp_geom,
                            mtp_moe_cfgs,
                            key,
                            use_wide_moe,
                            is_identity_map,
                            |_| Ok(()),
                        ).map(|p| p.units))?;
                        let nodes = b.with_tiled_reuse(nodes, reuse)?;
                        let nodes = order.for_mtp().issue(nodes)?;
                        bound = true;
                        Ok(nodes)
                    })
                    .map_err(|e| {
                        for d in dags.drain(..) {
                            let _ = session.release(d);
                        }
                        admission.refused(bound, e, &format!("prepare cached MTP {:?} plain unit {ui}", key.kind))
                    })?;
                dags.push(dag);
            }
            &MtpCompileUnit::WideMtp {
                layer_idx,
                rows,
                x_block_in,
                x_post_attn,
                x_out,
                scratch,
            } => {
                let (msl, mp) = arena
                    .mtp
                    .as_ref()
                    .ok_or("compile_cached_mtp_program missing MTP weights")?;
                let mw = mp.bind(msl.bind(arena_base)?).map_err(|e| {
                    for d in dags.drain(..) {
                        let _ = session.release(d);
                    }
                    e
                })?;
                let lw = &mw.layers[layer_idx];
                let m_cfg = &mtp_moe_cfgs[layer_idx];
                let scales_normal = mtp_scales_normal
                    .get(layer_idx)
                    .copied()
                    .unwrap_or([false, false]);
                let r = routes
                    .as_deref_mut()
                    .ok_or_else(|| "internal: WideMtp unit without Routes".to_string())?;
                let sched = WideMtpSchedule::new(
                    m_cfg,
                    scratch,
                    r,
                    rows,
                    WideMoeOptions {
                        storage: BankStorage::HbmDoubleBuffer,
                        scales_normal,
                    },
                )
                .map_err(|e| {
                    for d in dags.drain(..) {
                        let _ = session.release(d);
                    }
                    format!("WideMtpSchedule::new layer {layer_idx} T={rows}: {e}")
                })?;
                for pi in 0..sched.program_count() {
                    let dag = session
                        .prepare_tiled_mixed_pipeline(|b| {
                            let launcher = BankLauncher { binder: b, bank: bank_ref };
                            sched
                                .emit_program(
                                    pi,
                                    &launcher,
                                    m_cfg,
                                    &lw.moe,
                                    x_block_in,
                                    x_post_attn,
                                    x_out,
                                )
                                .map_err(|e| -> Box<dyn std::error::Error> { e.into() })
                        })
                        .map_err(|e| {
                            for d in dags.drain(..) {
                                let _ = session.release(d);
                            }
                            PrepareError::released(format!(
                                "prepare cached WideMtp layer {layer_idx} T={rows} p={pi}/{}: {e}",
                                sched.program_count()
                            ))
                        })?;
                    if let Err(e) = session.verify_program(&dag) {
                        let _ = session.release(dag);
                        for d in dags.drain(..) {
                            let _ = session.release(d);
                        }
                        return Err(format!(
                            "verify cached WideMtp layer {layer_idx} T={rows} p={pi}: {e}"
                        ).into());
                    }
                    dags.push(dag);
                }
            }
        }
    }

    Ok(CachedMtpProgram {
        ctrl: ctrl_out,
        dags,
    })
}
