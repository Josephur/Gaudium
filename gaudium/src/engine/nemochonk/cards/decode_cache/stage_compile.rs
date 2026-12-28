//! Prepares the planned programs of a stage.

use super::ctrl::{CachedStageProgram, DecodeProgramKey};
use super::stage_plan::{plan_joined_stage_decode, PinnedLauncher, StageDecodeUnit};
use super::wide_moe::{open_wide_moe_schedule, prepare_wide_moe_program};
use crate::engine::direct_abi::Pinned;
use crate::engine::direct_experts::routes::Routes;
use crate::engine::nemochonk::cards::direct_stage::{BankLauncher, KernelBank};
use crate::engine::nemochonk::cards::stage_loader::{FfnWeightsPlan, StageArenaPlan};
use crate::engine::nemochonk::experts::dense::DenseFfnConfig;
use crate::engine::nemochonk::experts::direct_kernels::{KernelLauncher, K};
use crate::engine::nemochonk::experts::moe::MoeBlockConfig;
use crate::engine::nemochonk::experts::weights::V2Fp8WeightsPlan;
use crate::engine::nemochonk::recurrent::GdpGeometry;
use crate::engine::nemochonk::sparse::DsaGeometry;
use crate::engine::nemochonk::spec::NemoChonkSpec;
use crate::engine::nemochonk::state::BoundLaneState;
use g2cf_exec::arena::{Span, CACHE_LINE};
use g2cf_exec::runtime::dag::{DagSession, PreparedDag};
use g2cf_exec::tpc::{IndexSpace, Launch, Tensor};
use std::collections::{BTreeMap, BTreeSet};

/// Span-and-kernel discovery launcher used strictly by the offline probe pass (never submitted).
pub(in crate::engine::nemochonk::cards) struct ProbeLauncher(Launch);

impl ProbeLauncher {
    pub(in crate::engine::nemochonk::cards) fn new() -> Result<Self, String> {
        dummy_launch().map(Self)
    }
}

impl KernelLauncher for ProbeLauncher {
    fn launch(
        &self,
        _k: K,
        _v: &[(Span, &[u32])],
        _sc: &[u32],
        _sp: IndexSpace,
    ) -> Result<Launch, String> {
        Ok(self.0.clone())
    }
}
impl PinnedLauncher for ProbeLauncher {
    fn launch_pinned(&self, _p: &Pinned, _t: &[Tensor], _sc: &[u32]) -> Result<Launch, String> {
        Ok(self.0.clone())
    }
}

/// Compiles a [`CachedStageProgram`] on a live [`DagSession`] (pre-staging any needed GDP/DSA
/// kernels first, then compiling each joined plain block group, unified routed `WideMoeSchedule`,
/// and optional head chunk into `PreparedDag`s).
#[allow(clippy::too_many_arguments, dead_code)]
pub(in crate::engine::nemochonk::cards) fn compile_cached_stage_program(
    session: &mut DagSession,
    bank: &mut KernelBank,
    mut routes: Option<&mut Routes>,
    sram_arena: Option<Span>,
    moe_scales_normal: &BTreeMap<usize, [bool; 2]>,
    moe_v2_plans: &BTreeMap<usize, V2Fp8WeightsPlan>,
    spec: &NemoChonkSpec,
    arena: &StageArenaPlan,
    arena_base: Span,
    bound_lane: &BoundLaneState,
    gdp_geom: GdpGeometry,
    dsa_geom: DsaGeometry,
    dense_cfgs: &BTreeMap<usize, DenseFfnConfig>,
    moe_cfgs: &BTreeMap<usize, MoeBlockConfig>,
    gdp_index_of_block: &BTreeMap<usize, usize>,
    sparse_index_of_block: &BTreeMap<usize, usize>,
    key: DecodeProgramKey,
) -> Result<CachedStageProgram, String> {
    enum CompileUnit {
        Plain {
            unit_idx: usize,
            reuse: Vec<Span>,
        },
        WideMoe {
            stage_block_idx: usize,
            block_idx: usize,
            r_block_in: Span,
            r_post_mixer: Span,
            r_out: Span,
            scratch: Span,
        },
    }

    let use_wide_moe = routes.is_some() || !moe_v2_plans.is_empty();
    // 1. Single span-and-kernel discovery pass: discovers all pinned GDP/DSA kernels to stage,
    //    exact unit sequence, per-plain-unit reuse spans, head chunk count, and control slab layout.
    let mut to_stage: Vec<(String, g2cf_exec::tpc::KernelSpec<'static>)> = Vec::new();
    let mut seen_files: BTreeSet<String> = BTreeSet::new();
    let mut compile_units: Vec<CompileUnit> = Vec::new();
    let mut total_nodes = 0usize;

    let (ctrl_out, head_hfinal, head_logits, head_count) = {
        let planned = plan_joined_stage_decode(
            &ProbeLauncher::new()?,
            spec,
            arena,
            arena_base,
            bound_lane,
            gdp_geom,
            dsa_geom,
            dense_cfgs,
            moe_cfgs,
            gdp_index_of_block,
            sparse_index_of_block,
            key,
            use_wide_moe,
            |p| {
                if seen_files.insert(p.file.to_owned()) {
                    to_stage.push((p.file.to_owned(), p.spec));
                }
                Ok(())
            },
        )?;
        for (ui, u) in planned.units.into_iter().enumerate() {
            match u {
                StageDecodeUnit::Plain(g) => {
                    total_nodes += g.nodes.len();
                    compile_units.push(CompileUnit::Plain {
                        unit_idx: ui,
                        reuse: g.reuse,
                    });
                }
                StageDecodeUnit::WideMoe {
                    stage_block_idx,
                    block_idx,
                    r_block_in,
                    r_post_mixer,
                    r_out,
                    scratch,
                } => {
                    compile_units.push(CompileUnit::WideMoe {
                        stage_block_idx,
                        block_idx,
                        r_block_in,
                        r_post_mixer,
                        r_out,
                        scratch,
                    });
                }
            }
        }
        for c in &planned.head_chunks {
            total_nodes += c.len();
        }
        (
            planned.ctrl,
            planned.head_hfinal,
            planned.head_logits,
            planned.head_chunks.len(),
        )
    };
    for (file, kspec) in to_stage {
        bank.ensure_staged(session, &file, &kspec)?;
    }

    let joined_groups = compile_units.len();
    let mut dags: Vec<PreparedDag> = Vec::with_capacity(joined_groups + head_count);
    let bank_ref: &KernelBank = bank;

    // Compile each sequential stage unit into one or more `PreparedDag`s.
    for cu in &compile_units {
        match cu {
            CompileUnit::Plain { unit_idx, reuse } => {
                let ui = *unit_idx;
                let dag = session
                    .prepare_tiled_windows_reusing(reuse, |b| {
                        let launcher = BankLauncher { binder: b, bank: bank_ref };
                        let mut planned = plan_joined_stage_decode(
                            &launcher,
                            spec,
                            arena,
                            arena_base,
                            bound_lane,
                            gdp_geom,
                            dsa_geom,
                            dense_cfgs,
                            moe_cfgs,
                            gdp_index_of_block,
                            sparse_index_of_block,
                            key,
                            use_wide_moe,
                            |_| Ok(()),
                        )
                        .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
                        match planned.units.swap_remove(ui) {
                            StageDecodeUnit::Plain(grp) => b.with_tiled_reuse(grp.nodes, reuse),
                            StageDecodeUnit::WideMoe { .. } => {
                                Err("internal: expected Plain unit at unit_idx".into())
                            }
                        }
                    })
                    .map_err(|e| {
                        for d in dags.drain(..) {
                            let _ = session.release(d);
                        }
                        format!("prepare cached decode plain unit {ui}/{joined_groups}: {e}")
                    })?;
                dags.push(dag);
            }
            &CompileUnit::WideMoe {
                stage_block_idx,
                block_idx,
                r_block_in,
                r_post_mixer,
                r_out,
                scratch,
            } => {
                let blk_plan = &arena.blocks[stage_block_idx];
                let (Some(fsl), FfnWeightsPlan::ShortcutMoe(mp)) =
                    (&blk_plan.ffn_slice, &blk_plan.ffn)
                else {
                    for d in dags.drain(..) {
                        let _ = session.release(d);
                    }
                    return Err(format!("block {block_idx} missing ShortcutMoe weights"));
                };
                let block_span = fsl.bind(arena_base).map_err(|e| {
                    for d in dags.drain(..) {
                        let _ = session.release(d);
                    }
                    e
                })?;
                let (mw, v2_spans) = if let Some(v2p) = moe_v2_plans.get(&block_idx) {
                    let (mw, v2s) = v2p.bind(block_span).map_err(|e| {
                        for d in dags.drain(..) {
                            let _ = session.release(d);
                        }
                        e
                    })?;
                    (mw, Some(v2s))
                } else {
                    let mw = mp.bind(block_span).map_err(|e| {
                        for d in dags.drain(..) {
                            let _ = session.release(d);
                        }
                        e
                    })?;
                    (mw, None)
                };
                let m_cfg = &moe_cfgs[&block_idx];
                let scales_normal = moe_scales_normal
                    .get(&block_idx)
                    .copied()
                    .unwrap_or([false, false]);
                let sched = open_wide_moe_schedule(
                    key.expert_class,
                    m_cfg,
                    scratch,
                    routes.as_deref_mut(),
                    key.sub_rows,
                    sram_arena,
                    scales_normal,
                    v2_spans,
                    arena.moe_sram,
                )
                .map_err(|e| {
                    for d in dags.drain(..) {
                        let _ = session.release(d);
                    }
                    format!(
                        "open_wide_moe_schedule({:?}) blk {block_idx} T={}: {e}",
                        key.expert_class, key.sub_rows
                    )
                })?;
                for pi in 0..sched.program_count() {
                    let dag = prepare_wide_moe_program(
                        session,
                        bank_ref,
                        &sched,
                        pi,
                        super::super::decode_stage_join::StageOrder::Listed,
                        m_cfg,
                        &mw,
                        r_block_in,
                        r_post_mixer,
                        r_out,
                    )
                    .map_err(|e| {
                        for d in dags.drain(..) {
                            let _ = session.release(d);
                        }
                        format!(
                            "prepare cached WideMoe blk {block_idx} T={} p={pi}/{}: {e}",
                            key.sub_rows,
                            sched.program_count()
                        )
                    })?;
                    if let Err(e) = session.verify_program(&dag) {
                        let _ = session.release(dag);
                        for d in dags.drain(..) {
                            let _ = session.release(d);
                        }
                        return Err(format!(
                            "verify cached WideMoe blk {block_idx} T={} p={pi}: {e}",
                            key.sub_rows
                        ));
                    }
                    total_nodes += 1;
                    dags.push(dag);
                }
            }
        }
    }

    // Compile optional Final LM Head chunks on rank N - 1.
    for hi in 0..head_count {
        let dag = session
            .prepare_tiled_windows(|b| {
                let launcher = BankLauncher { binder: b, bank: bank_ref };
                let mut planned = plan_joined_stage_decode(
                    &launcher,
                    spec,
                    arena,
                    arena_base,
                    bound_lane,
                    gdp_geom,
                    dsa_geom,
                    dense_cfgs,
                    moe_cfgs,
                    gdp_index_of_block,
                    sparse_index_of_block,
                    key,
                    use_wide_moe,
                    |_| Ok(()),
                )
                .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
                b.with_tiled_dependencies(planned.head_chunks.swap_remove(hi))
            })
            .map_err(|e| {
                for d in dags.drain(..) {
                    let _ = session.release(d);
                }
                format!("prepare cached decode head chunk {hi}/{head_count}: {e}")
            })?;
        dags.push(dag);
    }

    Ok(CachedStageProgram {
        ctrl: ctrl_out,
        dags,
        head_hfinal,
        head_logits,
        joined_groups,
        total_nodes,
    })
}

// ===========================================================================
// Cached on-card 3-deep MTP drafter (`Prime(1..=3)` + `DraftChain(1..=3)`)
// ===========================================================================
//
// Eliminates per-cycle MTP host prepare (~7.5 ms across 40 DAGs + 8 eDMAs), inter-depth H2D/D2H
// copies (~1.9 ms), and FP32 logits downloads + host argmax (~3.7 ms) by:
// 1. Replacing the two pitched eDMAs (`[e_n, h_n] -> cat`) with `direct_row_cat_gaudi2.o` inside
//    the compute DAG (0 eDMAs, 0 DAG breaks).
// 2. Skipping unused final-layer `Bf16Add + emit_mtp_moe + mtp.norm` during `Prime` (when only
//    MTP's Sparse MQA KV/indexer cache is populated).
// 3. Running `BF16 LM head -> ga_argmax_gaudi2.o` on-card inside each draft depth and feeding
//    `(s_tok_out[d], s_h_carry[d & 1])` directly into depth `d + 1` in HBM across ONE
//    `DagSession::run_sequence`, downloading only 384 bytes (3 picked `i32` draft tokens) at end!

/// Zero-cost placeholder `Launch` used strictly by the span-discovery probe pass (never submitted).
pub(in crate::engine::nemochonk::cards) fn dummy_launch() -> Result<Launch, String> {
    use crate::engine::direct_abi::ONE;
    use g2cf_exec::arena::Arena;
    use g2cf_exec::kernel::Kernel;
    use g2cf_exec::tpc::{Cache, Element, KernelSpec, Operand, Tensor, KERNEL_BYTES};
    static NO_TEXT: [u8; 32] = [0; 32];
    let data = Arena::hbm(0x1001_6080_0000_0000, CACHE_LINE)
        .map_err(|e| format!("probe data arena: {e}"))?
        .backing();
    let code = Arena::hbm(0x1001_60f8_0000_0000, KERNEL_BYTES)
        .map_err(|e| format!("probe code arena: {e}"))?
        .backing();
    let spec = KernelSpec {
        text_sha384: g2cf_proto::crypto::sha384(&NO_TEXT),
        operands: &[Operand::Input(Element::I32)],
        scalar_words: 0,
        validate: |_, _, _| Ok(()),
    };
    let kernel = Kernel::binary(&NO_TEXT).map_err(|e| format!("probe kernel: {e}"))?;
    let k = spec
        .authenticate(kernel)
        .map_err(|e| format!("probe authenticate: {e}"))?;
    let t = Tensor::dense(
        data.subspan(0, 4).map_err(|e| format!("probe tensor span: {e}"))?,
        &[1],
    )
    .map_err(|e| format!("probe tensor: {e}"))?;
    k.launch(&[data, code], code, &[t], &[], ONE, Cache::Prefetch)
        .map_err(|e| format!("probe launch: {e}"))
}
