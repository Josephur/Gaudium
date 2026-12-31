//! Live `DagSession` compilation for packed multi-lane trunk writing programs.

use super::super::compile::{order_shape, shape_digest, StageOrder};
use super::super::helpers::WritingPart;
use super::super::layout::{
    bind_stage_v2_weights, cached_moe_schedule_with_caps, V2MoeBlockCounts,
};
use super::layout::{CachedPackedWritingProgram, PackedProgramKey, PlannedPackedWriting};
use super::plan::plan_packed_stage_writing;
use crate::engine::direct_experts::routes::Routes;
use crate::engine::nemochonk::cards::decode_cache::{ExpertClass, ProbeLauncher, StageDecodeUnit};
use crate::engine::nemochonk::cards::direct_stage::{
    write_stage_stderr_line, BankLauncher, KernelBank,
};
use crate::engine::nemochonk::cards::stage_loader::{FfnWeightsPlan, StageArenaPlan};
use crate::engine::nemochonk::cards::window_fit::{Admission, PrepareError};
use crate::engine::direct_prefix::release;
use crate::engine::nemochonk::experts::dense::DenseFfnConfig;
use crate::engine::nemochonk::experts::moe::MoeBlockConfig;
use crate::engine::nemochonk::experts::weights::V2Fp8WeightsPlan;
use crate::engine::nemochonk::experts::wide::{
    BankStorage, WideMoeBackend, WideMoeOptions, V2_COMPACT_MIN_ROWS,
};
use crate::engine::nemochonk::recurrent::GdpGeometry;
use crate::engine::nemochonk::sparse::DsaGeometry;
use crate::engine::nemochonk::spec::NemoChonkSpec;
use crate::engine::nemochonk::state::BoundLaneState;
use g2cf_exec::{
    arena::Span,
    runtime::dag::{DagBinder, DagSession, PreparedDag},
    tpc::KernelSpec,
};
use std::collections::{BTreeMap, BTreeSet};

/// Compiles a [`CachedPackedWritingProgram`] onto a live [`DagSession`].
#[allow(clippy::too_many_arguments)]
pub(in crate::engine::nemochonk::cards) fn compile_packed_stage_writing(
    session: &mut DagSession,
    admission: Admission,
    bank: &mut KernelBank,
    mut routes: Option<&mut Routes>,
    mme_pair_caps: [u32; 2],
    sram_arena: Option<Span>,
    moe_scales_normal: &BTreeMap<usize, [bool; 2]>,
    moe_v2_plans: &BTreeMap<usize, V2Fp8WeightsPlan>,
    spec: &NemoChonkSpec,
    arena: &StageArenaPlan,
    arena_base: Span,
    bound_lanes: &[BoundLaneState],
    gdp_geom: GdpGeometry,
    dsa_geom: DsaGeometry,
    dense_cfgs: &BTreeMap<usize, DenseFfnConfig>,
    moe_cfgs: &BTreeMap<usize, MoeBlockConfig>,
    gdp_index_of_block: &BTreeMap<usize, usize>,
    sparse_index_of_block: &BTreeMap<usize, usize>,
    key: PackedProgramKey,
    max_step_rows: u32,
    order: StageOrder,
) -> Result<CachedPackedWritingProgram, PrepareError> {
    let v2_weights = &bind_stage_v2_weights(arena, arena_base, moe_v2_plans)?;
    let order = order.of_program(key.expert_class, !v2_weights.is_empty());
    let use_wide_moe = routes.is_some() || !v2_weights.is_empty();
    let mut to_stage: Vec<(String, KernelSpec<'static>)> = Vec::new();
    let mut seen_files: BTreeSet<String> = BTreeSet::new();
    let mut total_nodes = 0usize;

    let (ctrl_out, head_hfinal, head_logits, head_layout, head_pick, head_count, compile_units) = {
        let mut planned = plan_packed_stage_writing(
            &ProbeLauncher::new()?,
            spec,
            arena,
            arena_base,
            sram_arena,
            bound_lanes,
            gdp_geom,
            dsa_geom,
            dense_cfgs,
            moe_cfgs,
            v2_weights,
            gdp_index_of_block,
            sparse_index_of_block,
            key,
            max_step_rows,
            use_wide_moe,
            |p| {
                if seen_files.insert(p.file.to_owned()) {
                    to_stage.push((p.file.to_owned(), p.spec));
                }
                Ok(())
            },
        )?;
        for unit in &mut planned.units {
            if let StageDecodeUnit::Plain(group) = unit {
                total_nodes += group.nodes.len();
                group.nodes = Vec::new();
            }
        }
        for c in &planned.head_chunks {
            total_nodes += c.len();
        }
        (
            planned.ctrl,
            planned.head_hfinal,
            planned.head_logits,
            planned.head_layout,
            planned.head_pick,
            planned.head_chunks.len(),
            planned.units,
        )
    };

    let total_rows = ctrl_out.total_rows;
    admission.check(
        key.expert_class == ExpertClass::Writing
            && head_count == 0
            && matches!(compile_units.as_slice(), [StageDecodeUnit::Plain(_)]),
    )?;
    for (file, kspec) in to_stage {
        bank.stage_for_program(session, &file, &kspec)?;
    }

    let bank_ref: &KernelBank = bank;
    let mut dags: Vec<PreparedDag> = Vec::with_capacity(compile_units.len() + head_count);
    let mut v2_moe_counts = V2MoeBlockCounts::default();
    let mut wide_v2_blocks = 0usize;

    let mut bound: Option<PlannedPackedWriting> = None;
    let mut take_nodes = |binder: &DagBinder<'_>, part: WritingPart<'_>| {
        let plan = match &mut bound {
            Some(plan) => plan,
            None => {
                let plan = plan_packed_stage_writing(
                    &BankLauncher { binder, bank: bank_ref },
                    spec,
                    arena,
                    arena_base,
                    sram_arena,
                    bound_lanes,
                    gdp_geom,
                    dsa_geom,
                    dense_cfgs,
                    moe_cfgs,
                    v2_weights,
                    gdp_index_of_block,
                    sparse_index_of_block,
                    key,
                    max_step_rows,
                    use_wide_moe,
                    |_| Ok(()),
                )?;
                if plan.units.len() != compile_units.len() || plan.head_chunks.len() != head_count {
                    return Err("packed writing program count changed after probing".to_string());
                }
                bound.insert(plan)
            }
        };
        part.take(&mut plan.units, &mut plan.head_chunks)
    };

    let built = (|| -> Result<(), PrepareError> {
        for (ui, unit) in compile_units.iter().enumerate() {
            match unit {
                StageDecodeUnit::Plain(group) => {
                    let reuse = &group.reuse;
                    let mut shapes = None;
                    let dag = session
                        .prepare_tiled_windows_reusing(reuse, |b| {
                            let nodes = take_nodes(b, WritingPart::Group(ui, reuse))?;
                            let nodes = b.with_tiled_reuse(nodes, reuse)?;
                            let listed = order_shape(&nodes);
                            let nodes = order.issue(nodes)?;
                            shapes = Some((listed, order_shape(&nodes)));
                            Ok(nodes)
                        })
                        .map_err(|e| {
                            admission.refused(
                                shapes.is_some(),
                                e,
                                &format!("prepare packed writing unit {ui}/{}", compile_units.len()),
                            )
                        })?;
                    if let (Some((listed, issued)), false) = (shapes, v2_weights.is_empty()) {
                        write_stage_stderr_line(&format!(
                            "[nemochonk] packed stage {} lanes={} rows={} program {ui}: order={} steps={} moved={} digest={} listed={} pages={}\n",
                            arena.rank,
                            key.slice_count,
                            total_rows,
                            if order == StageOrder::Time { "time" } else { "listed" },
                            issued.len(),
                            issued.iter().zip(&listed).filter(|(a, b)| a != b).count(),
                            shape_digest(&issued),
                            shape_digest(&listed),
                            dag.command_pages(),
                        ));
                    }
                    dags.push(dag);
                }
                &StageDecodeUnit::WideMoe {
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
                        return Err(format!("block {block_idx} missing ShortcutMoe weights").into());
                    };
                    let m_cfg = &moe_cfgs[&block_idx];
                    let scales_normal = moe_scales_normal
                        .get(&block_idx)
                        .copied()
                        .unwrap_or([false, false]);
                    let (mw, backend, storage) = if let Some(&(v2_mw, v2s)) = v2_weights.get(&block_idx)
                    {
                        let st = if let Some(sram) = sram_arena {
                            BankStorage::SramBDoubleBuffer { sram_arena: sram }
                        } else {
                            BankStorage::HbmDoubleBuffer
                        };
                        (v2_mw, WideMoeBackend::V2Fp8(v2s), st)
                    } else {
                        let mw = mp.bind(fsl.bind(arena_base)?)?;
                        (mw, WideMoeBackend::Bf16Fallback(None), BankStorage::HbmDoubleBuffer)
                    };
                    let is_v2_block = matches!(backend, WideMoeBackend::V2Fp8(_));
                    let sched = cached_moe_schedule_with_caps(
                        ExpertClass::Writing,
                        m_cfg,
                        scratch,
                        routes.as_deref_mut(),
                        mme_pair_caps,
                        total_rows,
                        WideMoeOptions { storage, scales_normal },
                        backend,
                    )
                    .map_err(|e| {
                        format!("packed WideMoeSchedule blk {block_idx} T={total_rows}: {e}")
                    })?;
                    if is_v2_block {
                        wide_v2_blocks += 1;
                        if sched.has_v2_compact() {
                            v2_moe_counts.routed += 1;
                        } else if total_rows >= V2_COMPACT_MIN_ROWS {
                            v2_moe_counts.static_wide += 1;
                        } else {
                            v2_moe_counts.static_short += 1;
                        }
                    }
                    for pi in 0..sched.program_count() {
                        let reuse = sched.reuse_spans(pi);
                        let is_v2_compact = sched.is_v2_compact_program(pi);
                        let dag = if sched.is_v2() && !is_v2_compact {
                            session.prepare_tiled_windows_reusing(reuse, |b| {
                                let launcher = BankLauncher { binder: b, bank: bank_ref };
                                let nodes = sched
                                    .emit_program(
                                        pi,
                                        &launcher,
                                        m_cfg,
                                        &mw,
                                        r_block_in,
                                        r_post_mixer,
                                        r_out,
                                    )
                                    .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
                                b.with_tiled_reuse(nodes, reuse)
                            })
                        } else if is_v2_compact {
                            session.prepare_tiled_mixed_pipeline_reusing(reuse, |b| {
                                let launcher = BankLauncher { binder: b, bank: bank_ref };
                                let nodes = sched
                                    .emit_program(
                                        pi,
                                        &launcher,
                                        m_cfg,
                                        &mw,
                                        r_block_in,
                                        r_post_mixer,
                                        r_out,
                                    )
                                    .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
                                b.with_tiled_reuse(nodes, reuse)
                            })
                        } else {
                            session.prepare_tiled_mixed_pipeline(|b| {
                                let launcher = BankLauncher { binder: b, bank: bank_ref };
                                sched
                                    .emit_program(
                                        pi,
                                        &launcher,
                                        m_cfg,
                                        &mw,
                                        r_block_in,
                                        r_post_mixer,
                                        r_out,
                                    )
                                    .map_err(|e| -> Box<dyn std::error::Error> { e.into() })
                            })
                        }
                        .map_err(|e| {
                            format!(
                                "prepare packed WideMoe blk {block_idx} T={total_rows} p={pi}: {e}"
                            )
                        })?;
                        total_nodes += 1;
                        dags.push(dag);
                        if !sched.is_v2() || is_v2_compact {
                            session.verify_program(&dags[dags.len() - 1])
                                .map_err(|e| format!("verify packed WideMoe blk {block_idx} T={total_rows} p={pi}: {e}"))?;
                        }
                    }
                }
            }
        }

        for hi in 0..head_count {
            let dag = session
                .prepare_tiled_windows(|b| {
                    let nodes = take_nodes(b, WritingPart::Head(hi))?;
                    b.with_tiled_dependencies(nodes)
                })
                .map_err(|e| {
                    format!("prepare packed head chunk {hi}/{head_count}: {e}")
                })?;
            dags.push(dag);
        }
        Ok(())
    })();
    if let Err(e) = built {
        return Err(e.rolled_back(release(session, dags)));
    }

    let embedded_v2 = v2_weights.len().saturating_sub(wide_v2_blocks) as u32;
    if total_rows >= V2_COMPACT_MIN_ROWS {
        v2_moe_counts.static_wide += embedded_v2;
    } else {
        v2_moe_counts.static_short += embedded_v2;
    }

    let command_pages = dags.iter().map(PreparedDag::command_pages).sum();
    Ok(CachedPackedWritingProgram {
        ctrl: ctrl_out,
        dags,
        head_hfinal,
        head_logits,
        head_layout,
        head_pick,
        v2_moe_counts,
        total_nodes,
        command_pages,
    })
}
