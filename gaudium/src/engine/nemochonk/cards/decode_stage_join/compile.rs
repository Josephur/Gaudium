//! Orders a planned writing program and compiles it on a live session.

use super::exact::BF16_JOIN_ENV;
use super::super::stage_loader::StageFormats;
use super::helpers::WritingPart;
use super::super::dag_sched::{Priority, ENV as SCHED_ENV};
use super::layout::{
    bind_stage_v2_weights, cached_moe_schedule_with_caps, CachedUnifiedWritingProgram,
    PlannedUnifiedWriting, V2MoeBlockCounts,
};
use super::super::lossless::programs::plan_unified_stage_writing;
use crate::engine::direct_experts::routes::Routes;
use crate::engine::direct_schedule::in_time_order;
use crate::engine::nemochonk::cards::decode_cache::{
    DecodeProgramKey, ExpertClass, ProbeLauncher, StageDecodeUnit,
};
use crate::engine::nemochonk::cards::direct_stage::{
    write_stage_stderr_line, BankLauncher, KernelBank,
};
use crate::engine::nemochonk::cards::stage_loader::{FfnWeightsPlan, StageArenaPlan};
use crate::engine::nemochonk::cards::window_fit::{Admission, PrepareError};
use crate::engine::direct_prefix::release;
use crate::engine::nemochonk::experts::dense::DenseFfnConfig;
use crate::engine::nemochonk::experts::moe::MoeBlockConfig;
use crate::engine::nemochonk::experts::weights::{
    MoeWeightSpans, V2Fp8WeightSpans, V2Fp8WeightsPlan,
};
use crate::engine::nemochonk::experts::wide::{
    BankStorage, WideMoeBackend, WideMoeOptions, WideMoeSchedule,
};
use crate::engine::nemochonk::recurrent::GdpGeometry;
use crate::engine::nemochonk::sparse::DsaGeometry;
use crate::engine::nemochonk::spec::NemoChonkSpec;
use crate::engine::nemochonk::state::BoundLaneState;
use g2cf_exec::{
    arena::Span,
    packets::dag::{Node, Operation},
    runtime::dag::{DagBinder, DagSession, PreparedDag},
    tpc::KernelSpec,
};
use std::collections::{BTreeMap, BTreeSet};

/// The order in which writing steps with their experts inside are issued.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::engine::nemochonk::cards) enum StageOrder {
    /// As planned, block after block.
    Listed,
    /// By [`in_time_order`].
    Time,
    /// The largest ready matrix first, by [`super::priority::large_first`].
    Large,
    /// The orders of a [`SCHED_ENV`] schedule.
    LargeGemm,
    TimeLargeGemm,
    PolishBurst,
    PolishShortCover,
    PolishV2Gentle,
    PolishV2TicketLocal,
    PolishV2Burst,
    PolishV2Siblings,
    /// Advance only independent SRAM weight fills, preserving reader order.
    Lbf16Pipe,
    /// Ready matrix siblings with ordered SRAM producers.
    Bf16Burst,
}

pub(in crate::engine::nemochonk::cards) const STAGE_ORDER_ENV: &str = "GAUDIUM_NEMO_STAGE_ORDER";

impl StageOrder {
    /// The value of [`STAGE_ORDER_ENV`]. Without it the planned order stays. `experts_inside`: V2
    /// experts or joined exact ones are asked for. Routed products can only stay where they are.
    pub(in crate::engine::nemochonk::cards) fn parse(value: Option<&str>, experts_inside: bool) -> Result<Self, String> {
        match value {
            None | Some("listed") => Ok(Self::Listed),
            Some("bf16-burst") if experts_inside => Ok(Self::Bf16Burst),
            Some("bf16-burst") => Err(format!("{STAGE_ORDER_ENV}=bf16-burst requires {BF16_JOIN_ENV}=1")),
            Some("lbf16-pipe") if experts_inside => Ok(Self::Lbf16Pipe),
            Some("lbf16-pipe") => Err(format!("{STAGE_ORDER_ENV}=lbf16-pipe requires {BF16_JOIN_ENV}=1")),
            Some("large-gemm-first") if experts_inside => Ok(Self::Large),
            Some("time") if experts_inside => Ok(Self::Time),
            Some("time" | "large-gemm-first") => Err(format!("{STAGE_ORDER_ENV}=time or large-gemm-first needs GAUDIUM_NEMO_FP8=1, GAUDIUM_NEMO_MOE_V2=1 or {BF16_JOIN_ENV}=1")),
            Some(other) => Err(format!("{STAGE_ORDER_ENV} is listed, time, large-gemm-first, lbf16-pipe or bf16-burst, not {other:?}")),
        }
    }

    // TODO(proof #1217): a pipe request requires joined exact experts and an actual packed trunk before any worker opens.
    pub(in crate::engine::nemochonk::cards) fn require_packed(self, packed: bool) -> Result<Self, String> {
        if self == Self::Lbf16Pipe && !packed {
            return Err(format!("{STAGE_ORDER_ENV}=lbf16-pipe requires GAUDIUM_NEMO_LBF16_TRUNK=1 or speed"));
        }
        Ok(self)
    }

    // TODO(proof #1217): the coordinator, admission and worker agree on joined BF16 before any burst issue.
    /// `measured`: [`mixed_join_measured`](super::super::stage_loader::mixed_join_measured) of the load.
    pub(in crate::engine::nemochonk::cards) fn resolve(value: Option<&str>, joined: bool, formats: &StageFormats, measured: bool) -> Result<Self, String> {
        let order = Self::parse(value, joined || formats.v2_experts)?.require_packed(formats.lbf16_trunk)?;
        if order == Self::Bf16Burst && (!joined || !(formats.exact_weights() || formats.joins_beside_fp8(measured))) {
            return Err(format!("{STAGE_ORDER_ENV}=bf16-burst requires joined pure BF16 or all three LBF16 groups, or on one card with one slot Nano with its drafter, BF16 K/V, FP8 index keys and at most one FP8 part of the target"));
        }
        Ok(order)
    }

    /// The order of a load that names none: joined file experts issue ready products together.
    // TODO(proof #1217): only a load whose experts all join in formats they were compared in leaves its order here.
    pub(in crate::engine::nemochonk::cards) fn or_automatic(self, joined: bool, automatic: bool, formats: &StageFormats, measured: bool) -> Self {
        let compared = (formats.exact_weights() && !formats.lbf16_trunk) || formats.joins_beside_fp8(measured);
        if self == Self::Listed && joined && automatic && compared {
            Self::Bf16Burst
        } else {
            self
        }
    }

    /// What a load's log calls this order.
    fn name(self) -> &'static str {
        match self {
            Self::Listed => "listed",
            Self::Time => "time",
            Self::Large => "large-gemm-first",
            Self::Lbf16Pipe => "lbf16-pipe",
            Self::Bf16Burst => "bf16-burst",
            Self::LargeGemm => "sched-large-gemm-first",
            Self::TimeLargeGemm => "time-large-gemm",
            Self::PolishV2Gentle => "polish-v2-gentle",
            Self::PolishV2TicketLocal => "v2-safe-ticket-local",
            Self::PolishV2Burst => "v2-safe-burst",
            Self::PolishV2Siblings => "v2-safe-siblings",
            Self::PolishBurst => "polish-burst",
            Self::PolishShortCover => "polish-short-cover",
        }
    }

    /// Refuses an alternate order on a stage where not every expert block can be inside the writing
    /// program (`inside` counts those in V2 or joined), instead of quietly keeping the listed order.
    pub(in crate::engine::nemochonk::cards) fn require_inside(self, rank: usize, inside: usize, expert_blocks: usize) -> Result<(), String> {
        if self != Self::Listed && (inside == 0 || inside != expert_blocks) {
            let setting = match self {
                Self::Time | Self::Large | Self::Lbf16Pipe | Self::Bf16Burst => format!("{STAGE_ORDER_ENV}={}", self.name()),
                _ => SCHED_ENV.to_owned(),
            };
            return Err(format!("{setting}: stage {rank} has {inside} of {expert_blocks} expert blocks inside its writing program"));
        }
        Ok(())
    }

    /// The order of one program. Short prompt pieces are compiled by the same function as writing
    /// steps; they and steps with routed exact experts keep the order they were qualified in.
    // TODO(proof #1217): only a writing program with V2 or joined exact experts is ever reordered.
    pub(in crate::engine::nemochonk::cards) fn of_program(self, class: ExpertClass, experts_inside: bool) -> Self {
        if class == ExpertClass::Writing && experts_inside { self } else { Self::Listed }
    }

    /// The drafter's programs follow the burst orders. The older orders were qualified with listed drafts.
    // TODO(proof #1217): a burst order changes only places in the wired prime and draft programs, no step or edge.
    pub(in crate::engine::nemochonk::cards) fn for_mtp(self) -> Self {
        match self {
            Self::PolishBurst | Self::PolishShortCover | Self::PolishV2Gentle
            | Self::PolishV2TicketLocal | Self::PolishV2Burst | Self::PolishV2Siblings
            | Self::Bf16Burst => self,
            _ => Self::Listed,
        }
    }

    /// `nodes`, whose edges are all written out, as this order issues them.
    pub(in crate::engine::nemochonk::cards) fn issue(self, nodes: Vec<Node>) -> Result<Vec<Node>, String> {
        match self {
            Self::Listed => Ok(nodes),
            Self::Time => in_time_order(nodes),
            Self::LargeGemm => Priority::LargeGemm.issue(nodes),
            Self::PolishV2Gentle => Priority::GentleDecode.issue(nodes),
            Self::PolishV2TicketLocal => Priority::TicketLocalV2 { prefill: false }.issue(nodes),
            Self::PolishV2Burst => Priority::BurstV2 { prefill: false }.issue(nodes),
            Self::PolishV2Siblings => Priority::SiblingsV2 { prefill: false }.issue(nodes),
            Self::PolishBurst => Priority::PolishBurst.issue(nodes),
            Self::PolishShortCover => Priority::PolishShortCover.issue(nodes),
            Self::TimeLargeGemm => Priority::LargeGemm.issue(in_time_order(nodes)?),
            Self::Large => super::priority::large_first(nodes),
            Self::Lbf16Pipe => super::priority::bank_pipe(nodes),
            Self::Bf16Burst => super::burst::schedule(nodes),
        }
    }
}

/// What an issue order looks like without its addresses: for each place, who issues the operation and
/// which places it waits for.
pub(in crate::engine::nemochonk::cards) fn order_shape(nodes: &[Node]) -> Vec<(bool, Vec<usize>)> {
    nodes.iter().map(|n| (matches!(n.op, Operation::Tpc(_)), n.after.clone())).collect()
}

pub(in crate::engine::nemochonk::cards) fn shape_digest(shape: &[(bool, Vec<usize>)]) -> String {
    let mut hex = crate::sha256::sha256_hex(format!("{shape:?}").as_bytes());
    hex.truncate(12);
    hex
}

/// Resolves one [`StageDecodeUnit::WideMoe`] unit's weights and [`WideMoeSchedule`] under
/// `mme_pair_caps` and records its actual selection in `v2_moe_counts` and `wide_v2_blocks`.
#[allow(clippy::too_many_arguments)]
pub(super) fn open_writing_wide_moe_unit(
    class: ExpertClass,
    rows: u32,
    stage_block_idx: usize,
    block_idx: usize,
    scratch: Span,
    arena: &StageArenaPlan,
    arena_base: Span,
    sram_arena: Option<Span>,
    moe_scales_normal: &BTreeMap<usize, [bool; 2]>,
    moe_cfgs: &BTreeMap<usize, MoeBlockConfig>,
    v2_weights: &BTreeMap<usize, (MoeWeightSpans, V2Fp8WeightSpans)>,
    routes: Option<&mut Routes>,
    mme_pair_caps: [u32; 2],
    v2_moe_counts: &mut V2MoeBlockCounts,
    wide_v2_blocks: &mut usize,
) -> Result<(MoeWeightSpans, WideMoeSchedule), String> {
    let blk_plan = &arena.blocks[stage_block_idx];
    let (Some(fsl), FfnWeightsPlan::ShortcutMoe(mp)) = (&blk_plan.ffn_slice, &blk_plan.ffn) else {
        return Err(format!("block {block_idx} missing ShortcutMoe weights"));
    };
    let m_cfg = &moe_cfgs[&block_idx];
    let scales_normal = moe_scales_normal
        .get(&block_idx)
        .copied()
        .unwrap_or([false, false]);
    let (mw, backend, storage) = if let Some(&(v2_mw, v2s)) = v2_weights.get(&block_idx) {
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
        class,
        m_cfg,
        scratch,
        routes,
        mme_pair_caps,
        rows,
        WideMoeOptions { storage, scales_normal },
        backend,
    )
    .map_err(|e| format!("WideMoeSchedule blk {block_idx} T={rows}: {e}"))?;
    if is_v2_block {
        *wide_v2_blocks += 1;
        v2_moe_counts.note_wide_unit(rows, sched.has_v2_compact());
    }
    Ok((mw, sched))
}

/// Compiles a [`CachedUnifiedWritingProgram`] onto a live [`DagSession`].
#[allow(clippy::too_many_arguments)]
pub(in crate::engine::nemochonk::cards) fn compile_unified_stage_writing(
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
    bound_lane: &BoundLaneState,
    gdp_geom: GdpGeometry,
    dsa_geom: DsaGeometry,
    dense_cfgs: &BTreeMap<usize, DenseFfnConfig>,
    moe_cfgs: &BTreeMap<usize, MoeBlockConfig>,
    gdp_index_of_block: &BTreeMap<usize, usize>,
    sparse_index_of_block: &BTreeMap<usize, usize>,
    key: DecodeProgramKey,
    order: StageOrder,
    bf16_join: bool,
) -> Result<CachedUnifiedWritingProgram, PrepareError> {
    let v2_weights = &bind_stage_v2_weights(arena, arena_base, moe_v2_plans)?;
    let exact_join = bf16_join.then_some(moe_scales_normal);
    let use_wide_moe = routes.is_some() || !v2_weights.is_empty();
    let mut to_stage: Vec<(String, KernelSpec<'static>)> = Vec::new();
    let mut seen_files: BTreeSet<String> = BTreeSet::new();
    let mut total_nodes = 0usize;

    let (ctrl_out, readers, head_hfinal, head_logits, head_layout, head_pick, expert_words, head_count, compile_units) = {
        let mut planned = plan_unified_stage_writing(
            &ProbeLauncher::new()?,
            spec,
            arena,
            arena_base,
            sram_arena,
            bound_lane,
            gdp_geom,
            dsa_geom,
            dense_cfgs,
            moe_cfgs,
            v2_weights,
            gdp_index_of_block,
            sparse_index_of_block,
            key,
            use_wide_moe,
            exact_join,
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
                // Only the scratch map is needed from the discovery pass.
                group.nodes = Vec::new();
            }
        }
        for c in &planned.head_chunks {
            total_nodes += c.len();
        }
        (
            planned.ctrl,
            planned.readers,
            planned.head_hfinal,
            planned.head_logits,
            planned.head_layout,
            planned.head_pick,
            planned.expert_words,
            planned.head_chunks.len(),
            planned.units,
        )
    };

    let experts_inside = !v2_weights.is_empty() || expert_words.is_some() || (bf16_join && moe_cfgs.is_empty());
    let order = order.of_program(key.expert_class, experts_inside);
    admission.check(key.expert_class == ExpertClass::Writing
        && head_count == 0 && matches!(compile_units.as_slice(), [StageDecodeUnit::Plain(_)]))?;
    for (file, kspec) in to_stage {
        bank.stage_for_program(session, &file, &kspec)?;
    }

    let bank_ref: &KernelBank = bank;
    let mut dags: Vec<PreparedDag> = Vec::with_capacity(compile_units.len() + head_count);
    let mut v2_moe_counts = V2MoeBlockCounts::default();
    let mut wide_v2_blocks = 0usize;

    // All program binders below belong to the same session with the same
    // staged kernels and resident buffers. Bind the whole stage on the first
    // call, then move each node group (including any reordered launches)
    // into its own checked DAG. No bound nodes escape this compilation.
    let mut bound: Option<PlannedUnifiedWriting> = None;
    let mut take_nodes = |binder: &DagBinder<'_>, part: WritingPart<'_>| {
        let plan = match &mut bound {
            Some(plan) => plan,
            None => {
                let plan = plan_unified_stage_writing(
                    &BankLauncher { binder, bank: bank_ref },
                    spec,
                    arena,
                    arena_base,
                    sram_arena,
                    bound_lane,
                    gdp_geom,
                    dsa_geom,
                    dense_cfgs,
                    moe_cfgs,
                    v2_weights,
                    gdp_index_of_block,
                    sparse_index_of_block,
                    key,
                    use_wide_moe,
                    exact_join,
                    |_| Ok(()),
                )?;
                if plan.readers != readers || plan.units.len() != compile_units.len() || plan.head_chunks.len() != head_count {
                    return Err("writing program count changed after probing".to_string());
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
                            #[cfg(feature = "rapid-stage")]
                            let nodes = crate::engine::nemochonk::cards::direct_stage::rapid::issue(nodes)?;
                            shapes = Some((listed, order_shape(&nodes)));
                            Ok(nodes)
                        })
                        .map_err(|e| {
                            admission.refused(shapes.is_some(), e, &format!("prepare unified writing unit {ui}/{}", compile_units.len()))
                        })?;
                    if let (Some((listed, issued)), true) = (shapes, experts_inside) {
                        // One line for each program with its experts inside: `moved` counts the places that hold another shape.
                        write_stage_stderr_line(&format!(
                            "[nemochonk] stage {} rows {} program {ui}: order={} steps={} moved={} digest={} listed={} class={:?} ctx={} lane={}\n",
                            arena.rank,
                            key.sub_rows,
                            order.name(),
                            issued.len(),
                            issued.iter().zip(&listed).filter(|(a, b)| a != b).count(),
                            shape_digest(&issued),
                            shape_digest(&listed),
                            key.expert_class,
                            key.ctx_bucket,
                            key.lane,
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
                    let m_cfg = &moe_cfgs[&block_idx];
                    let (mw, sched) = open_writing_wide_moe_unit(
                        key.expert_class,
                        key.sub_rows,
                        stage_block_idx,
                        block_idx,
                        scratch,
                        arena,
                        arena_base,
                        sram_arena,
                        moe_scales_normal,
                        moe_cfgs,
                        v2_weights,
                        routes.as_deref_mut(),
                        mme_pair_caps,
                        &mut v2_moe_counts,
                        &mut wide_v2_blocks,
                    )?;
                    if let Some(p) = arena.packed.as_ref().filter(|_| arena.formats.lbf16_trunk) {
                        let prepared = p.prepare_wide(
                            session, bank_ref, arena_base, &sched, m_cfg, &mw,
                            [r_block_in, r_post_mixer, r_out], StageOrder::Listed,
                        )?;
                        total_nodes += prepared.len();
                        dags.extend(prepared);
                        continue;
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
                            PrepareError::released(format!("prepare unified WideMoe blk {block_idx} T={} p={pi}: {e}", key.sub_rows))
                        })?;
                        total_nodes += 1;
                        dags.push(dag);
                        if !sched.is_v2() || is_v2_compact {
                            session.verify_program(&dags[dags.len() - 1])
                                .map_err(|e| format!("verify unified WideMoe blk {block_idx} T={} p={pi}: {e}", key.sub_rows))?;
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
                    PrepareError::released(format!("prepare unified head chunk {hi}/{head_count}: {e}"))
                })?;
            dags.push(dag);
        }
        Ok(())
    })();
    if let Err(e) = built {
        return Err(e.rolled_back(release(session, dags)));
    }

    v2_moe_counts.finish_with_embedded(v2_weights.len(), wide_v2_blocks);

    Ok(CachedUnifiedWritingProgram {
        ctrl: ctrl_out,
        readers,
        dags,
        head_hfinal,
        head_logits,
        head_layout,
        head_pick,
        expert_words,
        v2_moe_counts,
        total_nodes,
    })
}
