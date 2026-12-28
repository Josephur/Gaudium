//! Lower only registered full-K products, preserving the order of SRAM phases.
use super::super::{
    decode_cache::{DecodeProgramKey, JoinedNodeGroup, PinnedLauncher, ProbeLauncher, StageDecodeUnit},
    decode_stage_join::{PlannedUnifiedWriting, StageOrder},
    direct_stage::{BankLauncher, KernelBank},
    prefill_cache::{self, *},
};
use super::*;
use crate::engine::{
    direct_abi::Pinned,
    nemochonk::{
        experts::{
            dense::DenseFfnConfig,
            moe::MoeBlockConfig,
            weights::{MoeWeightSpans, V2Fp8WeightSpans},
            wide::WideMoeSchedule,
        },
        recurrent::GdpGeometry,
        sparse::DsaGeometry,
        state::BoundLaneState,
    },
};
use g2cf_exec::{
    packets::dag::{Node, Operation},
    runtime::dag::PreparedDag,
};

use crate::engine::nemochonk::experts::direct_kernels::{KernelLauncher, K};
use g2cf_exec::tpc::{IndexSpace, Launch, Tensor};

struct Sharing<'a>(&'a dyn PinnedLauncher, &'a Packed);
impl KernelLauncher for Sharing<'_> {
    fn unpack_banks(&self) -> Option<[Span; 2]> { Some(self.1.banks.banks()) }
    fn unpack_nodes(&self, nodes: &[Node]) -> usize {
        nodes.iter().filter_map(|node| {
            let Operation::Gemm(g) = &node.op else { return None };
            let tiles = self.1.matrices.get(&g.matrix_spans()[1].0)?.tiles().len();
            Some((2 * tiles).saturating_sub(1) + usize::from(g.dimensions()[0] > 1 && tiles > 1))
        }).sum()
    }
    fn launch(&self, k: K, views: &[(Span, &[u32])], scalars: &[u32], space: IndexSpace) -> Result<Launch, String> {
        self.0.launch(k, views, scalars, space)
    }
}
impl PinnedLauncher for Sharing<'_> {
    fn launch_pinned(&self, p: &Pinned, tensors: &[Tensor], scalars: &[u32]) -> Result<Launch, String> {
        self.0.launch_pinned(p, tensors, scalars)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_unified_stage_writing(
    launcher: &dyn PinnedLauncher,
    spec: &NemoChonkSpec,
    arena: &StageArenaPlan,
    arena_base: Span,
    sram_arena: Option<Span>,
    bound_lane: &BoundLaneState,
    gdp_geom: GdpGeometry,
    dsa_geom: DsaGeometry,
    dense_cfgs: &BTreeMap<usize, DenseFfnConfig>,
    moe_cfgs: &BTreeMap<usize, MoeBlockConfig>,
    v2_weights: &BTreeMap<usize, (MoeWeightSpans, V2Fp8WeightSpans)>,
    gdp_index_of_block: &BTreeMap<usize, usize>,
    sparse_index_of_block: &BTreeMap<usize, usize>,
    key: DecodeProgramKey,
    use_wide_moe: bool,
    exact_join: Option<&BTreeMap<usize, [bool; 2]>>,
    on_pinned: impl FnMut(&Pinned) -> Result<(), String>,
) -> Result<PlannedUnifiedWriting, String> {
    let logical = arena
        .formats
        .lbf16_trunk
        .then(|| trunk::logical(spec, arena))
        .transpose()?;
    let inline = logical.is_some() && key.expert_class == super::super::decode_cache::ExpertClass::Writing
        && key.sub_rows <= 8;
    let sharing = arena.packed.as_ref().filter(|_| inline).map(|p| Sharing(launcher, p));
    let mut plan = super::super::decode_stage_join::plan_unified_stage_writing(
        sharing.as_ref().map_or(launcher, |s| s as &dyn PinnedLauncher),
        spec,
        logical.as_ref().unwrap_or(arena),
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
        exact_join.filter(|_| inline || key.sub_rows <= 4),
        on_pinned,
    )?;
    if logical.is_some() {
        let p = arena.packed.as_ref().ok_or("missing trunk")?;
        if inline && arena.formats.lbf16_head && plan.head_hfinal.is_some() {
            // The readout has private fixed outputs. Its first normalization
            // reads the last streams, whose producer is inferred by the SDK.
            if let [.., StageDecodeUnit::Plain(prev), StageDecodeUnit::Plain(head)] = plan.units.as_mut_slice() {
                if head.block_count == 0 && head.nodes.iter().any(|n| matches!(n.op, Operation::Fp32(_))) {
                    let offset = prev.nodes.len();
                    for mut node in head.nodes.drain(..) {
                        for dep in &mut node.after { *dep += offset; }
                        prev.nodes.push(node);
                    }
                    prev.reuse.append(&mut head.reuse);
                    plan.units.pop();
                }
            }
        }
        let mut out = Vec::new();
        for u in plan.units {
            match u {
                StageDecodeUnit::Plain(g) => out.extend(
                    if inline { p.lower(launcher, arena_base, g, Some(arena))? }
                    else { p.lower_panels(launcher, arena_base, g)? }
                        .into_iter()
                        .map(StageDecodeUnit::Plain),
                ),
                u => out.push(u),
            }
        }
        plan.units = out;
    }
    Ok(plan)
}

// TODO(rusty-bends-overhaul): all pieces of an optional attention wave keep its reach, and EDMA order is unchanged.
pub(in crate::engine::nemochonk::cards) fn prefill(
    p: &Packed,
    launcher: &dyn PinnedLauncher,
    base: Span,
    mut plan: PlannedStagePrefill,
) -> Result<PlannedStagePrefill, String> {
    let mut dags = vec![];
    for d in plan.dags {
        if matches!(d.kind, PrefillDagKind::WideMoe(_) | PrefillDagKind::Edma) {
            dags.push(d);
            continue;
        }
        if matches!(d.kind, PrefillDagKind::SplitLoop(_)) {
            return Err("packed weights have no prompt tiles in pieces".into());
        }
        let wave = matches!(d.kind, PrefillDagKind::AttentionWave);
        let group = JoinedNodeGroup {
            nodes: d.nodes,
            reuse: d.reuse,
            block_count: 0,
        };
        for g in p.lower_prompt(launcher, base, group)? {
            let kind = if wave { PrefillDagKind::AttentionWave } else { PrefillDagKind::Compute };
            dags.push(PlannedPrefillDag { reach: d.reach, ..PlannedPrefillDag::of(kind, g.nodes, g.reuse) });
        }
    }
    plan.total_nodes = dags.iter().map(|d| d.nodes.len()).sum();
    plan.dags = dags;
    Ok(plan)
}

pub(super) mod waves;

#[allow(clippy::too_many_arguments)]
pub(in crate::engine::nemochonk::cards) fn compile_cached_prefill_program(
    session: &mut DagSession,
    bank: &mut KernelBank,
    spec: &NemoChonkSpec,
    arena: &StageArenaPlan,
    arena_base: Span,
    sram_arena: Option<Span>,
    bound_lane: &BoundLaneState,
    gdp_geom: GdpGeometry,
    dsa_geom: DsaGeometry,
    dense_cfgs: &BTreeMap<usize, DenseFfnConfig>,
    moe_cfgs: &BTreeMap<usize, MoeBlockConfig>,
    gdp_index_of_block: &BTreeMap<usize, usize>,
    sparse_index_of_block: &BTreeMap<usize, usize>,
    key: PrefillProgramKey,
    use_wide_moe: bool,
    options: PrefillOptions,
    order: StageOrder,
    donor: Option<&PrefillDonor>,
) -> Result<Option<CachedPrefillProgram>, String> {
    // (a load with FP8 products keeps the programs, orders and chains of its own prompt tiles)
    if !arena.formats.checked_tiles(arena.border_rows)
        || (!arena.formats.lbf16_trunk && !waves::eligible(key.sub_rows) && order == StageOrder::Listed)
    {
        return prefill_cache::compile_cached_prefill_program(
            session,
            bank,
            spec,
            arena,
            arena_base,
            sram_arena,
            bound_lane,
            gdp_geom,
            dsa_geom,
            dense_cfgs,
            moe_cfgs,
            gdp_index_of_block,
            sparse_index_of_block,
            key,
            use_wide_moe,
            options,
            donor,
        );
    }
    let logical = arena.formats.lbf16_trunk.then(|| trunk::logical(spec, arena)).transpose()?;
    let build = |l: &dyn PinnedLauncher, cb: &mut dyn FnMut(&Pinned) -> Result<(), String>| {
        let plan = waves::build(l, key.sub_rows, |l| plan_cached_stage_prefill(
            l,
            spec,
            logical.as_ref().unwrap_or(arena),
            arena_base,
            sram_arena,
            bound_lane,
            gdp_geom,
            dsa_geom,
            dense_cfgs,
            moe_cfgs,
            gdp_index_of_block,
            sparse_index_of_block,
            key,
            use_wide_moe,
            options,
            cb,
        ))?;
        let plan = if logical.is_some() {
            prefill(arena.packed.as_ref().ok_or("missing trunk")?, l, arena_base, plan)?
        } else { plan };
        Ok::<_, String>(plan)
    };
    let mut pins = BTreeMap::new();
    let probe = build(&ProbeLauncher::new()?, &mut |pin| {
        pins.insert(pin.file, pin.spec);
        Ok(())
    })?;
    for (file, kspec) in pins {
        bank.ensure_staged(session, file, &kspec)?;
    }
    let mut bound = None;
    let mut dags: Vec<PreparedDag> = Vec::with_capacity(probe.dags.len());
    for (idx, d) in probe.dags.iter().enumerate() {
        let dag = match d.kind {
            PrefillDagKind::WideMoe(_) => continue,
            PrefillDagKind::Edma => session.prepare(|_| Ok(d.nodes.clone())),
            _ => session.prepare_tiled_windows_reusing(&d.reuse, |binder| {
                let all = match &mut bound {
                    Some(all) => all,
                    None => bound.insert(build(&BankLauncher { binder, bank }, &mut |_| Ok(()))?.dags),
                };
                let unit = all.get_mut(idx).ok_or("missing bound trunk unit")?;
                let same_kind = std::mem::discriminant(&unit.kind) == std::mem::discriminant(&d.kind);
                if unit.reuse != d.reuse || !same_kind || unit.nodes.len() != d.nodes.len() {
                    return Err("trunk prefill changed after probe".into());
                }
                let wired = binder.with_tiled_reuse(std::mem::take(&mut unit.nodes), &d.reuse)?;
                order.issue(wired).map_err(Into::into)
            }),
        };
        match dag {
            Ok(d) => dags.push(d),
            Err(e) => {
                for dag in dags {
                    let _ = session.release(dag);
                }
                return Err(format!("LBF16 prefill unit {idx}: {e}"));
            }
        }
    }
    Ok(Some(CachedPrefillProgram::alone(probe, key, dags)))
}

impl Packed {
    pub(in crate::engine::nemochonk::cards) fn wide(
        &self,
        l: &dyn PinnedLauncher,
        base: Span,
        sched: &WideMoeSchedule,
        idx: usize,
        cfg: &MoeBlockConfig,
        mw: &MoeWeightSpans,
        [x, y, z]: [Span; 3],
    ) -> Result<Vec<JoinedNodeGroup>, String> {
        let mut w = mw.clone();
        for s in [&mut w.down_proj_w, &mut w.up_proj_w, &mut w.shared_w1, &mut w.shared_w2] {
            if self.matrices.contains_key(&s.address()) {
                *s = self.logical(base, *s)?;
            }
        }
        let nodes = sched.emit_program(idx, l, cfg, &w, x, y, z)?;
        let group = JoinedNodeGroup {
            nodes,
            reuse: sched.reuse_spans(idx).to_vec(),
            block_count: 0,
        };
        if sched.whole_chain() {
            let out = self.lower_prompt(l, base, group)?;
            if out.len() != 1 { return Err("split complete prompt train".into()); }
            sched.check_margins(&out[0].nodes)?;
            Ok(out)
        } else if sched.plain_prompt(idx) {
            self.lower_prompt(l, base, group)
        } else {
            self.lower_panels(l, base, group)
        }
    }

    // TODO(rusty-bends-overhaul): one ordered list owns both expert and unpack banks and releases every partial program on failure.
    pub(in crate::engine::nemochonk::cards) fn prepare_wide(
        &self,
        session: &mut DagSession,
        bank: &KernelBank,
        base: Span,
        sched: &WideMoeSchedule,
        cfg: &MoeBlockConfig,
        mw: &MoeWeightSpans,
        io: [Span; 3],
        order: StageOrder,
    ) -> Result<Vec<PreparedDag>, String> {
        let mut dags = vec![];
        let result = (|| -> Result<(), String> {
            for pi in 0..sched.program_count() {
                let mut bound = None;
                for (idx, g) in self
                    .wide(&ProbeLauncher::new()?, base, sched, pi, cfg, mw, io)?
                    .into_iter()
                    .enumerate()
                {
                    let mut take = |binder: &g2cf_exec::runtime::dag::DagBinder<'_>| -> Result<Vec<Node>, String> {
                        let all = match &mut bound {
                            Some(all) => all,
                            None => {
                                bound.insert(self.wide(&BankLauncher { binder, bank }, base, sched, pi, cfg, mw, io)?)
                            }
                        };
                        let unit = all.get_mut(idx).ok_or("missing wide unit")?;
                        if unit.reuse != g.reuse || unit.nodes.len() != g.nodes.len() {
                            return Err("trunk wide plan changed".into());
                        }
                        Ok(std::mem::take(&mut unit.nodes))
                    };
                    let dag = if g.nodes.iter().any(|n| matches!(n.op, Operation::CompactMme(_))) {
                        session.prepare_tiled_mixed_pipeline_reusing(&g.reuse, |b| Ok(take(b)?))
                    } else {
                        session.prepare_tiled_windows_reusing(&g.reuse, |b| {
                            let wired = b.with_tiled_reuse(take(b)?, &g.reuse)?;
                            order.issue(wired).map_err(Into::into)
                        })
                    }
                    .map_err(|e| e.to_string())?;
                    dags.push(dag);
                    session
                        .verify_program(dags.last().unwrap())
                        .map_err(|e| e.to_string())?;
                }
            }
            Ok(())
        })();
        if let Err(e) = result {
            for dag in dags {
                let _ = session.release(dag);
            }
            return Err(e);
        }
        Ok(dags)
    }
}
