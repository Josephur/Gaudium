//! Compiles the planned prompt programs, or builds them from ones the stage already holds.

use super::mask::{commit, Control, Mask};
use super::layout::{
    push_compute, release_fixed_if_unique, CachedPrefillFixed, CachedPrefillProgram, CachedPrefillStep,
    CachedSplitLoop, NextReadSpec, PlannedPrefillDag, PlannedSplitLoop,
    PrefillDagKind, PrefillDagRef, PrefillFixedKey, PrefillProgramKey, SplitCopySpec,
};
use super::options::{PrefillOptions, Reordered};
use super::plan::plan_cached_stage_prefill;
use super::record::{fingerprint, launches_in, touches, Recorded, Recorder};
use super::roles::{Listed, Role, Roles};
use super::super::window_fit::{undone, PrepareError};
use crate::engine::{direct_close::all as every, direct_prefix::release, direct_refusal::left_something};
use crate::engine::direct_abi::Pinned;
use crate::engine::nemochonk::cards::decode_cache::{ctx_bucket_for, PinnedLauncher};
use crate::engine::nemochonk::cards::direct_stage::{
    write_stage_stderr_line, BankLauncher, KernelBank, ScratchBump, PREFILL_MIXER_CHUNK_ROWS,
};
use crate::engine::nemochonk::cards::residual_write::{ResidualShape, ResidualWrite};
use crate::engine::nemochonk::cards::stage_loader::StageArenaPlan;
use crate::engine::nemochonk::experts::dense::{
    emit_final_head_chunks_with_scratch, emit_wres_read_norm, DenseFfnConfig,
};
use crate::engine::nemochonk::experts::moe::MoeBlockConfig;
use crate::engine::nemochonk::experts::weights::DensePrecision;
use crate::engine::nemochonk::experts::wide::MAX_WIDE_MOE_ROWS;
use crate::engine::nemochonk::recurrent::{GdpGeometry, GDP_CHUNK_TOKENS};
use crate::engine::nemochonk::sparse::{dsa_dag_predecessors, DsaGeometry, DsaStep};
use crate::engine::nemochonk::spec::NemoChonkSpec;
use crate::engine::nemochonk::state::BoundLaneState;
use g2cf_exec::{
    arena::Span,
    packets::dag::{Node, Operation},
    runtime::dag::{DagSession, PreparedDag},
};
use std::collections::BTreeMap;
use std::sync::Arc;

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_prefill_final_head(
    launcher: &dyn PinnedLauncher,
    arena: &StageArenaPlan,
    arena_base: Span,
    key: PrefillProgramKey,
    is_last_stage: bool,
    sub_rows: u32,
    norm_eps: f32,
    row_stream_bytes: u64,
    cur_streams: Span,
    block_work: Span,
    s_h_mix_pair: [Span; 2],
    mix_parity: usize,
    final_all_hidden_ready: bool,
    mask: Option<Mask>,
    on_pinned: &mut impl FnMut(&Pinned) -> Result<(), String>,
    dags: &mut Vec<PlannedPrefillDag>,
) -> Result<(Option<Span>, Option<(Span, Span)>), String> {
    let mut all_hidden: Option<Span> = None;
    let mut last_head: Option<(Span, Span)> = None;
    if is_last_stage && (key.want_all_hidden || key.want_last_row_head) {
        let (hsl, hp) = arena
            .head
            .as_ref()
            .ok_or("last stage missing HeadWeightsPlan")?;
        let hw = hp.bind(hsl.bind(arena_base)?)?;
        if key.want_all_hidden {
            let final_hidden_span = s_h_mix_pair[mix_parity];
            if !final_all_hidden_ready {
                let mut nodes = Vec::new();
                let _ = emit_wres_read_norm(
                    launcher,
                    hp.dim,
                    hp.num_streams,
                    sub_rows,
                    norm_eps,
                    cur_streams,
                    hw.final_read_logit,
                    hw.final_norm_w,
                    final_hidden_span,
                    &[],
                    &mut nodes,
                )?;
                push_compute(dags, nodes, Vec::new());
            }
            all_hidden = Some(final_hidden_span);
        }
        if key.want_last_row_head {
            let elem_bytes = hp.logit_elem_bytes();
            let mut h_sc = ScratchBump::new(block_work);
            let s_hfinal_1 = h_sc.take(hp.dim, 1, 2)?;
            let s_logits_1 = h_sc.take(hp.vocab_size, 1, elem_bytes)?;
            let fp8_scratch = match hp.precision {
                DensePrecision::Bf16 => None,
                DensePrecision::Fp8 => Some([
                    h_sc.take(hp.dim, 1, 1)?,
                    h_sc.take(64, 1, 4)?,
                    h_sc.take(hp.vocab_size, 1, 2)?,
                ]),
            };
            let last_row = if let Some(mask) = mask {
                let selected = h_sc.alloc(row_stream_bytes)?;
                let step = commit(cur_streams, selected, row_stream_bytes, mask.control(Control::Head)?)?;
                let mut nodes = Vec::new();
                append_dsa_steps(launcher, on_pinned, &[step], &[], &mut nodes)?;
                push_compute(dags, nodes, Vec::new());
                selected
            } else {
                cur_streams
                    .subspan(u64::from(sub_rows - 1) * row_stream_bytes, row_stream_bytes)
                    .map_err(|e| e.to_string())?
            };
            let chunks = emit_final_head_chunks_with_scratch(
                launcher,
                hp,
                &hw,
                norm_eps,
                last_row,
                s_hfinal_1,
                s_logits_1,
                fp8_scratch,
                1,
            )?;
            for ch in chunks {
                push_compute(dags, ch, Vec::new());
            }
            last_head = Some((s_hfinal_1, s_logits_1));
        }
    }
    Ok((all_hidden, last_head))
}

pub(super) fn apply_next_handoff(
    spec: NextReadSpec,
    is_last_blk: bool,
    cur_h_mix: &mut Option<Span>,
    cur_h_mix_fp8: &mut Option<(Span, Span)>,
    cur_h_sc: &mut Option<Span>,
    mix_parity: &mut usize,
    sc_parity: &mut usize,
    final_all_hidden_ready: &mut bool,
) {
    match spec {
        NextReadSpec::None => {
            *cur_h_mix = None;
            *cur_h_mix_fp8 = None;
            *cur_h_sc = None;
        }
        NextReadSpec::One { out1, .. } => {
            *mix_parity ^= 1;
            if is_last_blk {
                *final_all_hidden_ready = true;
                *cur_h_mix = None;
            } else {
                *cur_h_mix = Some(out1);
            }
            *cur_h_mix_fp8 = None;
            *cur_h_sc = None;
        }
        NextReadSpec::OneFp8 { out1_fp8, act_scale, .. } => {
            *cur_h_mix = None;
            if is_last_blk {
                *cur_h_mix_fp8 = None;
            } else {
                *mix_parity ^= 1;
                *cur_h_mix_fp8 = Some((out1_fp8, act_scale));
            }
            *cur_h_sc = None;
        }
        NextReadSpec::OneDual { out1, out1_fp8, act_scale, .. } => {
            *mix_parity ^= 1;
            *cur_h_mix = Some(out1);
            *cur_h_mix_fp8 = Some((out1_fp8, act_scale));
            *cur_h_sc = None;
        }
        NextReadSpec::Two { out1, out2, .. } => {
            *mix_parity ^= 1;
            *cur_h_mix = Some(out1);
            *cur_h_mix_fp8 = None;
            *cur_h_sc = Some(out2);
            *sc_parity ^= 1;
        }
        NextReadSpec::TwoDual { out1, out2, out1_fp8, act_scale, .. } => {
            *mix_parity ^= 1;
            *cur_h_mix = Some(out1);
            *cur_h_mix_fp8 = Some((out1_fp8, act_scale));
            *cur_h_sc = Some(out2);
            *sc_parity ^= 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_mixer_write_boundary(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    d: u32,
    s: u32,
    rows: u32,
    max_forget: f32,
    norm_eps: f32,
    streams_in: Span,
    update: Span,
    update_scale: Option<(Span, Span)>,
    write_logit: Span,
    retention_logit: Span,
    streams_out: Span,
    next: NextReadSpec,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    ResidualWrite::one([streams_in, streams_out], (update, update_scale), [write_logit, retention_logit], after.to_vec())
        .emit(launcher, on_pinned, ResidualShape { d, s, rows, max_forget, norm_eps }, next.read(), nodes)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_moe_write_boundary(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    d: u32,
    s: u32,
    rows: u32,
    max_forget: f32,
    norm_eps: f32,
    streams_in: Span,
    update: Span,
    extra_update: Span,
    extra_scale: Option<(Span, Span)>,
    write_logit: Span,
    retention_logit: Span,
    streams_out: Span,
    next: NextReadSpec,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    ResidualWrite {
        r_in: streams_in,
        u0: update,
        u0_scale: None,
        u1: Some(extra_update),
        u1_scale: extra_scale,
        write_logit,
        retention_logit,
        r_out: streams_out,
        deps: after.to_vec(),
    }
    .emit(launcher, on_pinned, ResidualShape { d, s, rows, max_forget, norm_eps }, next.read(), nodes)
}

/// Appends a sequence of [`DsaStep`]s using [`dsa_dag_predecessors`] onto `nodes`, anchoring all
/// root steps on `entry_deps`, and returns the sink node indices (nodes with no internal dependents).
pub(super) fn append_dsa_steps(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    steps: &[DsaStep],
    entry_deps: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<Vec<usize>, String> {
    if steps.is_empty() {
        return Ok(entry_deps.to_vec());
    }
    let preds = dsa_dag_predecessors(steps, &[]).map_err(|e| e.to_string())?;
    let mut has_child = vec![false; steps.len()];
    for p_list in &preds {
        for &p in p_list {
            has_child[p] = true;
        }
    }
    let base = nodes.len();
    for (i, step) in steps.iter().enumerate() {
        let after = if preds[i].is_empty() {
            entry_deps.to_vec()
        } else {
            preds[i].iter().map(|&p| base + p).collect()
        };
        let op = match step {
            DsaStep::Product(op) => op.clone(),
            DsaStep::Kernel(p, tensors, scalars) => {
                on_pinned(p)?;
                Operation::Tpc(launcher.launch_pinned(p, tensors, scalars)?)
            }
        };
        nodes.push(Node { op, after });
    }
    let sinks: Vec<usize> = (0..steps.len())
        .filter(|&i| !has_child[i])
        .map(|i| base + i)
        .collect();
    Ok(sinks)
}

/// Programs another program of the stage already holds, to build a new one from.
pub(crate) enum PrefillDonor {
    /// The same tile of other users: equal programs that touch no user's state are shared.
    CrossLane(Vec<Arc<CachedPrefillFixed>>),
    /// The same tile of the same user at other context lengths: every equal program of `own` is
    /// shared, and of `others` what [`Self::CrossLane`] shares.
    SameUser { own: Vec<Arc<CachedPrefillFixed>>, others: Vec<Arc<CachedPrefillFixed>> },
}

impl PrefillDonor {
    pub(crate) fn release_if_unique(self, session: &mut DagSession) -> Result<(), Box<dyn std::error::Error>> {
        match self {
            Self::CrossLane(all) => every(all.into_iter().map(|a| release_fixed_if_unique(a, session))),
            Self::SameUser { own, others } => every(own.into_iter().chain(others).map(|a| release_fixed_if_unique(a, session))),
        }
    }

    /// What may be shared, by [`fingerprint`].
    // TODO(proof #1217): a program of another user is offered only if it touches no user's state.
    fn programs(&self) -> BTreeMap<u128, (Arc<PreparedDag>, Option<Roles>)> {
        let (own, others) = match self {
            Self::CrossLane(all) => ([].as_slice(), all.as_slice()),
            Self::SameUser { own, others } => (own.as_slice(), others.as_slice()),
        };
        let mut found = BTreeMap::new();
        for (all, other_users) in [(own, false), (others, true)] {
            for fixed in all {
                for (i, ((&key, dag), &free)) in fixed.dag_keys.iter().zip(&fixed.dags).zip(&fixed.lane_invariant).enumerate() {
                    if key != 0 && (free || !other_users) {
                        found.entry(key).or_insert_with(|| (Arc::clone(dag), fixed.roles.get(i).cloned().flatten()));
                    }
                }
            }
        }
        found
    }
}

/// Where one planned program went.
enum Placed {
    Fixed(usize),
    Ctx(usize),
}

impl Placed {
    fn dag(&self) -> PrefillDagRef {
        match *self {
            Self::Fixed(i) => PrefillDagRef::Fixed(i),
            Self::Ctx(i) => PrefillDagRef::Ctx(i),
        }
    }
}

/// Builds the programs of one tile and keeps them until they are handed over or released.
struct Builder<'a> {
    session: &'a mut DagSession,
    bank: &'a KernelBank,
    options: PrefillOptions,
    launches: std::slice::Iter<'a, Recorded>,
    shared: BTreeMap<u128, (Arc<PreparedDag>, Option<Roles>)>,
    /// Only programs that touch no user's state are shared.
    other_users: bool,
    /// The state of all users.
    held: [Span; 2],
    orders: Vec<Reordered>,
    dags: Vec<Arc<PreparedDag>>,
    dag_keys: Vec<u128>,
    lane_invariant: Vec<bool>,
    ctx_dags: Vec<PreparedDag>,
    /// The mixer timing asks what each step does. Without it the two lists stay empty.
    timed: bool,
    roles: Vec<Option<Roles>>,
    ctx_roles: Vec<Option<Roles>>,
    reach: BTreeMap<PrefillDagRef, crate::engine::nemochonk::sparse::KeyReach>,
}

impl Builder<'_> {
    fn build(&mut self, kind: &PrefillDagKind, nodes: Vec<Node>, reuse: &[Span], launches: &[Recorded]) -> Result<(PreparedDag, Option<Roles>), String> {
        let copies = (self.timed && matches!(kind, PrefillDagKind::Edma)).then(|| vec![Role::Copy; nodes.len()].into());
        let (timed, mut roles) = (self.timed, copies);
        let mut nodes = Some(nodes);
        let mut once = || nodes.take().ok_or("a program was asked for its steps twice");
        let done = match kind {
            PrefillDagKind::Edma => self.session.prepare(|_| Ok(once()?)),
            PrefillDagKind::Compute | PrefillDagKind::AttentionWave => {
                let (order, bank, orders) = (self.options.order_of(kind), self.bank, &mut self.orders);
                self.session.prepare_tiled_windows_reusing(reuse, |binder| {
                    let mut nodes = once()?;
                    let launcher = BankLauncher { binder, bank };
                    let kernels = nodes.iter_mut().filter(|n| matches!(n.op, Operation::Tpc(_)));
                    for (node, launch) in kernels.zip(launches) {
                        node.op = Operation::Tpc(launch.launch(&launcher)?);
                    }
                    // (before the edges of reuse, which are no data)
                    let listed = if timed { Listed::of(&nodes, launches) } else { None };
                    let issued = order.issue(binder.with_tiled_reuse(nodes, reuse)?, orders)?;
                    #[cfg(feature = "rapid-stage")]
                    let issued = crate::engine::nemochonk::cards::direct_stage::rapid::issue(issued)?;
                    roles = listed.and_then(|l| l.follow(&issued));
                    Ok(issued)
                })
            }
            PrefillDagKind::SplitLoop(_) | PrefillDagKind::WideMoe(_) => return Err("not a program of its own".into()),
        };
        Ok((done.map_err(|e| e.to_string())?, roles))
    }

    fn keep(&mut self, (dag, roles): (Arc<PreparedDag>, Option<Roles>), key: u128, free: bool) -> usize {
        if self.timed {
            self.roles.push(roles);
        }
        self.dags.push(dag);
        self.dag_keys.push(key);
        self.lane_invariant.push(free);
        self.dags.len() - 1
    }

    // TODO(proof #1217): a program of another user is taken only if it holds the same steps
    // and touches no user's state; each launch goes to the program that asked for it.
    fn place(&mut self, dag: PlannedPrefillDag) -> Result<Placed, String> {
        let PlannedPrefillDag { kind, nodes, reuse, reach, ctx_dependent, .. } = dag;
        let (launches, rest) = self
            .launches
            .as_slice()
            .split_at_checked(launches_in(&nodes))
            .ok_or("internal: a prompt program has more kernels than were recorded")?;
        self.launches = rest.iter();
        let placed = if ctx_dependent {
            let (built, roles) = self.build(&kind, nodes, &reuse, launches)?;
            self.ctx_dags.push(built);
            if self.timed {
                self.ctx_roles.push(roles);
            }
            Placed::Ctx(self.ctx_dags.len() - 1)
        } else {
            let free = !touches(&nodes, &reuse, launches, &self.held);
            let key = fingerprint(&nodes, &reuse, launches);
            let dag = match self.shared.get(&key).filter(|_| free || !self.other_users) {
                Some(dag) => {
                    #[cfg(feature = "rapid-stage")]
                    crate::engine::nemochonk::cards::direct_stage::rapid::note_reused_kernels(
                        launches.iter().map(Recorded::file),
                    );
                    dag.clone()
                }
                None => {
                    let (dag, roles) = self.build(&kind, nodes, &reuse, launches)?;
                    (Arc::new(dag), roles)
                }
            };
            Placed::Fixed(self.keep(dag, key, free))
        };
        self.reach.extend(reach.map(|r| (placed.dag(), r)));
        Ok(placed)
    }

    /// The copies before or after one pass of a loop.
    fn place_copies(&mut self, copies: &[SplitCopySpec]) -> Result<usize, String> {
        let nodes = copies.iter().map(|c| c.to_node()).collect::<Result<Vec<_>, _>>()?;
        let free = !copies.iter().any(|c| self.held.iter().any(|h| c.src.overlaps(*h) || c.dst.overlaps(*h)));
        let key = fingerprint(&nodes, &[], &[]);
        let dag = match self.shared.get(&key).filter(|_| free || !self.other_users) {
            Some(dag) => dag.clone(),
            None => {
                let (dag, roles) = self.build(&PrefillDagKind::Edma, nodes, &[], &[])?;
                (Arc::new(dag), roles)
            }
        };
        Ok(self.keep(dag, key, free))
    }

    fn place_loop(&mut self, l: PlannedSplitLoop) -> Result<CachedSplitLoop, String> {
        let copies_in = l.per_chunk_in_copies.iter().map(|c| self.place_copies(c)).collect::<Result<Vec<_>, _>>()?;
        let body = l.body.into_iter().map(|d| self.place(d)).collect::<Result<Vec<_>, _>>()?;
        let copies_out = l.per_chunk_out_copies.iter().map(|c| self.place_copies(c)).collect::<Result<Vec<_>, _>>()?;
        let fixed = |ids: &[usize]| ids.iter().map(|&i| PrefillDagRef::Fixed(i)).collect();
        Ok(CachedSplitLoop {
            per_chunk_edma_in: fixed(&copies_in),
            body: body.iter().map(Placed::dag).collect(),
            per_chunk_edma_out: fixed(&copies_out),
        })
    }

    fn release(self) -> Result<(), Box<dyn std::error::Error>> {
        release(self.session, self.dags.into_iter().filter_map(Arc::into_inner).chain(self.ctx_dags))
    }

    fn log_orders(&self, rank: usize, key: PrefillProgramKey) {
        let Some(first) = self.orders.first() else { return };
        let (steps, moved) = self.orders.iter().fold((0, 0), |(s, m), o| (s + o.steps, m + o.moved));
        write_stage_stderr_line(&format!(
            "[nemochonk] stage {rank} prefill rows {} ctx={} lane={}: order=time programs={} steps={steps} moved={moved} first={} listed={}\n",
            key.sub_rows, key.ctx_bucket, key.lane, self.orders.len(), first.digest, first.listed,
        ));
    }
}

impl PrefillProgramKey {
    pub(super) fn mask_slab(self, options: PrefillOptions) -> bool {
        options.mask_tail
            && self.expert_class == crate::engine::nemochonk::cards::decode_cache::ExpertClass::Reading
            && self.sub_rows.is_power_of_two()
            && self.sub_rows <= PREFILL_MIXER_CHUNK_ROWS
    }

    // TODO(proof #1217): only a failed plan or a fully released build before dispatch
    // can fall back. The caller runs the real rows once, without any padded input.
    fn unbuilt<T>(self, options: PrefillOptions, checked: bool, error: String) -> Result<Option<T>, String> {
        // TODO(proof #1217): a full pool reaches the caller's reclaim and retry
        // path, including the final idle flush, even for optional prompt programs.
        if checked || left_something(&error) || !self.mask_slab(options) || matches!(PrepareError::released(error.clone()), PrepareError::Full(_)) {
            return Err(error);
        }
        write_stage_stderr_line(&format!(
            "[nemochonk] skipping optional prompt T={} ctx={} lane={} (using plain rows): {error}\n",
            self.sub_rows, self.ctx_bucket, self.lane,
        ));
        Ok(None)
    }
}

#[test]
fn masked_prefill_build_failure_returns_to_plain_rows() {
    use crate::engine::nemochonk::cards::decode_cache::ExpertClass;
    let key = PrefillProgramKey {
        full_only: false, lane: 0, sub_rows: 1024, ctx_bucket: 65_536, state_parity: 0,
        conv_slot_in: 0, border_row_offset: 0, want_all_hidden: true, want_last_row_head: true,
        expert_class: ExpertClass::Reading,
    };
    let opts = PrefillOptions { mask_tail: true, ..Default::default() };
    let fail = |k: PrefillProgramKey, opts, checked| k.unbuilt::<()>(opts, checked, "failed bind".into());
    assert_eq!(fail(key, opts, false), Ok(None));
    let full = format!("compile_cached_prefill_program dag[10/191]: {}", g2cf_exec::packets::PacketError::CommandSpace);
    let refusal = key.unbuilt::<()>(opts, false, full.clone()).unwrap_err();
    assert_eq!(refusal, full);
    assert!(matches!(PrepareError::released(refusal), PrepareError::Full(_)));
    let left = undone("failed bind".into(), Err("program 3 busy".into()));
    assert_eq!(key.unbuilt::<()>(opts, false, left.clone()), Err(left), "a build that left a program behind has no fallback");
    assert!(fail(key, PrefillOptions::default(), false).is_err());
    assert!(fail(key, opts, true).is_err());
    assert!(fail(PrefillProgramKey { expert_class: ExpertClass::Writing, ..key }, opts, false).is_err());
    assert!(fail(PrefillProgramKey { sub_rows: 2048, ..key }, opts, false).is_err());
}

/// Compiles a [`CachedPrefillProgram`] on a live [`DagSession`]: one planning pass finds the
/// kernels, launches and reuse spans, then each program is prepared once or taken from `donor`.
///
/// The caller still holds `donor` and drops it afterwards ([`PrefillDonor::release_if_unique`]).
// TODO(proof #1217): a program built from a donor runs the same steps in the same order as
// one planned from nothing, and a failed build releases exactly what it prepared.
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
    donor: Option<&PrefillDonor>,
) -> Result<Option<CachedPrefillProgram>, String> {
    let checked = arena.formats.checked_tiles(arena.border_rows);
    let mut to_stage = BTreeMap::new();
    let mut pin = |p: &Pinned| {
        to_stage.insert(p.file, p.spec);
        Ok(())
    };
    let rec = Recorder::new()?;
    let planned = plan_cached_stage_prefill(
        &rec, spec, arena, arena_base, sram_arena, bound_lane, gdp_geom, dsa_geom, dense_cfgs, moe_cfgs,
        gdp_index_of_block, sparse_index_of_block, key, use_wide_moe, options, &mut pin,
    ).and_then(|mut p| {
        options.dag_order.group(&mut p.dags)?;
        Ok(p)
    });
    let mut plan = match planned {
        Ok(p) => p,
        Err(e) => return key.unbuilt(options, checked, e),
    };
    let dags = std::mem::take(&mut plan.dags);
    let launches = rec.into_launches();
    for (file, kernel) in &to_stage {
        bank.ensure_staged(session, file, kernel)?;
    }

    let mut b = Builder {
        session,
        bank,
        options,
        launches: launches.iter(),
        shared: donor.map(PrefillDonor::programs).unwrap_or_default(),
        other_users: matches!(donor, Some(PrefillDonor::CrossLane(_))),
        held: [arena.state_arena.bind(arena_base)?, bound_lane.lane_span],
        orders: Vec::new(),
        dags: Vec::new(),
        dag_keys: Vec::new(),
        lane_invariant: Vec::new(),
        ctx_dags: Vec::new(),
        timed: crate::engine::nemochonk::cards::direct_stage::mixer_timing::on(),
        roles: Vec::new(),
        ctx_roles: Vec::new(),
        reach: BTreeMap::new(),
    };
    let mut steps = Vec::with_capacity(dags.len());
    let (count, nodes) = (dags.len(), dags.iter().map(PlannedPrefillDag::node_count).sum::<usize>());
    let placed = dags.into_iter().enumerate().try_for_each(|(i, dag)| {
        let failed = |e: String| {
            format!(
                "compile_cached_prefill_program dag[{i}/{count}] (lane={} T={} ctx={}): {e}",
                key.lane, key.sub_rows, key.ctx_bucket
            )
        };
        match dag.kind {
            PrefillDagKind::WideMoe(wide) => {
                steps.push(CachedPrefillStep::WideMoe(wide));
            }
            PrefillDagKind::SplitLoop(l) => {
                let step = b.place_loop(l).map_err(failed)?;
                steps.push(CachedPrefillStep::SplitLoop(step));
            }
            _ => {
                let placed = b.place(dag).map_err(failed)?;
                steps.push(CachedPrefillStep::Prepared(placed.dag()));
            }
        }
        Ok(())
    });
    let placed = placed.and_then(|()| match b.launches.len() {
        0 => Ok(()),
        n => Err(format!("internal: {n} recorded launches belong to no prompt program")),
    });
    if let Err(e) = placed {
        return key.unbuilt(options, checked, undone(e, b.release()));
    }
    b.log_orders(arena.rank, key);
    let Builder { dags, dag_keys, lane_invariant, ctx_dags, roles, ctx_roles, reach, .. } = b;
    let fixed = Arc::new(CachedPrefillFixed {
        key: PrefillFixedKey::from_program_key(key),
        ctrl: plan.ctrl,
        dags,
        dag_keys,
        lane_invariant,
        roles,
        next_conv_slot: plan.next_conv_slot,
        all_hidden: plan.all_hidden,
        last_head: plan.last_head,
        block_work: plan.block_work,
    });
    Ok(Some(CachedPrefillProgram {
        ctrl: fixed.ctrl.clone(),
        ctx_dags,
        ctx_roles,
        steps,
        next_conv_slot: fixed.next_conv_slot,
        all_hidden: fixed.all_hidden,
        last_head: fixed.last_head,
        block_work: fixed.block_work,
        total_nodes: nodes,
        reach,
        fixed,
    }))
}

/// Validates whether a stage segment can run on the cached wide-prefill path.
pub(crate) fn can_use_cached_prefill(
    bypass_cache: bool,
    snapshot_for_rollback: bool,
    has_probes_or_taps: bool,
    want_all_logits: bool,
    cur_pos: u64,
    sub_rows: u32,
    valid_rows: u32,
    conv_slots: &[u32],
    max_len: u32,
) -> Option<(u32, u32)> {
    if bypass_cache
        || snapshot_for_rollback
        || has_probes_or_taps
        || want_all_logits
        || valid_rows == 0 || valid_rows > sub_rows
        || sub_rows < 32
        || !sub_rows.is_multiple_of(GDP_CHUNK_TOKENS)
        || (sub_rows > MAX_WIDE_MOE_ROWS && !sub_rows.is_multiple_of(PREFILL_MIXER_CHUNK_ROWS))
        || !cur_pos.is_multiple_of(u64::from(GDP_CHUNK_TOKENS))
    {
        return None;
    }
    let first_conv = conv_slots.first().copied().unwrap_or(0);
    if !conv_slots.iter().all(|&c| c == first_conv) {
        return None;
    }
    let ctx_bucket = ctx_bucket_for(cur_pos.checked_add(u64::from(valid_rows))?, max_len).ok()?;
    Some((ctx_bucket, first_conv))
}
