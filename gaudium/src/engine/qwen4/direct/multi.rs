//! Single-lane BF16 Qwen4 replay. Keep the width programs independent
//! in the command arena and share only the model and activation bindings.
use super::{
    abi,
    experts, hc,
    planner::{in_parallel, RowsBindings, RowsPlan, Widths},
    point, replay,
    resident::Result,
    rows,
    weights::packed,
    Program,
};
use crate::engine::direct_abi;
use crate::engine::direct_dense;
use crate::engine::direct_experts::{self, group, Buffers, Layer, Part, Pass, SlotShape, Step};
use crate::engine::direct_gdn;
use crate::engine::qwen4::{split_layer, KV_CHUNK};
use crate::engine::shared::lease::Lease;
use crate::graph::{DataType, NodeIoView, TensorView};
use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE},
    kernel::Kernel,
    packets::dag::{CompactTrain, Node, Operation, ParallelGemm},
    runtime::dag::{DagBinder, DagSession, PreparedDag, ResidentBuffer, StagedKernel},
    tpc::{Authenticated, Cache, Tensor},
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm, Input, PairedReduction};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

const LAYERS: usize = 40;
#[cfg(test)]
pub(super) const ROUTES: u64 = 128 << 10;
/// The SDK's arena for the route tables of every width a session loads (`COMPACT_ROUTE_BYTES`).
pub(super) const ROUTE_ARENA: u64 = 1 << 20;

/// Route table bytes of a step: one word for each MME descriptor its lowering issues, in whole
/// cache lines. The firmware's limit of 65,536 entries holds for one program, and each drained
/// section of a step is its own, so a step may need more. The attention of a wide tile for the
/// [`front`] of the context takes its words from the same table and may issue more products, and so
/// does that of a narrow step [`live::behind`] the rows that take groups.
// TODO(proof #1217): 4 * (descriptors of the step) <= route_bytes(p) <= ROUTE_ARENA, and
// both parities issue the same descriptors.
pub(super) fn route_bytes(p: &RowsPlan) -> Result<u64> {
    if let Some(&bytes) = p.routes.get() {
        return Ok(bytes);
    }
    let front = front(p.max_ctx).filter(|_| p.prompt_only).map(|until| Reach { until, in_place: false, behind: false });
    let bytes = [Some(Reach::whole(p)), front, live::behind(p)].into_iter().flatten().map(|reach| reach_route_bytes(p, reach)).try_fold(0, |most, bytes| Ok::<_, Box<dyn std::error::Error>>(most.max(bytes?)))?;
    Ok(*p.routes.get_or_init(|| bytes))
}

/// [`route_bytes`] of the step's program for the positions of `reach`.
fn reach_route_bytes(p: &RowsPlan, reach: Reach) -> Result<u64> {
    let [model, scratch, id_lines, storage] = step_spans(p, ROUTE_ARENA)?;
    let step = Bound { p, b: p.bind(model, scratch)?, odd: false, id_lines, prefill_commit: false }.lower_reach(storage, reach)?;
    let words: u64 = step.ops.iter().map(|op| u64::from(op.wds())).sum();
    Ok((4 * words).next_multiple_of(CACHE_LINE))
}

/// The steps a program serves, and how its attention reads the K/V cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Reach {
    /// Its steps end at or before this position.
    pub(super) until: u64,
    /// The cache is read where it lies ([`in_place`]), not gathered row by row.
    pub(super) in_place: bool,
    /// Its steps start behind the positions whose rows take groups ([`groups`]), so none does.
    pub(super) behind: bool,
}

impl Reach {
    fn whole(p: &RowsPlan) -> Self {
        Self { until: p.max_ctx, in_place: false, behind: false }
    }
    /// The positions whose index scores the program computes, in whole activations of the index
    /// product. A step of several lanes, whose cursors differ, always scores them all.
    // TODO(proof #1217): until <= index(p) <= max_ctx.
    fn index(self, p: &RowsPlan) -> u64 {
        if p.batched || p.slot_spec.is_some() {
            return p.max_ctx;
        }
        self.until.next_multiple_of(INDEX_STEP).min(p.max_ctx)
    }
}

/// Positions of one activation of the index product: 4,096 blocks of 4 positions.
const INDEX_STEP: u64 = 4 * 4096;

/// Positions the second program of a wide prompt tile covers: a quarter of the loaded context, in
/// whole activations of the index product (4,096 blocks of 4 positions). The product is planned
/// over the whole context, and this program leaves out the activations past these positions.
/// `None`: the context is too short to gain by it.
// TODO(proof #1217): 0 < front < max_ctx, and a tile that ends at or before `front`
// reads no index score past it: the scores of a row stop at the row's own position.
fn front(max_ctx: u64) -> Option<u64> {
    let front = (max_ctx / 4).next_multiple_of(INDEX_STEP);
    (2 * front <= max_ctx).then_some(front)
}

/// The fronts of a context of `max_ctx` positions that the narrow steps have programs for, the
/// longest first: each a quarter of the one before ([`front`]). The index product of a step reads
/// the block keys of all positions of its program, whatever the cursor.
// TODO(proof #1217): the fronts fall strictly and are whole activations of the product.
fn fronts(max_ctx: u64) -> impl Iterator<Item = u64> {
    std::iter::successors(front(max_ctx), |&at| front(at))
}

/// Whether the route tables of these widths fit the arena they share.
// TODO(proof #1217): the sum of route_bytes over the widths of one load <= ROUTE_ARENA.
pub(super) fn routes_fit(plans: &[RowsPlan]) -> Result<bool> {
    let mut left = ROUTE_ARENA;
    for p in plans {
        let Some(rest) = left.checked_sub(route_bytes(p)?) else { return Ok(false) };
        left = rest;
    }
    Ok(true)
}

/// The expert pass of a step of `t` rows, packed into lists of `slots`.
pub(super) const fn step_experts(t: u64, slots: SlotShape) -> Pass {
    Pass { rows: t, routes: 8, experts: 256, slots }
}
// TODO(proof #1217): one ID line per row, followed by 40 disjoint expert regions.
pub(super) const fn route_batches(t: u64) -> u64 {
    // TODO(proof #1217): 8*T assignments across D <= 256 experts
    // need at most D + floor((8*T - D) / C) slots, C = 8 up to 64 rows and 64 above:
    // 288 slots at T = 64, 268 at 128, 284 at 256 and 316 at 512, all in 5 lists of 64.
    step_experts(t, SlotShape::of_rows(t)).lists()
}

/// HBM a single-card Direct load may plan, SDK reservations included: the card's own HBM less
/// SCAL's fixed pools ([`crate::engine::direct_hbm`]).
#[cfg(test)]
pub(super) fn hbm_limit() -> std::result::Result<u64, String> {
    crate::engine::direct_hbm::limit()
}

/// HBM a Direct load of `cfg` may plan, resolving `cfg`'s own PCI placement (or the default card)
/// and tightening by any explicit `cfg.hbm_limit_bytes` cap.
pub(super) fn hbm_limit_for(cfg: &crate::engine::EngineConfig) -> std::result::Result<u64, String> {
    crate::engine::direct_hbm::limit_for(cfg)
}

/// Adds single-lane prompt widths to `taken` (whose first plan sets the model layout): from each
/// tier, widest first, the first width whose replay plan shares that layout and packed weights
/// and with which the route arena and `fits` still admit the whole set. A tier whose widths all fail adds nothing,
/// so a wider tile never makes a load fail that fits with narrower ones.
// TODO(proof #1217): every plan in `taken` shares taken[0]'s layout and catalog, each
// tier adds at most one width, and a width stays only if `fits` admitted the set holding it.
pub(super) fn widen(widths: &mut Widths<'_>,
    taken: &mut Vec<RowsPlan>,
    tiers: &[&[u64]],
    mut fits: impl FnMut(&[RowsPlan]) -> Result<bool>,
) -> Result<()> {
    let first = taken.first().ok_or("no base plan to widen")?;
    let (layout, banks) = (first.layout.clone(), packed::catalog(first)?);
    for tier in tiers {
        // A long replay step splits its indexer into row panels of 16 prompt positions or
        // more. Each must fit one completion window.
        let rows = tier.iter().filter(|&&t| super::planner::indexer_fits(t.min(16), widths.max_ctx()));
        // (a wide tile in less workspace takes a program more a layer, so it comes second)
        let forms: Vec<_> = rows
            .flat_map(|&t| [(t, false), (t, true)].into_iter().take(if super::wide_prompt::is_wide_rows(t) { 2 } else { 1 }))
            .collect();
        for (i, &form) in forms.iter().enumerate() {
            if i == 1 {
                // (the widest does not fit, so the others are asked for)
                widths.ahead(&forms[1..])?;
            }
            let p = widths.plan(form)?;
            if p.layout != layout || !packed::uses_only(&p, &banks)? {
                return Err("incompatible Qwen4 Direct prompt and decode layouts".into());
            }
            taken.push(p);
            if routes_fit(taken)? && fits(taken)? {
                break;
            }
            taken.pop();
        }
    }
    Ok(())
}

pub(super) const fn line_bytes(t: u64) -> u64 {
    t * CACHE_LINE + LAYERS as u64 * step_experts(t, SlotShape::of_rows(t)).line_bytes()
}
fn route(t: u64) -> Option<Program> {
    use g2cf_exec::tpc::{
        Element::{Bf16, F32, I32},
        Operand::{Input, Output},
    };
    let p = point::contract("gaudium_moe_route")?;
    macro_rules! row {
        ($n:literal) => {{
            const ABI: abi::Signature = abi::signature!(
                &[
                    Input(F32),
                    Input(Bf16),
                    Output(I32),
                    Output(F32),
                    Output(Bf16),
                    Output(F32),
                    Output(Bf16),
                ],
                &[
                    &[256, $n],
                    &[1, $n],
                    &[8, $n],
                    &[8, $n],
                    &[256, $n],
                    &[192, 2, $n],
                    &[8, $n],
                ],
                &[8, 1],
                abi::grid([$n, 1], ($n as u32).div_ceil(16)),
            );
            ABI.program(p.file, p.spec.text_sha384, |a, s, g| ABI.check(a, s, g))
        }};
    }
    match t {
        1 => Some(p),
        2 => Some(row!(2)),
        4 => Some(row!(4)),
        8 => Some(row!(8)),
        16 => Some(row!(16)),
        32 => Some(row!(32)),
        64 => Some(row!(64)),
        _ => None,
    }
}
/// The kernel of a shared node in a step of `t` rows over `ctx` positions. Every shared node
/// of every plan is bound here, so a mode reaches a kernel at all contexts or at none.
// TODO(proof #1217): for a given (guid, t) the kernel's text is the same at every
// admitted context, batched or not.
fn contract(guid: &str, t: u64, ctx: u64, batched: bool) -> Option<Program> {
    if let Some(p) = replay::contract(guid, t) {
        return if batched { Some(p) } else { replay::contract_ctx(guid, t, ctx) };
    }
    if guid == "gaudium_moe_route" {
        return route(t);
    }
    if t == 1 {
        return point::contract(guid).or_else(|| hc::contract(guid));
    }
    let r = point::rows::Rows::new(t).ok()?;
    point::rows::contract(guid, r).or_else(|| hc::rows::contract(guid, r))
}

enum Work {
    Matrix(Operation),
    Kernel(Program, Vec<Tensor>, Vec<u32>),
    Routed(CompactTrain, u32),
}
impl From<Step> for Work {
    fn from(step: Step) -> Self {
        match step {
            Step::Kernel(p, args, scalars) => Self::Kernel(p, args, scalars),
            Step::Routed(train, descriptors) => Self::Routed(train, descriptors),
        }
    }
}
impl From<direct_gdn::Step> for Work {
    fn from(step: direct_gdn::Step) -> Self {
        match step {
            direct_gdn::Step::Product(op) => Self::Matrix(op),
            direct_gdn::Step::Kernel(p, args, scalars) => Self::Kernel(p, args, scalars),
        }
    }
}
impl Work {
    fn kernel(p: Program, args: Vec<Tensor>) -> Result<Self> {
        Step::kernel(p, args, None).map(Self::from)
    }
    fn stock(&self) -> u32 {
        match self {
            Self::Matrix(Operation::Gemm(m)) => m.tile_count(),
            Self::Matrix(Operation::Fp32(m)) => m.tile_count(),
            Self::Matrix(Operation::DenseF32(m)) => m.tile_count(),
            Self::Matrix(Operation::Reduction(_)) => 2,
            Self::Matrix(_) => unreachable!(),
            _ => 0,
        }
    }
    /// The address ranges an operation that is no routed product reads, and those it writes.
    fn operands(&self) -> [Vec<std::ops::Range<u64>>; 2] {
        let (mut reads, mut writes) = (Vec::new(), Vec::new());
        match self {
            Self::Matrix(op) => {
                let spans = match op {
                    Operation::Gemm(m) => m.matrix_spans(),
                    Operation::Fp32(m) => m.matrix_spans(),
                    Operation::DenseF32(m) => m.matrix_spans(),
                    Operation::Reduction(m) => m.matrix_spans(),
                    _ => unreachable!(),
                };
                let [a, b, c] = spans.map(|(at, bytes)| at..at + bytes);
                (reads, writes) = (vec![a, b], vec![c]);
            }
            Self::Kernel(p, args, _) => {
                for (arg, operand) in args.iter().zip(p.spec.operands) {
                    let buffer = arg.buffer.address()..arg.buffer.address() + arg.buffer.bytes();
                    if matches!(operand, g2cf_exec::tpc::Operand::Output(_)) { writes.push(buffer) } else { reads.push(buffer) }
                }
            }
            Self::Routed(..) => unreachable!(),
        }
        [reads, writes]
    }
    fn wds(&self) -> u32 {
        if let Self::Routed(_, n) = self {
            *n
        } else {
            self.stock()
        }
    }
    fn bind(&self, binder: &DagBinder<'_>, set: &Active<'_>) -> Result<Operation> {
        match self {
            Self::Matrix(op) => Ok(op.clone()),
            Self::Kernel(p, args, scalars) => {
                #[cfg(feature = "rapid-family")]
                {
                    let (handle, k, words) = set.get(p.file).ok_or("unstaged kernel")?;
                    let launch = binder
                        .tpc_launch(*handle, k, args, scalars, p.space, Cache::Prefetch)
                        .map_err(|e| format!("{} activation: {e}", p.file))?;
                    if super::fp8::cast_lanes(p.file).is_none() {
                        crate::engine::rapid_family::record_tpc_launch(
                            &launch, p.file, p.spec, *words, args, scalars, p.space,
                        );
                    }
                    return Ok(Operation::Tpc(launch));
                }
                #[cfg(not(feature = "rapid-family"))]
                {
                    let (handle, k) = set.get(p.file).ok_or("unstaged kernel")?;
                    Ok(Operation::Tpc(
                        binder
                            .tpc_launch(*handle, k, args, scalars, p.space, Cache::Prefetch)
                            .map_err(|e| format!("{} activation: {e}", p.file))?,
                    ))
                }
            }
            Self::Routed(train, _) => Ok(Operation::CompactMme(train.clone())),
        }
    }
}

struct Image(Program, Vec<u8>);
pub(super) struct Library(BTreeMap<&'static str, Image>);
/// The kernels of a library by their files, and which text each is.
struct Auth<'a> {
    kernels: BTreeMap<&'static str, Authenticated<'a>>,
    texts: BTreeMap<&'static str, [u8; 48]>,
    #[cfg(feature = "rapid-family")]
    words: BTreeMap<&'static str, Option<g2cf_exec::tpc::U32Slice>>,
}
impl<'a> std::ops::Deref for Auth<'a> {
    type Target = BTreeMap<&'static str, Authenticated<'a>>;
    fn deref(&self) -> &Self::Target {
        &self.kernels
    }
}
impl std::ops::DerefMut for Auth<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.kernels
    }
}
#[cfg(feature = "rapid-family")]
type Active<'a> = BTreeMap<
    &'static str,
    (
        StagedKernel,
        &'a Authenticated<'a>,
        Option<g2cf_exec::tpc::U32Slice>,
    ),
>;
#[cfg(not(feature = "rapid-family"))]
type Active<'a> = BTreeMap<&'static str, (StagedKernel, &'a Authenticated<'a>)>;
impl Library {
    /// The kernels of a step, each launched on one grid.
    fn load(ops: &[Work], dir: &Path) -> Result<Self> {
        let mut out = Self(BTreeMap::new());
        out.add(ops, dir)?;
        for w in ops {
            if let Work::Kernel(p, _, _) = w {
                let held = &out.0[p.file].0;
                // The channel scale launches one grid per product width.
                if p.file != crate::engine::direct_fp8::CHSCALE_FILE && (held.space, held.scalars) != (p.space, p.scalars) {
                    return Err(format!("inconsistent kernel launch {}", p.file).into());
                }
            }
        }
        Ok(out)
    }
    /// Reads the kernels of `ops` that the library does not hold yet. A form of a step launches
    /// those the step has too, on the grid of its own positions.
    fn add(&mut self, ops: &[Work], dir: &Path) -> Result<()> {
        let out = &mut self.0;
        for w in ops {
            if let Work::Kernel(p, _, _) = w {
                let image = match out.entry(p.file) {
                    std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::btree_map::Entry::Vacant(e) => {
                        let bytes = match super::fp8::cast_lanes(p.file) {
                            Some(lanes) => crate::engine::direct_fp8::cast_kernel(lanes)?.1,
                            None => experts::object(dir, p.file)?,
                        };
                        e.insert(Image(*p, bytes))
                    }
                };
                if image.0.spec.text_sha384 != p.spec.text_sha384 || image.0.spec.operands != p.spec.operands {
                    return Err(format!("inconsistent kernel contract {}", p.file).into());
                }
            }
        }
        Ok(())
    }
    fn authenticate(&self, width: rows::Rows) -> Result<Auth<'_>> {
        let mut out = BTreeMap::new();
        #[cfg(feature = "rapid-family")]
        let mut words_map = BTreeMap::new();
        for (&name, Image(p, bytes)) in &self.0 {
            let published = direct_experts::published(name, width)?;
            let k = if let Some(words) = published {
                direct_abi::admit_object(name, p.spec, bytes, Some(words))?
            } else if let Some(lanes) = super::fp8::cast_lanes(name) {
                let k = crate::engine::direct_fp8::cast_plan(lanes)
                    .authenticate(Kernel::binary(bytes)?)
                    .map_err(|e| format!("native cast {lanes}: {e:?}"))?;
                if k.needs_h6() {
                    return Err("native cast H6".into());
                }
                out.insert(name, k);
                continue;
            } else {
                experts::checked(bytes, name, p.spec)?
            };
            if k.needs_h6() != k.small_vlm() {
                return Err(format!("unexpected H6 use {name}").into());
            }
            #[cfg(feature = "rapid-family")]
            {
                crate::engine::rapid_family::register_kernel(name, p.spec, published);
                words_map.insert(name, published);
            }
            out.insert(name, k);
        }
        let texts = self.0.iter().map(|(&name, image)| (name, image.0.spec.text_sha384)).collect();
        Ok(Auth {
            kernels: out,
            texts,
            #[cfg(feature = "rapid-family")]
            words: words_map,
        })
    }
}

pub(super) struct Bound<'a> {
    p: &'a RowsPlan,
    b: RowsBindings<'a>,
    odd: bool,
    id_lines: Span,
    prefill_commit: bool,
}

/// Whether `n` writes or reads the values of an attention as FP8 codes ([`super::values`]).
fn codes(n: &NodeIoView<'_>) -> bool {
    n.inputs.iter().chain(&n.outputs).any(|t| t.name.ends_with("vcache") && t.dtype == DataType::Fp8_143)
}

impl Bound<'_> {
    fn t(&self, name: &str) -> Result<Span> {
        Ok(self.b.tensor(name, self.odd)?)
    }
    fn tensor(&self, t: &TensorView<'_>, flat: bool) -> Result<Tensor> {
        let s = self.t(t.name)?;
        if s.bytes() != t.bytes || !s.address().is_multiple_of(CACHE_LINE) {
            return Err(format!("invalid {} activation", t.name).into());
        }
        let dims = if flat {
            vec![u32::try_from(t.bytes / 2)?, 1]
        } else {
            t.dims
                .iter()
                .map(|&v| u32::try_from(v))
                .collect::<std::result::Result<Vec<_>, _>>()?
        };
        Ok(Tensor::dense(s, &dims)?)
    }
    fn shared(&self, guid: &str) -> Option<Program> {
        contract(guid, self.p.rows, self.p.max_ctx, self.p.batched)
    }
    fn kernel(&self, n: &NodeIoView<'_>) -> Result<Work> {
        let replay = !self.p.prompt_only && !self.p.batched && self.p.slot_spec.is_none()
            && crate::core::lanes::slot_bound(n.name).is_none()
            && replay::contract(n.guid, self.p.rows).is_some()
            || self.p.slot_spec.is_some_and(|cfg| cfg.paired() && crate::core::lanes::slot_bound(n.name).is_some() && replay::contract(n.guid, cfg.slot_rows).is_some());
        let p = if self.p.prompt_only {
            super::wide_prompt::contract(n.guid, self.p.rows, self.p.max_ctx)
        } else if let Some(cfg) = self.p.slot_spec {
            if let Some((slot, _)) = crate::core::lanes::slot_bound(n.name) {
                if u64::try_from(slot).is_ok_and(|s| s >= cfg.lanes) {
                    return Err(format!("slot {slot} out of range for {}", n.name).into());
                }
                if cfg.paired() {
                    contract(n.guid, cfg.slot_rows, self.p.max_ctx, false)
                } else if n.guid == "argmax_fwd_bf16" {
                    if cfg.slot_rows == 1 {
                        point::contract(n.guid)
                    } else {
                        point::rows::Rows::new(cfg.slot_rows)
                            .ok()
                            .and_then(|r| point::rows::contract(n.guid, r))
                    }
                } else {
                    super::sequence::slot_replay(n.guid, cfg.slot_rows, cfg.ring, self.p.max_ctx)
                }
            } else {
                // Only shared non-stateful ops may execute across all packed rows of a
                // multi-slot replay step; per-slot stateful ops must carry a `s{j}_` prefix.
                if !matches!(
                    n.guid,
                    "gaudium_gdn_post"
                        | "gaudium_gdn_post_fp8"
                        | "gaudium_ple_gate"
                        | "gaudium_moe_route"
                        | "gaudium_moe_act"
                        | "gaudium_moe_act_fp8"
                        | "silu_fwd_bf16"
                        | "gaudium_hc_norm"
                        | "gaudium_hc_mix"
                        | "gaudium_hc_combine"
                        | "gaudium_hc_comb_norm"
                        | "gaudium_hc_comb_norm_fp8"
                ) {
                    return Err(format!(
                        "unexpected shared op {} ({}) in multi-slot replay plan",
                        n.name, n.guid
                    )
                    .into());
                }
                self.shared(n.guid)
            }
        } else if crate::core::lanes::slot_bound(n.name).is_some() {
            super::sequence::contract_ctx(n.guid, self.p.max_ctx)
        } else {
            self.shared(n.guid)
        }
        .ok_or_else(|| format!("no binding for {} ({})", n.name, n.guid))?;
        let p = if codes(n) { super::values::of_codes(p)? } else { p };
        let mut args = n
            .inputs
            .iter()
            .chain(&n.outputs)
            .map(|t| match replay::placed(n.guid, t.name, &self.b, self.odd)? {
                Some(t) => Ok(t),
                None => self.tensor(t, n.guid == "silu_fwd_bf16"),
            })
            .collect::<Result<Vec<_>>>()?;
        if self.p.prompt_only {
            // The tensors that wide tiles hold in the form their products write and read.
            let rows = u32::try_from(self.p.rows)?;
            match n.guid {
                "silu_fwd_bf16" => args[0] = Tensor::dense(self.t(&RowsPlan::fp8_raw(n.inputs[0].name))?, &[256 * rows, 1])?,
                "gaudium_hc_comb_norm" | "gaudium_hc_comb_norm_fp8" => args[2] = Tensor::dense(self.t(n.inputs[2].name)?, &[rows, 4])?,
                "gaudium_qsa_gather" => args[7] = Tensor::dense(self.t(n.outputs[2].name)?, &[512, 2176, rows])?,
                "gaudium_qsa_sp_out" => args[0] = Tensor::dense(self.t(&RowsPlan::fp8_raw(n.inputs[0].name))?, &[512, 16, rows])?,
                _ => {}
            }
        }
        // TODO(proof #1217): a replay kernel binds the caches,
        // tables and masks of the plan's own context and of no other.
        if replay && !replay::spans(n.guid, &args, self.p.max_ctx) {
            return Err(format!("{} does not span the planned context", n.name).into());
        }
        Work::kernel(p, args)
    }
    /// The score sums of a program for the first `positions` positions: the kernel of a context of
    /// that length on the packed products of [`RowsBindings::attention_front`], its rows at the
    /// places the block selection of the whole context reads.
    // TODO(proof #1217): the sums read exactly the bytes the products wrote, in the layout
    // that `score_planes` gives both.
    fn front_scores(&self, n: &NodeIoView<'_>, positions: u64) -> Result<Work> {
        let mut p = if self.p.prompt_only {
            super::wide_prompt::contract(n.guid, self.p.rows, positions)
        } else {
            contract(n.guid, self.p.rows, positions, self.p.batched)
        }
        .ok_or("no score sums for this limit")?;
        let [products, rest @ ..] = &n.inputs[..] else { return Err("score sums without products".into()) };
        let (blocks, columns) = (positions / 4, u32::try_from(4 * self.p.rows)?);
        let packed = self.t(products.name)?.subspan(0, blocks * u64::from(columns) * 4)?;
        let products = match self.p.score_planes(positions) {
            Some(planes) => {
                p = replay::score_planes(p);
                Tensor::dense(packed, &[super::planner::INDEX_COLUMNS, columns, planes])?
            }
            None => Tensor::dense(packed, &[u32::try_from(blocks)?, columns])?,
        };
        let mut args = vec![products];
        for t in rest.iter().chain(&n.outputs) {
            args.push(self.tensor(t, false)?);
        }
        Work::kernel(p, args)
    }
    /// The recurrence of a wide tile, and the bytes that its operations write more than once.
    // TODO(proof #1217): the operations stay inside the node's own tensors, and only those
    // of its work area are written again.
    fn recurrence(&self, n: &NodeIoView<'_>, out: &mut Vec<Work>) -> Result<Span> {
        let ([kq, of_key, ..], [_, _, _]) = (&n.inputs[..], &n.outputs[..]) else { return Err("operands of a recurrence".into()) };
        let (&[_, _, values, chunks], &[_, _, heads, _]) = (kq.dims, of_key.dims) else { return Err("rows of a recurrence".into()) };
        let tile = direct_gdn::Tile::new(heads.try_into()?, (values / heads).try_into()?, (chunks * u64::from(direct_gdn::CHUNK)).try_into()?)?;
        let spans = n.inputs.iter().chain(&n.outputs).map(|t| self.t(t.name)).collect::<Result<Vec<_>>>()?;
        let [kq, of_key, k, v, eg, beta, from, to, o, work] = spans[..] else { return Err("operands of a recurrence".into()) };
        out.extend(tile.lower(&direct_gdn::Layer { kq, of_key, k, v, eg, beta, from, to, o, end: None }, work)?.into_iter().map(Work::from));
        tile.rewritten(work)
    }
    fn embedding(&self, n: &NodeIoView<'_>, out: &mut Vec<Work>) -> Result<()> {
        let table = self.b.table("embed_table")?;
        let residual = self.t("R0")?;
        let expected_ids = if self.p.slot_spec.is_some() {
            "sp_all_ids"
        } else {
            "ids"
        };
        if n.inputs.len() != 2
            || n.inputs[0].name != "embed_table"
            || n.inputs[1].name != expected_ids
        {
            return Err("unexpected token lookup".into());
        }
        if self.p.rows == 1 {
            out.push(Work::kernel(
                point::lookup(),
                vec![
                    Tensor::dense(table, &[2048, point::TABLE_ROWS])?,
                    Tensor::dense(self.t("ids")?, &[1])?,
                    Tensor::dense(residual, &[8192, 1])?,
                ],
            )?);
        } else if self.p.prompt_only {
            let (p, views) = super::wide_prompt::embed(
                self.p.rows,
                table,
                self.id_lines.subspan(0, self.p.rows * CACHE_LINE)?,
                residual,
            )?;
            for args in views {
                out.push(Work::kernel(p, args.into())?);
            }
        } else {
            let count = point::rows::Rows::new(self.p.rows)?;
            let (p, views) = point::rows::embed(
                count,
                table,
                self.id_lines.subspan(0, self.p.rows * CACHE_LINE)?,
                residual,
            )?;
            for args in views {
                out.push(Work::kernel(p, args.into())?);
            }
        }
        Ok(())
    }
    // TODO(proof #1217): a single GEMM owns every N tile of one
    // projection. The K reduction explicitly consumes two consecutive WDs.
    fn project(&self, a: &str, b: &str, c: &str, k: u64, n: u64) -> Result<Work> {
        let (a, b, c) = (self.t(a)?, self.b.bank(b)?, self.t(c)?);
        Self::projection(a, b, c, self.p.rows, k, n)
    }
    fn projection(a: Span, b: Span, c: Span, t: u64, k: u64, n: u64) -> Result<Work> {
        if (a.bytes(), b.bytes(), c.bytes()) != (2 * t * k, 2 * k * n, 2 * t * n) {
            return Err("incorrect dense operand extent".into());
        }
        let matrix = |s: Span, pitch: u64| -> Result<Bf16Matrix> {
            Ok(Bf16Matrix::new(s.address(), s.bytes(), pitch.try_into()?))
        };
        let g = Gemm::bf16(
            t.try_into()?,
            k.try_into()?,
            n.try_into()?,
            matrix(a, k)?,
            matrix(b, n)?,
            matrix(c, n)?,
        )
        .map_err(|e| format!("M{t} K{k} N{n}: {e:?}"))?;
        let op = if (k, n) == (4096, 2048) {
            Operation::Reduction(PairedReduction::bf16(g).ok_or("invalid reduction layout")?)
        } else {
            Operation::Gemm(g)
        };
        Ok(Work::Matrix(op))
    }
    // TODO(proof #1217): each dense product covers its output rows
    // once; an FP8 product with a channel table is scaled in place after it.
    fn dense_ops(&self, d: &super::planner::Dense, ops: &mut Vec<Work>) -> Result<Option<String>> {
        let t = self.p.rows;
        let mut split = None;
        if d.shape.operands != "bf16" {
            self.fp8_dense(d, ops)?;
            return Ok(None);
        }
        let [a, b, c] = &d.operands;
        if d.shape.output == "f32" {
            ops.extend(self.scores(d)?);
        } else if let Some(prefix) = b.strip_suffix("_W_dn_inj") {
            if d.shape.n != 260
                || d.shape.k != 8192
                || !prefix.ends_with("_ahc")
                || c != &format!("{prefix}_joint_y")
            {
                return Err("unknown injection form".into());
            }
            for (key, n) in [("dn", 256), ("inj", 4)] {
                let w_name = format!("{prefix}_W_{key}");
                let c_name = format!("{prefix}_{key}");
                if let Some(op) = self.by_rows([a, &w_name, &c_name], 8192, n)? {
                    ops.push(op);
                } else if t > 64 && t.is_multiple_of(64) {
                    // TODO(proof #1217): split rows into disjoint M=64 slices
                    // so every BF16 Kn dense GEMM remains eligible for SDK mixed_tiles.
                    for j in 0..t / 64 {
                        let a_s = self.t(a)?.subspan(j * 64 * 8192 * 2, 64 * 8192 * 2)?;
                        let c_s = self.t(&c_name)?.subspan(j * 64 * n * 2, 64 * n * 2)?;
                        ops.push(Self::projection(a_s, self.b.bank(&w_name)?, c_s, 64, 8192, n)?);
                    }
                } else {
                    ops.push(self.project(a, &w_name, &c_name, 8192, n)?);
                }
            }
            split = Some(format!("{prefix}_joint_split"));
        } else if let Some(op) = self.wide_streams(d)? {
            ops.extend(op);
        } else if let Some(op) = self.by_rows([a, b, c], d.shape.k, d.shape.n)? {
            ops.push(op);
        } else if super::planner::by_halves(t, d.shape.k, d.shape.n) {
            self.halves([a, b, c], d.shape.k, d.shape.n, ops)?;
        } else if t >= 32 && (d.shape.k, d.shape.n) == (4096, 2048) {
            // TODO(proof #1217): split rows only, retaining the same
            // reduction for each row and disjoint full-width stores.
            for j in 0..t / 16 {
                let a = self.t(a)?.subspan(j * 16 * 4096 * 2, 16 * 4096 * 2)?;
                let c = self.t(c)?.subspan(j * 16 * 2048 * 2, 16 * 2048 * 2)?;
                ops.push(Self::projection(a, self.b.bank(b)?, c, 16, 4096, 2048)?);
            }
        } else if t >= 64 && t.is_multiple_of(32) && (d.shape.k, d.shape.n) == (2048, 248320)
        {
            // TODO(proof #1217): disjoint sets of 32 rows each keep
            // every readout slice within one 64-WD list (61 tiles) and m <= 64.
            for j in 0..t / 32 {
                let a = self.t(a)?.subspan(j * 32 * 2048 * 2, 32 * 2048 * 2)?;
                let c = self.t(c)?.subspan(j * 32 * 248320 * 2, 32 * 248320 * 2)?;
                ops.push(Self::projection(a, self.b.bank(b)?, c, 32, 2048, 248320)?);
            }
        } else if t > 64 && t.is_multiple_of(64) {
            // TODO(proof #1217): split M > 64 dense BF16 Kn products into
            // disjoint M = 64 row halves so every multi-tile product stays eligible
            // for SDK prepare_tiled_mixed_pipeline (mixed_tiles requires m <= 64).
            let (k, n) = (d.shape.k, d.shape.n);
            for j in 0..t / 64 {
                let a_s = self.t(a)?.subspan(j * 64 * k * 2, 64 * k * 2)?;
                let c_s = self.t(c)?.subspan(j * 64 * n * 2, 64 * n * 2)?;
                ops.push(Self::projection(a_s, self.b.bank(b)?, c_s, 64, k, n)?);
            }
        } else {
            ops.push(self.project(a, b, c, d.shape.k, d.shape.n)?);
        }
        Ok(split)
    }

    /// The router's scores, in f32 (`direct_dense::router_scores`).
    fn scores(&self, d: &super::planner::Dense) -> Result<Vec<Work>> {
        let [a, w, c] = &d.operands;
        if !super::planner::is_router(w, &d.shape, self.p.rows) {
            return Err(format!("{} has an f32 result and is no router", d.node).into());
        }
        let [t, k, n] = [self.p.rows, d.shape.k, d.shape.n].map(|v| v as u32);
        let ops = direct_dense::router_scores(t, k, n, [self.t(a)?, self.b.bank(w)?, self.t(c)?]).map_err(|e| format!("{}: {e:?}", d.node))?;
        Ok(ops.into_iter().map(Work::Matrix).collect())
    }

    /// The two narrow products of a hyper-connection in a wide tile. Sixty-four rows a time they
    /// read all 8,192 stream weights of a column again for every piece, and most of a tile is that
    /// reading. One tile takes up to 512 rows of the 256 columns when it may deliver FP32 sums, which
    /// the activation then rounds as the product did. The four stream weights take the weights as the
    /// rows and the tile's rows as the columns.
    // TODO(proof #1217): each product covers every row once and reduces over the whole K,
    // and only a prompt-only tile takes a form whose reader expects it.
    fn wide_streams(&self, d: &super::planner::Dense) -> Result<Option<Vec<Work>>> {
        let t = u32::try_from(self.p.rows)?;
        let [a, b, c] = &d.operands;
        if !self.p.prompt_only || d.shape.k != 8192 {
            return Ok(None);
        }
        let error = |e| format!("{}: {e:?}", d.node);
        if b.ends_with("hc_W_dn") && d.shape.n == 256 {
            let spans = [self.t(a)?, self.b.bank(b)?, self.t(&RowsPlan::fp8_raw(c))?];
            let parts = direct_dense::f32_tiles(t, 8192, 256, BLayout::Kn, [512, 256], spans).map_err(error)?;
            return Ok(Some(parts.into_iter().map(|g| Work::Matrix(Operation::Fp32(g))).collect()));
        }
        if b.ends_with("hc_W_inj") && d.shape.n == 4 {
            let (a, w, c) = (self.t(a)?, self.b.bank(&super::planner::streams_first(b))?, self.t(c)?);
            let matrix = |s: Span, pitch| Bf16Matrix::new(s.address(), s.bytes(), pitch);
            let g = Gemm::bf16_long_nk(4, 8192, t, matrix(w, 8192), matrix(a, 8192), matrix(c, t)).map_err(error)?;
            return Ok(Some(vec![Work::Matrix(Operation::Gemm(g))]));
        }
        Ok(None)
    }

    /// The product of a tile in whole panels with a weight the load also has by rows: all rows of the
    /// tile in one pass over it.
    // TODO(proof #1217): the product covers every row and column once and rounds each result
    // as the pieces of 64 rows with the weight by columns do.
    fn by_rows(&self, [a, w, c]: [&str; 3], k: u64, n: u64) -> Result<Option<Work>> {
        let t = self.p.rows;
        let Some(w) = Some(self.b.by_rows(w)?).filter(|_| self.p.prompt_only && direct_dense::panel(t as u32)).flatten() else { return Ok(None) };
        let (a, c) = (self.t(a)?, self.t(c)?);
        if (a.bytes(), w.bytes(), c.bytes()) != (2 * t * k, 2 * k * n, 2 * t * n) {
            return Err("incorrect dense operand extent".into());
        }
        let g = direct_dense::bf16_nk_by(direct_dense::ROUTED_COLUMNS, t.try_into()?, k.try_into()?, n.try_into()?, [a, w, c])
            .map_err(|e| format!("K{k} N{n}: {e:?}"))?;
        Ok(Some(Work::Matrix(Operation::Gemm(g))))
    }

    /// The product of all rows of a tile with each half of the inputs, and the sum of the two
    /// ([`super::planner::by_halves`]). The SDK orders a product behind the step that wrote its input
    /// only when it reads whole rows, so the halves are matrices of their own first.
    fn halves(&self, [a, w, c]: [&str; 3], k: u64, n: u64, ops: &mut Vec<Work>) -> Result<()> {
        let t = self.p.rows;
        let (raw, a, w, c) = (self.t(&RowsPlan::fp8_raw(c))?, self.t(a)?, self.b.bank(w)?, self.t(c)?);
        if (a.bytes(), w.bytes(), c.bytes(), raw.bytes()) != (2 * t * k, 2 * k * n, 2 * t * n, 8 * t * n + 2 * t * k) {
            return Err("incorrect dense operand extent".into());
        }
        let (parts, inputs) = (raw.subspan(0, 8 * t * n)?, raw.subspan(8 * t * n, 2 * t * k)?);
        let (p, args) = sum::split(a, inputs, t.try_into()?)?;
        ops.push(Work::kernel(p, args)?);
        let half = k / 2;
        for i in 0..2 {
            let (a, w, c) = (inputs.subspan(2 * i * t * half, 2 * t * half)?, w.subspan(2 * i * half * n, 2 * half * n)?, parts.subspan(4 * i * t * n, 4 * t * n)?);
            let [m, k, n] = [t, half, n].map(|v| v as u32);
            let g = direct_dense::preserve_qualified_short_rows(
                Fp32Gemm::new(m, k, n, BLayout::Kn, Bf16Matrix::new(a.address(), a.bytes(), k), Bf16Matrix::new(w.address(), w.bytes(), n), Fp32Matrix::new(c.address(), c.bytes(), n))
                    .map_err(|e| format!("half of K{} N{n}: {e}", 2 * k))?,
            );
            ops.push(Work::Matrix(Operation::Fp32(g)));
        }
        let (p, args) = sum::of_two(parts, c)?;
        ops.push(Work::kernel(p, args)?);
        Ok(())
    }

    fn fp8_dense(&self, d: &super::planner::Dense, ops: &mut Vec<Work>) -> Result<()> {
        let [a, b, c] = &d.operands;
        let (t, k, n) = (self.p.rows, d.shape.k, d.shape.n);
        let scaled = d.shape.operands == "fp8_scaled";
        let out = self.t(c)?;
        // A scaled product stages its raw sums; the channel scale writes `c`.
        let raw = if scaled { self.t(&RowsPlan::fp8_raw(c))? } else { out };
        let (a, w, c) = (self.t(a)?, self.b.bank(b)?, raw);
        if (a.bytes(), w.bytes(), c.bytes(), out.bytes()) != (t * k, k * n, 2 * t * n, 2 * t * n) {
            return Err(format!("incorrect FP8 operand extent at {}", d.node).into());
        }
        // TODO(proof #1217): the products cover every row and column once, and a tile in
        // whole panels reads the weight once a panel, not once in 64 rows.
        let rows = u32::try_from(t)?;
        if direct_dense::panel(rows) {
            let g = direct_dense::fp8_nk_by(direct_dense::ROUTED_COLUMNS, rows, k.try_into()?, n.try_into()?, [a, w, c])
                .map_err(|e| format!("{}: {e:?}", d.node))?;
            ops.push(Work::Matrix(Operation::Gemm(g)));
        } else {
            // Every other product stays within 64 rows, as on the BF16 path.
            let m = t.min(64);
            for j in 0..t / m {
                let g = crate::engine::direct_fp8::product(
                    m.try_into()?,
                    k.try_into()?,
                    n.try_into()?,
                    a.subspan(j * m * k, m * k)?,
                    w,
                    c.subspan(j * m * n * 2, m * n * 2)?,
                )?;
                ops.push(Work::Matrix(Operation::Gemm(g)));
            }
        }
        if scaled {
            let table = self.b.bank(&crate::engine::direct_fp8::table_name(b))?;
            let (p, args) = super::fp8::scale(t.try_into()?, n.try_into()?, c, table, out)?;
            ops.push(Work::kernel(p, args)?);
        }
        Ok(())
    }

    fn cast(&self, n: &NodeIoView<'_>) -> Result<Work> {
        let ([x, cs], [y]) = (n.inputs.as_slice(), n.outputs.as_slice()) else {
            return Err("cast arity".into());
        };
        let &[k, r] = x.dims else {
            return Err("cast extent".into());
        };
        if cs.dims != [1] || y.dims != x.dims || y.bytes * 2 != x.bytes {
            return Err(format!("unexpected cast {}", n.name).into());
        }
        let table = self.b.bank(&crate::engine::direct_fp8::cast_name(cs.name))?;
        let (p, args) =
            super::fp8::cast(r.try_into()?, k.try_into()?, self.t(x.name)?, table, self.t(y.name)?)?;
        Work::kernel(p, args)
    }

    /// The routed experts of layer `l`, whose first descriptor takes the route word at `offset`.
    fn experts(&self, l: usize, storage: Span, offset: u64) -> Result<Vec<Work>> {
        if l >= LAYERS {
            return Err("bad expert layer".into());
        }
        let name = |s: &str| format!("L{l}_{s}");
        let t = |s: &str| self.t(&name(s));
        let bank = |s: &str| self.b.bank(&name(s));
        let (pass, fp8) = (self.p.experts, self.p.layout.fp8_experts(l));
        // (the lines of the step's token ids come first, then those of each layer's experts)
        let lines = match pass.line_bytes() {
            0 => None,
            bytes => Some(self.id_lines.subspan(self.p.rows * CACHE_LINE + l as u64 * bytes, bytes)?),
        };
        if lines.is_some_and(|lines| !self.b.disjoint(lines)) {
            return Err("overlapping expert words".into());
        }
        let trim = !fp8 && group::t64_route_trim(self.p.rows, self.prefill_commit, self.p.batched, self.p.prompt_only);
        let layer = Layer {
            rid: t("rid")?,
            rw: t("rw")?,
            x: t("h2")?,
            add: t("mo")?,
            out: t("mlp_sr")?,
            w12: bank("EW12")?,
            w3: bank("EW3")?,
            scales: if fp8 { Some([bank("EW12_scale")?, bank("EW3_scale")?]) } else { None },
            real_rows: if trim { Some(self.t("sp_rp_first")?) } else { None },
            rows_from: if self.b.paired() || (self.p.batched && !self.p.prompt_only) { Some(self.id_lines.subspan(0, self.p.rows * CACHE_LINE)?) } else { None },
            own: Buffers::find(pass, fp8, |part| match part {
                Part::Words => self.t(&RowsPlan::fp8_words(l)),
                _ => t(&format!("mw_{}", super::planner::expert_field(pass, fp8, part))),
            })?,
            lines,
        };
        let steps = direct_experts::lower(pass, &layer, storage, offset).map_err(|e| format!("layer {l} routing: {e}"))?;
        Ok(steps.into_iter().map(Work::from).collect())
    }
}

struct Sequence {
    /// A prompt tile that settles its lane ([`replay::PREFILL_COMMIT_ENV`]).
    commits: bool,
    labels: Vec<String>,
    ops: Vec<Work>,
    /// Products that run beside an operation of `ops` ([`pairs`]).
    pairs: Vec<ParallelGemm>,
    stock: u32,
    published: Vec<u32>,
    /// Kernels run beside the products they do not read ([`pairs`]).
    beside: bool,
    /// The recurrences of a wide tile: their operations, and the bytes those write again.
    recurrences: Vec<(std::ops::Range<usize>, Span)>,
    /// SRAM-resident gathered attention cores: their operation ranges and rewritten SRAM spans.
    core_reuse: Vec<(std::ops::Range<usize>, Vec<Span>)>,
    /// Explicit ordering edges `(from, to)` between operations of `ops` (for SRAM reuse).
    edges: Vec<(usize, usize)>,
}
impl Bound<'_> {
    // TODO(proof #1217): one word per physical MME descriptor.
    // A route publisher replaces precisely one contiguous expert subgraph.
    #[cfg(test)]
    fn lower(&self, storage: Span) -> Result<Sequence> {
        self.lower_scan_steered(storage, Reach::whole(self.p), false, None)
    }

    /// The step for a tile that ends inside `reach`.
    fn lower_reach(&self, storage: Span, reach: Reach) -> Result<Sequence> {
        self.lower_scan_steered(storage, reach, false, None)
    }

    /// [`Self::lower_reach`] with optional activation steering at one layer.
    fn lower_reach_steered(&self, storage: Span, reach: Reach, steer: Option<SteerBind>) -> Result<Sequence> {
        self.lower_scan_steered(storage, reach, false, steer)
    }

    /// [`Self::lower`] with narrow products in pairs where that pays, and kernels beside the
    /// products they do not read ([`pairs`]).
    #[allow(dead_code)]
    fn lower_paired(&self, storage: Span, reach: Reach) -> Result<Sequence> {
        self.lower_paired_steered(storage, reach, None)
    }

    /// [`Self::lower_paired`] with optional activation steering at one layer.
    fn lower_paired_steered(&self, storage: Span, reach: Reach, steer: Option<SteerBind>) -> Result<Sequence> {
        let mut s = self.lower_scan_steered(storage, reach, pairs::pays(self.p), steer)?;
        s.beside = pairs::overlaps(self.p);
        if s.beside {
            pairs::needed_first(&mut s.ops, &mut s.labels, &mut s.pairs);
        }
        Ok(s)
    }

    fn lower_scan_steered(
        &self,
        storage: Span,
        reach: Reach,
        join: bool,
        steer: Option<SteerBind>,
    ) -> Result<Sequence> {
        let positions = reach.index(self.p);
        let t = self.p.rows;
        let width = rows::Rows::new(t.min(8).try_into()?)?;
        if storage.bytes() > ROUTE_ARENA
            || self.id_lines.bytes() != line_bytes(t)
            || !storage.address().is_multiple_of(CACHE_LINE)
            || !self.id_lines.address().is_multiple_of(CACHE_LINE)
            || !self.b.disjoint(storage)
            || !self.b.disjoint(self.id_lines)
            || storage.overlaps(self.id_lines)
        {
            return Err("unaligned or overlapping row plan".into());
        }
        let mut ops = vec![];
        let mut pairs = vec![];
        let mut labels = vec![];
        let mut cursor = 0u32;
        let mut published = vec![];
        let mut recurrences = vec![];
        let mut core_reuse = vec![];
        let mut explicit_edges = vec![];
        let sram_gather_on = self.uses_sram_gather(reach)?;
        let batches = route_batches(t) as u32;
        let mut dense: BTreeMap<_, _> = self.p.dense.iter().map(|d| (d.node.as_str(), d)).collect();
        let mut attn: BTreeSet<_> = self.p.attention.keys().map(String::as_str).collect();
        let mut active = None;
        let mut w12 = 0;
        let mut w3 = 0;
        let mut expected_split: Option<String> = None;
        let mut seen_ids_cat = false;
        let mut steered_count = 0usize;
        if let Some(st) = steer {
            st.check(t, &self.b, storage, self.id_lines)?;
        }
        let mut ready = BTreeSet::new();
        let mut hoisted = BTreeSet::new();
        let nodes = self.p.graph.node_io_views();
        for (node_idx, n) in nodes.iter().enumerate() {
            if let Some(x) = expected_split.take() {
                if n.name != x
                    || n.guid != "split"
                    || n.outputs.len() != 2
                    || n.outputs[0].dims != [256, t]
                    || n.outputs[1].dims != [4, t]
                {
                    return Err(format!("no projection split at {}", n.name).into());
                }
                continue;
            }
            if let Some((layer, op)) = split_layer(n.name) {
                if let Some(suffix) = op.strip_prefix("mw_") {
                    let l = usize::try_from(layer)?;
                    let fp8 = self.p.layout.fp8_experts(l);
                    if suffix == "plan" {
                        let plan = if fp8 {
                            "gaudium_moe_wave_plan_fp8"
                        } else {
                            "gaudium_moe_wave_plan"
                        };
                        if l != published.len() || active.is_some() || n.guid != plan {
                            return Err("bad layer order".into());
                        }
                        // The FP8 graph defers the shared-expert W_down behind the
                        // expert products. The combine reads it, so it runs first.
                        let mo = format!("L{l}_mo_gemm");
                        if let Some(d) = dense.remove(mo.as_str()) {
                            let start = ops.len();
                            if self.dense_ops(d, &mut ops)?.is_some() {
                                return Err("split shared expert".into());
                            }
                            for j in 0..ops.len() - start {
                                labels.push(if ops.len() == start + 1 {
                                    mo.clone()
                                } else {
                                    format!("{mo}_{j}")
                                });
                            }
                            for op in &ops[start..] {
                                cursor = cursor.checked_add(op.wds()).ok_or("stock offset")?;
                            }
                            hoisted.insert(mo);
                        }
                        // TODO(proof #1217): every descriptor of a step has its own route
                        // entry, all inside the panel's table.
                        let end = u64::from(cursor) + u64::from(batches * width.words());
                        if 4 * end > storage.bytes() {
                            return Err(format!(
                                "a {t}-row step at this context needs more than the {} MME route entries of a step",
                                storage.bytes() / 4
                            )
                            .into());
                        }
                        let set = self.experts(l, storage, 4 * u64::from(cursor))?;
                        if set.iter().map(Work::wds).sum::<u32>() != batches * width.words() {
                            return Err("incomplete route".into());
                        }
                        published.push(cursor);
                        labels.extend(self.p.experts.labels().iter().map(|s| format!("L{l}_mw_{s}")));
                        ops.extend(set);
                        cursor = cursor
                            .checked_add(batches * width.words())
                            .ok_or("compact offset")?;
                        active = Some(l);
                        w12 = 0;
                        w3 = 0;
                    }
                    if active != Some(l) {
                        return Err(format!("unexpected expert operation {}", n.name).into());
                    }
                    if suffix == "comb" {
                        let comb = if fp8 {
                            "gaudium_moe_wave_comb_fp8"
                        } else {
                            "gaudium_moe_mcomb"
                        };
                        if w12 != batches * width.slots() || w3 != w12 || n.guid != comb {
                            return Err(format!(
                                "missing expert slots w12={w12} w3={w3} width={t}"
                            )
                            .into());
                        }
                        active = None;
                    } else if n.guid == "gemm" {
                        let field = |name: &str, index: u32| {
                            if batches == 1 {
                                format!("{name}_{index}")
                            } else {
                                format!(
                                    "w{}_{name}_{}",
                                    index / width.slots(),
                                    index % width.slots()
                                )
                            }
                        };
                        if suffix == field("w12", w12) {
                            w12 += 1;
                        } else if suffix == field("w3", w3) {
                            w3 += 1;
                        } else {
                            return Err(format!("bad slot {suffix}").into());
                        }
                    } else if !matches!(
                        n.guid,
                        "gaudium_moe_wave_plan"
                            | "gaudium_moe_mgather"
                            | "gaudium_moe_wave_swiglu"
                            | "gaudium_moe_wave_plan_fp8"
                            | "gaudium_moe_wave_gather_fp8"
                            | "gaudium_moe_wave_swiglu_fp8"
                            | "concat"
                            | "reshape"
                            | "split"
                    ) {
                        return Err(format!("unexpected expert guid {}", n.guid).into());
                    }
                    continue;
                }
            }
            if self.p.idle(n.name) {
                continue;
            }
            if active.is_some() {
                if hoisted.contains(n.name) && n.guid == "fp8_gemm_bf16" {
                    continue;
                }
                return Err(format!("interleaved operation {}", n.name).into());
            }
            if reach.in_place {
                if let Some((layer, node)) = in_place::node(n) {
                    let core = self.in_place(layer, reach.until.div_ceil(KV_CHUNK))?;
                    // (the gathered path's own nodes: nothing of it runs)
                    let added = match node {
                        // (a packed step has the chunks' scores where the index scores were)
                        in_place::At::Gather if self.p.packed => core.ahead(layer)?.into_iter().chain(core.rest(layer)?).collect(),
                        in_place::At::Gather => core.rest(layer)?,
                        in_place::At::Product => {
                            attn.remove(n.name);
                            vec![]
                        }
                        in_place::At::Other => vec![],
                    };
                    if !ready.insert(n.name) {
                        return Err("duplicate operation".into());
                    }
                    for (label, op) in added {
                        cursor = cursor.checked_add(op.wds()).ok_or("stock offset")?;
                        labels.push(label);
                        ops.push(op);
                    }
                    continue;
                }
            }
            if sram_gather_on {
                if let Some((layer, kind)) = sram_gather::node(n) {
                    if !ready.insert(n.name) {
                        return Err("duplicate operation".into());
                    }
                    match kind {
                        sram_gather::Node::Select => {
                            let op = self.sram_select(n, layer)?;
                            cursor = cursor.checked_add(op.wds()).ok_or("stock offset")?;
                            labels.push(n.name.to_owned());
                            ops.push(op);
                        }
                        sram_gather::Node::Gather => {
                            let base = ops.len();
                            let lowered = self.sram_gather_core(n, layer)?;
                            for op in &lowered.ops {
                                cursor = cursor.checked_add(op.wds()).ok_or("stock offset")?;
                            }
                            explicit_edges.extend(lowered.edges.into_iter().map(|(a, b)| (base + a, base + b)));
                            let end = base + lowered.ops.len();
                            core_reuse.push((base..end, lowered.reuse));
                            labels.extend(lowered.labels);
                            ops.extend(lowered.ops);
                        }
                        sram_gather::Node::Product => {
                            attn.remove(n.name);
                        }
                        sram_gather::Node::Skip => {}
                    }
                    continue;
                }
            }
            let start = ops.len();
            if n.name == "sp_ids_cat" && self.p.slot_spec.is_some() {
                let cfg = self.p.slot_spec.unwrap();
                let lanes = usize::try_from(cfg.lanes)?;
                let expected_inputs = n.inputs.len() == lanes
                    && n.inputs
                        .iter()
                        .enumerate()
                        .all(|(j, inp)| inp.name == format!("s{j}_ids") && inp.dims == [cfg.slot_rows]);
                if seen_ids_cat
                    || n.guid != "concat"
                    || !expected_inputs
                    || n.outputs.len() != 1
                    || n.outputs[0].name != "sp_all_ids"
                    || n.outputs[0].dims != [t]
                {
                    return Err("unexpected multi-slot id concatenation".into());
                }
                seen_ids_cat = true;
            } else if n.name == "embed" {
                if self.p.slot_spec.is_some() && !seen_ids_cat {
                    return Err("multi-slot embed preceded sp_ids_cat".into());
                }
                self.embedding(n, &mut ops)?;
            } else if n.name == "hc_expand" {
                if n.guid != "concat"
                    || n.inputs.len() != 4
                    || n.inputs.iter().any(|i| i.name != "x0")
                    || n.outputs.len() != 1
                    || n.outputs[0].name != "R0"
                {
                    return Err("unexpected embedding expansion".into());
                }
            } else if let Some(d) = dense.remove(n.name) {
                expected_split = self.dense_ops(d, &mut ops)?;
                if join {
                    pairs::join(&mut ops, &mut pairs, start)?;
                }
            } else if let Some(work) = if reach.in_place || reach.behind { None } else { self.grouped(n)? } {
                attn.remove(n.name);
                ops.extend(work);
            } else if attn.remove(n.name) {
                for m in self.b.attention_front(n.name, positions)? {
                    ops.push(Work::Matrix(Operation::Fp32(m)));
                }
            } else if matches!(n.guid, "split" | "concat" | "reshape") {
                if self.p.slot_spec.is_some() && !self.p.views.contains(&node_idx) {
                    return Err(format!("non-view {} ({}) in multi-slot replay", n.name, n.guid).into());
                }
                // Zero-copy view aliased by planner::connect()
                ops.extend(self.idle_rows(n)?);
            } else if n.guid == "convert_to_fp8_bf16" {
                ops.push(self.cast(n).map_err(|e| format!("{}: {e}", n.name))?);
            } else if n.guid == "gaudium_gdn_chunks" {
                let again = self.recurrence(n, &mut ops).map_err(|e| format!("{}: {e}", n.name))?;
                recurrences.push((start..ops.len(), again));
            } else {
                let front = n.guid == "gaudium_qsa_score" && (positions < self.p.max_ctx || self.p.score_planes(positions).is_some());
                if let Some(st) = steer.filter(|st| is_steer_combine(n, st.layer)) {
                    self.lower_steered_combine(n, st, &mut ops).map_err(|e| format!("{}: {e}", n.name))?;
                    steered_count += 1;
                } else {
                    let work = if front { self.front_scores(n, positions) } else { self.kernel(n) };
                    ops.push(work.map_err(|e| format!("{}: {e}", n.name))?);
                }
            }
            if !ready.insert(n.name) {
                return Err("duplicate operation".into());
            }
            for j in 0..ops.len() - start {
                labels.push(if ops.len() == start + 1 {
                    n.name.to_owned()
                } else {
                    format!("{}_{}", n.name, j)
                });
            }
            for op in &ops[start..] {
                cursor = cursor.checked_add(op.wds()).ok_or("stock offset")?;
            }
            if let Some(layer) = n.name.strip_suffix("_qsa_dot").filter(|_| reach.in_place && !self.p.packed) {
                for (label, op) in self.in_place(layer, reach.until.div_ceil(KV_CHUNK))?.ahead(layer)? {
                    cursor = cursor.checked_add(op.wds()).ok_or("stock offset")?;
                    labels.push(label);
                    ops.push(op);
                }
            }
        }
        let stock = ops.iter().map(Work::stock).sum();
        let expert_layers = self.p.expert_layers();
        if published.len() != expert_layers
            || active.is_some()
            || !dense.is_empty()
            || !attn.is_empty()
            || expected_split.is_some()
            || (self.p.slot_spec.is_some() && !seen_ids_cat)
            || u64::from(cursor) != u64::from(stock) + self.p.experts.route_words() * expert_layers as u64
            || u64::from(cursor) * 4 > storage.bytes()
        {
            return Err(format!("incomplete row lowering: {} rows, {reach:?}, attention left {attn:?}, dense {}, published {}, words {cursor} of {}", self.p.rows, dense.len(), published.len(), storage.bytes() / 4).into());
        }
        if steer.is_some() && steered_count != 1 {
            return Err(format!("expected 1 steered combine node, lowered {steered_count}").into());
        }
        if labels.len() != ops.len() {
            return Err("node labels".into());
        }
        let commits = self.prefill_commit && replay::prefill_commit_width(t) && !self.p.batched && !self.p.prompt_only;
        Ok(Sequence {
            ops,
            pairs,
            stock,
            published,
            labels,
            commits,
            beside: false,
            recurrences,
            core_reuse,
            edges: explicit_edges,
        })
    }

    fn lower_steered_combine(&self, n: &NodeIoView<'_>, st: SteerBind, ops: &mut Vec<Work>) -> Result<()> {
        let rows = u32::try_from(self.p.rows)?;
        let expected_out = format!("L{}_R_out", st.layer);
        if n.outputs.len() != 2 || n.inputs.len() < 4 || n.outputs[0].name != expected_out {
            return Err(format!("unexpected steered combine node {}", n.name).into());
        }
        let Work::Kernel(comb_prog, mut comb_args, _) = self.kernel(n)? else {
            return Err(format!("steered combine {} is not a TPC kernel", n.name).into());
        };
        let out0 = n.inputs.len();
        let out1 = out0 + 1;
        let w_norm = comb_args[3];
        let r_out = comb_args[out0];
        let next_xn = comb_args[out1];
        let steer_in = Tensor::dense(st.input, &[STEER_HIDDEN as u32, rows])?;
        let steer_discard = Tensor::dense(st.discard, &[STEER_HIDDEN as u32, rows])?;
        let steer_dir = Tensor::dense(st.dir, &[STEER_HIDDEN as u32])?;
        if st.slots == 0 || !rows.is_multiple_of(st.slots) {
            return Err(format!("steering rows {rows} not divisible by slots {}", st.slots).into());
        }
        let rows_per_slot = rows / st.slots;
        let steer_dose = Tensor::dense(st.dose, &[crate::engine::direct_steer::DOSE_ELEMS as u32, st.slots])?;
        // 1) Run the layer's combine into persistent unsteered `steer_in` and throwaway `steer_discard`.
        comb_args[out0] = steer_in;
        comb_args[out1] = steer_discard;
        ops.push(Work::kernel(comb_prog, comb_args)?);
        // 2) Apply `y = bf16(x - dose * (x . r) * r)` into `L{sl}_R_out` (single writer!).
        let steer_prog = steer_program(rows_per_slot, st.slots)?;
        ops.push(Work::kernel(steer_prog, vec![steer_in, steer_dir, steer_dose, r_out])?);
        // 3) Re-normalize the steered residual into `next_xn` with the exact same `hc_norm` kernel.
        let norm_prog = if self.p.prompt_only {
            super::wide_prompt::contract("gaudium_hc_norm", self.p.rows, self.p.max_ctx)
        } else {
            self.shared("gaudium_hc_norm")
        }
        .ok_or("no binding for gaudium_hc_norm")?;
        ops.push(Work::kernel(norm_prog, vec![r_out, w_norm, next_xn])?);
        Ok(())
    }
}

/// Residual width of Qwen4's 4-stream hyper-connection state (`4 * 2048`).
pub(super) const STEER_HIDDEN: u64 = 8192;
/// Bytes of one BF16 residual row (`8192 * 2 = 16 KiB`).
pub(super) const STEER_ROW_BYTES: u64 = STEER_HIDDEN * 2;
/// Bytes of the lane-ordered F32 direction vector (`8192 * 4 = 32 KiB`).
pub(super) const STEER_DIR_BYTES: u64 = STEER_HIDDEN * 4;

/// Per-step steering buffer binding passed to [`Bound::lower_scan_steered`].
#[derive(Clone, Copy, Debug)]
pub(super) struct SteerBind {
    pub(super) layer: usize,
    pub(super) input: Span,
    pub(super) discard: Span,
    pub(super) dir: Span,
    pub(super) dose: Span,
    /// Number of per-lane dose slots in `dose` (`1` for 1-lane, prompt tiles, and own steps;
    /// `width` for shared multi-lane steps where `rows == slots * rows_per_slot`).
    pub(super) slots: u32,
}

impl SteerBind {
    // TODO(proof #1217): steering spans are exact-sized, cache-line aligned, pairwise
    // disjoint, and disjoint from the step's model, scratch, IDs and route storage.
    fn check(self, rows: u64, b: &RowsBindings<'_>, storage: Span, id_lines: Span) -> Result<()> {
        let row_bytes = STEER_ROW_BYTES.checked_mul(rows).ok_or("steering rows overflow")?;
        let dose_bytes = crate::engine::direct_steer::DOSE_CELL_BYTES
            .checked_mul(u64::from(self.slots))
            .ok_or("steering dose overflow")?;
        if self.slots == 0
            || !rows.is_multiple_of(u64::from(self.slots))
            || self.input.bytes() != row_bytes
            || self.discard.bytes() != row_bytes
            || self.dir.bytes() != STEER_DIR_BYTES
            || self.dose.bytes() != dose_bytes
        {
            return Err("invalid Qwen4 Direct steering buffer sizes".into());
        }
        let spans = [self.input, self.discard, self.dir, self.dose];
        for (i, &s) in spans.iter().enumerate() {
            if !s.address().is_multiple_of(CACHE_LINE)
                || !b.disjoint(s)
                || s.overlaps(storage)
                || s.overlaps(id_lines)
            {
                return Err("unaligned or overlapping Qwen4 Direct steering buffer".into());
            }
            for &other in &spans[i + 1..] {
                if s.overlaps(other) {
                    return Err("overlapping Qwen4 Direct steering buffers".into());
                }
            }
        }
        Ok(())
    }
}

/// Contiguous HBM layout for Qwen4 Direct activation steering (1-lane and multi-lane).
///
/// Layout: `dir` (`32 KiB`), `doses` (`slots * 256 B`), optional dedicated `prefill_dose`
/// (`256 B` when `slots > 1`; aliases `doses` when `slots == 1`), `input` (`max_rows * 16 KiB`,
/// persistent unsteered residual for Auto verdict & NIC displays), `discard` (`max_rows * 16 KiB`).
#[derive(Clone, Copy, Debug)]
pub(super) struct SteerArena {
    pub(super) layer: usize,
    pub(super) max_rows: u64,
    pub(super) slots: u32,
    pub(super) dir: Span,
    /// Per-lane dose cells (`f32 {64, slots}`).
    pub(super) doses: Span,
    /// Single-slot dose cell (`f32 {64, 1}`) used by prompt tiles (aliases `doses` when `slots == 1`).
    pub(super) prefill_dose: Span,
    pub(super) input: Span,
    pub(super) discard: Span,
}

impl SteerArena {
    /// Total dose cells stored in the arena (`1` for 1-lane, `slots + 1` for multi-lane so prompt
    /// tiles mirror the staging lane's dose without touching sibling lanes' cells).
    fn dose_cells(slots: u32) -> Result<u64> {
        if slots == 0 {
            return Err("steering arena requires at least one slot".into());
        }
        Ok(if slots == 1 { 1 } else { u64::from(slots) + 1 })
    }

    /// `(direction_bytes, workspace_bytes)` for a steering buffer covering up to `max_rows` rows
    /// and `slots` dose slots.
    pub(super) fn part_bytes_for(max_rows: u64, slots: u32) -> Result<(u64, u64)> {
        let rows_bytes = STEER_ROW_BYTES.checked_mul(max_rows).ok_or("steering rows overflow")?;
        let dose_bytes = crate::engine::direct_steer::DOSE_CELL_BYTES
            .checked_mul(Self::dose_cells(slots)?)
            .ok_or("steering dose overflow")?;
        let work = dose_bytes
            .checked_add(rows_bytes)
            .and_then(|n| n.checked_add(rows_bytes))
            .ok_or("steering workspace overflow")?;
        Ok((STEER_DIR_BYTES, work))
    }

    #[cfg(test)]
    pub(super) fn part_bytes(max_rows: u64) -> Result<(u64, u64)> {
        Self::part_bytes_for(max_rows, 1)
    }

    pub(super) fn total_bytes_for(max_rows: u64, slots: u32) -> Result<u64> {
        let (dir, work) = Self::part_bytes_for(max_rows, slots)?;
        dir.checked_add(work).ok_or_else(|| "steering total overflow".into())
    }

    pub(super) fn total_bytes(max_rows: u64) -> Result<u64> {
        Self::total_bytes_for(max_rows, 1)
    }

    // TODO(proof #1217): `dir`, `doses`, `prefill_dose` (when slots > 1), `input`, and
    // `discard` partition `span` without overlap, all cache-line aligned, and exact-sized.
    pub(super) fn cut_for(layer: usize, span: Span, max_rows: u64, slots: u32) -> Result<Self> {
        let total = Self::total_bytes_for(max_rows, slots)?;
        if max_rows == 0 || slots == 0 || span.bytes() != total || !span.address().is_multiple_of(CACHE_LINE) {
            return Err("invalid Qwen4 Direct steering arena".into());
        }
        let cell = crate::engine::direct_steer::DOSE_CELL_BYTES;
        let rows_bytes = STEER_ROW_BYTES * max_rows;
        let doses_bytes = cell * u64::from(slots);
        let all_doses_bytes = cell * Self::dose_cells(slots)?;
        let dir = span.subspan(0, STEER_DIR_BYTES)?;
        let doses = span.subspan(STEER_DIR_BYTES, doses_bytes)?;
        let prefill_dose = if slots == 1 {
            doses
        } else {
            span.subspan(STEER_DIR_BYTES + doses_bytes, cell)?
        };
        let input = span.subspan(STEER_DIR_BYTES + all_doses_bytes, rows_bytes)?;
        let discard = span.subspan(STEER_DIR_BYTES + all_doses_bytes + rows_bytes, rows_bytes)?;
        Ok(Self { layer, max_rows, slots, dir, doses, prefill_dose, input, discard })
    }

    pub(super) fn cut(layer: usize, span: Span, max_rows: u64) -> Result<Self> {
        Self::cut_for(layer, span, max_rows, 1)
    }

    /// The 256-byte dose cell (`f32 {64, 1}`) of `lane`.
    pub(super) fn lane_dose(self, lane: usize) -> Result<Span> {
        if lane >= self.slots as usize {
            return Err(format!("steering lane {lane} out of range ({})", self.slots).into());
        }
        Ok(self.doses.subspan(lane as u64 * crate::engine::direct_steer::DOSE_CELL_BYTES, crate::engine::direct_steer::DOSE_CELL_BYTES)?)
    }

    /// Binding for a 1-lane step or prompt tile (`slots = 1`, reads `prefill_dose`).
    pub(super) fn bind_slice(self, start_row: u64, rows: u64) -> Result<SteerBind> {
        if rows == 0 || start_row.checked_add(rows).is_none_or(|end| end > self.max_rows) {
            return Err(format!("steering slice {start_row}..+{rows} exceeds {}", self.max_rows).into());
        }
        let off = start_row * STEER_ROW_BYTES;
        let len = rows * STEER_ROW_BYTES;
        Ok(SteerBind {
            layer: self.layer,
            input: self.input.subspan(off, len)?,
            discard: self.discard.subspan(off, len)?,
            dir: self.dir,
            dose: self.prefill_dose,
            slots: 1,
        })
    }

    /// Binding for a single lane's own verify step (`slots = 1`, reads `lane`'s own dose cell).
    pub(super) fn bind_lane(self, lane: usize, rows: u64) -> Result<SteerBind> {
        if rows == 0 || rows > self.max_rows {
            return Err(format!("steering lane rows {rows} exceeds {}", self.max_rows).into());
        }
        let len = rows * STEER_ROW_BYTES;
        Ok(SteerBind {
            layer: self.layer,
            input: self.input.subspan(0, len)?,
            discard: self.discard.subspan(0, len)?,
            dir: self.dir,
            dose: self.lane_dose(lane)?,
            slots: 1,
        })
    }

    /// Binding for a shared multi-lane step (`slots = self.slots`, `rows = slots * rows_per_slot`).
    pub(super) fn bind_shared(self, rows: u64) -> Result<SteerBind> {
        if rows == 0 || rows > self.max_rows || !rows.is_multiple_of(u64::from(self.slots)) {
            return Err(format!("steering shared rows {rows} invalid for slots={} max={}", self.slots, self.max_rows).into());
        }
        let len = rows * STEER_ROW_BYTES;
        Ok(SteerBind {
            layer: self.layer,
            input: self.input.subspan(0, len)?,
            discard: self.discard.subspan(0, len)?,
            dir: self.dir,
            dose: self.doses,
            slots: self.slots,
        })
    }

    pub(super) fn row_span(self, row: u64) -> Result<Span> {
        if row >= self.max_rows {
            return Err(format!("steering row {row} exceeds {}", self.max_rows).into());
        }
        Ok(self.input.subspan(row * STEER_ROW_BYTES, STEER_ROW_BYTES)?)
    }
}

fn is_steer_combine(n: &NodeIoView<'_>, layer: usize) -> bool {
    matches!(n.guid, "gaudium_hc_comb_norm" | "gaudium_hc_comb_norm_fp8")
        && split_layer(n.name) == Some((layer, "mhc_hc_comb_norm"))
}

fn steer_program(rows_per_slot: u32, slots: u32) -> Result<Program> {
    Ok(Program {
        file: crate::engine::direct_steer::STEER_KERNEL.file,
        spec: crate::engine::direct_steer::steer_kernel_spec(),
        scalars: &[],
        space: crate::engine::direct_steer::steer_space(rows_per_slot, slots)?,
    })
}

// TODO(proof #1217): matrix groups are independent within a level.
// The pinned SDK verifies all accesses, including overlapping producers.
fn edges(ops: &[Work]) -> Vec<Vec<usize>> {
    let mut edges = Vec::with_capacity(ops.len());
    let mut previous = 0..0;
    for g in ops.chunk_by(|a, b| matches!(a, Work::Matrix(_)) && matches!(b, Work::Matrix(_))) {
        let start = edges.len();
        edges.extend(g.iter().map(|_| previous.clone().collect()));
        previous = start..edges.len();
    }
    edges
}
struct Section<'a> {
    ops: &'a [Work],
    /// The pairs of these operations, by their place in `ops`.
    pairs: Vec<ParallelGemm>,
    labels: &'a [String],
    layers: u32,
    /// [`Sequence::beside`].
    beside: bool,
    /// The attention core of one layer or a part of it ([`Sequence::split`], [`Section::pieces`]).
    core: bool,
    /// What its operations write more than once: the recurrences of wide tiles ([`direct_gdn`])
    /// or SRAM-resident gathered attention cores ([`sram_gather`]).
    reuse: Vec<Span>,
    /// Explicit ordering edges `(from, to)` indexed into `ops`, added on top of [`Self::controls`].
    explicit: Vec<(usize, usize)>,
}

impl Section<'_> {
    /// Its layers whose experts leave the padding of a tile out.
    fn trimmed(&self) -> u32 {
        self.ops.iter().filter(|op| matches!(op, Work::Kernel(p, ..) if p.file == group::GROUP_TRIM)).count() as u32
    }
}

impl Sequence {
    // TODO(proof #1217): split only at layer boundaries so every
    // section owns complete expert groups and preserves shared route offsets.
    fn sections(&self, plan: &RowsPlan) -> Result<Vec<Section<'_>>> {
        let n = self.ops.len();
        if self.labels.len() != n {
            return Err("target operation label count mismatch".into());
        }
        let mut splits: Vec<(usize, usize)> = Vec::new();
        let split_batch = plan.batched && n > 2048;
        let drained = plan.drained_sections();
        if split_batch || plan.rows == 64 || drained.is_some() {
            let target_parts = if let Some(parts) = drained {
                // One attention layer each, which bounds the live gather scratch and keeps every
                // section well below MAX_WINDOWED_NODES = 4096.
                parts
            } else if split_batch {
                (n / 1500).max(2)
            } else {
                2
            };
            let step_l = LAYERS.div_ceil(target_parts).max(1);
            let mut cur_l = step_l;
            while cur_l < LAYERS {
                let pfx = format!("L{cur_l}_");
                let pos = self
                    .labels
                    .iter()
                    .position(|s| s.starts_with(&pfx))
                    .ok_or_else(|| format!("missing layer {cur_l} boundary"))?;
                splits.push((pos, cur_l));
                cur_l += step_l;
            }
        }
        splits.push((n, LAYERS));
        let mut start = 0;
        let mut prev_l = 0;
        let mut groups = Vec::new();
        let mut word = 0;
        let mut layer = 0;
        for (end, end_l) in splits {
            if end <= start || end - start > 4096 {
                return Err("invalid target section size".into());
            }
            // TODO(proof #1217): layer-local scratch may be reused
            // beyond this interval only after all operations here have drained.
            if drained.is_some()
                && self.labels[start..end].iter().any(|label| {
                    split_layer(label).is_some_and(|(l, _)| !(prev_l..end_l).contains(&l))
                })
            {
                return Err("drained step operation outside its layer section".into());
            }
            let ops = &self.ops[start..end];
            let mut routed = 0;
            let launches = route_batches(plan.rows) * 2;
            for op in ops {
                if matches!(op, Work::Routed(..)) {
                    if routed % launches == 0 {
                        if self.published.get(layer) != Some(&word) {
                            return Err("target section cuts an expert group".into());
                        }
                        layer += 1;
                    }
                    routed += 1;
                }
                word = word.checked_add(op.wds()).ok_or("route overflow")?;
            }
            let layers = end_l.min(plan.expert_layers()) - prev_l;
            if routed != layers as u64 * launches {
                return Err(format!(
                    "incomplete target section: routed={routed} want {} (layers {prev_l}..{end_l})",
                    layers as u64 * launches
                )
                .into());
            }
            let sec_edges: Vec<(usize, usize)> = self
                .edges
                .iter()
                .copied()
                .filter(|&(a, b)| (start..end).contains(&a) && (start..end).contains(&b))
                .map(|(a, b)| (a - start, b - start))
                .collect();
            groups.push(Section {
                ops,
                pairs: pairs::within(&self.pairs, start..end),
                labels: &self.labels[start..end],
                layers: layers as u32,
                beside: self.beside,
                core: false,
                reuse: vec![],
                explicit: sec_edges,
            });
            start = end;
            prev_l = end_l;
        }
        Ok(groups)
    }

    /// [`Self::sections`] with every recurrence of a wide tile as a section of its own, and with
    /// `cores` the attention core of every layer too: from the index scores to the attention sums,
    /// which is all that differs between two [`Reach`]es of a step. The rest of the step is then
    /// loaded once for all of them.
    // TODO(proof #1217): the parts of a section are its operations in order, each once,
    // a core or a recurrence holds no routed product, and the rest of the step is the same for
    // every reach.
    fn split(&self, plan: &RowsPlan, cores: bool) -> Result<Vec<Section<'_>>> {
        let launches = route_batches(plan.rows) as usize * 2;
        let mut out = Vec::new();
        let (mut start, mut recurrences, mut sram_cores) = (
            0,
            self.recurrences.iter().peekable(),
            self.core_reuse.iter().peekable(),
        );
        for whole in self.sections(plan)? {
            let n = whole.ops.len();
            // the parts to cut out, in order: (range, is_core, reuse_spans)
            let mut cuts: Vec<(std::ops::Range<usize>, bool, Vec<Span>)> = vec![];
            while let Some((at, again)) = recurrences.next_if(|(at, _)| at.end <= start + n) {
                cuts.push((
                    at.start.checked_sub(start).ok_or("a recurrence in two sections")?..at.end - start,
                    false,
                    vec![*again],
                ));
            }
            let mut core_ranges: Vec<(std::ops::Range<usize>, Vec<Span>)> = vec![];
            while let Some((at, spans)) = sram_cores.next_if(|(at, _)| at.end <= start + n) {
                core_ranges.push((
                    at.start.checked_sub(start).ok_or("an SRAM core in two sections")?..at.end - start,
                    spans.clone(),
                ));
            }
            if cores {
                let mut from = 0;
                while let Some(at) = whole.labels[from..].iter().position(|l| l.contains("_qsa_dot")).map(|i| from + i) {
                    let (layer, _) = split_layer(&whole.labels[at]).ok_or("an index product outside a layer")?;
                    let end = format!("L{layer}_attn_post");
                    from = whole.labels[at..].iter().position(|l| l.starts_with(&end)).ok_or("an attention without its output")? + at;
                    let mut reuse = Vec::new();
                    for (r, spans) in &core_ranges {
                        if r.start >= at && r.end <= from {
                            reuse.extend(spans.iter().copied());
                        }
                    }
                    cuts.push((at..from, true, reuse));
                }
            } else {
                for (r, spans) in core_ranges {
                    cuts.push((r, false, spans));
                }
            }
            cuts.sort_by_key(|(at, _, _)| at.start);
            start += n;
            if cuts.is_empty() {
                out.push(whole);
                continue;
            }
            let mut add = |at: std::ops::Range<usize>, core: bool, reuse: Vec<Span>| -> Result<()> {
                let ops = &whole.ops[at.clone()];
                let routed = ops.iter().filter(|op| matches!(op, Work::Routed(..))).count();
                if ops.is_empty() || !routed.is_multiple_of(launches) || (core || !reuse.is_empty()) && routed > 0 {
                    return Err("a part of a step cuts an expert group".into());
                }
                out.push(Section { layers: (routed / launches) as u32, core, reuse, ..whole.part(at) });
                Ok(())
            };
            let mut from = 0;
            for (at, is_core, reuse) in cuts {
                if at.start > from {
                    add(from..at.start, false, vec![])?;
                }
                from = at.end;
                add(at, is_core, reuse)?;
            }
            if from < n {
                add(from..n, false, vec![])?;
            }
        }
        if recurrences.next().is_some() {
            return Err("a recurrence in two sections".into());
        }
        if sram_cores.next().is_some() {
            return Err("an SRAM core in two sections".into());
        }
        Ok(out)
    }
}

/// Launched tiles of one program of an attention core to start with. The card's completion counter
/// tells fewer than 128 dispatches of a publication apart, and the kernels take a few.
const PIECE_TILES: u32 = 124;

/// Whether the SDK refused a program for want of completions: without a product of several tiles
/// (`PacketError::Completion`), or with one, which it names (`PacketError::Tiles`).
fn too_long(e: &str) -> bool {
    e.contains(&g2cf_exec::packets::PacketError::Completion.to_string()) || e.contains("completions exceed the limit of")
}

impl<'a> Section<'a> {
    /// Whether `op` reads or writes any byte inside `spans`.
    fn touches(op: &Work, spans: &[Span]) -> bool {
        if spans.is_empty() || matches!(op, Work::Routed(..)) {
            return false;
        }
        let [reads, writes] = op.operands();
        reads
            .into_iter()
            .chain(writes)
            .any(|r| spans.iter().any(|s| s.address() < r.end && r.start < s.address() + s.bytes()))
    }

    /// The operations `at` of this section, with their pairs, touched reuse spans and explicit edges.
    fn part(&self, at: std::ops::Range<usize>) -> Section<'a> {
        let (ops, labels) = (&self.ops[at.clone()], &self.labels[at.clone()]);
        let reuse: Vec<Span> = self
            .reuse
            .iter()
            .copied()
            .filter(|s| ops.iter().any(|op| Self::touches(op, std::slice::from_ref(s))))
            .collect();
        let explicit: Vec<(usize, usize)> = self
            .explicit
            .iter()
            .copied()
            .filter(|&(a, b)| at.contains(&a) && at.contains(&b))
            .map(|(a, b)| (a - at.start, b - at.start))
            .collect();
        Section { ops, labels, pairs: pairs::within(&self.pairs, at), reuse, explicit, ..*self }
    }

    /// The first operation that writes non-reuse bytes an earlier one read or wrote, which the SDK
    /// takes in no single program. For a section that also holds an SRAM reuse loop, backs the cut
    /// up to the start of the reuse loop so no reuse span or explicit edge is split across programs.
    fn rewrites(&self) -> Option<usize> {
        let mut used: Vec<std::ops::Range<u64>> = Vec::new();
        let in_reuse = |w: &std::ops::Range<u64>| {
            self.reuse.iter().any(|r| r.address() <= w.start && w.end <= r.address() + r.bytes())
        };
        let at = self.ops.iter().position(|op| {
            let [reads, writes] = op.operands();
            let again = writes
                .iter()
                .any(|w| !in_reuse(w) && used.iter().any(|o| o.start < w.end && w.start < o.end));
            used.extend(reads.into_iter().chain(writes));
            again
        })?;
        if !self.reuse.is_empty() {
            if let Some(first) = self.ops[..=at].iter().position(|op| Self::touches(op, &self.reuse)) {
                if first > 0 {
                    return Some(first);
                }
            }
        }
        Some(at)
    }

    /// This section in consecutive parts of at most `tiles` launched tiles each. A product of one
    /// tile shares a dispatch with others and counts nothing. The SDK refuses an operation that
    /// reads what both its own program and an earlier one wrote, so a part ends where no later
    /// operation reads across, or, within a product too long for one part, at any of its rows: then
    /// what reads the whole product starts another part.
    // TODO(proof #1217): the parts hold every operation once and in order, none is empty,
    // no operation reads bytes of two parts of which one is its own, no part writes a byte twice, and
    // only a section without a routed product is cut.
    fn pieces(&self, tiles: u32) -> Vec<Section<'a>> {
        let part = |from: usize, to: usize| self.part(from..to);
        // (a packed step has its gathered rows where its index scores were)
        if let Some(at) = self.core.then(|| self.rewrites()).flatten() {
            return [part(0, at), part(at, self.ops.len())].iter().flat_map(|s| s.pieces(tiles)).collect();
        }
        let weight = |op: &Work| if op.stock() > 1 { op.stock() } else { 0 };
        // A section with SRAM reuse uses `prepare_tiled_windows_reusing`, which handles multi-window
        // completion internally and must not be split across ping-pong edges.
        if !self.core || !self.reuse.is_empty() || self.ops.iter().map(weight).sum::<u32>() <= tiles {
            return vec![part(0, self.ops.len())];
        }
        // the first and last writers of every range an operation reads
        let mut written: Vec<(usize, std::ops::Range<u64>)> = Vec::new();
        let mut met = Vec::new();
        for (i, op) in self.ops.iter().enumerate() {
            let [reads, writes] = op.operands();
            for read in reads {
                let mut by = written.iter().filter(|(_, w)| w.start < read.end && read.start < w.end).map(|&(at, _)| at);
                if let Some(first) = by.next() {
                    met.push((first, by.next_back().unwrap_or(first), i));
                }
            }
            written.extend(writes.into_iter().map(|w| (i, w)));
        }
        // What reads more than fits one part starts a part anyway. Whether its writers are better
        // kept in as few parts as possible depends on the core, so the shorter of both ways counts.
        let long = |first: usize, last: usize| self.ops[first..=last].iter().map(weight).sum::<u32>() > tiles;
        let apart: Vec<_> = met.iter().copied().filter(|&(first, last, _)| !long(first, last)).collect();
        let cut = |keep: &[(usize, usize, usize)]| {
            let clean = |at: usize| !keep.iter().any(|&(first, last, _)| first < at && at <= last);
            let (mut out, mut from, mut held) = (Vec::new(), 0, 0);
            let mut i = 0;
            while i < self.ops.len() {
                let mixed = met.iter().any(|&(first, last, reader)| reader == i && first < from && from <= last);
                let full = held + weight(&self.ops[i]) > tiles;
                if i > from && (mixed || full) {
                    let end = if mixed { i } else { (from + 1..=i).rev().find(|&at| clean(at)).unwrap_or(i) };
                    out.push(part(from, end));
                    (from, held, i) = (end, 0, end);
                    continue;
                }
                held += weight(&self.ops[i]);
                i += 1;
            }
            out.push(part(from, self.ops.len()));
            out
        };
        let (all, some) = (cut(&met), cut(&apart));
        if some.len() < all.len() { some } else { all }
    }

    /// `build`s this section as one program or, an attention core, in as many as it takes: a
    /// program without routed products publishes once. `tiles` ([`PIECE_TILES`]) shrinks until
    /// every part fits, and the cores of a step share it. Programs built in vain go to `undo`.
    // TODO(proof #1217): only the programs of one whole pass over the parts are returned.
    fn in_pieces<C, T>(
        &self,
        cx: &mut C,
        tiles: &mut u32,
        build: impl Fn(&mut C, &Section<'a>) -> Result<T>,
        undo: impl Fn(&mut C, Vec<T>) -> Result<()>,
    ) -> Result<Vec<T>> {
        loop {
            let mut done = Vec::new();
            let mut failed = None;
            for piece in self.pieces(*tiles) {
                match build(cx, &piece) {
                    Ok(program) => done.push(program),
                    Err(e) => {
                        failed = Some(e);
                        break;
                    }
                }
            }
            let Some(e) = failed else { return Ok(done) };
            let long = too_long(&e.to_string());
            if !long || !self.core || *tiles <= PIECE_TILES / 2 {
                return cleanup::finish(Err(e), "release a part of an attention core", undo(cx, done));
            }
            undo(cx, done)?;
            *tiles -= 4;
        }
    }
}

impl Section<'_> {
    fn controls(&self) -> Vec<Vec<usize>> {
        let mut mandatory = edges(self.ops);
        // TODO(proof #1217): a publisher that reads and writes nothing of the products
        // before it still follows every kernel and expert train they follow. What reads those
        // products waits for them by their data.
        if self.beside {
            for i in 1..self.ops.len() {
                if pairs::publishes_beside(&self.ops[..=i]) {
                    mandatory[i] = mandatory[i - 1].clone();
                }
            }
        }
        // Keep explicit order through the route publishers and each expert
        // group. Other data edges are inferred by the SDK for each launch.
        for (i, deps) in mandatory.iter_mut().enumerate() {
            if !self.labels[i].contains("_mw_")
                && !deps.iter().any(|&j| self.labels[j].contains("_mw_"))
            {
                deps.clear();
            }
        }
        // The lists of a grouped expert pass overlap.
        // TODO(proof #1217): the first step of a pass still follows what stands before it
        // and what stands behind the pass its last step.
        let mut at = 0;
        let expert = |l: &String| l.split_once("_mw_").map(|(layer, _)| layer.to_string());
        for run in self.labels.chunk_by(|a, b| expert(a).is_some() && expert(a) == expert(b)) {
            let steps: Vec<_> = run.iter().filter_map(|l| Some(l.split_once("_mw_")?.1)).collect();
            for (i, after) in direct_experts::waits(&steps).into_iter().flatten().enumerate().skip(1) {
                mandatory[at + i] = after.into_iter().map(|j| at + j).collect();
            }
            at += run.len();
        }
        // TODO(proof #1217): cap the direct predecessor set of a
        // consumer of >64 independent writes (128/256 embedding rows or
        // 128/256/512 attention planes). The 32 chains cover every writer
        // without changing reduction order, keeping fan-in <= 32 <= 64.
        let mut start = 0;
        for g in self.ops.chunk_by(|a, b| match (a, b) {
            (Work::Matrix(Operation::Fp32(_)), Work::Matrix(Operation::Fp32(_))) => true,
            (Work::Kernel(a, ..), Work::Kernel(b, ..)) => {
                a.file == "direct_embedp_gaudi2.o" && a.file == b.file
            }
            _ => false,
        }) {
            if g.len() > 64 {
                for i in start + 32..start + g.len() {
                    mandatory[i].push(i - 32);
                }
            }
            start += g.len();
        }
        // TODO(proof #1217): the row panels of one indexer product
        // run in INDEX_CHAINS chains, one after another in each, so that many
        // descriptors of it are in flight. Panels of several tiles run in one.
        let long: BTreeSet<&str> = self.labels.iter().zip(self.ops).filter(|(_, op)| !matches!(op, Work::Matrix(Operation::Fp32(m)) if m.tile_count() == 1))
            .filter_map(|(l, _)| panel(l)).collect();
        for (i, label) in self.labels.iter().enumerate() {
            let Some(product) = panel(label) else { continue };
            let chains = if long.contains(product) { 1 } else { INDEX_CHAINS };
            if i.checked_sub(chains).is_some_and(|j| panel(&self.labels[j]) == Some(product)) {
                mandatory[i].push(i - chains);
            }
        }
        for &(from, to) in &self.explicit {
            mandatory[to].push(from);
        }
        for deps in &mut mandatory {
            if deps.len() > 1 {
                deps.sort_unstable();
                deps.dedup();
            }
        }
        mandatory
    }
}

/// Panels of an indexer product that may be in flight. Measured on the card with tiles of 512 rows
/// and blocks of 2,048: four read a prompt 1 to 4 % faster than one, eight no faster than four.
const INDEX_CHAINS: usize = 4;

// The indexer product of a layer when its label names one of its row panels.
fn panel(label: &str) -> Option<&str> {
    let (product, index) = label.rsplit_once('_')?;
    (product.ends_with("_qsa_dot") && index.bytes().all(|b| b.is_ascii_digit())).then_some(product)
}

// TODO(proof #1217): the model, the slab, the ID lines and the
// route words are disjoint, aligned spans of one checked HBM range.
fn step_spans(p: &RowsPlan, routes: u64) -> Result<[Span; 4]> {
    let mut a = Arena::hbm(0x1001_6000_0000_0000, 160 << 30)?;
    Ok([
        a.persistent(p.layout.bytes(), CACHE_LINE)?,
        a.persistent(p.scratch_bytes, CACHE_LINE)?,
        a.persistent(line_bytes(p.rows), CACHE_LINE)?,
        a.persistent(routes, CACHE_LINE)?,
    ])
}

#[cfg(test)]
fn storage(p: &RowsPlan) -> Result<[Span; 4]> {
    step_spans(p, route_bytes(p)?)
}

#[cfg(test)]
fn proof(p: &RowsPlan, dir: &Path, prefill_commit: bool) -> Result<Library> {
    proof_with_steer(p, dir, prefill_commit, None)
}

fn proof_steered(p: &RowsPlan, dir: &Path, prefill_commit: bool, steer_layer: Option<usize>) -> Result<Library> {
    proof_with_steer(p, dir, prefill_commit, steer_layer.map(|l| (l, 1)))
}

fn proof_steered_slots(p: &RowsPlan, dir: &Path, prefill_commit: bool, steer_layer: Option<usize>, slots: u32) -> Result<Library> {
    proof_with_steer(p, dir, prefill_commit, steer_layer.map(|l| (l, slots)))
}

fn proof_with_steer(
    p: &RowsPlan,
    dir: &Path,
    prefill_commit: bool,
    steer_cfg: Option<(usize, u32)>,
) -> Result<Library> {
    let mut a = Arena::hbm(0x1001_6000_0000_0000, 160 << 30)?;
    let model = a.persistent(p.layout.bytes(), CACHE_LINE)?;
    let scratch = a.persistent(p.scratch_bytes, CACHE_LINE)?;
    let id_lines = a.persistent(line_bytes(p.rows), CACHE_LINE)?;
    let storage = a.persistent(route_bytes(p)?, CACHE_LINE)?;
    let steer = match steer_cfg {
        Some((layer, slots)) => {
            let span = a.persistent(SteerArena::total_bytes_for(p.rows, slots)?, CACHE_LINE)?;
            let arena = SteerArena::cut_for(layer, span, p.rows, slots)?;
            Some(if slots == 1 { arena.bind_slice(0, p.rows)? } else { arena.bind_shared(p.rows)? })
        }
        None => None,
    };
    let build = |odd| {
        Bound {
            p,
            b: p.bind(model, scratch)?,
            odd,
            id_lines,
            prefill_commit,
        }
        .lower_scan_steered(storage, Reach::whole(p), false, steer)
    };
    let first = build(false)?;
    let second = build(true)?;
    if first.published != second.published
        || first.stock != second.stock
        || edges(&first.ops) != edges(&second.ops)
    {
        return Err("parity changes the schedule".into());
    }
    packed::catalog(p)?;
    let lib = Library::load(&first.ops, dir)?;
    lib.authenticate(rows::Rows::new(p.rows.min(8).try_into()?)?)?;
    Ok(lib)
}
#[cfg(test)]
mod tests {
    use super::*;
    use super::super::planner::INDEX_ROWS;

    /// Whether `file` sums the index scores, whatever their layout.
    fn is_score(file: &str) -> bool {
        matches!(file, "qsa_score_gaudi2.o" | replay::SCORE_PLANES)
    }

    #[test]
    #[ignore = "authenticates the release objects in GAUDIUM_KERNELS"]
    fn fp8_steps_authenticate_and_pack_their_windows() -> Result<()> {
        let dir = std::env::var("GAUDIUM_KERNELS").map_err(|e| e.to_string())?;
        // FP8, hybrid FP8 experts, and BF16 as the control of the host model.
        for (dense, experts) in [(true, true), (false, true), (false, false)] {
            let spec = if experts {
                super::super::decode::resolved_fp8_spec(dense)
            } else {
                crate::engine::qwen4::tests::spec_35b()
            };
            let cases = [1, 2, 4, 8].map(|t| (t, 8192, 8)).into_iter().chain([
                (32, 4096, 64),
                (64, 4096, 64),
                (128, 8192, 0),
                (256, 8192, 0),
                (512, 8192, 0),
            ]);
            for (t, ctx, widest) in cases {
                let p = match t {
                    65.. => RowsPlan::build_wide_prompt_ctx(&spec, t, ctx)?,
                    _ => RowsPlan::build_ctx_capped(&spec, t, ctx, widest)?,
                };
                let lib = proof(&p, Path::new(&dir), false)?;
                let auth = lib.authenticate(rows::Rows::new(t.min(8) as u32)?)?;
                let [model, scratch, id_lines, routes] = storage(&p)?;
                let seq = Bound {
                    p: &p,
                    b: p.bind(model, scratch)?,
                    odd: false,
                    id_lines,
                    prefill_commit: false,
                }
                .lower(routes)?;
                let layout = window::pack(&seq.ops, &auth)?;
                window::entries(&layout, &auth)?;
                // Every kernel binds (no written view overlaps another view)
                // and every section orders its operations.
                // The session's data buffers, and kernel code outside them.
                let data = [model, scratch, id_lines, routes];
                let code = Arena::hbm(0x1001_6000_0000_0000 + (159 << 30), g2cf_exec::tpc::KERNEL_BYTES)?.backing();
                let owned = [model, scratch, id_lines, routes, code];
                let mut checked = 0;
                // Every operand of every operation lies inside one data buffer.
                let inside = |base: u64, len: u64| data.iter().any(|b| {
                    base >= b.address() && base.checked_add(len).is_some_and(|e| e <= b.address() + b.bytes())
                });
                for (i, w) in seq.ops.iter().enumerate() {
                    let spans: Vec<(u64, u64)> = match w {
                        Work::Kernel(_, args, _) => args.iter().map(|a| (a.buffer.address(), a.buffer.bytes())).collect(),
                        Work::Matrix(Operation::Gemm(g)) => g.matrix_spans().to_vec(),
                        Work::Matrix(Operation::Fp32(g)) => g.matrix_spans().to_vec(),
                        Work::Matrix(_) => vec![],
                        Work::Routed(t, _) => [t.a(), t.b(), t.c(), t.routes()].map(|s| (s.address(), s.bytes())).to_vec(),
                    };
                    if let Some(&(base, len)) = spans.iter().find(|&&(b, l)| !inside(b, l)) {
                        let what = match w {
                            Work::Kernel(p, ..) => p.file.to_string(),
                            Work::Matrix(_) => "matrix".into(),
                            Work::Routed(..) => "routed".into(),
                        };
                        return Err(format!("T{t} op {i} {what}: {base:#x}+{len:#x} outside the data buffers").into());
                    }
                }
                for (part, section) in seq.split(&p, false)?.into_iter().enumerate() {
                    // The device inference admits no rewrite but in the reuse spans of a
                    // recurrence, which it checks below: a write may not touch bytes an earlier
                    // operation of the same section read or wrote. A read that meets such a
                    // write must be covered by writes of the section in full.
                    // This model covers the H6 kernels that cannot be bound
                    // on the host.
                    let mut seen: Vec<(Span, bool, usize)> = vec![];
                    for (i, w) in section.ops.iter().enumerate() {
                        let mut views: Vec<(Span, bool)> = vec![];
                        match w {
                            Work::Kernel(p, args, scalars) => {
                                use g2cf_exec::tpc::{Element::U32, Operand::Output};
                                let words = p.spec.operands.iter().position(|o| matches!(o, Output(U32)));
                                for (n, (a, o)) in args.iter().zip(p.spec.operands).enumerate() {
                                    // A publisher writes only from its word coordinate on (a list of the words behind it whole).
                                    let sliced = rows::publishes(p.file) || matches!(p.file, group::COPY | rows::COPY);
                                    let skip = match (o, scalars.as_slice()) {
                                        (Output(U32), [v]) if sliced && Some(n) == words => 4 * u64::from(*v),
                                        _ => 0,
                                    };
                                    let v = a.buffer.subspan(skip, a.buffer.bytes() - skip)?;
                                    views.push((v, matches!(o, Output(_))));
                                }
                            }
                            Work::Matrix(op) => {
                                let spans = match op {
                                    Operation::Gemm(g) => g.matrix_spans(),
                                    Operation::Fp32(g) => g.matrix_spans(),
                                    Operation::DenseF32(g) if !g.adds_to_output() => g.matrix_spans(),
                                    _ => continue,
                                };
                                for (j, (base, len)) in spans.into_iter().enumerate() {
                                    views.push((Arena::hbm(base, len)?.backing(), j == 2));
                                }
                            }
                            Work::Routed(r, _) => {
                                views.extend([(r.a(), false), (r.b(), false), (r.routes(), false), (r.c(), true)]);
                            }
                        }
                        for &(v, write) in &views {
                            if !write {
                                let mut writers: Vec<_> =
                                    seen.iter().filter(|(o, w, _)| *w && o.overlaps(v)).map(|(o, ..)| *o).collect();
                                writers.sort_by_key(|o| o.address());
                                let mut end = v.address();
                                for o in &writers {
                                    if o.address() <= end {
                                        end = end.max(o.address() + o.bytes());
                                    }
                                }
                                if !writers.is_empty() && end < v.address() + v.bytes() {
                                    return Err(format!(
                                        "T{t} part {part}: op {i} {} mixes older bytes with this section's",
                                        section.labels.get(i).map_or("?", |l| l.as_str()),
                                    )
                                    .into());
                                }
                                continue;
                            }
                            let again = section.reuse.iter().any(|r| r.contains(v));
                            if let Some(&(_, _, j)) = seen.iter().find(|(o, ..)| o.overlaps(v) && !(again && v.contains(*o))) {
                                return Err(format!(
                                    "T{t} part {part}: op {i} {} rewrites bytes of op {j} {}",
                                    section.labels.get(i).map_or("?", |l| l.as_str()),
                                    section.labels.get(j).map_or("?", |l| l.as_str()),
                                )
                                .into());
                            }
                        }
                        seen.extend(views.into_iter().map(|(v, w)| (v, w, i)));
                    }
                    let mut nodes = vec![];
                    let mut h6 = false;
                    for (w, after) in section.ops.iter().zip(section.controls()) {
                        let op = match w {
                            Work::Kernel(p, args, scalars) => {
                                let k = &auth[p.file];
                                if k.needs_h6() {
                                    h6 = true;
                                    continue;
                                }
                                Operation::Tpc(
                                    k.launch(&owned, code, args, scalars, p.space, Cache::Prefetch)
                                        .map_err(|e| format!("T{t} {}: {e}", p.file))?,
                                )
                            }
                            Work::Matrix(op) => op.clone(),
                            Work::Routed(train, _) => Operation::CompactMme(train.clone()),
                        };
                        nodes.push(Node { op, after });
                    }
                    // A section with H6 kernels cannot be bound on the host.
                    if !h6 {
                        g2cf_exec::packets::dag::Dag::with_tiled_reuse(nodes, &data, &section.reuse)
                            .map_err(|e| format!("T{t} part {part} dependencies: {e}"))?;
                        checked += 1;
                    }
                }
                eprintln!("T{t} dense={dense}: {checked} sections ordered on the host");
            }
        }
        Ok(())
    }

    // TODO(proof #1217): an FP8 step lowers every FP8 product, cast
    // and expert layer once, on the same schedule for both parities.
    #[test]
    fn fp8_rows_lower_products_casts_and_experts() -> Result<()> {
        for dense in [true, false] {
            let spec = super::super::decode::resolved_fp8_spec(dense);
            assert_eq!((spec.fp8_weights, spec.fp8_moe_experts), (dense, true));
            // Row passes at a long context, grouped passes at 4096 with and
            // without the prompt commit.
            let cases = [1, 2, 4, 8].map(|t| (t, 8192, 8, false)).into_iter().chain([
                (32, 4096, 64, false),
                (64, 4096, 64, false),
                (64, 4096, 64, true),
                (128, 8192, 0, false),
                (256, 8192, 0, false),
                (512, 8192, 0, false),
            ]);
            for (t, ctx, widest, commit) in cases {
                // (a wide prompt tile leaves out the last layer's experts and what follows them)
                let p = match t {
                    65.. => RowsPlan::build_wide_prompt_ctx(&spec, t, ctx)?,
                    _ => RowsPlan::build_ctx_capped(&spec, t, ctx, widest)?,
                };
                let layers = p.expert_layers();
                let left_out = LAYERS - layers;
                assert_eq!(p.weight_format(), if dense { "FP8" } else { "HYBRID-MOE-FP8" });
                let [model, scratch, id_lines, routes] = storage(&p)?;
                let mut last = None;
                for odd in [false, true] {
                    let seq = Bound {
                        p: &p,
                        b: p.bind(model, scratch)?,
                        odd,
                        id_lines,
                        prefill_commit: commit,
                    }
                    .lower(routes)
                    .map_err(|e| format!("T{t} dense={dense}: {e}"))?;
                    let few = |f| rows::FEW_BUILDS.iter().find(|b| b.0 == f && t <= 8).map(|b| b.1);
                    let object = |f| few(f).unwrap_or(super::super::wide_prompt::wide_file(f, t));
                    let files = |f: &'static str| {
                        seq.ops
                            .iter()
                            .filter(|w| matches!(w, Work::Kernel(p, ..) if p.file == object(f)))
                            .count()
                    };
                    assert_eq!(files(crate::engine::direct_fp8::CHSCALE_FILE), if dense { 100 - left_out } else { 0 });
                    assert_eq!(files("#native_cast_2048"), if dense { 80 - left_out } else { 0 });
                    // (the publisher of one row gathers it)
                    let gather = if t == 1 { rows::ONE_ROW_FP8 } else { rows::GATHER_FP8 };
                    assert_eq!(files(rows::GATHER_FP8) + files(rows::ONE_ROW_FP8), layers);
                    for f in [gather, rows::COMB_FP8] {
                        assert_eq!(files(f), layers, "{f}");
                    }
                    let batches = if t > 8 { route_batches(t) as usize } else { 1 };
                    assert_eq!(files(rows::SWIGLU_FP8), layers * batches);
                    let fp8_kernels = [
                        if t == 1 { "gdn_one_fp8_k16r2s_gaudi2.o" } else { "gdn_postd_fp8_k16r2s_gaudi2.o" },
                        "attn_post_f32_fp8_g2q8_gaudi2.o",
                        "moe_act_fp8_gaudi2.o",
                        "hc_comb_norm_fp8_gaudi2.o",
                    ];
                    let fused: usize = fp8_kernels.iter().map(|f| files(f)).sum();
                    assert_eq!(fused, if dense { 30 + 10 - left_out + 2 * layers } else { 0 });
                    let routed = seq.ops.iter().filter(|w| matches!(w, Work::Routed(..))).count();
                    let batches = if t > 8 { route_batches(t) as usize } else { 1 };
                    assert_eq!(routed, 2 * layers * batches);
                    // The served MME images route no transposed or pitched bank.
                    for w in &seq.ops {
                        if let Work::Routed(train, _) = w {
                            assert_eq!(train.b_layout(), g2cf_mme_desc::BLayout::Kn);
                            assert_eq!(train.row_strides(), [train.k(), train.n(), train.n()]);
                        }
                    }
                    assert_eq!(files(group::GROUP_TRIM) + files(group::COMB_PAD), 0);
                    let shape = (seq.published.clone(), seq.stock, edges(&seq.ops));
                    assert!(last.as_ref().is_none_or(|l| *l == shape));
                    last = Some(shape);
                }
            }
        }
        Ok(())
    }
    /// A width planned from the steps the widths of a load share is the one planned by itself, made
    /// ahead beside the others or when it is asked for.
    #[test]
    fn widths_planned_together_are_those_planned_alone() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        let ctx = 262_144;
        let text = |p: RowsPlan| {
            route_bytes(&p).unwrap();
            format!("{p:?}")
        };
        let forms = [(1, false), (64, false), (512, true)];
        let mut widths = Widths::new(&spec, ctx).unwrap();
        // (the first is made when it is asked for)
        widths.ahead(&forms[1..]).unwrap();
        let alone = crate::engine::qwen4::direct::planner::in_parallel(&forms, |&(rows, packed)| {
            let plan = if packed { RowsPlan::build_wide_prompt_packed(&spec, rows, ctx) } else { RowsPlan::build_replay_ctx(&spec, rows, ctx) };
            text(plan.unwrap())
        }).unwrap();
        for (form, alone) in forms.into_iter().zip(alone) {
            // (not `assert_eq`: a plan prints as megabytes)
            assert!(text(widths.plan(form).unwrap()) == alone, "{form:?}");
        }
    }

    /// A tier adds the first of its widths the budget admits beside what is taken, and a load
    /// that fits only its fixed widths keeps them: a wide tile never costs the context.
    #[test]
    fn widen_takes_the_widest_tile_that_fits_and_never_drops_a_fixed_width() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        let base = || vec![RowsPlan::build_replay_ctx(&spec, 1, 8192).unwrap()];
        let rows = |v: &[RowsPlan]| v.iter().map(|p| p.rows).collect::<Vec<_>>();
        let mut all = base();
        widen(&mut Widths::new(&spec, 8192).unwrap(), &mut all, &[&[8], &[64, 32]], |_| Ok(true)).unwrap();
        assert_eq!(rows(&all), [1, 8, 64]);
        // a budget that admits 32 rows of workspace but not 64
        let cap = RowsPlan::build_replay_ctx(&spec, 32, 8192).unwrap().scratch_bytes;
        let mut some = base();
        widen(&mut Widths::new(&spec, 8192).unwrap(), &mut some, &[&[8], &[64, 32]], |v| {
            Ok(v.iter().all(|p| p.scratch_bytes <= cap))
        })
        .unwrap();
        assert_eq!(rows(&some), [1, 8, 32]);
        let mut none = base();
        widen(&mut Widths::new(&spec, 8192).unwrap(), &mut none, &[&[8], &[64, 32]], |v| Ok(v.len() == 1)).unwrap();
        assert_eq!(rows(&none), [1]);
        // every taken plan shares the base layout
        assert!(all.iter().chain(&some).all(|p| p.layout == all[0].layout));
        assert!(widen(&mut Widths::new(&spec, 8192).unwrap(), &mut Vec::new(), &[&[8]], |_| Ok(true)).is_err());
    }

    /// The route table of a step is as long as its descriptors, for both parities, and the widths
    /// a load takes share the SDK's arena: a width that would overflow it stays out.
    #[test]
    fn a_load_reserves_one_route_word_a_descriptor_inside_the_shared_arena() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        let spec = &spec;
        std::thread::scope(|scope| for ctx in [8192, 262_144, 1_048_576] {
            scope.spawn(move || {
            let mut plans: Vec<_> =
                [1, 2, 4, 8].into_iter().map(|t| RowsPlan::build_replay_ctx(spec, t, ctx).unwrap()).collect();
            widen(&mut Widths::new(spec, ctx).unwrap(), &mut plans, &[&[32], &[64], &[512, 256, 128]], |_| Ok(true)).unwrap();
            assert_eq!(plans.iter().map(|p| p.rows).collect::<Vec<_>>(), [1, 2, 4, 8, 32, 64, 512], "context {ctx}");
            let mut sum = 0;
            for p in &plans {
                let bytes = route_bytes(p).unwrap();
                let at = storage(p).unwrap();
                for odd in [false, true] {
                    let b = Bound { p, b: p.bind(at[0], at[1]).unwrap(), odd, id_lines: at[2], prefill_commit: false };
                    let words: u32 = b.lower(at[3]).unwrap().ops.iter().map(Work::wds).sum();
                    assert_eq!((4 * u64::from(words)).next_multiple_of(CACHE_LINE), bytes, "T{} {odd}", p.rows);
                    assert!(b.lower(at[3].subspan(0, bytes - CACHE_LINE).unwrap()).is_err(), "T{} short", p.rows);
                }
                println!("context {ctx} T{}: {bytes} route bytes", p.rows);
                sum += bytes;
            }
            println!("context {ctx}: {sum} of {ROUTE_ARENA}");
            assert!(sum <= ROUTE_ARENA && routes_fit(&plans).unwrap());
            // the second program of the wide tile has a table of its own beside them
            if let Some(until) = front(ctx) {
                assert!(sum + reach_route_bytes(plans.last().unwrap(), Reach { until, in_place: false, behind: false }).unwrap() <= ROUTE_ARENA, "context {ctx}");
            }
            // more of the same wide tile runs out of arena, never past it
            let wide = route_bytes(&plans[6]).unwrap();
            let more = (ROUTE_ARENA - sum) / wide;
            for extra in 1..=more + 1 {
                let p = RowsPlan::build_wide_prompt_ctx(spec, 512, ctx).unwrap();
                p.routes.set(wide).unwrap();
                plans.push(p);
                assert_eq!(routes_fit(&plans).unwrap(), extra <= more, "context {ctx}");
            }
            });
        });
    }
    /// Every attention form of a wide tile finds its route words in the tile's table, for each context
    /// and precision a load may have, with and without positions read in place.
    #[test]
    fn a_wide_tile_has_route_words_for_each_of_its_attention_forms() {
        let bf16 = crate::engine::qwen4::tests::spec_35b();
        let fp8 = super::super::decode::resolved_fp8_spec(true);
        std::thread::scope(|scope| {
            for (spec, ctx) in [&bf16, &fp8].into_iter().flat_map(|spec| [32_768, 65_536, 131_072, 262_144, 1 << 20].map(|ctx| (spec, ctx))) {
                scope.spawn(move || {
                    let p = RowsPlan::build_wide_prompt_ctx(spec, 512, ctx).unwrap();
                    let table = route_bytes(&p).unwrap();
                    for reach in [0, 32_768].into_iter().flat_map(|positions| in_place::reaches(&p, positions)) {
                        let bytes = reach_route_bytes(&p, reach).unwrap();
                        println!("context {ctx} fp8 {}: {reach:?} {bytes} of {table}", p.layout.fp8_experts(0));
                        assert!(bytes <= table, "context {ctx} {reach:?}");
                    }
                });
            }
        });
    }

    /// Two programs that differ in the number of products before `label` launch the same kernel on the
    /// same tensors. A route publisher alone writes to another place, that of its words in the table.
    fn same_but_for_the_route_place<S: PartialEq + std::fmt::Debug>(label: &str, a: (&Program, &[Tensor], S), b: (&Program, &[Tensor], S)) {
        let place = match a.0.file {
            group::COPY | rows::COPY => Some(1),
            f if rows::publishes(f) => Some(2),
            _ => None,
        };
        let kept = |t: &[Tensor]| t.iter().enumerate().filter(|(i, _)| Some(*i) != place).map(|(_, t)| format!("{t:?}")).collect::<Vec<_>>();
        assert_eq!((a.0.file, a.0.space, kept(a.1)), (b.0.file, b.0.space, kept(b.1)), "{label}");
        assert!(a.2 == b.2 || place.is_some(), "{label}");
    }
    /// The program for the front of the context issues exactly the index products of the full one that
    /// write scores below its limit, and every other operation as it is.
    #[test]
    fn the_front_program_drops_only_index_products_past_its_limit() {
        assert_eq!([16_384, 65_536, 262_144, 1_048_576].map(front), [None, Some(16_384), Some(65_536), Some(262_144)]);
        let spec = crate::engine::qwen4::tests::spec_35b();
        for (t, ctx) in [(256, 131_072), (512, 262_144)] {
            let p = RowsPlan::build_wide_prompt_ctx(&spec, t, ctx).unwrap();
            let until = front(ctx).unwrap();
            let [model, scratch, id_lines, storage] = step_spans(&p, ROUTE_ARENA).unwrap();
            let bound = Bound { p: &p, b: p.bind(model, scratch).unwrap(), odd: false, id_lines, prefill_commit: false };
            let (full, part) = (bound.lower(storage).unwrap(), bound.lower_reach(storage, Reach { until, in_place: false, behind: false }).unwrap());
            assert_eq!(full.sections(&p).unwrap().len(), part.sections(&p).unwrap().len());
            let [planes, live] = [ctx, until].map(|n| p.score_planes(n).unwrap());
            assert_eq!([planes, live].map(u64::from), [ctx / 16_384, until / 16_384]);
            let row_chunks = (4 * t).div_ceil(INDEX_ROWS.into());
            let mut rest = part.labels.iter().zip(&part.ops);
            let (mut cut, mut sums, mut packed) = (0, 0, Vec::new());
            for (label, a) in full.labels.iter().zip(&full.ops) {
                if let Some(product) = panel(label) {
                    let index: u64 = label[product.len() + 1..].parse().unwrap();
                    let Work::Matrix(Operation::Fp32(g)) = a else { panic!("{label}") };
                    assert_eq!((g.tile_count(), g.dimensions()), (1, [INDEX_ROWS.min(4 * t as u32), 128, 4096]), "{label}");
                    if index >= u64::from(live) * row_chunks {
                        cut += 1;
                        continue;
                    }
                    packed.push(g.matrix_spans()[2]);
                }
                let (other, b) = rest.next().unwrap();
                assert_eq!(label, other);
                match (a, b) {
                    (Work::Matrix(Operation::Gemm(a)), Work::Matrix(Operation::Gemm(b))) => assert_eq!(a, b, "{label}"),
                    (Work::Matrix(Operation::Fp32(a)), Work::Matrix(Operation::Fp32(b))) => assert_eq!(a, b, "{label}"),
                    (Work::Matrix(Operation::DenseF32(a)), Work::Matrix(Operation::DenseF32(b))) => assert_eq!(a, b, "{label}"),
                    (Work::Matrix(Operation::Reduction(_)), Work::Matrix(Operation::Reduction(_))) => {}
                    (Work::Kernel(a, x, v), Work::Kernel(b, y, w)) if label.ends_with("qsa_score") => {
                        assert_eq!((a.file, v, x[1..].iter().map(|t| t.buffer).collect::<Vec<_>>()), (b.file, w, y[1..].iter().map(|t| t.buffer).collect()));
                        assert_eq!(x[3].size, y[3].size, "the sums stay where the selection reads them");
                        assert_eq!((b.space.grid[0], y[0].size[..3].to_vec()), ((until / 4096) as u32, vec![4096, 4 * t as u32, live]));
                        // the products fill what the sums read, without a hole
                        let mut at = y[0].buffer.address();
                        for (from, bytes) in packed.drain(..) {
                            assert_eq!(from, at, "{label}");
                            at += bytes;
                        }
                        assert_eq!(at, y[0].buffer.address() + y[0].buffer.bytes(), "{label}");
                        sums += 1;
                    }
                    (Work::Kernel(a, x, v), Work::Kernel(b, y, w)) => {
                        same_but_for_the_route_place(label, (a, x, v), (b, y, w));
                    }
                    (Work::Routed(..), Work::Routed(..)) => {}
                    _ => panic!("{label} changed its kind"),
                }
            }
            assert!(rest.next().is_none());
            // every fourth layer scores the index; no prompt tile reads the scores of the last one
            assert_eq!(sums, LAYERS as u64 / 4 - 1, "T{t}");
            assert_eq!(cut, sums * row_chunks * u64::from(planes - live), "T{t}");
            let [whole, short] = [route_bytes(&p).unwrap(), reach_route_bytes(&p, Reach { until, in_place: false, behind: false }).unwrap()];
            assert!(whole - short <= 4 * cut + CACHE_LINE && short < whole);
        }
    }
    /// A narrow step for a front of the context is the whole one with fewer columns of index scores:
    /// the products write them at the start of their tensor without a hole, the sums put them where
    /// the selection of the whole context reads.
    #[test]
    fn a_narrow_step_for_a_front_differs_only_in_its_index_scores() {
        assert_eq!([1 << 20, 1 << 18, 1 << 15, 1 << 14].map(|n| fronts(n).collect::<Vec<_>>()), [vec![262_144, 65_536, 16_384], vec![65_536, 16_384], vec![16_384], vec![]]);
        let bf16 = crate::engine::qwen4::tests::spec_35b();
        let fp8 = super::super::decode::resolved_fp8_spec(true);
        for (spec, t, ctx, until, odd) in [
            (&bf16, 1, 1 << 20, 1 << 18, false),
            (&bf16, 2, 1 << 20, 1 << 16, true),
            (&bf16, 4, 1 << 18, 1 << 16, false),
            (&bf16, 8, 1 << 20, 1 << 18, true),
            (&fp8, 1, 1 << 18, 1 << 16, true),
        ] {
            let p = RowsPlan::build_replay_ctx(spec, t, ctx).unwrap();
            let [model, scratch, id_lines, storage] = step_spans(&p, ROUTE_ARENA).unwrap();
            let bound = Bound { p: &p, b: p.bind(model, scratch).unwrap(), odd, id_lines, prefill_commit: false };
            let [whole, part] = [Reach::whole(&p), Reach { until, in_place: false, behind: false }].map(|reach| bound.lower_paired(storage, reach).unwrap());
            let shape = |s: &Sequence| s.labels.iter().filter(|l| !l.contains("qsa_dot")).cloned().collect::<Vec<_>>();
            assert_eq!(shape(&whole), shape(&part), "T{t}");
            let blocks = until / 4;
            let scored = |s: &Sequence, layer: &str| -> Vec<(u64, u64)> {
                let products = s.labels.iter().zip(&s.ops).filter(|(l, _)| l.starts_with(&format!("{layer}_qsa_dot")));
                products.map(|(_, op)| if let Work::Matrix(Operation::Fp32(g)) = op { g.matrix_spans()[2] } else { panic!("no product") }).collect()
            };
            let mut rest = part.labels.iter().zip(&part.ops).filter(|(l, _)| !l.contains("qsa_dot"));
            let mut sums = 0;
            for (label, a) in whole.labels.iter().zip(&whole.ops).filter(|(l, _)| !l.contains("qsa_dot")) {
                match (a, rest.next().unwrap().1) {
                    (Work::Kernel(a, x, v), Work::Kernel(b, y, w)) if label.ends_with("_qsa_score") => {
                        assert_eq!((a.file, v, &x[1..]), (b.file, w, &y[1..]), "{label}");
                        assert_eq!((y[0].buffer.address(), y[0].buffer.bytes()), (x[0].buffer.address(), blocks * 4 * t * 4), "{label}");
                        assert_eq!(y[0].size[..3], [4096, 4 * t as u32, (blocks / 4096) as u32], "{label}");
                        let mut at = y[0].buffer.address();
                        for (from, bytes) in scored(&part, &label[..label.len() - "_qsa_score".len()]) {
                            assert_eq!(from, at, "{label}");
                            at += bytes;
                        }
                        assert_eq!(at, y[0].buffer.address() + y[0].buffer.bytes(), "{label}");
                        sums += 1;
                    }
                    (Work::Matrix(Operation::Gemm(a)), Work::Matrix(Operation::Gemm(b))) => assert_eq!(a, b, "{label}"),
                    (Work::Matrix(Operation::Fp32(a)), Work::Matrix(Operation::Fp32(b))) => assert_eq!(a, b, "{label}"),
                    (Work::Matrix(_), Work::Matrix(_)) | (Work::Routed(..), Work::Routed(..)) => {}
                    (Work::Kernel(a, x, v), Work::Kernel(b, y, w)) => {
                        same_but_for_the_route_place(label, (a, x, v), (b, y, w));
                    }
                    _ => panic!("{label} changed its kind"),
                }
            }
            assert!(rest.next().is_none());
            assert_eq!(sums, LAYERS / 4, "T{t}");
            assert!(reach_route_bytes(&p, Reach { until, in_place: false, behind: false }).unwrap() <= route_bytes(&p).unwrap());
        }
    }
    /// The planes hold the scores of the row-by-row product: each tile covers whole tiles of it, on the
    /// same queries and keys, and lies at its place in a dense plane.
    #[test]
    fn index_planes_have_the_tiles_of_the_whole_product() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        for (t, ctx) in [(32, 32_768), (64, 262_144), (512, 262_144), (512, 1_048_576)] {
            let p = if t > 64 { RowsPlan::build_wide_prompt_ctx(&spec, t, ctx) } else { RowsPlan::build_replay_ctx(&spec, t, ctx) }.unwrap();
            let until = ctx;
            assert!(p.score_planes(ctx).is_some(), "T{t} {ctx}");
            let [model, scratch, ..] = step_spans(&p, ROUTE_ARENA).unwrap();
            let b = p.bind(model, scratch).unwrap();
            let op = &p.attention["L3_qsa_dot"];
            let spans = [0, 1, 2].map(|i| b.tensor(&op.operands[i], false).unwrap());
            let whole = op.bind_front(spans, until / 4, false).unwrap();
            let parts = op.bind_front(spans, until / 4, true).unwrap();
            let planes = until / 16_384;
            let tall = (4 * t).div_ceil(INDEX_ROWS.into());
            assert_eq!(whole.iter().map(|g| u64::from(g.tile_count())).sum::<u64>(), 4 * t / 64 * planes, "T{t}");
            assert_eq!(parts.len() as u64, tall * planes, "T{t}");
            for (n, part) in parts.iter().enumerate() {
                let (column, row) = (n as u64 / tall, n as u64 % tall * u64::from(INDEX_ROWS));
                let rows = u64::from(INDEX_ROWS).min(4 * t - row);
                assert_eq!((part.tile_count(), part.dimensions()), (1, [rows as u32, 128, 4096]));
                let [a, k, c] = part.matrix_spans();
                assert_eq!(a, (spans[0].address() + row * 256, rows * 256));
                assert_eq!(k, (spans[1].address() + column * 4096 * 256, 4096 * 256));
                assert_eq!(c, (spans[2].address() + (column * 4 * t + row) * 16_384, rows * 16_384));
            }
        }
    }
    #[test]
    fn long_replay_stripes_whole_rows_and_drains_between_sections() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        // Below the completion window a replay step keeps one product and no drains.
        let fits = RowsPlan::build_replay_ctx(&spec, 64, 507_904).unwrap();
        assert!(!fits.striped_indexer && fits.drained_sections().is_none());
        for (rows, ctx) in [(64, 512_000), (32, 1_036_288), (64, 1_048_576)] {
            let p = RowsPlan::build_replay_ctx(&spec, rows, ctx).unwrap();
            assert!(p.striped_indexer && !p.batched && !p.prompt_only);
            assert_eq!(p.drained_sections(), Some(super::super::planner::DRAINED_SECTIONS));
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, 93 << 30).unwrap();
            let model = arena.persistent(p.layout.bytes(), CACHE_LINE).unwrap();
            let scratch = arena.persistent(p.scratch_bytes, CACHE_LINE).unwrap();
            let id_lines = arena.persistent(line_bytes(rows), CACHE_LINE).unwrap();
            let storage = arena.persistent(ROUTES, CACHE_LINE).unwrap();
            for odd in [false, true] {
                let b = p.bind(model, scratch).unwrap();
                let index = "L3_qsa_dot";
                let [a, k, c] = &p.attention[index].operands;
                let [a, k, c] = [a, k, c].map(|name| b.tensor(name, false).unwrap());
                let products = b.attention(index).unwrap();
                assert!(products.len() > 1);
                let bound = Bound { p: &p, b, odd, id_lines, prefill_commit: false };
                let mut seq = bound.lower(storage).unwrap();
                let sections = seq.sections(&p).unwrap();
                assert_eq!(sections.len(), super::super::planner::DRAINED_SECTIONS);
                for part in sections {
                    assert!(part.ops.iter().all(|op| !matches!(op,
                        Work::Matrix(Operation::Fp32(g)) if g.tile_count() + 1 >= 128)));
                }
                let i = seq.labels.iter().position(|x| x.starts_with("L0_")).unwrap();
                seq.labels[i] = "L39_out_of_section".into();
                assert!(seq.sections(&p).is_err());
                if let Some(planes) = p.score_planes(ctx) {
                    // a context of whole planes has a product a plane
                    assert_eq!(products.len() as u32, planes);
                    assert!(products.iter().all(|g| (g.tile_count(), g.dimensions()) == (1, [4 * rows as u32, 128, 4096])));
                    continue;
                }
                // Each row panel reads all keys, fits one completion window and
                // writes the next disjoint range of A and C.
                let mut at = [a.address(), c.address()];
                let mut tiles = 0;
                for g in &products {
                    let [m, kk, n] = g.dimensions().map(u64::from);
                    assert_eq!((kk, n), (128, ctx / 4));
                    assert!(m.is_multiple_of(64) && g.tile_count() + 1 < 128);
                    assert_eq!(
                        g.matrix_spans(),
                        [(at[0], m * kk * 2), (k.address(), k.bytes()), (at[1], m * n * 4)]
                    );
                    at = [at[0] + m * kk * 2, at[1] + m * n * 4];
                    tiles += u64::from(g.tile_count());
                }
                assert_eq!(at, [a.address() + a.bytes(), c.address() + c.bytes()]);
                assert_eq!(tiles, (4 * rows / 64) * ctx.div_ceil(16_384));
            }
        }
    }

    #[test]
    #[ignore = "authenticates the release objects in GAUDIUM_KERNELS"]
    fn authenticate_striped_replay() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        let dir = std::env::var("GAUDIUM_KERNELS").unwrap();
        for rows in [32, 64] {
            let p = RowsPlan::build_replay_ctx(&spec, rows, 1_048_576).unwrap();
            proof(&p, std::path::Path::new(&dir), false).unwrap();
        }
    }

    #[test]
    fn long_prompt_and_one_row_decode_share_all_persistent_views() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        // Exercise a partial final score box and a grouped multi-section pass.
        let ctx = 33 * 4096;
        let reference = RowsPlan::build_replay_ctx(&spec, 1, ctx).unwrap();
        let banks = packed::catalog(&reference).unwrap();
        let p = RowsPlan::build_replay_ctx(&spec, 64, ctx).unwrap();
        assert_eq!(p.layout, reference.layout);
        assert_eq!(packed::catalog(&p).unwrap(), banks);
        assert!(p.scratch_bytes < 8 << 30);
        for plan in [&reference, &p] {
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, 93 << 30).unwrap();
            let model = arena.persistent(plan.layout.bytes(), CACHE_LINE).unwrap();
            let scratch = arena.persistent(plan.scratch_bytes, CACHE_LINE).unwrap();
            let id_lines = arena.persistent(line_bytes(plan.rows), CACHE_LINE).unwrap();
            let storage = arena.persistent(ROUTES, CACHE_LINE).unwrap();
            for odd in [false, true] {
                let bound = Bound {
                    p: plan,
                    b: plan.bind(model, scratch).unwrap(),
                    odd,
                    prefill_commit: false,
                    id_lines,
                };
                let sequence = bound.lower(storage).unwrap();
                let mut scores = 0;
                for work in &sequence.ops {
                    let Work::Kernel(k, args, _) = work else {
                        continue;
                    };
                    if is_score(k.file) {
                        scores += 1;
                        let grid = k.space.grid;
                        assert_eq!([grid[0] as u64 * 4096, grid[1] as u64], [ctx, plan.rows]);
                        let planes = plan.score_planes(ctx);
                        assert_eq!(k.file == replay::SCORE_PLANES, planes.is_some());
                        assert_eq!(u64::from(args[0].size[0]) * u64::from(planes.unwrap_or(1)), ctx / 4);
                        assert_eq!(args[0].size[1] as u64, plan.rows * 4);
                    }
                }
                assert_eq!(scores, 10);
            }
        }
    }

    #[test]
    fn batched_sparse_attention_binds_every_chunk_on_both_parities() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        for ctx in [12288, 33 * 4096, 65 * 4096] {
            let p = RowsPlan::build_batched_ctx(&spec, 2, ctx).unwrap();
            let bytes = p.layout.bytes() + p.scratch_bytes + line_bytes(2) + ROUTES + (1 << 20);
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, bytes).unwrap();
            let model = arena.persistent(p.layout.bytes(), CACHE_LINE).unwrap();
            let scratch = arena.persistent(p.scratch_bytes, CACHE_LINE).unwrap();
            let id_lines = arena.persistent(line_bytes(2), CACHE_LINE).unwrap();
            let storage = arena.persistent(ROUTES, CACHE_LINE).unwrap();
            for odd in [false, true] {
                let bound = Bound {
                    p: &p,
                    b: p.bind(model, scratch).unwrap(),
                    odd,
                    prefill_commit: false,
                    id_lines,
                };
                let sequence = bound.lower(storage).unwrap();
                let mut count = 0;
                for work in &sequence.ops {
                    let Work::Kernel(k, args, scalars) = work else {
                        continue;
                    };
                    if is_score(k.file) {
                        count += 1;
                        assert_eq!(u64::from(k.space.grid[0]) * 4096, ctx);
                    }
                    if matches!(
                        k.file,
                        "attn_prepo_g2q8_gaudi2.o"
                            | "qsa_prepo_gaudi2.o"
                            | "qsa_score_gaudi2.o"
                            | replay::SCORE_PLANES
                            | "qsa_selectb_gaudi2.o"
                            | "qsa_gather_gaudi2.o"
                            | "qsa_gatherp_gaudi2.o"
                    ) {
                        let check = k.spec.validate;
                        check(args, scalars, &k.space).unwrap();
                        for idx in 0..args.len() {
                            let mut bad = args.clone();
                            bad[idx].size[0] += 1;
                            assert!(check(&bad, scalars, &k.space).is_err(), "{} {idx}", k.file);
                        }
                    }
                }
                assert_eq!(count, 20);
            }
        }
    }

    #[test]
    fn prompt_attention_reduces_all_rows_once() {
        for t in [32, 64] {
            let spec = crate::engine::qwen4::tests::spec_35b();
            let p = RowsPlan::build(&spec, t).unwrap();
            let arena = Arena::hbm(0x1001_6000_0000_0000, 100 << 30)
                .unwrap()
                .backing();
            let model = arena.subspan(0, p.layout.bytes()).unwrap();
            let scratch = arena.subspan(80 << 30, p.scratch_bytes).unwrap();
            let id_lines = arena.subspan(98 << 30, line_bytes(t)).unwrap();
            let storage = arena.subspan(99 << 30, ROUTES).unwrap();
            for odd in [false, true] {
                let bound = Bound {
                    p: &p,
                    b: p.bind(model, scratch).unwrap(),
                    odd,
                    id_lines,
                    prefill_commit: false,
                };
                let sequence = bound.lower(storage).unwrap();
                let sections = sequence.sections(&p).unwrap();
                assert_eq!(sections.len(), if t == 64 { 2 } else { 1 });
                assert_eq!(
                    sections.iter().map(|s| s.ops.len()).sum::<usize>(),
                    sequence.ops.len()
                );
                assert_eq!(
                    sections
                        .iter()
                        .map(|s| s.ops.iter().map(Work::wds).sum::<u32>())
                        .sum::<u32>(),
                    sequence.ops.iter().map(Work::wds).sum::<u32>()
                );
                for s in sections {
                    let deps = s.controls();
                    assert!(s.ops.len() <= 4096);
                    assert!(deps.iter().all(|v| v.len() <= 64));
                    for (i, g) in s.ops.iter().enumerate() {
                        if !matches!(g, Work::Matrix(Operation::Fp32(_))) {
                            continue;
                        }
                        if i >= 32
                            && s.ops[i - 32..i]
                                .iter()
                                .all(|x| matches!(x, Work::Matrix(Operation::Fp32(_))))
                            && t == 64
                        {
                            assert!(deps[i].contains(&(i - 32)));
                        }
                    }
                }
                let mut products = 0;
                for d in p.dense.iter().filter(|d| d.node.ends_with("_attn_gemm")) {
                    let [a, b, c] = &d.operands;
                    let a = bound.t(a).unwrap();
                    let b = bound.b.bank(b).unwrap();
                    let c = bound.t(c).unwrap();
                    let parts = t / 16;
                    for j in 0..parts {
                        let name = format!("{}_{j}", d.node);
                        let i = sequence
                            .labels
                            .iter()
                            .position(|label| *label == name)
                            .unwrap();
                        let Work::Matrix(Operation::Reduction(g)) = &sequence.ops[i] else {
                            panic!("unpaired {name}")
                        };
                        assert_eq!(g.dimensions(), [16, 4096, 2048]);
                        let half =
                            |s: Span| (s.address() + j * s.bytes() / parts, s.bytes() / parts);
                        assert_eq!(
                            g.matrix_spans(),
                            [half(a), (b.address(), b.bytes()), half(c)]
                        );
                        products += 1;
                    }
                }
                assert_eq!(products, t as usize / 16 * LAYERS);
                if t == 64 {
                    let d = p.dense.iter().find(|d| d.shape.n == 248320).unwrap();
                    let [a, b, c] = &d.operands;
                    let b = bound.b.bank(b).unwrap();
                    for part in 0..2 {
                        let name = format!("{}_{part}", d.node);
                        let i = sequence.labels.iter().position(|x| *x == name).unwrap();
                        let Work::Matrix(Operation::Gemm(g)) = sequence.ops[i] else {
                            panic!("missing output projection")
                        };
                        let half = |s: Span| (s.address() + part * s.bytes() / 2, s.bytes() / 2);
                        assert_eq!(g.dimensions(), [32, 2048, 248320]);
                        assert_eq!(g.tile_count(), 61);
                        assert_eq!(
                            g.matrix_spans(),
                            [
                                half(bound.t(a).unwrap()),
                                (b.address(), b.bytes()),
                                half(bound.t(c).unwrap())
                            ]
                        );
                    }
                }
            }
        }
    }
    // Every width of a long context lowers at both parities with the model
    // regions and weight banks of the one-row plan of that context.
    #[test]
    fn long_contexts_score_every_chunk_in_single_descriptor_lists() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        assert_eq!(panel("L3_qsa_dot_1"), Some("L3_qsa_dot"));
        assert_eq!(panel("L3_qsa_dot"), None);
        assert_eq!(panel("L3_qk_1"), None);
        for (chunks, widths) in [
            (2u32, &[64u64][..]),
            // A short last score box, and two sections at 64 rows.
            (33, &[1, 2, 4, 8, 32, 64][..]),
            // The most one-tile index products a step of 32 or 64 rows takes.
            (64, &[32, 64][..]),
            (128, &[32, 64][..]),
            (256, &[1, 8, 32, 64][..]),
        ] {
            let ctx = u64::from(chunks) * 4096;
            let one = RowsPlan::build_ctx(&spec, 1, ctx).unwrap();
            let banks = packed::catalog(&one).unwrap();
            for &t in widths {
                let p = RowsPlan::build_ctx(&spec, t, ctx).unwrap();
                assert_eq!(p.layout, one.layout);
                assert_eq!(packed::catalog(&p).unwrap(), banks);
                let [model, scratch, id_lines, storage] = storage(&p).unwrap();
                let lists = (4 * t as u32).div_ceil(64) * (1024 * chunks).div_ceil(4096);
                let mut schedule = None;
                for odd in [false, true] {
                    let bound = Bound {
                        prefill_commit: false,
                        p: &p,
                        b: p.bind(model, scratch).unwrap(),
                        odd,
                        id_lines,
                    };
                    // Both rotary tables are uploaded whole from the plan's context.
                    for name in ["rope_c", "rope_s"] {
                        assert_eq!(bound.b.bank(name).unwrap().bytes(), 128 * ctx * 4);
                    }
                    let sequence = bound.lower(storage).unwrap();
                    let mut kernels = BTreeMap::new();
                    let mut indexer = BTreeMap::new();
                    for (label, op) in sequence.labels.iter().zip(&sequence.ops) {
                        match op {
                            Work::Kernel(k, args, scalars) => {
                                *kernels.entry(if is_score(k.file) { "qsa_score_gaudi2.o" } else { k.file }).or_insert(0) += 1;
                                let size = |i: usize| args[i].size[..3].to_vec();
                                let r = t as u32;
                                match k.file {
                                    "attn_prepo_g2q8_gaudi2.o" => {
                                        // One compact query block against every cache chunk.
                                        assert_eq!(scalars, &[r, 0, 1, 4096]);
                                        assert_eq!(size(8), [256, 8 * r, 2]);
                                        assert_eq!(size(9), [256, 4096, 2 * chunks]);
                                        assert_eq!(size(10), [256, 4096, 2 * chunks]);
                                    }
                                    "qsa_score_gaudi2.o" | replay::SCORE_PLANES => {
                                        assert_eq!(k.space, replay::score_space(chunks, r));
                                        assert_eq!(k.space.grid, [chunks, r, 1, 1, 1]);
                                        // (planes where the context fills whole ones)
                                        let planes = p.score_planes(ctx).unwrap_or(1);
                                        assert!(planes == 1 || chunks == 4 * planes);
                                        assert_eq!(size(0), [1024 * chunks / planes, 4 * r, planes]);
                                        assert_eq!(k.file == replay::SCORE_PLANES, planes > 1);
                                    }
                                    "qsa_selectb_gaudi2.o" => {
                                        assert_eq!(args.len(), 5);
                                        assert_eq!(size(0), [1024 * chunks, r, 1]);
                                        assert_eq!(size(4), [64, chunks.div_ceil(2), r]);
                                    }
                                    "qsa_gather_gaudi2.o" => {
                                        assert_eq!(size(1), [256, 4096, 2 * chunks]);
                                        assert_eq!(size(3), [64, chunks.div_ceil(2), r]);
                                    }
                                    _ => {}
                                }
                            }
                            Work::Matrix(Operation::Fp32(m)) => {
                                assert!(m.tile_count() <= 64, "{label}");
                                if label.contains("_qsa_dot") {
                                    let layer = split_layer(label).unwrap().0;
                                    *indexer.entry(layer).or_insert(0) += m.tile_count();
                                }
                            }
                            _ => {}
                        }
                    }
                    for file in [
                        "attn_prepo_g2q8_gaudi2.o",
                        "qsa_prepo_gaudi2.o",
                        "qsa_score_gaudi2.o",
                        "qsa_selectb_gaudi2.o",
                        "qsa_gather_gaudi2.o",
                    ] {
                        assert_eq!(kernels.get(file), Some(&10), "{file}");
                    }
                    // The one-output selection object never runs.
                    assert!(!kernels.contains_key("qsa_select_gaudi2.o"));
                    assert_eq!(indexer.len(), 10);
                    let sections = sequence.sections(&p).unwrap();
                    assert_eq!(sections.len(), if t == 64 { 2 } else { 1 });
                    let mut chained = 0;
                    let chains = if p.score_planes(ctx).is_some() { INDEX_CHAINS } else { 1 };
                    for s in &sections {
                        let deps = s.controls();
                        assert!(s.ops.len() <= 4096);
                        assert!(deps.iter().all(|v| v.len() <= 64));
                        for i in 0..s.labels.len() {
                            let Some(product) = panel(&s.labels[i]) else {
                                continue;
                            };
                            // Each later panel waits for the one before it in its chain.
                            let index: usize = s.labels[i][product.len() + 1..].parse().unwrap();
                            if index < chains {
                                assert!(deps[i].is_empty());
                                let before = i.checked_sub(index + 1).and_then(|j| panel(&s.labels[j]));
                                assert_ne!(before, Some(product));
                            } else {
                                assert_eq!(panel(&s.labels[i - chains]), Some(product));
                                assert_eq!(deps[i], [i - chains]);
                                chained += 1;
                            }
                        }
                    }
                    let (products, tiles) = match p.score_planes(ctx) {
                        Some(planes) => [(4 * t as u32).div_ceil(INDEX_ROWS) * planes; 2],
                        None => [lists.div_ceil(64), lists],
                    }
                    .into();
                    assert!(indexer.values().all(|&n| n == tiles));
                    assert_eq!(chained, 10 * products.saturating_sub(chains as u32));
                    let shape = (sequence.stock, sequence.published.clone(), edges(&sequence.ops));
                    assert!(u64::from(sequence.stock) * 4 <= ROUTES);
                    if let Some(previous) = schedule.replace(shape.clone()) {
                        assert_eq!(previous, shape);
                    }
                }
                eprintln!(
                    "context {ctx} T{t}: indexer tiles {lists} per layer, stock words {}",
                    schedule.unwrap().0
                );
            }
        }
    }
    #[test]
    fn prefill_commit_lowering_swaps_only_t32_and_t64_gdn_and_preserves_schedule() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        let arena = Arena::hbm(0x1001_6000_0000_0000, 200 << 30)
            .unwrap()
            .backing();
        let widths = [1u64, 2, 4, 8, 32, 64];
        let plans = widths.map(|t| RowsPlan::build(&spec, t)).into_iter().chain(
            [4096, 8192, 262_144, 1 << 20].into_iter().flat_map(|ctx| widths.map(|t| RowsPlan::build_replay_ctx(&spec, t, ctx))),
        );
        for p in plans {
            let p = p.unwrap();
            let t = p.rows;
            let model = arena.subspan(0, p.layout.bytes()).unwrap();
            let scratch = arena.subspan(160 << 30, p.scratch_bytes).unwrap();
            let id_lines = arena.subspan(198 << 30, line_bytes(t)).unwrap();
            let storage = arena.subspan(199 << 30, ROUTES).unwrap();
            for odd in [false, true] {
                let classic = Bound {
                    p: &p,
                    b: p.bind(model, scratch).unwrap(),
                    odd,
                    id_lines,
                    prefill_commit: false,
                }
                .lower(storage)
                .unwrap();
                let fast = Bound {
                    p: &p,
                    b: p.bind(model, scratch).unwrap(),
                    odd,
                    id_lines,
                    prefill_commit: true,
                }
                .lower(storage)
                .unwrap();
                assert_eq!(classic.labels, fast.labels);
                assert_eq!(classic.published, fast.published);
                assert_eq!(classic.stock, fast.stock);
                assert_eq!(edges(&classic.ops), edges(&fast.ops));
                let classic_secs = classic.sections(&p).unwrap();
                let fast_secs = fast.sections(&p).unwrap();
                assert_eq!(classic_secs.len(), fast_secs.len());
                for (cs, fs) in classic_secs.iter().zip(&fast_secs) {
                    assert_eq!(cs.layers, fs.layers);
                    assert_eq!(cs.controls(), fs.controls());
                }
                let count_file = |seq: &Sequence, file: &str| {
                    seq.ops
                        .iter()
                        .filter(|w| matches!(w, Work::Kernel(pr, _, _) if pr.file == file))
                        .count()
                };
                // One recurrence, whether its tile settles the lane or not.
                let file = match t { 1 => "gdn_one_k16r2s_gaudi2.o", 2..=16 => replay::GDN_STEP_FILE, _ => replay::GDN_TILE_FILE };
                for seq in [&classic, &fast] {
                    assert_eq!(count_file(seq, file), 30);
                }
                assert!(!classic.commits);
                assert_eq!(fast.commits, matches!(t, 32 | 64), "T{t} at {}", p.max_ctx);
                // A truncated object must fail authentication before opening the card.
                let gdn_prog = fast
                    .ops
                    .iter()
                    .find_map(|w| match w {
                        Work::Kernel(pr, _, _) if pr.file == file => Some(*pr),
                        _ => None,
                    })
                    .unwrap();
                let lib = Library(BTreeMap::from([(file, Image(gdn_prog, vec![0u8; 64]))]));
                assert!(lib.authenticate(rows::Rows::new(t.min(8) as u32).unwrap()).is_err());
            }
        }
    }

    #[test]
    #[ignore = "authenticates the release objects in GAUDIUM_KERNELS"]
    fn all_widths_and_both_parities_bind() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        let mut results = vec![];
        let r = std::env::var("GAUDIUM_KERNELS").unwrap();
        let one = RowsPlan::build(&spec, 1).unwrap();
        for t in [1, 2, 4, 8, 32, 64] {
            let p = RowsPlan::build(&spec, t).unwrap();
            assert_eq!(p.layout, one.layout);
            if matches!(t, 32 | 64) {
                proof(&p, Path::new(&r), true).unwrap();
            }
            let res = proof(&p, Path::new(&r), false);
            if let Err(e) = res {
                eprintln!("ERROR T{t}: {e}");
                results.push(t);
            }
        }
        // The longest context at the widths its memory admits, and a
        // prompt-wide step over a context with a short last score box.
        let narrow = [1, 2, 4, 8].map(|t| {
            RowsPlan::build_ctx_capped(&spec, t, crate::engine::qwen4::direct::planner::MAX_CTX, 8)
        });
        for p in narrow.into_iter().chain([RowsPlan::build_ctx(&spec, 64, 33 * 4096)]) {
            let p = p.unwrap();
            if let Err(e) = proof(&p, Path::new(&r), false) {
                eprintln!("ERROR T{} at {}: {e}", p.rows, p.max_ctx);
                results.push(p.rows);
            }
        }
        assert!(results.is_empty(), "{results:?}");
    }

    /// The geometry of a wide tile follows from its rows: every listed width plans on the layout
    /// of the one-row step and lowers completely, with the lists its own rows need.
    #[test]
    fn every_wide_width_lowers_from_its_rows_alone() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        let spec = &spec;
        std::thread::scope(|scope| for &t in super::super::wide_prompt::WIDE_ROWS {
            for ctx in [4096, 262_144, 1_048_576] {
                scope.spawn(move || {
                let one = RowsPlan::build_replay_ctx(spec, 1, ctx).unwrap();
                let p = RowsPlan::build_wide_prompt_ctx(spec, t, ctx).unwrap();
                assert_eq!(p.layout, one.layout, "T{t} at {ctx}");
                let [model, scratch, id_lines, storage] = storage(&p).unwrap();
                let lower = |odd| {
                    Bound { p: &p, b: p.bind(model, scratch).unwrap(), odd, id_lines, prefill_commit: false }
                        .lower(storage)
                        .unwrap_or_else(|e| panic!("T{t} at {ctx}: {e}"))
                };
                let (even, odd) = (lower(false), lower(true));
                assert_eq!(even.published, odd.published);
                assert_eq!(edges(&even.ops), edges(&odd.ops));
                let trains = even.ops.iter().filter(|w| matches!(w, Work::Routed(..))).count() as u64;
                assert_eq!(trains, 2 * (LAYERS as u64 - 1) * route_batches(t), "T{t}");
                assert_eq!(even.sections(&p).unwrap().len(), p.drained_sections().unwrap());
                });
            }
        });
    }

    #[test]
    #[ignore = "authenticates the release objects in GAUDIUM_KERNELS"]
    fn authenticate_every_wide_width_with_dynamic_qsa() -> Result<()> {
        let spec = crate::engine::qwen4::tests::spec_35b();
        let path = std::env::var("GAUDIUM_KERNELS")?;
        for &t in super::super::wide_prompt::WIDE_ROWS {
            for pages in [3, 65] {
                let p = RowsPlan::build_wide_prompt_ctx(&spec, t, pages * 4096)?;
                proof(&p, Path::new(&path), false).map_err(|e| format!("T{t}, {pages} pages: {e}"))?;
            }
        }
        Ok(())
    }


    // A full-tensor reader sees the same 128 producers as the first
    // normalization. Use a plain BF16 projection here so the offline check
    // needs no device-owned special-function tables.
    #[test]
    #[ignore = "authenticates the release objects in GAUDIUM_KERNELS"]
    fn wide_sdk_bounds_embedding_dependencies() -> Result<()> {
        for &rows in super::super::wide_prompt::WIDE_ROWS {
            check_embedding_dependencies(rows)?;
        }
        Ok(())
    }

    /// The SDK takes the index products and the score sums of a front program: their reader sees
    /// one run without holes.
    #[test]
    #[ignore = "authenticates the release objects in GAUDIUM_KERNELS"]
    fn the_sdk_takes_the_packed_scores_of_a_front_program() -> Result<()> {
        use g2cf_exec::{packets::dag::Dag, tpc::KERNEL_BYTES};
        let spec = crate::engine::qwen4::tests::spec_35b();
        let path = std::env::var("GAUDIUM_KERNELS")?;
        let (t, ctx) = (512, 262_144);
        let p = RowsPlan::build_wide_prompt_ctx(&spec, t, ctx)?;
        let mut a = Arena::hbm(0x1001_6000_0000_0000, 96 << 30)?;
        let model = a.persistent(p.layout.bytes(), CACHE_LINE)?;
        let scratch = a.persistent(p.scratch_bytes, CACHE_LINE)?;
        let id_lines = a.persistent(line_bytes(t), CACHE_LINE)?;
        let storage = a.persistent(ROUTE_ARENA, CACHE_LINE)?;
        let code = a.persistent(KERNEL_BYTES, KERNEL_BYTES)?;
        let buffers = [a.backing()];
        let bound = Bound { p: &p, b: p.bind(model, scratch)?, odd: false, id_lines, prefill_commit: false };
        let seq = bound.lower_reach(storage, Reach { until: front(ctx).unwrap(), in_place: false, behind: false })?;
        let at = seq.labels.iter().position(|l| l.ends_with("qsa_score")).unwrap();
        let from = seq.labels[..at].iter().position(|l| panel(l).is_some()).unwrap();
        let lib = Library::load(&seq.ops[at..=at], Path::new(&path))?;
        let kernels = lib.authenticate(rows::Rows::new(8)?)?;
        let mut nodes = vec![];
        for work in &seq.ops[from..=at] {
            let op = match work {
                Work::Matrix(op) => op.clone(),
                Work::Kernel(p, args, scalars) => {
                    Operation::Tpc(kernels[p.file].launch(&buffers, code, args, scalars, p.space, Cache::Prefetch)?)
                }
                _ => panic!("a routed product among the scores"),
            };
            nodes.push(Node { op, after: vec![] });
        }
        let products = nodes.len() - 1;
        assert_eq!(products as u64, (4 * t).div_ceil(INDEX_ROWS.into()) * 4);
        for (i, node) in nodes.iter_mut().enumerate().take(products).skip(1) {
            node.after.push(i - 1);
        }
        let ready = Dag::with_tiled_dependencies(nodes, &buffers)?;
        assert_eq!(ready.last().unwrap().after, [products - 1]);
        Ok(())
    }

    fn check_embedding_dependencies(t:u64) -> Result<()> {
        use g2cf_exec::{packets::dag::Dag, tpc::KERNEL_BYTES};
        let spec = crate::engine::qwen4::tests::spec_35b();
        let path = std::env::var("GAUDIUM_KERNELS")?;
        let plan = RowsPlan::build_wide_prompt_ctx(&spec, t, 12288)?;
        let mut a = Arena::hbm(0x1001_6000_0000_0000, 96 << 30)?;
        let model = a.persistent(plan.layout.bytes(), CACHE_LINE)?;
        let scratch = a.persistent(plan.scratch_bytes, CACHE_LINE)?;
        let lines = a.persistent(line_bytes(t), CACHE_LINE)?;
        let storage = a.persistent(route_bytes(&plan)?, CACHE_LINE)?;
        let bindings = plan.bind(model, scratch)?;
        let r0 = bindings.tensor("R0", false)?;
        let seq = Bound { p: &plan, b: bindings, odd: false, id_lines: lines, prefill_commit: false }.lower(storage)?;
        let section = seq.sections(&plan)?.remove(0);
        let lib = Library::load(&section.ops[..t as usize], Path::new(&path))?;
        let kernels = lib.authenticate(rows::Rows::new(8)?)?;
        let code = a.persistent(KERNEL_BYTES, KERNEL_BYTES)?;
        let buffers = [a.backing()];
        let mut nodes = vec![];
        for (work, after) in section.ops[..t as usize].iter().zip(section.controls()) {
            let Work::Kernel(p, args, scalars) = work else { panic!("expected embedding") };
            assert_eq!(p.file, "direct_embedp_gaudi2.o");
            let op = Operation::Tpc(kernels[p.file].launch(
                &buffers, code, args, scalars, p.space, Cache::Prefetch,
            )?);
            nodes.push(Node { op, after });
        }
        let weights = a.persistent(2 * 8192 * 128, CACHE_LINE)?;
        let out = a.persistent(2 * t * 128, CACHE_LINE)?;
        let Work::Matrix(op) = Bound::projection(r0, weights, out, t, 8192, 128)? else {
            panic!("expected a dense projection")
        };
        nodes.push(Node { op, after: vec![] });
        let mut unbounded = nodes.clone();
        for n in &mut unbounded {
            n.after.clear();
        }
        assert!(matches!(
            Dag::with_tiled_dependencies(unbounded, &buffers),
            Err(g2cf_exec::packets::PacketError::Length)
        ));
        let ready = Dag::with_tiled_dependencies(nodes, &buffers)?;
        assert_eq!(ready.last().unwrap().after.len(), 32);
        Ok(())
    }

    #[test]
    fn wide_t128_prompt_panel_lowers_sections_and_validates_views() {
        use g2cf_proto::mme_indirect::{
            COMPACT_MAX_RUNS, G2CF_MME_ROUTER_MAX_ENTRIES,
        };
        let spec = crate::engine::qwen4::tests::spec_35b();
        // Public decode / replay / batched contracts remain strictly unwidened.
        assert_eq!(super::super::planner::WIDTHS, [1, 2, 4, 8, 32, 64]);
        assert_eq!(super::super::planner::RING, 64);
        assert!(RowsPlan::build(&spec, 128).is_err());
        assert!(RowsPlan::build_replay_ctx(&spec, 128, 4096).is_err());
        assert!(RowsPlan::build_batched_ctx(&spec, 128, 4096).is_err());
        assert!(RowsPlan::build_wide_prompt_ctx(&spec, 64, 4096).is_err());
        assert!(RowsPlan::build_wide_prompt_ctx(&spec, 1024, 4096).is_err());
        assert!(super::replay::contract("gaudium_gdn_grid", 128).is_none());
        assert!(super::point::rows::Rows::new(128).is_err());

        for ctx in [4096u64, 8192, 32768, 131_072, 262_144] {
            let reference = RowsPlan::build_replay_ctx(&spec, 1, ctx).unwrap();
            let p = RowsPlan::build_wide_prompt_ctx(&spec, 128, ctx).unwrap();
            assert!(p.prompt_only);
            assert_eq!(p.rows, 128);
            // Shared persistent Layout byte-identical to T=1 decode (RING=64 unchanged).
            assert_eq!(p.layout, reference.layout);
            let banks = packed::catalog(&reference).unwrap();
            assert!(packed::uses_only(&p, &banks).unwrap());
            // Without the final mixer, the prediction head and the last layer's output matrices.
            let own = packed::catalog(&p).unwrap();
            let left: Vec<&str> = banks.keys().filter(|&k| !own.contains_key(k)).map(String::as_str).collect();
            assert!(left.contains(&"L39_EW3") && left.iter().all(|k| k.starts_with("L39_") || k.starts_with("F_") || *k == "W_lm"), "{left:?}");
            let mut other = banks.clone();
            other.remove("L0_W_o").or_else(|| other.remove("L0_EW3")).unwrap();
            assert!(!packed::uses_only(&p, &other).unwrap());
            let total_hbm = p.layout.bytes()
                + p.scratch_bytes
                + line_bytes(128)
                + live::reset::BYTES
                + (160 << 20);
            assert!(
                total_hbm <= (93 << 30),
                "ctx={ctx}: HBM {:.2} GiB exceeds 93 GiB",
                total_hbm as f64 / (1u64 << 30) as f64
            );

            let arena = Arena::hbm(0x1001_6000_0000_0000, 100 << 30)
                .unwrap()
                .backing();
            let model = arena.subspan(0, p.layout.bytes()).unwrap();
            let scratch = arena.subspan(80 << 30, p.scratch_bytes).unwrap();
            let id_lines = arena.subspan(98 << 30, line_bytes(128)).unwrap();
            let storage = arena.subspan(99 << 30, route_bytes(&p).unwrap()).unwrap();

            // Calling tensor("ids", ...) fails closed because T=128 uses id_lines, not 64-row Layout ids.
            let b0 = p.bind(model, scratch).unwrap();
            assert!(b0.tensor("ids", false).is_err());
            // The convolution states swap cleanly across parities at slot 0, the recurrence keeps its place.
            assert_eq!(b0.tensor("L0_gs_in", false).unwrap(), b0.tensor("L0_gs_in", true).unwrap());
            assert_eq!(b0.tensor("L0_cs_in", false).unwrap(), b0.tensor("L0_cs_out", true).unwrap());
            assert_eq!(b0.tensor("L0_cs_out", false).unwrap(), b0.tensor("L0_cs_in", true).unwrap());
            assert_eq!(b0.tensor("L1_ps_in", false).unwrap(), b0.tensor("L1_ps_out", true).unwrap());
            assert_eq!(b0.tensor("L1_ps_out", false).unwrap(), b0.tensor("L1_ps_in", true).unwrap());

            let first = Bound {
                p: &p,
                b: p.bind(model, scratch).unwrap(),
                odd: false,
                prefill_commit: false,
                id_lines,
            }
            .lower(storage)
            .unwrap();
            let second = Bound {
                p: &p,
                b: p.bind(model, scratch).unwrap(),
                odd: true,
                prefill_commit: false,
                id_lines,
            }
            .lower(storage)
            .unwrap();

            assert_eq!(first.published, second.published);
            assert_eq!(first.stock, second.stock);
            assert_eq!(edges(&first.ops), edges(&second.ops));
            let mut invalid = second;
            let i = invalid.labels.iter().position(|x| x.starts_with("L0_")).unwrap();
            invalid.labels[i] = "L39_out_of_section".into();
            assert!(invalid.sections(&p).is_err());
            invalid.labels.pop();
            assert!(invalid.sections(&p).is_err());


            let total_wds: u32 = first.ops.iter().map(Work::wds).sum();
            let routed_wds: u32 = first
                .ops
                .iter()
                .filter_map(|w| match w {
                    Work::Routed(_, n) => Some(*n),
                    _ => None,
                })
                .sum();
            assert_eq!(routed_wds, 39 * 5 * 2 * 64);
            let whole = reach_route_bytes(&p, Reach::whole(&p)).unwrap();
            assert_eq!(whole, (u64::from(total_wds) * 4).next_multiple_of(CACHE_LINE), "ctx={ctx}");
            assert!(route_bytes(&p).unwrap() >= whole, "ctx={ctx}");
            assert!(total_wds <= G2CF_MME_ROUTER_MAX_ENTRIES);

            // Check kernel inventory and every MME tile eligibility for SDK prepare_tiled_mixed_pipeline.
            let mut recurrences = 0usize;
            let mut gdn_postdp = 0usize;
            let mut groups = 0usize;
            let mut qsa_scores = 0usize;
            let mut hc_comb = 0usize;
            for work in &first.ops {
                match work {
                    Work::Matrix(Operation::Gemm(g)) => {
                        let [m, _, _] = g.dimensions();
                        assert!(m <= 64, "dense BF16 Gemm M={m} > 64 misses SDK mixed_tiles");
                        assert!(
                            g.tile_count() <= 64,
                            "dense BF16 Gemm tile_count {} > 64",
                            g.tile_count()
                        );
                    }
                    Work::Matrix(Operation::Fp32(g)) => {
                        assert!(
                            g.tile_count() <= 64,
                            "ctx={ctx}: Fp32Gemm tile_count {} > 64",
                            g.tile_count()
                        );
                    }
                    Work::Matrix(Operation::Reduction(r)) => {
                        assert_eq!(r.dimensions(), [16, 4096, 2048]);
                    }
                    Work::Routed(t, n) => {
                        assert_eq!((*n, t.rows(), t.slots()), (64, 64, 64));
                    }
                    Work::Kernel(k, args, scalars) => {
                        // Every kernel launch grid fits <= 24 TPC boxes.
                        let boxes: u32 = k
                            .space
                            .grid
                            .into_iter()
                            .zip(k.space.box_size)
                            .map(|(g, b)| g.div_ceil(b))
                            .product();
                        assert!((1..=24).contains(&boxes), "{} boxes={boxes}", k.file);
                        // Negative view checks on representative kernels at ctx == 32K.
                        if ctx == 32768
                            && matches!(
                                k.file,
                                "gdn_out_gaudi2.o"
                                    | "gdn_postdp_k16r2s_gaudi2.o"
                                    | group::share::PLACE
                                    | "qsa_score_gaudi2.o"
                            | replay::SCORE_PLANES
                                    | "qsa_selectb_gaudi2.o"
                                    | "qsa_gather_gaudi2.o"
                                    | "qsa_gatherp_gaudi2.o"
                                    | "hc_comb_normp_gaudi2.o"
                            )
                        {
                            (k.spec.validate)(args, scalars, &k.space).unwrap();
                            let mut bad_dim = args.clone();
                            bad_dim[0].size[0] += 1;
                            assert!((k.spec.validate)(&bad_dim, scalars, &k.space).is_err());
                            let mut bad_grid = k.space;
                            bad_grid.grid[0] += 1;
                            assert!((k.spec.validate)(args, scalars, &bad_grid).is_err());
                        }
                        match k.file {
                            "gdn_out_gaudi2.o" => recurrences += 1,
                            "gdn_postdp_k16r2s_gaudi2.o" => {
                                assert_eq!(scalars.as_slice(), &[128, 1 << 10]);
                                gdn_postdp += 1;
                            }
                            group::share::PLACE => groups += 1,
                            "qsa_score_gaudi2.o" | replay::SCORE_PLANES => qsa_scores += 1,
                            "hc_comb_normp_gaudi2.o" => hc_comb += 1,
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
            assert_eq!((recurrences, gdn_postdp, groups, qsa_scores, hc_comb), (30, 30, 39, 9, 78));

            // Check every program against every SDK DAG / Compact limit: 10 drained sections, each with
            // three recurrences cut out.
            let sections = first.split(&p, false).unwrap();
            assert_eq!(sections.len(), 10 + 2 * 30);
            assert_eq!(sections.iter().map(|s| s.ops.len()).sum::<usize>(), first.ops.len());
            let mut total_table_pages = 0usize;
            let mut max_sec_nodes = 0usize;
            let mut max_sec_runs = 0usize;
            let mut max_sec_wds = 0u32;
            for (si, s) in sections.iter().enumerate() {
                assert!(s.ops.len() <= 4096, "ctx={ctx} sec={si} nodes={}", s.ops.len());
                max_sec_nodes = max_sec_nodes.max(s.ops.len());
                let deps = s.controls();
                assert!(deps.iter().all(|d| d.len() <= 64), "ctx={ctx} sec={si} fan-in > 64");
                // Verify 256-plane QK/PV Fp32 chains enforce the 32-stride wave chaining.
                for (i, g) in s.ops.iter().enumerate() {
                    if !matches!(g, Work::Matrix(Operation::Fp32(_))) {
                        continue;
                    }
                    // (index products run one after another instead)
                    if i >= 32
                        && panel(&s.labels[i]).is_none()
                        && s.ops[i - 32..i]
                            .iter()
                            .all(|x| matches!(x, Work::Matrix(Operation::Fp32(_))))
                    {
                        assert!(deps[i].contains(&(i - 32)));
                    }
                }
                // Count exact Compact runs (contiguous stock MME runs coalesce into 1 passthrough run).
                let mut runs = 0usize;
                let mut in_passthrough = false;
                let mut sec_wds = 0u32;
                for op in s.ops {
                    match op {
                        Work::Matrix(_) => {
                            if !in_passthrough {
                                runs += 1;
                                in_passthrough = true;
                            }
                        }
                        Work::Routed(_, _) => {
                            runs += 1;
                            in_passthrough = false;
                        }
                        Work::Kernel(..) => {}
                    }
                    sec_wds += op.wds();
                }
                assert!(runs <= COMPACT_MAX_RUNS as usize, "ctx={ctx} sec={si} runs={runs}");
                assert!(sec_wds <= G2CF_MME_ROUTER_MAX_ENTRIES, "ctx={ctx} sec={si} wds={sec_wds}");
                max_sec_runs = max_sec_runs.max(runs);
                max_sec_wds = max_sec_wds.max(sec_wds);
                if s.layers > 0 {
                    total_table_pages += runs.div_ceil(64);
                }
            }
            // (cutting the recurrences out leaves one or two expert layers in a program)
            assert_eq!(total_table_pages, 30, "ctx={ctx}");
            eprintln!(
                "Q4WIDE128 ctx={ctx} model={} scratch={} gathers={} total_hbm={} ops={} max_sec_nodes={} stock_wds={} routed_wds={} total_wds={} route_bytes={} max_sec_wds={} max_sec_runs={} table_pages={}",
                p.layout.bytes(),
                p.scratch_bytes,
                p.gather_bytes,
                total_hbm,
                first.ops.len(),
                max_sec_nodes,
                first.stock,
                routed_wds,
                total_wds,
                u64::from(total_wds) * 4,
                max_sec_wds,
                max_sec_runs,
                total_table_pages,
            );

            // Corrupt program text must fail authentication before SCAL.
            let group_prog = first.ops.iter().find_map(|w| match w {
                Work::Kernel(prog, _, _) if prog.file == group::share::PLACE => Some(*prog),
                _ => None,
            }).unwrap();
            let fake = Library(BTreeMap::from([(
                group::share::PLACE,
                Image(group_prog, vec![0u8; 64]),
            )]));
            assert!(fake.authenticate(rows::Rows::new(8).unwrap()).is_err());
        }
    }

    #[test]
    fn wide_t256_prompt_panel_lowers_sections_and_validates_views() {
        use g2cf_proto::mme_indirect::{COMPACT_MAX_RUNS, G2CF_MME_ROUTER_MAX_ENTRIES};
        let spec = crate::engine::qwen4::tests::spec_35b();
        // Public decode / replay / batched contracts remain strictly unwidened.
        assert_eq!(super::super::planner::WIDTHS, [1, 2, 4, 8, 32, 64]);
        assert_eq!(super::super::planner::RING, 64);
        assert!(RowsPlan::build(&spec, 256).is_err());
        assert!(RowsPlan::build_replay_ctx(&spec, 256, 4096).is_err());
        assert!(RowsPlan::build_batched_ctx(&spec, 256, 4096).is_err());
        assert!(super::replay::contract("gaudium_gdn_grid", 256).is_none());
        assert!(super::point::rows::Rows::new(256).is_err());

        for ctx in [4096u64, 12_288, 36_864, 49_152] {
            let reference = RowsPlan::build_replay_ctx(&spec, 1, ctx).unwrap();
            let p = RowsPlan::build_wide_prompt_ctx(&spec, 256, ctx).unwrap();
            assert!(p.prompt_only);
            assert_eq!(p.rows, 256);
            assert_eq!(p.layout, reference.layout);
            let banks = packed::catalog(&reference).unwrap();
            assert!(packed::uses_only(&p, &banks).unwrap());
            // Without the final mixer, the prediction head and the last layer's output matrices.
            let own = packed::catalog(&p).unwrap();
            let left: Vec<&str> = banks.keys().filter(|&k| !own.contains_key(k)).map(String::as_str).collect();
            assert!(left.contains(&"L39_EW3") && left.iter().all(|k| k.starts_with("L39_") || k.starts_with("F_") || *k == "W_lm"), "{left:?}");
            let mut other = banks.clone();
            other.remove("L0_W_o").or_else(|| other.remove("L0_EW3")).unwrap();
            assert!(!packed::uses_only(&p, &other).unwrap());
            let total_hbm = p.layout.bytes()
                + p.scratch_bytes
                + line_bytes(256)
                + live::reset::BYTES
                + (160 << 20);
            assert!(
                total_hbm <= (93 << 30),
                "ctx={ctx}: HBM {:.2} GiB exceeds 93 GiB",
                total_hbm as f64 / (1u64 << 30) as f64
            );

            let arena = Arena::hbm(0x1001_6000_0000_0000, 100 << 30)
                .unwrap()
                .backing();
            let model = arena.subspan(0, p.layout.bytes()).unwrap();
            let scratch = arena.subspan(80 << 30, p.scratch_bytes).unwrap();
            let id_lines = arena.subspan(98 << 30, line_bytes(256)).unwrap();
            let storage = arena.subspan(99 << 30, route_bytes(&p).unwrap()).unwrap();

            let b0 = p.bind(model, scratch).unwrap();
            assert!(b0.tensor("ids", false).is_err());
            assert_eq!(b0.tensor("L0_gs_in", false).unwrap(), b0.tensor("L0_gs_in", true).unwrap());
            assert_eq!(b0.tensor("L0_cs_in", false).unwrap(), b0.tensor("L0_cs_out", true).unwrap());
            assert_eq!(b0.tensor("L0_cs_out", false).unwrap(), b0.tensor("L0_cs_in", true).unwrap());
            assert_eq!(b0.tensor("L1_ps_in", false).unwrap(), b0.tensor("L1_ps_out", true).unwrap());
            assert_eq!(b0.tensor("L1_ps_out", false).unwrap(), b0.tensor("L1_ps_in", true).unwrap());

            let first = Bound {
                p: &p,
                b: p.bind(model, scratch).unwrap(),
                odd: false,
                prefill_commit: false,
                id_lines,
            }
            .lower(storage)
            .unwrap();
            let second = Bound {
                p: &p,
                b: p.bind(model, scratch).unwrap(),
                odd: true,
                prefill_commit: false,
                id_lines,
            }
            .lower(storage)
            .unwrap();

            assert_eq!(first.published, second.published);
            assert_eq!(first.stock, second.stock);
            assert_eq!(edges(&first.ops), edges(&second.ops));
            let mut invalid = second;
            let i = invalid.labels.iter().position(|x| x.starts_with("L0_")).unwrap();
            invalid.labels[i] = "L39_out_of_section".into();
            assert!(invalid.sections(&p).is_err());
            invalid.labels.pop();
            assert!(invalid.sections(&p).is_err());

            let total_wds: u32 = first.ops.iter().map(Work::wds).sum();
            let routed_wds: u32 = first
                .ops
                .iter()
                .filter_map(|w| match w {
                    Work::Routed(_, n) => Some(*n),
                    _ => None,
                })
                .sum();
            assert_eq!(routed_wds, 39 * 5 * 2 * 64);
            let whole = reach_route_bytes(&p, Reach::whole(&p)).unwrap();
            assert_eq!(whole, (u64::from(total_wds) * 4).next_multiple_of(CACHE_LINE), "ctx={ctx}");
            assert!(route_bytes(&p).unwrap() >= whole, "ctx={ctx}");
            assert!(total_wds <= G2CF_MME_ROUTER_MAX_ENTRIES);

            let mut recurrences = 0usize;
            let mut gdn_postdp = 0usize;
            let mut groups = 0usize;
            let mut qsa_scores = 0usize;
            let mut hc_comb = 0usize;
            let mut embeds = 0usize;
            let mut lm_heads = 0usize;
            for (work, label) in first.ops.iter().zip(&first.labels) {
                match work {
                    Work::Matrix(Operation::Gemm(g)) => {
                        let [m, _, n] = g.dimensions();
                        assert!(m <= 64, "{label}: dense BF16 Gemm M={m} > 64");
                        assert!(g.tile_count() <= 64, "{label}: tile_count {} > 64", g.tile_count());
                        if n == 248_320 {
                            assert_eq!(m, 32);
                            assert_eq!(g.tile_count(), 61);
                            lm_heads += 1;
                        }
                    }
                    Work::Matrix(Operation::Fp32(g)) => {
                        assert!(g.tile_count() <= 64, "{label}: Fp32 tile_count {} > 64", g.tile_count());
                    }
                    Work::Matrix(Operation::Reduction(r)) => {
                        assert_eq!(r.dimensions(), [16, 4096, 2048]);
                    }
                    Work::Routed(t, n) => {
                        assert_eq!((*n, t.rows(), t.slots()), (64, 64, 64));
                    }
                    Work::Kernel(k, args, scalars) => {
                        let boxes: u32 = k
                            .space
                            .grid
                            .into_iter()
                            .zip(k.space.box_size)
                            .map(|(g, b)| g.div_ceil(b))
                            .product();
                        assert!((1..=24).contains(&boxes), "{} boxes={boxes}", k.file);
                        if ctx == 36_864
                            && matches!(
                                k.file,
                                "gdn_out_gaudi2.o"
                                    | "gdn_postdp_k16r2s_gaudi2.o"
                                    | group::share::PLACE
                                    | "qsa_score_gaudi2.o"
                            | replay::SCORE_PLANES
                                    | "qsa_selectb_gaudi2.o"
                                    | "qsa_gather_gaudi2.o"
                                    | "qsa_gatherp_gaudi2.o"
                                    | "hc_comb_normp_gaudi2.o"
                            )
                        {
                            (k.spec.validate)(args, scalars, &k.space).unwrap();
                            let mut bad_dim = args.clone();
                            bad_dim[0].size[0] += 1;
                            assert!((k.spec.validate)(&bad_dim, scalars, &k.space).is_err());
                            let mut bad_grid = k.space;
                            bad_grid.grid[0] += 1;
                            assert!((k.spec.validate)(args, scalars, &bad_grid).is_err());
                        }
                        match k.file {
                            "direct_embedp_gaudi2.o" => embeds += 1,
                            "gdn_out_gaudi2.o" => recurrences += 1,
                            "gdn_postdp_k16r2s_gaudi2.o" => {
                                assert_eq!(scalars.as_slice(), &[256, 1 << 10]);
                                gdn_postdp += 1;
                            }
                            group::share::PLACE => groups += 1,
                            "qsa_score_gaudi2.o" | replay::SCORE_PLANES => qsa_scores += 1,
                            "hc_comb_normp_gaudi2.o" => hc_comb += 1,
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
            assert_eq!(
                (embeds, recurrences, gdn_postdp, groups, qsa_scores, hc_comb, lm_heads),
                (256, 30, 30, 39, 9, 78, 0)
            );

            // Check every program of the 10 four-layer sections against every SDK DAG / Compact limit.
            let sections = first.split(&p, false).unwrap();
            assert_eq!(sections.len(), 10 + 2 * 30);
            assert_eq!(sections.iter().map(|s| s.ops.len()).sum::<usize>(), first.ops.len());
            let mut total_table_pages = 0usize;
            let mut max_sec_nodes = 0usize;
            let mut max_sec_runs = 0usize;
            let mut max_sec_wds = 0u32;
            for (si, s) in sections.iter().enumerate() {
                assert!(s.ops.len() <= 4096, "ctx={ctx} sec={si} nodes={}", s.ops.len());
                max_sec_nodes = max_sec_nodes.max(s.ops.len());
                let deps = s.controls();
                assert!(deps.iter().all(|d| d.len() <= 64));
                // Verify 256-row embed and 512-plane QK/PV wave-chaining at stride 32.
                if si == 0 {
                    for i in 32..256 {
                        assert!(deps[i].contains(&(i - 32)));
                    }
                }
                for (i, g) in s.ops.iter().enumerate() {
                    if !matches!(g, Work::Matrix(Operation::Fp32(_))) {
                        continue;
                    }
                    // (index products run one after another instead)
                    if i >= 32
                        && panel(&s.labels[i]).is_none()
                        && s.ops[i - 32..i]
                            .iter()
                            .all(|x| matches!(x, Work::Matrix(Operation::Fp32(_))))
                    {
                        assert!(deps[i].contains(&(i - 32)));
                    }
                }
                assert!(deps.iter().enumerate().all(|(i,pred)| {
                    pred.len() <= 64 && pred.iter().all(|&p| p < i)
                }));
                let mut runs = 0usize;
                let mut in_passthrough = false;
                let mut sec_wds = 0u32;
                for op in s.ops {
                    match op {
                        Work::Matrix(_) => {
                            if !in_passthrough {
                                runs += 1;
                                in_passthrough = true;
                            }
                        }
                        Work::Routed(_, _) => {
                            runs += 1;
                            in_passthrough = false;
                        }
                        Work::Kernel(..) => {}
                    }
                    sec_wds += op.wds();
                }
                assert!(runs <= COMPACT_MAX_RUNS as usize);
                assert!(sec_wds <= G2CF_MME_ROUTER_MAX_ENTRIES);
                max_sec_runs = max_sec_runs.max(runs);
                max_sec_wds = max_sec_wds.max(sec_wds);
                if s.layers > 0 {
                    total_table_pages += runs.div_ceil(64);
                }
            }
            assert_eq!(total_table_pages, 30);
            eprintln!(
                "Q4WIDE256 ctx={ctx} model={} scratch={} gathers={} total_hbm={} ops={} max_sec_nodes={} stock_wds={} routed_wds={} total_wds={} route_bytes={} max_sec_wds={} max_sec_runs={} table_pages={}",
                p.layout.bytes(),
                p.scratch_bytes,
                p.gather_bytes,
                total_hbm,
                first.ops.len(),
                max_sec_nodes,
                first.stock,
                routed_wds,
                total_wds,
                u64::from(total_wds) * 4,
                max_sec_wds,
                max_sec_runs,
                total_table_pages,
            );

            // Corrupt bytes of the grouping must fail authentication before SCAL.
            let group_prog = first
                .ops
                .iter()
                .find_map(|w| match w {
                    Work::Kernel(prog, _, _) if prog.file == group::share::PLACE => Some(*prog),
                    _ => None,
                })
                .unwrap();
            let fake = Library(BTreeMap::from([(
                group::share::PLACE,
                Image(group_prog, vec![0u8; 64]),
            )]));
            assert!(fake.authenticate(rows::Rows::new(8).unwrap()).is_err());
        }
    }

    #[test]
    #[ignore = "authenticates the release objects in GAUDIUM_KERNELS"]
    fn authenticate_wide_t256_with_dynamic_qsa() -> Result<()> {
        let spec = crate::engine::qwen4::tests::spec_35b();
        let path = std::env::var("GAUDIUM_KERNELS")?;
        let arena = Arena::hbm(0x1001_6000_0000_0000, 100 << 30)?
            .backing();
        for pages in [3u64, 9, 12] {
            let ctx = pages * 4096;
            let p = RowsPlan::build_wide_prompt_ctx(&spec, 256, ctx)?;
            let lib = proof(&p, Path::new(&path), false)?;
            let auth = lib.authenticate(rows::Rows::new(8)?)?;
            assert!(auth.contains_key(group::share::PLACE));
            let model = arena.subspan(0, p.layout.bytes())?;
            let scratch = arena.subspan(80 << 30, p.scratch_bytes)?;
            let id_lines = arena.subspan(98 << 30, line_bytes(256))?;
            let storage = arena.subspan(99 << 30, route_bytes(&p)?)?;
            for odd in [false, true] {
                let seq = Bound {
                    p: &p,
                    b: p.bind(model, scratch)?,
                    odd,
                    prefill_commit: false,
                    id_lines,
                }
                .lower(storage)?;
                let plan = window::pack(&seq.ops, &auth)?;
                let map = window::entries(&plan, &auth)?;
                let standalone_count = auth.len() - map.len();
                let total_windows = plan.len() + standalone_count;
                eprintln!(
                    "Q4WIDE256_AUTH ctx={ctx} odd={odd} kernels={} packed={}/{} windows={} standalone={} total_windows={} ({} pages)",
                    auth.len(),
                    map.len(),
                    auth.len(),
                    plan.len(),
                    standalone_count,
                    total_windows,
                    total_windows * 16,
                );
                assert!(
                    total_windows <= 28,
                    "T256 ctx={ctx} odd={odd} unexpected kernel windows={total_windows}"
                );
            }
        }
        // Also measure real kernel-window counts for T1 and T8 at 36,864 ctx so command-page budgets use exact counts.
        for t in [1u64, 8] {
            let p = RowsPlan::build_replay_ctx(&spec, t, 36_864)?;
            let lib = proof(&p, Path::new(&path), false)?;
            let auth = lib.authenticate(rows::Rows::new(t as u32)?)?;
            let model = arena.subspan(0, p.layout.bytes())?;
            let scratch = arena.subspan(80 << 30, p.scratch_bytes)?;
            let id_lines = arena.subspan(98 << 30, line_bytes(t))?;
            let storage = arena.subspan(99 << 30, route_bytes(&p)?)?;
            let seq = Bound {
                p: &p,
                b: p.bind(model, scratch)?,
                odd: false,
                prefill_commit: false,
                id_lines,
            }
            .lower(storage)?;
            let plan = window::pack(&seq.ops, &auth)?;
            let map = window::entries(&plan, &auth)?;
            let standalone_count = auth.len() - map.len();
            let total_windows = plan.len() + standalone_count;
            eprintln!(
                "Q4WIDE256_AUTH_TAIL T={t} kernels={} packed={}/{} windows={} standalone={} total_windows={} ({} pages)",
                auth.len(),
                map.len(),
                auth.len(),
                plan.len(),
                standalone_count,
                total_windows,
                total_windows * 16,
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "authenticates the release objects in GAUDIUM_KERNELS"]
    fn wide_t256_sdk_bounds_embedding_and_attention_dependencies() -> Result<()> {
        use g2cf_exec::{packets::dag::Dag, tpc::KERNEL_BYTES};
        let spec = crate::engine::qwen4::tests::spec_35b();
        let path = std::env::var("GAUDIUM_KERNELS")?;
        let plan = RowsPlan::build_wide_prompt_ctx(&spec, 256, 36_864)?;
        let mut a = Arena::hbm(0x1001_6000_0000_0000, 96 << 30)?;
        let model = a.persistent(plan.layout.bytes(), CACHE_LINE)?;
        let scratch = a.persistent(plan.scratch_bytes, CACHE_LINE)?;
        let lines = a.persistent(line_bytes(256), CACHE_LINE)?;
        let storage = a.persistent(route_bytes(&plan)?, CACHE_LINE)?;
        let bindings = plan.bind(model, scratch)?;
        let r0 = bindings.tensor("R0", false)?;
        let seq = Bound {
            p: &plan,
            b: bindings,
            odd: false,
            prefill_commit: false,
            id_lines: lines,
        }
        .lower(storage)
        .map_err(|e| format!("lower: {e}"))?;
        let section = seq.sections(&plan)?.remove(0);
        let controls = section.controls();
        let lib = Library::load(section.ops, Path::new(&path))?;
        let kernels = lib.authenticate(rows::Rows::new(8)?)?;
        let code = a.persistent(KERNEL_BYTES, KERNEL_BYTES)?;
        let buffers = [a.backing()];

        // 1. All 256 direct_embed launches -> full-R0 reader (unbounded fails > 64; chained = 32).
        {
            let mut nodes = Vec::with_capacity(257);
            for (work, after) in section.ops[..256].iter().zip(controls[..256].iter().cloned()) {
                let Work::Kernel(p, args, scalars) = work else {
                    panic!("expected embedding");
                };
                assert_eq!(p.file, "direct_embedp_gaudi2.o");
                let op = Operation::Tpc(
                    kernels[p.file]
                        .launch(&buffers, code, args, scalars, p.space, Cache::Prefetch)
                        .map_err(|e| format!("embed launch: {e}"))?,
                );
                nodes.push(Node { op, after });
            }
            let weights = a.persistent(2 * 8192 * 64, CACHE_LINE)?;
            let out = a.persistent(2 * 256 * 64, CACHE_LINE)?;
            let Work::Matrix(op) = Bound::projection(r0, weights, out, 256, 8192, 64)? else {
                panic!("expected dense projection");
            };
            nodes.push(Node { op, after: vec![] });
            let mut unbounded = nodes.clone();
            for n in &mut unbounded {
                n.after.clear();
            }
            assert!(matches!(
                Dag::with_tiled_dependencies(unbounded, &buffers),
                Err(g2cf_exec::packets::PacketError::Length)
            ));
            let ready = Dag::with_tiled_dependencies(nodes, &buffers)
                .map_err(|e| format!("embed dag: {e}"))?;
            assert_eq!(ready.last().unwrap().after.len(), 32);
        }

        // 2. All 512 QK and 256 PV Fp32Gemm planes (one PV product a row serves both K/V heads) -> a reader of all they write (unbounded fails > 64; chained = 32).
        for (prefix, planes) in [("L3_qk_", 512), ("L3_pv_", 256)] {
            let indices: Vec<usize> = section
                .labels
                .iter()
                .enumerate()
                .filter_map(|(i, l)| l.starts_with(prefix).then_some(i))
                .collect();
            assert_eq!(indices.len(), planes, "{prefix}");
            let base = indices[0];
            let mut nodes = Vec::with_capacity(planes + 1);
            for &idx in &indices {
                let Work::Matrix(op) = &section.ops[idx] else {
                    panic!("expected Fp32Gemm at {prefix}");
                };
                let after: Vec<usize> = controls[idx]
                    .iter()
                    .filter_map(|&d| d.checked_sub(base))
                    .collect();
                nodes.push(Node { op: op.clone(), after });
            }
            // (the products of a step that takes groups write behind the step's own tensors)
            let sums: Vec<_> = indices.iter().flat_map(|&i| section.ops[i].operands()[1].clone()).collect();
            let (from, to) = (sums.iter().map(|s| s.start).min().unwrap(), sums.iter().map(|s| s.end).max().unwrap());
            assert_eq!(to - from, sums.iter().map(|s| s.end - s.start).sum::<u64>(), "{prefix}");
            let span = buffers[0].subspan(from - buffers[0].address(), to - from)?;
            let out = a.persistent(span.bytes(), CACHE_LINE)?;
            let op = Operation::Edma(g2cf_exec::packets::dag::EdmaTransfer::linear(
                span,
                out,
                u32::try_from(span.bytes())?,
                g2cf_exec::tpc::Element::F32,
            )?);
            nodes.push(Node { op, after: vec![] });
            let mut unbounded = nodes.clone();
            for n in &mut unbounded {
                n.after.clear();
            }
            assert!(matches!(
                Dag::with_tiled_dependencies(unbounded, &buffers),
                Err(g2cf_exec::packets::PacketError::Length)
            ));
            let ready = Dag::with_tiled_dependencies(nodes, &buffers)
                .map_err(|e| format!("{prefix} dag: {e}"))?;
            assert_eq!(ready.last().unwrap().after.len(), 32, "{prefix}");
        }

        // 3. All 16 L3_qsa_dot (3 tiles each at 36,864 ctx) -> real authenticated qsa_score -> qsa_selectb -> qsa_gather.
        {
            let mut nodes = Vec::new();
            for (work, label) in section.ops.iter().zip(section.labels) {
                if label.starts_with("L3_qsa_dot_") {
                    let Work::Matrix(op) = work else { panic!("expected qsa_dot") };
                    nodes.push(Node { op: op.clone(), after: vec![] });
                } else if matches!(label.as_str(), "L3_qsa_score" | "L3_qsa_select" | "L3_qsa_gather") {
                    let Work::Kernel(p, args, scalars) = work else { panic!("expected qsa kernel") };
                    let op = Operation::Tpc(
                        kernels[p.file]
                            .launch(&buffers, code, args, scalars, p.space, Cache::Prefetch)
                            .map_err(|e| format!("{label} launch: {e}"))?,
                    );
                    nodes.push(Node { op, after: vec![] });
                }
            }
            assert_eq!(nodes.len(), 19); // 16 qsa_dot + score + select + gather
            let ready = Dag::with_tiled_dependencies(nodes, &buffers)
                .map_err(|e| format!("qsa dag: {e}"))?;
            assert_eq!(ready[16].after.len(), 16); // qsa_score depends on all 16 qsa_dot chunks
            assert_eq!(ready[17].after, vec![16]); // qsa_select depends on qsa_score
            assert_eq!(ready[18].after, vec![17]); // qsa_gather depends on qsa_select
        }

        // 4. Real authenticated L0 grouped MoE (`count` -> `sum` -> `direct_rows_place` -> `gather`, 10 `copy`, 5 `W12`, 5 `W3` -> `combine`).
        {
            let mut nodes = Vec::new();
            for (work, label) in section.ops.iter().zip(section.labels) {
                if !label.starts_with("L0_mw_") || label.ends_with("_swiglu") {
                    continue;
                }
                let op = match work {
                    Work::Kernel(p, args, scalars) => Operation::Tpc(
                        kernels[p.file]
                            .launch(&buffers, code, args, scalars, p.space, Cache::Prefetch)
                            .map_err(|e| format!("{label} launch: {e}"))?,
                    ),
                    Work::Routed(t, _) => Operation::CompactMme(t.clone()),
                    _ => panic!("unexpected L0_mw op {label}"),
                };
                nodes.push(Node { op, after: vec![] });
            }
            // count + sum + group + gather + 5 * (pa + pb + W12 + W3) + combine = 25 ops.
            assert_eq!(nodes.len(), 25);
            let ready = Dag::with_tiled_dependencies(nodes, &buffers)
                .map_err(|e| format!("moe dag: {e}"))?;
            // combine waits on all 5 W3 trains (groups -> pb -> W3 transitively covers pos).
            assert_eq!(ready.last().unwrap().after.len(), 5);
        }

        Ok(())
    }

    #[test]
    fn batched_sixteen_lanes_lower_every_row_partition_and_chunk_within_24_tpcs() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        // Keep DFlash2/replay WIDTHS untouched.
        assert_eq!(super::super::planner::WIDTHS, [1, 2, 4, 8, 32, 64]);
        assert!(RowsPlan::build(&spec, 16).is_err());
        assert!(RowsPlan::build_batched_ctx(&spec, 15, 4096).is_err());
        assert!(RowsPlan::build_batched_ctx(&spec, 17, 4096).is_err());

        for ctx in [4096u64, 12288, 32768] {
            let p = RowsPlan::build_batched_ctx(&spec, 16, ctx).unwrap();
            let catalog = packed::catalog(&p).unwrap();
            assert!(!catalog.is_empty());
            let total = p.layout.bytes() + p.scratch_bytes + line_bytes(16) + ROUTES + (1 << 20);
            assert!(total <= 96 << 30, "ctx={ctx} exceeded proof arena");
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, total).unwrap();
            let model = arena.persistent(p.layout.bytes(), CACHE_LINE).unwrap();
            let scratch = arena.persistent(p.scratch_bytes, CACHE_LINE).unwrap();
            let id_lines = arena.persistent(line_bytes(16), CACHE_LINE).unwrap();
            let storage = arena.persistent(ROUTES, CACHE_LINE).unwrap();
            let mut first_meta = None;
            for odd in [false, true] {
                let bound = Bound {
                    p: &p,
                    b: p.bind(model, scratch).unwrap(),
                    odd,
                    id_lines,
                    prefill_commit: false,
                };
                let sequence = bound.lower(storage).unwrap();
                let meta = (sequence.stock, sequence.published.clone(), edges(&sequence.ops));
                if let Some(prev) = &first_meta {
                    assert_eq!(*prev, meta, "parity drift at ctx={ctx}");
                } else {
                    first_meta = Some(meta);
                }
                let sections = sequence.sections(&p).unwrap();
                assert!(sections.len() >= 2);
                assert_eq!(
                    sections.iter().map(|s| s.ops.len()).sum::<usize>(),
                    sequence.ops.len()
                );
                assert_eq!(
                    sections.iter().map(|s| s.layers).sum::<u32>(),
                    LAYERS as u32
                );
                for s in &sections {
                    assert!(s.ops.len() <= 4096);
                    assert!(s.controls().iter().all(|v| v.len() <= 64));
                }

                let mut embeds = 0usize;
                let mut ple_gates = 0usize;
                let mut ple_convs = 0usize;
                let mut recurrences = 0usize;
                let mut qsa_scores = 0usize;
                let mut routed_groups = 0usize;
                let mut routed_trains = 0usize;
                let mut argmaxes = 0usize;
                let mut attn_reductions = 0usize;
                let mut lm_heads = 0usize;
                for (op, label) in sequence.ops.iter().zip(&sequence.labels) {
                    match op {
                        Work::Kernel(k, args, scalars) => {
                            (k.spec.validate)(args, scalars, &k.space)
                                .unwrap_or_else(|e| panic!("{label} ({}): {e}", k.file));
                            assert_eq!(k.space.first_tpc, 0, "{label}");
                            let boxes: u32 = k
                                .space
                                .grid
                                .into_iter()
                                .zip(k.space.box_size)
                                .map(|(g, b)| {
                                    assert!(b > 0 && g >= b, "{label}: invalid box");
                                    g.div_ceil(b)
                                })
                                .product();
                            assert!(
                                (1..=24).contains(&boxes),
                                "{label} ({}) launched {boxes} > 24 TPC boxes",
                                k.file
                            );
                            match k.file {
                                "direct_embedp_gaudi2.o" => embeds += 1,
                                "ple_gate_gaudi2.o" => {
                                    ple_gates += 1;
                                    assert_eq!(k.space.grid, [4, 16, 1, 1, 1]);
                                    assert_eq!(k.space.box_size, [4, 1, 1, 1, 1]);
                                    assert_eq!(boxes, 16);
                                }
                                "ple_conv_gaudi2.o" => ple_convs += 1,
                                "gdn_one_k16r2s_gaudi2.o" => recurrences += 1,
                                "qsa_score_gaudi2.o" => {
                                    qsa_scores += 1;
                                    assert_eq!(u64::from(k.space.grid[0]) * 4096, ctx);
                                    assert_eq!(k.space.grid[1], 1);
                                }
                                group::GROUP_FROM => {
                                    routed_groups += 1;
                                    assert_eq!(args[0].size[..2], [8, 16]);
                                    assert_eq!(args[2].size[0], 128);
                                }
                                "ga_argmax_gaudi2.o" => {
                                    argmaxes += 1;
                                    assert_eq!(args[0].size[..2], [248320, 16]);
                                    assert_eq!(args[1].size[..2], [1, 16]);
                                }
                                _ => {}
                            }
                        }
                        Work::Routed(train, slots) => {
                            routed_trains += 1;
                            assert_eq!((*slots, train.rows(), train.slots()), (64, 8, 64));
                        }
                        Work::Matrix(Operation::Reduction(r)) => {
                            if label.ends_with("_attn_gemm") {
                                attn_reductions += 1;
                                assert_eq!(r.dimensions(), [16, 4096, 2048]);
                            }
                        }
                        Work::Matrix(Operation::Gemm(g)) => {
                            if label == "logits_gemm" {
                                lm_heads += 1;
                                assert_eq!(g.dimensions(), [16, 2048, 248320]);
                                assert_eq!(g.tile_count(), 61);
                            }
                        }
                        Work::Matrix(_) => {}
                    }
                }
                assert_eq!(embeds, 16);
                assert_eq!(ple_gates, 1);
                assert_eq!(ple_convs, 16);
                assert_eq!(recurrences, 30 * 16);
                assert_eq!(qsa_scores, 10 * 16);
                assert_eq!(routed_groups, LAYERS);
                assert_eq!(routed_trains, LAYERS * 4);
                assert_eq!(argmaxes, 1);
                assert_eq!(attn_reductions, LAYERS);
                assert_eq!(lm_heads, 1);
                let sec_info: Vec<(usize, u32, u32)> = sections
                    .iter()
                    .map(|s| (s.ops.len(), s.layers, s.ops.iter().map(Work::stock).sum()))
                    .collect();
                eprintln!(
                    "batched T16 ctx={ctx} odd={odd} ops={} stock={} sections={sec_info:?}",
                    sequence.ops.len(),
                    sequence.stock,
                );
            }
        }
        // Confirm grouped_workspace in build_batched_ctx also lowers cleanly at T32.
        let p32 = RowsPlan::build_batched_ctx(&spec, 32, 4096).unwrap();
        let total32 = p32.layout.bytes() + p32.scratch_bytes + line_bytes(32) + ROUTES + (1 << 20);
        let mut arena32 = Arena::hbm(0x1001_6000_0000_0000, total32).unwrap();
        let model32 = arena32.persistent(p32.layout.bytes(), CACHE_LINE).unwrap();
        let scratch32 = arena32.persistent(p32.scratch_bytes, CACHE_LINE).unwrap();
        let id_lines32 = arena32.persistent(line_bytes(32), CACHE_LINE).unwrap();
        let storage32 = arena32.persistent(ROUTES, CACHE_LINE).unwrap();
        let seq32 = Bound {
            p: &p32,
            b: p32.bind(model32, scratch32).unwrap(),
            odd: false,
            id_lines: id_lines32,
            prefill_commit: false,
        }
        .lower(storage32)
        .unwrap();
        let sec32 = seq32.sections(&p32).unwrap();
        eprintln!(
            "batched T32 ctx=4096 odd=false ops={} stock={} routed_trains={} sections={}",
            seq32.ops.len(),
            seq32.stock,
            LAYERS * 8,
            sec32.len(),
        );
    }

    /// FP8 weights at every lane width: each product, cast and channel scale is placed, on both
    /// parities, in the sections of the BF16 step.
    #[test]
    fn batched_widths_lower_with_fp8_weights() {
        for (dense, kept) in [(true, false), (false, false), (true, true), (false, true)] {
            let mut spec = super::super::decode::resolved_fp8_spec(dense);
            if kept {
                spec.bf16_sites = ["L0_me", "L2_core", "L3_core", "L7_me", "L39_me"].map(str::to_owned).into();
            }
            for lanes in [2u64, 4, 8, 16, 32, 64] {
                let p = RowsPlan::build_batched_ctx(&spec, lanes, 8192).unwrap();
                let total = p.layout.bytes() + p.scratch_bytes + line_bytes(lanes) + ROUTES + (1 << 20);
                let experts = packed::catalog(&p).unwrap();
                for l in 0..LAYERS {
                    assert_eq!(experts[&format!("L{l}_EW3")].code == 1, !(kept && [0, 7, 39].contains(&l)), "layer {l}");
                }
                let mut arena = Arena::hbm(0x1001_6000_0000_0000, total).unwrap();
                let mut take = |n| arena.persistent(n, CACHE_LINE).unwrap();
                let [model, scratch, id_lines, storage] = [p.layout.bytes(), p.scratch_bytes, line_bytes(lanes), ROUTES].map(&mut take);
                let steps = [false, true].map(|odd| {
                    let b = p.bind(model, scratch).unwrap();
                    let step = Bound { p: &p, b, odd, id_lines, prefill_commit: false }.lower(storage).unwrap();
                    let casts = step.ops.iter().filter(|w| matches!(w, Work::Kernel(k, _, _) if super::super::fp8::cast_lanes(k.file).is_some())).count();
                    assert_eq!(casts > 0, dense, "{lanes} lanes");
                    assert_eq!(step.sections(&p).unwrap().iter().map(|s| s.ops.len()).sum::<usize>(), step.ops.len());
                    (step.stock, step.published.clone(), edges(&step.ops))
                });
                assert_eq!(steps[0], steps[1], "{lanes} lanes");
            }
        }
    }

    #[test]
    #[ignore = "authenticates the release objects in GAUDIUM_KERNELS"]
    fn batched_fp8_widths_authenticate_their_programs() {
        let dir = std::path::PathBuf::from(std::env::var_os("GAUDIUM_KERNELS").unwrap());
        for dense in [true, false] {
            let spec = super::super::decode::resolved_fp8_spec(dense);
            for lanes in [2, 8, 16, 64] {
                proof(&RowsPlan::build_batched_ctx(&spec, lanes, 8192).unwrap(), &dir, false).unwrap();
            }
        }
    }

    #[test]
    #[ignore = "authenticates the release objects in GAUDIUM_KERNELS"]
    fn batched_sixteen_lanes_authenticate_and_pack_windows_on_both_parities() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        let dir = Path::new(std::env::var_os("GAUDIUM_KERNELS").unwrap().to_str().unwrap())
            .to_path_buf();
        for ctx in [4096u64, 12288, 32768] {
            let p = RowsPlan::build_batched_ctx(&spec, 16, ctx).unwrap();
            let lib = proof(&p, &dir, false).unwrap();
            let auth = lib.authenticate(rows::Rows::new(8).unwrap()).unwrap();
            let total = p.layout.bytes() + p.scratch_bytes + line_bytes(16) + ROUTES + (1 << 20);
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, total).unwrap();
            let model = arena.persistent(p.layout.bytes(), CACHE_LINE).unwrap();
            let scratch = arena.persistent(p.scratch_bytes, CACHE_LINE).unwrap();
            let id_lines = arena.persistent(line_bytes(16), CACHE_LINE).unwrap();
            let storage = arena.persistent(ROUTES, CACHE_LINE).unwrap();
            let mut prev = None;
            for odd in [false, true] {
                let mut seq = Bound {
                    p: &p,
                    b: p.bind(model, scratch).unwrap(),
                    odd,
                    id_lines,
                    prefill_commit: false,
                }
                .lower(storage)
                .unwrap();
                let plan = window::pack(&seq.ops, &auth).unwrap();
                let map = window::entries(&plan, &auth).unwrap();
                assert!(plan.len() > 0 && map.len() > plan.len() + 8);
                for op in &seq.ops {
                    if let Work::Kernel(k, _, _) = op {
                        assert!(auth.contains_key(k.file), "unauthenticated {}", k.file);
                    }
                }
                if let Some(last) = prev.replace(plan.shared().clone()) {
                    assert_eq!(&last, plan.shared());
                }
                eprintln!(
                    "batched T16 ctx={ctx} odd={odd} ops={} stock={} routed_trains={} sections={} packed={}/{} windows={}",
                    seq.ops.len(),
                    seq.stock,
                    LAYERS * 4,
                    seq.sections(&p).unwrap().len(),
                    map.len(),
                    auth.len(),
                    plan.len()
                );
                if let Some(Work::Kernel(k, _, _)) =
                    seq.ops.iter_mut().find(|x| matches!(x, Work::Kernel(..)))
                {
                    k.spec.text_sha384[0] ^= 255;
                }
                assert!(window::pack(&seq.ops, &auth).is_err());
            }
        }
    }

    /// A part of a step counts the layers that leave the padding of a tile out, as they were lowered.
    #[test]
    fn a_part_of_a_padded_tile_knows_which_of_its_layers_route_the_padding() {
        use crate::engine::qwen4::direct::decode::resolved_fp8_spec;
        let arena = Arena::hbm(0x1001_6000_0000_0000, 100 << 30).unwrap().backing();
        let mut mixed = resolved_fp8_spec(true);
        mixed.bf16_sites = ["L0_me", "L1_me", "L39_me"].map(str::to_owned).into();
        for spec in [crate::engine::qwen4::tests::spec_35b(), resolved_fp8_spec(false), resolved_fp8_spec(true), mixed] {
            let p = RowsPlan::build(&spec, 64).unwrap();
            let b = p.bind(arena.subspan(0, p.layout.bytes()).unwrap(), arena.subspan(80 << 30, p.scratch_bytes).unwrap()).unwrap();
            let id_lines = arena.subspan(98 << 30, line_bytes(64)).unwrap();
            let seq = Bound { p: &p, b, odd: false, id_lines, prefill_commit: true }.lower(arena.subspan(99 << 30, ROUTES).unwrap()).unwrap();
            for cores in [false, true] {
                let mut from = 0;
                for part in seq.split(&p, cores).unwrap() {
                    let to = from + part.layers as usize;
                    assert_eq!(part.trimmed() as usize, (from..to).filter(|&l| !p.layout.fp8_experts(l)).count(), "layers {from}..{to}, cores {cores}");
                    from = to;
                }
                assert_eq!(from, LAYERS);
            }
        }
    }

    #[test]
    fn t64_route_trim_lowering_only_swaps_single_user_t64_commit_and_keeps_concurrent_untouched() {
        use crate::engine::qwen4::direct::combine;
        let spec = crate::engine::qwen4::tests::spec_35b();
        let arena = Arena::hbm(0x1001_6000_0000_0000, 100 << 30)
            .unwrap()
            .backing();
        let count_file = |seq: &Sequence, file: &str| {
            seq.ops
                .iter()
                .filter(|w| matches!(w, Work::Kernel(pr, _, _) if pr.file == file))
                .count()
        };

        // 1. Single-user replay widths T=1, 2, 4, 8, 32, 64 with prefill_commit = false and true.
        for t in [1u64, 2, 4, 8, 32, 64] {
            let p = RowsPlan::build(&spec, t).unwrap();
            let model = arena.subspan(0, p.layout.bytes()).unwrap();
            let scratch = arena.subspan(80 << 30, p.scratch_bytes).unwrap();
            let id_lines = arena.subspan(98 << 30, line_bytes(t)).unwrap();
            let storage = arena.subspan(99 << 30, ROUTES).unwrap();
            for odd in [false, true] {
                let classic = Bound {
                    p: &p,
                    b: p.bind(model, scratch).unwrap(),
                    odd,
                    id_lines,
                    prefill_commit: false,
                }
                .lower(storage)
                .unwrap();
                let fast = Bound {
                    p: &p,
                    b: p.bind(model, scratch).unwrap(),
                    odd,
                    id_lines,
                    prefill_commit: true,
                }
                .lower(storage)
                .unwrap();

                // Non-commit never uses trimmed objects.
                assert_eq!(count_file(&classic, group::GROUP_TRIM), 0);
                assert_eq!(count_file(&classic, group::COMB_PAD), 0);

                if t == 64 {
                    assert_eq!(count_file(&fast, group::GROUP), 0);
                    assert_eq!(count_file(&fast, group::GROUP_TRIM), LAYERS);
                    assert_eq!(count_file(&fast, combine::NAME), 0);
                    assert_eq!(count_file(&fast, group::COMB_PAD), LAYERS);
                    // Unmodified gather, copy, and swiglu stay pinned.
                    assert_eq!(count_file(&fast, "moe_mgather_gaudi2.o"), LAYERS);
                    assert_eq!(count_file(&fast, group::COPY), LAYERS * 10);
                    assert_eq!(count_file(&fast, "moe_wave_swiglu_gaudi2.o"), LAYERS * 5);
                    // Every trimmed group node binds sp_rp_first as operand 1.
                    let rp_span = p.bind(model, scratch).unwrap().tensor("sp_rp_first", odd).unwrap();
                    assert_eq!(rp_span.bytes(), 4);
                    assert!(rp_span.address().is_multiple_of(CACHE_LINE));
                    for w in &fast.ops {
                        if let Work::Kernel(pr, args, _) = w {
                            if pr.file == group::GROUP_TRIM {
                                assert_eq!(args.len(), 5);
                                assert_eq!(args[1].buffer, rp_span);
                            }
                        }
                    }
                } else {
                    assert_eq!(count_file(&fast, group::GROUP_TRIM), 0);
                    assert_eq!(count_file(&fast, group::COMB_PAD), 0);
                    if t >= 32 {
                        assert_eq!(count_file(&fast, group::GROUP), LAYERS);
                        assert_eq!(count_file(&fast, combine::NAME), LAYERS);
                    }
                }
            }
        }

        // 2. Wide prompt-only (T=128) and batched concurrent (T=16, T=64) NEVER activate trim,
        // even if prefill_commit were true.
        let wide = RowsPlan::build_wide_prompt_ctx(&spec, 128, 4096).unwrap();
        let w_model = arena.subspan(0, wide.layout.bytes()).unwrap();
        let w_scratch = arena.subspan(80 << 30, wide.scratch_bytes).unwrap();
        let w_ids = arena.subspan(98 << 30, line_bytes(128)).unwrap();
        let w_store = arena.subspan(99 << 30, route_bytes(&wide).unwrap()).unwrap();
        let w_seq = Bound {
            p: &wide,
            b: wide.bind(w_model, w_scratch).unwrap(),
            odd: false,
            id_lines: w_ids,
            prefill_commit: true,
        }
        .lower(w_store)
        .unwrap();
        assert_eq!(count_file(&w_seq, group::GROUP_TRIM), 0);
        assert_eq!(count_file(&w_seq, group::COMB_PAD), 0);
        assert_eq!(count_file(&w_seq, group::share::PLACE), LAYERS - 1);

        // Batched T=64 plan keeps the grouping of all rows, and the stock combine, even with prefill_commit=true.
        let mut batched_t64 = RowsPlan::build(&spec, 64).unwrap();
        batched_t64.batched = true;
        let b_model = arena.subspan(0, batched_t64.layout.bytes()).unwrap();
        let b_scratch = arena.subspan(80 << 30, batched_t64.scratch_bytes).unwrap();
        let b_ids = arena.subspan(98 << 30, line_bytes(64)).unwrap();
        let b_store = arena.subspan(99 << 30, ROUTES).unwrap();
        let b_seq = Bound {
            p: &batched_t64,
            b: batched_t64.bind(b_model, b_scratch).unwrap(),
            odd: false,
            id_lines: b_ids,
            prefill_commit: true,
        }
        .lower(b_store)
        .unwrap();
        assert_eq!(count_file(&b_seq, group::GROUP_TRIM), 0);
        assert_eq!(count_file(&b_seq, group::COMB_PAD), 0);
        assert_eq!(count_file(&b_seq, group::GROUP_FROM), LAYERS);
        assert_eq!(count_file(&b_seq, combine::NAME), LAYERS);
    }

    #[test]
    fn steer_arena_bounds_and_disjoint_slices() {
        let total = SteerArena::total_bytes(64).unwrap();
        let (dir_b, work_b) = SteerArena::part_bytes(64).unwrap();
        assert_eq!(dir_b, 8192 * 4);
        assert_eq!(work_b, crate::engine::direct_steer::DOSE_CELL_BYTES + 2 * 64 * 8192 * 2);
        assert_eq!(dir_b + work_b, total);

        let span = Arena::hbm(0x1001_6000_0000_0000, total).unwrap().backing();
        let arena = SteerArena::cut(19, span, 64).unwrap();
        assert!(!arena.dir.overlaps(arena.doses));
        assert!(!arena.dir.overlaps(arena.input));
        assert!(!arena.doses.overlaps(arena.input));
        assert!(!arena.input.overlaps(arena.discard));

        let s0 = arena.bind_slice(0, 32).unwrap();
        let s1 = arena.bind_slice(32, 32).unwrap();
        assert!(!s0.input.overlaps(s1.input));
        assert!(!s0.discard.overlaps(s1.discard));
        assert!(arena.bind_slice(32, 33).is_err());
        assert!(arena.bind_slice(0, 0).is_err());
        assert!(arena.row_span(63).is_ok());
        assert!(arena.row_span(64).is_err());
        assert!(SteerArena::cut(19, span, 63).is_err());
    }

    #[test]
    fn qwen4_steering_lowers_cleanly_across_widths_and_blocks_and_off_is_identical() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        let arena = Arena::hbm(0x1001_6000_0000_0000, 128 << 30).unwrap().backing();
        let steer_file = crate::engine::direct_steer::STEER_KERNEL.file;

        for t in [1u64, 4, 8, 64] {
            let p = RowsPlan::build(&spec, t).unwrap();
            let model = arena.subspan(0, p.layout.bytes()).unwrap();
            let scratch = arena.subspan(80 << 30, p.scratch_bytes).unwrap();
            let ids = arena.subspan(98 << 30, line_bytes(t)).unwrap();
            let store = arena.subspan(99 << 30, route_bytes(&p).unwrap()).unwrap();
            let steer_span = arena.subspan(100 << 30, SteerArena::total_bytes(t).unwrap()).unwrap();

            let bound = |odd| Bound { p: &p, b: p.bind(model, scratch).unwrap(), odd, id_lines: ids, prefill_commit: t == 64 };
            let off_a = bound(false).lower_paired(store, Reach::whole(&p)).unwrap();
            let off_b = bound(false).lower_paired_steered(store, Reach::whole(&p), None).unwrap();
            assert_eq!(off_a.labels, off_b.labels);
            assert_eq!(off_a.published, off_b.published);
            assert_eq!(off_a.stock, off_b.stock);
            assert_eq!(off_a.ops.iter().filter(|w| matches!(w, Work::Kernel(k, ..) if k.file == steer_file)).count(), 0);

            for layer in [0usize, 19, 39] {
                let sb = SteerArena::cut(layer, steer_span, t).unwrap().bind_slice(0, t).unwrap();
                let even = bound(false).lower_paired_steered(store, Reach::whole(&p), Some(sb)).unwrap();
                let odd = bound(true).lower_paired_steered(store, Reach::whole(&p), Some(sb)).unwrap();
                assert_eq!(even.ops.len(), off_a.ops.len() + 2, "t={t} layer={layer}");
                assert_eq!(even.published, off_a.published);
                assert_eq!(even.stock, off_a.stock);
                assert_eq!(even.published, odd.published);
                assert_eq!(even.stock, odd.stock);
                assert_eq!(edges(&even.ops), edges(&odd.ops));
                assert_eq!(
                    even.ops.iter().filter(|w| matches!(w, Work::Kernel(k, ..) if k.file == steer_file)).count(),
                    1,
                    "t={t} layer={layer}"
                );
                let l0 = format!("L{layer}_mhc_hc_comb_norm_0");
                let l1 = format!("L{layer}_mhc_hc_comb_norm_1");
                let l2 = format!("L{layer}_mhc_hc_comb_norm_2");
                let pos = even.labels.iter().position(|l| l == &l0).expect("steered combine_0");
                assert_eq!(even.labels[pos + 1], l1);
                assert_eq!(even.labels[pos + 2], l2);
                let Work::Kernel(k1, args1, _) = &even.ops[pos + 1] else { panic!("expected steer kernel") };
                assert_eq!(k1.file, steer_file);
                assert_eq!(args1[0].buffer, sb.input);
                assert_eq!(args1[1].buffer, sb.dir);
                assert_eq!(args1[2].buffer, sb.dose);
                assert_eq!(args1[3].buffer, p.bind(model, scratch).unwrap().tensor(&format!("L{layer}_R_out"), false).unwrap());
                let Work::Kernel(k2, _, _) = &even.ops[pos + 2] else { panic!("expected hc_norm kernel") };
                assert_eq!(k2.file, "hc_norm_gaudi2.o");
            }
        }

        // Wide prompt tile (T=128) + multi-part prompt block (2 x 128 = 256) with steering.
        let wide = RowsPlan::build_wide_prompt_ctx(&spec, 128, 4096).unwrap();
        let blk = block::Plan::new(&wide, 2).unwrap();
        let w_model = arena.subspan(0, wide.layout.bytes()).unwrap();
        let w_scratch = arena.subspan(80 << 30, blk.bytes).unwrap();
        let w_words = arena.subspan(98 << 30, route_bytes(&wide).unwrap()).unwrap();
        let w_routes = arena.subspan(99 << 30, ROUTE_ARENA).unwrap();
        let w_steer_span = arena.subspan(100 << 30, SteerArena::total_bytes(256).unwrap()).unwrap();
        let w_steer = SteerArena::cut(19, w_steer_span, 256).unwrap();
        let (steps, _) = blk.lower_steered(w_model, w_scratch, w_words, w_routes, Some(w_steer)).unwrap();
        let steer_ops: Vec<_> = steps
            .iter()
            .filter_map(|s| match s {
                block::Step::Program { ops, .. } => Some(ops.iter()),
                block::Step::Core { .. } => None,
            })
            .flatten()
            .filter_map(|w| match w {
                Work::Kernel(k, args, _) if k.file == steer_file => Some(args[0].buffer),
                _ => None,
            })
            .collect();
        assert_eq!(steer_ops.len(), 2, "2-part block must emit 2 steer ops");
        assert!(!steer_ops[0].overlaps(steer_ops[1]), "block parts must use disjoint steer_in slices");
    }

    #[test]
    fn resolve_patch_uses_8192_hidden_for_qwen4_moe() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        let dir = std::env::temp_dir().join(format!("gaudium-q4-steer-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let write = |name: &str, hid: usize, layer: u64| {
            let p = dir.join(name);
            std::fs::write(&p, crate::steer::tests::file(hid, &[layer], "")).unwrap();
            crate::steer::Source { path: p, model: None }
        };
        let ok = write("ok.json", 8192, 19);
        let plan = crate::engine::direct_steer::resolve_patch(Some(&ok), &spec).unwrap().unwrap();
        assert_eq!((plan.hidden, plan.padded_hidden, plan.layer), (8192, 8192, 19));

        let wrong_hid = write("bad_hid.json", 2048, 19);
        assert!(crate::engine::direct_steer::resolve_patch(Some(&wrong_hid), &spec).is_err());

        let wrong_layer = write("bad_layer.json", 8192, 40);
        assert!(crate::engine::direct_steer::resolve_patch(Some(&wrong_layer), &spec).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}

pub mod batch;
#[cfg(test)]
mod audit;
mod block;
mod cleanup;
mod drafter;
mod pairs;
pub(super) mod in_place;
pub(super) mod groups;
pub(super) mod sram_gather;
mod idle;
pub(super) mod live;
#[cfg(test)]
mod offline;
#[cfg(test)]
mod router_card;
mod sum;
mod window;
