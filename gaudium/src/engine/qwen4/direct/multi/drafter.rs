//! The DFlash2 drafter beside the block verifier: its memory and its programs.
//!
//! DFlash2 sees only the rows of a completed target program. No drafter
//! temporary or cache aliases a target output.
use super::super::draft::{self, DraftPlan, Geometry, Layout, Seat};
use super::*;
use crate::engine::ModelSpec;
use crate::engine::shared::drafts::dflash2::DFlash2Cfg;
use g2cf_exec::tpc::{
    Element::{Bf16, I32},
    Operand::{Input, Output},
};
const NV: u64 = 98304;
pub(super) const LAYERS_OF_INTEREST: [usize; 5] = [19, 23, 27, 31, 35];
const TAPS: &str = "direct_q4_taps_gaudi2.o";
const PIN:&str="46a3f3aa579ad711ef8a55717883251050e3a2e4f869bddc1d299d0e1cde9726f32b1972ee7e1feb0d89e7c3b06685ae";
pub(super) fn config(model: &ModelSpec, root: &Path, lmax: u64) -> Result<DFlash2Cfg> {
    let mut dc = DFlash2Cfg::from_json(&std::fs::read_to_string(root.join("config.json"))?)?;
    dc.nvd = NV;
    dc.plan_context(lmax, 64, true);
    dc.check_target(model)?;
    if dc.taps != LAYERS_OF_INTEREST
        || dc.window != 2048
        || dc.ring == 0
        || dc.ctx_rows(lmax) > lmax
    {
        return Err(format!(
            "unexpected taps, attention window or context ring {:?} {} {}",
            dc.taps,
            dc.window,
            dc.ctx_rows(lmax)
        )
        .into());
    }
    Ok(dc)
}

fn taps_program(t: u64) -> Result<Program> {
    macro_rules! fixed {
        ($t:literal) => {{
            const ABI: abi::Signature = abi::signature!(
                &[
                    Input(Bf16),
                    Input(Bf16),
                    Input(Bf16),
                    Input(Bf16),
                    Input(Bf16),
                    Output(Bf16),
                    Output(Bf16),
                    Output(Bf16),
                    Output(Bf16),
                    Output(Bf16),
                ],
                &[
                    &[8192, $t],
                    &[8192, $t],
                    &[8192, $t],
                    &[8192, $t],
                    &[8192, $t],
                    &[2048, $t],
                    &[2048, $t],
                    &[2048, $t],
                    &[2048, $t],
                    &[2048, $t],
                ],
                &[$t],
                abi::grid([16, 1], 1),
            );
            ABI.program(TAPS, abi::pin(PIN), |a, s, g| ABI.check(a, s, g))
        }};
    }
    Ok(match t {
        2 => fixed!(2),
        4 => fixed!(4),
        8 => fixed!(8),
        32 => fixed!(32),
        64 => fixed!(64),
        _ => return Err("unsupported tap width".into()),
    })
}
/// The taps of rows whose drafter reads them later ([`Mode::Kept`]).
const KEEP: &str = "direct_q4_taps_keep_gaudi2.o";
const KEEP_PIN: &str = "05624ca44406b89c48b64090a055dd2720334a28202aab9fab74ff61cc999ea0abf91075e2d17161b326d885ae71af4c";
/// Rows of a lane that can wait for its drafter: as many as its widest pass reads.
pub(super) const KEPT: u64 = 64;
/// Bytes of the taps of those rows.
pub(super) const KEPT_BYTES: u64 = 5 * 4096 * KEPT;
/// Behind a step of one row of each of `t` lanes, or of one lane that writes alone.
fn keep_program(t: u64) -> Result<Program> {
    macro_rules! fixed {
        ($t:literal) => {
            abi::program!(KEEP, KEEP_PIN, abi::grid([16, 1], 1), [$t, 64],
                Input(Bf16) => [8192, $t],
                Input(Bf16) => [8192, $t],
                Input(Bf16) => [8192, $t],
                Input(Bf16) => [8192, $t],
                Input(Bf16) => [8192, $t],
                Input(I32) => [$t],
                Output(Bf16) => [2048, 5 * 64 * $t],
            )
        };
    }
    Ok(match t {
        1 => fixed!(1),
        2 => fixed!(2),
        4 => fixed!(4),
        8 => fixed!(8),
        16 => fixed!(16),
        32 => fixed!(32),
        64 => fixed!(64),
        _ => return Err(format!("no step of {t} lanes keeps rows for their drafters").into()),
    })
}
#[derive(Clone, Copy)]
pub(super) struct Carve {
    pub weights: Span,
    /// The drafter's caches and block state, a lane's own.
    pub own: Span,
    /// The activations and the taps of all lanes of `seat`, or more.
    pub whole: Span,
    pub taps: Span,
    pub seat: Seat,
}
fn tap_bytes(t: u64) -> u64 {
    2048 * t * 2
}
/// The rows from `row` on of a wider prompt step's residual taps, read by the drafter of a
/// narrower width (everything else it reads is the narrower width's own).
#[derive(Clone, Copy)]
pub(super) struct Slice<'a> {
    pub bindings: &'a RowsBindings<'a>,
    pub row: u64,
}
impl Slice<'_> {
    // TODO(rusty-bends-overhaul): the slice is `t` whole rows inside the wide step's tap.
    fn rows(self, name: &str, t: u64) -> Result<Span> {
        let tap = self.bindings.tensor(name, false)?;
        if tap != self.bindings.tensor(name, true)? {
            return Err(format!("unexpected parity {name}").into());
        }
        let row = 4 * tap_bytes(1);
        Ok(tap.subspan(self.row * row, t * row)?)
    }
    /// Where the step has the tokens these rows predict, if it is one that lanes share.
    fn tokens(self, t: u64) -> Option<String> {
        self.bindings.paired().then(|| format!("s{}_tokens", self.row / t))
    }
}
struct Connected<'a> {
    b: draft::Bindings<'a>,
    /// (`None`: the taps are in place)
    taps: Option<Work>,
}
fn exact(s: Span, n: u64) -> Result<Span> {
    if s.bytes() != n || !s.address().is_multiple_of(CACHE_LINE) {
        return Err(format!("expected {n} bytes on own line, got {s:?}").into());
    }
    Ok(s)
}
/// The tensor `name` of a step, which lies in one place on either side of its states.
fn fixed(step: &RowsBindings<'_>, name: &str) -> Result<Span> {
    let x = step.tensor(name, false)?;
    if x != step.tensor(name, true)? {
        return Err(format!("unexpected parity {name}").into());
    }
    Ok(x)
}
// TODO(rusty-bends-overhaul): two verifier parities expose the same read-only
// rows. No part of the drafter's writable slab overlaps the target arenas.
fn connect<'a>(
    plan: &'a DraftPlan,
    verify: &RowsBindings<'_>,
    wide: Option<Slice<'_>>,
    mem: Carve,
    mode: Mode,
) -> Result<Connected<'a>> {
    let t = plan.geometry.rows;
    let mut handoff = BTreeMap::new();
    let get = |name: &str| fixed(verify, name);
    let mut args = vec![];
    for l in LAYERS_OF_INTEREST.into_iter().filter(|_| mode != Mode::Kept) {
        let name = format!("L{l}_R_out");
        let src = match wide {
            None => get(&name)?,
            Some(w) => w.rows(&name, t)?,
        };
        let src = exact(src, 4 * tap_bytes(t))?;
        if [mem.weights, mem.own, mem.whole, mem.taps]
            .iter()
            .any(|m| m.overlaps(src))
        {
            return Err("drafter overlaps taps".into());
        }
        args.push(Tensor::dense(src, &[8192, t as u32])?);
    }
    for i in 0..5 {
        let target = mem.taps.subspan(mem.seat.place(i * tap_bytes(t), tap_bytes(t)), tap_bytes(t))?;
        args.push(Tensor::dense(target, &[2048, t as u32])?);
        handoff.insert(format!("df_tap_{i}"), target);
    }
    let taps = if mode == Mode::Kept { None } else { Some(Work::kernel(taps_program(t)?, args)?) };
    for (name, &n) in plan.inputs.iter().chain(&plan.shared) {
        if handoff.contains_key(name) {
            continue;
        }
        let s = match name.as_str() {
            "tokens" if wide.is_some_and(|w| w.tokens(t).is_some()) => {
                let w = wide.ok_or("no shared step")?;
                w.bindings.tensor(&w.tokens(t).ok_or("no shared step")?, false)?
            }
            "sp_depth" | "tokens" | "cursor" | "a_out" | "cursor_out" => get(name)?,
            "embed_table" => verify.bank(name)?,
            _ => return Err(format!("unexpected target requirement {name}").into()),
        };
        handoff.insert(name.clone(), exact(s, n)?);
    }
    let tmp = mem.whole.subspan(0, plan.scratch_bytes(Layout::Whole) * mem.seat.of)?;
    let b = plan.bind_own(mem.weights, mem.own, tmp, mem.seat, Layout::Whole, &handoff)?;
    Ok(Connected { b, taps })
}
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Mode {
    Taps,
    Context,
    /// The context of rows whose taps wait where [`Carve::taps`] is.
    Kept,
    Full,
}
struct Step {
    ops: Vec<(Work, Vec<usize>)>,
    stock: u32,
}
fn as_kernel(k: &draft::Kernel, g: Geometry) -> Result<Program> {
    // The two families have disjoint audited contracts. Unknown names,
    // scalars and dimensions are never admitted as a generic launch.
    if let Some(p) = draft::custom::contract(k, g)? {
        return Ok(p);
    }
    Err(format!("missing Direct contract {} {}", k.node, k.guid).into())
}
fn kernel_work(k: &draft::Kernel, g: Geometry, b: &draft::Bindings<'_>) -> Result<Work> {
    if let Some(launch) = draft::ops::launch(k, g)? {
        let tensors = launch.tensors(b)?;
        if draft::custom::contract(k, g)?.is_some() {
            return Err("ambiguous contract".into());
        }
        return Work::kernel(launch.program, tensors);
    }
    let p = as_kernel(k, g)?;
    let args = k
        .inputs
        .iter()
        .chain(&k.outputs)
        .map(|o| -> Result<Tensor> {
            let dims = o
                .dims
                .iter()
                .map(|&v| v.try_into())
                .collect::<std::result::Result<Vec<u32>, _>>()?;
            let d = o
                .dims
                .iter()
                .try_fold(o.element.bytes(), |s, &n| s.checked_mul(n))
                .ok_or("drafter tensor overflow")?;
            let part = exact(b.tensor(&o.name)?, d)?;
            Ok(Tensor::dense(part, &dims)?)
        })
        .collect::<Result<Vec<_>>>()?;
    Work::kernel(p, args).map_err(|e| format!("drafter {} {}: {e}", k.guid, k.node).into())
}
impl Step {
    // TODO(rusty-bends-overhaul): every visible level completes after every
    // predecessor. A shortened prefix must still publish all five K/V planes.
    fn lower(plan: &DraftPlan, lanes: Vec<Connected<'_>>, taps: Span, mode: Mode) -> Result<Self> {
        let (copies, lanes): (Vec<Option<Work>>, Vec<draft::Bindings<'_>>) = lanes.into_iter().map(|c| (c.taps, c.b)).unzip();
        let mut ops: Vec<_> = copies.into_iter().flatten().map(|w| (w, vec![])).collect();
        let mut before = 0..ops.len();
        let mut caches = 0;
        let mut nodes = 0;
        let mut seen = BTreeSet::new();
        let context = matches!(mode, Mode::Context | Mode::Kept);
        if mode != Mode::Taps {
            draft::ops::section(plan)?;
            for layer in &plan.levels {
                let start = ops.len();
                for node in layer {
                    if context && !node.starts_with("ctx_") {
                        continue;
                    }
                    if !seen.insert(node.as_str()) {
                        return Err(format!("duplicate draft node {node}").into());
                    }
                    let mut add = |value| ops.push((value, before.clone().collect::<Vec<_>>()));
                    nodes += 1;
                    match (
                        plan.kernels.iter().find(|k| k.node == *node),
                        plan.products.iter().find(|x| x.node == *node),
                    ) {
                        (Some(k), None) => {
                            for b in &lanes {
                                if k.guid == "gaudium_ds_ctxr" {
                                    caches += 1;
                                }
                                add(kernel_work(k, plan.geometry, b)?);
                            }
                        }
                        (None, Some(v)) => {
                            let bound = match draft::joined(v, &lanes, taps)? {
                                Some(all) => vec![all],
                                None => lanes.iter().map(|b| b.product(v)).collect::<std::result::Result<_, _>>()?,
                            };
                            for bound in bound {
                                match bound {
                                    draft::Bound::Bf16(gs) => gs.into_iter().for_each(|g| add(Work::Matrix(Operation::Gemm(g)))),
                                    draft::Bound::Fp32(gs) => gs.into_iter().for_each(|g| add(Work::Matrix(Operation::Fp32(g)))),
                                }
                            }
                        }
                        _ => return Err(format!("no unique work for {node}").into()),
                    }
                }
                if ops.len() > start {
                    before = start..ops.len();
                }
            }
            let count = if context {
                18
            } else {
                plan.kernels.len() + plan.products.len()
            };
            if nodes != count || caches != 5 * lanes.len() {
                return Err(format!("draft coverage {nodes}/{count}, {caches} caches").into());
            }
        }
        let stock = ops.iter().map(|(w, _)| w.stock()).sum();
        Ok(Self { ops, stock })
    }
    fn prove(&self, images: &mut Images, pins: &Path) -> Result<()> {
        for (i, (op, after)) in self.ops.iter().enumerate() {
            if after.iter().any(|&j| j >= i) {
                return Err("unresolved predecessor".into());
            }
            if let Work::Kernel(p, _, _) = op {
                if !images.0.contains_key(p.file) {
                    images.0.insert(p.file, experts::object(pins, p.file)?);
                }
                images.check(p)?;
            }
        }
        Ok(())
    }
}
#[derive(Default)]
pub(super) struct Images(BTreeMap<&'static str, Vec<u8>>);
impl Images {
    /// The kernel that keeps rows for drafters that read them later.
    pub(super) fn keeper(&mut self, pins: &Path) -> Result<()> {
        self.0.insert(KEEP, experts::object(pins, KEEP)?);
        self.check(&keep_program(1)?)?;
        Ok(())
    }
    fn check(&self, p: &Program) -> Result<Authenticated<'_>> {
        let bytes = self
            .0
            .get(p.file)
            .ok_or_else(|| format!("missing verified image {}", p.file))?;
        let k = experts::checked(bytes, p.file, p.spec)?;
        if k.needs_h6() != k.small_vlm() {
            return Err(format!("inconsistent H6 for {}", p.file).into());
        }
        Ok(k)
    }
    pub(super) fn audit(
        &mut self,
        p: &DraftPlan,
        v: &RowsPlan,
        wide: Option<(&RowsPlan, u64)>,
        mode: Mode,
        pins: &Path,
    ) -> Result<()> {
        // TODO(rusty-bends-overhaul): validate disjoint bindings for the
        // actual cache and scratch sizes, even beyond the first KV chunk.
        // The virtual proof arena allocates no device memory.
        if v.max_ctx != p.geometry.lmax || v.rows != p.geometry.rows {
            return Err("DFlash2 and target have different row or context geometry".into());
        }
        let mut a = Arena::hbm(0x1001_6000_0000_0000, 160 << 30)?;
        let model = a.persistent(v.layout.bytes(), CACHE_LINE)?;
        let scratch = a.persistent(v.scratch_bytes.max(wide.map_or(0, |(w, _)| w.scratch_bytes)), CACHE_LINE)?;
        let target = v.bind(model, scratch)?;
        let wide = wide.map(|(w, row)| w.bind(model, scratch).map(|b| (b, row))).transpose()?;
        let slice = wide.as_ref().map(|(bindings, row)| Slice { bindings, row: *row });
        let mem = Carve {
            weights: a.persistent(p.storage.weights, CACHE_LINE)?,
            own: a.persistent(p.storage.own(), CACHE_LINE)?,
            whole: a.persistent(p.scratch_bytes(Layout::Whole), CACHE_LINE)?,
            taps: a.persistent(5 * tap_bytes(v.rows), CACHE_LINE)?,
            seat: Seat::ALONE,
        };
        let step = Step::lower(p, vec![connect(p, &target, slice, mem, mode)?], mem.taps, mode)?;
        step.prove(self, pins)?;
        Ok(())
    }
}
pub(super) struct ProgramSet {
    pub dag: PreparedDag,
    pub stock: u32,
}
pub(super) type Handles = BTreeMap<&'static str, StagedKernel>;
/// A lane that drafts in a program: its own buffers, its rows of a wider step, its memory.
pub(super) type Drafting<'a> = (&'a RowsBindings<'a>, Option<Slice<'a>>, Carve);
/// The most operations one of a program waits for: the runtime keeps a gate for each in the page
/// with the operation's commands, and refuses a program with more ([`PacketError::Length`]).
///
/// [`PacketError::Length`]: g2cf_exec::packets::PacketError::Length
const WAITS: usize = 64;
fn step(p: &DraftPlan, lanes: &[Drafting<'_>], mode: Mode) -> Result<Step> {
    let taps = lanes.first().ok_or("a drafter of no lane")?.2.taps;
    let lanes = lanes.iter().map(|&(verify, wide, mem)| connect(p, verify, wide, mem, mode)).collect::<Result<_>>()?;
    Step::lower(p, lanes, taps, mode)
}
/// Whether an operation of a program that drafts for `lanes` waits for more than it may. Each waits for all of
/// the level before it, so with every lane it waits for more.
// TODO(rusty-bends-overhaul): no operation of a drafter that is prepared waits for more than WAITS.
fn waits_too_long(step: &Step) -> bool {
    step.ops.iter().any(|(_, after)| after.len() > WAITS)
}
/// The program that drafts for `lanes` ([`prepare`]), or `None` if one does not hold them: an operation of it
/// would wait for too many others, or the SDK counts more completions than it takes at once. (The rows of all
/// lanes go through the head as one product, and the SDK lists its tiles only while the rows are few.)
// TODO(rusty-bends-overhaul): a program the SDK refuses for its length takes no command pages.
pub(super) fn prepare_held(s: &mut DagSession, images: &Images, handles: &mut Handles, p: &DraftPlan, lanes: &[Drafting<'_>], mode: Mode) -> Result<Option<ProgramSet>> {
    let step = step(p, lanes, mode)?;
    if waits_too_long(&step) {
        return Ok(None);
    }
    held(load(s, images, handles, step))
}
/// The same answer from what the SDK made of a program.
fn held<T>(made: Result<T>) -> Result<Option<T>> {
    match made {
        Err(e) if too_long(&e.to_string()) => Ok(None),
        made => made.map(Some),
    }
}
pub(super) fn prepare(
    s: &mut DagSession,
    images: &Images,
    handles: &mut Handles,
    p: &DraftPlan,
    lanes: &[Drafting<'_>],
    mode: Mode,
) -> Result<ProgramSet> {
    load(s, images, handles, step(p, lanes, mode)?)
}
/// What keeps the taps of `step`, which has one row of each of its lanes: the row of lane `i` at the place
/// that word `i` of `at` names, among those of all lanes in `kept` ([`KEPT_BYTES`] each).
fn keeper(step: &RowsBindings<'_>, at: Span, kept: Span) -> Result<Step> {
    let t = step.plan.rows;
    let mut args = vec![];
    for l in LAYERS_OF_INTEREST {
        let src = exact(fixed(step, &format!("L{l}_R_out"))?, 4 * tap_bytes(t))?;
        if [at, kept].iter().any(|m| m.overlaps(src)) {
            return Err("kept rows overlap the step's".into());
        }
        args.push(Tensor::dense(src, &[8192, t as u32])?);
    }
    args.push(Tensor::dense(at, &[t as u32])?);
    args.push(Tensor::dense(exact(kept, t * KEPT_BYTES)?, &[2048, (5 * KEPT * t) as u32])?);
    Ok(Step { ops: vec![(Work::kernel(keep_program(t)?, args)?, vec![])], stock: 0 })
}
pub(super) fn prepare_keeper(s: &mut DagSession, images: &Images, handles: &mut Handles, step: &RowsBindings<'_>, at: Span, kept: Span) -> Result<ProgramSet> {
    load(s, images, handles, keeper(step, at, kept)?)
}
fn load(s: &mut DagSession, images: &Images, handles: &mut Handles, step: Step) -> Result<ProgramSet> {
    let stock = step.stock;
    for (op, _) in &step.ops {
        if let Work::Kernel(p, _, _) = op {
            let k = images.check(p)?;
            if !handles.contains_key(p.file) {
                handles.insert(
                    p.file,
                    s.stage_kernel(&k)
                        .map_err(|e| format!("draft stage {}: {e}", p.file))?,
                );
            }
        }
    }
    let dag = s.prepare_tiled_mixed_pipeline(|binder| {
        step.ops
            .into_iter()
            .enumerate()
            .map(|(i, (w, after))| {
                let op = match w {
                    Work::Matrix(op) => op,
                    Work::Kernel(p, args, params) => {
                        let k = images.check(&p)?;
                        let handle = handles.get(p.file).ok_or("missing drafter kernel")?;
                        Operation::Tpc(
                            binder
                                .tpc_launch(*handle, &k, &args, &params, p.space, Cache::Prefetch)
                                .map_err(|e| format!("draft operation {i} {}: {e}", p.file))?,
                        )
                    }
                    Work::Routed(_, _) => return Err("unexpected routed drafter work".into()),
                };
                Ok(Node { op, after })
            })
            .collect()
    })?;
    if dag.uses_compact_mme() {
        return Err("unexpected drafter table".into());
    }
    s.verify_program(&dag)?;
    Ok(ProgramSet { dag, stock })
}
pub(super) fn buffers(
    p: &DraftPlan,
    v: &RowsBindings<'_>,
    wide: Option<Slice<'_>>,
    mem: Carve,
) -> Result<BTreeMap<String, Span>> {
    let b = connect(p, v, wide, mem, Mode::Full)?.b;
    let mut out = BTreeMap::new();
    for n in p
        .inputs
        .keys()
        .map(String::as_str)
        .chain(p.storage.tensors().map(|(name, _)| name))
        .chain(p.scratch.keys().map(String::as_str))
    {
        out.insert(n.to_string(), b.tensor(n)?);
    }
    for l in LAYERS_OF_INTEREST {
        let name = format!("L{l}_R_out");
        out.insert(name.clone(), v.tensor(&name, false)?);
    }
    Ok(out)
}
/// The completions of the program that [`prepare_held`] makes, as the SDK builds it for a card: `data` holds
/// all that the program reads and writes. A kernel with special functions, whose tables a session owns, is
/// launched by its own contract on a code of its own that does nothing: the SDK packs neighbours by whether
/// they are one kernel.
#[cfg(test)]
pub(super) fn completions(p: &DraftPlan, lanes: &[Drafting<'_>], pins: &Path, data: Span) -> Result<Option<u32>> {
    use g2cf_exec::{packets::{dag::{CompactOwner, Dag}, SyncPool}, tpc::{KernelSpec, KERNEL_BYTES}};
    use g2cf_proto::mme_indirect::{CAP_ALL, CAP_COMPACT_PITCHES, CAP_COMPACT_SRAM_B};
    let step = step(p, lanes, Mode::Full)?;
    if waits_too_long(&step) {
        return Ok(None);
    }
    let ops = step.ops;
    let mut images = BTreeMap::new();
    for (op, _) in &ops {
        if let Work::Kernel(k, ..) = op {
            if !images.contains_key(k.file) {
                let nothing = vec![0u8; 32 * (images.len() + 1)];
                images.insert(k.file, (experts::object(pins, k.file)?, k.spec, nothing));
            }
        }
    }
    let mut programs = Arena::hbm(0x1001_6000_5000_0000, 1 << 28)?;
    let commands = programs.persistent(64 << 20, 1 << 21)?;
    let table = programs.persistent(512 << 10, 4096)?;
    let bound = |file: &'static str, spec: KernelSpec<'static>| -> Result<Authenticated<'_>> {
        let (bytes, _, nothing) = &images[file];
        let k = experts::checked(bytes, file, spec)?;
        if !k.needs_h6() {
            return Ok(k);
        }
        let contract = KernelSpec { text_sha384: g2cf_proto::crypto::sha384(nothing), ..spec };
        Ok(contract.authenticate(Kernel::binary(nothing)?).map_err(|e| format!("the contract of {file}: {e}"))?)
    };
    let mut code = BTreeMap::new();
    for (&file, &(_, spec, _)) in &images {
        code.insert(file, (programs.persistent(KERNEL_BYTES, KERNEL_BYTES)?, bound(file, spec)?));
    }
    let owned = [data, programs.backing()];
    let nodes = ops.into_iter().map(|(w, after)| {
        let op = match w {
            Work::Matrix(op) => op,
            Work::Kernel(k, args, params) => Operation::Tpc(
                bound(k.file, k.spec)?.launch(&owned, code[k.file].0, &args, &params, k.space, Cache::Prefetch).map_err(|e| format!("{}: {e}", k.file))?,
            ),
            Work::Routed(..) => return Err("unexpected routed drafter work".into()),
        };
        Ok(Node { op, after })
    }).collect::<Result<Vec<_>>>()?;
    let kernels: Vec<_> = code.values().map(|(at, k)| (*at, k)).collect();
    // (the pool of a session on a card)
    let pool = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24)?;
    let owner = CompactOwner { table, depth: 128, caps: CAP_ALL | CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES };
    held(Dag::new_tiled_mixed_routed(&nodes, &[data], commands, &kernels, &pool, owner).map(|dag| dag.increments()).map_err(Into::into))
}
/// The runtime takes an operation that waits for [`WAITS`] others, and none that waits for one more.
#[cfg(test)]
#[test]
fn an_operation_waits_for_as_many_others_as_the_runtime_takes() {
    use g2cf_exec::{packets::{dag::{Dag, EdmaTransfer}, PacketError, SyncPool}, tpc::Element::U32};
    let commands = Arena::hbm(0x1001_6000_5000_0000, 8 << 20).unwrap().backing();
    let sync = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24).unwrap();
    let mut arena = Arena::hbm(0x1001_6001_0000_0000, 1 << 20).unwrap();
    let [from, to] = [(); 2].map(|_| arena.persistent(128 * CACHE_LINE, CACHE_LINE).unwrap());
    let made = |waits: usize| {
        let line = |of: Span, i: usize| of.subspan(i as u64 * CACHE_LINE, CACHE_LINE).unwrap();
        let copy = |i| Operation::Edma(EdmaTransfer::linear(line(from, i), line(to, i), CACHE_LINE as u32, U32).unwrap());
        let nodes: Vec<_> = (0..=waits).map(|i| Node { op: copy(i), after: (0..if i == waits { waits } else { 0 }).collect() }).collect();
        Dag::new(&nodes, &[from, to], commands, &[], &sync).map(|_| ())
    };
    assert_eq!((made(WAITS), made(WAITS + 1)), (Ok(()), Err(PacketError::Length)));
}
#[cfg(test)]
#[test]
#[ignore = "authenticates the release objects in GAUDIUM_KERNELS"]
fn published_widths_bind_and_authenticate_taps_context_and_readout() -> Result<()> {
    let spec = crate::engine::qwen4::tests::spec_35b();
    let mut cfg = crate::engine::qwen4::tests::drafter_cfg();
    cfg.nvd = NV;
    let short = crate::engine::shared::kv::KV_CHUNK;
    let dir = std::path::PathBuf::from(std::env::var("GAUDIUM_KERNELS")?);
    let mut images = Images::default();
    for (rows, lmax) in [(64, short), (32, short), (8, short), (4, short), (2, short),
                         (2, 1_048_576), (4, 1_048_576), (8, 1_048_576)] {
        let widest = if lmax == short { 64 } else { 8 };
        cfg.plan_context(lmax, 64, true);
        let target = RowsPlan::build_ctx_capped(&spec, rows, lmax, widest)?;
        let plan = DraftPlan::build(&spec, &cfg, Geometry { rows, lmax })?;
        images.audit(&plan, &target, None, Mode::Context, &dir)?;
        images.audit(&plan, &target, None, Mode::Full, &dir)?;
    }
    Ok(())
}
/// Rows that waited go through the same operations as those of a prompt tile, but for the taps, which are in
/// place: a lane's pass reads its own places and writes its own rings. What keeps the rows writes the places
/// and nothing else.
#[cfg(test)]
#[test]
fn a_drafter_reads_the_rows_kept_for_its_lane() -> Result<()> {
    use crate::engine::qwen4::direct::planner::Parts;
    let (spec, ctx) = (crate::engine::qwen4::tests::spec_35b(), crate::engine::shared::kv::KV_CHUNK);
    let mut cfg = crate::engine::qwen4::tests::drafter_cfg();
    cfg.nvd = NV;
    cfg.plan_context(ctx, 64, true);
    let tile = RowsPlan::build_ctx_capped(&spec, KEPT, ctx, 64)?;
    let (one, net) = (&tile.layout, DraftPlan::build(&spec, &cfg, Geometry { rows: KEPT, lmax: ctx })?);
    let within = |all: Span, r: &std::ops::Range<u64>| all.address() <= r.start && r.end <= all.address() + all.bytes();
    for lanes in [2u64, 16, 64] {
        let shared = RowsPlan::build_shared_ctx(&spec, [lanes; 2], 1, ctx, one)?;
        let alone = RowsPlan::build_ctx_capped(&spec, 1, ctx, 64)?;
        // (addresses alone: 64 lanes need more than a card has)
        let mut arena = Arena::hbm(0x1001_6000_0000_0000, 1 << 40)?;
        let mut span = |bytes| arena.persistent(bytes, CACHE_LINE);
        let all = span(one.bytes() + lanes * one.own_bytes())?;
        let (model, own) = (all.subspan(0, one.bytes())?, all.subspan(one.bytes(), lanes * one.own_bytes())?);
        let scratch = span(tile.scratch_bytes.max(shared.scratch_bytes).max(alone.scratch_bytes))?;
        let [weights, whole, places, words] = [net.storage.weights, net.scratch_bytes(Layout::Whole), lanes * KEPT_BYTES, 4 * lanes].map(&mut span);
        let (weights, whole, places, words) = (weights?, whole?, places?, words?);
        let target = tile.bind(model, scratch)?;
        for lane in 0..lanes {
            let taps = places.subspan(lane * KEPT_BYTES, KEPT_BYTES)?;
            let mem = Carve { weights, own: span(net.storage.own())?, whole, taps, seat: Seat::ALONE };
            let [kept, read] = [Mode::Kept, Mode::Context].map(|mode| step(&net, &[(&target, None, mem)], mode));
            let (kept, read) = (kept?, read?);
            assert_eq!((kept.ops.len() + 1, kept.stock), (read.ops.len(), read.stock));
            let mut seen = 0;
            for (i, (work, after)) in kept.ops.iter().enumerate() {
                assert!(after.iter().all(|&j| j < i));
                let [reads, writes] = work.operands();
                assert!(writes.iter().all(|w| within(mem.own, w) || within(whole, w)));
                assert!(reads.iter().all(|r| !within(places, r) || within(taps, r)));
                seen += reads.iter().filter(|r| within(taps, r)).count();
            }
            assert!(seen > 0);
            // (behind its own step, which every lane has in the same scratch)
            let word = words.subspan(0, 4)?;
            let [_, writes] = keeper(&alone.bind_lane(model, own.subspan(lane * one.own_bytes(), one.own_bytes())?, scratch, None)?, word, taps)?.ops[0].0.operands();
            assert!(matches!(&writes[..], [w] if within(taps, w)));
        }
        let bound = shared.bind_lanes(all, Parts::new(own, lanes, one.own_bytes())?, scratch)?;
        let step = keeper(&bound, words, places)?;
        let [reads, writes] = step.ops[0].0.operands();
        assert!(matches!(&writes[..], [w] if within(places, w)) && reads.len() == 6);
        assert!(keeper(&bound, bound.tensor("L19_R_out", false)?.subspan(0, 4 * lanes)?, places).is_err());
    }
    Ok(())
}
#[cfg(test)]
#[test]
#[ignore = "authenticates the release objects in GAUDIUM_KERNELS"]
fn the_kernel_that_keeps_rows_is_the_pinned_one() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var("GAUDIUM_KERNELS")?);
    let mut images = Images::default();
    images.keeper(&dir)?;
    [1, 2, 4, 8, 16, 32, 64].into_iter().try_for_each(|t| images.check(&keep_program(t)?).map(drop))
}
