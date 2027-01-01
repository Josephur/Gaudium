//! Lower the actual target/verify graph. A step swaps recurrent banks
//! only after its last synchronous drain.
mod bill;
pub(super) mod experts;
#[cfg(test)]
pub(super) mod host;
#[cfg(test)]
pub(super) use experts::ROUTE_ARENA;
#[cfg(test)]
mod identity;
mod list;
mod order;
pub(super) mod pages;
pub(super) mod sites;
pub(super) mod stagger;
mod tables;
pub(super) mod tall;
pub(super) mod whole;
mod windows;
mod z_split;
use super::{
    abi::{self, Bound, Program, Slot, Texts},
    layout::{Views, PACK_BOUNDS, PACK_POS},
    product::{Dense, Format, Input},
    sides, Result,
};
use super::{geometry::Geometry, CastShape, DRAFT_PREFIX};
use crate::engine::{direct_fp8, direct_gdn::{self, graph::{GDN_ONE, GDN_ONE_FP8, GDN_ONE_SIDES, GDN_ONE_SIDES_FP8, GDN_ONE_SIDES_FP8_SCALED}}, direct_pages::joint};
use crate::graph::{DataType as Ty, GraphBuilder, NodeId, NodeIoView, TensorId, TensorView};
use g2cf_exec::{
    arena::Span,
    kernel::Kernel,
    packets::{dag::{CompactTrain, Node, Operation}, PacketError},
    runtime::dag::{DagBinder, DagSession, PreparedDag, RunReport, StagedKernel},
    tpc::{
        native::quant::{Operation as Quant, Plan},
        Authenticated, Cache, Element, IndexSpace, Operand, Tensor,
    },
};
use crate::engine::direct_list::Infer;
pub(super) use bill::{bill, Bill};
pub(super) use tables::Tables;
use order::GateOrder;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};
use crate::engine::direct_windows::{Order, Stager, Windows};
use windows::cast_text;

pub(super) struct Library {
    pub(super) texts: Texts,
    order: Order,
    windows: Windows,
    casts: BTreeMap<u32, (Plan, Vec<u8>)>,
    routes: experts::Routes,
}
pub(super) struct Ready<'a> {
    pub(super) texts: Bound<'a>,
    casts: BTreeMap<u32, (Authenticated<'a>, StagedKernel)>,
}
impl Library {
    pub(super) fn new() -> Self {
        Self {
            texts: Texts::new(),
            order: Order::default(),
            windows: Windows::default(),
            casts: BTreeMap::new(),
            routes: experts::Routes::default(),
        }
    }
    /// Where the experts' route words of every program lie.
    pub(super) fn route_into(&mut self, routes: experts::Routes) {
        self.routes = routes;
    }
    /// Lowers without kernel objects: a program is taken as its contract states it.
    pub(super) fn unread() -> Self {
        let mut lib = Self::new();
        lib.texts.unread = true;
        lib
    }
    // Keep the packing profile of the original full and early programs.
    // Alternative context lengths reuse those kernels. Giving every
    // alternative another vote changes window layout for all requests.
    pub(super) fn alternative<T>(
        &mut self,
        lower: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let n = self.order.programs();
        let result = lower(self);
        self.order.keep(n);
        result
    }
    pub(super) fn cast(&mut self, lanes: u32) -> Result<()> {
        if let std::collections::btree_map::Entry::Vacant(e) = self.casts.entry(lanes) {
            e.insert(crate::engine::direct_fp8::cast_kernel(lanes)?);
        }
        Ok(())
    }
    pub(super) fn stage(&mut self, s: &mut DagSession) -> Result<Ready<'_>> {
        self.windows = self.pack_windows()?;
        let mut stager = Stager::new(&self.windows);
        let texts = self.texts.stage(|text, k| stager.stage(s, text, k))?;
        let mut casts = BTreeMap::new();
        for (&lanes, (p, code)) in &self.casts {
            let (h, k) = stager.stage(s, cast_text(code), p.authenticate(Kernel::binary(code)?)?)?;
            casts.insert(lanes, (k, h));
        }
        Ok(Ready { texts, casts })
    }
}
pub(super) enum Call {
    Project(Operation),
    Cast(u32, IndexSpace, [Tensor; 3]),
    Kernel(Slot, Vec<Tensor>),
    /// A program of an expert pass (a slot of `Texts::load_pinned`), its operands and scalars.
    Expert(Slot, Vec<Tensor>, Vec<u32>),
    /// A routed product of an expert pass and its descriptors.
    Routed(CompactTrain, u32),
    /// The place of a call of an expert pass that will have this many routed descriptors
    /// (`experts::place` fills it).
    Waiting(u32),
}
/// Binds the calls of a program: on a session with its staged kernels, or in a host check.
pub(super) trait Bind: Infer {
    fn work(&self, call: &Call) -> Result<Operation>;
}
pub(super) struct Card<'a, 'b>(pub(super) &'a DagBinder<'b>, pub(super) &'a Ready<'b>);
impl Ready<'_> {
    /// The cast of `lanes`-wide vectors, one of those the library had when it was staged.
    pub(super) fn cast(&self, b: &DagBinder<'_>, lanes: u32, space: IndexSpace, io: &[Tensor; 3]) -> Result<Operation> {
        let (k, h) = self.casts.get(&lanes).ok_or("unbound cast")?;
        Ok(Operation::Tpc(b.tpc_launch(*h, k, io, &[], space, Cache::Prefetch)?))
    }
}
impl Infer for Card<'_, '_> {
    fn infer(&self, nodes: Vec<Node>, reuse: &[Span]) -> Result<Vec<Node>> {
        self.0.infer(nodes, reuse)
    }
}
impl Bind for Card<'_, '_> {
    fn work(&self, call: &Call) -> Result<Operation> {
        let Self(b, lib) = self;
        Ok(match call {
            Call::Project(op) => op.clone(),
            Call::Cast(l, g, io) => lib.cast(b, *l, *g, io)?,
            Call::Kernel(i, io) => Operation::Tpc(lib.texts.launch(b, *i, io)?),
            Call::Expert(i, io, scalars) => Operation::Tpc(lib.texts.launch_pinned(b, *i, io, scalars)?),
            Call::Routed(train, _) => Operation::CompactMme(train.clone()),
            Call::Waiting(_) => return Err("an expert pass that was not placed".into()),
        })
    }
}
impl Call {
    /// Descriptors whose expert the firmware takes from a route word.
    fn routed(&self) -> u32 {
        match self {
            Self::Routed(_, n) | Self::Waiting(n) => *n,
            _ => 0,
        }
    }
    fn label(&self, texts: &Bound<'_>) -> String {
        match self {
            Self::Project(op) => {
                let kind = match op {
                    Operation::DenseF32(_) => "dense",
                    Operation::Gemm(_) => "gemm",
                    Operation::Fp32(_) => "fp32",
                    _ => "other",
                };
                format!("{kind} of {} tiles", self.tiles())
            }
            Self::Cast(lanes, ..) => format!("cast{lanes}"),
            Self::Kernel(slot, _) => texts.programs[*slot].file.trim_end_matches(".o").trim_end_matches("_gaudi2").into(),
            Self::Expert(slot, ..) => texts.pinned_files[*slot].trim_end_matches(".o").trim_end_matches("_gaudi2").into(),
            Self::Routed(_, n) | Self::Waiting(n) => format!("routed{n}"),
        }
    }
    /// Descriptors with their own addresses.
    fn tiles(&self) -> u32 {
        match self {
            Self::Project(Operation::DenseF32(m)) => m.tile_count(),
            Self::Project(Operation::Gemm(g)) => g.tile_count(),
            Self::Project(Operation::Fp32(g)) => g.tile_count(),
            _ => 0,
        }
    }
}
struct Arg<'a> {
    elem: Operand,
    dims: Vec<u32>,
    span: Span,
    name: &'a str,
}
fn element(g: &GraphBuilder, v: &TensorView<'_>) -> Result<Element> {
    Ok(match g.tensor_dtype(TensorId(v.id)) {
        Ty::Bf16 => Element::Bf16,
        Ty::Float => Element::F32,
        Ty::Int32 => Element::I32,
        Ty::Fp8_143 => Element::Fp8_143,
        _ => return Err(format!("invalid element {}", v.name).into()),
    })
}
// TODO(proof #1217): a call takes the one catalog program whose signature it meets; when
// one without extent dimensions and others with them meet it, the one without them. Only where
// none is listed, its rule gives the program for the call's own shapes.
fn match_program(id: &str, params: &[u32], args: &[Arg<'_>]) -> Result<Program> {
    let own: Vec<_> = args.iter().map(|a| (a.elem, &a.dims[..])).collect();
    find_program(id, params, &own)?.ok_or_else(|| {
        format!(
            "unqualified {id} {params:?} {:?}",
            args.iter()
                .map(|x| (x.name, x.elem, &x.dims))
                .collect::<Vec<_>>()
        )
        .into()
    })
}
/// [`match_program`] for operands of these kinds and sizes.
pub(super) fn contract(id: &str, params: &[u32], args: &[(Operand, &[u32])]) -> Result<Program> {
    find_program(id, params, args)?.ok_or_else(|| format!("unqualified {id} {params:?} {args:?}").into())
}
fn find_program(id: &str, params: &[u32], args: &[(Operand, &[u32])]) -> Result<Option<Program>> {
    let found: Vec<_> = super::catalog::entries()
        .chain(super::sampler::entries())
        .filter(|e| {
            e.guid == id
                && e.params == params
                && e.program.sig.ops.len() == args.len()
                && args
                    .iter()
                    .zip(e.program.sig.ops.iter().zip(e.program.sig.dims))
                    .all(|(a, (&op, dims))| a.0 == op && crate::engine::direct_abi::dims_match(dims, a.1))
        })
        .map(|e| e.program)
        .collect();
    if let Some(p) = sole(&found, |p| p.sig.dims.iter().all(|d| crate::engine::direct_abi::fixed(d))) {
        return Ok(Some(p));
    }
    if found.is_empty() {
        return Ok(super::catalog::made::made(id, params, args)?);
    }
    Ok(None)
}
/// The one of `found`, or else the one of them that is `exact`.
fn sole<T: Copy>(found: &[T], exact: impl Fn(&T) -> bool) -> Option<T> {
    match found {
        [one] => Some(*one),
        _ => {
            let mut exact = found.iter().filter(|p| exact(p));
            exact.next().filter(|_| exact.next().is_none()).copied()
        }
    }
}
/// Row-split pipelining of 512-row paged FP8 prompt tiles (on by default).
/// `GAUDIUM_DIRECT_ROW_SPLIT=0` keeps every row-wise step whole.
///
/// The recurrence output norm and gate, the projections after attention or
/// the recurrence, the SwiGLU block and the fused residual norms are
/// row-wise. Each one is issued as two 256-row
/// halves on disjoint row ranges, so the inferred tensor edges let the TPC
/// work of one half run under the MME work of the other. Every row is
/// computed by the same kernel and the same panel walk as before, so the
/// stored values do not change. The Direct worker receives this setting.
/// Calls of the shortest list-scheduled section of one 512-row tile.
const LIST_MIN: usize = 16;
/// Reissue every call of each 512-row DeltaNet layer section in the
/// order a list schedule of estimated durations expects to finish first.
/// Engines still run their own calls in issue order and the SDK must infer
/// exactly the same dependencies, so every stored value is unchanged.
/// Measured 3.4 to 3.7% faster at 8K and 32K. On by default;
/// `GAUDIUM_DIRECT_LIST_ORDER=0` restores the fixed order. The Direct
/// worker receives this setting.
pub(super) fn list_order() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("GAUDIUM_DIRECT_LIST_ORDER")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    })
}

pub(super) fn row_split() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("GAUDIUM_DIRECT_ROW_SPLIT")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    })
}

/// A 512-row FP8 prompt tile, paged or of packed texts, whose row-wise steps are halved. No
/// product of 512 FP8 rows is qualified for every size a packed tile runs, so it is always halved.
fn halves(v: &Views<'_>) -> bool {
    let paged = v.layout.long() && v.attention == super::commands::Attention::Full;
    v.t == 512 && (v.packed || row_split() && paged)
}

/// The `h`-th 256-row half of every operand whose last dimension is the tile's rows. Other operands
/// (per-column tables and scalars) are shared by both halves.
fn half_args<'b>(args: &[Arg<'b>], t: u32, h: u64) -> Result<Vec<Arg<'b>>> {
    args.iter()
        .map(|a| {
            if a.dims.len() >= 2 && a.dims.last() == Some(&t) {
                let bytes = a.span.bytes() / 2;
                if a.span.bytes() % 2 != 0 || bytes % 128 != 0 {
                    return Err(format!("unaligned row half of {}", a.name).into());
                }
                Ok(Arg {
                    elem: a.elem,
                    dims: [&a.dims[..a.dims.len() - 1], &[t / 2]].concat(),
                    span: a.span.subspan(h * bytes, bytes)?,
                    name: a.name,
                })
            } else {
                Ok(Arg {
                    elem: a.elem,
                    dims: a.dims.clone(),
                    span: a.span,
                    name: a.name,
                })
            }
        })
        .collect()
}

struct Lower<'a> {
    g: &'a GraphBuilder,
    lib: &'a mut Library,
    dir: &'a Path,
    v: Views<'a>,
    split: z_split::Bindings,
    calls: Vec<Call>,
    /// The FP8 products whose reader applies their scale, by the number of their result, and those that are lowered:
    /// the raw product and the scale of each channel.
    folds: BTreeSet<usize>,
    folded: BTreeMap<usize, (Span, Span)>,
    /// Dependencies of the calls that neither the graph nor the SDK states, and the places in SRAM
    /// for the scores and probabilities of a whole step's attention, which wait for them.
    edges: Vec<(usize, usize)>,
    slots: Option<joint::Slots>,
    /// The expert passes of the program, whose calls wait for their section's route words.
    experts: Vec<experts::Waiting>,
}
/// The FP8 products of a step of a few rows whose scale per channel the kernels behind them apply themselves, by their result:
/// those that only a sum with its FP8 norm reads, and the projections that only a recurrent layer reads, queries to gate: its one
/// launch, or of more rows the convolution and the output norm. It saves a launch behind each of these products, and all of them
/// multiply in BF16 before anything else. The sum of the steered layer runs twice (`steered_add_norm`) and keeps its plain product.
fn folds(nodes: &[NodeIoView<'_>], counts: &BTreeMap<usize, usize>, v: &Views<'_>, split: &z_split::Bindings) -> BTreeSet<usize> {
    if v.t > 16 || v.local.is_some() {
        return BTreeSet::new();
    }
    let steered = v.layout.steer_layer.map(|l| format!("L{l}_out"));
    let products = nodes.iter().enumerate().filter(|(_, n)| n.guid == "fp8_gemm_bf16");
    let folded = products.filter_map(|(i, n)| {
        let y = n.outputs.first()?;
        let j = i + 1 + nodes[i + 1..].iter().position(|r| r.inputs.iter().any(|x| x.id == y.id))?;
        let reader = &nodes[j];
        let reads = reader.inputs.iter().filter(|x| x.id == y.id && x.dims == y.dims).count();
        let at = |i: usize| reader.inputs.get(i).is_some_and(|x| x.id == y.id);
        let projection = at(0) && y.dims.first() == Some(&16384) && v.whole.is_some() && !split.ids.contains(&y.id);
        let fp8 = |j: usize| nodes.get(j + 1).is_some_and(|c| c.guid == "convert_to_fp8_bf16");
        let one = projection && reader.guid == GDN_ONE && reads == 2 && fp8(j);
        let norm = || Some(j + 1 + nodes[j + 1..].iter().position(|r| r.inputs.iter().any(|x| x.id == y.id))?);
        let two = projection
            && reader.guid == "gaudium_gdn_prep"
            && reads == 1
            && counts.get(&y.id) == Some(&2)
            && norm().is_some_and(|p| nodes[p].guid == "gaudium_gdn_post" && nodes[p].inputs.get(1).is_some_and(|x| x.id == y.id && x.dims == y.dims) && fp8(p));
        // (the residual comes first)
        let sum = reader.guid == "gaudium_fused_add_norm_fp8" && at(1) && reads == 1 && reader.outputs.first().map(|o| o.name) != steered.as_deref();
        (two || counts.get(&y.id) == Some(&reads) && (one || sum)).then_some(y.id)
    });
    folded.collect()
}
impl Lower<'_> {
    // TODO(proof #1217): a fused quantizer only consumes the two
    // bare products of this layer. All replaced BF16 temporaries must be
    // private to this chain. Preserve the original rounding after each op.
    /// A 512-row paged FP8 prompt tile whose row-wise steps can be halved.
    fn halves(&self) -> bool {
        halves(&self.v)
    }
    /// A halved tile whose recurrent layers project their queries, keys, values and gate as two
    /// 256-row halves, so the vector cores scale rows 0..256 under the product of rows 256..512.
    fn front_halves(&self) -> bool {
        self.halves() && self.v.layout.geom.halved_front()
    }
    /// Whether `n` starts the next program of a wide tile that routes experts. The matrix engines
    /// take the recurrence of such a tile as batched products, which the SDK keeps out of a program
    /// with experts. A recurrent layer stays whole from its projection on (`order::schedule_gates`).
    // TODO(proof #1217): no program holds both batched products and routed experts.
    fn other_pipeline(&self, n: &NodeIoView<'_>) -> bool {
        if u64::from(self.v.t) < direct_gdn::WIDE || self.v.layout.geom.experts == 0 {
            return false;
        }
        match n.guid {
            crate::engine::direct_experts::NODE => self.calls.iter().any(|c| matches!(c, Call::Project(Operation::DenseF32(_)))),
            _ => n.name.ends_with("_qkvz_gemm") && self.calls.iter().any(|c| matches!(c, Call::Waiting(_))),
        }
    }
    /// The recurrence of a tile of whole chunks: a node of the graph, many calls of a program.
    fn chunks(&mut self, n: &NodeIoView<'_>) -> Result<()> {
        let (inputs, outputs) = (&n.inputs, &n.outputs);
        // (a tile that may be padded: the count of its rows, and where those of the last chunk go)
        let padded = u64::from(self.v.t) < direct_gdn::FULL;
        let (extra, more) = if padded { (1, 2) } else { (0, 0) };
        let floats = inputs.iter().take(7).chain(outputs).all(|v| element(self.g, v).ok() == Some(Element::F32));
        if (inputs.len(), outputs.len()) != (7 + extra, 3 + more) || !floats {
            return Err(format!("unexpected operands of {}", n.name).into());
        }
        let [keys, values] = self.v.layout.geom.recurrence.map(|n| n as u32);
        let tile = direct_gdn::Tile::new(keys, values / keys.max(1), self.v.t)?.apart();
        let [kq, of_key, k, v, eg, beta, from] = <[Span; 7]>::try_from(inputs[..7].iter().map(|x| self.v.tensor(x)).collect::<Result<Vec<_>>>()?).map_err(|_| "recurrence arity")?;
        let [to, o, work] = <[Span; 3]>::try_from(outputs[..3].iter().map(|x| self.v.tensor(x)).collect::<Result<Vec<_>>>()?).map_err(|_| "recurrence arity")?;
        let end = if padded { Some(direct_gdn::End { slot: self.v.tensor(&inputs[7])?, keys: self.v.tensor(&outputs[3])?, rows: self.v.tensor(&outputs[4])? }) } else { None };
        let layer = direct_gdn::Layer { kq, of_key, k, v, eg, beta, from, to, o, end };
        for step in tile.lower(&layer, work)? {
            self.calls.push(match step {
                direct_gdn::Step::Product(op) => Call::Project(op),
                direct_gdn::Step::Kernel(p, args, scalars) => Call::Expert(self.lib.texts.load_pinned(p, None, self.dir)?, args, scalars),
            });
        }
        Ok(())
    }
    /// Emit the products of one 256-row half of a 512-row FP8 projection.
    fn half_gemm(&mut self, d: Dense, a: Span, b: Span, raw: Span, h: u64) -> Result<()> {
        let input_bytes = match d.kind {
            Format::Quant => 1,
            Format::Bf16 => 2,
            _ => 0,
        };
        if input_bytes == 0 || d.m != 512 || d.batches != 1 {
            return Err(format!("unsplittable projection {d:?}").into());
        }
        let half = Dense { m: 256, ..d };
        let rows_in = input_bytes * 256 * u64::from(d.k);
        let rows_out = 2 * 256 * u64::from(d.n);
        if a.bytes() != 2 * rows_in || raw.bytes() != 2 * rows_out {
            return Err(format!("unexpected split projection buffers {d:?}").into());
        }
        // A half of an SRAM activation stays in SRAM, with the same panel walk.
        let input = if self.v.local.is_some_and(|s| s.area_contains(a)) {
            Input::Sram
        } else {
            Input::PagedHalf
        };
        let ops = half
            .for_location(
                [a.subspan(h * rows_in, rows_in)?, b, raw.subspan(h * rows_out, rows_out)?],
                self.v.keys(),
                input,
            )
            .map_err(|e| format!("{half:?} half {h}: {e}"))?;
        self.calls.extend(ops.into_iter().map(Call::Project));
        Ok(())
    }
    /// The SwiGLU block of a 512-row tile as two interleaved 256-row halves:
    /// gate, up and SwiGLU of rows 0..256, then the same for rows 256..512.
    fn swiglu_halves(
        &mut self,
        group: &[NodeIoView<'_>],
        counts: &BTreeMap<usize, usize>,
        params: &[u32],
    ) -> Result<()> {
        let (hidden, inter) = (self.v.layout.geom.hidden, self.v.layout.geom.inter);
        let mut gemms = vec![];
        for item in &group[..2] {
            let ([x, w, scales @ ..], [y]) = (item.inputs.as_slice(), item.outputs.as_slice())
            else {
                return Err("projection arity".into());
            };
            let (k, m, batches) = shape(x)?;
            let (cols, r, count) = shape(y)?;
            if item.guid != "fp8_gemm_bf16"
                || params != [256, 0]
                || scales.len() != 2
                || element(self.g, x)? != Element::Fp8_143
                || element(self.g, w)? != Element::Fp8_143
                || element(self.g, y)? != Element::Bf16
                || (u64::from(k), u64::from(cols), m, r, batches, count) != (hidden, inter, 512, 512, 1, 1)
                || shape(w)? != (k, cols, 1)
            {
                return Err(format!("unsplittable SwiGLU projection {}", item.name).into());
            }
            let d = Dense {
                kind: Format::Quant,
                m,
                k,
                n: cols,
                batches,
            };
            let raw = self.v.part(&format!("#raw.{}", y.name), y.bytes)?;
            gemms.push((d, self.v.tensor(x)?, self.v.tensor(w)?, raw));
        }
        let args = self.swiglu_args(group, counts)?;
        for h in 0..2 {
            for &(d, a, b, raw) in &gemms {
                self.half_gemm(d, a, b, raw, h)?;
            }
            let half = half_args(&args, 512, h)?;
            self.kernel("direct_scaled_swiglu", &[], &half)?;
        }
        Ok(())
    }
    fn swiglu(&mut self, group: &[NodeIoView<'_>], counts: &BTreeMap<usize, usize>) -> Result<()> {
        let args = self.swiglu_args(group, counts)?;
        self.kernel("direct_scaled_swiglu", &[], &args)
    }
    fn swiglu_args<'n>(
        &self,
        group: &[NodeIoView<'n>],
        counts: &BTreeMap<usize, usize>,
    ) -> Result<Vec<Arg<'n>>> {
        let [gate, up, silu, mul, cast] = group else {
            return Err("short swiglu group".into());
        };
        let t = self.v.t;
        let width = u32::try_from(self.v.layout.geom.inter)?;
        let ([g], [u], [a], [m], [out]) = (
            gate.outputs.as_slice(),
            up.outputs.as_slice(),
            silu.outputs.as_slice(),
            mul.outputs.as_slice(),
            cast.outputs.as_slice(),
        ) else {
            return Err("unexpected swiglu outputs".into());
        };
        let ([gi], [p, q], [x, cs]) = (
            silu.inputs.as_slice(),
            mul.inputs.as_slice(),
            cast.inputs.as_slice(),
        ) else {
            return Err("unexpected swiglu inputs".into());
        };
        if gi.id != g.id
            || p.id != a.id
            || q.id != u.id
            || x.id != m.id
            || [g, u, a, m].iter().any(|v| {
                counts.get(&v.id) != Some(&1)
                    || element(self.g, v).ok() != Some(Element::Bf16)
                    || shape(v).ok() != Some((width, t, 1))
            })
            || element(self.g, cs)? != Element::F32
            || cs.dims != [1]
            || element(self.g, out)? != Element::Fp8_143
            || shape(out)? != (width, t, 1)
        {
            return Err(format!("changed swiglu geometry at {}", gate.name).into());
        }
        let span_g = self.v.part(&format!("#raw.{}", g.name), g.bytes)?;
        let span_u = self.v.part(&format!("#raw.{}", u.name), u.bytes)?;
        let mut args = Vec::new();
        for (span, dims, name) in [
            (span_g, vec![width, t], "gate"),
            (span_u, vec![width, t], "up"),
            (
                self.v.resolve(&direct_fp8::table_name(gate.inputs[1].name))?,
                vec![width],
                "gs",
            ),
            (
                self.v.resolve(&direct_fp8::table_name(up.inputs[1].name))?,
                vec![width],
                "us",
            ),
            (
                self.v.resolve(&direct_fp8::cast_name(cs.name))?,
                vec![CastShape::of(t, width)?.lanes],
                "cast",
            ),
        ] {
            args.push(Arg {
                elem: Operand::Input(Element::Bf16),
                dims,
                span,
                name,
            });
        }
        args.push(Arg {
            elem: Operand::Output(Element::Fp8_143),
            dims: vec![width, t],
            span: self.v.tensor(out)?,
            name: out.name,
        });
        Ok(args)
    }

    fn kernel(&mut self, id: &str, params: &[u32], args: &[Arg<'_>]) -> Result<()> {
        let p = match_program(id, params, args)?;
        let slot = self.lib.texts.load(p, self.dir)?;
        let tensors = p.args(&args.iter().map(|a| a.span).collect::<Vec<_>>())?;
        self.calls.push(Call::Kernel(slot, tensors));
        Ok(())
    }
    /// An input of the packed programs: `words` of every row of the tile.
    fn pack_input(&self, name: &'static str, words: u32) -> Result<Arg<'static>> {
        let t = self.v.t;
        let dims = if words == 1 { vec![t] } else { vec![words, t] };
        let span = self.v.part(name, u64::from(words * t) * 4)?;
        Ok(Arg { elem: Operand::Input(Element::I32), dims, span, name })
    }
    /// The attention prep of a tile of packed texts: a row's position comes from its own text, its
    /// key and value go to the tile's row of the first page, and the rest of the view is zeroed.
    // TODO(proof #1217): the page is private to the tile while it runs: it writes every
    // key the tile's scores read, so no key of an earlier text is ever read.
    fn packed_prep(&mut self, guid: &str, mut args: Vec<Arg<'_>>) -> Result<()> {
        let keys = self.v.keys();
        if guid != "gaudium_attn128_prep" || self.v.layout.kv8() || self.v.t > keys || args.len() != 11 || args[7].name != "cursor" {
            return Err(format!("no packed form of {guid} for {} rows", self.v.t).into());
        }
        args[7] = self.pack_input(PACK_POS, 1)?;
        self.kernel("gaudium_attn128_prep_pack", &[keys], &args)
    }
    /// The probabilities of a tile of packed texts, by one launch for every two K/V heads: those of
    /// the first heads run while the matrix engines still score the last ones.
    // TODO(proof #1217): the launches cover every K/V head once, each with its own part of
    // the scores, the probabilities and the statistics.
    fn packed_softmax(&mut self, params: &[u32], args: &[Arg<'_>]) -> Result<()> {
        let heads = args[0].dims[2];
        let launches = if heads.is_multiple_of(2) { heads / 2 } else { 1 };
        for i in 0..launches {
            let mut own = vec![];
            for a in args {
                let mut part = Arg { elem: a.elem, dims: a.dims.clone(), span: a.span, name: a.name };
                if a.name != PACK_BOUNDS {
                    *part.dims.last_mut().ok_or("an operand without heads")? /= launches;
                    let bytes = a.span.bytes() / u64::from(launches);
                    part.span = a.span.subspan(u64::from(i) * bytes, bytes)?;
                }
                own.push(part);
            }
            self.kernel("gaudium_attn_softmax_pack", params, &own)?;
        }
        Ok(())
    }
    fn ordinary(&mut self, n: &NodeIoView<'_>, params: &[u32]) -> Result<()> {
        let mut args = vec![];
        let cast = n.guid == "cast_bf16_to_f32";
        let flat = cast || matches!(n.guid, "mult_fwd_bf16" | "silu_fwd_bf16" | "add_fwd_bf16");
        for (i, v) in n.inputs.iter().chain(&n.outputs).enumerate() {
            if n.guid == "rms_norm_fwd_bf16"
                && i == 3
                && n.outputs.len() == 2
                && n.inputs.len() == 2
            {
                if !v.name.ends_with("_ir")
                    || v.dims != [1, n.inputs[0].dims[1]]
                    || element(self.g, v)? != Element::F32
                {
                    return Err("unexpected normalization statistic".into());
                }
                continue;
            }
            let el = element(self.g, v)?;
            let elem = if i < n.inputs.len() {
                Operand::Input(el)
            } else {
                Operand::Output(el)
            };
            let dims = if flat {
                if v.dims != n.inputs[0].dims || el != if cast && i == 1 { Element::F32 } else { Element::Bf16 } {
                    return Err("invalid flat node".into());
                }
                vec![(v.bytes / el.bytes()).try_into()?]
            } else {
                dimensions(v)?
            };
            let span = if i < n.inputs.len()
                && self
                    .v
                    .layout
                    .steer_layer
                    .is_some_and(|sl| v.name == format!("L{sl}_out"))
            {
                self.v.part(super::layout::STEER_OUT, v.bytes)?
            } else {
                self.v.tensor(v)?
            };
            args.push(Arg {
                elem,
                dims,
                span,
                name: v.name,
            });
        }
        let packed = self.v.packed;
        if matches!(n.guid, "gaudium_attn_prep" | "gaudium_attn128_prep") && super::layout::layer(n.name).is_some() {
            return if packed { self.packed_prep(n.guid, args) } else { self.front(n.name, args) };
        }
        self.split.view(n, &mut args, self.v.t)?;
        // The scale of an FP8 product that this node applies itself, on the raw product.
        // TODO(proof #1217): every reader of a folded product applies its scale once (`folds`).
        let mut scale = None;
        if let Some((x, &(raw, table))) = n.inputs.iter().take(2).find_map(|x| Some((x, self.folded.get(&x.id)?))) {
            for (a, v) in args.iter_mut().zip(&n.inputs).filter(|(_, v)| v.id == x.id) {
                if a.span.bytes() != raw.bytes() {
                    return Err(format!("{} reads a part of a folded product", v.name).into());
                }
                a.span = raw;
            }
            let arg = Arg { elem: Operand::Input(Element::Bf16), dims: vec![(table.bytes() / 2).try_into()?], span: table, name: "scales" };
            if n.guid == "gaudium_fused_add_norm_fp8" {
                args.insert(4, arg);
                return self.kernel("gaudium_fused_add_norm_fp8_scaled", params, &args);
            }
            if n.guid == "gaudium_gdn_post_fp8" {
                args.insert(4, arg);
                return self.kernel("gaudium_gdn_post_fp8_scaled", params, &args);
            }
            scale = Some(arg);
        }
        if matches!(n.guid, "gaudium_gdn_prep" | GDN_ONE | GDN_ONE_FP8) && self.v.whole.is_some() {
            return self.either_side(n, params, args, scale);
        }
        // The target input norm consumes the pre-rounded coefficient (an offset weight) or the
        // weight itself. Drafter RMS norms consume their original, unbiased weights.
        if n.guid == "rms_norm_fwd_bf16" && (n.name == "L0_h_norm" || params.last() == Some(&256)) {
            if n.name != "L0_h_norm"
                || !matches!(params, [1, eps, 0, 0, 0, 0, 0, 0, 0 | 256] if *eps == 1e-6f32.to_bits())
                || args.len() != 3
                || args[1].name != "L0_w_in"
                || args[0].name != "x0"
                || args[2].name != "L0_h"
            {
                return Err("unqualified input RMS norm".into());
            }
        }
        if self.v.shortlist && n.guid == "gaudium_df_topk1" {
            // TODO(proof #1217): the top-k reader and its only producer
            // have the same tight row stride, including the final proposal.
            let rows = self.v.layout.geom.draft_rows;
            let arg = args.first_mut().ok_or("missing proposal logits")?;
            if arg.name != "blk_logits" || arg.dims != [self.v.layout.vocab(), rows] || n.name != "blk_topk1" {
                return Err("unexpected draft readout".into());
            }
            arg.dims[0] = DRAFT_PREFIX;
            arg.span = arg.span.subspan(0, 2 * u64::from(rows) * u64::from(DRAFT_PREFIX))?;
        }
        if self.v.attention != super::commands::Attention::Full
            && n.guid == "gaudium_attn_softmax_chunk"
        {
            let width = self.v.keys();
            for i in [0, 2] {
                let a = &mut args[i];
                if a.dims[0] != 4096 || u64::from(a.dims[2]) != self.v.layout.geom.kv_heads {
                    return Err("unexpected softmax shape".into());
                }
                a.dims[0] = width;
                a.span = a
                    .span
                    .subspan(0, a.span.bytes() / 4096 * u64::from(width))?;
            }
            if packed {
                // the rows each row attends to, in place of the cursor all of them count from
                args[1] = self.pack_input(PACK_BOUNDS, 2)?;
                return self.packed_softmax(params, &args);
            }
        }
        // Activation steering hook (strict SSA: zero extra ops when steer_layer is None):
        // At the steered layer's residual+norm node (or plain add), compute the unsteered residual
        // into `L{sl}_out` (preserving it intact for NIC taps and GAUDIUM_STEER_VERIFY=1), apply
        // `gaudium_steer` into `#steer_out`, then re-run the exact same fused add+norm with
        // `#steer_zeros` to produce the steered `next_h` (and `next_h_f8` if FP8).
        if let Some(sl) = self.v.layout.steer_layer {
            let target_out = format!("L{sl}_out");
            if n.outputs.first().is_some_and(|o| o.name == target_out) {
                if matches!(n.guid, "gaudium_fused_add_norm" | "gaudium_fused_add_norm_fp8") {
                    return self.steered_add_norm(n.guid, params, &args);
                }
                if n.guid == "add_fwd_bf16" {
                    let h = u32::try_from(self.v.layout.geom.hidden)?;
                    let t = self.v.t;
                    let bytes = u64::from(h) * u64::from(t) * 2;
                    let pre = args.last().ok_or("missing add output")?.span;
                    self.kernel(n.guid, params, &args)?;
                    let steer_r = self.v.part(super::layout::STEER_R, u64::from(h) * 4)?;
                    let steer_dose = self.v.part(super::layout::STEER_DOSE, crate::engine::direct_steer::DOSE_CELL_BYTES)?;
                    let steer_out = self.v.part(super::layout::STEER_OUT, bytes)?;
                    return self.kernel(
                        "gaudium_steer",
                        &[1],
                        &[
                            Arg { elem: Operand::Input(Element::Bf16), dims: vec![h, t], span: pre, name: "steer_in" },
                            Arg { elem: Operand::Input(Element::F32), dims: vec![h], span: steer_r, name: "steer_r" },
                            Arg { elem: Operand::Input(Element::F32), dims: vec![crate::engine::direct_steer::DOSE_ELEMS as u32, 1], span: steer_dose, name: "steer_dose" },
                            Arg { elem: Operand::Output(Element::Bf16), dims: vec![h, t], span: steer_out, name: "steer_out" },
                        ],
                    );
                }
            }
        }
        let half: Option<&[u32]> = match n.guid {
            "gaudium_fused_add_norm_fp8" if params == [512] => Some(&[256]),
            "gaudium_gdn_post" | "gaudium_gdn_post_fp8" if self.v.t == 512 => Some(params),
            _ => None,
        };
        if let Some(params) = half.filter(|_| if n.guid.starts_with("gaudium_gdn") { self.front_halves() } else { self.halves() }) {
            for h in 0..2 {
                self.kernel(n.guid, params, &half_args(&args, 512, h)?)?;
            }
            return Ok(());
        }
        self.kernel(n.guid, params, &args)
    }
    /// The convolution of a recurrent layer in a whole step: with both sides of the kept rows, and the
    /// word that says which row of which side it goes on behind, in place of the side read and the
    /// side written. The step is then the same program in either direction.
    // TODO(proof #1217): the operand is exactly the side the step would read and the one it
    // would write, and no other call of the program has a byte of it.
    fn either_side<'n>(&mut self, n: &NodeIoView<'_>, params: &[u32], mut args: Vec<Arg<'n>>, scale: Option<Arg<'n>>) -> Result<()> {
        let name = n.name;
        let layer = super::layout::layer(name).ok_or("a convolution without a layer")?;
        let (both, rows) = sides::span(self.v.layout, self.v.slab, layer)?;
        // (without a bias; one row keeps its state behind the last row, in the launch of its whole layer, a drafted step
        // behind each)
        let to = match (n.guid, self.v.t, params, args.len()) {
            (GDN_ONE | GDN_ONE_FP8, 1, [], len @ (15 | 16)) => len - 5,
            ("gaudium_gdn_prep", 8 | 16, [18], 10) => 9,
            _ => return Err(format!("no whole step has the convolution {name} {params:?}").into()),
        };
        let (from, to) = (&args[2], &args[to]);
        let side = both.bytes() / 2;
        let at = |second: bool| both.address() + u64::from(second) * side;
        if from.span.address() != at(self.v.odd) || to.span.address() != at(!self.v.odd) || from.span.bytes().max(to.span.bytes()) > side {
            return Err(format!("{name} is not between the sides of its layer").into());
        }
        let word = Arg { elem: Operand::Input(Element::I32), dims: vec![1], span: self.v.part(sides::KEPT_ROW, 4)?, name: sides::KEPT_ROW };
        let kept = Arg { elem: Operand::Output(Element::F32), dims: vec![args[1].dims[0], 3, 2 * rows], span: both, name: "cs" };
        let guid = match n.guid { GDN_ONE => GDN_ONE_SIDES, GDN_ONE_FP8 => GDN_ONE_SIDES_FP8, _ => "gaudium_gdn_prep_sides" };
        if self.v.t == 1 {
            let at = args.len() - 5;
            args[at] = kept;
            args.splice(2..4, [word]);
            if let Some(scale) = scale {
                if guid != GDN_ONE_SIDES_FP8 {
                    return Err(format!("{name} takes no scale").into());
                }
                args.insert(args.len() - 5, scale);
                return self.kernel(GDN_ONE_SIDES_FP8_SCALED, &[], &args);
            }
            return self.kernel(guid, &[], &args);
        }
        let Ok([z, conv, _, _, _, q, k, v, _, _]) = <[Arg<'_>; 10]>::try_from(args) else {
            return Err(format!("invalid operands of {name}").into());
        };
        match scale {
            Some(scale) => self.kernel("gaudium_gdn_prep_sides_scaled", &[], &[z, conv, word, scale, q, k, v, kept]),
            None => self.kernel(guid, &[], &[z, conv, word, q, k, v, kept]),
        }
    }
    /// The front end of a target layer's attention over K/V rows that hold every head: the queries of
    /// the tile's products, in the numbers and the unit of the load's attention, and the keys and
    /// values of its tokens at their positions in the layer's caches.
    // TODO(proof #1217): the two stores address the whole extent of the layer's own caches
    // and nothing else, and every program of a load writes them in the same numbers.
    fn front(&mut self, name: &str, mut args: Vec<Arg<'_>>) -> Result<()> {
        let (l, t) = (self.v.layout, self.v.t);
        let layer = super::layout::layer(name).ok_or("target attention prep without a layer")?;
        let a = l.attend();
        let joint::Heads { kv, queries, width } = a.heads;
        let [.., cursor, q, k, v] = args.as_mut_slice() else {
            return Err("missing target KV".into());
        };
        let is = |x: &Arg<'_>, dims: [u64; 3], end: &str| x.dims.iter().copied().map(u64::from).eq(dims) && x.name == format!("L{layer}_{end}");
        if cursor.name != "cursor" || !is(q, [width, queries * u64::from(t), kv], "qb") {
            return Err(format!("invalid attention query of {name}").into());
        }
        let caches = [(k, "kcache", a.key_row(), a.numbers.key()), (v, "vcache", a.value_row(), a.numbers.value())];
        for (x, end, row, kind) in caches {
            if !is(x, [width, super::KV_CHUNK, kv], end) {
                return Err(format!("invalid attention output {}", x.name).into());
            }
            let rows = l.kv_rows();
            x.dims = vec![a.heads.row().try_into()?, rows.try_into()?];
            x.span = self.v.part(x.name, rows * row)?;
            x.elem = Operand::Output(kind);
        }
        // The step of a whole program shares its products and keeps its queries beside its other
        // areas; a paired 512-row tile's queries go straight to the attention workspace.
        let mut joint = 1;
        q.span = if let Some(pages) = self.v.whole {
            joint = a.joint(t);
            pages::reply(&self.v, layer, pages)?.query
        } else if self.v.pair && t == 512 && l.half_attention() && pages::tall_glue() {
            pages::query(l, self.v.slab)?
        } else {
            q.span.subspan(0, a.rows(t) * width * a.numbers.query().bytes())?
        };
        q.elem = Operand::Output(a.numbers.query());
        q.dims = vec![(joint * width).try_into()?, a.rows(t).try_into()?];
        // TODO(proof #1217): with FP8 K/V every program reads the layer's own scale table, so
        // all its keys and queries share one pair of multipliers.
        if l.kv8() {
            let table = self.v.part(&format!("L{layer}_{}", crate::engine::qwen3::kv8::KV8_SUFFIX), super::layout::KV8_TABLE)?;
            args.insert(8, Arg { elem: Operand::Input(Element::F32), dims: vec![32], span: table, name: "K/V scales" });
        }
        let rows = args[args.len() - 3].span;
        self.kernel("gaudium_attn_rows", &[queries.try_into()?, joint.try_into()?, a.numbers.form()], &args)?;
        if l.watch != Some(layer) || t > 16 {
            return Ok(());
        }
        let span = self.v.part(&super::layout::watch_name(layer as u64), u64::from(t) * a.key_row())?;
        self.launch(a.watch(t, joint, rows, span)?)
    }
    /// The attention of a target layer between its front and back ends: the scores of every head,
    /// their probabilities, the values and the fold, and which calls each of the graph's four nodes
    /// `group` became. `fold` are the parameters of the last of them.
    // TODO(proof #1217): no other node reads what the four hand to each other.
    fn attention(&mut self, layer: usize, group: &[NodeIoView<'_>], fold: &[u32]) -> Result<[std::ops::Range<usize>; 4]> {
        let (l, t) = (self.v.layout, self.v.t);
        let a = l.attend();
        let joint::Heads { kv, queries, width } = a.heads;
        let m = queries * u64::from(t);
        let cells = [super::KV_CHUNK, m, kv];
        let kinds = ["batch_gemm", "gaudium_attn_softmax_chunk", "batch_gemm", if width == 128 { "gaudium_attn128_combine" } else { "gaudium_attn_combine" }];
        for (n, (end, guid)) in group.iter().zip(["qk", "softmax", "pv", "combine"].into_iter().zip(kinds)) {
            if n.name != format!("L{layer}_{end}") || n.guid != guid {
                return Err(format!("unexpected attention node {} {}", n.name, n.guid).into());
            }
        }
        let [qk, softmax, pv, combine] = group else {
            return Err("short attention".into());
        };
        let ([q, _], [score], [x, cursor, ..], [prob, stats], [p, _], [part], [y, z, ..], [answer]) = (
            &qk.inputs[..], &qk.outputs[..], &softmax.inputs[..], &softmax.outputs[..], &pv.inputs[..], &pv.outputs[..], &combine.inputs[..], &combine.outputs[..],
        ) else {
            return Err(format!("unexpected attention operands in layer {layer}").into());
        };
        if [x.id, p.id, y.id, z.id] != [score.id, prob.id, part.id, stats.id]
            || q.dims != [width, m, kv]
            || score.dims != cells
            || prob.dims != cells
            || part.dims != [width, m, kv]
            || answer.dims != [width, m, kv]
            || cursor.name != "cursor"
        {
            return Err(format!("unexpected attention shapes in layer {layer}").into());
        }
        let first = self.calls.len();
        if let Some(pages) = self.v.whole {
            self.reply(layer, pages)?;
            let all = first..self.calls.len();
            return Ok([all.clone(), all.clone(), all.clone(), all]);
        }
        let keys = self.v.keys();
        let [m, heads] = [m, kv].map(|n| n as u32);
        let all = kv * u64::from(m);
        let q = self.v.tensor(q)?.subspan(0, all * width * a.numbers.query().bytes())?;
        let cells = all * u64::from(keys);
        let score = self.v.tensor(score)?.subspan(0, cells * a.numbers.score().bytes())?;
        let prob = self.v.tensor(prob)?.subspan(0, cells * a.numbers.prob().bytes())?;
        let (part, stats) = (self.v.tensor(part)?, self.v.tensor(stats)?);
        let [k, v] = [("kcache", a.key_row()), ("vcache", a.value_row())].map(|(end, row)| self.v.part(&format!("L{layer}_{end}"), super::KV_CHUNK * row));
        let (k, v) = (k?, v?);
        self.calls.extend(a.scores(t, q, k, keys, score)?.into_iter().map(Call::Project));
        let probs = self.calls.len();
        let launch = a.softmax(t, 1, 0, [keys, m, heads], self.v.tensor(cursor)?, [score, prob, stats])?;
        self.launch(launch)?;
        self.calls.extend(a.values(t, prob, v, keys, part)?.into_iter().map(Call::Project));
        let last = self.calls.len();
        self.ordinary(combine, fold)?;
        Ok([first..probs, probs..probs + 1, probs + 1..last, last..self.calls.len()])
    }
    /// The attention of a layer in the program of a whole step, over the first `pages` pages.
    fn reply(&mut self, layer: usize, pages: pages::Reach) -> Result<()> {
        let a = self.v.layout.attend();
        let x = pages::reply(&self.v, layer, pages)?;
        let mut own = pages::own_slots(&self.v, layer, pages)?;
        let slots = own.as_mut().or(self.slots.as_mut()).ok_or("no place for the scores of a whole step")?;
        let steps = a.reply(self.v.t, pages.keys(), &x, slots, self.calls.len(), &mut self.edges)?;
        for s in steps {
            match s {
                joint::Step::Product(op) => self.calls.push(Call::Project(op)),
                joint::Step::Launch(x) => self.launch(x)?,
            }
        }
        Ok(())
    }
    fn launch(&mut self, x: joint::Launch) -> Result<()> {
        let args: Vec<_> = x.args.iter().map(|(elem, dims, span)| Arg { elem: *elem, dims: dims.clone(), span: *span, name: x.guid }).collect();
        self.kernel(x.guid, &x.params, &args)
    }

    // TODO(proof #1217): strict SSA steering at L{sl}_out — every output span is written
    // once; L{sl}_out holds the unsteered residual, #steer_out holds the steered residual, and the
    // downstream next_h / next_h_f8 outputs receive the exact RMSNorm of #steer_out.
    fn steered_add_norm(&mut self, guid: &str, params: &[u32], args: &[Arg<'_>]) -> Result<()> {
        let h = u32::try_from(self.v.layout.geom.hidden)?;
        let t = self.v.t;
        let bf16_bytes = u64::from(h) * u64::from(t) * 2;
        let f8_bytes = u64::from(h) * u64::from(t);
        let out_idx = if guid == "gaudium_fused_add_norm_fp8" { 4 } else { 3 };
        if args.len() <= out_idx + 1 {
            return Err(format!("unexpected {guid} arity for steering").into());
        }
        let pre_span = args[out_idx].span;
        let steer_r = self.v.part(super::layout::STEER_R, u64::from(h) * 4)?;
        let steer_dose = self.v.part(super::layout::STEER_DOSE, crate::engine::direct_steer::DOSE_CELL_BYTES)?;
        let steer_zeros = self.v.part(super::layout::STEER_ZEROS, bf16_bytes)?;
        let steer_out = self.v.part(super::layout::STEER_OUT, bf16_bytes)?;
        let steer_x = self.v.part(super::layout::STEER_X, bf16_bytes)?;
        let discard_h = self.v.part(super::layout::STEER_DISCARD_H, bf16_bytes)?;
        let discard_h8 = if guid == "gaudium_fused_add_norm_fp8" {
            Some(self.v.part(super::layout::STEER_DISCARD_H8, f8_bytes)?)
        } else {
            None
        };

        // Call 1: compute unsteered L{sl}_out = bf16(x2 + mo), routing discarded norm outputs to
        // dedicated scratch spans so the real next_h / next_h_f8 spans remain single-writer.
        let mut call1: Vec<Arg<'_>> = args.iter().map(|a| Arg { elem: a.elem, dims: a.dims.clone(), span: a.span, name: a.name }).collect();
        for out in &mut call1[out_idx + 1..] {
            out.span = match out.elem {
                Operand::Output(Element::Fp8_143) => discard_h8.ok_or("missing #steer_discard_h8")?,
                _ => discard_h,
            };
        }

        // Call 2: gaudium_steer(L{sl}_out, #steer_r, #steer_dose -> #steer_out)
        let call2 = vec![
            Arg { elem: Operand::Input(Element::Bf16), dims: vec![h, t], span: pre_span, name: "steer_in" },
            Arg { elem: Operand::Input(Element::F32), dims: vec![h], span: steer_r, name: "steer_r" },
            Arg { elem: Operand::Input(Element::F32), dims: vec![crate::engine::direct_steer::DOSE_ELEMS as u32, 1], span: steer_dose, name: "steer_dose" },
            Arg { elem: Operand::Output(Element::Bf16), dims: vec![h, t], span: steer_out, name: "steer_out" },
        ];

        // Call 3: re-run exact same add_norm on (#steer_out, #steer_zeros) -> (#steer_x, real next_h, [real next_h_f8])
        let mut call3: Vec<Arg<'_>> = args.iter().map(|a| Arg { elem: a.elem, dims: a.dims.clone(), span: a.span, name: a.name }).collect();
        call3[0].span = steer_out;
        call3[1].span = steer_zeros;
        call3[out_idx].span = steer_x;

        if self.halves() && guid == "gaudium_fused_add_norm_fp8" && params == [512] {
            for half_i in 0..2 {
                let c1 = half_args(&call1, 512, half_i)?;
                let c2 = half_args(&call2, 512, half_i)?;
                let c3 = half_args(&call3, 512, half_i)?;
                self.kernel(guid, &[256], &c1)?;
                self.kernel("gaudium_steer", &[1], &c2)?;
                self.kernel(guid, &[256], &c3)?;
            }
            return Ok(());
        }
        self.kernel(guid, params, &call1)?;
        self.kernel("gaudium_steer", &[1], &call2)?;
        self.kernel(guid, params, &call3)
    }
    fn matrix(&mut self, n: &NodeIoView<'_>, params: &[u32]) -> Result<()> {
        let ([x, w, scales @ ..], [y]) = (n.inputs.as_slice(), n.outputs.as_slice()) else {
            return Err("projection arity".into());
        };
        let (k, m, batches) = shape(x)?;
        let (cols, r, count) = shape(y)?;
        let quant = n.guid == "fp8_gemm_bf16";
        let input = if quant {
            Element::Fp8_143
        } else {
            Element::Bf16
        };
        let out = element(self.g, y)?;
        if element(self.g, x)? != input
            || element(self.g, w)? != input
            || m != r
            || count != batches
        {
            return Err("matrix IO".into());
        }
        let kind = match (
            n.guid,
            params,
            scales,
            out,
            x.dims.len(),
            w.dims.len(),
            y.dims.len(),
        ) {
            ("gemm", [256], [], Element::Bf16, 2, 2, 2) => Format::Bf16,
            ("gemm", [256], [], Element::F32, 2, 2, 2) if w.name.ends_with("_W_router") => Format::Router,
            ("fp8_gemm_bf16", [256, 0], [_, _], Element::Bf16, 2, 2, 2) => Format::Quant,
            ("batch_gemm", [256], [], Element::F32, 3, 3, 3) => Format::Scores,
            ("batch_gemm", [0], [], Element::F32, 3, 3, 3) => Format::Values,
            ("batch_gemm", [0], [], Element::Bf16, 3, 3, 3) => Format::Partial,
            _ => return Err(format!("projection signature {} {params:?} {out:?}", n.name).into()),
        };
        let wd = if matches!(kind, Format::Values | Format::Partial) {
            (cols, k, batches)
        } else {
            (k, cols, batches)
        };
        if shape(w)? != wd {
            return Err(format!("bad weight span {}", w.name).into());
        }
        let a = self.v.tensor(x)?;
        let b = self.v.tensor(w)?;
        let c = self.v.tensor(y)?;
        if self.v.layout.geom.split_ring() && kind == Format::Partial && u64::from(k) == super::RING {
            if (m, cols, batches) != (64, 128, 8) {
                return Err("unqualified ring reduction".into());
            }
            let layer = (0..self.v.layout.geom.draft_layers)
                .find(|i| n.name == format!("D{i}_pv_ctx"))
                .ok_or_else(|| format!("unexpected draft PV {}", n.name))?;
            let dst = |i| self.v.part(&format!("#draft_pv.{layer}.{i}"), y.bytes);
            let (left, right) = (dst(0)?, dst(1)?);
            let ops = super::product::draft_values(a, b, [left, right])?;
            self.calls.extend(ops.into_iter().map(Call::Project));
            let arg = |elem, span| Arg {
                elem,
                span,
                dims: vec![65536],
                name: "ring PV",
            };
            return self.kernel(
                "add_fwd_bf16",
                &[],
                &[
                    arg(Operand::Input(Element::Bf16), left),
                    arg(Operand::Input(Element::Bf16), right),
                    arg(Operand::Output(Element::Bf16), c),
                ],
            );
        }
        let raw = if quant {
            self.v.part(&format!("#raw.{}", y.name), y.bytes)?
        } else {
            c
        };
        // TODO(proof #1217): limit only the proposal projection.
        // All target rows, including verification, still use the full head.
        let small = self.v.shortlist && y.name == "blk_logits";
        let (cols, b, raw, c) = if small {
            let rows = self.v.layout.geom.draft_rows;
            // (DSpine reads an FP8 head of the load, or keeps rows of its own: FP8 ones, and BF16 ones beside an FP8 head. DFlash2 reads the head of the load)
            if (m, u64::from(k), cols, batches) != (rows, self.v.layout.geom.hidden, self.v.layout.vocab(), 1)
                || (quant && (!matches!((n.name, w.name), ("blk_logits_gemm8", "ds_W_lmd_f8" | crate::engine::lm_head::FP8_NAME) | ("blk_logits_gemm", crate::engine::lm_head::FP8_NAME))))
                || (!quant && (n.name != "blk_logits_gemm" || !matches!(w.name, "W_lm" | crate::engine::shared::drafts::dspine::DS_LM)))
            {
                return Err(format!("unexpected draft head {:?} {:?}", w.name, y.name).into());
            }
            let bytes_per_weight = if quant { 1 } else { 2 };
            (
                DRAFT_PREFIX,
                b.subspan(0, bytes_per_weight * u64::from(k) * u64::from(DRAFT_PREFIX))?,
                raw.subspan(0, 2 * u64::from(rows) * u64::from(DRAFT_PREFIX))?,
                c.subspan(0, 2 * u64::from(rows) * u64::from(DRAFT_PREFIX))?,
            )
        } else {
            (cols, b, raw, c)
        };
        let d = Dense {
            kind,
            m,
            k,
            n: cols,
            batches,
        };
        let front = self.front_halves() && n.name.ends_with("_qkvz_gemm");
        if !quant && front && !small && (m, k, cols, batches) == (512, 5120, 16384, 1) {
            for h in 0..2 {
                self.half_gemm(d, a, b, raw, h)?;
            }
            return Ok(());
        }
        if quant
            && !small
            && self.halves()
            && (m, batches) == (512, 1)
            && (matches!((k, cols), (6144 | 17408, 5120)) || (front && (k, cols) == (5120, 16384)))
            && !self.split.ids.contains(&y.id)
        {
            if scales
                .iter()
                .any(|v| element(self.g, v).ok() != Some(Element::F32))
            {
                return Err("invalid scale dtype".into());
            }
            let table = self.v.resolve(&direct_fp8::product_table(w.name, scales[0].name))?;
            let rows = 2 * 256 * u64::from(cols);
            if c.bytes() != 2 * rows {
                return Err(format!("unexpected split projection output {}", y.name).into());
            }
            for h in 0..2u64 {
                self.half_gemm(d, a, b, raw, h)?;
                use Element::Bf16;
                self.kernel(
                    "scale",
                    &[],
                    &[
                        Arg {
                            elem: Operand::Input(Bf16),
                            dims: vec![cols, 256],
                            span: raw.subspan(h * rows, rows)?,
                            name: "raw",
                        },
                        Arg {
                            elem: Operand::Input(Bf16),
                            dims: vec![cols],
                            span: table,
                            name: "scales",
                        },
                        Arg {
                            elem: Operand::Output(Bf16),
                            dims: vec![cols, 256],
                            span: c.subspan(h * rows, rows)?,
                            name: y.name,
                        },
                    ],
                )?;
            }
            return Ok(());
        }
        let local = self.v.local.is_some_and(|s| s.area_contains(a));
        let ops = if self.split.ids.contains(&y.id) {
            z_split::project_at(d, [a, b, raw], local)?
        } else {
            let input = if local {
                Input::Sram
            } else if self.v.layout.long() {
                Input::PagedHbm
            } else {
                Input::Hbm
            };
            // (a drafter's attention reads its own caches whole)
            let keys = if super::layout::layer(n.name).is_some() { self.v.keys() } else { super::product::ALL };
            d.for_location([a, b, raw], keys, input)
                .map_err(|e| format!("{d:?}: {e}"))?
        };
        self.calls.extend(ops.into_iter().map(Call::Project));
        if quant {
            if scales
                .iter()
                .any(|v| element(self.g, v).ok() != Some(Element::F32))
            {
                return Err("invalid scale dtype".into());
            }
            use Element::Bf16;
            let table = self.v.resolve(&direct_fp8::product_table(w.name, scales[0].name))?;
            let table = if small {
                table.subspan(0, 2 * u64::from(DRAFT_PREFIX))?
            } else {
                table
            };
            if self.folds.contains(&y.id) {
                self.folded.insert(y.id, (raw, table));
                return Ok(());
            }
            self.kernel(
                "scale",
                &[],
                &[
                    Arg {
                        elem: Operand::Input(Bf16),
                        dims: vec![cols, m],
                        span: raw,
                        name: "raw",
                    },
                    Arg {
                        elem: Operand::Input(Bf16),
                        dims: vec![cols],
                        span: table,
                        name: "scales",
                    },
                    Arg {
                        elem: Operand::Output(Bf16),
                        dims: vec![cols, m],
                        span: c,
                        name: y.name,
                    },
                ],
            )?;
        }
        Ok(())
    }
    fn convert(&mut self, n: &NodeIoView<'_>, params: &[u32]) -> Result<()> {
        let ([x, sc], [y]) = (n.inputs.as_slice(), n.outputs.as_slice()) else {
            return Err("cast arity".into());
        };
        if params != [0]
            || element(self.g, x)? != Element::Bf16
            || element(self.g, sc)? != Element::F32
            || element(self.g, y)? != Element::Fp8_143
        {
            return Err("cast attributes".into());
        }
        let (k, m, 1) = shape(x)? else {
            return Err("batched cast".into());
        };
        let d = CastShape::of(m, k)?;
        self.lib.cast(d.lanes)?;
        let dims = d.dims();
        self.calls.push(Call::Cast(
            d.lanes,
            d.space(),
            [
                Tensor::dense(self.v.tensor(x)?, &dims)?,
                Tensor::dense(self.v.resolve(&direct_fp8::cast_name(sc.name))?, &dims[..1])?,
                Tensor::dense(self.v.tensor(y)?, &dims)?,
            ],
        ));
        Ok(())
    }
}
fn dimensions(v: &TensorView<'_>) -> Result<Vec<u32>> {
    v.dims
        .iter()
        .copied()
        .map(|d| Ok(u32::try_from(d)?))
        .collect()
}
fn shape(v: &TensorView<'_>) -> Result<(u32, u32, u32)> {
    match &*dimensions(v)? {
        &[x, y] => Ok((x, y, 1)),
        &[x, y, z] => Ok((x, y, z)),
        _ => Err("matrix rank".into()),
    }
}

pub(super) struct Section {
    order: GateOrder,
    name: String,
    calls: Vec<Call>,
    edges: Vec<(usize, usize)>,
    // Scratch that later calls rewrite in order. Every earlier view of a
    // rewritten slot must be an ancestor through `edges` (never inferred).
    reuse: Vec<Span>,
    // Estimated microseconds, in original call order, for paired prompt
    // scheduling. Tenths of a microsecond for a list-scheduled section.
    cost: Vec<u32>,
    // Reissue the whole section in an estimated best order (list.rs).
    list: bool,
    // The passes of routed experts in it, which all have one shape.
    pass: Option<crate::engine::direct_experts::Pass>,
}
pub(super) struct Compiled {
    pub program: PreparedDag,
    pub physical: u32,
    pub routed: u32,
    pub pass: Option<crate::engine::direct_experts::Pass>,
    pub page: Option<usize>,
    pub name: String,
    /// The names of its operations, when steps are to be timed.
    pub names: Vec<String>,
}
impl Compiled {
    /// Whether a run completed every descriptor of the program, the routed ones by their words.
    /// The firmware skips the slots of a list that a route table leaves empty.
    // TODO(proof #1217): no run counts as done with a descriptor missing, or skipped or
    // routed where the program has a plain one.
    pub(super) fn check(&self, r: &RunReport) -> Result<()> {
        let routed = match self.pass {
            Some(p) if u64::from(self.routed).is_multiple_of(p.route_words()) => {
                p.ran(u64::from(self.routed) / p.route_words(), r.mme_patched.into(), r.mme_skipped.into())
            }
            Some(_) => false,
            None => (self.routed, r.mme_patched, r.mme_skipped) == (0, 0, 0),
        };
        if !routed || r.mme_passthrough != self.physical {
            return Err(crate::engine::direct_close::Failed::step_refused(format!(
                "invalid MME completions of {}: {}/{}/{} routed, skipped and plain for {} and {}",
                self.name, r.mme_patched, r.mme_skipped, r.mme_passthrough, self.routed, self.physical
            )).into());
        }
        Ok(())
    }
}
/// The address ranges of the buffers a call reads, and of those it writes (none of a routed product).
pub(super) fn ends(texts: &Texts, call: &Call) -> Result<[Vec<std::ops::Range<u64>>; 2]> {
    let of = |t: &Tensor| t.buffer.address()..t.buffer.address() + t.buffer.bytes();
    let product = |spans: [(u64, u64); 3]| {
        let [a, b, c] = spans.map(|(at, bytes)| at..at + bytes);
        [vec![a, b], vec![c]]
    };
    let kernel = |ops: &[Operand], io: &[Tensor]| {
        let (w, r): (Vec<_>, Vec<_>) = ops.iter().zip(io).partition(|(op, _)| matches!(op, Operand::Output(_)));
        [r, w].map(|v| v.into_iter().map(|(_, t)| of(t)).collect())
    };
    Ok(match call {
        Call::Project(Operation::Gemm(g)) => product(g.matrix_spans()),
        Call::Project(Operation::Fp32(g)) => product(g.matrix_spans()),
        Call::Project(Operation::DenseF32(g)) => product(g.matrix_spans()),
        Call::Project(_) => return Err("a product of an unknown kind".into()),
        Call::Kernel(slot, io) => kernel(&texts.programs[*slot].sig.ops, io),
        Call::Expert(slot, io, _) => kernel(texts.pinned.get(*slot).ok_or("unknown kernel")?.0.spec.operands, io),
        Call::Cast(_, _, [x, table, y]) => [vec![of(x), of(table)], vec![of(y)]],
        Call::Routed(..) | Call::Waiting(_) => Default::default(),
    })
}
/// A product's sizes and walk, without its addresses.
#[cfg(test)]
pub(super) fn told(op: &Operation) -> String {
    let text = match op {
        Operation::Gemm(g) => format!("{g:?}"),
        Operation::Fp32(g) => return format!("fp32 {:?}", g.dimensions()),
        _ => return "another product".into(),
    };
    // (the three addresses follow the bias, and the walk follows them)
    let (head, rest) = text.split_once(", a: ").expect("a product's text");
    format!("{head} {}", rest.split_once("layout: ").expect("a product's text").1)
}
impl Section {
    /// A program of `calls` in their order: each waits for those whose results it reads and for its
    /// `edges`, and `reuse` is the scratch the program rewrites.
    pub(super) fn new(name: String, calls: Vec<Call>, edges: Vec<(usize, usize)>, reuse: Vec<Span>) -> Self {
        Self { order: GateOrder::default(), name, calls, edges, reuse, cost: vec![], list: false, pass: None }
    }
    /// This program with the calls of `next` behind its own. Neither rewrites scratch.
    // TODO(proof #1217): every call and edge of the two is in the result once.
    pub(super) fn append(&mut self, next: Self) {
        debug_assert!([&*self, &next].iter().all(|p| p.reuse.is_empty() && p.cost.is_empty() && p.pass.is_none()));
        let by = self.calls.len();
        self.calls.extend(next.calls);
        self.edges.extend(next.edges.into_iter().map(|(a, b)| (a + by, b + by)));
    }
    // TODO(proof #1217): compare every input to ordered() before
    // sharing a prepared section. Callers use a single immutable library
    // and session. A slot then identifies code, grid and scalar values.
    pub(super) fn identical(&self, other: &Self) -> bool {
        self.name == other.name
            && self.list == other.list
            && self.order.runs == other.order.runs
            && self.order.split == other.order.split
            && self.edges == other.edges
            && self.reuse == other.reuse
            && self.cost == other.cost
            && self.calls.len() == other.calls.len()
            && self
                .calls
                .iter()
                .zip(&other.calls)
                .all(|(a, b)| match (a, b) {
                    (Call::Project(Operation::Gemm(x)), Call::Project(Operation::Gemm(y))) => {
                        x == y
                    }
                    (Call::Project(Operation::Fp32(x)), Call::Project(Operation::Fp32(y))) => {
                        x == y
                    }
                    (
                        Call::Project(Operation::DenseF32(x)),
                        Call::Project(Operation::DenseF32(y)),
                    ) => x == y,
                    (Call::Cast(n, i, t), Call::Cast(m, j, u)) => n == m && i == j && t == u,
                    (Call::Kernel(k, t), Call::Kernel(l, u)) => k == l && t == u,
                    (Call::Expert(k, t, s), Call::Expert(l, u, w)) => k == l && t == u && s == w,
                    (Call::Routed(t, n), Call::Routed(u, m)) => n == m && experts::same(t, u),
                    _ => false,
                })
    }

    /// The same program with each of its kernels in the slot `to` gives it.
    // TODO(proof #1217): a kernel in its new slot is the one the call was made with.
    pub(super) fn moved(&self, to: impl Fn(Slot) -> Result<Slot>) -> Result<Self> {
        let call = |c: &Call| Ok::<_, Box<dyn std::error::Error>>(match c {
            Call::Project(op) => Call::Project(op.clone()),
            Call::Cast(n, space, io) => Call::Cast(*n, *space, io.clone()),
            Call::Kernel(slot, io) => Call::Kernel(to(*slot)?, io.clone()),
            _ => return Err(format!("{} has calls of routed experts", self.name).into()),
        });
        let calls = self.calls.iter().map(call).collect::<Result<_>>()?;
        Ok(Self { order: self.order.clone(), name: self.name.clone(), calls, edges: self.edges.clone(), reuse: self.reuse.clone(), cost: self.cost.clone(), list: self.list, pass: self.pass })
    }

    pub(super) fn is_readout(&self) -> bool {
        matches!(self.name.as_str(), "blk_logits_gemm8" | "blk_logits_gemm") && self.tiles() > 0
    }
    #[cfg(test)]
    pub(super) fn name(&self) -> &str {
        &self.name
    }
    /// Its calls in order: of a kernel its file, scalars, steps and the sizes it reads and writes, of a
    /// product its sizes and walk.
    #[cfg(test)]
    pub(super) fn told(&self, lib: &Library) -> Vec<String> {
        let sizes = |io: &[Tensor]| io.iter().map(|t| t.size).collect::<Vec<_>>();
        let of = |c: &Call| match c {
            Call::Project(op) => told(op),
            Call::Cast(n, space, io) => format!("cast {n} {space:?} {:?}", sizes(io)),
            Call::Kernel(i, io) => lib.texts.programs[*i].told(io),
            Call::Expert(i, io, _) => format!("{} {:?}", lib.texts.pinned_file(*i), sizes(io)),
            Call::Routed(_, n) => format!("{n} routed"),
            Call::Waiting(n) => format!("{n} waiting"),
        };
        self.calls.iter().map(of).collect()
    }

    /// The calls of its recurrences, and how many of them are products.
    #[cfg(test)]
    pub(super) fn recurrences(&self) -> [usize; 2] {
        let products = self.calls.iter().filter(|c| matches!(c, Call::Project(Operation::DenseF32(_)))).count();
        [products + self.calls.iter().filter(|c| matches!(c, Call::Expert(..))).count(), products]
    }

    /// Its calls, the edges beside the inferred ones, and the scratch it rewrites.
    #[cfg(test)]
    pub(super) fn parts(&self) -> (&[Call], &[(usize, usize)], &[Span]) {
        (&self.calls, &self.edges, &self.reuse)
    }
    /// The address ranges of the buffers its calls read, and of those they write. A routed product has
    /// weights and activations alone, which no tile leaves for the next.
    // TODO(proof #1217): every buffer of the recurrent state and of the caches is among them.
    pub(super) fn uses(&self, lib: &Library) -> Result<crate::engine::multi_card::rotation::Uses> {
        let mut all: crate::engine::multi_card::rotation::Uses = Default::default();
        for call in &self.calls {
            for (all, own) in all.iter_mut().zip(ends(&lib.texts, call)?) {
                all.extend(own);
            }
        }
        Ok(all)
    }
    /// The layer whose attention this section is, if a paged load replaces it.
    pub(super) fn page(&self) -> Option<usize> {
        pages::layer(&self.name)
    }
    pub(super) fn len(&self) -> usize {
        self.calls.len()
    }
    pub(super) fn tiles(&self) -> u32 {
        self.calls.iter().map(Call::tiles).sum()
    }
    /// Its routed descriptors.
    pub(super) fn routed(&self) -> u32 {
        self.calls.iter().map(Call::routed).sum()
    }
    /// Whether it converts rows to FP8, as every program with FP8 weights does.
    pub(super) fn converts(&self) -> bool {
        self.calls.iter().any(|c| matches!(c, Call::Cast(..)))
    }
    /// Its products that route.
    pub(super) fn routed_products(&self) -> usize {
        self.calls.iter().filter(|c| c.routed() > 0).count()
    }
    // The calls in gate order with their inferred edges.
    fn gated(&self, b: &impl Bind) -> Result<Vec<Node>> {
        let mut nodes = self
            .calls
            .iter()
            .map(|c| {
                Ok(Node {
                    op: b.work(c)?,
                    after: vec![],
                })
            })
            .collect::<Result<Vec<_>>>()?;
        for &(a, i) in &self.edges {
            nodes[i].after.push(a)
        }
        let inferred = b
            .infer(nodes, &self.reuse)
            .map_err(|e| format!("edges: {e}"))?;
        self.order.apply(b, inferred, &self.reuse)
    }
    // What each call is, in the order of the program (but for the calls a list schedule moves).
    fn labels(&self, texts: &Bound<'_>) -> Result<Vec<String>> {
        let mut out = vec![String::new(); self.len()];
        for (call, to) in self.calls.iter().zip(self.order.inverse(self.len())?) {
            out[to] = call.label(texts);
        }
        Ok(out)
    }
    // List estimates following the calls through the gate order.
    fn gated_times(&self) -> Result<Vec<u32>> {
        let dest = self.order.inverse(self.len())?;
        let mut time = vec![0; self.len()];
        for (old, &new) in dest.iter().enumerate() {
            time[new] = *self.cost.get(old).ok_or("missing list estimate")?;
        }
        Ok(time)
    }
    fn ordered(&self, b: &impl Bind) -> Result<Vec<Node>> {
        let nodes = self.gated(b)?;
        let nodes = if self.list { list::schedule(b, nodes, &self.gated_times()?)? } else { nodes };
        let nodes = crate::engine::direct_trace::thin(nodes, crate::engine::direct_trace::skip()?);
        #[cfg(feature = "rapid-family")]
        let nodes = crate::engine::rapid_family::record(nodes, || {
            use crate::engine::rapid_family::Mode;
            if self.routed() > 0 { Mode::Tiled } else { Mode::Reusing(self.reuse.clone()) }
        });
        Ok(nodes)
    }
    fn prepare(&self, s: &mut DagSession, lib: &Ready<'_>) -> Result<PreparedDag> {
        // TODO(proof #1217): a program that routes experts rewrites no scratch, and none of
        // its completion windows overflows. (Any other is split into windows, on either owner.)
        let routes = self.routed() > 0;
        if routes && !self.reuse.is_empty() {
            return Err(format!("{} rewrites its scratch beside routed experts", self.name).into());
        }
        if routes {
            s.prepare_tiled_mixed_pipeline(|b| self.ordered(&Card(b, lib)))
        } else {
            s.prepare_tiled_windows_reusing(&self.reuse, |b| self.ordered(&Card(b, lib)))
        }
    }
    fn failed(&self, e: Box<dyn std::error::Error>) -> Box<dyn std::error::Error> {
        format!("preparing {} ({} ops, {} physical): {e}", self.name, self.len(), self.tiles()).into()
    }
    pub(super) fn build(&self, s: &mut DagSession, lib: &Ready<'_>) -> Result<Compiled> {
        let prog = self.prepare(s, lib).map_err(|e| self.failed(e))?;
        self.compiled(s, prog, lib)
    }
    /// The program, or `None` without command pages or a run table for it, which leaves the
    /// session as it was.
    pub(super) fn spare(&self, s: &mut DagSession, lib: &Ready<'_>) -> Result<Option<Compiled>> {
        match self.prepare(s, lib) {
            Ok(prog) => self.compiled(s, prog, lib).map(Some),
            Err(e) if e.downcast_ref() == Some(&PacketError::CommandSpace) || tables::full(&*e) => Ok(None),
            Err(e) => Err(self.failed(e)),
        }
    }
    fn compiled(&self, s: &mut DagSession, prog: PreparedDag, lib: &Ready<'_>) -> Result<Compiled> {
        #[cfg(feature = "rapid-family")]
        crate::engine::rapid_family::remember(&prog);
        let routes = s.has_compact_mme();
        s.verify_program(&prog)?;
        let windows = prog.window_increments();
        let bounded = !windows.is_empty() && windows.iter().all(|n| (1..128).contains(n)) && windows.iter().sum::<u32>() == prog.increments();
        if prog.uses_compact_mme() != (self.routed() > 0) || routes && !bounded {
            return Err(format!("unexpected completion plan of {}: {windows:?}", self.name).into());
        }
        Ok(Compiled {
            program: prog,
            physical: self.tiles(),
            routed: self.routed(),
            pass: self.pass,
            page: self.page(),
            name: self.name.clone(),
            names: if crate::engine::direct_trace::step_prof() { self.labels(&lib.texts)? } else { vec![] },
        })
    }
}
pub(super) fn lower(
    g: &GraphBuilder,
    v: Views<'_>,
    lib: &mut Library,
    dir: &Path,
    visual: bool,
) -> Result<Vec<Section>> {
    let nodes = g.node_io_views();
    if v.packed && (v.t < 64 || v.pair || v.attention != super::commands::Attention::Early || !v.layout.packs()) {
        return Err("invalid program of packed texts".into());
    }
    if let Some(bank) = v.local {
        if (v.pair && v.t != 512)
            || !matches!(v.t,256|512)
            || v.attention != super::commands::Attention::Full && !v.packed
            || !v.layout.long()
        {
            return Err("invalid SRAM program".into());
        }
        let mut produced = BTreeSet::new();
        for node in &nodes {
            for (write, items) in [(false, &node.inputs), (true, &node.outputs)] {
                for tensor in items {
                    if bank.input(tensor.name)?.is_none() {
                        continue;
                    }
                    let layer =
                        super::layout::layer(node.name).ok_or("activation outside target")?;
                    let owner =
                        super::layout::layer(tensor.name).ok_or("activation missing layer")?;
                    // h0 has a standalone norm. Each later h is produced
                    // by the previous layer and lives through the next cut.
                    let producer = if write && tensor.name.ends_with("_h") {
                        owner.saturating_sub(1)
                    } else {
                        owner
                    };
                    if layer != producer
                        || if write {
                            !produced.insert(tensor.id)
                        } else {
                            !produced.contains(&tensor.id)
                        }
                    {
                        return Err(format!(
                            "nonlocal SRAM activation {} at {}",
                            tensor.name, node.name
                        )
                        .into());
                    }
                }
            }
        }
        // An FP8 bank has no slice for the feed-forward block of a layer that stays in BF16.
        // TODO(proof #1217): every layer writes each of its sites once, and a layer writes
        // one site less than the others only if its own feed-forward weights are BF16.
        let mut kept = 0;
        for w in nodes.iter().filter(|_| bank.fp8()).flat_map(|n| &n.inputs) {
            let own = w.name.ends_with("_W_down") && super::layout::layer(w.name).is_some();
            kept += usize::from(own && element(g, w)? == Element::Bf16);
        }
        if produced.len() + kept != v.layout.geom.layers * bank.sites() {
            return Err(format!("wrong number of local projections: {}", produced.len()).into());
        }
    }
    let deps = g.direct_dependencies()?;
    if visual
        && !nodes.first().is_some_and(|n| {
            n.name == "embed"
                && n.guid == "gather_fwd_bf16"
                && n.outputs.len() == 1
                && n.outputs[0].name == "x0"
        })
    {
        return Err("vision requires an isolated embedding gather".into());
    }
    let used: BTreeSet<_> = nodes
        .iter()
        .flat_map(|n| n.inputs.iter().map(|v| v.id))
        .collect();
    let mut l = Lower {
        g,
        lib,
        dir,
        v,
        split: z_split::Bindings::default(),
        calls: vec![],
        folds: BTreeSet::new(),
        folded: BTreeMap::new(),
        edges: vec![],
        slots: v.whole.and(v.slots).map(|area| pages::slots(&v, area)).transpose()?,
        experts: vec![],
    };
    // The calls of a program so far, with what only a whole step's have.
    let cut_off = |l: &mut Lower<'_>, name: String| {
        let edges = std::mem::take(&mut l.edges);
        let reuse = if edges.is_empty() { vec![] } else { l.slots.iter().flat_map(|s| s.places()).collect() };
        if let Some(s) = &mut l.slots {
            s.restart();
        }
        Section::new(name, std::mem::take(&mut l.calls), edges, reuse)
    };
    let mut parts = vec![];
    // (the drafter of a lane alone starts behind the target's part)
    let skipped = match v.own {
        Some(_) => nodes.iter().position(|n| n.name == "ctx_concat").ok_or("a step without a drafter")?,
        None => 0,
    };
    let mut bounds = vec![(0, 0..0); skipped];
    let mut first = skipped;
    let mut counts = BTreeMap::new();
    for x in nodes.iter().flat_map(|n| &n.inputs) {
        *counts.entry(x.id).or_insert(0usize) += 1;
    }

    let target = v.own.is_none() && nodes.first().is_some_and(|n| !super::sampler::reads_out(n.guid));
    if target {
        l.split = z_split::Bindings::checked(&nodes, v.t, &counts, &v.layout.geom)?;
        l.folds = folds(&nodes, &counts, &v, &l.split);
    }
    if v.shortlist {
        let mut writers = nodes
            .iter()
            .flat_map(|n| &n.outputs)
            .filter(|y| y.name == "blk_logits");
        let logits = writers.next().ok_or("missing proposal logits")?;
        if !matches!(v.t, 8 | 16)
            || writers.next().is_some()
            || counts.get(&logits.id) != Some(&1)
            || !nodes.iter().any(|n| {
                n.guid == "gaudium_df_topk1" && n.inputs.first().is_some_and(|x| x.id == logits.id)
            })
        {
            return Err("unexpected proposal logits usage".into());
        }
    }
    for (j, n) in nodes.iter().enumerate() {
        if j < bounds.len() {
            continue;
        }

        if n.guid == "rms_norm_fwd_bf16" && n.outputs.iter().skip(1).any(|o| used.contains(&o.id)) {
            return Err("live inverse statistic".into());
        }
        let params: Vec<_> = g
            .node_attributes(NodeId(j))
            .chunks(4)
            .map(|v| {
                let mut b = [0; 4];
                b[..v.len()].copy_from_slice(v);
                u32::from_le_bytes(b)
            })
            .collect();
        // TODO(proof #1217): an image replaces the gathered
        // embeddings after the first drain. Drafting observes committed
        // target choices after the last target window has drained.
        let grouping = if v.local.is_some() || (v.pair && v.t == 512) {
            super::layout::layer
        } else if v.pair {
            stagger::group
        } else {
            super::layout::section
        };
        let boundary = if v.t >= 64 && j > 0 {
            match (grouping(nodes[j - 1].name), grouping(n.name)) {
                (Some(a), Some(b)) => {
                    if b < a || b > a + 1 {
                        return Err("prompt dependency order".into());
                    };
                    a != b
                }
                _ => false,
            }
        } else {
            false
        };
        let is_readout =
            matches!(v.t, 8 | 16) && matches!(n.name, "blk_logits_gemm8" | "blk_logits_gemm");
        // A long target can replace just QK through combine with a
        // sequence over the populated cache pages. Drain before either
        // boundary so no consumer sees a partially accumulated result.
        let paged = v.whole.is_none()
            && v.layout.long()
            && (!v.pair || v.t == 512)
            && v.attention == super::commands::Attention::Full;
        // A whole step that would not fit in one program goes on in the next from a layer's border.
        let new_layer = j > 0 && super::layout::layer(n.name).is_some_and(|a| super::layout::layer(nodes[j - 1].name) != Some(a));
        let full = v.whole.is_some_and(|w| new_layer && whole::full(&v, w, l.calls.len()));
        let attention = paged
            && (pages::layer(n.name).is_some()
                || n.name.starts_with('L') && n.name.ends_with("_attn_post"));
        let cut = attention
            || l.other_pipeline(n)
            || is_readout
            || boundary
            || full
            || (visual && j == 1)
            || n.name == "ctx_concat"
            // TODO(proof #1217): replaying the one-row readout after prefill or
            // prefix reuse must cast the selected final row before projecting it.
            || (v.t == 1 && (n.name == "h_final_lmcast" || (n.name == "logits_gemm" && n.guid == "gemm")))
            || ((v.t == v.layout.geom.draft_rows || v.own.is_some()) && n.name == "df_ids");
        if cut && !l.calls.is_empty() {
            parts.push(cut_off(&mut l, nodes[first].name.into()));
            first = j;
        }
        let start = l.calls.len();
        // TODO(proof #1217): the only read of the BF16 output
        // is the immediately following cast, using this layer's scalar.
        let one = n.guid == GDN_ONE;
        if (one || n.guid == "gaudium_gdn_post")
            && matches!(v.t, 1 | 8 | 16)
            && nodes
                .get(j + 1)
                .is_some_and(|c| c.guid == "convert_to_fp8_bf16")
        {
            let cast = &nodes[j + 1];
            let ([input, scale], [state @ .., intermediate], [out]) = (
                cast.inputs.as_slice(),
                n.outputs.as_slice(),
                cast.outputs.as_slice(),
            ) else {
                return Err("unexpected gdn-cast signature".into());
            };
            if input.id != intermediate.id
                || counts.get(&input.id) != Some(&1)
                || input.dims != out.dims
                || element(g, input)? != Element::Bf16
                || element(g, out)? != Element::Fp8_143
                || g.node_attributes(NodeId(j + 1)) != [0; 4]
                || params.as_slice() != if one { &[][..] } else { &[0] }
                || state.len() != if one { 4 } else { 0 }
            {
                return Err(format!("unexpected gdn-post output {}", n.name).into());
            }
            let mut fused = n.clone();
            fused.guid = if one { GDN_ONE_FP8 } else { "gaudium_gdn_post_fp8" };
            fused.inputs.push(scale.clone());
            fused.outputs = state.iter().chain(&cast.outputs).cloned().collect();
            l.ordinary(&fused, &params)?;
            if l.calls.len() != start + 1 {
                return Err("gdn-post lowering".into());
            }
            bounds.extend([
                (parts.len(), start..start + 1),
                (parts.len(), start..start + 1),
            ]);
            continue;
        }
        // The input norm of plain weights comes as a norm by ones and a product by the weight. The
        // norm takes the weight itself, as the fused norms of the later layers do.
        // TODO(proof #1217): the two values between the three nodes have no other reader.
        if n.name == "L0_h_norm" && n.inputs.get(1).is_some_and(|w| w.name == "norm_ones") {
            let group = nodes.get(j..j + 3).ok_or("short input norm")?;
            let ([_, ones], [y, _], [w], [w2], [p, q], [out]) = (
                group[0].inputs.as_slice(),
                group[0].outputs.as_slice(),
                group[1].inputs.as_slice(),
                group[1].outputs.as_slice(),
                group[2].inputs.as_slice(),
                group[2].outputs.as_slice(),
            ) else {
                return Err("unexpected input norm signature".into());
            };
            if (group[1].guid, group[2].guid) != ("reshape", "mult_fwd_bf16")
                || (p.id, q.id) != (y.id, w2.id)
                || [y.id, w2.id].iter().any(|id| counts.get(id) != Some(&1))
                || ones.dims != w.dims
                || element(g, w)? != Element::Bf16
                || y.dims != out.dims
            {
                return Err(format!("unexpected input norm at {}", n.name).into());
            }
            let mut fused = n.clone();
            fused.inputs[1] = w.clone();
            fused.outputs[0] = out.clone();
            l.ordinary(&fused, &params)?;
            bounds.extend((0..3).map(|_| (parts.len(), start..l.calls.len())));
            continue;
        }
        // (the gate and up products of a shared expert meet in the router's own activation)
        let dense = v.layout.geom.experts == 0;
        if dense && n.guid == "fp8_gemm_bf16" && n.name.starts_with('L') && n.name.ends_with("_gate_gemm") {
            let prefix = n.name.strip_suffix("gate_gemm").unwrap();
            let group = nodes.get(j..j + 5).ok_or("short activation section")?;
            for (i, (end, id)) in [
                ("gate_gemm", "fp8_gemm_bf16"),
                ("up_gemm", "fp8_gemm_bf16"),
                ("silu", "silu_fwd_bf16"),
                ("mul", "mult_fwd_bf16"),
                ("m_cast", "convert_to_fp8_bf16"),
            ]
            .iter()
            .enumerate()
            {
                if l.halves() {
                    break;
                }
                let item = &group[i];
                let p = g.node_attributes(NodeId(j + i));
                if item.guid != *id
                    || item.name != format!("{prefix}{end}")
                    || (i >= 2 && (p.iter().any(|&a| a != 0) || p.len() > 4))
                {
                    return Err(format!(
                        "unexpected activation {} {} {:?}",
                        item.name, item.guid, p
                    )
                    .into());
                }
                if i < 2 {
                    if g.node_attributes(NodeId(j)) != p {
                        return Err("unexpected projection attributes".into());
                    }
                    l.matrix(item, &params)?;
                    if !matches!(l.calls.pop(), Some(Call::Kernel(..)))
                        || l.calls.len() != start + i + 1
                    {
                        return Err("unrecognized projection lowering".into());
                    }
                }
            }
            if l.halves() {
                for (i, (end, id)) in [
                    ("gate_gemm", "fp8_gemm_bf16"),
                    ("up_gemm", "fp8_gemm_bf16"),
                    ("silu", "silu_fwd_bf16"),
                    ("mul", "mult_fwd_bf16"),
                    ("m_cast", "convert_to_fp8_bf16"),
                ]
                .iter()
                .enumerate()
                {
                    let p = g.node_attributes(NodeId(j + i));
                    if group[i].guid != *id
                        || group[i].name != format!("{prefix}{end}")
                        || (i >= 2 && (p.iter().any(|&a| a != 0) || p.len() > 4))
                        || (i == 1 && g.node_attributes(NodeId(j)) != p)
                    {
                        return Err(format!("unexpected split activation {}", group[i].name).into());
                    }
                }
                l.swiglu_halves(group, &counts, &params)?;
                for _ in 0..5 {
                    bounds.push((parts.len(), start..l.calls.len()));
                }
                continue;
            }
            l.swiglu(group, &counts)?;
            for i in [0, 1, 2, 2, 2] {
                bounds.push((parts.len(), start + i..start + i + 1));
            }
            continue;
        }
        if let Some(layer) = pages::layer(n.name).filter(|_| target && !v.packed) {
            let group = nodes.get(j..j + 4).ok_or("short attention")?;
            let fold: Vec<_> = g.node_attributes(NodeId(j + 3)).chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            let ranges = l.attention(layer, group, &fold).map_err(|e| format!("step {} attention of layer {layer}: {e}", v.t))?;
            bounds.extend(ranges.map(|r| (parts.len(), r)));
            continue;
        }
        let r = match n.guid {
            "gemm" | "batch_gemm" | "fp8_gemm_bf16" => l.matrix(n, &params),
            "convert_to_fp8_bf16" => l.convert(n, &params),
            crate::engine::direct_experts::NODE => l.experts(n, parts.len()),
            "gaudium_gdn_chunks" => l.chunks(n),
            _ => l.ordinary(n, &params),
        };
        r.map_err(|e| format!("step {} node {j} {}: {e}", v.t, n.name))?;
        bounds.push((parts.len(), start..l.calls.len()));
    }
    if !l.calls.is_empty() {
        parts.push(cut_off(&mut l, nodes[first].name.into()));
    }
    let waiting = std::mem::take(&mut l.experts);
    for &(NodeId(a), NodeId(b)) in deps {
        let ((ia, sa), (ib, sb)) = (&bounds[a], &bounds[b]);
        if ia > ib || a == b {
            return Err(format!("backwards explicit dependency {a}->{b}").into());
        }
        if ia == ib && sa != sb {
            for dest in sb.clone() {
                for src in sa.clone() {
                    parts[*ia].edges.push((src, dest))
                }
            }
        }
    }
    if v.whole.is_none()
        && v.layout.long()
        && (!v.pair || v.t == 512)
        && v.attention == super::commands::Attention::Full
        && target
    {
        pages::check_boundaries(&parts, &v.layout.geom)?;
    }
    for p in &parts {
        if !(1..=4096).contains(&p.len()) {
            return Err(format!("oversized section {} {}", p.name, p.len()).into());
        }
    }
    // TODO(proof #1217): the block starts at df_ids in the program of its own width.
    // TODO(proof #1217): a seed program holds target sections only.
    if target && v.layout.seed {
        if parts
            .iter()
            .any(|p| p.is_readout() || super::layout::drafter_field(&p.name))
        {
            return Err("drafter section in a DFusion seed program".into());
        }
    } else if target && matches!(v.t, 8 | 16) {
        let own = draft_sections(&v.layout.geom, v.t);
        let (head, before) = parts.split_last().ok_or("empty program")?;
        let first = before.len().checked_sub(own.len()).ok_or("missing draft sections")?;
        if !head.is_readout() || !before[first..].iter().map(|p| &p.name).eq(&own) {
            return Err("unexpected order of the drafter's sections".into());
        }
    } else if v.own.is_some() {
        // TODO(proof #1217): the context pass is the first part, the block all behind it.
        let shape = parts.split_last().is_some_and(|(head, before)| head.is_readout() && before.iter().map(|p| &*p.name).take(2).eq(["ctx_concat", "df_ids"]));
        if !shape {
            return Err("unexpected order of a lane's drafter".into());
        }
    }
    if target {
        order::schedule_gates(
            &nodes,
            &bounds,
            &mut parts,
            v.t,
            !l.split.ids.is_empty(),
            halves(&v),
            &v.layout.geom,
        )?;
        // A 512-row DeltaNet layer is one section of about a hundred
        // calls, and an attention layer's output projection and MLP
        // one of 19. Reissue each in an estimated best order.
        if list_order() && halves(&v) {
            // Two paired tiles merge any two sections, so estimate all.
            let min = if v.pair { 1 } else { LIST_MIN };
            list::estimate(&mut parts, &nodes, &bounds, &l.lib.texts, min)?;
        }
        #[cfg(test)]
        {
            let mut audited = 0;
            for section in &parts {
                audited +=
                    z_split::audit(section, l.lib, v.t, v.local.is_some_and(|b| b.whole()))?;
            }
            assert_eq!(audited, l.split.ids.len());
        }
    }
    if let Some(w) = v.whole {
        whole::name(&mut parts, &v, w)?;
    }
    experts::place(waiting, &mut parts, &mut (&mut *l.lib, dir))?;
    if v.pair && v.t == 512 {
        // The later tile repeats the 512-row kernels with list estimates.
        if !parts.iter().all(|p| p.list && p.cost.len() == p.len()) {
            return Err("paired 512-row tile needs list estimates".into());
        }
    } else if v.pair {
        stagger::estimate(&mut parts, &nodes, &bounds)?;
    } else {
        // The staggered plan repeats the ordinary T256 kernels. Count that
        // width once so splitting it does not change decode window placement.
        for part in &parts {
            l.lib.remember(part)?;
        }
    }
    Ok(parts)
}

/// The sections of the drafter at the end of a program of `t` rows, before its readout: its context
/// pass at every width but the first, and the parts of its block at a verify width, which the
/// program of the block's own width runs apart from the context.
// TODO(proof #1217): `lower` cuts a program at exactly these names.
pub(super) fn draft_sections(geom: &Geometry, t: u32) -> Vec<String> {
    let mut out = vec![];
    if t > 1 && geom.draft_layers > 0 {
        out.push("ctx_concat".to_string());
        if t == geom.draft_rows {
            out.push("df_ids".into());
        }
    }
    out
}

#[cfg(test)]
mod command_identity {
    use super::*;
    use g2cf_exec::arena::Arena;

    // A call takes the one program it meets; where a program with extent dimensions also meets a
    // call of an exact one (a 4,096-position program also meets the paged ones' extents), the
    // exact one. Every catalog program is the one its own dimensions select.
    #[test]
    fn a_call_takes_its_one_program_or_else_the_exact_one() -> Result<()> {
        assert_eq!(sole(&[1], |_| false), Some(1));
        assert_eq!(sole(&[1, 2], |&x| x == 2), Some(2));
        assert_eq!(sole(&[1, 2], |_| true), None);
        assert_eq!(sole(&[1, 2], |_| false), None);
        assert_eq!(sole::<u8>(&[], |_| true), None);
        let span = Arena::hbm(0x1001_6000_8000_0000, 4096)?.backing();
        let mut extents = 0;
        for e in super::super::catalog::entries().chain(super::super::sampler::entries()) {
            let args: Vec<Arg<'_>> = e
                .program
                .sig
                .ops
                .iter()
                .zip(e.program.sig.dims)
                .map(|(&elem, dims)| Arg {
                    elem,
                    // an extent at its bound (a whole cache of the paged programs)
                    dims: dims.iter().map(|&d| if crate::engine::direct_abi::fixed(&[d]) { d } else { d & !(1 << 31) }).collect(),
                    span,
                    name: "",
                })
                .collect();
            extents += usize::from(!e.program.sig.dims.iter().all(|d| crate::engine::direct_abi::fixed(d)));
            let p = match_program(e.guid, e.params, &args)?;
            assert!(std::ptr::eq(p.sig.dims, e.program.sig.dims), "{}", e.guid);
        }
        assert!(extents > 0);
        Ok(())
    }

    /// A step of any width and parity steers its layer once: from the plain sum, which a call before wrote, into the rows that the
    /// layers behind read.
    #[test]
    fn a_step_steers_its_layer_once() -> Result<()> {
        use crate::engine::qwen3::direct::{graphs_at, layout::STEER_OUT, tests::model, KV_CHUNK};
        for (fp8, at) in [(true, 20), (true, 23), (false, 20)] {
            let (s, d) = model(fp8);
            let gs = graphs_at(&s, &d, KV_CHUNK);
            let l = super::super::layout::Layout::plan_ctx_steered(&gs, true, KV_CHUNK, false, Some(at))?;
            let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
            let mut lib = Library::unread();
            for ((t, g), odd) in gs.iter().filter(|(t, _)| *t <= 16).flat_map(|x| [(x, false), (x, true)]) {
                let v = l.bind(slab, *t, odd)?;
                let after = v.part(STEER_OUT, l.geom.hidden as u64 * u64::from(*t) * 2)?;
                let parts = lower(g, v, &mut lib, Path::new(""), false)?;
                let calls: Vec<_> = parts.iter().flat_map(|p| &p.calls).collect();
                let steers: Vec<_> = calls.iter().enumerate().filter_map(|(i, c)| match c {
                    Call::Kernel(slot, io) if lib.texts.programs[*slot].file == crate::engine::direct_steer::STEER_KERNEL.file => Some((i, io)),
                    _ => None,
                }).collect();
                let [(i, io)] = steers[..] else { return Err(format!("fp8={fp8} T{t}: {} steering calls", steers.len()).into()) };
                assert_eq!(io.last().map(|x| x.buffer), Some(after), "fp8={fp8} T{t}");
                let touches = |c: &Call, b: Span| matches!(c, Call::Kernel(_, io) if io.iter().any(|x| x.buffer == b));
                assert!(calls[..i].iter().any(|c| touches(c, io[0].buffer)), "fp8={fp8} T{t}: the sum");
                assert!(!calls[..i].iter().any(|c| touches(c, after)), "fp8={fp8} T{t}: old rows");
                assert!(calls[i + 1..].iter().filter(|c| touches(c, after)).count() >= 2, "fp8={fp8} T{t}: the norm and the next layer");
            }
        }
        Ok(())
    }

    #[test]
    fn share_only_when_calls_and_control_match() -> Result<()> {
        let buf = Arena::hbm(0x1001_6000_8000_0000, 4096)?.backing();
        let tensor = Tensor::dense(buf.subspan(0, 128)?, &[32])?;
        let section = |slot, t| Section {
            name: "test".into(),
            order: GateOrder::default(),
            calls: vec![Call::Kernel(0, vec![tensor]), Call::Kernel(slot, vec![t])],
            edges: vec![(0, 1)],
            reuse: vec![],
            cost: vec![5, 6],
            list: false,
            pass: None,
        };
        let a = section(1, tensor);
        assert!(a.identical(&section(1, tensor)));
        assert!(!a.identical(&section(2, tensor)));
        let shifted = Tensor::dense(buf.subspan(128, 128)?, &[32])?;
        assert!(!a.identical(&section(1, shifted)));
        let reshaped = Tensor::dense(tensor.buffer, &[8, 4])?;
        assert!(!a.identical(&section(1, reshaped)));
        let mut changed = section(1, tensor);
        changed.edges.clear();
        assert!(!a.identical(&changed));
        changed = section(1, tensor);
        changed.order.runs.push((0, vec![1, 0].into()));
        assert!(!a.identical(&changed));
        changed = section(1, tensor);
        changed.cost[1] += 1;
        assert!(!a.identical(&changed));
        Ok(())
    }
}
