//! An Inkling 2 graph lowered to Direct operations.
//!
//! The graphs are the ones the graph-compiler path builds (one model description, `inkling2.rs`).
//! Lowering keeps their creation order and maps each node:
//!
//! | graph node | Direct operation |
//! |---|---|
//! | `reshape` | none: the output is a view of the input's buffer |
//! | `gemm`, BF16 result | the shared packed walk over the weight as the checkpoint has it ([`crate::engine::direct_dense`]); a weight of a size it does not take is uploaded once as `[K, N]` and read by one `Gemm::bf16` per row block |
//! | `batch_gemm`, F32 result | `Fp32Gemm`s of up to 512 rows per batch member, B as `[N, K]` or `[K, N]` as the node reads it |
//! | `gaudium_ik_values` | the products the heads of a page share ([`crate::engine::direct_pages::joint`]) |
//! | `gaudium_ik_pages` | the attention of a wide tile page by page ([`super::pages`]), programs of its own |
//! | `gaudium_ik_experts` | the shared routed pass ([`crate::engine::direct_experts::pieces`]) |
//! | `gaudium_ik_*`, `gaudium_ga_rmsnorm`, `gather_fwd_bf16`, `add_fwd_bf16`, `concat` | the pinned TPC text the glue would pick ([`super::kernels::lower`]) |
//!
//! Anything else is refused by name, so a graph change that Direct cannot run fails here, on the
//! host, before any device work.

use super::kernels::{self, Call, View};
use super::pages::Paged;
use crate::engine::direct_experts::{pieces::{self, Pieced}, Step};
use crate::engine::direct_dense;
use crate::engine::direct_pages::{grid::part, joint::{Attend, PAGE}};
use crate::engine::inkling2::value_rows;
use crate::engine::direct_steer::{DOSE_CELL_BYTES, DOSE_ELEMS};
use crate::graph::{DataType as Ty, GraphBuilder, NodeId, NodeIoView, TensorView};
use g2cf_exec::{arena::Span, packets::dag::Operation};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm};
use std::collections::{BTreeMap, BTreeSet};

/// The most rows one MME product takes (`Gemm::bf16`, `Fp32Gemm::new`).
pub(crate) const MAX_ROWS: u64 = 2048;

/// Channels of a K/V head.
const WIDTH: u64 = 128;

/// Rows of one tile of an FP32 product ([`direct_dense::f32_tiles`]).
const TALL_ROWS: u32 = 512;

/// The most matrix-engine tiles one operation may take: a program's completion window counts
/// every tile of an operation at once and must stay below the completion group's depth (128).
pub(crate) const MAX_TILES: u32 = 64;

pub(crate) fn tiles(o: &Operation) -> u32 {
    match o {
        Operation::Gemm(g) => g.tile_count(),
        Operation::Fp32(g) => g.tile_count(),
        _ => 0,
    }
}
/// The longest reduction one full-K MME product takes; a longer one is split into slices.
pub(crate) const MAX_K: u64 = 8192;

/// The fewest slices of a reduction of `k` that each fit one product: equal slices, each a
/// multiple of 64 (`None`: no such split).
// TODO(proof #1217): Some(s) => s * (k / s) == k, (k / s) % 64 == 0, k / s <= MAX_K, and
// no smaller s has those properties.
pub(crate) fn slices(k: u64) -> Option<u64> {
    if k == 0 || k % 64 != 0 {
        return None;
    }
    (k.div_ceil(MAX_K)..=k / 64).find(|&s| k % s == 0 && (k / s) % 64 == 0)
}

/// One buffer of a lowered graph: a graph tensor that is not a view of another.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Buffer {
    pub name: String,
    pub bytes: u64,
    /// A named tensor that outlives the graph (weights, caches, rings, inputs and outputs).
    pub persistent: bool,
}

/// A matrix product as the node reads it: `C[m, n] = A[m, k] · B` per batch member.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Matrix {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub batches: u32,
    /// Members of A: product `i` of the batch takes member `i mod a_batches`.
    pub a_batches: u32,
    /// How B is stored on the device: `Nk` (N rows of K) or `Kn` (K rows of N).
    pub b: BLayout,
    /// F32 result (`Fp32Gemm`) or BF16 (`Gemm`).
    pub f32_out: bool,
    /// Equal slices of the reduction, each stored as its own FP32 part (`{m n, slices}` per batch
    /// member, summed afterwards); 1: one product per row block writes the result. A split
    /// product reads A slice-major (`{k / slices, m, slices}`), so that every slice is dense:
    /// with one row that is A as it is, with more A must come blocked (below).
    pub slices: u32,
}

/// Persistent buffer names used when `--steer` is configured on Inkling 2 Direct.
pub(crate) const STEER_IN: &str = "steer_in";
pub(crate) const STEER_DIR: &str = "steer_dir";
pub(crate) const STEER_DOSE: &str = "steer_dose";
pub(crate) const STEER_OUT: &str = "steer_out";

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Work {
    Tpc(Call),
    Matrix(Matrix),
    Values(Values),
    Pages(Paged),
    Experts(Experts),
    /// Shared `gaudium_steer` residual projection (`rows = rows_per_slot * slots`).
    Steer { rows: u32, slots: u32 },
}

/// The value products of one application: the probabilities of `t` tokens and the pages of its cache in,
/// each page's part of the answer out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Values {
    pub attend: Attend,
    pub t: u32,
    /// Positions of a page, and the pages.
    pub keys: u32,
    pub pages: u64,
}

impl Values {
    // TODO(proof #1217): the node's tensors hold what the products of its pages read and write,
    // and nothing else.
    fn of(n: &NodeIoView<'_>, params: &[u32]) -> Result<Self, String> {
        let bad = |what: &str| format!("{}: {what}", n.name);
        let ([p, v], [y], &[t]) = (&n.inputs[..], &n.outputs[..], params) else { return Err(bad("signature of the values")) };
        let (&[c, r, b], &[row, keys, pages]) = (p.dims, v.dims) else { return Err(bad("probabilities and values")) };
        if [p.dtype, v.dtype, y.dtype] != [Ty::Bf16, Ty::Bf16, Ty::Float] {
            return Err(bad("the formats of the values"));
        }
        let (rows, kv) = (u64::from(t), row / WIDTH);
        if t == 0 || pages == 0 || kv == 0 || row % WIDTH != 0 || r == 0 || r % rows != 0 || keys != c || c > PAGE || b != kv * pages {
            return Err(bad("the shapes of the values"));
        }
        let attend = value_rows(kv, r / rows);
        if y.dims != [WIDTH * attend.joint(t), r, b] {
            return Err(bad("the parts of the answer"));
        }
        Ok(Self { attend, t, keys: u32of(keys, "keys")?, pages })
    }

    /// The products over the probabilities, the values and the parts, page after page.
    // TODO(proof #1217): every page's products read the rows of that page alone.
    fn products(&self, [p, v, y]: [Span; 3]) -> Result<Vec<Operation>, String> {
        let page = |s: Span, i: u64| part(s, self.pages, i);
        let of = |i: u64| self.attend.sums(self.t, page(p, i)?, page(v, i)?, self.keys, page(y, i)?);
        let pages = (0..self.pages).map(of).collect::<Result<Vec<_>, _>>();
        Ok(pages.map_err(|e| e.to_string())?.into_iter().flatten().collect())
    }
}

/// The routed experts of one application: rows, ids and weights of their routes and the two
/// banks (of FP8 codes: and their column scales) in, the rows' sums and the pass's scratch out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Experts {
    pub pass: Pieced,
    /// Bits of the caps of the gate and up values.
    pub caps: [u32; 2],
}

impl Experts {
    fn of(n: &NodeIoView<'_>, caps: &[u32]) -> Result<Self, String> {
        let bad = |what: &str| format!("{}: {what}", n.name);
        let dims = |v: &TensorView<'_>| v.dims.iter().map(|&d| u32of(d, "dim")).collect::<Result<Vec<_>, _>>();
        let ([x, rid, rw, w12, w3, scales @ ..], [out, own], &[gate, up]) = (&n.inputs[..], &n.outputs[..], caps) else {
            return Err(bad("signature of the experts"));
        };
        let (&[h, t], &[k, _, ne, _]) = (&dims(x)?[..], &dims(w3)?[..]) else { return Err(bad("rows and banks of the experts")) };
        let f = dims(w3)?[1];
        let e = pieces::Experts::new(h, f, ne).ok_or_else(|| bad("experts without a pass"))?.coded(w12.dtype == Ty::Fp8_143);
        let pass = e.pass(t.into()).map_err(|e| bad(&e.to_string()))?;
        let routes = [u64::from(pieces::ROUTES), t.into()];
        let types = [x, rid, rw, w3, out].map(|v| v.dtype) == [Ty::Bf16, Ty::Int32, Ty::Float, w12.dtype, Ty::Bf16]
            && matches!(w12.dtype, Ty::Bf16 | Ty::Fp8_143)
            && scales.iter().all(|s| s.dtype == Ty::Bf16);
        let sizes: Vec<u64> = scales.iter().map(|s| s.bytes).collect();
        if !types || rid.dims != routes || rw.dims != routes || out.dims != x.dims || k * pieces::PIECES != h
            || [w12.bytes, w3.bytes] != e.banks() || sizes != e.bank_scales().map_or(vec![], Vec::from) || own.bytes != pass.scratch()
        {
            return Err(bad("operands of the experts"));
        }
        Ok(Self { pass, caps: [gate, up] })
    }

    /// The steps of the pass, its route words from byte `offset` of `storage` on.
    pub(crate) fn steps(&self, op: &Op, spans: &[Span], storage: Span, offset: u64) -> Result<Vec<(Step, Vec<usize>)>, String> {
        let v = |o: &Operand| super::bind::view(spans, o);
        let ([x, rid, rw, w12, w3, scales @ ..], [out, own]) = (&op.inputs[..], &op.outputs[..]) else {
            return Err(format!("{}: signature of the experts", op.node));
        };
        let layer = pieces::Layer {
            rid: v(rid)?,
            rw: v(rw)?,
            x: v(x)?,
            out: v(out)?,
            w12: v(w12)?,
            w3: v(w3)?,
            scales: match scales {
                [] => None,
                [s12, s3] => Some([v(s12)?, v(s3)?]),
                _ => return Err(format!("{}: scales of the experts", op.node)),
            },
            caps: self.caps.map(f32::from_bits),
            scratch: v(own)?,
        };
        self.pass.lower(&layer, storage, offset).map_err(|e| format!("{}: {e}", op.node))
    }
}

/// One operand of an operation: `bytes` of a buffer from `offset` on, with the node's dims (a reshaped
/// view keeps its own dims and its buffer's address; a part of a tensor lies inside it; a persistent
/// buffer may be larger than one graph's view of it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Operand {
    pub buffer: usize,
    pub offset: u64,
    pub dims: Vec<u64>,
    pub bytes: u64,
    pub dtype: Ty,
}

impl Operand {
    /// Whether the two share a byte.
    pub(crate) fn meets(&self, o: &Self) -> bool {
        self.buffer == o.buffer && self.offset < o.offset + o.bytes && o.offset < self.offset + self.bytes
    }
}

/// Where every tensor of a graph lies: in the buffer of another one from a byte on, or in its own.
#[derive(Default)]
struct Views {
    /// A tensor's holder and its byte there.
    inside: BTreeMap<usize, (usize, u64)>,
    /// Name, bytes, and whether another graph knows it.
    info: BTreeMap<usize, (String, u64, bool)>,
}

impl Views {
    fn find(&self, x: usize) -> (usize, u64) {
        let (mut at, mut offset) = (x, 0);
        while let Some(&(holder, o)) = self.inside.get(&at) {
            (at, offset) = (holder, offset + o);
        }
        (at, offset)
    }

    /// Tensor `part` is the bytes of `whole` from `offset` on.
    // TODO(proof #1217): a tensor another graph knows is never moved, and every view lies
    // inside its buffer.
    fn put(&mut self, node: &str, whole: usize, part: usize, offset: u64) -> Result<(), String> {
        let ((w, at), (p, inner)) = (self.find(whole), self.find(part));
        let at = at + offset;
        if w == p {
            return if at == inner { Ok(()) } else { Err(format!("{node}: a view of its own buffer at another place")) };
        }
        let free = |x: usize| !self.info[&x].2;
        let bytes = |x: usize| self.info[&x].1;
        if inner == 0 && free(p) && at + bytes(p) <= bytes(w) {
            self.inside.insert(p, (w, at));
        } else if at == 0 && free(w) && inner + bytes(w) <= bytes(p) {
            self.inside.insert(w, (p, inner));
        } else {
            return Err(format!("{node}: a view between two persistent tensors, or past its buffer"));
        }
        Ok(())
    }
}

/// Whether a node only names other parts of a buffer. Rows put together from tensors another graph
/// knows are copied.
fn is_view(n: &NodeIoView<'_>) -> bool {
    match n.guid {
        "reshape" | "split" => true,
        "concat" => n.inputs.iter().all(|v| !v.persistent),
        _ => false,
    }
}

/// One Direct operation: its work and its operands, inputs first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Op {
    pub node: String,
    pub work: Work,
    pub inputs: Vec<Operand>,
    pub outputs: Vec<Operand>,
}

/// A lowered graph.
#[derive(Clone, Debug, Default)]
pub(crate) struct Lowered {
    pub buffers: Vec<Buffer>,
    pub ops: Vec<Op>,
    /// Control edges `(before, after)` between operations, beside the ones data implies.
    pub control: Vec<(usize, usize)>,
    /// Weights a product reads as `[K, N]`, by name with their `[N, K]`: uploaded transposed.
    pub transposed: BTreeMap<String, [u64; 2]>,
}

impl Lowered {
    /// This graph and `next` behind it as one: a program of both needs no launch between them. What `next`
    /// reads of this one goes through persistent buffers, whose bytes order the operations ([`super::bind::edges`]).
    // TODO(proof #1217): every operand of next names the buffer it named, and no operation of next
    // comes before one of this graph.
    pub(crate) fn then(mut self, next: Self) -> Result<Self, String> {
        let (buffers, ops) = (self.buffers.len(), self.ops.len());
        self.buffers.extend(next.buffers);
        self.ops.extend(next.ops.into_iter().map(|mut op| {
            op.inputs.iter_mut().chain(&mut op.outputs).for_each(|v| v.buffer += buffers);
            op
        }));
        self.control.extend(next.control.into_iter().map(|(a, b)| (a + ops, b + ops)));
        for (name, dims) in next.transposed {
            if self.transposed.insert(name.clone(), dims).is_some_and(|d| d != dims) {
                return Err(format!("{name} is stored transposed in two shapes"));
            }
        }
        Ok(self)
    }
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks(4)
        .map(|v| {
            let mut b = [0; 4];
            b[..v.len()].copy_from_slice(v);
            u32::from_le_bytes(b)
        })
        .collect()
}

fn u32of(v: u64, what: &str) -> Result<u32, String> {
    u32::try_from(v).map_err(|_| format!("{what} {v} exceeds 32 bits"))
}

/// The matrix product of a `gemm` / `batch_gemm` node and whether its weight must be stored
/// `[K, N]` (only a persistent weight can be).
// TODO(proof #1217): the product reads exactly the bytes of A, B and C the node's dims
// give, with the node's transposition, and every dim fits its MME limit.
fn matrix(n: &NodeIoView<'_>, attrs: &[u8]) -> Result<(Matrix, bool), String> {
    let ([x, w], [y]) = (n.inputs.as_slice(), n.outputs.as_slice()) else {
        return Err(format!("{}: a product has two inputs and one output", n.name));
    };
    let (ta, tb) = match attrs {
        [a, b, ..] => (*a != 0, *b != 0),
        _ => return Err(format!("{}: product parameters", n.name)),
    };
    let batch = n.guid == "batch_gemm";
    let rank = if batch { 3 } else { 2 };
    let d = |v: &TensorView<'_>, i: usize| v.dims.get(i).copied().unwrap_or(1);
    if ta || x.dims.len() != rank || w.dims.len() != rank || y.dims.len() != rank {
        return Err(format!("{}: product dims {:?} {:?} {:?}", n.name, x.dims, w.dims, y.dims));
    }
    let (k, m) = (d(x, 0), d(x, 1));
    let (wk, wn) = if tb { (d(w, 0), d(w, 1)) } else { (d(w, 1), d(w, 0)) };
    let (batches, a_batches) = (d(w, 2), d(x, 2));
    if wk != k || d(y, 0) != wn || d(y, 1) != m || a_batches == 0 || batches % a_batches != 0 || d(y, 2) != batches {
        return Err(format!("{}: product dims {:?} {:?} {:?}", n.name, x.dims, w.dims, y.dims));
    }
    if x.dtype != Ty::Bf16 || w.dtype != Ty::Bf16 {
        return Err(format!("{}: product operands must be BF16", n.name));
    }
    let f32_out = match y.dtype {
        Ty::Float => true,
        Ty::Bf16 => false,
        t => return Err(format!("{}: product result {t:?}", n.name)),
    };
    // The packed walks reduce over more than one product's longest K themselves.
    let packed = batches == 1 && direct_dense::fits(u32of(k, "reduction")?, u32of(wn, "columns")?);
    let whole = packed && !f32_out && tb;
    let parts = if whole { 1 } else { slices(k).ok_or_else(|| format!("{}: reduction {k} has no MME split", n.name))? };
    if parts > 1 && (f32_out || batches != 1 || (m * wn) % 128 != 0) {
        return Err(format!("{}: a split reduction needs one BF16 result of whole 128-element blocks", n.name));
    }
    let mut layout = if tb { BLayout::Nk } else { BLayout::Kn };
    // A BF16 result takes `[N, K]` where the packed walks do; a weight of other sizes is stored
    // `[K, N]` instead.
    let transpose = !f32_out && tb && parts == 1 && !packed;
    if transpose {
        if !w.persistent || batches != 1 {
            return Err(format!("{}: a BF16 product of an activation read as [N, K]", n.name));
        }
        layout = BLayout::Kn;
    }
    let mat = Matrix {
        m: u32of(m, "rows")?,
        k: u32of(k, "reduction")?,
        n: u32of(wn, "columns")?,
        batches: u32of(batches, "batches")?,
        a_batches: u32of(a_batches, "batches")?,
        b: layout,
        f32_out: f32_out || parts > 1,
        slices: u32of(parts, "slices")?,
    };
    Ok((mat, transpose))
}

/// Lowers `g`. Every node maps or the graph is refused with the node's name.
pub(crate) fn lower(g: &GraphBuilder) -> Result<Lowered, String> {
    lower_with(g, &|_| false)
}

/// As [`lower`], with the named tensors `transient` accepts treated as the graph's own
/// intermediates (no other graph reads them).
pub(crate) fn lower_with(g: &GraphBuilder, transient: &dyn Fn(&str) -> bool) -> Result<Lowered, String> {
    let nodes = g.node_io_views();
    let deps = g.direct_dependencies()?;
    // Reshaped tensors, and the rows a tensor is split into or put together from, lie in one buffer;
    // a persistent tensor names it.
    let mut views = Views::default();
    for n in &nodes {
        for v in n.inputs.iter().chain(&n.outputs) {
            views.info.entry(v.id).or_insert_with(|| (v.name.to_string(), v.bytes, v.persistent && !transient(v.name)));
        }
    }
    for (j, n) in nodes.iter().enumerate().filter(|(_, n)| is_view(n)) {
        let (whole, parts) = match (n.guid, n.inputs.as_slice(), n.outputs.as_slice()) {
            ("concat", parts, [y]) => (y, parts),
            ("reshape" | "split", [x], parts) => (x, parts),
            _ => return Err(format!("{}: {} arity", n.name, n.guid)),
        };
        // (rows that follow one another are whole parts of the last dim)
        let axis = words(g.node_attributes(NodeId(j))).first().copied().unwrap_or(0) as usize;
        if n.guid != "reshape" && whole.dims.iter().skip(axis + 1).any(|&d| d != 1) {
            return Err(format!("{}: parts that are not contiguous", n.name));
        }
        if parts.iter().map(|p| p.bytes).sum::<u64>() != whole.bytes {
            return Err(format!("{}: {} changes the bytes", n.name, n.guid));
        }
        let mut at = 0;
        for p in parts {
            views.put(n.name, whole.id, p.id, at)?;
            at += p.bytes;
        }
    }
    let mut index: BTreeMap<usize, usize> = BTreeMap::new();
    let mut out = Lowered::default();
    let mut buffer = |id: usize, out: &mut Lowered| -> (usize, u64) {
        let (r, offset) = views.find(id);
        let at = *index.entry(r).or_insert_with(|| {
            let (name, bytes, persistent) = views.info[&r].clone();
            out.buffers.push(Buffer { name, bytes, persistent });
            out.buffers.len() - 1
        });
        (at, offset)
    };
    let mut op_of = vec![None; nodes.len()];
    for (j, n) in nodes.iter().enumerate() {
        if is_view(n) {
            continue;
        }
        let attrs = g.node_attributes(NodeId(j));
        // Some texts take their tensors as one row each, whatever the dims.
        let flat = kernels::flat(n.guid, &words(attrs));
        let dims = |v: &TensorView<'_>| if flat { vec![v.dims.iter().product()] } else { v.dims.to_vec() };
        let work = match n.guid {
            "gemm" | "batch_gemm" => {
                let (m, transpose) = matrix(n, attrs)?;
                if transpose {
                    out.transposed.insert(n.inputs[1].name.to_string(), [m.n, m.k].map(u64::from));
                }
                Work::Matrix(m)
            }
            crate::engine::inkling2::IK_VALUES => Work::Values(Values::of(n, &words(attrs))?),
            crate::engine::inkling2::IK_PAGES => Work::Pages(Paged::of(n, &words(attrs))?),
            crate::engine::inkling2::IK_EXPERTS => Work::Experts(Experts::of(n, &words(attrs))?),
            guid => {
                let view = |v: &TensorView<'_>| View { dims: dims(v), dtype: v.dtype };
                let ins: Vec<View> = n.inputs.iter().map(view).collect();
                let outs: Vec<View> = n.outputs.iter().map(view).collect();
                Work::Tpc(kernels::lower(guid, &ins, &outs, &words(attrs)).map_err(|e| format!("{}: {e}", n.name))?)
            }
        };
        let mut operand = |v: &TensorView<'_>| {
            let (buffer, offset) = buffer(v.id, &mut out);
            Operand { buffer, offset, dims: dims(v), bytes: v.bytes, dtype: v.dtype }
        };
        let mut inputs: Vec<Operand> = n.inputs.iter().map(&mut operand).collect();
        let outputs: Vec<Operand> = n.outputs.iter().map(&mut operand).collect();
        if let Work::Tpc(Call { kernel: kernels::K::Combine | kernels::K::CombineP | kernels::K::Dcomb, .. }) = &work {
            inputs[0].dims = kernels::parts(&inputs[0].dims);
        }
        if let Work::Tpc(c) = &work {
            // The element kinds the text was pinned with, in order.
            use g2cf_exec::tpc::Operand::{Input, Output};
            let kind = |v: &Operand| kernels::element(v.dtype).map_err(|e| format!("{}: {e}", n.name));
            let got = inputs
                .iter()
                .map(|v| kind(v).map(Input))
                .chain(outputs.iter().map(|v| kind(v).map(Output)))
                .collect::<Result<Vec<_>, String>>()?;
            if got != kernels::operands(c.kernel) {
                return Err(format!("{}: operand kinds {got:?} do not match {}", n.name, kernels::DEFS[c.kernel as usize].file));
            }
        }
        op_of[j] = Some(out.ops.len());
        match work {
            Work::Matrix(m) if m.slices > 1 => {
                // The parts, then their sum into the node's result.
                let len = u64::from(m.m) * u64::from(m.n);
                let parts = Operand {
                    buffer: out.buffers.len(),
                    offset: 0,
                    dims: vec![len, u64::from(m.slices)],
                    bytes: 4 * len * u64::from(m.slices),
                    dtype: Ty::Float,
                };
                out.buffers.push(Buffer { name: format!("{}#parts", n.name), bytes: parts.bytes, persistent: false });
                if m.m > 1 {
                    // A strided slice of a whole-buffer write is no view the graph checks accept.
                    return Err(format!("{}: a split reduction of {} rows reads strided slices", n.name, m.m));
                }
                out.ops.push(Op { node: n.name.to_string(), work, inputs, outputs: vec![parts.clone()] });
                let y = Operand { dims: vec![len], ..outputs[0].clone() };
                let call = kernels::sum(len, u64::from(m.slices)).map_err(|e| format!("{}: {e}", n.name))?;
                out.ops.push(Op { node: format!("{}#sum", n.name), work: Work::Tpc(call), inputs: vec![parts], outputs: vec![y] });
            }
            work => out.ops.push(Op { node: n.name.to_string(), work, inputs, outputs }),
        }
    }
    for &(a, b) in deps {
        match (op_of[a.0], op_of[b.0]) {
            (Some(x), Some(y)) => out.control.push((x, y)),
            _ => return Err("a control edge names a view".into()),
        }
    }
    let both: BTreeSet<_> = out
        .ops
        .iter()
        .filter_map(|o| match o.work {
            Work::Matrix(m) if m.b == BLayout::Nk => Some(out.buffers[o.inputs[1].buffer].name.clone()),
            _ => None,
        })
        .filter(|n| out.transposed.contains_key(n))
        .collect();
    if let Some(n) = both.first() {
        return Err(format!("weight {n} is read both as [N, K] and as [K, N]"));
    }
    Ok(out)
}

/// Inserts one `gaudium_steer` projection right after the unique writer of `A{app}_out` in a
/// decode or multi-lane step graph: the writer is redirected to persistent [`STEER_IN`] (preserving
/// the unsteered residual for `GAUDIUM_STEER_VERIFY=1` and future step taps), and `A{app}_steer`
/// immediately projects [`STEER_IN`] into `A{app}_out` before every downstream reader.
// TODO(proof #1217): `A{app}_out` has a single whole-buffer writer with no earlier reader;
// redirecting that writer to `steer_in` and inserting `A{app}_steer` at `w + 1` leaves every
// downstream consumer reading the projected residual and `steer_in` holding the exact unsteered rows.
pub(crate) fn inject_steer(l: &mut Lowered, app: usize, hid: u64, slots: u32) -> Result<(), String> {
    if hid == 0 || !hid.is_multiple_of(128) || slots == 0 {
        return Err(format!("invalid steering geometry: hid={hid}, slots={slots}"));
    }
    let out_name = format!("A{app}_out");
    let out_idx = l
        .buffers
        .iter()
        .position(|b| b.name == out_name)
        .ok_or_else(|| format!("steer: step graph has no buffer {out_name}"))?;
    let out_buf = &l.buffers[out_idx];
    if !out_buf.persistent {
        return Err(format!("steer: {out_name} must be persistent"));
    }
    let row_bytes = 2 * hid;
    if out_buf.bytes == 0 || !out_buf.bytes.is_multiple_of(row_bytes) {
        return Err(format!("steer: {out_name} size {} is not a multiple of row bytes {row_bytes}", out_buf.bytes));
    }
    let rows_u64 = out_buf.bytes / row_bytes;
    if !rows_u64.is_multiple_of(u64::from(slots)) {
        return Err(format!("steer: {out_name} has {rows_u64} rows, not divisible by {slots} slots"));
    }
    let rows = u32of(rows_u64, "steer rows")?;
    let out_bytes = out_buf.bytes;

    let writers: Vec<usize> = l
        .ops
        .iter()
        .enumerate()
        .filter(|(_, op)| op.outputs.iter().any(|v| v.buffer == out_idx))
        .map(|(i, _)| i)
        .collect();
    if writers.is_empty() {
        return Err(format!("steer: no writer of {out_name}"));
    }
    // Every writer writes a disjoint slice of `out_name`, together covering `[0..out_bytes)` once
    // (1 whole-buffer writer on 1 lane, `slots` contiguous per-lane slice writers on `slots` lanes).
    let mut covered: Vec<(u64, u64)> = writers
        .iter()
        .flat_map(|&w| l.ops[w].outputs.iter().filter(|v| v.buffer == out_idx).map(|v| (v.offset, v.offset + v.bytes)))
        .collect();
    covered.sort_unstable();
    let mut pos = 0u64;
    for &(lo, hi) in &covered {
        if lo != pos || hi <= lo {
            return Err(format!("steer: writers of {out_name} do not partition 0..{out_bytes} cleanly ({covered:?})"));
        }
        pos = hi;
    }
    if pos != out_bytes {
        return Err(format!("steer: writers of {out_name} cover {pos} of {out_bytes} bytes"));
    }
    let last_w = *writers.last().expect("writers non-empty");
    if l.ops[..=last_w].iter().any(|op| op.inputs.iter().any(|v| v.buffer == out_idx)) {
        return Err(format!("steer: {out_name} is read before or during its writer {}", l.ops[last_w].node));
    }

    let in_idx = l.buffers.len();
    l.buffers.push(Buffer { name: STEER_IN.into(), bytes: out_bytes, persistent: true });
    let dir_idx = l.buffers.len();
    l.buffers.push(Buffer { name: STEER_DIR.into(), bytes: 4 * hid, persistent: true });
    let dose_bytes = DOSE_CELL_BYTES * u64::from(slots);
    let dose_idx = l.buffers.len();
    l.buffers.push(Buffer { name: STEER_DOSE.into(), bytes: dose_bytes, persistent: true });

    for &w in &writers {
        for v in &mut l.ops[w].outputs {
            if v.buffer == out_idx {
                v.buffer = in_idx;
            }
        }
    }
    let steer_op = Op {
        node: format!("A{app}_steer"),
        work: Work::Steer { rows, slots },
        inputs: vec![
            Operand { buffer: in_idx, offset: 0, dims: vec![hid, rows_u64], bytes: out_bytes, dtype: Ty::Bf16 },
            Operand { buffer: dir_idx, offset: 0, dims: vec![hid], bytes: 4 * hid, dtype: Ty::Float },
            Operand { buffer: dose_idx, offset: 0, dims: vec![DOSE_ELEMS, u64::from(slots)], bytes: dose_bytes, dtype: Ty::Float },
        ],
        outputs: vec![
            Operand { buffer: out_idx, offset: 0, dims: vec![hid, rows_u64], bytes: out_bytes, dtype: Ty::Bf16 },
        ],
    };
    l.ops.insert(last_w + 1, steer_op);
    for (a, b) in &mut l.control {
        if *a > last_w {
            *a += 1;
        }
        if *b > last_w {
            *b += 1;
        }
    }
    Ok(())
}

/// One-op lowered prompt steering pass: reads persistent [`STEER_IN`], [`STEER_DIR`], and
/// [`STEER_DOSE`] (1 slot) and writes [`STEER_OUT`] (bound to `Slot::Src(steer_app + 1)`).
// TODO(proof #1217): single-op graph with disjoint persistent buffers matching STEER_KERNEL.
pub(crate) fn prompt_steer(hid: u64, rows: u64) -> Result<Lowered, String> {
    if hid == 0 || !hid.is_multiple_of(128) || rows == 0 {
        return Err(format!("invalid prompt steering geometry: hid={hid}, rows={rows}"));
    }
    let rows_u32 = u32of(rows, "prompt steer rows")?;
    let act_bytes = 2 * hid * rows;
    let dir_bytes = 4 * hid;
    let dose_bytes = DOSE_CELL_BYTES;
    Ok(Lowered {
        buffers: vec![
            Buffer { name: STEER_IN.into(), bytes: act_bytes, persistent: true },
            Buffer { name: STEER_DIR.into(), bytes: dir_bytes, persistent: true },
            Buffer { name: STEER_DOSE.into(), bytes: dose_bytes, persistent: true },
            Buffer { name: STEER_OUT.into(), bytes: act_bytes, persistent: true },
        ],
        ops: vec![Op {
            node: "prompt_steer".into(),
            work: Work::Steer { rows: rows_u32, slots: 1 },
            inputs: vec![
                Operand { buffer: 0, offset: 0, dims: vec![hid, rows], bytes: act_bytes, dtype: Ty::Bf16 },
                Operand { buffer: 1, offset: 0, dims: vec![hid], bytes: dir_bytes, dtype: Ty::Float },
                Operand { buffer: 2, offset: 0, dims: vec![DOSE_ELEMS, 1], bytes: dose_bytes, dtype: Ty::Float },
            ],
            outputs: vec![
                Operand { buffer: 3, offset: 0, dims: vec![hid, rows], bytes: act_bytes, dtype: Ty::Bf16 },
            ],
        }],
        control: Vec::new(),
        transposed: BTreeMap::new(),
    })
}

fn bf(s: Span, pitch: u32) -> Bf16Matrix {
    Bf16Matrix::new(s.address(), s.bytes(), pitch)
}

/// The matrix operations of `op` over `views`, its operands with the inputs first; none of other work.
pub(crate) fn matrices(op: &Op, views: &[Span]) -> Result<Vec<Operation>, String> {
    let ops = match (&op.work, views) {
        (Work::Matrix(m), &[a, b, c]) => products(*m, a, b, c),
        (Work::Values(v), &[p, values, y]) => v.products([p, values, y]),
        _ => Err("no product of two operands".into()),
    };
    ops.map_err(|e| format!("{}: {e}", op.node))
}

/// The MME operations of a product over the device views `a`, `b`, `c` (each the whole tensor,
/// every batch member it has; `c` holds every part of a split reduction): one per batch member, slice of
/// the reduction and block of at most [`MAX_ROWS`] rows.
// TODO(proof #1217): the operations write every byte of c exactly once and read only
// inside a and b.
pub(crate) fn products(p: Matrix, a: Span, b: Span, c: Span) -> Result<Vec<Operation>, String> {
    let (m, k, n) = (u64::from(p.m), u64::from(p.k), u64::from(p.n));
    let parts = u64::from(p.slices.max(1));
    let ks = k / parts;
    let out = if p.f32_out { 4 } else { 2 };
    let (sa, sb, sc) = (2 * m * k, 2 * k * n, out * m * n * parts);
    let batches = u64::from(p.batches);
    if k % parts != 0 || a.bytes() != sa * u64::from(p.a_batches) || b.bytes() != sb * batches || c.bytes() != sc * batches {
        return Err(format!("product views do not match {p:?}"));
    }
    let e = |e: g2cf_mme_desc::LayoutError| format!("{p:?}: {e}");
    let kk = u32of(ks, "slice")?;
    let pitch_b = if p.b == BLayout::Nk { p.k } else { p.n };
    // From element `first` of a row-major view, the bytes through the end of the view.
    let from = |s: Span, first: u64| s.subspan(2 * first, s.bytes() - 2 * first).map_err(|e| e.to_string());
    let mut ops = Vec::new();
    for i in 0..batches {
        let sub = |s: Span, off: u64, len: u64| s.subspan(off, len).map_err(|e| e.to_string());
        let (xa, wb, yc) = (sub(a, i % u64::from(p.a_batches) * sa, sa)?, sub(b, i * sb, sb)?, sub(c, i * sc, sc)?);
        if parts == 1 && p.f32_out {
            // Tall one-tile products where the columns fit one.
            if let Ok(tall) = direct_dense::f32_tiles(p.m, p.k, p.n, p.b, [TALL_ROWS, p.n], [xa, wb, yc]) {
                ops.extend(tall.into_iter().map(Operation::Fp32));
                continue;
            }
        } else if parts == 1 && p.b == BLayout::Nk {
            for (first, rows) in direct_dense::row_blocks(p.m) {
                let part = |s: Span, row: u64| sub(s, u64::from(first) * row, u64::from(rows) * row);
                let g = direct_dense::bf16_nk_by(direct_dense::ROUTED_COLUMNS, rows, p.k, p.n, [part(xa, 2 * k)?, wb, part(yc, 2 * n)?]);
                ops.push(Operation::Gemm(g.map_err(e)?));
            }
            continue;
        }
        for part in 0..parts {
            let w = match p.b {
                BLayout::Nk => from(wb, part * ks)?,
                BLayout::Kn => sub(wb, 2 * part * ks * n, 2 * ks * n)?,
            };
            let (mut r0, mut most) = (0u64, MAX_ROWS);
            while r0 < m {
                let rows = (m - r0).min(most);
                let r = u32of(rows, "rows")?;
                // Slice-major A (row-major when the reduction is whole): slice `part`, row `r0`.
                let x = from(xa, part * m * ks + r0 * ks)?;
                let y = sub(yc, out * (part * m * n + r0 * n), out * rows * n)?;
                // One product of columns c0 .. c0 + cols of this row block.
                let one = |c0: u64, cols: u64| -> Result<Operation, String> {
                    let nn = u32of(cols, "columns")?;
                    let w = match p.b {
                        BLayout::Nk => from(w, c0 * k)?,
                        BLayout::Kn => from(w, c0)?,
                    };
                    let y = y.subspan(out * c0, y.bytes() - out * c0).map_err(|e| e.to_string())?;
                    Ok(if p.f32_out {
                        let y = Fp32Matrix::new(y.address(), y.bytes(), p.n);
                        let g = Fp32Gemm::new(r, kk, nn, p.b, bf(x, kk), bf(w, pitch_b), y).map_err(e)?;
                        Operation::Fp32(direct_dense::preserve_qualified_short_rows(g))
                    } else {
                        if p.b != BLayout::Kn {
                            return Err(format!("{p:?}: a BF16 product takes B as [K, N]"));
                        }
                        Operation::Gemm(Gemm::bf16(r, kk, nn, bf(x, kk), bf(w, p.n), bf(y, p.n)).map_err(e)?)
                    })
                };
                let whole = one(0, n)?;
                if tiles(&whole) > MAX_TILES && rows > 64 {
                    // Fewer rows an operation, so that it fits a completion window.
                    most = (rows / 2).next_multiple_of(64);
                    continue;
                }
                if tiles(&whole) <= MAX_TILES || rows > 1 {
                    // A wider row block stays whole: its column blocks would be strided writes.
                    ops.push(whole);
                } else {
                    // One row: column blocks are dense, each within the completion window.
                    let mut pieces = u64::from(tiles(&whole)).div_ceil(u64::from(MAX_TILES));
                    let blocks = loop {
                        let cols = n.div_ceil(pieces).next_multiple_of(128);
                        let blocks: Vec<Operation> = (0..n.div_ceil(cols))
                            .map(|j| one(j * cols, cols.min(n - j * cols)))
                            .collect::<Result<_, _>>()?;
                        if blocks.iter().all(|o| tiles(o) <= MAX_TILES) {
                            break blocks;
                        }
                        pieces += 1;
                    };
                    ops.extend(blocks);
                }
                r0 += rows;
            }
        }
    }
    Ok(ops)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_reductions_split_into_equal_slices() {
        assert_eq!(slices(2304), Some(1));
        assert_eq!(slices(8192), Some(1));
        assert_eq!(slices(147_456), Some(18));
        assert_eq!(slices(8256), Some(3));
        assert_eq!(slices(8192 + 64 * 3), Some(131));
        assert_eq!(slices(100), None);
        for k in (64..=200_000).step_by(64) {
            let s = slices(k).unwrap();
            assert!(k % s == 0 && (k / s) % 64 == 0 && k / s <= MAX_K);
        }
    }
}
