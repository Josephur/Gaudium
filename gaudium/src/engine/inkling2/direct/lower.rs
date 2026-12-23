//! An Inkling 2 graph lowered to Direct operations.
//!
//! The graphs are the ones the graph-compiler path builds (one model description, `inkling2.rs`).
//! Lowering keeps their creation order and maps each node:
//!
//! | graph node | Direct operation |
//! |---|---|
//! | `reshape` | none: the output is a view of the input's buffer |
//! | `gemm`, BF16 result | one `Gemm::bf16` per row block; a weight the graph reads as `[N, K]` whose K the packed `[N, K]` walk does not take is uploaded once as `[K, N]` |
//! | `batch_gemm`, F32 result | one `Fp32Gemm` per batch member, B as `[N, K]` or `[K, N]` as the node reads it |
//! | `gaudium_ik_*`, `gaudium_ga_rmsnorm`, `gather_fwd_bf16` | the pinned TPC text the glue would pick ([`super::kernels::lower`]) |
//!
//! Anything else is refused by name, so a graph change that Direct cannot run fails here, on the
//! host, before any device work.

use super::kernels::{self, Call, View};
use crate::synapse::ffi::SynDataType as Ty;
use crate::synapse::graph::{GraphBuilder, NodeId, NodeIoView};
use g2cf_exec::{arena::Span, packets::dag::Operation};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm};
use std::collections::{BTreeMap, BTreeSet};

/// The most rows one MME product takes (`Gemm::bf16`, `Fp32Gemm::new`).
pub(crate) const MAX_ROWS: u64 = 2048;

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
// TODO(rusty-bends-overhaul): Some(s) => s * (k / s) == k, (k / s) % 64 == 0, k / s <= MAX_K, and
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
    /// How B is stored on the device: `Nk` (N rows of K) or `Kn` (K rows of N).
    pub b: BLayout,
    /// F32 result (`Fp32Gemm`) or BF16 (`Gemm`).
    pub f32_out: bool,
    /// Equal slices of the reduction, each stored as its own FP32 part (`{m n, slices}` per batch
    /// member, summed afterwards); 1: one product per row block writes the result. A split
    /// product reads A slice-major (`{k / slices, m, slices}`), so that every slice is dense:
    /// with one row that is A as it is, with more A must come blocked (below).
    pub slices: u32,
    /// Column blocks of B and C, each `n / blocks` wide and stored block-major (`{n / blocks,
    /// rows, blocks}`): every block is one dense matrix. 1: B and C are whole.
    pub blocks: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Work {
    Tpc(Call),
    Matrix(Matrix),
}

/// One operand of an operation: the first `bytes` of a buffer, with the node's dims (a reshaped
/// view keeps its own dims and its buffer's address; a persistent buffer may be larger than one
/// graph's view of it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Operand {
    pub buffer: usize,
    pub dims: Vec<u64>,
    pub bytes: u64,
    pub dtype: Ty,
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
    /// Weights a product reads as `[K, N]`, by name with their `(N, K)`: uploaded transposed
    /// from the packed `[N, K]` layout.
    pub transposed: BTreeMap<String, (u64, u64)>,
    /// Runs of operations that are programs of their own, shared between graph uses
    /// ([`super::share::mark`]); empty as lowered.
    pub shared: Vec<std::ops::Range<usize>>,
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
// TODO(rusty-bends-overhaul): the product reads exactly the bytes of A, B and C the node's dims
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
    let d = |v: &crate::synapse::graph::TensorView<'_>, i: usize| v.dims.get(i).copied().unwrap_or(1);
    if ta || x.dims.len() != rank || w.dims.len() != rank || y.dims.len() != rank {
        return Err(format!("{}: product dims {:?} {:?} {:?}", n.name, x.dims, w.dims, y.dims));
    }
    let (k, m) = (d(x, 0), d(x, 1));
    let (wk, wn) = if tb { (d(w, 0), d(w, 1)) } else { (d(w, 1), d(w, 0)) };
    let batches = d(x, 2);
    if wk != k || d(y, 0) != wn || d(y, 1) != m || d(w, 2) != batches || d(y, 2) != batches {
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
    let parts = slices(k).ok_or_else(|| format!("{}: reduction {k} has no MME split", n.name))?;
    if parts > 1 && (f32_out || batches != 1 || (m * wn) % 128 != 0) {
        return Err(format!("{}: a split reduction needs one BF16 result of whole 128-element blocks", n.name));
    }
    let mut layout = if tb { BLayout::Nk } else { BLayout::Kn };
    // A BF16 result has no `[N, K]` form at this K: the weight is stored `[K, N]` instead.
    let transpose = !f32_out && tb && parts == 1;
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
        b: layout,
        f32_out: f32_out || parts > 1,
        slices: u32of(parts, "slices")?,
        blocks: 1,
    };
    Ok((mat, transpose))
}

/// Buffers stored expert-block-major: block width in elements and number of blocks.
type Blocked = BTreeMap<usize, (u64, u64)>;

/// The blocked expert form. The dense expert products of a wide prompt tile are wider than one
/// operation may be ([`MAX_TILES`]) and longer than one reduction ([`MAX_K`]), and a column
/// block or reduction slice of a row-major result is strided, which the graph checks refuse for
/// a whole-buffer write. So the gate-up expansion writes every block of experts as its own dense
/// matrix, the gate and up products run per block, the activation keeps the blocks, and the down
/// product reads one block per slice of its reduction. The arithmetic per element is unchanged.
fn block(work: Work, inputs: &mut [Operand], outputs: &mut [Operand], blocked: &mut Blocked) -> Result<Work, String> {
    let of = |blocked: &Blocked, v: &Operand| blocked.get(&v.buffer).copied();
    Ok(match work {
        Work::Tpc(c) if matches!(c.kernel, kernels::K::DeqW4Gu | kernels::K::DeqW8Gu) => {
            let (ef, wide, cols) = (u64::from(c.scalars[0]), outputs[0].dims[0], outputs[0].dims[1]);
            let ne = wide / ef;
            let eb = kernels::experts_per_block(ne, ef, MAX_K).ok_or("no expert block fits one reduction")?;
            if eb == ne {
                return Ok(Work::Tpc(c));
            }
            for o in outputs.iter_mut() {
                o.dims = vec![eb * ef, cols, ne / eb];
                blocked.insert(o.buffer, (eb * ef, ne / eb));
            }
            Work::Tpc(kernels::blocked(&c, eb)?)
        }
        Work::Tpc(c) if c.kernel == kernels::K::MoeAct => match (of(blocked, &inputs[0]), of(blocked, &inputs[1])) {
            (None, None) => Work::Tpc(c),
            (Some((w, nb)), Some(u)) if u == (w, nb) => {
                let (f, t) = (u64::from(c.scalars[0]), inputs[0].dims[1]);
                for v in inputs[..2].iter_mut().chain(&mut outputs[..1]) {
                    v.dims = vec![w, t, nb];
                }
                blocked.insert(outputs[0].buffer, (w, nb));
                Work::Tpc(kernels::blocked(&c, w / f)?)
            }
            _ => return Err("the gate and up rows are not blocked alike".into()),
        },
        Work::Matrix(mut m) => {
            if let Some((w, nb)) = of(blocked, &inputs[1]) {
                let n = u64::from(m.n);
                if m.b != BLayout::Kn || m.batches != 1 || m.slices != 1 || w * nb != n {
                    return Err(format!("a blocked B of {nb} x {w} for {m:?}"));
                }
                m.blocks = u32of(nb, "blocks")?;
                blocked.insert(outputs[0].buffer, (w, nb));
            }
            if let Some((w, nb)) = of(blocked, &inputs[0]) {
                if m.slices <= 1 || m.batches != 1 || m.blocks != 1 || w * nb != u64::from(m.k) || w > MAX_K {
                    return Err(format!("a blocked A of {nb} x {w} for {m:?}"));
                }
                // One slice of the reduction per block.
                m.slices = u32of(nb, "slices")?;
            }
            Work::Matrix(m)
        }
        w => {
            if inputs.iter().any(|v| of(blocked, v).is_some()) {
                return Err("reads a blocked buffer as a whole".into());
            }
            w
        }
    })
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
    // Union reshaped views into their buffer; a persistent tensor names the buffer.
    let mut parent: BTreeMap<usize, usize> = BTreeMap::new();
    fn find(p: &BTreeMap<usize, usize>, mut x: usize) -> usize {
        while let Some(&q) = p.get(&x) {
            x = q;
        }
        x
    }
    let mut info: BTreeMap<usize, (String, u64, bool)> = BTreeMap::new();
    for n in &nodes {
        for v in n.inputs.iter().chain(&n.outputs) {
            info.entry(v.id).or_insert_with(|| (v.name.to_string(), v.bytes, v.persistent && !transient(v.name)));
        }
    }
    for n in nodes.iter().filter(|n| n.guid == "reshape") {
        let ([x], [y]) = (n.inputs.as_slice(), n.outputs.as_slice()) else {
            return Err(format!("{}: reshape arity", n.name));
        };
        if x.bytes != y.bytes {
            return Err(format!("{}: reshape changes the bytes", n.name));
        }
        let (rx, ry) = (find(&parent, x.id), find(&parent, y.id));
        if rx == ry {
            continue;
        }
        let (px, py) = (info[&rx].2, info[&ry].2);
        if px && py {
            return Err(format!("{}: reshape between two persistent tensors", n.name));
        }
        if py {
            parent.insert(rx, ry);
        } else {
            parent.insert(ry, rx);
        }
    }
    let mut index: BTreeMap<usize, usize> = BTreeMap::new();
    let mut out = Lowered::default();
    let mut buffer = |id: usize, out: &mut Lowered| -> usize {
        let r = find(&parent, id);
        *index.entry(r).or_insert_with(|| {
            let (name, bytes, persistent) = info[&r].clone();
            out.buffers.push(Buffer { name, bytes, persistent });
            out.buffers.len() - 1
        })
    };
    let mut op_of = vec![None; nodes.len()];
    let mut blocked = Blocked::new();
    for (j, n) in nodes.iter().enumerate() {
        if n.guid == "reshape" {
            continue;
        }
        let attrs = g.node_attributes(NodeId(j));
        let work = match n.guid {
            "gemm" | "batch_gemm" => {
                let (m, transpose) = matrix(n, attrs)?;
                if transpose {
                    out.transposed.insert(n.inputs[1].name.to_string(), (u64::from(m.n), u64::from(m.k)));
                }
                Work::Matrix(m)
            }
            guid => {
                let view = |v: &crate::synapse::graph::TensorView<'_>| View { dims: v.dims.to_vec(), dtype: v.dtype };
                let ins: Vec<View> = n.inputs.iter().map(view).collect();
                let outs: Vec<View> = n.outputs.iter().map(view).collect();
                Work::Tpc(kernels::lower(guid, &ins, &outs, &words(attrs)).map_err(|e| format!("{}: {e}", n.name))?)
            }
        };
        let mut operand = |v: &crate::synapse::graph::TensorView<'_>| Operand {
            buffer: buffer(v.id, &mut out),
            dims: v.dims.to_vec(),
            bytes: v.bytes,
            dtype: v.dtype,
        };
        let mut inputs: Vec<Operand> = n.inputs.iter().map(&mut operand).collect();
        let mut outputs: Vec<Operand> = n.outputs.iter().map(&mut operand).collect();
        let work = block(work, &mut inputs, &mut outputs, &mut blocked).map_err(|e| format!("{}: {e}", n.name))?;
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
                    dims: vec![len, u64::from(m.slices)],
                    bytes: 4 * len * u64::from(m.slices),
                    dtype: Ty::Float,
                };
                out.buffers.push(Buffer { name: format!("{}#parts", n.name), bytes: parts.bytes, persistent: false });
                if m.m > 1 && !blocked.contains_key(&inputs[0].buffer) {
                    // A strided slice of a whole-buffer write is no view the graph checks accept.
                    return Err(format!("{}: a split reduction of {} rows reads an unblocked A", n.name, m.m));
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
            _ => return Err("a control edge names a reshape".into()),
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

fn bf(s: Span, pitch: u32) -> Bf16Matrix {
    Bf16Matrix::new(s.address(), s.bytes(), pitch)
}

/// `bytes`, a row-major BF16 `[rows, cols]` matrix, as `[cols, rows]`.
// TODO(rusty-bends-overhaul): out[c * rows + r] == in[r * cols + c] for every r < rows, c < cols.
pub(crate) fn transpose_bf16(bytes: &[u8], rows: u64, cols: u64) -> Result<Vec<u8>, String> {
    let (r, c) = (usize::try_from(rows).map_err(|e| e.to_string())?, usize::try_from(cols).map_err(|e| e.to_string())?);
    if r.checked_mul(c).and_then(|n| n.checked_mul(2)) != Some(bytes.len()) {
        return Err(format!("a [{rows}, {cols}] BF16 matrix is not {} bytes", bytes.len()));
    }
    let mut out = vec![0u8; bytes.len()];
    // Blocks of 64 x 64 keep both walks inside a few cache lines.
    const B: usize = 64;
    for r0 in (0..r).step_by(B) {
        for c0 in (0..c).step_by(B) {
            for i in r0..(r0 + B).min(r) {
                for j in c0..(c0 + B).min(c) {
                    let (from, to) = (2 * (i * c + j), 2 * (j * r + i));
                    out[to..to + 2].copy_from_slice(&bytes[from..from + 2]);
                }
            }
        }
    }
    Ok(out)
}

/// The MME operations of a product over the device views `a`, `b`, `c` (each the whole tensor,
/// every batch member; `c` holds every part of a split reduction): one per batch member, slice of
/// the reduction and block of at most [`MAX_ROWS`] rows.
// TODO(rusty-bends-overhaul): the operations write every byte of c exactly once and read only
// inside a and b.
pub(crate) fn products(p: Matrix, a: Span, b: Span, c: Span) -> Result<Vec<Operation>, String> {
    let (m, k, n) = (u64::from(p.m), u64::from(p.k), u64::from(p.n));
    let parts = u64::from(p.slices.max(1));
    let ks = k / parts;
    let out = if p.f32_out { 4 } else { 2 };
    let (sa, sb, sc) = (2 * m * k, 2 * k * n, out * m * n * parts);
    let batches = u64::from(p.batches);
    if k % parts != 0 || a.bytes() != sa * batches || b.bytes() != sb * batches || c.bytes() != sc * batches {
        return Err(format!("product views do not match {p:?}"));
    }
    if p.blocks > 1 {
        return blocked_products(p, a, b, c);
    }
    let e = |e: g2cf_mme_desc::LayoutError| format!("{p:?}: {e}");
    let kk = u32of(ks, "slice")?;
    let pitch_b = if p.b == BLayout::Nk { p.k } else { p.n };
    // From element `first` of a row-major view, the bytes through the end of the view.
    let from = |s: Span, first: u64| s.subspan(2 * first, s.bytes() - 2 * first).map_err(|e| e.to_string());
    let mut ops = Vec::new();
    for i in 0..batches {
        let sub = |s: Span, off: u64, len: u64| s.subspan(off, len).map_err(|e| e.to_string());
        let (xa, wb, yc) = (sub(a, i * sa, sa)?, sub(b, i * sb, sb)?, sub(c, i * sc, sc)?);
        for part in 0..parts {
            let w = match p.b {
                BLayout::Nk => from(wb, part * ks)?,
                BLayout::Kn => sub(wb, 2 * part * ks * n, 2 * ks * n)?,
            };
            let mut r0 = 0u64;
            while r0 < m {
                let rows = (m - r0).min(MAX_ROWS);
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
                        Operation::Fp32(Fp32Gemm::new(r, kk, nn, p.b, bf(x, kk), bf(w, pitch_b), y).map_err(e)?)
                    } else {
                        if p.b != BLayout::Kn {
                            return Err(format!("{p:?}: a BF16 product takes B as [K, N]"));
                        }
                        Operation::Gemm(Gemm::bf16(r, kk, nn, bf(x, kk), bf(w, p.n), bf(y, p.n)).map_err(e)?)
                    })
                };
                let whole = one(0, n)?;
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

/// The products of a blocked B and C (see [`Matrix::blocks`]): per block and row block, one
/// whole-reduction product of dense views.
fn blocked_products(p: Matrix, a: Span, b: Span, c: Span) -> Result<Vec<Operation>, String> {
    let (m, k, nb) = (u64::from(p.m), u64::from(p.k), u64::from(p.blocks));
    let w = u64::from(p.n) / nb;
    if p.slices != 1 || p.batches != 1 || p.b != BLayout::Kn || w * nb != u64::from(p.n) {
        return Err(format!("{p:?}: a blocked product takes one whole reduction and B as [K, N]"));
    }
    let out = if p.f32_out { 4 } else { 2 };
    let sub = |s: Span, off: u64, len: u64| s.subspan(off, len).map_err(|e| e.to_string());
    let e = |e: g2cf_mme_desc::LayoutError| format!("{p:?}: {e}");
    let (kk, ww) = (u32of(k, "reduction")?, u32of(w, "block")?);
    let mut ops = Vec::new();
    for j in 0..nb {
        let wb = sub(b, 2 * j * k * w, 2 * k * w)?;
        let mut r0 = 0;
        while r0 < m {
            let rows = (m - r0).min(MAX_ROWS);
            let r = u32of(rows, "rows")?;
            let x = sub(a, 2 * r0 * k, 2 * rows * k)?;
            let y = sub(c, out * (j * m * w + r0 * w), out * rows * w)?;
            ops.push(if p.f32_out {
                let y = Fp32Matrix::new(y.address(), y.bytes(), ww);
                Operation::Fp32(Fp32Gemm::new(r, kk, ww, p.b, bf(x, kk), bf(wb, ww), y).map_err(e)?)
            } else {
                Operation::Gemm(Gemm::bf16(r, kk, ww, bf(x, kk), bf(wb, ww), bf(y, ww)).map_err(e)?)
            });
            r0 += rows;
        }
    }
    Ok(ops)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_transposed_matrix_swaps_rows_and_columns() {
        let (r, c) = (3u64, 130u64);
        let m: Vec<u8> = (0..r * c).flat_map(|v| (v as u16).to_le_bytes()).collect();
        let t = transpose_bf16(&m, r, c).unwrap();
        for i in 0..r {
            for j in 0..c {
                let at = |b: &[u8], k: u64| u16::from_le_bytes([b[2 * k as usize], b[2 * k as usize + 1]]);
                assert_eq!(at(&t, j * r + i), at(&m, i * c + j));
            }
        }
        assert!(transpose_bf16(&m, r, c + 1).is_err());
    }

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
