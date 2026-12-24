//! The Direct programs of a bound graph: its operations cut, in order, into programs the DAG
//! constructor takes, and the nodes of each with their waits.
//!
//! An operation is one node (a kernel launch) or several (one per product of a matrix operation,
//! [`super::lower::products`], or the steps of an expert pass). A consumer waits for every product
//! of its producer; an operation with more than [`LANES`] products runs them as [`LANES`] chains,
//! and a consumer waits for the chains' ends. Programs of one graph run as a drained sequence, so
//! a wait never crosses a program boundary.
//!
//! The session routes experts, so no program writes bytes an earlier operation of it touched.

use super::bind;
use super::kernels::Call;
use super::lower::{self, Lowered, Op, Work};
use crate::engine::direct_experts::{pieces::Pieced, routes::Routes, Step};
use g2cf_exec::{
    arena::Span,
    packets::dag::{Node, Operation},
    tpc::Tensor,
};
use std::ops::Range;

/// Nodes of one program (the tiled constructor's logical bound).
pub(crate) const MAX_NODES: usize = 4096;
/// Waits of one node (the DAG packet's bound).
pub(crate) const MAX_WAITS: usize = 64;
/// Products of one operation a consumer waits for directly.
pub(crate) const LANES: usize = 8;

/// One program: a run of consecutive operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Program {
    pub ops: Range<usize>,
    pub nodes: usize,
}

/// What a caller binds to its staged kernels: a launch of the graph's table with its tensors,
/// a step of an expert pass, or a shared activation steering projection.
pub(crate) enum Launch<'a> {
    Table(&'a Call, Vec<Tensor>),
    Expert(Step),
    Steer { spans: [Span; 4], hid: u32, rows_per_slot: u32, slots: u32 },
}

/// Binds one launch of an operation.
pub(crate) type Bind<'a> = dyn FnMut(&Op, Launch<'_>) -> Result<Operation, String> + 'a;

/// The products of a matrix operation.
fn products(op: &Op, m: lower::Matrix, spans: &[Span]) -> Result<Vec<Operation>, String> {
    let v = |o: &lower::Operand| bind::view(spans, o);
    let ops = lower::products(m, v(&op.inputs[0])?, v(&op.inputs[1])?, v(&op.outputs[0])?).map_err(|e| format!("{}: {e}", op.node))?;
    if let Some(t) = ops.iter().map(lower::tiles).find(|&t| t > lower::MAX_TILES) {
        return Err(format!("{}: a product of {t} tiles, at most {}", op.node, lower::MAX_TILES));
    }
    Ok(ops)
}

/// What one operation puts in a program.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Size {
    pub nodes: usize,
    /// Matrix descriptors of its plain products.
    pub plain: u32,
    /// Those of its routed ones.
    pub routed: u32,
}

impl Size {
    pub(crate) fn of(op: &Op, spans: &[Span]) -> Result<Self, String> {
        Ok(match &op.work {
            Work::Tpc(_) | Work::Steer { .. } => Self { nodes: 1, ..Self::default() },
            Work::Matrix(m) => {
                let ops = products(op, *m, spans)?;
                Self { nodes: ops.len(), plain: ops.iter().map(lower::tiles).sum(), routed: 0 }
            }
            Work::Experts(e) => Self { nodes: e.pass.steps(), plain: 0, routed: e.pass.descriptors() },
        })
    }

    /// Completions the operation signals: every launch and every descriptor counts.
    fn completions(self, op: &Op) -> u32 {
        let launches = match op.work {
            Work::Matrix(_) => 0,
            _ => self.nodes as u32,
        };
        launches + self.plain + self.routed
    }
}

/// What the matrix engine reports of a run of a program.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Census {
    pub plain: u32,
    /// The expert passes, all of one shape, and how many.
    pub passes: Option<(Pieced, u64)>,
}

impl Census {
    fn of(l: &Lowered, spans: &[Span], p: &Program) -> Result<Self, String> {
        let mut c = Self::default();
        for op in &l.ops[p.ops.clone()] {
            c.plain += Size::of(op, spans)?.plain;
            if let Work::Experts(e) = &op.work {
                let (pass, n) = c.passes.unwrap_or((e.pass, 0));
                if pass != e.pass {
                    return Err(format!("{}: expert passes of two shapes in one program", op.node));
                }
                c.passes = Some((pass, n + 1));
            }
        }
        Ok(c)
    }

    /// Whether a run completed every descriptor: the plain ones as they are, the routed ones by
    /// their words (the firmware skips the slots a route table leaves empty).
    // TODO(rusty-bends-overhaul): no run counts as done with a descriptor missing, or skipped or
    // routed where the program has a plain one.
    pub(crate) fn check(&self, patched: u32, skipped: u32, plain: u32) -> Result<(), String> {
        let routed = match self.passes {
            Some((pass, n)) => pass.ran(n, patched.into(), skipped.into()),
            None => (patched, skipped) == (0, 0),
        };
        if routed && plain == self.plain {
            return Ok(());
        }
        Err(format!("invalid matrix completions: {patched} routed, {skipped} skipped, {plain} plain for {self:?}"))
    }
}

/// The launches of each application of a step (its `A{a}_` operations), bound on a synthetic
/// arena: the counts depend only on the shapes.
// TODO(rusty-bends-overhaul): the counts sum the node counts of the operations of each
// application, and every operation named A{a}_ is counted once under a.
#[cfg(test)]
pub(crate) fn launches_per_application(l: &Lowered) -> Result<std::collections::BTreeMap<usize, usize>, String> {
    let total: u64 = l.buffers.iter().map(|b| bind::up(b.bytes)).sum::<Result<u64, String>>()?;
    let mut arena = g2cf_exec::arena::Arena::hbm(0x1001_6000_0000_0000, total.next_multiple_of(1 << 21).max(1 << 21)).map_err(|e| e.to_string())?;
    let spans: Vec<Span> =
        l.buffers.iter().map(|b| arena.persistent(bind::up(b.bytes)?, bind::ALIGN).map_err(|e| e.to_string())).collect::<Result<_, _>>()?;
    let mut out = std::collections::BTreeMap::new();
    for op in &l.ops {
        let Some(a) = op.node.strip_prefix('A').and_then(|r| r.split('_').next()).and_then(|n| n.parse::<usize>().ok()) else {
            continue;
        };
        *out.entry(a).or_insert(0) += Size::of(op, &spans)?.nodes;
    }
    Ok(out)
}

/// The operation behind every node of program `p`, in node order.
pub(crate) fn labels(l: &Lowered, spans: &[Span], p: &Program) -> Result<Vec<String>, String> {
    let mut out = Vec::with_capacity(p.nodes);
    for op in &l.ops[p.ops.clone()] {
        out.extend(std::iter::repeat_n(op.node.clone(), Size::of(op, spans)?.nodes));
    }
    Ok(out)
}

/// The programs of `l` bound at `spans`: as few as hold every operation in order with at most
/// [`MAX_NODES`] nodes each.
pub(crate) fn programs(l: &Lowered, spans: &[Span]) -> Result<Vec<Program>, String> {
    cut(l, spans, MAX_NODES, |_, size| size.nodes)
}

/// Completions of one program of [`plain`]: a plain program is one completion window, whose group
/// is 128 deep. An operation that alone has more is a program of its own.
const PLAIN_COMPLETIONS: usize = 96;

/// The programs of `l` for a queue trace, which does not take the windowed schedule: at most
/// [`PLAIN_COMPLETIONS`] completions each.
pub(crate) fn plain(l: &Lowered, spans: &[Span]) -> Result<Vec<Program>, String> {
    cut(l, spans, PLAIN_COMPLETIONS, |op, size| size.completions(op) as usize)
}

/// Whether a program may begin at each operation of `l`: not among the operations that write the
/// parts of an intermediate a later one reads as a whole. The DAG constructor takes such a read
/// only with all of its writers in the program or none.
fn whole(l: &Lowered) -> Vec<bool> {
    let mut writers: Vec<Vec<(usize, &lower::Operand)>> = vec![Vec::new(); l.buffers.len()];
    let mut may = vec![true; l.ops.len()];
    for (i, op) in l.ops.iter().enumerate() {
        for v in op.inputs.iter().filter(|v| !l.buffers[v.buffer].persistent) {
            let mut parts = writers[v.buffer].iter().filter(|(_, o)| o.meets(v)).map(|w| w.0);
            if let Some(first) = parts.next() {
                may[first + 1..=parts.last().unwrap_or(first)].fill(false);
            }
        }
        op.outputs.iter().for_each(|v| writers[v.buffer].push((i, v)));
    }
    may
}

/// The operations of `l` in order, in few programs of at most `limit` of `cost` each (an operation
/// that alone has more is one), cut before an operation that writes bytes the program touched
/// before, and where [`whole`] allows it.
// TODO(rusty-bends-overhaul): the ranges partition 0..l.ops.len() in order, and no operation of a
// program writes a byte an earlier operation of the program read or wrote.
fn cut(l: &Lowered, spans: &[Span], limit: usize, cost: impl Fn(&Op, Size) -> usize) -> Result<Vec<Program>, String> {
    let sizes = l.ops.iter().map(|op| Size::of(op, spans)).collect::<Result<Vec<_>, _>>()?;
    if let Some((op, size)) = l.ops.iter().zip(&sizes).find(|(_, size)| size.nodes > MAX_NODES) {
        return Err(format!("{}: {} products exceed one program", op.node, size.nodes));
    }
    let may = whole(l);
    let mut out: Vec<Program> = Vec::new();
    let mut touched: Vec<Vec<&lower::Operand>> = vec![Vec::new(); l.buffers.len()];
    let mut start = 0;
    while start < l.ops.len() {
        touched.iter_mut().for_each(Vec::clear);
        let (mut end, mut spent) = (start, 0);
        while let Some(op) = l.ops.get(end) {
            spent += cost(op, sizes[end]);
            let rewrites = op.outputs.iter().any(|v| touched[v.buffer].iter().any(|o| o.meets(v)));
            if end > start && (spent > limit || rewrites) {
                end = (start + 1..=end).rev().find(|&at| may[at]).unwrap_or(end);
                break;
            }
            op.inputs.iter().chain(&op.outputs).for_each(|v| touched[v.buffer].push(v));
            end += 1;
        }
        out.push(Program { ops: start..end, nodes: sizes[start..end].iter().map(|s| s.nodes).sum() });
        start = end;
    }
    Ok(out)
}

/// Where the route words of a program's experts lie: the memory all programs share and the byte
/// its first descriptor's word has there.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Words {
    storage: Span,
    pub table: u64,
}

/// The matrix descriptors of program `p` and the place of its route words, if it routes experts.
pub(crate) fn place(l: &Lowered, spans: &[Span], p: &Program, routes: &mut Routes) -> Result<(Census, Option<Words>), String> {
    let census = Census::of(l, spans, p)?;
    if census.passes.is_none() {
        return Ok((census, None));
    }
    // Plain descriptors at even places, routed ones at odd places.
    let mut shape = vec![0u32];
    for op in &l.ops[p.ops.clone()] {
        let size = Size::of(op, spans)?;
        for (n, routed) in [(size.plain, false), (size.routed, true)] {
            if n > 0 {
                if routed == (shape.len() % 2 == 1) {
                    shape.push(0);
                }
                *shape.last_mut().expect("never empty") += n;
            }
        }
    }
    // The programs of one pass (the prompt's) share its words whatever is beside it.
    let table = match shape[..] {
        [before, routed, ..] if shape.len() <= 3 => routes.around(before, routed, shape.get(2).copied().unwrap_or(0)),
        _ => routes.table(shape),
    }
    .map_err(|e| e.to_string())?;
    let storage = routes.storage().map_err(|e| e.to_string())?;
    Ok((census, Some(Words { storage, table })))
}

/// The nodes of program `p` of `l`: every operation's device operations, each waiting for its
/// predecessors' products (`edges`, [`bind::edges`]) inside the program.
// TODO(rusty-bends-overhaul): the word of matrix descriptor n of the program is word n of its
// table: the firmware reads one for every descriptor in issue order, plain ones too.
pub(crate) fn nodes(l: &Lowered, spans: &[Span], edges: &[Vec<usize>], p: &Program, words: Option<Words>, bind: &mut Bind<'_>) -> Result<Vec<Node>, String> {
    let mut nodes: Vec<Node> = Vec::with_capacity(p.nodes);
    // The nodes a consumer of each operation of the program waits for.
    let mut ends: Vec<Range<usize>> = Vec::with_capacity(p.ops.len());
    // Matrix descriptors so far.
    let mut before = 0u64;
    for i in p.ops.clone() {
        let op = &l.ops[i];
        let waits: Vec<usize> = edges[i].iter().filter(|&&e| e >= p.ops.start).flat_map(|e| ends[e - p.ops.start].clone()).collect();
        if waits.len() > MAX_WAITS {
            return Err(format!("{}: waits for {} nodes, at most {MAX_WAITS}", op.node, waits.len()));
        }
        let first = nodes.len();
        let mut lanes = LANES;
        match &op.work {
            Work::Tpc(call) => {
                let launch = Launch::Table(call, bind::tensors(op, spans)?);
                nodes.push(Node { op: bind(op, launch)?, after: waits });
            }
            Work::Steer { rows, slots } => {
                let v = |o: &lower::Operand| bind::view(spans, o);
                let hid = u32::try_from(op.inputs[0].dims[0]).map_err(|_| format!("{}: hidden exceeds 32 bits", op.node))?;
                let launch = Launch::Steer {
                    spans: [v(&op.inputs[0])?, v(&op.inputs[1])?, v(&op.inputs[2])?, v(&op.outputs[0])?],
                    hid,
                    rows_per_slot: rows / slots,
                    slots: *slots,
                };
                nodes.push(Node { op: bind(op, launch)?, after: waits });
            }
            Work::Matrix(m) => {
                for (j, o) in products(op, *m, spans)?.into_iter().enumerate() {
                    before += u64::from(lower::tiles(&o));
                    let after = if j < LANES { waits.clone() } else { vec![first + j - LANES] };
                    nodes.push(Node { op: o, after });
                }
            }
            Work::Experts(e) => {
                let w = words.ok_or_else(|| format!("{}: experts without route words", op.node))?;
                for (step, after) in e.steps(op, spans, w.storage, w.table + 4 * before)? {
                    let after = if after.is_empty() { waits.clone() } else { after.into_iter().map(|a| first + a).collect() };
                    nodes.push(Node { op: bind(op, Launch::Expert(step))?, after });
                }
                before += u64::from(e.pass.descriptors());
                // The sum of the routes is the pass's last step.
                lanes = 1;
            }
        }
        ends.push(first.max(nodes.len().saturating_sub(lanes))..nodes.len());
    }
    Ok(nodes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::inkling2::direct::lower::{Buffer, Matrix, Operand};
    use crate::synapse::ffi::SynDataType;
    use g2cf_exec::arena::Arena;

    fn operand(buffer: usize, bytes: u64) -> Operand {
        Operand { buffer, offset: 0, dims: vec![bytes / 2], bytes, dtype: SynDataType::Bf16 }
    }

    fn product(x: usize, w: usize, y: usize, m: u32) -> Op {
        let p = Matrix { m, k: 64, n: 64, batches: 1, a_batches: 1, b: g2cf_mme_desc::BLayout::Kn, f32_out: false, slices: 1 };
        Op {
            node: format!("p{y}"),
            work: Work::Matrix(p),
            inputs: vec![operand(x, 2 * 64 * u64::from(m)), operand(w, 2 * 64 * 64)],
            outputs: vec![operand(y, 2 * 64 * u64::from(m))],
        }
    }

    fn bound(l: &Lowered) -> Vec<Span> {
        let mut a = Arena::hbm(0x1001_6000_0000_0000, 1 << 30).unwrap();
        l.buffers.iter().map(|b| a.persistent(b.bytes, bind::ALIGN).unwrap()).collect()
    }

    /// A consumer of a wide product waits for its last `LANES` nodes; the others chain.
    #[test]
    fn wide_products_run_as_chains() {
        let rows = 2048 * 20;
        let buf = |n: &str, bytes| Buffer { name: n.into(), bytes, persistent: true };
        let l = Lowered {
            buffers: vec![buf("x", 2 * 64 * rows), buf("w", 2 * 64 * 64), buf("y", 2 * 64 * rows), buf("z", 2 * 64 * rows)],
            ops: vec![product(0, 1, 2, rows as u32), product(2, 1, 3, rows as u32)],
            ..Default::default()
        };
        let spans = bound(&l);
        let edges = bind::edges(&l, &spans).unwrap();
        let ps = programs(&l, &spans).unwrap();
        assert_eq!(ps.len(), 1);
        assert_eq!(ps[0].nodes, 40);
        let n = nodes(&l, &spans, &edges, &ps[0], None, &mut |_, _| unreachable!()).unwrap();
        assert!(n[..20].iter().enumerate().all(|(j, x)| x.after == if j < LANES { vec![] } else { vec![j - LANES] }));
        assert_eq!(n[20].after, (12..20).collect::<Vec<_>>());
        assert_eq!(n[28].after, vec![20]);
    }

    /// A program ends before an operation that writes what it already touched.
    #[test]
    fn a_rewrite_starts_a_program() {
        let buf = |n: &str, bytes| Buffer { name: n.into(), bytes, persistent: true };
        let l = Lowered {
            buffers: vec![buf("x", 2 * 64 * 4), buf("w", 2 * 64 * 64), buf("y", 2 * 64 * 4), buf("z", 2 * 64 * 4)],
            ops: vec![product(0, 1, 2, 4), product(2, 1, 3, 4), product(3, 1, 0, 4), product(0, 1, 2, 4)],
            ..Default::default()
        };
        let spans = bound(&l);
        for ps in [programs(&l, &spans).unwrap(), plain(&l, &spans).unwrap()] {
            assert_eq!(ps.iter().map(|p| p.ops.clone()).collect::<Vec<_>>(), [0..2, 2..4]);
        }
    }

    /// The parts of an intermediate that is read as a whole are written in one program.
    #[test]
    fn a_program_does_not_end_between_the_writers_of_one_tensor() {
        let buf = |n: &str, bytes, persistent| Buffer { name: n.into(), bytes, persistent };
        let half = 2 * 64 * 4;
        let part = |i: u64| {
            let mut op = product(0, 1, 2, 4);
            op.outputs[0].offset = i * half;
            op
        };
        let mut l = Lowered {
            buffers: vec![buf("x", half, true), buf("w", 2 * 64 * 64, true), buf("y", 2 * half, false), buf("z", 2 * half, true), buf("v", half, true)],
            ops: vec![product(0, 1, 4, 4), part(0), part(1), product(2, 1, 3, 8)],
            ..Default::default()
        };
        let spans = bound(&l);
        let ranges = |l: &Lowered| cut(l, &spans, 2, |_, size| size.nodes).unwrap().iter().map(|p| p.ops.clone()).collect::<Vec<_>>();
        assert_eq!(ranges(&l), [0..1, 1..3, 3..4]);
        l.buffers[2].persistent = true;
        assert_eq!(ranges(&l), [0..2, 2..4]);
    }

    /// A run is complete with the program's plain products and nothing routed or skipped beside.
    #[test]
    fn a_program_without_experts_reports_only_plain_products() {
        let c = Census { plain: 7, passes: None };
        assert!(c.check(0, 0, 7).is_ok());
        for (a, b, n) in [(1, 0, 7), (0, 1, 7), (0, 0, 6)] {
            assert!(c.check(a, b, n).is_err());
        }
    }
}
