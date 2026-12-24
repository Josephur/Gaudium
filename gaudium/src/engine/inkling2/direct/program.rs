//! The Direct programs of a bound graph: its operations cut, in order, into programs the DAG
//! constructor takes, the nodes of each with their waits, and the spans an ordered rewrite needs.
//!
//! An operation is one node (a kernel launch) or several (one per product of a matrix operation,
//! [`super::lower::products`]). A consumer waits for every product of its producer; an operation
//! with more than [`LANES`] products runs them as [`LANES`] chains, and a consumer waits for the
//! chains' ends. Programs of one graph run as a drained sequence, so a wait never crosses a
//! program boundary.

use super::bind;
use super::kernels::Call;
use super::lower::{self, Lowered, Op, Work};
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

/// One program: a run of consecutive operations and the buffers it rewrites.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Program {
    pub ops: Range<usize>,
    pub nodes: usize,
    /// Buffers an operation of the program writes after an earlier one of the same program
    /// touched them (the constructor admits these rewrites only inside such spans).
    pub reuse: Vec<Span>,
}

/// The device operations of one operation, a kernel launch built by `tpc`.
pub(crate) fn operations(
    op: &Op,
    spans: &[Span],
    tpc: &mut dyn FnMut(&Op, &Call, &[Tensor]) -> Result<Operation, String>,
) -> Result<Vec<Operation>, String> {
    match &op.work {
        Work::Tpc(call) => Ok(vec![tpc(op, call, &bind::tensors(op, spans)?)?]),
        Work::Matrix(m) => {
            let v = |o: &lower::Operand| bind::view(spans, o);
            let ops = lower::products(*m, v(&op.inputs[0])?, v(&op.inputs[1])?, v(&op.outputs[0])?)
                .map_err(|e| format!("{}: {e}", op.node))?;
            if let Some(t) = ops.iter().map(lower::tiles).find(|&t| t > lower::MAX_TILES) {
                return Err(format!("{}: a product of {t} tiles, at most {}", op.node, lower::MAX_TILES));
            }
            Ok(ops)
        }
    }
}

fn node_count(op: &Op, spans: &[Span]) -> Result<usize, String> {
    match &op.work {
        Work::Tpc(_) => Ok(1),
        Work::Matrix(_) => Ok(operations(op, spans, &mut |_, _, _| unreachable!())?.len()),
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
        *out.entry(a).or_insert(0) += node_count(op, &spans)?;
    }
    Ok(out)
}

/// The operation behind every node of program `p`, in node order.
pub(crate) fn labels(l: &Lowered, spans: &[Span], p: &Program) -> Result<Vec<String>, String> {
    let mut out = Vec::with_capacity(p.nodes);
    for op in &l.ops[p.ops.clone()] {
        out.extend(std::iter::repeat_n(op.node.clone(), node_count(op, spans)?));
    }
    Ok(out)
}

/// A rough time of every node of program `p` (tenths of a microsecond), in node order, for the
/// issue order of a step ([`crate::engine::direct_list`]): the estimates rank valid orders and set nothing else.
/// A product takes a start and its operands' bytes at 2 TB/s; the kernels fall in three classes.
pub(crate) fn times(l: &Lowered, spans: &[Span], p: &Program) -> Result<Vec<u32>, String> {
    use super::kernels::K;
    let mut out = Vec::with_capacity(p.nodes);
    for op in &l.ops[p.ops.clone()] {
        let n = node_count(op, spans)?;
        let t = match &op.work {
            Work::Tpc(c) => match c.kernel {
                K::W4Gu | K::W4Dn | K::W8Gu | K::W8Dn => 120,
                K::Mix | K::MixF | K::MixN | K::MixFN => 60,
                _ => 30,
            },
            Work::Matrix(_) => {
                let bytes: u64 = op.inputs.iter().map(|v| v.bytes).sum();
                10 + u32::try_from(bytes / n as u64 / 200_000).unwrap_or(u32::MAX - 10)
            }
        };
        out.extend(std::iter::repeat_n(t, n));
    }
    Ok(out)
}

/// The programs of `l` bound at `spans`: as few as hold every operation in order with at most
/// [`MAX_NODES`] nodes each and none across the edge of a shared run.
// TODO(rusty-bends-overhaul): the programs' op ranges partition 0..l.ops.len() in order, each
// program has at most MAX_NODES nodes, and every buffer a program writes after an earlier touch in
// the same program is in its reuse list, with every earlier view of it inside the write.
pub(crate) fn programs(l: &Lowered, spans: &[Span]) -> Result<Vec<Program>, String> {
    let counts: Vec<usize> = l.ops.iter().map(|op| node_count(op, spans)).collect::<Result<_, _>>()?;
    let mut out = Vec::new();
    let mut start = 0;
    while start < l.ops.len() {
        let (mut end, mut nodes) = (start, 0);
        // A shared run starts and ends a program.
        let cut = |i: usize| i > start && l.shared.iter().any(|r| r.start == i || r.end == i);
        while end < l.ops.len() && nodes + counts[end] <= MAX_NODES && !cut(end) {
            nodes += counts[end];
            end += 1;
        }
        if end == start {
            return Err(format!("{}: {} products exceed one program", l.ops[start].node, counts[start]));
        }
        out.push(Program { ops: start..end, nodes, reuse: reuse(l, spans, start..end)? });
        start = end;
    }
    Ok(out)
}

/// Completions of one program of [`plain`]: a plain program is one completion window, whose group
/// is 128 deep; every kernel launch and every matrix tile of it counts. An operation that alone
/// has more is a program of its own.
const PLAIN_COMPLETIONS: u32 = 96;

/// The programs of `l` for a queue trace, which takes neither the windowed schedule nor its
/// rewrites: at most [`PLAIN_COMPLETIONS`] completions each, cut before an operation that rewrites a buffer.
// TODO(rusty-bends-overhaul): the ranges partition 0..l.ops.len() in order and no program has a
// reuse list.
pub(crate) fn plain(l: &Lowered, spans: &[Span]) -> Result<Vec<Program>, String> {
    let mut out: Vec<Program> = Vec::new();
    let mut done = 0;
    for (i, op) in l.ops.iter().enumerate() {
        let (n, c) = match &op.work {
            Work::Tpc(_) => (1, 1),
            Work::Matrix(_) => {
                let ops = operations(op, spans, &mut |_, _, _| unreachable!())?;
                (ops.len(), ops.iter().map(lower::tiles).sum::<u32>())
            }
        };
        if let Some(p) = out.last_mut() {
            // A rewrite the ordered form refuses is a cut here, like one it admits.
            let fresh = reuse(l, spans, p.ops.start..i + 1).is_ok_and(|r| r.is_empty());
            if done + c <= PLAIN_COMPLETIONS && fresh {
                done += c;
                *p = Program { ops: p.ops.start..i + 1, nodes: p.nodes + n, reuse: Vec::new() };
                continue;
            }
        }
        done = c;
        out.push(Program { ops: i..i + 1, nodes: n, reuse: Vec::new() });
    }
    Ok(out)
}

/// The buffers `ops` rewrite, each after checking the rewrite is one the constructor admits:
/// every earlier view of the buffer lies inside the new write, which reads none of it.
fn reuse(l: &Lowered, spans: &[Span], ops: Range<usize>) -> Result<Vec<Span>, String> {
    // The largest view of each buffer so far in the range.
    let mut seen = vec![0u64; l.buffers.len()];
    let mut out: Vec<Span> = Vec::new();
    for op in &l.ops[ops] {
        for w in &op.outputs {
            let earlier = seen[w.buffer];
            if earlier == 0 {
                continue;
            }
            let name = &l.buffers[w.buffer].name;
            if earlier > w.bytes || op.inputs.iter().any(|r| r.buffer == w.buffer) {
                return Err(format!("{}: rewrites {name}, which an earlier operation viewed wider or it reads", op.node));
            }
            let span = spans[w.buffer];
            if !out.contains(&span) {
                out.push(span);
            }
        }
        for v in op.inputs.iter().chain(&op.outputs) {
            seen[v.buffer] = seen[v.buffer].max(v.bytes);
        }
    }
    Ok(out)
}

/// The nodes of program `p` of `l`: every operation's device operations, each waiting for its
/// predecessors' products (`edges`, [`bind::edges`]) inside the program.
pub(crate) fn nodes(
    l: &Lowered,
    spans: &[Span],
    edges: &[Vec<usize>],
    p: &Program,
    tpc: &mut dyn FnMut(&Op, &Call, &[Tensor]) -> Result<Operation, String>,
) -> Result<Vec<Node>, String> {
    let mut nodes: Vec<Node> = Vec::with_capacity(p.nodes);
    // The node range of every operation of the program.
    let mut at: Vec<Range<usize>> = Vec::with_capacity(p.ops.len());
    for i in p.ops.clone() {
        let op = &l.ops[i];
        let mut waits: Vec<usize> = Vec::new();
        for &e in &edges[i] {
            if e < p.ops.start {
                continue;
            }
            let r = at[e - p.ops.start].clone();
            waits.extend(r.start.max(r.end.saturating_sub(LANES))..r.end);
        }
        if waits.len() > MAX_WAITS {
            return Err(format!("{}: waits for {} nodes, at most {MAX_WAITS}", op.node, waits.len()));
        }
        let first = nodes.len();
        for (j, o) in operations(op, spans, tpc)?.into_iter().enumerate() {
            let after = if j < LANES { waits.clone() } else { vec![first + j - LANES] };
            nodes.push(Node { op: o, after });
        }
        at.push(first..nodes.len());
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
        Operand { buffer, dims: vec![bytes / 2], bytes, dtype: SynDataType::Bf16 }
    }

    fn product(x: usize, w: usize, y: usize, m: u32) -> Op {
        let p = Matrix { m, k: 64, n: 64, batches: 1, b: g2cf_mme_desc::BLayout::Kn, f32_out: false, slices: 1, blocks: 1 };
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
        assert!(ps[0].reuse.is_empty());
        let n = nodes(&l, &spans, &edges, &ps[0], &mut |_, _, _| unreachable!()).unwrap();
        assert!(n[..20].iter().enumerate().all(|(j, x)| x.after == if j < LANES { vec![] } else { vec![j - LANES] }));
        assert_eq!(n[20].after, (12..20).collect::<Vec<_>>());
        assert_eq!(n[28].after, vec![20]);
    }

    /// A rewrite inside one program is listed; one that an earlier wider view covers is refused.
    #[test]
    fn rewrites_are_listed_or_refused() {
        let buf = |n: &str, bytes| Buffer { name: n.into(), bytes, persistent: true };
        let mut l = Lowered {
            buffers: vec![buf("x", 2 * 64 * 4), buf("w", 2 * 64 * 64), buf("y", 2 * 64 * 4)],
            ops: vec![product(0, 1, 2, 4), product(2, 1, 0, 4)],
            ..Default::default()
        };
        let spans = bound(&l);
        let ps = programs(&l, &spans).unwrap();
        assert_eq!(ps[0].reuse, vec![spans[0]]);
        let cut = plain(&l, &spans).unwrap();
        assert_eq!(cut.iter().map(|p| p.ops.clone()).collect::<Vec<_>>(), [0..1, 1..2]);
        l.ops[1] = product(2, 1, 0, 2);
        assert!(programs(&l, &spans).unwrap_err().contains("rewrites x"));
    }
}
