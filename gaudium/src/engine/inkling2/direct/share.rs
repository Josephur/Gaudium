//! Prompt programs that several uses share.
//!
//! The bulk of a prompt application's command pages are the expert products, and those read
//! dequantised experts and write activations that live in the scratch area: with the same scratch
//! addresses they are the same program for every application, whatever layer's weights the
//! kernels before them wrote there. [`mark`] finds such runs of operations, the scratch layout
//! ([`super::bind::scratch_with`]) places what they touch by the run alone, the program cut
//! ([`super::program::programs`]) makes each run its own program, and the runtime prepares one
//! program per bound content ([`content`]).

use super::bind;
use super::lower::{self, Lowered, Work};
use super::program::{self, Program};
use crate::engine::inkling2::is_weight_name;
use g2cf_exec::arena::{Arena, Span};
use std::fmt::Write;
use std::ops::Range;

/// Matrix-engine tiles from which a run is worth its own program: every tile takes a command page
/// in each program that holds it, a cut costs one drained program boundary per application.
pub(crate) const MIN_TILES: u64 = 512;

/// Moves the operations that only read weights into intermediates (dequantisers) next to the
/// first of them, then lists the runs of operations over intermediates and the cursor with at
/// least [`MIN_TILES`] matrix tiles in `l.shared`.
// TODO(rusty-bends-overhaul): the operations are a permutation of the graph's that keeps every
// writer before its readers and every control edge forward; the runs are disjoint and ascending.
pub(crate) fn mark(l: &mut Lowered) -> Result<(), String> {
    gather(l);
    let pure = |i: usize| {
        let op = &l.ops[i];
        op.inputs.iter().chain(&op.outputs).all(|v| !l.buffers[v.buffer].persistent || l.buffers[v.buffer].name == "cursor")
    };
    let tiles = tile_counts(l)?;
    let mut shared = Vec::new();
    let mut i = 0;
    while i < l.ops.len() {
        let end = (i..l.ops.len()).find(|&j| !pure(j)).unwrap_or(l.ops.len());
        if tiles[i..end].iter().sum::<u64>() >= MIN_TILES {
            shared.push(i..end);
        }
        i = end.max(i + 1);
    }
    l.shared = shared;
    Ok(())
}

fn gather(l: &mut Lowered) {
    let weights_only = |i: &usize| {
        let op = &l.ops[*i];
        op.inputs.iter().all(|v| l.buffers[v.buffer].persistent && is_weight_name(&l.buffers[v.buffer].name))
            && op.outputs.iter().all(|v| !l.buffers[v.buffer].persistent)
            && !l.control.iter().any(|&(a, b)| a == *i || b == *i)
    };
    let (moved, rest): (Vec<usize>, Vec<usize>) = (0..l.ops.len()).partition(weights_only);
    let Some(&first) = moved.first() else { return };
    let at = rest.partition_point(|&i| i < first);
    let order: Vec<usize> = rest[..at].iter().chain(&moved).chain(&rest[at..]).copied().collect();
    let mut new = vec![0; order.len()];
    for (n, &old) in order.iter().enumerate() {
        new[old] = n;
    }
    l.ops = order.iter().map(|&i| l.ops[i].clone()).collect();
    for (a, b) in &mut l.control {
        (*a, *b) = (new[*a], new[*b]);
    }
}

/// The matrix tiles of every operation, bound on a synthetic arena (they depend on shapes only).
fn tile_counts(l: &Lowered) -> Result<Vec<u64>, String> {
    let total: u64 = l.buffers.iter().map(|b| bind::up(b.bytes.max(1))).sum::<Result<u64, String>>()?;
    let mut arena = Arena::hbm(0x1001_6000_0000_0000, total.next_multiple_of(1 << 21).max(1 << 21)).map_err(|e| e.to_string())?;
    let spans: Vec<Span> = l
        .buffers
        .iter()
        .map(|b| arena.persistent(bind::up(b.bytes.max(1))?, bind::ALIGN).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    l.ops
        .iter()
        .map(|op| match &op.work {
            Work::Tpc(_) => Ok(0),
            Work::Matrix(_) => Ok(program::operations(op, &spans, &mut |_, _, _| unreachable!())?
                .iter()
                .map(|o| u64::from(lower::tiles(o)))
                .sum()),
        })
        .collect()
}

/// For every buffer a shared run touches, its place in the layout order: runs last to first (the
/// experts end every application), in a run by its own first touch, so that equal runs of
/// different graphs get equal places.
pub(crate) fn placement(l: &Lowered) -> Vec<usize> {
    let mut out = Vec::new();
    for run in l.shared.iter().rev() {
        for v in l.ops[run.clone()].iter().flat_map(|op| op.inputs.iter().chain(&op.outputs)) {
            if !l.buffers[v.buffer].persistent && !out.contains(&v.buffer) {
                out.push(v.buffer);
            }
        }
    }
    out
}

/// Whether `ops` is one of the graph's shared runs, or a part of one.
pub(crate) fn is_shared(l: &Lowered, ops: &Range<usize>) -> bool {
    l.shared.iter().any(|r| r.start <= ops.start && ops.end <= r.end)
}

/// Everything the commands of program `p` depend on: each operation with its operands' shapes and
/// addresses, its waits inside the program and the rewrites. Equal contents are one program.
// TODO(rusty-bends-overhaul): content(p) = content(q) => nodes(p) = nodes(q) and reuse(p) = reuse(q).
pub(crate) fn content(l: &Lowered, spans: &[Span], edges: &[Vec<usize>], p: &Program) -> String {
    let mut s = String::new();
    for i in p.ops.clone() {
        let op = &l.ops[i];
        let _ = write!(s, "{:?}", op.work);
        for (io, v) in op.inputs.iter().map(|v| ('r', v)).chain(op.outputs.iter().map(|v| ('w', v))) {
            let at = spans[v.buffer];
            let _ = write!(s, "{io}{:x}+{}/{}{:?}{:?}", at.address(), at.bytes(), v.bytes, v.dims, v.dtype);
        }
        let _ = write!(s, "{:?};", edges[i].iter().filter(|&&e| e >= p.ops.start).map(|e| e - p.ops.start).collect::<Vec<_>>());
    }
    let _ = write!(s, "{:?}", p.reuse);
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::inkling2::direct::{plan, prompt};
    use crate::engine::inkling2::{packer::IkExpertFmt, tests::mini, try_build_app_graph, IkDims, IK_CHUNK};

    /// Marking reorders an application without moving a reader before its writer, and the marked
    /// runs touch the same scratch offsets in every application, at any context.
    #[test]
    fn marked_runs_keep_the_order_and_share_their_layout() {
        let fmts = (0..24).map(|l| if l % 6 == 5 { IkExpertFmt::W8 } else { IkExpertFmt::W4 }).collect();
        let d = IkDims::from_spec(&mini(), 256).unwrap().with_routed(true, fmts);
        let mut layouts = std::collections::BTreeSet::new();
        for kind in (0..d.n_apps).map(|a| prompt::kind(&d, a)) {
            for nch in [1, 4] {
                let g = try_build_app_graph(&d, kind, 256, 4 * IK_CHUNK, nch, &[]).unwrap();
                let plain = lower::lower_with(&g, &plan::prompt_scratch).unwrap();
                let l = plan::prompt_lower(&g).unwrap();
                let mut names: Vec<_> = l.ops.iter().map(|o| o.node.clone()).collect();
                let mut was: Vec<_> = plain.ops.iter().map(|o| o.node.clone()).collect();
                names.sort();
                was.sort();
                assert_eq!(names, was);
                let writes = |i: usize, b: usize| l.ops[i].outputs.iter().any(|v| v.buffer == b);
                for (i, op) in l.ops.iter().enumerate() {
                    for v in op.inputs.iter().filter(|v| !l.buffers[v.buffer].persistent) {
                        assert!((0..i).any(|j| writes(j, v.buffer)), "{}: reads {} first", op.node, l.buffers[v.buffer].name);
                    }
                }
                let run = l.shared.last().expect("the experts are a shared run").clone();
                let (off, _) = bind::scratch(&l).unwrap();
                layouts.insert(l.ops[run].iter().flat_map(|o| o.inputs.iter().chain(&o.outputs)).map(|v| off[v.buffer]).collect::<Vec<_>>());
            }
        }
        assert_eq!(layouts.len(), 1);
    }
}
