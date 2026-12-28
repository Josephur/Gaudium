//! Issue ready matrix feeders first, breaking ties by the size of the product.
//! Edges, including every SRAM write-after-read wait, must already be explicit.
use g2cf_exec::packets::dag::{Node, Operation};
use std::{cmp::Reverse, collections::BinaryHeap};

// TODO(rusty-bends-overhaul): a ready queue contains only nodes with every predecessor placed. Renumbering preserves all edges.
pub(super) fn large_first(nodes: Vec<Node>) -> Result<Vec<Node>, String> {
    let mut scores = vec![(0u8, 0u64); nodes.len()];
    let mut next = vec![Vec::new(); nodes.len()];
    let mut waiting = Vec::with_capacity(nodes.len());
    for (i, node) in nodes.iter().enumerate() {
        for &p in &node.after {
            if p >= i {
                return Err("non-topological matrix order".into());
            }
            next[p].push(i);
        }
        waiting.push(node.after.len());
        let spans = match &node.op {
            Operation::Gemm(g) => g.matrix_spans(),
            Operation::Fp32(g) => g.matrix_spans(),
            Operation::DenseF32(g) => g.matrix_spans(),
            Operation::Tpc(_) => continue,
            _ => return Err("matrix order requires plain compute".into()),
        };
        let bytes = spans[1].1;
        scores[i] = (1, bytes);
        for &p in &node.after {
            if matches!(nodes[p].op, Operation::Tpc(_)) {
                scores[p] = scores[p].max((2, bytes));
            }
        }
    }
    let key = |i: usize| (scores[i], Reverse(i));
    let mut ready = (0..nodes.len())
        .filter(|&i| waiting[i] == 0)
        .map(key)
        .collect::<BinaryHeap<_>>();
    let mut placed = vec![0; nodes.len()];
    let mut old = nodes.into_iter().map(Some).collect::<Vec<_>>();
    let mut out = Vec::with_capacity(old.len());
    while let Some((_, Reverse(i))) = ready.pop() {
        placed[i] = out.len();
        let mut node = old[i].take().ok_or("duplicate matrix issue")?;
        for p in &mut node.after {
            *p = placed[*p];
        }
        out.push(node);
        for &to in &next[i] {
            waiting[to] -= 1;
            if waiting[to] == 0 {
                ready.push(key(to))
            }
        }
    }
    if out.len() != old.len() {
        return Err("incomplete matrix issue".into());
    }
    Ok(out)
}

// The packed arena starts at the first SRAM allocation. A joined expert
// unpack can supply several offset B panels in one bank.
// TODO(rusty-bends-overhaul): every B panel in the same unpack bank maps to the same slot.
fn unpack_slot(address: u64) -> Option<bool> {
    use crate::engine::lbf16::stream::MAX_SRAM_BANK_BYTES;
    use crate::engine::nemochonk::sparse::DSA_SRAM_ARENA_BYTES;
    use g2cf_proto::mem_map::SRAM_BASE_ADDR;
    let offset = address.checked_sub(SRAM_BASE_ADDR)?;
    (offset < DSA_SRAM_ARENA_BYTES).then_some(offset >= MAX_SRAM_BANK_BYTES)
}

/// The packed lowering puts the B producer first, including on each 256-row
/// panel. Only hoist fills whose entire wait set consists of prior readers
/// of the same bank. In particular a routed gather with side inputs stays put.
pub(super) fn bank_pipe(nodes: Vec<Node>) -> Result<Vec<Node>, String> {
    let mut sizes = vec![0; nodes.len()];
    let bank = |i: usize| {
        let (addr, _) = match &nodes[i].op {
            Operation::Gemm(g) => g.matrix_spans()[1],
            Operation::Fp32(g) => g.matrix_spans()[1],
            _ => return None,
        };
        unpack_slot(addr)
    };
    let mut fills = vec![None; nodes.len()];
    for (i, node) in nodes.iter().enumerate() {
        if node.after.iter().any(|&p| p >= i) {
            return Err("non-topological packed issue order".into());
        }
        sizes[i] = match &node.op {
            Operation::Gemm(g) => g.matrix_spans()[1].1,
            Operation::Fp32(g) => g.matrix_spans()[1].1,
            Operation::DenseF32(g) => g.matrix_spans()[1].1,
            Operation::Tpc(_) => 0,
            _ => return Err("packed order requires plain compute".into()),
        };
        let (Some(b), Some(&writer)) = (bank(i), node.after.first()) else { continue };
        // Even a fixed writer must bound the next fill's lookahead.
        if matches!(nodes[writer].op, Operation::Tpc(_)) {
            if fills[writer].replace(b).is_some_and(|last| last != b) {
                return Err("packed producer spans two banks".into());
            }
        }
    }
    let order = bank_order(&fills, &sizes, |i| &nodes[i].after, |i| {
        nodes[i].after.iter().all(|&p| bank(p) == fills[i])
    });
    issue(nodes, order)
}

// TODO(rusty-bends-overhaul): each original node issues exactly once after all its original predecessors.
pub(super) fn issue(nodes: Vec<Node>, order: Vec<usize>) -> Result<Vec<Node>, String> {
    if order.len() != nodes.len() || order.iter().any(|&i| i >= nodes.len()) {
        return Err("invalid compute issue positions".into());
    }
    let mut placed = vec![0; nodes.len()];
    for (rank, &i) in order.iter().enumerate() {
        placed[i] = rank;
    }
    let mut original: Vec<_> = nodes.into_iter().map(Some).collect();
    let mut issued = Vec::with_capacity(order.len());
    for i in order {
        let mut n = original[i].take().ok_or("duplicate compute issue")?;
        for dep in &mut n.after {
            *dep = placed[*dep];
            if *dep >= issued.len() {
                return Err("compute issue crossed a dependency".into());
            }
        }
        issued.push(n);
    }
    Ok(issued)
}

// TODO(rusty-bends-overhaul): a fill advances by at most one opposite-bank interval, never before its last reader. All other nodes retain listed order.
fn bank_order<'a>(
    fills: &[Option<bool>],
    sizes: &[u64],
    waits: impl Fn(usize) -> &'a [usize],
    movable: impl Fn(usize) -> bool,
) -> Vec<usize> {
    let mut prev: Option<(usize, bool)> = None;
    let mut order = Vec::with_capacity(fills.len());
    for (i, &fill) in fills.iter().enumerate() {
        let Some(bank) = fill else {
            order.push(i);
            continue;
        };
        let Some((last, _)) = prev.replace((i, bank)).filter(|&(_, b)| b != bank && movable(i)) else {
            order.push(i);
            continue;
        };
        // Prefer the largest contiguous stretch of matrix work
        // whose result the following TPC actually needs. Taking
        // the first free slot can delay that stretch's inputs.
        let mut j = waits(i).iter().fold(last + 1, |at, &p| at.max(p + 1));
        let mut best = (0, i);
        while j < i {
            if sizes[j] == 0 {
                j += 1;
                continue;
            }
            let start = j;
            let mut bytes = 0u64;
            while j < i && sizes[j] > 0 {
                bytes = bytes.saturating_add(sizes[j]);
                j += 1;
            }
            if j == i || waits(j).iter().any(|&p| p >= start) {
                best = best.max((bytes, start));
            }
        }
        // No other fill lies in this interval, so these indices
        // still refer to the same positions in the output.
        order.insert(best.1, i);
    }
    order
}

#[test]
fn lbf16_pipe_keeps_panels_and_waits_for_every_bank_reader() {
    let (a, b, x) = (Some(false), Some(true), None);
    let fills = [x, a, x, x, b, x, x, a, x, a, x];
    let sizes = [0, 0, 4, 4, 0, 8, 8, 0, 9, 0, 2];
    let order = bank_order(&fills, &sizes, |i| match i {
        7 => &[2, 3],
        9 => &[8],
        _ => &[],
    }, |_| true);
    assert_eq!(order, [0, 1, 4, 2, 3, 7, 5, 6, 8, 9, 10]);
    assert_eq!(bank_order(&[x, a, x, x, b], &[0, 0, 3, 3, 0], |_| &[3], |_| true), [0, 1, 2, 3, 4]);
}

#[test]
fn lbf16_pipe_chooses_a_matrix_wait_without_delaying_its_input() {
    let fills = [Some(false), None, None, None, None, None, None, Some(true)];
    let sizes = [0, 50, 0, 20, 0, 10, 0, 0];
    // The largest product is independent of the next TPC. Of the other
    // products only the first can cover the larger part of the fill.
    let order = bank_order(&fills, &sizes, |i| match i {
        4 => &[3],
        6 => &[5],
        _ => &[],
    }, |_| true);
    assert_eq!(order, [0, 1, 2, 7, 3, 4, 5, 6]);
}

#[test]
fn lbf16_pipe_counts_offset_readers_and_keeps_fixed_fills_in_sequence() {
    use crate::engine::lbf16::stream::MAX_SRAM_BANK_BYTES;
    use g2cf_proto::mem_map::SRAM_BASE_ADDR;
    let b = SRAM_BASE_ADDR + MAX_SRAM_BANK_BYTES;
    assert_eq!(unpack_slot(SRAM_BASE_ADDR - 1), None);
    assert_eq!(unpack_slot(b - 128), Some(false));
    assert_eq!(unpack_slot(b), Some(true));
    assert_eq!(unpack_slot(b + 11_534_336), Some(true));
    let fills = [Some(false), None, Some(true), None, Some(false)];
    let order = bank_order(&fills, &[0, 50, 0, 20, 0], |_| &[], |i| i != 2);
    assert_eq!(order, [0, 1, 2, 4, 3]);
}
