//! The order in which a Direct program issues its operations.
//!
//! The matrix engines and the vector cores each take their work strictly in the order of the node
//! list. An operation that could start early waits when an unready one of its kind stands before it.
//! A list written block by block, part after part, therefore runs parts one after the other that
//! need nothing from each other.
//!
//! [`in_time_order`] puts a finished list, with every edge written out, into another order with the
//! same edges: whichever kind is free takes, of the operations whose inputs are done, the one with
//! the longest way to the end of the program. The times are estimates from byte counts. They decide
//! the order and nothing else: the operations, their bytes and their edges stay as they were.

use std::{cmp::Reverse, collections::BinaryHeap};

/// What issues an operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Queue {
    Matrix,
    Vector,
}

/// One operation: who issues it, and about how long it runs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Work {
    pub queue: Queue,
    pub ns: u64,
}

/// Whether every operation stands behind its predecessors.
fn behind<'a>(after: impl Iterator<Item = &'a [usize]>) -> Result<(), String> {
    match after.enumerate().find(|(i, a)| a.iter().any(|p| p >= i)) {
        Some((i, a)) => Err(format!("operation {i} to order does not stand behind its predecessors {a:?}")),
        None => Ok(()),
    }
}

/// The positions of `work` in the order to issue them. `after` holds each one's predecessors, all
/// at lower positions. Whole numbers only, so every host finds the same order.
// TODO(rusty-bends-overhaul): the result is a permutation of 0..work.len() in which every operation
// stands behind all of its predecessors.
pub(crate) fn time_order(work: &[Work], after: &[Vec<usize>]) -> Result<Vec<usize>, String> {
    let n = work.len();
    if after.len() != n {
        return Err("not one list of predecessors for each operation to order".into());
    }
    behind(after.iter().map(Vec::as_slice))?;
    let mut then = vec![Vec::new(); n];
    for (i, a) in after.iter().enumerate() {
        a.iter().for_each(|&p| then[p].push(i));
    }
    // From the start of an operation to the end of the program, along its slowest successors.
    let mut left = vec![0u64; n];
    for i in (0..n).rev() {
        left[i] = work[i].ns.saturating_add(then[i].iter().map(|&t| left[t]).max().unwrap_or(0));
    }
    let mut waits: Vec<usize> = after.iter().map(Vec::len).collect();
    // The longest way first, then the earliest place.
    let mut ready = [BinaryHeap::new(), BinaryHeap::new()];
    let slot = |i: usize| work[i].queue as usize;
    (0..n).filter(|&i| waits[i] == 0).for_each(|i| ready[slot(i)].push((left[i], Reverse(i))));
    let (mut now, mut running) = (0u64, [None::<(u64, usize)>; 2]);
    let mut order = Vec::with_capacity(n);
    loop {
        for q in 0..2 {
            if running[q].is_none() {
                if let Some((_, Reverse(i))) = ready[q].pop() {
                    running[q] = Some((now.saturating_add(work[i].ns), i));
                    order.push(i);
                }
            }
        }
        let Some((q, (end, i))) = (0..2).filter_map(|q| Some((q, running[q]?))).min_by_key(|&(q, (end, _))| (end, q)) else {
            break;
        };
        (now, running[q]) = (end, None);
        for &t in &then[i] {
            waits[t] -= 1;
            if waits[t] == 0 {
                ready[slot(t)].push((left[t], Reverse(t)));
            }
        }
    }
    if order.len() != n {
        return Err("the operations to order wait for each other".into());
    }
    Ok(order)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) use nodes::in_time_order;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod nodes {
    use super::{behind, time_order, Queue, Work};
    use g2cf_exec::{
        arena::{Arena, SRAM_BYTES},
        packets::dag::{Node, Operation},
    };

    /// Bytes a nanosecond the matrix engines take of one operand in HBM, and a kernel puts into SRAM.
    const HBM_RATE: u64 = 2_200;
    const FILL_RATE: u64 = 4_400;
    /// The shortest product, one with its weights in SRAM, and a kernel.
    const PRODUCT_NS: u64 = 2_000;
    const SRAM_PRODUCT_NS: u64 = 3_000;
    const KERNEL_NS: u64 = 6_000;

    /// How long a product takes that reads `bytes` of weights from HBM.
    pub(super) fn product_ns(bytes: u64) -> u64 {
        (bytes / HBM_RATE).max(PRODUCT_NS)
    }

    /// `nodes` in time order. Every edge must be written out (`with_tiled_reuse` does that), because
    /// the places of the list no longer say what comes first. A list with other operations than
    /// products and kernels stays as it is.
    // TODO(rusty-bends-overhaul): the result holds each node once, with the same predecessors.
    pub(crate) fn in_time_order(nodes: Vec<Node>) -> Result<Vec<Node>, String> {
        behind(nodes.iter().map(|n| n.after.as_slice()))?;
        let sram = Arena::sram(SRAM_BYTES).map_err(|e| format!("{e:?}"))?.backing();
        let mut work = Vec::with_capacity(nodes.len());
        // Bytes that products read from SRAM of what a kernel put there.
        let mut fills = vec![0u64; nodes.len()];
        for node in &nodes {
            let [_, (at, bytes), _] = match &node.op {
                Operation::Gemm(g) => g.matrix_spans(),
                Operation::Fp32(g) => g.matrix_spans(),
                Operation::DenseF32(g) => g.matrix_spans(),
                Operation::Tpc(_) => {
                    work.push(Work { queue: Queue::Vector, ns: KERNEL_NS });
                    continue;
                }
                _ => return Ok(nodes),
            };
            let in_sram = (sram.address()..sram.address() + sram.bytes()).contains(&at);
            let ns = if in_sram {
                // One kernel fills a bank, right before its products.
                if let Some(&filler) = node.after.iter().filter(|&&p| matches!(nodes[p].op, Operation::Tpc(_))).max() {
                    fills[filler] = fills[filler].saturating_add(bytes);
                }
                SRAM_PRODUCT_NS
            } else {
                product_ns(bytes)
            };
            work.push(Work { queue: Queue::Matrix, ns });
        }
        for (w, bytes) in work.iter_mut().zip(fills) {
            w.ns = w.ns.saturating_add(bytes / FILL_RATE);
        }
        let after: Vec<Vec<usize>> = nodes.iter().map(|n| n.after.clone()).collect();
        let order = time_order(&work, &after)?;
        let mut place = vec![0; nodes.len()];
        order.iter().enumerate().for_each(|(to, &from)| place[from] = to);
        let mut old: Vec<Option<Node>> = nodes.into_iter().map(Some).collect();
        order
            .iter()
            .map(|&from| {
                let mut node = old[from].take().ok_or("a node was issued twice")?;
                node.after.iter_mut().for_each(|p| *p = place[*p]);
                Ok(node)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Queue::{Matrix, Vector};

    fn works(list: &[(Queue, u64)]) -> Vec<Work> {
        list.iter().map(|&(queue, ns)| Work { queue, ns }).collect()
    }

    #[test]
    fn every_operation_is_issued_once_and_behind_what_it_needs() {
        let mut seed = 7u64;
        let mut next = |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        for n in [0usize, 1, 2, 40, 300] {
            let list: Vec<_> = (0..n).map(|_| (if next(2) == 0 { Matrix } else { Vector }, next(1000))).collect();
            let after: Vec<Vec<usize>> = (0..n)
                .map(|i| {
                    let mut a: Vec<_> = (0..next(4).min(i as u64)).map(|_| next(i as u64) as usize).collect();
                    a.sort_unstable();
                    a.dedup();
                    a
                })
                .collect();
            let order = time_order(&works(&list), &after).unwrap();
            let mut place = vec![usize::MAX; n];
            order.iter().enumerate().for_each(|(to, &from)| place[from] = to);
            assert!(place.iter().all(|&p| p < n) && order.len() == n);
            assert!(after.iter().enumerate().all(|(i, a)| a.iter().all(|&p| place[p] < place[i])));
        }
    }

    #[test]
    fn work_that_needs_nothing_from_a_waiting_product_goes_first() {
        // A mixer (0, 1, 2) and an expert part (3, 4) that both need only the block's input, and a
        // last step for both. In the written order product 3 waits for 2, which waits for kernel 1.
        let list = works(&[(Matrix, 100), (Vector, 20), (Matrix, 10), (Matrix, 5), (Vector, 400), (Vector, 5)]);
        let after = [vec![], vec![0], vec![1], vec![], vec![3], vec![2, 4]];
        assert_eq!(time_order(&list, &after).unwrap(), [3, 0, 4, 1, 2, 5]);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn a_product_takes_as_long_as_the_card_showed() {
        // 346 MB of recurrent weights: 155 us on the card.
        assert!((140_000..170_000).contains(&nodes::product_ns(346_000_000)));
        assert_eq!(nodes::product_ns(128), 2_000);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn nodes_move_with_their_edges_and_other_kinds_of_lists_stay() {
        use g2cf_exec::{
            arena::{Arena, SRAM_BYTES},
            packets::dag::{EdmaTransfer, Node, Operation},
            tpc::Element,
        };
        use g2cf_mme_desc::{Bf16Matrix, Gemm};
        let mut hbm = Arena::hbm(0x1001_6000_0000_0000, 1 << 27).unwrap();
        let mut sram = Arena::sram(SRAM_BYTES).unwrap();
        let bytes = hbm.persistent(256, 128).unwrap();
        let copy = Operation::Edma(EdmaTransfer::linear(bytes, hbm.persistent(256, 128).unwrap(), 256, Element::I32).unwrap());
        // 64 rows by 128 by `n`.
        let mut product = |n: u32, in_sram: bool, after: &[usize]| {
            let mut a_matrix = |rows: u64, row: u32, bank: bool| {
                let s = if bank { &mut sram } else { &mut hbm }.persistent(rows * u64::from(row) * 2, 128).unwrap();
                Bf16Matrix::new(s.address(), s.bytes(), row)
            };
            let (a, b, c) = (a_matrix(64, 128, false), a_matrix(128, n, in_sram), a_matrix(64, n, false));
            Node { op: Operation::Gemm(Gemm::bf16(64, 128, n, a, b, c).unwrap()), after: after.to_vec() }
        };
        let list = vec![product(64, false, &[]), product(65_536, false, &[]), product(64, false, &[1]), product(64, true, &[0, 2])];
        let weights = |list: &[Node]| -> Vec<u64> {
            let at = |n: &Node| if let Operation::Gemm(g) = &n.op { g.matrix_spans()[1].0 } else { 0 };
            list.iter().map(at).collect()
        };
        let edges = |list: &[Node]| -> Vec<Vec<usize>> { list.iter().map(|n| n.after.clone()).collect() };
        let was = weights(&list);
        let new = nodes::in_time_order(list.clone()).unwrap();
        assert_eq!(weights(&new), [1, 0, 2, 3].map(|i| was[i]));
        assert_eq!(edges(&new), [vec![], vec![], vec![0], vec![1, 2]]);
        // A copy in the list: nothing moves, even where the order above would.
        let mut mixed = list.clone();
        mixed.push(Node { op: copy, after: vec![3] });
        let kept = nodes::in_time_order(mixed.clone()).unwrap();
        assert_eq!((weights(&kept), edges(&kept)), (weights(&mixed), edges(&mixed)));
        // A predecessor outside the list, at the node's own place, or behind it.
        for bad in [9, 3, usize::MAX] {
            for at in [0, 3] {
                let mut list = list.clone();
                list[at].after = vec![bad];
                assert!(nodes::in_time_order(list).is_err(), "{bad} at {at}");
            }
        }
    }

    #[test]
    fn a_chain_keeps_its_order_and_a_forward_edge_is_refused() {
        let list = works(&[(Matrix, 1), (Vector, 1), (Matrix, 1)]);
        assert_eq!(time_order(&list, &[vec![], vec![0], vec![1]]).unwrap(), [0, 1, 2]);
        assert!(time_order(&list, &[vec![1], vec![], vec![]]).is_err());
        assert!(time_order(&list, &[vec![], vec![]]).is_err());
    }
}
