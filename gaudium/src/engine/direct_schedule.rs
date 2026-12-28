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
//!
//! [`StepOrder`] is the order of a decode step whose programs also hold routed expert products. Those
//! keep their places, and between them [`priority`] says which ready operation goes next.

pub(crate) mod priority;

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
pub(crate) use nodes::{in_time_order, reissue};
#[cfg(all(feature = "rapid-family", target_os = "linux", target_arch = "x86_64"))]
pub(crate) use nodes::seen;

/// The setting of [`StepOrder`].
pub(crate) const STEP_ORDER_ENV: &str = "GAUDIUM_DIRECT_STEP_ORDER";

/// The order in which the operations of a decode step are launched. It decides when the engines
/// start on an operation and nothing of what they compute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StepOrder {
    /// As the step was lowered, part after part.
    Listed,
    /// By [`priority::CRITICAL`].
    Critical,
}

/// The formats of a load's weights and K/V caches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StepFormat {
    /// All of them BF16.
    Bf16,
    /// FP8 experts, everything else BF16.
    Fp8Experts,
    Other,
}

/// What reads or changes the tensors of a load's steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StepTaps {
    None,
    /// The context radar alone, on the model's default layer.
    Radar,
    /// Another display or layer, several of them, steering or a dump.
    Other,
}

/// What a load is, as far as it decides the order of its decode steps.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StepLoad {
    pub format: StepFormat,
    pub taps: StepTaps,
    pub cards: usize,
    pub lanes: usize,
    /// Positions of the loaded context of each lane.
    pub positions: u64,
}

impl StepOrder {
    /// The order the setting names, or else the default of `load`, and that default.
    pub(crate) fn of_load(load: StepLoad) -> Result<(Self, Self), String> {
        let asked = match std::env::var(STEP_ORDER_ENV) {
            Ok(v) => Self::parse(&v)?,
            Err(std::env::VarError::NotPresent) => None,
            Err(e) => return Err(format!("{STEP_ORDER_ENV}: {e}")),
        };
        let default = Self::default_of(load);
        Ok((asked.unwrap_or(default), default))
    }

    /// Critical where card measurements showed it faster, listed everywhere else.
    // TODO(rusty-bends-overhaul): Critical iff the load has one card and a line in this table, and no lane is
    // longer than that line says.
    fn default_of(load: StepLoad) -> Self {
        let StepLoad { format, taps, cards, lanes, positions } = load;
        // The longest context of a lane that was measured.
        let measured = match (format, taps, lanes) {
            (StepFormat::Bf16, StepTaps::None, 1) => 528_384,
            (StepFormat::Bf16, StepTaps::None, 2) => 135_168,
            (StepFormat::Bf16, StepTaps::None, 4) => 69_632,
            (StepFormat::Bf16, StepTaps::Radar, 1) => 262_144,
            (StepFormat::Fp8Experts, StepTaps::None, 1) => 262_144,
            _ => return Self::Listed,
        };
        if cards == 1 && positions <= measured { Self::Critical } else { Self::Listed }
    }

    /// `None`: the default of the load.
    fn parse(value: &str) -> Result<Option<Self>, String> {
        match value.trim() {
            "" => Ok(None),
            "listed" => Ok(Some(Self::Listed)),
            "critical" => Ok(Some(Self::Critical)),
            other => Err(format!("{STEP_ORDER_ENV} is listed or critical, not {other:?}")),
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Listed => "listed",
            Self::Critical => "critical",
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod nodes {
    use super::{behind, priority, time_order, Queue, StepOrder, Work};
    use g2cf_exec::{
        arena::{Arena, SRAM_BYTES},
        packets::dag::{Node, Operation},
    };
    use std::collections::BTreeSet;

    impl StepOrder {
        /// The nodes of one program of a step in this order. Every edge must be written out.
        // TODO(rusty-bends-overhaul): the result holds each node once, behind the same predecessors, and
        // every routed product at its old place behind the same nodes.
        pub(crate) fn issue(self, nodes: Vec<Node>) -> Result<Vec<Node>, String> {
            match self {
                Self::Listed => Ok(nodes),
                Self::Critical => {
                    let work = seen(&nodes, &BTreeSet::new());
                    let order = priority::issue(&work, priority::CRITICAL)?;
                    priority::mapping(&order, &work)?;
                    reissue(nodes, &order)
                }
            }
        }
    }

    /// What [`priority`] sees of `nodes`. Only plain products and kernels move. Any other operation, and
    /// the places `fixed`, stay behind all that stood before them and ahead of all that stood after:
    /// the firmware counts the matrix descriptors in front of a routed product to find its words. That
    /// binds the scheduler alone, the nodes get no waits from it.
    // TODO(rusty-bends-overhaul): an order that keeps these edges leaves every such operation at its place.
    pub(crate) fn seen(nodes: &[Node], fixed: &BTreeSet<usize>) -> Vec<priority::Work> {
        let mut barrier = None;
        let mut work = Vec::with_capacity(nodes.len());
        for (i, node) in nodes.iter().enumerate() {
            let mut after = node.after.clone();
            if let Some(last) = barrier {
                if !after.contains(&last) {
                    after.push(last)
                }
            }
            let (matrix, bytes, movable) = match &node.op {
                Operation::Gemm(g) => (true, g.matrix_spans()[1].1, true),
                Operation::Fp32(g) => (true, g.matrix_spans()[1].1, true),
                Operation::DenseF32(g) => (true, g.matrix_spans()[1].1, true),
                Operation::Tpc(_) => (false, 0, true),
                _ => (true, 0, false),
            };
            if !movable || fixed.contains(&i) {
                after.extend(barrier.map_or(0, |v| v + 1)..i);
                after.sort_unstable();
                after.dedup();
                barrier = Some(i);
            }
            work.push(priority::Work { matrix, bytes, after });
        }
        work
    }

    /// `nodes` in the order `order` of their places, each waiting for the same nodes as before.
    // TODO(rusty-bends-overhaul): Ok => order is a permutation that puts every node behind its predecessors.
    pub(crate) fn reissue(nodes: Vec<Node>, order: &[usize]) -> Result<Vec<Node>, String> {
        if order.len() != nodes.len() || order.iter().any(|&i| i >= nodes.len()) {
            return Err("an order of other operations than the program's".into());
        }
        let mut place = vec![0; nodes.len()];
        order.iter().enumerate().for_each(|(to, &from)| place[from] = to);
        let mut old: Vec<Option<Node>> = nodes.into_iter().map(Some).collect();
        let mut out = Vec::with_capacity(old.len());
        for &from in order {
            let mut node = old[from].take().ok_or("a node was issued twice")?;
            for p in &mut node.after {
                *p = *place.get(*p).ok_or("a node waits for one outside the program")?;
                if *p >= out.len() {
                    return Err("a node was issued before one it waits for".into());
                }
            }
            out.push(node);
        }
        Ok(out)
    }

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
        reissue(nodes, &time_order(&work, &after)?)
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

    #[test]
    fn the_step_order_is_one_of_two_names() {
        assert_eq!(["", " critical ", "listed"].map(|v| StepOrder::parse(v).unwrap()), [None, Some(StepOrder::Critical), Some(StepOrder::Listed)]);
        for v in ["1", "0", "Listed", "time"] {
            assert!(StepOrder::parse(v).unwrap_err().contains(STEP_ORDER_ENV), "{v}");
        }
        for order in [StepOrder::Listed, StepOrder::Critical] {
            assert_eq!(StepOrder::parse(order.name()), Ok(Some(order)));
        }
    }

    /// Every combination of what decides, beside the loads that were measured.
    #[test]
    fn a_step_is_critical_by_default_only_as_it_was_measured() {
        use {StepFormat::*, StepTaps::Radar};
        let plain = StepTaps::None;
        let measured = [(Bf16, plain, 1, 528_384), (Bf16, plain, 2, 135_168), (Bf16, plain, 4, 69_632), (Bf16, Radar, 1, 262_144), (Fp8Experts, plain, 1, 262_144)];
        for format in [Bf16, Fp8Experts, StepFormat::Other] {
            for taps in [plain, Radar, StepTaps::Other] {
                for lanes in [1, 2, 3, 4, 5, 8] {
                    let most = measured.iter().find(|m| (m.0, m.1, m.2) == (format, taps, lanes)).map_or(0, |m| m.3);
                    for cards in [1, 2] {
                        for positions in [4_096, 69_632, 73_728, 135_168, 139_264, 262_144, 266_240, 528_384, 532_480] {
                            let load = StepLoad { format, taps, cards, lanes, positions };
                            let want = if cards == 1 && positions <= most { StepOrder::Critical } else { StepOrder::Listed };
                            assert_eq!(StepOrder::default_of(load), want, "{load:?}");
                        }
                    }
                }
            }
        }
    }

    /// The runner's candidate of the serving order has its priorities.
    #[test]
    fn rapid_offers_the_serving_priorities() {
        let line = format!("(\"critical-alternate\", ({})),", priority::CRITICAL.0.map(|w| w.to_string()).join(", "));
        assert!(include_str!("../../../tools/rapid_lib/plans.py").contains(&line), "{line}");
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn a_step_keeps_its_nodes_their_edges_and_the_places_that_are_fixed() {
        use g2cf_exec::{
            arena::Arena,
            packets::dag::{EdmaTransfer, Node, Operation},
            tpc::Element,
        };
        use g2cf_mme_desc::{Bf16Matrix, Gemm};
        const NODES: usize = 90;
        let mut hbm = Arena::hbm(0x1001_6000_0000_0000, 1 << 27).unwrap();
        // Products, told apart by where they write, and a copy at each of `copies`.
        let mut op = |copy: bool| {
            let spans = [(); 3].map(|()| hbm.persistent(64 * 128 * 2, 128).unwrap());
            if copy {
                return Operation::Edma(EdmaTransfer::linear(spans[0], spans[1], 256, Element::I32).unwrap());
            }
            let [a, b, c] = [(0, 128), (1, 64), (2, 64)].map(|(i, row)| Bf16Matrix::new(spans[i].address(), 64 * u64::from(row) * 2 * if i == 1 { 2 } else { 1 }, row));
            Operation::Gemm(Gemm::bf16(64, 128, 64, a, b, c).unwrap())
        };
        let copies = [30, 31, 61];
        let list: Vec<Node> = (0..NODES)
            .map(|i| Node { op: op(copies.contains(&i)), after: (0..i).filter(|p| (p * 19 + i * 17) % 37 == 0).collect() })
            .collect();
        let id = |n: &Node| match &n.op {
            Operation::Gemm(g) => g.matrix_spans()[2].0,
            Operation::Edma(_) => 0,
            _ => unreachable!(),
        };
        let at = |list: &[Node]| list.iter().map(id).collect::<Vec<_>>();
        // What each product waits for, by the products' own names.
        let waits = |list: &[Node]| {
            let own = at(list);
            let mut all: Vec<_> = list
                .iter()
                .enumerate()
                .map(|(i, n)| {
                    assert!(n.after.iter().all(|&p| p < i));
                    let mut after: Vec<_> = n.after.iter().map(|&p| own[p]).collect();
                    after.sort_unstable();
                    (own[i], after)
                })
                .collect();
            all.sort_unstable();
            all
        };
        assert_eq!(at(&StepOrder::Listed.issue(list.clone()).unwrap()), at(&list));
        let new = StepOrder::Critical.issue(list.clone()).unwrap();
        assert_ne!(at(&new), at(&list));
        assert_eq!(waits(&new), waits(&list));
        assert_eq!(at(&new), at(&StepOrder::Critical.issue(list.clone()).unwrap()));
        for (i, (a, b)) in new.iter().zip(&list).enumerate() {
            assert_eq!(matches!(a.op, Operation::Edma(_)), matches!(b.op, Operation::Edma(_)), "{i}");
        }
        for part in [0..30, 32..61, 62..NODES] {
            let own = |list: &[Node]| at(&list[part.clone()]).into_iter().collect::<std::collections::BTreeSet<_>>();
            assert_eq!(own(&new), own(&list));
        }
        // A place that has to stay for another reason.
        let held = nodes::seen(&list, &[10].into());
        assert_eq!(priority::issue(&held, priority::CRITICAL).unwrap()[10], 10);
        for order in [vec![0; NODES], (0..NODES).rev().collect(), (0..NODES - 1).collect(), (1..=NODES).collect()] {
            assert!(reissue(list.clone(), &order).is_err());
        }
        let mut bad = list;
        bad[5].after = vec![7];
        assert!(StepOrder::Critical.issue(bad).is_err());
    }
}
