//! Score ready operations on the two Direct queues. Only the timing model
//! sees a group of matrix siblings or an extra edge between bank writers.
use crate::engine::direct_schedule::{time_order, Queue, Work};
use g2cf_exec::packets::dag::{Node, Operation};
use g2cf_proto::mem_map::SRAM_BASE_ADDR;

// TODO(rusty-bends-overhaul): every SRAM B panel names its actual TPC producer first, including offset readers.
pub(super) fn schedule(nodes: Vec<Node>) -> Result<Vec<Node>, String> {
    let mut products = Vec::with_capacity(nodes.len());
    let mut fills = vec![false; nodes.len()];
    for (i, node) in nodes.iter().enumerate() {
        if node.after.iter().any(|&p| p >= i) {
            return Err("non-topological BF16 burst".into());
        }
        let spans = match &node.op {
            Operation::Gemm(g) => g.matrix_spans(),
            Operation::Fp32(g) => g.matrix_spans(),
            Operation::DenseF32(g) => g.matrix_spans(),
            Operation::Tpc(_) => {
                products.push(None);
                continue;
            }
            _ => return Err("BF16 burst requires plain compute".into()),
        };
        let (at, bytes) = spans[1];
        // Both joined expert and lossless lowerings put the producer
        // first, even when the product reads a subpanel at an offset.
        if (SRAM_BASE_ADDR..SRAM_BASE_ADDR + g2cf_exec::arena::SRAM_BYTES).contains(&at) {
            let &p = node.after.first().ok_or("missing BF16 bank producer")?;
            if !matches!(nodes[p].op, Operation::Tpc(_)) {
                return Err("expected BF16 bank writer".into());
            }
            fills[p] = true;
        }
        products.push(Some(bytes));
    }
    let order = burst_order(&products, &fills, |i| &nodes[i].after)?;
    super::priority::issue(nodes, order)
}

// TODO(rusty-bends-overhaul): adjacent products with identical parents are independent. Expanding them in order preserves every reader wait and every fill's position relative to other fills.
fn burst_order<'a>(
    products: &[Option<u64>],
    fills: &[bool],
    parents: impl Fn(usize) -> &'a [usize],
) -> Result<Vec<usize>, String> {
    let mut groups = Vec::new();
    let mut group_of = vec![0; products.len()];
    let mut after = Vec::new();
    let mut work = Vec::new();
    let mut last_fill = None;
    let mut i = 0;
    while i < products.len() {
        let start = i;
        let mut deps: Vec<_> = parents(i).iter().map(|&p| group_of[p]).collect();
        if fills[i] {
            // Only constrain writer order. A ready opposite-bank fill
            // can still overlap the entire preceding reader burst.
            if let Some(last) = last_fill.replace(groups.len()) {
                deps.push(last);
            }
        }
        deps.sort_unstable();
        deps.dedup();
        after.push(deps);
        i += 1;
        let cost = if let Some(bytes) = products[start] {
            // The square root limits the influence of a single wide B
            // matrix on the remaining-path estimate.
            let weight = |b: u64| 8 + (b >> 17).isqrt();
            let mut ns = weight(bytes);
            while let Some(&Some(next)) = products.get(i) {
                if parents(i) != parents(start) {
                    break;
                }
                ns += weight(next);
                i += 1;
            }
            Work {
                queue: Queue::Matrix,
                ns,
            }
        } else {
            Work {
                queue: Queue::Vector,
                ns: 16,
            }
        };
        work.push(cost);
        group_of[start..i].fill(groups.len());
        groups.push(start..i);
    }
    let order = time_order(&work, &after)?;
    Ok(order.into_iter().flat_map(|i| groups[i].clone()).collect())
}

#[test]
fn bf16_burst_keeps_fills_in_order_and_runs_siblings_together() {
    // The second writer is ready from the start. After the first
    // writer it can run alongside both readers of the other bank.
    let b = Some(8 << 20);
    let products = [None, None, b, b, None, b, None, b];
    let fills = [false, true, false, false, true, false, true, false];
    let deps: &[&[usize]] = &[&[], &[0], &[1], &[1], &[], &[4], &[2, 3], &[6]];
    let order = burst_order(&products, &fills, |i| deps[i]).unwrap();
    let pos = |i| order.iter().position(|&p| p == i).unwrap();
    assert_eq!(pos(2) + 1, pos(3));
    assert!(pos(1) < pos(4) && pos(4) < pos(6));
    assert!(pos(3) < pos(6));
    assert!(pos(4) < pos(5));
}

#[test]
fn bf16_burst_refuses_a_forward_edge_or_incomplete_permutation() {
    use crate::engine::nemochonk::cards::decode_cache::dummy_launch;
    let make = |after| Node {
        op: Operation::Tpc(dummy_launch().unwrap()),
        after,
    };
    assert!(schedule(vec![make(vec![1]), make(vec![])]).is_err());
    assert!(super::priority::issue(vec![make(vec![])], vec![]).is_err());
    assert!(super::priority::issue(vec![make(vec![]), make(vec![])], vec![0, 0]).is_err());
    assert!(super::priority::issue(vec![make(vec![]), make(vec![0])], vec![1, 0]).is_err());
}
