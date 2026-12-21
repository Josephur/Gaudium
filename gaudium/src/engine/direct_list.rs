//! List schedule of one Direct program, shared by the Direct model families.
//!
//! The accelerator runs each engine's work in issue order, so a long serial
//! chain on one engine can hold back independent work on the other. A
//! greedy schedule over estimated durations issues each call when its
//! inputs are expected to be ready and keeps the longest remaining path
//! busy. Every call computes exactly what it computed before: only the
//! order changes, and the SDK must infer the same dependencies from it.
//! The caller estimates each node (tenths of a microsecond).
use g2cf_exec::{
    packets::dag::{Node, Operation},
    runtime::dag::DagBinder,
};
use std::cmp::Reverse;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

// Estimates in tenths of a microsecond. They only rank valid orders and
// never set a barrier, a timeout, a memory budget or a descriptor count.
const CROSS: u64 = 30;
const SAME: u64 = 5;
const BARRIER: u64 = 14;
const DESCRIPTORS: u32 = 64;
const PRIORITIES: [i128; 6] = [0, 3, 7, 15, 30, 60];

struct Plan<'a> {
    nodes: &'a [Node],
    engine: Vec<usize>,
    descriptors: Vec<u32>,
    after: Vec<&'a [usize]>,
    time: Vec<u64>,
    tail: Vec<u64>,
    // Also end a batch before a TPC launch that needs a fresh list.
    fresh: bool,
}

impl Plan<'_> {
    // TPC launch `k` cannot join a batch whose TPC list holds `launches`
    // launches ending with `prior`.
    fn cut_before(&self, prior: Option<usize>, launches: u32, k: usize) -> bool {
        if !self.fresh {
            return false;
        }
        match (prior.map(|j| &self.nodes[j].op), &self.nodes[k].op) {
            (Some(Operation::Tpc(prev)), Operation::Tpc(cur)) => {
                launches >= DESCRIPTORS || cur.starts_list_after(prev)
            }
            _ => false,
        }
    }

    fn latency(&self, from: usize, to: usize) -> u64 {
        if self.engine[from] == self.engine[to] {
            SAME
        } else {
            CROSS
        }
    }

    // Each engine starts its calls in issue order. A dispatch ends after
    // 64 matrix descriptors and drains both engines before the next one.
    fn simulate(&self, order: &[usize]) -> u64 {
        let n = order.len();
        let mut fin = vec![u64::MAX; n];
        let mut origin = 0;
        let mut i = 0;
        while i < n {
            let start = i;
            let mut count = 0u32;
            let (mut tpc, mut launches) = (None, 0);
            while i < n {
                let k = order[i];
                if self.engine[k] == 0 {
                    if count > 0 && count.saturating_add(self.descriptors[k]) > DESCRIPTORS {
                        break;
                    }
                    count += self.descriptors[k];
                } else if self.engine[k] == 1 {
                    if self.cut_before(tpc, launches, k) {
                        break;
                    }
                    tpc = Some(k);
                    launches += 1;
                }
                i += 1;
            }
            let mut queues: [Vec<usize>; 3] = Default::default();
            for &k in &order[start..i] {
                queues[self.engine[k]].push(k);
            }
            let mut next = [0; 3];
            let mut free = [origin; 3];
            loop {
                let mut progress = false;
                for e in 0..3 {
                    while let Some(&k) = queues[e].get(next[e]) {
                        if self.after[k].iter().any(|&a| fin[a] == u64::MAX) {
                            break;
                        }
                        let begin = self.after[k]
                            .iter()
                            .filter(|&&a| fin[a] > origin)
                            .fold(free[e], |t, &a| t.max(fin[a] + self.latency(a, k)));
                        fin[k] = begin + self.time[k];
                        free[e] = fin[k];
                        next[e] += 1;
                        progress = true;
                    }
                }
                if !progress {
                    break;
                }
            }
            if (0..3).any(|e| next[e] != queues[e].len()) {
                return u64::MAX;
            }
            origin = free.into_iter().max().unwrap_or(origin) + BARRIER;
        }
        origin.saturating_sub(BARRIER)
    }

    fn greedy(&self, priority: i128) -> Vec<usize> {
        let n = self.time.len();
        let mut succ = vec![vec![]; n];
        let mut waiting = vec![0usize; n];
        for k in 0..n {
            waiting[k] = self.after[k].len();
            for &a in self.after[k] {
                succ[a].push(k);
            }
        }
        let mut done = vec![0u64; n];
        let mut placed = vec![false; n];
        let mut free = [0u64; 3];
        let mut picked = Vec::with_capacity(n);
        for _ in 0..n {
            let mut best: Option<(i128, u64, Reverse<u64>, usize)> = None;
            for k in (0..n).filter(|&k| !placed[k] && waiting[k] == 0) {
                let begin = self.after[k]
                    .iter()
                    .fold(free[self.engine[k]], |t, &a| t.max(done[a] + self.latency(a, k)));
                let key = (
                    100 * i128::from(begin) - priority * i128::from(self.tail[k]),
                    begin,
                    Reverse(self.tail[k]),
                    k,
                );
                if best.is_none_or(|b| key < b) {
                    best = Some(key);
                }
            }
            let Some((_, begin, _, k)) = best else {
                return (0..n).collect();
            };
            placed[k] = true;
            done[k] = begin + self.time[k];
            free[self.engine[k]] = done[k];
            picked.push((begin, k));
            for &s in &succ[k] {
                waiting[s] -= 1;
            }
        }
        picked.sort_unstable();
        picked.into_iter().map(|(_, k)| k).collect()
    }
}

impl<'a> Plan<'a> {
    fn new(nodes: &'a [Node], time: &[u32]) -> Result<Self> {
        let n = nodes.len();
        if time.len() != n {
            return Err("missing list estimates".into());
        }
        let engine = nodes
            .iter()
            .map(|x| match x.op {
                Operation::Tpc(_) => 1,
                Operation::Edma(_) => 2,
                _ => 0,
            })
            .collect::<Vec<_>>();
        let descriptors = nodes
            .iter()
            .map(|x| match &x.op {
                Operation::Gemm(g) => g.tile_count(),
                Operation::Fp32(g) => g.tile_count(),
                Operation::DenseF32(_) => 1,
                Operation::Reduction(_) => 2,
                _ => 0,
            })
            .collect::<Vec<_>>();
        let after = nodes.iter().map(|x| x.after.as_slice()).collect::<Vec<_>>();
        for (k, a) in after.iter().enumerate() {
            if a.iter().any(|&p| p >= k) {
                return Err("list schedule needs a forward graph".into());
            }
        }
        let time = time.iter().map(|&t| u64::from(t.max(1))).collect::<Vec<_>>();
        let mut plan = Plan {
            nodes,
            engine,
            descriptors,
            after,
            tail: time.clone(),
            time,
            fresh: false,
        };
        for k in (0..n).rev() {
            for &a in plan.after[k] {
                let path = plan.time[a] + plan.latency(a, k) + plan.tail[k];
                plan.tail[a] = plan.tail[a].max(path);
            }
        }
        Ok(plan)
    }
}

/// The first of `candidates`, each an issue order of `nodes`, with the
/// shortest estimate including dispatch barriers.
pub(crate) fn best_order(
    nodes: &[Node],
    time: &[u32],
    candidates: impl IntoIterator<Item = Vec<usize>>,
) -> Result<Vec<usize>> {
    let mut plan = Plan::new(nodes, time)?;
    plan.fresh = true;
    let mut best: Option<(u64, Vec<usize>)> = None;
    for order in candidates {
        if order.len() != nodes.len() {
            return Err("incomplete candidate order".into());
        }
        let t = plan.simulate(&order);
        if best.as_ref().is_none_or(|b| t < b.0) {
            best = Some((t, order));
        }
    }
    Ok(best.ok_or("no candidate order")?.1)
}

/// The estimated best issue order, or `None` to keep the given order.
fn choose(nodes: &[Node], time: &[u32]) -> Result<Option<Vec<usize>>> {
    let n = nodes.len();
    let plan = Plan::new(nodes, time)?;
    let original = (0..n).collect::<Vec<_>>();
    let base = plan.simulate(&original);
    let mut best = (base, None);
    for p in PRIORITIES {
        let order = plan.greedy(p);
        let t = plan.simulate(&order);
        if t < best.0 {
            best = (t, Some(order));
        }
    }
    Ok(best.1)
}

/// Reissue `nodes` in the estimated best order. The SDK must infer exactly
/// the same predecessors from the new order, otherwise nothing changes.
pub(crate) fn schedule(b: &DagBinder<'_>, nodes: Vec<Node>, time: &[u32]) -> Result<Vec<Node>> {
    Ok(schedule_timed(b, nodes, time)?.0)
}

/// As `schedule`, also returning the estimate of every reissued call.
pub(crate) fn schedule_timed(
    b: &DagBinder<'_>,
    nodes: Vec<Node>,
    time: &[u32],
) -> Result<(Vec<Node>, Vec<u32>)> {
    let Some(order) = choose(&nodes, time)? else {
        return Ok((nodes, time.to_vec()));
    };
    let time = order.iter().map(|&old| time[old]).collect::<Vec<_>>();
    let mut at = vec![usize::MAX; nodes.len()];
    for (new, &old) in order.iter().enumerate() {
        at[old] = new;
    }
    let mut input = nodes.into_iter().map(Some).collect::<Vec<_>>();
    let mut out = Vec::with_capacity(order.len());
    for &old in &order {
        let mut n = input[old].take().ok_or("repeated list entry")?;
        for a in &mut n.after {
            *a = at[*a];
            if *a >= out.len() {
                return Err("list schedule reversed an edge".into());
            }
        }
        n.after.sort_unstable();
        out.push(n);
    }
    let edges = out.iter().map(|n| n.after.clone()).collect::<Vec<_>>();
    let checked = b
        .with_tiled_dependencies(out)
        .map_err(|e| format!("list dependencies: {e}"))?;
    if checked.len() != edges.len()
        || checked.iter().zip(&edges).any(|(n, e)| {
            let mut got = n.after.clone();
            got.sort_unstable();
            got != *e
        })
    {
        return Err("list schedule changed dataflow".into());
    }
    Ok((checked, time))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn plan(engine: &[usize], time: &[u64], after: &[&'static [usize]]) -> Plan<'static> {
        let mut p = Plan {
            nodes: &[],
            engine: engine.to_vec(),
            descriptors: engine.iter().map(|&e| u32::from(e == 0)).collect(),
            after: after.to_vec(),
            time: time.to_vec(),
            tail: time.to_vec(),
            fresh: false,
        };
        for k in (0..time.len()).rev() {
            for &a in p.after[k] {
                let path = p.time[a] + p.latency(a, k) + p.tail[k];
                p.tail[a] = p.tail[a].max(path);
            }
        }
        p
    }
    #[test]
    fn greedy_orders_are_topological_and_never_slower() {
        // Two chains on alternating engines plus independent filler.
        let p = plan(
            &[0, 1, 0, 1, 0, 0, 1],
            &[50, 40, 50, 40, 200, 200, 100],
            &[&[], &[0], &[1], &[2], &[], &[4], &[]],
        );
        let base = p.simulate(&[0, 1, 2, 3, 4, 5, 6]);
        for pr in PRIORITIES {
            let o = p.greedy(pr);
            let mut seen = vec![false; o.len()];
            for &k in &o {
                assert!(p.after[k].iter().all(|&a| seen[a]));
                seen[k] = true;
            }
            assert!(seen.into_iter().all(|s| s));
            let _ = p.simulate(&o);
        }
        let best = PRIORITIES
            .iter()
            .map(|&pr| p.simulate(&p.greedy(pr)))
            .min()
            .unwrap();
        assert!(best <= base);
    }
    #[test]
    fn dispatches_drain_after_sixty_four_descriptors() {
        let engine = vec![0; 65];
        let time = vec![10; 65];
        let after: Vec<&'static [usize]> = vec![&[]; 65];
        let p = plan(&engine, &time, &after);
        let order = (0..65).collect::<Vec<_>>();
        assert_eq!(p.simulate(&order), 64 * 10 + BARRIER + 10);
    }
}
