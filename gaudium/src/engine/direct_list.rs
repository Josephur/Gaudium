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
    arena::Span,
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
        // The calls whose inputs are all placed; the key ends with the call, so their order here
        // does not matter.
        let mut ready: Vec<usize> = (0..n).filter(|&k| waiting[k] == 0).collect();
        let mut free = [0u64; 3];
        let mut picked = Vec::with_capacity(n);
        for _ in 0..n {
            let mut best: Option<((i128, u64, Reverse<u64>, usize), usize)> = None;
            for (at, &k) in ready.iter().enumerate() {
                let begin = self.after[k]
                    .iter()
                    .fold(free[self.engine[k]], |t, &a| t.max(done[a] + self.latency(a, k)));
                let key = (
                    100 * i128::from(begin) - priority * i128::from(self.tail[k]),
                    begin,
                    Reverse(self.tail[k]),
                    k,
                );
                if best.is_none_or(|b| key < b.0) {
                    best = Some((key, at));
                }
            }
            let Some(((_, begin, _, k), at)) = best else {
                return (0..n).collect();
            };
            ready.swap_remove(at);
            done[k] = begin + self.time[k];
            free[self.engine[k]] = done[k];
            picked.push((begin, k));
            for &s in &succ[k] {
                waiting[s] -= 1;
                if waiting[s] == 0 {
                    ready.push(s);
                }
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
pub(crate) fn choose(nodes: &[Node], time: &[u32]) -> Result<Option<Vec<usize>>> {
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

/// The modelled time of `nodes` issued in `order`, dispatch barriers included.
#[cfg(test)]
pub(crate) fn estimate(nodes: &[Node], time: &[u32], order: &[usize]) -> Result<u64> {
    Ok(Plan::new(nodes, time)?.simulate(order))
}

/// `nodes` and their estimates in the issue order `order`, every wait renumbered.
// TODO(rusty-bends-overhaul): Ok means order is a permutation that keeps every wait backwards,
// and node k of the result is node order[k] waiting for the same operations.
pub(crate) fn reissue(nodes: Vec<Node>, time: &[u32], order: &[usize]) -> Result<(Vec<Node>, Vec<u32>)> {
    if order.len() != nodes.len() || time.len() != nodes.len() || order.iter().any(|&k| k >= nodes.len()) {
        return Err("incomplete list order".into());
    }
    let time = order.iter().map(|&old| time[old]).collect::<Vec<_>>();
    let mut at = vec![usize::MAX; nodes.len()];
    for (new, &old) in order.iter().enumerate() {
        at[old] = new;
    }
    let mut input = nodes.into_iter().map(Some).collect::<Vec<_>>();
    let mut out = Vec::with_capacity(order.len());
    for &old in order {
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
    Ok((out, time))
}

/// The SDK's inference of a program's edges: a session's, over the buffers it owns, or in a host
/// check the SDK's own over the buffers a session would own.
pub(crate) trait Infer {
    /// `nodes` with every tensor edge added. `reuse` lists the spans a program may write again.
    fn infer(&self, nodes: Vec<Node>, reuse: &[Span]) -> Result<Vec<Node>>;
}

impl Infer for DagBinder<'_> {
    fn infer(&self, nodes: Vec<Node>, reuse: &[Span]) -> Result<Vec<Node>> {
        Ok(if reuse.is_empty() { self.with_tiled_dependencies(nodes) } else { self.with_tiled_reuse(nodes, reuse) }?)
    }
}

/// Reissue `nodes` in the estimated best order. The SDK must infer exactly
/// the same predecessors from the new order, otherwise nothing changes.
pub(crate) fn schedule(b: &impl Infer, nodes: Vec<Node>, time: &[u32]) -> Result<Vec<Node>> {
    Ok(schedule_timed(b, nodes, time)?.0)
}

/// As `schedule`, also returning the estimate of every reissued call.
pub(crate) fn schedule_timed(
    b: &impl Infer,
    nodes: Vec<Node>,
    time: &[u32],
) -> Result<(Vec<Node>, Vec<u32>)> {
    let Some(order) = choose(&nodes, time)? else {
        return Ok((nodes, time.to_vec()));
    };
    let (out, time) = reissue(nodes, time, &order)?;
    let edges = out.iter().map(|n| n.after.clone()).collect::<Vec<_>>();
    let checked = b
        .infer(out, &[])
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

/// One operation in a two-tile merged engine schedule, shared by paired prompt
/// pipelines across Direct model families.
///
/// Each independent tile contributes one ready queue per compute engine
/// (`0 = MME`, `1 = TPC`). Within each queue the caller's issue order is kept,
/// and cross-engine inputs must complete before an operation leaves its queue.
pub(crate) struct MergeJob {
    pub(crate) engine: usize,
    pub(crate) after: Vec<usize>,
    pub(crate) time: u32,
}

/// The merge of four engine queues (two tiles × two engines) with the earliest
/// finish in a two-engine model without dispatch barriers.
pub(crate) fn merge_order(work: &[MergeJob], queues: &[Vec<usize>; 4]) -> Result<Vec<usize>> {
    let mut best = u32::MAX;
    let mut chosen = vec![];
    for (finish, ord) in merge_orders(work, queues, &[0, 3, 7, 15], &[0, -25, 25, -100, 100])? {
        if finish < best {
            best = finish;
            chosen = ord;
        }
    }
    Ok(chosen)
}

/// Every earliest-start merge of the four engine queues, one per critical-path
/// priority (percent) and second-tile head start (tenths of a microsecond),
/// each paired with the later of its two engine completion times.
pub(crate) fn merge_orders(
    work: &[MergeJob],
    queues: &[Vec<usize>; 4],
    priorities: &[i64],
    biases: &[i64],
) -> Result<Vec<(u32, Vec<usize>)>> {
    let mut tail = work.iter().map(|j| j.time).collect::<Vec<_>>();
    for (k, job) in work.iter().enumerate().rev() {
        if job.time == 0 || job.engine >= 2 {
            return Err("invalid prompt work".into());
        }
        for &a in &job.after {
            if a >= k {
                return Err("invalid prompt predecessor".into());
            }
            tail[a] = tail[a].max(
                work[a]
                    .time
                    .checked_add(tail[k])
                    .ok_or("prompt path overflow")?,
            );
        }
    }
    let mut out = Vec::with_capacity(priorities.len() * biases.len());
    for &priority in priorities {
        for &bias in biases {
            let mut ready = [0usize; 4];
            let mut done = vec![0u32; work.len()];
            let mut free = [0u32; 2];
            let mut ord = Vec::with_capacity(work.len());
            for _ in 0..work.len() {
                let mut pick = None;
                for (q, list) in queues.iter().enumerate() {
                    let Some(&k) = list.get(ready[q]) else {
                        continue;
                    };
                    let j = work.get(k).ok_or("prompt job index")?;
                    if j.engine != q % 2 || done[k] != 0 {
                        return Err("misplaced prompt job".into());
                    }
                    if j.after.iter().any(|&a| done[a] == 0) {
                        continue;
                    }
                    let start = j.after.iter().fold(free[j.engine], |t, &a| t.max(done[a]));
                    let merit = 100 * (start as i64 + bias * (q / 2) as i64)
                        - priority * i64::from(tail[k]);
                    let cand = (merit, start, Reverse(tail[k]), q, k);
                    if pick.is_none_or(|p| cand < p) {
                        pick = Some(cand)
                    }
                }
                let (_, start, _, q, k) = pick.ok_or("cycle in staggered work")?;
                let j = &work[k];
                let end = start
                    .checked_add(j.time)
                    .ok_or("prompt schedule overflow")?;
                done[k] = end;
                free[j.engine] = end;
                ready[q] += 1;
                ord.push((start, k));
            }
            ord.sort_unstable();
            out.push((free[0].max(free[1]), ord.into_iter().map(|x| x.1).collect()));
        }
    }
    Ok(out)
}

const PAIR_BIASES: [i64; 11] = [0, -25, 25, -50, 50, -100, 100, -200, 200, -400, 400];
const PAIR_PRIORITIES: [i64; 6] = [0, 3, 7, 15, 30, 60];

/// Merge two view-disjoint tile streams `(nodes, est_tenths_us)` into one
/// interleaved MME/TPC program, keeping each stream's per-engine issue order
/// and refusing any merge that induces a cross-stream dataflow dependency.
///
/// When `score` is `Some(f)`, candidate merges (over both raw and `f`-scaled
/// estimates) are ranked with `best_order` including 64-descriptor MME
/// dispatch barriers and TPC fresh-list cuts; otherwise the plain earliest-
/// finish merge (`merge_order`) is used.
// TODO(rusty-bends-overhaul): prove merge_pair preserves every intra-stream
// dependency and rejects any pair whose views create a cross-stream edge.
pub(crate) fn merge_pair(
    b: &DagBinder<'_>,
    streams: [(Vec<Node>, Vec<u32>); 2],
    reuse: &[Span],
    score: Option<&dyn Fn(&Operation, u32) -> u32>,
) -> Result<Vec<Node>> {
    let infer = |nodes: Vec<Node>| {
        if reuse.is_empty() {
            b.with_tiled_dependencies(nodes)
        } else {
            b.with_tiled_reuse(nodes, reuse)
        }
        .map_err(|e| e.to_string())
    };
    merge_pair_by(infer, streams, score)
}

/// [`merge_pair`] with the dependency inference `infer`: a session's, or the SDK's own over
/// stand-in buffers on a host.
pub(crate) fn merge_pair_by(
    infer: impl Fn(Vec<Node>) -> std::result::Result<Vec<Node>, String>,
    streams: [(Vec<Node>, Vec<u32>); 2],
    score: Option<&dyn Fn(&Operation, u32) -> u32>,
) -> Result<Vec<Node>> {
    let mut input: Vec<Option<(Node, u32)>> = Vec::new();
    let mut work: Vec<MergeJob> = Vec::new();
    let mut queues: [Vec<usize>; 4] = Default::default();
    for (s, (nodes, time)) in streams.into_iter().enumerate() {
        if nodes.len() != time.len() {
            return Err("missing paired estimates".into());
        }
        let start = input.len();
        for (mut n, t) in nodes.into_iter().zip(time) {
            for a in &mut n.after {
                *a += start;
            }
            let engine = match n.op {
                Operation::Tpc(_) => 1,
                Operation::Edma(_) => return Err("paired tiles copy with EDMA".into()),
                _ => 0,
            };
            let q = &mut queues[2 * s + engine];
            let mut after = n.after.clone();
            if let Some(&prior) = q.last() {
                after.push(prior);
            }
            q.push(input.len());
            input.push(Some((n, t)));
            work.push(MergeJob {
                engine,
                after,
                time: t.max(1),
            });
        }
    }
    let merged = if let Some(score_fn) = score {
        let (nodes, est): (Vec<_>, Vec<_>) = input
            .iter()
            .map(|x| x.as_ref().map(|(n, t)| (n.clone(), *t)))
            .collect::<Option<Vec<_>>>()
            .ok_or("repeated paired call")?
            .into_iter()
            .unzip();
        let est = nodes
            .iter()
            .zip(est)
            .map(|(n, t)| score_fn(&n.op, t))
            .collect::<Vec<_>>();
        let scaled = work
            .iter()
            .zip(&input)
            .map(|(j, x)| MergeJob {
                engine: j.engine,
                after: j.after.clone(),
                time: x.as_ref().map_or(j.time, |(n, _)| score_fn(&n.op, j.time)),
            })
            .collect::<Vec<_>>();
        let mut wide = merge_orders(&work, &queues, &PAIR_PRIORITIES, &PAIR_BIASES)?;
        wide.extend(merge_orders(&scaled, &queues, &PAIR_PRIORITIES, &PAIR_BIASES)?);
        best_order(
            &nodes,
            &est,
            std::iter::once(merge_order(&work, &queues)?).chain(wide.into_iter().map(|x| x.1)),
        )?
    } else {
        merge_order(&work, &queues)?
    };
    let mut seen = vec![usize::MAX; work.len()];
    let mut out = Vec::with_capacity(work.len());
    for k in merged {
        let (mut n, _) = input[k].take().ok_or("repeated paired call")?;
        for a in &mut n.after {
            *a = seen[*a];
            if *a >= out.len() {
                return Err("paired order reversed an edge".into());
            }
        }
        n.after.sort_unstable();
        seen[k] = out.len();
        out.push(n);
    }
    if out.len() != work.len() {
        return Err("missing paired call".into());
    }
    let edges = out.iter().map(|n| n.after.clone()).collect::<Vec<_>>();
    let checked = infer(out).map_err(|e| format!("paired tiles: {e}"))?;
    if checked.len() != edges.len()
        || checked.iter().zip(&edges).any(|(n, e)| {
            let mut got = n.after.clone();
            got.sort_unstable();
            got != *e
        })
    {
        return Err("paired 512-row tiles share a view".into());
    }
    Ok(checked)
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
    fn a_reissue_is_a_permutation_with_backward_waits() {
        use g2cf_exec::arena::Arena;
        let mut a = Arena::hbm(0x1001_6000_0000_0000, 1 << 21).unwrap();
        let mut m = || a.persistent(2 * 64 * 64, 128).unwrap();
        let mut product = |after: Vec<usize>| {
            let mut v = || {
                let s = m();
                g2cf_mme_desc::Bf16Matrix::new(s.address(), s.bytes(), 64)
            };
            Node { op: Operation::Gemm(g2cf_mme_desc::Gemm::bf16(64, 64, 64, v(), v(), v()).unwrap()), after }
        };
        let nodes = vec![product(vec![]), product(vec![0]), product(vec![]), product(vec![1, 2])];
        let (out, time) = reissue(nodes.clone(), &[1, 2, 3, 4], &[2, 0, 1, 3]).unwrap();
        assert_eq!(time, [3, 1, 2, 4]);
        assert_eq!(out.iter().map(|n| n.after.clone()).collect::<Vec<_>>(), [vec![], vec![], vec![1], vec![0, 2]]);
        for bad in [&[1, 0, 2, 3][..], &[0, 1, 1, 3], &[0, 1, 2], &[0, 1, 2, 4]] {
            assert!(reissue(nodes.clone(), &[1, 2, 3, 4], bad).is_err(), "{bad:?}");
        }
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
