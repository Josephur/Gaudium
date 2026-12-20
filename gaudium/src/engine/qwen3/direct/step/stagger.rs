//! Process two consecutive prompt tiles, keeping the first two layers ahead.
//! A section runs A's next group alongside B's previous group, then drains.
//! The same layer's state is never touched by both tiles in one section.
//! Each tile's embedding and drafter context are separate ordered sections.
use super::super::layout;
use super::*;
use std::ops::Range;

pub(in super::super) const ROWS: usize = 256;
const GROUP_LAYERS: usize = layout::SECTION_LAYERS / 2;
const GROUPS: usize = layout::LAYERS / GROUP_LAYERS;
const EMBEDDINGS: usize = 2;
const CONTEXTS: usize = 2;
// One leading group, one trailing group, GROUPS - 1 pairs.
pub(in super::super) const TARGET: usize = EMBEDDINGS + GROUPS + 1;
pub(in super::super) const STAGES: usize = TARGET + CONTEXTS;

pub(super) fn group(name: &str) -> Option<usize> {
    layout::layer(name).map(|l| l / GROUP_LAYERS)
}

// Rounded estimates from queue traces of the 256-row target. List intervals
// include waits. The estimates only rank valid orders and never set a barrier,
// a timeout, a memory budget or a descriptor count.
fn cost(name: &str, guid: &str, wd: u32) -> u32 {
    let fp8 = guid.starts_with("fp8_gemm");
    if wd > 0 {
        let unit = if fp8 { 1 } else { 2 };
        if name.ends_with("_mo_gemm") || name.ends_with("_gate_gemm") || name.ends_with("_up_gemm")
        {
            return unit * 86;
        }
        if name.ends_with("_qkvz_gemm") {
            return unit * wd * 5 / 2;
        }
        if name.ends_with("_attn_gemm") {
            return unit * 30;
        }
        if name.ends_with("_qg_gemm") {
            return unit * 64;
        }
        if name.ends_with("_pv") {
            return 26;
        }
        if name.ends_with("_qk") {
            return 22;
        }
        return 5;
    }
    match guid {
        "gaudium_gdn_f32" => 490,
        "gaudium_gdn_gate" => 57,
        "gaudium_gdn_prep" => 95,
        "gaudium_gdn_post" | "gaudium_gdn_post_fp8" => 82,
        _ if name.ends_with("_silu") => 48,
        _ if name.ends_with("_attn_prep") => 85,
        _ if name.ends_with("_softmax") => 360,
        _ if name.ends_with("_combine") => 32,
        _ if name.ends_with("_attn_post") => 17,
        _ => 10,
    }
}

pub(super) fn estimate(
    parts: &mut [Section],
    nodes: &[NodeIoView<'_>],
    bounds: &[(usize, Range<usize>)],
) -> Result<()> {
    if nodes.len() != bounds.len() {
        return Err("incomplete prompt call map".into());
    }
    for p in &mut *parts {
        p.cost = vec![3; p.len()]
    }
    for (n, (i, range)) in nodes.iter().zip(bounds) {
        // A fused call has several source nodes. Charge it only once.
        let part = &mut parts[*i];
        for j in range.clone() {
            // The native graph splits one 312 us group across 36
            // operations. These weights affect queue ordering only.
            let us = if n.guid == "gaudium_gdn_f32" && range.len() > 1 {
                match &part.calls[j] {
                    Call::Project(Operation::DenseF32(p)) => {
                        if p.count() > 48 {
                            12
                        } else {
                            5
                        }
                    }
                    _ => 8,
                }
            } else {
                cost(n.name, n.guid, part.calls[j].tiles())
            };
            part.cost[j] = part.cost[j].max(us);
        }
    }
    Ok(())
}

pub(in super::super) struct Stage(Section, Option<Section>);

// TODO(rusty-bends-overhaul): both input streams retain their section order,
// with exactly one full drain between writers of the same layer's state.
#[cfg(test)]
pub(in super::super) fn sections(
    g: &GraphBuilder,
    v: Views<'_>,
    lib: &mut Library,
    dir: &Path,
) -> Result<Vec<Stage>> {
    let right = v.native;
    paired(g, v, right, lib, dir)
}

pub(in super::super) fn paired(
    g: &GraphBuilder,
    mut v: Views<'_>,
    right: Option<Span>,
    lib: &mut Library,
    dir: &Path,
) -> Result<Vec<Stage>> {
    if v.t != ROWS as u32 || v.odd || v.shortlist || (right.is_some() && v.native != right) {
        return Err("bad paired prompt views".into());
    }
    v.pair = true;
    // The image-capable lowering places the embedding in its own section.
    // Only text-only requests can use this interleave.
    // A seed tile has no drafter context: its last section is a layer group.
    let contexts = usize::from(!v.layout.seed);
    let lhs = lower(g, v, lib, dir, true)?;
    v.odd = true;
    v.native = right;
    let rhs = lower(g, v, lib, dir, true)?;
    for p in [&lhs, &rhs] {
        if p.len() != GROUPS + 1 + contexts
            || p[0].name != "embed"
            || p.get(GROUPS + 1).is_some_and(|s| s.name != "ctx_concat")
        {
            return Err(format!(
                "unexpected prompt section count or boundaries ({})",
                p.len()
            )
            .into());
        }
        for (i, s) in p[1..=GROUPS].iter().enumerate() {
            if layout::layer(&s.name) != Some(GROUP_LAYERS * i) {
                return Err(format!("wrong prompt group {i} at {}", s.name).into());
            }
        }
    }
    let mut a = lhs.into_iter();
    let mut b = rhs.into_iter();
    let pop = |it: &mut std::vec::IntoIter<Section>| it.next().ok_or("missing prompt section");
    let mut out = Vec::with_capacity(STAGES);
    out.push(Stage(pop(&mut a)?, None));
    out.push(Stage(pop(&mut b)?, None));
    out.push(Stage(pop(&mut a)?, None));
    for _ in 1..GROUPS {
        out.push(Stage(pop(&mut a)?, Some(pop(&mut b)?)));
    }
    out.push(Stage(pop(&mut b)?, None));
    for _ in 0..contexts {
        out.push(Stage(pop(&mut a)?, None));
        out.push(Stage(pop(&mut b)?, None));
    }
    if a.next().is_some() || b.next().is_some() || out.len() != TARGET + CONTEXTS * contexts {
        return Err("unplaced prompt section".into());
    }
    Ok(out)
}

fn times(s: &Section) -> Result<Vec<u32>> {
    if s.cost.len() != s.len() {
        return Err("missing prompt costs".into());
    }
    let inv = s.order.inverse(s.len())?;
    let mut out = vec![0; s.len()];
    for (i, k) in inv.into_iter().enumerate() {
        out[k] = s.cost[i];
    }
    Ok(out)
}

/// Each independent tile contributes one ready queue per compute engine.
/// Within a queue we preserve the reference issue order. Cross-engine inputs
/// have to be produced before a call can leave its queue.
pub(super) struct Job {
    pub(super) engine: usize,
    pub(super) after: Vec<usize>,
    pub(super) time: u32,
}
/// The merge with the earliest finish in a two-engine model without
/// dispatch barriers. Try earliest start and small critical-path
/// priorities (percent), with an optional head start for either tile
/// (tenths of a microsecond), independent of prompt data.
pub(super) fn order(work: &[Job], queues: &[Vec<usize>; 4]) -> Result<Vec<usize>> {
    let mut best = u32::MAX;
    let mut chosen = vec![];
    for (finish, ord) in orders(work, queues, &[0, 3, 7, 15], &[0, -25, 25, -100, 100])? {
        if finish < best {
            best = finish;
            chosen = ord;
        }
    }
    Ok(chosen)
}

/// Every earliest-start merge of the engine queues, one per priority and
/// head start, each with the later of its two last completions.
pub(super) fn orders(
    work: &[Job],
    queues: &[Vec<usize>; 4],
    priorities: &[i64],
    biases: &[i64],
) -> Result<Vec<(u32, Vec<usize>)>> {
    use std::cmp::Reverse;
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
// TODO(rusty-bends-overhaul): move every operation and edge once. If a
// shared view induces even one new dependency, refuse the entire program.
fn interleave(b: &DagBinder<'_>, parts: [&Section; 2], lib: &Ready<'_>) -> Result<Vec<Node>> {
    let mut input = vec![];
    let mut work = vec![];
    let mut queues: [Vec<usize>; 4] = Default::default();
    for (s, part) in parts.into_iter().enumerate() {
        let start = input.len();
        for (mut n, time) in part.ordered(b, lib)?.into_iter().zip(times(part)?) {
            for a in &mut n.after {
                *a += start;
            }
            let engine = usize::from(matches!(n.op, Operation::Tpc(_)));
            let q = &mut queues[2 * s + engine];
            let mut after = n.after.clone();
            if let Some(&prior) = q.last() {
                after.push(prior);
            }
            q.push(input.len());
            input.push(Some(n));
            work.push(Job {
                engine,
                after,
                time,
            });
        }
    }
    let mut seen = vec![usize::MAX; work.len()];
    let mut out = vec![];
    for k in order(&work, &queues)? {
        let mut n = input[k].take().ok_or("repeated prompt job")?;
        for a in &mut n.after {
            *a = seen[*a];
            if *a >= out.len() {
                return Err("prompt schedule reversed an edge".into());
            }
        }
        seen[k] = out.len();
        out.push(n);
    }
    if out.len() != work.len() {
        return Err("missing prompt job".into());
    }

    let edges = out.iter().map(|n| n.after.clone()).collect::<Vec<_>>();
    let checked = b
        .with_tiled_dependencies(out)
        .map_err(|e| format!("stagger dependencies: {e}"))?;
    if checked.len() != edges.len()
        || checked
            .iter()
            .zip(&edges)
            .any(|(n, edges)| n.after != *edges)
    {
        return Err("stagger changed dataflow".into());
    }
    Ok(checked)
}
impl Stage {
    // Only QK and PV use Operation::Fp32 in the paired target. The other
    // stages, including both embeddings and the two draft context updates,
    // can use the same full-length program at every position.
    pub(in super::super) fn has_attention(&self) -> bool {
        std::iter::once(&self.0).chain(&self.1).any(|section| {
            section
                .calls
                .iter()
                .any(|c| matches!(c, Call::Project(Operation::Fp32(_))))
        })
    }

    pub(in super::super) fn prepare(self, s: &mut DagSession, lib: &Ready<'_>) -> Result<Compiled> {
        let Stage(a, right) = self;
        let Some(b) = right else {
            return a.build(s, lib);
        };
        let p = s.prepare_tiled_windows(|binder| interleave(binder, [&a, &b], lib))?;
        s.verify_program(&p)?;
        Ok(Compiled {
            program: p,
            physical: a.tiles() + b.tiles(),
            page: None,
            name: format!("{}+{}", a.name, b.name),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn job(engine: usize, time: u32, after: &[usize]) -> Job {
        Job {
            engine,
            time,
            after: after.to_vec(),
        }
    }
    #[test]
    fn overlap_orders_each_stream_and_preserves_join_edges() -> Result<()> {
        // Two producer-consumer chains use opposite engines.
        let work = [
            job(0, 80, &[]),
            job(1, 10, &[0]),
            job(0, 10, &[0, 1]),
            job(1, 60, &[]),
            job(0, 20, &[3]),
            job(1, 5, &[3, 4]),
        ];
        let qs = [vec![0, 2], vec![1], vec![4], vec![3, 5]];
        let schedule = order(&work, &qs)?;
        assert_eq!(&schedule[..2], &[0, 3]);
        let mut at = vec![None; work.len()];
        for (i, k) in schedule.into_iter().enumerate() {
            assert_eq!(at[k].replace(i), None);
            assert!(work[k].after.iter().all(|&a| at[a].is_some_and(|p| p < i)));
        }
        assert!(at.into_iter().all(|v| v.is_some()));
        Ok(())
    }
    #[test]
    fn malformed_prompt_queues_are_refused() {
        let qs = [vec![0], vec![1], vec![], vec![]];
        assert!(order(&[job(0, 1, &[1]), job(1, 2, &[0])], &qs).is_err());
        assert!(order(&[job(0, 1, &[]), job(1, 2, &[1])], &qs).is_err());
        assert!(order(&[job(0, 1, &[]), job(0, 2, &[])], &qs).is_err());
        let work = [job(0, 1, &[]), job(1, 2, &[0])];
        assert!(order(&work, &[vec![0, 0], vec![], vec![], vec![]]).is_err());
        assert!(order(&work, &[vec![2], vec![], vec![], vec![]]).is_err());
        assert!(order(&work, &[vec![], vec![1], vec![], vec![]]).is_err());
    }
}
