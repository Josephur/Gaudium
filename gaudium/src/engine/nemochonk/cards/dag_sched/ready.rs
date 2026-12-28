//! Deterministic ready-set scheduling of bound compute operations.
use std::cmp::Reverse;

mod v2;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in super::super) enum Priority {
    LargeGemm,
    FeedMatrix,
    PolishBurst,
    PolishShortCover,
    GentleDecode,
    GentlePrefill,
    TicketLocalV2 { prefill: bool },
    BurstV2 { prefill: bool },
    SiblingsV2 { prefill: bool },
    ChainPolish,
    FeedPolish,
}

#[derive(Clone, Copy)]
pub(super) struct Work<'a> {
    after: &'a [usize],
    matrix: bool,
    bits: i64,
    bytes: u64,
    pub(super) depth: i64,
}

impl<'a> Work<'a> {
    pub(super) fn new(bytes: Option<u64>, after: &'a [usize]) -> Self {
        Self {
            after,
            matrix: bytes.is_some(),
            bits: bytes.unwrap_or(1).max(1).ilog2().into(),
            bytes: bytes.unwrap_or_default(),
            depth: 0,
        }
    }

    // Ranking estimates only. The command stream contains no delay instructions.
    fn duration(self) -> u64 {
        if self.matrix {
            (self.bytes / 2200).max(2000)
        } else {
            6000
        }
    }

    fn size_cost(self) -> u64 {
        if self.matrix {
            8 + (self.bytes >> 17).isqrt()
        } else {
            16
        }
    }

    fn gemm(self, local: bool) -> i64 {
        8 * i64::from(self.matrix) + self.depth + 2 * self.bits - i64::from(local)
    }
}

#[derive(Default, Clone, Copy)]
struct Timing {
    release: u64,
    next_matrix: i64,
    remaining_parent: usize,
    unlock: i64,
}

impl Priority {
    // TODO(rusty-bends-overhaul): only ready nodes are candidates, and input position resolves all ties.
    pub(super) fn order(self, work: &mut [Work<'_>]) -> Result<Vec<usize>, String> {
        let n = work.len();
        let gentle = matches!(self, Self::GentleDecode | Self::GentlePrefill);
        let fitted = match self {
            Self::GentleDecode => Some(false),
            Self::GentlePrefill => Some(true),
            Self::TicketLocalV2 { prefill }
            | Self::BurstV2 { prefill }
            | Self::SiblingsV2 { prefill } => Some(prefill),
            _ => None,
        };
        let polished =
            fitted.is_some() || matches!(self, Self::PolishBurst | Self::PolishShortCover);
        let mut timing = vec![Timing::default(); if polished { n } else { 0 }];
        let mut children = vec![Vec::new(); n];
        let mut left: Vec<_> = work.iter().map(|w| w.after.len()).collect();
        let mut ready = Vec::new();
        for i in (0..n).rev() {
            if left[i] == 0 {
                ready.push(i);
            }
            for &p in work[i].after {
                if p >= i || children[p].last() == Some(&i) {
                    return Err(format!("invalid issue edge {p} -> {i}"));
                }
                children[p].push(i);
                work[p].depth = work[p].depth.max(work[i].depth + 1);
                if polished {
                    timing[i].remaining_parent ^= p;
                    if left[i] == 1 && work[i].matrix {
                        timing[p].unlock += work[i].bits;
                    }
                    let next = if work[i].matrix {
                        work[i].bits
                    } else {
                        timing[i].next_matrix / 2
                    };
                    timing[p].next_matrix = timing[p].next_matrix.max(next);
                }
            }
        }
        if matches!(self, Self::ChainPolish | Self::FeedPolish) {
            // Already in the native time order, including post-chain reuse edges.
            let mut order = if self == Self::FeedPolish {
                v2::feed(work, &children, &mut left)
            } else {
                (0..n).collect()
            };
            v2::polish(work, &children, &mut order, true);
            return Ok(order);
        }
        if polished && work.windows(2).all(|pair| pair[0].matrix == pair[1].matrix) {
            return Ok((0..n).collect());
        }
        let siblings = matches!(self, Self::SiblingsV2 { .. });
        let tails = if siblings || matches!(self, Self::TicketLocalV2 { .. }) {
            v2::seed_tails(work, &children, siblings)
        } else {
            Vec::new()
        };
        let mut order = Vec::with_capacity(n);
        let mut last: Option<Work<'_>> = None;
        let mut free = [0u64; 2];
        while !ready.is_empty() {
            // Bound the v2 ready scan even on a completely independent graph.
            let candidates = if fitted.is_some() {
                &ready[..ready.len().min(512)]
            } else {
                &ready[..]
            };
            let first = if gentle {
                candidates.iter().copied().min().unwrap_or(0)
            } else {
                0
            };
            let Some((slot, &i)) = candidates.iter().enumerate().max_by_key(|&(_, &i)| {
                let w = work[i];
                let local = last.is_some_and(|v| v.matrix == w.matrix);
                let (start, preferred, score, tie) = match self {
                    Self::LargeGemm => (0, false, w.gemm(local), 0),
                    Self::FeedMatrix | Self::FeedPolish | Self::ChainPolish => {
                        (0, false, 64 * i64::from(w.matrix) - i as i64, 0)
                    }
                    Self::SiblingsV2 { .. } => {
                        let start = timing[i].release.max(free[w.matrix as usize]);
                        (start, false, tails[i], -(w.size_cost() as i64))
                    }
                    Self::PolishBurst
                    | Self::PolishShortCover
                    | Self::GentleDecode
                    | Self::TicketLocalV2 { .. }
                    | Self::BurstV2 { .. }
                    | Self::GentlePrefill => {
                        let start = timing[i].release.max(free[w.matrix as usize]);
                        let score = 4 * w.depth
                            + children[i].len() as i64
                            + 8 * i64::from(local)
                            + timing[i].unlock.min(64)
                            + timing[i].next_matrix;
                        if gentle {
                            let lead = 64 * i64::from(w.matrix) - i as i64;
                            (start, i <= first + 16, score + w.bits, lead)
                        } else if matches!(self, Self::TicketLocalV2 { .. }) {
                            (start, false, score + 2 * w.bits, tails[i])
                        } else if self == Self::PolishShortCover {
                            // With equal starts, the shortest duration finishes first.
                            let covered =
                                start.saturating_add(w.duration()) <= free[(!w.matrix) as usize];
                            (start, covered, -(w.duration() as i64), score)
                        } else {
                            let sibling = local && last.is_some_and(|v| v.after == w.after);
                            (start, sibling, score, w.gemm(local))
                        }
                    }
                };
                // Siblings coalesces even across unequal starts. Burst only breaks start ties.
                let group = siblings && local && last.is_some_and(|v| v.after == w.after);
                (group, Reverse(start), preferred, score, tie, Reverse(i))
            }) else {
                break;
            };
            ready.swap_remove(slot);
            order.push(i);
            let w = work[i];
            last = Some(w);
            let clock = &mut free[w.matrix as usize];
            if polished {
                let duration = if siblings {
                    w.size_cost()
                } else {
                    w.duration()
                };
                *clock = (*clock).max(timing[i].release).saturating_add(duration);
            }
            for &c in &children[i] {
                if polished {
                    timing[c].release = timing[c].release.max(*clock);
                    // XOR cancels each issued parent. At a single remaining edge,
                    // credit that parent exactly once for unlocking the matrix.
                    timing[c].remaining_parent ^= i;
                    if left[c] == 2 && work[c].matrix {
                        let p = timing[c].remaining_parent;
                        timing[p].unlock += work[c].bits;
                    }
                }
                left[c] -= 1;
                if left[c] == 0 {
                    ready.push(c);
                }
            }
        }
        if let Some(prefill) = fitted {
            v2::polish(work, &children, &mut order, prefill);
        } else if polished {
            polish(work, &children, &mut order);
        }
        Ok(order)
    }
}

// Both cost models share the same queue order. Keep their clocks together.
type Times = [u64; 2];
#[derive(Clone, Copy, Default)]
struct Clocks([Times; 2]);

impl Clocks {
    fn span(self) -> Times {
        std::array::from_fn(|k| self.0[0][k].max(self.0[1][k]))
    }

    fn issue(&mut self, i: usize, w: Work<'_>, cost: Times, end: &mut [Times]) {
        let engine = &mut self.0[w.matrix as usize];
        for &p in w.after {
            for k in 0..2 {
                engine[k] = engine[k].max(end[p][k]);
            }
        }
        for k in 0..2 {
            engine[k] = engine[k].saturating_add(cost[k]);
        }
        end[i] = *engine;
    }
}

// TODO(rusty-bends-overhaul): a move crosses no parent, improves at least one span and worsens neither.
fn polish(work: &[Work<'_>], children: &[Vec<usize>], order: &mut [usize]) {
    let n = work.len();
    let costs: Vec<_> = work.iter().map(|w| [w.size_cost(), w.duration()]).collect();
    let mut pos = vec![0; n];
    let mut end = vec![[0; 2]; n];
    let mut clocks = vec![Clocks::default(); n + 1];
    for (j, &i) in order.iter().enumerate() {
        pos[i] = j;
        clocks[j + 1] = clocks[j];
        clocks[j + 1].issue(i, work[i], costs[i], &mut end);
    }

    for _ in 0..2 {
        let mut changed = false;
        let mut prev = [None; 2];
        for j in 0..n {
            let i = order[j];
            let engine = work[i].matrix as usize;
            let Some(x) = prev[engine].replace(j) else {
                continue;
            };
            if work[i].after.iter().any(|&p| pos[p] >= x)
                || (children[i].is_empty() && children[order[x]].is_empty())
            {
                continue;
            }
            let before = clocks[n].span();
            order[x..=j].rotate_right(1);
            // The unchanged suffix cannot finish sooner when both queues lag
            // in both models and no earlier completion has a pending reader.
            let mut through = j;
            let mut stop = n;
            for k in x..n {
                let id = order[k];
                let old = end[id];
                let mut next = clocks[k];
                next.issue(id, work[id], costs[id], &mut end);
                if end[id][0] < old[0] || end[id][1] < old[1] {
                    for &child in &children[id] {
                        through = through.max(pos[child]);
                    }
                }
                let dominated = k >= through
                    && (0..2).all(|e| (0..2).all(|m| next.0[e][m] >= clocks[k + 1].0[e][m]));
                clocks[k + 1] = next;
                if dominated {
                    stop = k + 1;
                    break;
                }
            }
            let after = clocks[n].span();
            if after == before || after[0] > before[0] || after[1] > before[1] {
                order[x..=j].rotate_left(1);
                for k in x..stop {
                    let id = order[k];
                    clocks[k + 1] = clocks[k];
                    clocks[k + 1].issue(id, work[id], costs[id], &mut end);
                }
                continue;
            }
            for k in x..=j {
                pos[order[k]] = k;
            }
            if j > x + 1 {
                prev[engine] = Some(x + 1);
                prev[1 - engine] = Some(j);
            }
            changed = true;
        }
        if !changed {
            break;
        }
    }
}
