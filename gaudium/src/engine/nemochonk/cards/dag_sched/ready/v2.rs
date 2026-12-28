//! Bounded critical-path improvements to a wired order. All costs are CPU-side ranking units.
use super::{Clocks, Times, Work};

// TODO(rusty-bends-overhaul): the earliest unissued node is ready, and no matrix more than 64 places later can beat it.
pub(super) fn feed(work: &[Work<'_>], children: &[Vec<usize>], left: &mut [usize]) -> Vec<usize> {
    let mut order = Vec::with_capacity(work.len());
    for first in 0..work.len() {
        while left[first] != usize::MAX {
            // Score 64 * matrix - position. A tie favors the earlier index.
            let i = if work[first].matrix {
                first
            } else {
                (first + 1..work.len().min(first + 64))
                    .find(|&j| left[j] == 0 && work[j].matrix)
                    .unwrap_or(first)
            };
            left[i] = usize::MAX;
            order.push(i);
            for &child in &children[i] {
                left[child] -= 1;
            }
        }
    }
    order
}

// Ticket-local breaks equal locality and size scores by the longest remaining
// dependency path. This excludes FIFO edges, which only exist after issue.
// Siblings uses only matrix cost on that path, and size costs for its clocks.
pub(super) fn seed_tails(work: &[Work<'_>], children: &[Vec<usize>], siblings: bool) -> Vec<i64> {
    let mut tail = vec![0i64; work.len()];
    for i in (0..work.len()).rev() {
        let rest = children[i].iter().map(|&j| tail[j]).max().unwrap_or(0);
        let cost = if siblings {
            u64::from(work[i].matrix) * work[i].size_cost()
        } else {
            work[i].duration()
        };
        tail[i] = rest.saturating_add(cost as i64);
    }
    tail
}

fn cost(w: Work<'_>, prefill: bool) -> Times {
    let fitted = if !w.matrix {
        65536
    } else if prefill {
        // 65536 * (1/8 + sqrt(MiB)/32), rounded to nearest integer.
        let scaled = 4 * u128::from(w.bytes);
        let root = scaled.isqrt();
        8192 + root as u64 + u64::from(scaled - root * root > root)
    } else {
        // 65536 * (1/8 + MiB/32), ties to even.
        let q = w.bytes / 512;
        let r = w.bytes % 512;
        8192 + q + u64::from(r > 256 || (r == 256 && q % 2 == 1))
    };
    [fitted, w.duration()]
}

#[derive(Clone, Copy, Default)]
struct Prefix {
    clocks: Clocks,
    last: [Option<usize>; 2],
}

struct Trace {
    pos: Vec<usize>,
    end: Vec<Times>,
    prefix: Vec<Prefix>,
    tail: Vec<Times>,
    remaining: Vec<[Times; 2]>,
}

impl Trace {
    // Once per pass. Moving the current node earlier never changes the unvisited
    // suffix, so its longest paths (including queue edges) stay valid.
    fn backward(
        &mut self,
        work: &[Work<'_>],
        children: &[Vec<usize>],
        costs: &[Times],
        order: &[usize],
    ) -> Times {
        let mut next = [[0; 2]; 2];
        for (j, &i) in order.iter().enumerate().rev() {
            self.pos[i] = j;
            self.remaining[j] = next;
            let q = work[i].matrix as usize;
            let mut tail = next[q];
            for &c in &children[i] {
                for k in 0..2 {
                    tail[k] = tail[k].max(self.tail[c][k]);
                }
            }
            for k in 0..2 {
                tail[k] = tail[k].saturating_add(costs[i][k]);
            }
            next[q] = tail;
            self.tail[i] = tail;
        }
        Clocks(next).span()
    }

    fn extend(&mut self, j: usize, i: usize, w: Work<'_>, cost: Times) {
        let mut prefix = self.prefix[j];
        prefix.clocks.issue(i, w, cost, &mut self.end);
        prefix.last[w.matrix as usize] = Some(j);
        self.prefix[j + 1] = prefix;
        self.pos[i] = j;
    }

    fn replay(&mut self, work: &[Work<'_>], costs: &[Times], start: usize, window: &[usize]) {
        for (offset, &id) in window.iter().enumerate() {
            self.extend(start + offset, id, work[id], costs[id]);
        }
    }

    // TODO(rusty-bends-overhaul): every path crosses this cut via a FIFO or an explicit cross-engine edge.
    fn span(&self, j: usize, crossing: &[(usize, usize)]) -> Times {
        let mut span = [0; 2];
        for q in 0..2 {
            for k in 0..2 {
                let end = self.prefix[j + 1].clocks.0[q][k];
                span[k] = span[k].max(end.saturating_add(self.remaining[j][q][k]));
            }
        }
        for &(p, c) in crossing {
            for k in 0..2 {
                span[k] = span[k].max(self.end[p][k].saturating_add(self.tail[c][k]));
            }
        }
        span
    }
}

// TODO(rusty-bends-overhaul): every accepted rotation crosses no parent and reduces one span without increasing either.
pub(super) fn polish(
    work: &[Work<'_>],
    children: &[Vec<usize>],
    order: &mut [usize],
    prefill: bool,
) {
    let n = order.len();
    if work.windows(2).all(|w| w[0].matrix == w[1].matrix) {
        return;
    }
    let costs: Vec<_> = work.iter().map(|&w| cost(w, prefill)).collect();
    let mut trace = Trace {
        pos: vec![0; n],
        end: vec![[0; 2]; n],
        prefix: vec![Prefix::default(); n + 1],
        tail: vec![[0; 2]; n],
        remaining: vec![[[0; 2]; 2]; n],
    };
    // Bound the two sources of potentially quadratic work: long rotations and
    // large cuts. Stop at a complete, already checked order independent of host speed.
    let scan = work.iter().fold(n, |s, w| s.saturating_add(w.after.len()));
    let mut budget = scan.saturating_mul(64);
    let mut crossing = Vec::new();
    for _ in 0..3 {
        let mut span = trace.backward(work, children, &costs, order);
        let mut changed = false;
        crossing.clear();
        for j in 0..n {
            let i = order[j];
            let q = work[i].matrix as usize;
            trace.extend(j, i, work[i], costs[i]);
            for &c in &children[i] {
                if work[i].matrix != work[c].matrix {
                    crossing.push((i, c));
                }
            }
            // A move can only remove queue edges incident on i. A longest path
            // avoiding it survives, so skip nodes off both critical paths.
            if (0..2)
                .all(|k| trace.end[i][k].saturating_add(trace.tail[i][k] - costs[i][k]) < span[k])
            {
                continue;
            }
            let Some(x) = trace.prefix[j].last[q] else {
                continue;
            };
            let second = trace.prefix[x].last[q];
            let mut best = span;
            let mut target = j;
            for start in [Some(x), second].into_iter().flatten() {
                if work[i].after.iter().any(|&p| trace.pos[p] >= start) {
                    break;
                }
                let Some(left) = budget.checked_sub(crossing.len()) else {
                    return;
                };
                budget = left;
                crossing.retain(|&(_, c)| trace.pos[c] > j);
                for &node in &order[start..=j] {
                    let Some(left) = budget.checked_sub(1 + work[node].after.len()) else {
                        return;
                    };
                    budget = left;
                }
                order[start..=j].rotate_right(1);
                trace.replay(work, &costs, start, &order[start..=j]);
                let after = trace.span(j, &crossing);
                order[start..=j].rotate_left(1);
                if after[0] <= span[0] && after[1] <= span[1] && after < best {
                    best = after;
                    target = start;
                }
                // Restore the prefix before trying a wider rotation.
                trace.replay(work, &costs, start, &order[start..=j]);
            }
            if target != j {
                order[target..=j].rotate_right(1);
                trace.replay(work, &costs, target, &order[target..=j]);
                changed = true;
                span = best;
            }
        }
        if !changed {
            break;
        }
    }
}

#[cfg(test)]
mod tests;
