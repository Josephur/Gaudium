//! DAG edges of a Direct program lowered from a graph in program order.
//!
//! A lowered graph is a list of operations in the order the graph created them, each with the
//! device byte ranges it reads and writes. The DAG runs operations on different engines at the
//! same time, so an operation must wait for every earlier operation it conflicts with: an earlier
//! writer of a byte it reads or writes (read after write, write after write) and an earlier reader
//! of a byte it writes (write after read). Ranges are compared as addresses, so views of one
//! buffer (reshapes, slices, a buffer reused after its last reader) are ordered with no further
//! bookkeeping.
//!
//! Every wait costs synchronisation commands, so each operation keeps only the conflicts no other
//! kept predecessor already implies (a transitive reduction of the conflict edges).

use std::ops::Range;

/// The device bytes one operation reads and writes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Access {
    pub reads: Vec<Range<u64>>,
    pub writes: Vec<Range<u64>>,
}

fn overlap(a: &[Range<u64>], b: &[Range<u64>]) -> bool {
    a.iter()
        .any(|x| b.iter().any(|y| x.start < y.end && y.start < x.end && x.start < x.end && y.start < y.end))
}

fn hull(r: &[Range<u64>]) -> Range<u64> {
    let lo = r.iter().map(|x| x.start).min().unwrap_or(0);
    let hi = r.iter().map(|x| x.end).max().unwrap_or(0);
    lo..hi
}

/// The predecessors one operation of a program can name (the bound of its packet).
pub(crate) const MAX_WAITS: usize = 64;

/// Control edges that run the independent operations `group` as [`MAX_WAITS`] chains, so that an
/// operation reading all their results waits for the chains' ends. None for a smaller group.
// TODO(rusty-bends-overhaul): every operation of the group reaches one of its last MAX_WAITS.
pub(crate) fn chains(group: Range<usize>) -> impl Iterator<Item = (usize, usize)> {
    (group.start + MAX_WAITS..group.end).map(|i| (i - MAX_WAITS, i))
}

/// For each operation, its direct predecessors in ascending order. `control` adds edges
/// `(before, after)` the bytes do not show (both indices into `ops`, `before < after`).
// TODO(rusty-bends-overhaul): i reaches j through the result iff i < j and i conflicts with j
// (shares a byte one of them writes) or (i, j) is a control edge, or i reaches some k that reaches
// j; no listed predecessor is implied by another.
pub(crate) fn predecessors(ops: &[Access], control: &[(usize, usize)]) -> Result<Vec<Vec<usize>>, String> {
    let n = ops.len();
    let mut extra = vec![Vec::new(); n];
    for &(a, b) in control {
        if a >= b || b >= n {
            return Err(format!("control edge {a} -> {b} does not go forward inside {n} operations"));
        }
        extra[b].push(a);
    }
    let words = n.div_ceil(64);
    let hulls: Vec<(Range<u64>, Range<u64>)> = ops
        .iter()
        .map(|o| {
            let all: Vec<_> = o.reads.iter().chain(&o.writes).cloned().collect();
            (hull(&all), hull(&o.writes))
        })
        .collect();
    // reach[j]: every operation j waits for, directly or not, and j itself.
    let mut reach: Vec<Vec<u64>> = Vec::with_capacity(n);
    let mut out = Vec::with_capacity(n);
    for (j, o) in ops.iter().enumerate() {
        let (all_j, writes_j) = &hulls[j];
        let mut conflicts: Vec<usize> = (0..j)
            .filter(|&i| {
                let (all_i, writes_i) = &hulls[i];
                let near = |a: &Range<u64>, b: &Range<u64>| a.start < b.end && b.start < a.end;
                (near(writes_j, all_i) || near(all_j, writes_i))
                    && (overlap(&o.writes, &ops[i].reads)
                        || overlap(&o.writes, &ops[i].writes)
                        || overlap(&o.reads, &ops[i].writes))
            })
            .chain(extra[j].iter().copied())
            .collect();
        conflicts.sort_unstable_by(|a, b| b.cmp(a));
        conflicts.dedup();
        let mut covered = vec![0u64; words];
        let mut kept = Vec::new();
        for i in conflicts {
            if covered[i / 64] >> (i % 64) & 1 == 0 {
                kept.push(i);
                for (c, r) in covered.iter_mut().zip(&reach[i]) {
                    *c |= r;
                }
            }
        }
        covered[j / 64] |= 1 << (j % 64);
        reach.push(covered);
        kept.sort_unstable();
        out.push(kept);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn acc(r: &[Range<u64>], w: &[Range<u64>]) -> Access {
        Access { reads: r.to_vec(), writes: w.to_vec() }
    }

    #[test]
    fn a_reader_of_many_independent_writers_waits_for_the_chains_ends() {
        for n in [1, MAX_WAITS, MAX_WAITS + 1, 256] {
            let at = |i: usize| i as u64 * 8..i as u64 * 8 + 8;
            let mut ops: Vec<Access> = (0..n).map(|i| Access { reads: vec![], writes: vec![at(i)] }).collect();
            ops.push(Access { reads: vec![0..n as u64 * 8], writes: vec![1 << 20..(1 << 20) + 8] });
            let after = predecessors(&ops, &chains(0..n).collect::<Vec<_>>()).unwrap();
            assert_eq!(after[n], (n.saturating_sub(MAX_WAITS)..n).collect::<Vec<_>>());
            assert!(after[..n].iter().enumerate().all(|(i, a)| *a == i.checked_sub(MAX_WAITS).into_iter().collect::<Vec<_>>()));
        }
    }

    #[test]
    fn orders_every_conflict_and_keeps_only_direct_edges() {
        let ops = [
            acc(&[], &[0..10]),       // 0 writes a
            acc(&[0..10], &[10..20]), // 1 reads a, writes b
            acc(&[0..10], &[20..30]), // 2 reads a, writes c (independent of 1)
            acc(&[10..30], &[0..10]), // 3 reads b, c; rewrites a: after 1 and 2 (0 implied)
            acc(&[40..50], &[50..60]), // 4 independent
            acc(&[5..6], &[]),        // 5 reads a after 3
        ];
        let p = predecessors(&ops, &[]).unwrap();
        assert_eq!(p, vec![vec![], vec![0], vec![0], vec![1, 2], vec![], vec![3]]);
    }

    #[test]
    fn write_after_read_and_control_edges() {
        let ops = [acc(&[0..4], &[8..12]), acc(&[], &[0..4]), acc(&[100..101], &[])];
        let p = predecessors(&ops, &[(0, 2)]).unwrap();
        assert_eq!(p, vec![vec![], vec![0], vec![0]]);
        assert!(predecessors(&ops, &[(2, 1)]).is_err());
    }

    #[test]
    fn empty_ranges_never_conflict() {
        let ops = [acc(&[], &[4..4]), acc(&[4..4], &[4..4])];
        assert_eq!(predecessors(&ops, &[]).unwrap(), vec![Vec::<usize>::new(), vec![]]);
    }
}
