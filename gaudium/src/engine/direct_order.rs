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

#[inline]
fn overlap(a: &[Range<u64>], b: &[Range<u64>]) -> bool {
    for x in a {
        if x.start >= x.end {
            continue;
        }
        for y in b {
            if y.start < y.end && x.start < y.end && y.start < x.end {
                return true;
            }
        }
    }
    false
}

/// Computes `(all_hull, write_hull)` for `o` without allocating a temporary `Vec`.
#[inline]
fn hulls_of(o: &Access) -> (Range<u64>, Range<u64>) {
    let mut r_lo = u64::MAX;
    let mut r_hi = 0u64;
    for x in &o.reads {
        if x.start < x.end {
            r_lo = r_lo.min(x.start);
            r_hi = r_hi.max(x.end);
        }
    }
    let mut w_lo = u64::MAX;
    let mut w_hi = 0u64;
    for x in &o.writes {
        if x.start < x.end {
            w_lo = w_lo.min(x.start);
            w_hi = w_hi.max(x.end);
        }
    }
    let writes = if w_lo < w_hi { w_lo..w_hi } else { 0..0 };
    let a_lo = r_lo.min(w_lo);
    let a_hi = r_hi.max(w_hi);
    let all = if a_lo < a_hi { a_lo..a_hi } else { 0..0 };
    (all, writes)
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
    let hulls: Vec<(Range<u64>, Range<u64>)> = ops.iter().map(hulls_of).collect();
    // Flat reachability bitset: row `j` lives at `reach[j * words .. (j + 1) * words]`.
    // Eliminates `n` separate heap allocations and lets the reverse scan skip every
    // transitively-covered node `i` with a single bit test BEFORE checking byte-range overlap.
    let mut reach = vec![0u64; n * words];
    let mut out = Vec::with_capacity(n);
    for j in 0..n {
        let o = &ops[j];
        let (all_j, writes_j) = &hulls[j];
        let extra_j = &mut extra[j];
        if extra_j.len() > 1 {
            extra_j.sort_unstable_by(|a, b| b.cmp(a));
            extra_j.dedup();
        }
        let mut ek = 0usize;
        let (prev_reach, cur_tail) = reach.split_at_mut(j * words);
        let covered = &mut cur_tail[..words];
        let mut kept = Vec::new();
        for i in (0..j).rev() {
            let is_extra = if ek < extra_j.len() && extra_j[ek] == i {
                ek += 1;
                true
            } else {
                false
            };
            // Transitively implied by an already-kept newer predecessor -> skip overlap checks!
            if (covered[i / 64] >> (i % 64)) & 1 != 0 {
                continue;
            }
            if !is_extra {
                let (all_i, writes_i) = &hulls[i];
                let near_wa = writes_j.start < all_i.end && all_i.start < writes_j.end;
                let near_aw = all_j.start < writes_i.end && writes_i.start < all_j.end;
                if (!near_wa && !near_aw)
                    || (!overlap(&o.writes, &ops[i].reads)
                        && !overlap(&o.writes, &ops[i].writes)
                        && !overlap(&o.reads, &ops[i].writes))
                {
                    continue;
                }
            }
            kept.push(i);
            // `reach[i]` only has bits set in `0..=i`, so words above `i / 64` are guaranteed zero.
            let active_words = i / 64 + 1;
            let row_i = &prev_reach[i * words..i * words + active_words];
            for (c, &r) in covered[..active_words].iter_mut().zip(row_i) {
                *c |= r;
            }
        }
        covered[j / 64] |= 1u64 << (j % 64);
        kept.reverse();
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

    /// Naive O(N^2) reference matching the original transitive-reduction specification bit-for-bit.
    fn predecessors_reference(ops: &[Access], after: &[(usize, usize)]) -> Result<Vec<Vec<usize>>, String> {
        let n = ops.len();
        let mut extra = vec![Vec::new(); n];
        for &(a, b) in after {
            if a >= b || b >= n {
                return Err(format!("invalid ordering edge {a} -> {b} for {n} ops"));
            }
            extra[b].push(a);
        }
        let words = n.div_ceil(64);
        let mut reach = vec![vec![0u64; words]; n];
        let mut out = Vec::with_capacity(n);
        for (j, op) in ops.iter().enumerate() {
            let mut direct: Vec<usize> = (0..j)
                .filter(|&i| {
                    overlap(&ops[i].writes, &op.reads)
                        || overlap(&ops[i].writes, &op.writes)
                        || overlap(&ops[i].reads, &op.writes)
                        || extra[j].contains(&i)
                })
                .collect();
            direct.sort_unstable();
            direct.dedup();

            let mut covered = vec![0u64; words];
            let mut kept = Vec::new();
            for &i in direct.iter().rev() {
                if (covered[i / 64] >> (i % 64)) & 1 != 0 {
                    continue;
                }
                kept.push(i);
                covered[i / 64] |= 1u64 << (i % 64);
                for (c, &r) in covered.iter_mut().zip(&reach[i]) {
                    *c |= r;
                }
            }
            kept.reverse();
            reach[j] = covered;
            out.push(kept);
        }
        Ok(out)
    }

    #[test]
    fn optimized_predecessors_matches_reference_across_random_and_wide_dags() {
        let mut seed = 0x5EED_C0DE_1234_5678u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed >> 16
        };
        for case in 0..250usize {
            let n = if case < 200 {
                1 + (next() as usize % 80)
            } else {
                65 + (next() as usize % 180)
            };
            let n_bufs = 4 + (next() as usize % 16);
            let mut ops = Vec::with_capacity(n);
            for _ in 0..n {
                let nr = next() as usize % 5;
                let nw = next() as usize % 4;
                let mut reads = Vec::with_capacity(nr);
                let mut writes = Vec::with_capacity(nw);
                for _ in 0..nr {
                    let base = (next() as usize % n_bufs) as u64 * 1024 + (next() % 128);
                    let len = if next() % 11 == 0 { 0 } else { 1 + (next() % 256) };
                    reads.push(base..base + len);
                }
                for _ in 0..nw {
                    let base = (next() as usize % n_bufs) as u64 * 1024 + (next() % 128);
                    let len = if next() % 11 == 0 { 0 } else { 1 + (next() % 256) };
                    writes.push(base..base + len);
                }
                ops.push(Access { reads, writes });
            }
            let n_edges = next() as usize % (n + 1);
            let mut edges = Vec::with_capacity(n_edges);
            for _ in 0..n_edges {
                if n >= 2 {
                    let a = next() as usize % (n - 1);
                    let b = a + 1 + (next() as usize % (n - 1 - a));
                    edges.push((a, b));
                }
            }
            let got = predecessors(&ops, &edges).unwrap();
            let want = predecessors_reference(&ops, &edges).unwrap();
            assert_eq!(got, want, "mismatch on random DAG case {case} (n={n})");
        }
    }
}
