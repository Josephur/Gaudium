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

// The Rust planner integration test counts scans. The native proof harness does not use TLS.
#[cfg(all(test, not(feature = "proved-bounds")))]
std::thread_local! {
    pub(crate) static PREDECESSOR_SCANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The device bytes one operation reads and writes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Access {
    pub reads: Vec<Range<u64>>,
    pub writes: Vec<Range<u64>>,
}

/// Whether a range of `a` and one of `b` share a byte.
#[inline]
pub(crate) fn overlap(a: &[Range<u64>], b: &[Range<u64>]) -> bool {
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
// TODO(proof #1217): every operation of the group reaches one of its last MAX_WAITS.
pub(crate) fn chains(group: Range<usize>) -> impl Iterator<Item = (usize, usize)> {
    (group.start + MAX_WAITS..group.end).map(|i| (i - MAX_WAITS, i))
}

/// Control edges that run the noncontiguous ascending operations `nodes` as [`MAX_WAITS`] parallel
/// chains, reusing [`chains`].
fn chain_nodes(nodes: &[usize]) -> impl Iterator<Item = (usize, usize)> + '_ {
    chains(0..nodes.len()).map(|(before, after)| (nodes[before], nodes[after]))
}

/// For each operation, its direct predecessors in ascending order. `control` adds edges
/// `(before, after)` the bytes do not show (both indices into `ops`, `before < after`).
// TODO(proof #1217): i reaches j through the result iff i < j and i conflicts with j
// (shares a byte one of them writes) or (i, j) is a control edge, or i reaches some k that reaches
// j; no listed predecessor is implied by another.
pub(crate) fn predecessors(ops: &[Access], control: &[(usize, usize)]) -> Result<Vec<Vec<usize>>, String> {
    #[cfg(all(test, not(feature = "proved-bounds")))]
    PREDECESSOR_SCANS.with(|scans| scans.set(scans.get() + 1));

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

/// Like [`predecessors`], then chains any node with more than [`MAX_WAITS`] direct predecessors
/// using [`chains`] until every node fits within packet capacity.
///
/// Returns the ordinary [`predecessors`] output unchanged with no extra allocations when every
/// node already satisfies `len <= MAX_WAITS`.
// TODO(proof #1217): preserves every byte-conflict and control edge of
// `predecessors(ops, control)` transitively, keeps every node's predecessor list ascending,
// `< node`, transitively reduced, and `<= MAX_WAITS`, and never returns an over-limit graph.
pub(crate) fn bounded_predecessors(
    ops: &[Access],
    control: &[(usize, usize)],
) -> Result<Vec<Vec<usize>>, String> {
    let preds = predecessors(ops, control)?;
    repair_predecessors(ops, control, preds)
}

/// Fit the wait limit starting from the checked `predecessors(ops, control)` lists.
pub(crate) fn repair_predecessors(
    ops: &[Access],
    control: &[(usize, usize)],
    mut preds: Vec<Vec<usize>>,
) -> Result<Vec<Vec<usize>>, String> {
    if preds.iter().all(|p| p.len() <= MAX_WAITS) {
        return Ok(preds);
    }
    let mut extra: Vec<(usize, usize)> = control.to_vec();
    extra.sort_unstable();
    extra.dedup();
    loop {
        let before = extra.len();
        for p in &preds {
            if p.len() > MAX_WAITS {
                extra.extend(chain_nodes(p));
            }
        }
        extra.sort_unstable();
        extra.dedup();
        if extra.len() <= before {
            return Err(format!(
                "unable to reduce direct predecessors within MAX_WAITS ({MAX_WAITS})"
            ));
        }
        preds = predecessors(ops, &extra)?;
        if preds.iter().all(|p| p.len() <= MAX_WAITS) {
            return Ok(preds);
        }
    }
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

    /// Computes full reachability of a DAG given direct predecessor lists.
    fn reachability(preds: &[Vec<usize>]) -> Vec<Vec<bool>> {
        let n = preds.len();
        let mut reach = vec![vec![false; n]; n];
        for j in 0..n {
            for &p in &preds[j] {
                reach[j][p] = true;
                for i in 0..p {
                    if reach[p][i] {
                        reach[j][i] = true;
                    }
                }
            }
        }
        reach
    }

    /// Independently checks that `got` is a valid, transitively-reduced, MAX_WAITS-bounded
    /// supergraph of every RAW/WAW/WAR byte conflict and explicit control edge in `(ops, control)`.
    fn assert_valid_bounded_dag(ops: &[Access], control: &[(usize, usize)], got: &[Vec<usize>]) {
        let n = ops.len();
        assert_eq!(got.len(), n);
        for (j, list) in got.iter().enumerate() {
            assert!(
                list.len() <= MAX_WAITS,
                "node {j} exceeds MAX_WAITS: len={} > {MAX_WAITS}",
                list.len()
            );
            assert!(
                list.iter().all(|&p| p < j),
                "node {j} has non-preceding wait: {list:?}"
            );
            assert!(
                list.windows(2).all(|w| w[0] < w[1]),
                "node {j} waits not strictly ascending: {list:?}"
            );
        }
        // Recomputing transitive reduction from `got` alone must leave every list unchanged.
        let mut flat = Vec::new();
        for (j, list) in got.iter().enumerate() {
            for &p in list {
                flat.push((p, j));
            }
        }
        let empty = vec![Access::default(); n];
        let reduced = predecessors(&empty, &flat).unwrap();
        assert_eq!(reduced, got, "bounded_predecessors output is not transitively reduced");

        // Every original byte conflict and control edge must be reachable in `got`.
        let reach = reachability(got);
        for j in 0..n {
            for i in 0..j {
                let conflict = overlap(&ops[i].writes, &ops[j].reads)
                    || overlap(&ops[i].writes, &ops[j].writes)
                    || overlap(&ops[i].reads, &ops[j].writes);
                if conflict {
                    assert!(reach[j][i], "lost byte-conflict edge {i} -> {j}");
                }
            }
        }
        for &(a, b) in control {
            assert!(reach[b][a], "lost control edge {a} -> {b}");
        }
        // Determinism check.
        assert_eq!(bounded_predecessors(ops, control).unwrap(), got);
    }

    #[test]
    fn bounded_predecessors_preserves_in_budget_and_exact_limit_schedules() {
        for n in [0usize, 1, 16, MAX_WAITS] {
            let at = |i: usize| i as u64 * 8..i as u64 * 8 + 8;
            let mut ops: Vec<Access> = (0..n).map(|i| acc(&[], &[at(i)])).collect();
            ops.push(acc(&[0..n as u64 * 8], &[1 << 20..(1 << 20) + 8]));
            let plain = predecessors(&ops, &[]).unwrap();
            let bounded = bounded_predecessors(&ops, &[]).unwrap();
            assert_eq!(bounded, plain, "exact/in-budget n={n} must not change schedule");
            assert_eq!(bounded[n].len(), n);
            assert_valid_bounded_dag(&ops, &[], &bounded);
        }
        // Control edges up to exact MAX_WAITS also stay unchanged.
        let ops = vec![Access::default(); MAX_WAITS + 1];
        let control: Vec<(usize, usize)> = (0..MAX_WAITS).map(|i| (i, MAX_WAITS)).collect();
        let plain = predecessors(&ops, &control).unwrap();
        let bounded = bounded_predecessors(&ops, &control).unwrap();
        assert_eq!(bounded, plain);
        assert_valid_bounded_dag(&ops, &control, &bounded);
    }

    #[test]
    fn bounded_predecessors_repairs_contiguous_and_noncontiguous_fan_ins() {
        for n in [MAX_WAITS + 1, 128, 200, 256] {
            let at = |i: usize| i as u64 * 8..i as u64 * 8 + 8;
            let mut ops: Vec<Access> = (0..n).map(|i| acc(&[], &[at(i)])).collect();
            ops.push(acc(&[0..n as u64 * 8], &[1 << 20..(1 << 20) + 8]));
            let got = bounded_predecessors(&ops, &[]).unwrap();
            let want = predecessors(&ops, &chains(0..n).collect::<Vec<_>>()).unwrap();
            assert_eq!(got, want, "contiguous fan-in n={n} should match chains(0..n)");
            assert_eq!(got[n], (n - MAX_WAITS..n).collect::<Vec<_>>());
            assert_valid_bounded_dag(&ops, &[], &got);
        }

        // Noncontiguous predecessors: unrelated odd ops interleaved with 70 even writers.
        let writers = MAX_WAITS + 6;
        let mut ops = Vec::with_capacity(writers * 2 + 1);
        for i in 0..writers {
            let base = i as u64 * 8;
            ops.push(acc(&[], &[base..base + 8]));
            let side = (1u64 << 24) + i as u64 * 8;
            ops.push(acc(&[], &[side..side + 8]));
        }
        ops.push(acc(&[0..writers as u64 * 8], &[1 << 20..(1 << 20) + 8]));
        let got = bounded_predecessors(&ops, &[]).unwrap();
        assert_valid_bounded_dag(&ops, &[], &got);
        // Unrelated odd ops must stay completely unchained.
        for i in 0..writers {
            assert!(got[2 * i + 1].is_empty(), "unrelated op {} should remain free", 2 * i + 1);
        }
        // Only the 6 excess even writers are chained via chain_nodes.
        for k in 0..6 {
            assert_eq!(got[2 * (MAX_WAITS + k)], vec![2 * k]);
        }
        let join = writers * 2;
        assert_eq!(got[join], (6..writers).map(|i| 2 * i).collect::<Vec<_>>());
    }

    #[test]
    fn bounded_predecessors_handles_control_edges_duplicates_and_rejections() {
        // Control edges pushing a node past MAX_WAITS, with duplicate control entries.
        let ops = vec![Access::default(); MAX_WAITS + 5];
        let mut control: Vec<(usize, usize)> = (0..MAX_WAITS + 4)
            .map(|i| (i, MAX_WAITS + 4))
            .collect();
        control.push((0, MAX_WAITS + 4));
        control.push((1, MAX_WAITS + 4));
        control.push((0, 1));
        control.push((0, 1));
        let got = bounded_predecessors(&ops, &control).unwrap();
        assert_valid_bounded_dag(&ops, &control, &got);

        // Invalid control edges must be rejected with the exact same error as `predecessors`,
        // including when the graph also has > MAX_WAITS byte conflicts.
        let n = MAX_WAITS + 2;
        let mut wide: Vec<Access> = (0..n).map(|i| acc(&[], &[i as u64 * 8..i as u64 * 8 + 8])).collect();
        wide.push(acc(&[0..n as u64 * 8], &[1 << 20..(1 << 20) + 8]));
        for bad in [
            vec![(2, 1)],
            vec![(5, 5)],
            vec![(0, n + 1)],
            vec![(0, 1), (9, 7), (0, n + 2)],
        ] {
            let plain_err = predecessors(&wide, &bad).unwrap_err();
            let bound_err = bounded_predecessors(&wide, &bad).unwrap_err();
            assert_eq!(bound_err, plain_err, "error mismatch for bad control {bad:?}");
        }
    }

    #[test]
    fn bounded_predecessors_repairs_adversarial_interlocking_joins_and_cascades() {
        // 1) Two-stage cascade: node 128 has 64 waits (0..64), node 129 has 65 waits (64..128 + 128).
        // A single-pass repair adds (64, 128), pushing node 128 to 65 waits!
        {
            let mut ops = Vec::with_capacity(130);
            for i in 0..128usize {
                ops.push(acc(&[], &[i as u64 * 8..i as u64 * 8 + 8]));
            }
            ops.push(acc(&[0..64 * 8], &[1 << 20..(1 << 20) + 8])); // 128
            ops.push(acc(&[64 * 8..128 * 8, 1 << 20..(1 << 20) + 8], &[1 << 21..(1 << 21) + 8])); // 129
            let raw = predecessors(&ops, &[]).unwrap();
            assert_eq!(raw[128].len(), MAX_WAITS);
            assert_eq!(raw[129].len(), MAX_WAITS + 1);
            let got = bounded_predecessors(&ops, &[]).unwrap();
            assert_valid_bounded_dag(&ops, &[], &got);
        }

        // 2) Four-stage deep cascade requiring 4 iterative repair passes.
        {
            let mut ops = Vec::new();
            // Four disjoint writer pools: G0 (64), G1 (63), G2 (63), G3 (64) = 254 writers.
            for i in 0..254usize {
                ops.push(acc(&[], &[i as u64 * 8..i as u64 * 8 + 8]));
            }
            let v0_out = (1u64 << 20)..(1u64 << 20) + 8;
            let v1_out = (1u64 << 20) + 8..(1u64 << 20) + 16;
            let v2_out = (1u64 << 20) + 16..(1u64 << 20) + 24;
            let v3_out = (1u64 << 20) + 24..(1u64 << 20) + 32;
            ops.push(acc(&[0..64 * 8], &[v0_out.clone()])); // 254: len 64
            ops.push(acc(&[64 * 8..127 * 8, v0_out], &[v1_out.clone()])); // 255: len 64
            ops.push(acc(&[127 * 8..190 * 8, v1_out], &[v2_out.clone()])); // 256: len 64
            ops.push(acc(&[190 * 8..254 * 8, v2_out], &[v3_out])); // 257: len 65
            let raw = predecessors(&ops, &[]).unwrap();
            assert_eq!((raw[254].len(), raw[255].len(), raw[256].len(), raw[257].len()), (64, 64, 64, 65));
            let got = bounded_predecessors(&ops, &[]).unwrap();
            assert_valid_bounded_dag(&ops, &[], &got);
        }

        // 3) 65 interlocking joins all piling newly added edges onto one shared target node (both
        // when the target starts with 0 predecessors and when it already has 64 predecessors).
        for prefill_target in [false, true] {
            let mut ops = Vec::new();
            let base = if prefill_target { MAX_WAITS } else { 0 };
            for i in 0..base {
                ops.push(acc(&[], &[(1u64 << 22) + i as u64 * 8..(1u64 << 22) + i as u64 * 8 + 8]));
            }
            for i in 0..128usize {
                ops.push(acc(&[], &[i as u64 * 8..i as u64 * 8 + 8]));
            }
            let target_out = (1u64 << 20)..(1u64 << 20) + 8;
            let target_reads = if prefill_target {
                vec![(1u64 << 22)..(1u64 << 22) + MAX_WAITS as u64 * 8]
            } else {
                vec![]
            };
            let target_idx = ops.len();
            ops.push(acc(&target_reads, &[target_out.clone()]));
            for t in 0..65usize {
                let out = (1u64 << 21) + t as u64 * 8..(1u64 << 21) + t as u64 * 8 + 8;
                ops.push(acc(&[t as u64 * 8..(t + 64) as u64 * 8, target_out.clone()], &[out]));
            }
            let raw = predecessors(&ops, &[]).unwrap();
            assert_eq!(raw[target_idx].len(), base);
            assert!(raw[target_idx + 1..].iter().all(|p| p.len() == MAX_WAITS + 1));
            let got = bounded_predecessors(&ops, &[]).unwrap();
            assert_valid_bounded_dag(&ops, &[], &got);
        }

        // 4) Overlapping strided/shifted joins plus explicit control edges over 200 writers.
        {
            let writers = 200usize;
            let mut ops: Vec<Access> = (0..writers)
                .map(|i| acc(&[], &[i as u64 * 8..i as u64 * 8 + 8]))
                .collect();
            let mut control = Vec::new();
            // Join reading all 200 writers
            ops.push(acc(&[0..writers as u64 * 8], &[1 << 20..(1 << 20) + 8]));
            // Join reading even writers via explicit control edges
            let even_join = ops.len();
            ops.push(Access::default());
            for i in (0..writers).step_by(2) {
                control.push((i, even_join));
            }
            // Join reading every 3rd writer via explicit control edges
            let stride3_join = ops.len();
            ops.push(Access::default());
            for i in (0..writers).step_by(3) {
                control.push((i, stride3_join));
            }
            let got = bounded_predecessors(&ops, &control).unwrap();
            assert_valid_bounded_dag(&ops, &control, &got);
        }
    }
}
