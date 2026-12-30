//! Tests of the bounded critical-path reordering.

use super::super::Priority;
use super::*;

// Deliberately independent of the prefix/suffix scorer. Replay both queues
// from the beginning of the graph for every candidate.
fn span(work: &[Work<'_>], order: &[usize], prefill: bool) -> Times {
    let mut span = [0; 2];
    for model in 0..2 {
        let mut time = [0u64; 2];
        let mut end = vec![None; work.len()];
        for &i in order {
            assert!(end[i].is_none());
            let w = work[i];
            let q = w.matrix as usize;
            for &p in w.after {
                time[q] = time[q].max(end[p].expect("missing predecessor"));
            }
            time[q] = time[q].saturating_add(cost(w, prefill)[model]);
            end[i] = Some(time[q]);
        }
        assert!(end.iter().all(Option::is_some));
        span[model] = time[0].max(time[1]);
    }
    span
}

fn exhaustive(work: &[Work<'_>], mut seq: Vec<usize>, prefill: bool) -> Vec<usize> {
    let mut before = span(work, &seq, prefill);
    for _ in 0..3 {
        let mut changed = false;
        for j in 0..seq.len() {
            let i = seq[j];
            let mut best = before;
            let mut target = j;
            let mut hops = 0;
            for x in (0..j).rev() {
                if work[i].after.contains(&seq[x]) {
                    break;
                }
                if work[i].matrix != work[seq[x]].matrix {
                    continue;
                }
                seq[x..=j].rotate_right(1);
                let after = span(work, &seq, prefill);
                seq[x..=j].rotate_left(1);
                if after[0] <= before[0] && after[1] <= before[1] && after < best {
                    best = after;
                    target = x;
                }
                hops += 1;
                if hops == 2 {
                    break;
                }
            }
            if target != j {
                seq[target..=j].rotate_right(1);
                before = best;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    seq
}

// Rebuild the ready set and last-parent gains from scratch at each issue.
// This oracle uses no incremental release times, XOR bookkeeping or frontier limit.
fn reference_seed(work: &[Work<'_>], children: &[Vec<usize>], policy: Priority) -> Vec<usize> {
    let n = work.len();
    if work.windows(2).all(|w| w[0].matrix == w[1].matrix) {
        return (0..n).collect();
    }
    let ticket = matches!(policy, Priority::TicketLocalV2 { .. });
    let siblings = matches!(policy, Priority::SiblingsV2 { .. });
    let duration = |w: Work<'_>| {
        if siblings {
            w.size_cost()
        } else {
            w.duration()
        }
    };
    let mut depth = vec![0i64; n];
    let mut next = vec![0i64; n];
    let mut tail = vec![0u64; n];
    for i in (0..n).rev() {
        for &c in &children[i] {
            depth[i] = depth[i].max(1 + depth[c]);
            tail[i] = tail[i].max(tail[c]);
            next[i] = next[i].max(if work[c].matrix {
                work[c].bits
            } else {
                next[c] / 2
            });
        }
        if !siblings || work[i].matrix {
            tail[i] += duration(work[i]);
        }
    }
    let mut seq: Vec<usize> = Vec::new();
    let mut end = vec![None; n];
    let mut free = [0; 2];
    while seq.len() < n {
        let start = |i: usize| {
            work[i]
                .after
                .iter()
                .map(|&p| end[p].unwrap())
                .fold(free[work[i].matrix as usize], u64::max)
        };
        let i = (0..n)
            .filter(|&i| end[i].is_none() && work[i].after.iter().all(|&p| end[p].is_some()))
            .max_by_key(|&i| {
                let w = work[i];
                let same = seq.last().is_some_and(|&j| work[j].matrix == w.matrix);
                let kick: i64 = children[i]
                    .iter()
                    .filter(|&&c| {
                        work[c].matrix && work[c].after.iter().all(|&p| p == i || end[p].is_some())
                    })
                    .map(|&c| work[c].bits)
                    .sum();
                let score = 4 * depth[i]
                    + children[i].len() as i64
                    + 8 * i64::from(same)
                    + kick.min(64)
                    + next[i];
                let (preferred, value, tie) = if siblings {
                    (false, tail[i] as i64, -(duration(w) as i64))
                } else if ticket {
                    (false, score + 2 * w.bits, tail[i] as i64)
                } else {
                    let sibling = same && work[*seq.last().unwrap()].after == w.after;
                    (
                        sibling,
                        score,
                        8 * i64::from(w.matrix) + depth[i] + 2 * w.bits - i64::from(same),
                    )
                };
                (
                    siblings && same && work[*seq.last().unwrap()].after == w.after,
                    std::cmp::Reverse(start(i)),
                    preferred,
                    value,
                    tie,
                    std::cmp::Reverse(i),
                )
            })
            .unwrap();
        let finish = start(i) + duration(work[i]);
        free[work[i].matrix as usize] = finish;
        end[i] = Some(finish);
        seq.push(i);
    }
    seq
}

#[test]
fn incremental_cuts_match_full_replay_and_keep_every_edge() {
    let mut state = 57u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        state >> 32
    };
    let mut changed = 0;
    for case in 0..256 {
        let n = case % 37;
        let parents: Vec<Vec<_>> = (0..n)
            .map(|i| (0..i).filter(|_| next() % 7 == 0).collect())
            .collect();
        let work: Vec<_> = parents
            .iter()
            .map(|ps| Work::new((next() % 2 == 0).then(|| next()), ps))
            .collect();
        let mut children = vec![Vec::new(); n];
        for (i, ps) in parents.iter().enumerate() {
            for &p in ps {
                children[p].push(i);
            }
        }
        let mut left = parents.iter().map(Vec::len).collect::<Vec<_>>();
        let fed = feed(&work, &children, &mut left);
        assert_eq!(fed, Priority::FeedMatrix.order(&mut work.clone()).unwrap());
        for (rule, seed) in [
            (Priority::ChainPolish, (0..n).collect()),
            (Priority::FeedPolish, fed),
        ] {
            let result = rule.order(&mut work.clone()).unwrap();
            assert_eq!(result, exhaustive(&work, seed.clone(), true));
            changed += usize::from(result != seed);
            let mut decode = seed.clone();
            polish(&work, &children, &mut decode, false);
            assert_eq!(decode, exhaustive(&work, seed.clone(), false));
            for (issued, prefill) in [(&result, true), (&decode, false)] {
                let a = span(&work, &seed, prefill);
                let b = span(&work, issued, prefill);
                assert!(a[0] >= b[0] && a[1] >= b[1]);
            }
        }
        for prefill in [true, false] {
            for rule in [
                Priority::TicketLocalV2 { prefill },
                Priority::BurstV2 { prefill },
                Priority::SiblingsV2 { prefill },
            ] {
                let seed = reference_seed(&work, &children, rule);
                let actual = rule.order(&mut work.clone()).unwrap();
                assert_eq!(actual, exhaustive(&work, seed.clone(), prefill));
                span(&work, &actual, prefill);
            }
        }
        for rule in [Priority::GentleDecode, Priority::GentlePrefill] {
            let result = rule.order(&mut work.clone()).unwrap();
            span(&work, &result, rule == Priority::GentlePrefill);
        }
    }
    assert!(changed > 0);
}

#[test]
fn fitted_costs_round_ties_and_admit_extreme_sizes_without_overflow() {
    for (bytes, rounded) in [(256, 0), (768, 2), (1280, 2), (1792, 4)] {
        assert_eq!(cost(Work::new(Some(bytes), &[]), false)[0], 8192 + rounded);
    }
    assert_eq!(cost(Work::new(Some(1 << 20), &[]), true)[0], 10240);
    let work: Vec<_> = (0..2400)
        .map(|i| Work::new((i % 2 == 0).then_some(u64::MAX), &[]))
        .collect();
    for mode in [
        Priority::GentleDecode,
        Priority::TicketLocalV2 { prefill: false },
        Priority::BurstV2 { prefill: false },
        Priority::SiblingsV2 { prefill: false },
        Priority::GentlePrefill,
        Priority::ChainPolish,
        Priority::FeedPolish,
    ] {
        let order = mode.order(&mut work.clone()).unwrap();
        span(
            &work,
            &order,
            matches!(
                mode,
                Priority::GentlePrefill | Priority::ChainPolish | Priority::FeedPolish
            ),
        );
        assert!(mode.order(&mut [Work::new(None, &[usize::MAX])]).is_err());
        assert!(mode
            .order(&mut [Work::new(None, &[]), Work::new(None, &[0, 0])])
            .is_err());
    }
}
