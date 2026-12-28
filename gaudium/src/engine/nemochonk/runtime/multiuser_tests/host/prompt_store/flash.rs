//! Mixed Flash conversations through four independent workers and the real
//! scheduler. Every turn starts with empty device lanes.
use super::*;

fn baseline(setup: Setup, users: &[User]) -> Outcome {
    run(
        Setup {
            drafts: false,
            packed: false,
            batched: false,
            ..setup
        },
        users,
    )
}

// TODO(rusty-bends-overhaul): every completed lane agrees with its K=0 stream and all ranks finish with identical lane digests.
fn parity(reference: &Outcome, out: &Outcome) {
    let lanes = reference.replies.len();
    assert_eq!(out.replies.len(), lanes);
    for (id, ((want, cold), (got, warm))) in reference.replies.iter().zip(&out.replies).enumerate()
    {
        assert_eq!(cold.as_ref().unwrap().0, 0);
        assert!(warm.as_ref().unwrap().0 > 0);
        assert_eq!(got, want, "user {id} of {lanes}");
    }
    for result in [reference, out] {
        let ranks = result.seen.at_close.lock().unwrap();
        assert_eq!(ranks.len(), 4);
        assert_eq!(ranks[0].len(), lanes);
        assert!(ranks.iter().all(|r| r == &ranks[0]));
    }
}

fn restored(out: &Outcome, rows: &[u64]) {
    assert_eq!(out.reused, rows);
    let copies = out.seen.copies.lock().unwrap();
    assert_eq!(copies.len(), 4 * rows.len());
    let mut want = rows.to_vec();
    want.sort_unstable();
    for rank in 0..4 {
        let mut have: Vec<_> = copies
            .iter()
            .filter(|c| c.0 == rank)
            .map(|&(_, pos, valid)| {
                assert_eq!(valid, pos - 1);
                pos
            })
            .collect();
        have.sort_unstable();
        assert_eq!(have, want);
    }
}

#[test]
fn flash_cold_coalescing_and_mixed_prefetch_match_four_rank_k0() {
    // One large request crosses the prefetch threshold. The other lanes
    // resume two shorter anchors from the same shared cold burst.
    let large = 132_096;
    for lanes in [2, 4, 8, 16] {
        for sampled in [false, true] {
            let setup = prefix_setup(lanes, sampled);
            let cache = Arc::new(SharedCache::new(32 << 20, 0, false, false));
            let mut users: Vec<_> = (0..lanes).map(|id| question(id, 8192)).collect();
            let cold = run_cached(setup, &users, true, Some(&cache), None, true);
            parity(&baseline(setup, &users), &cold);
            assert_eq!(cold.persistence.coalesced_waiters, lanes as u64 - 1);
            assert_eq!(cold.reused[0], 0);
            assert_eq!(cold.reused[1..], vec![8192; lanes - 1]);
            assert_eq!(cold.stats.total_tiles, (8 + lanes) as u64);
            users[0] = question(0, large);
            users[0].prompt[0] = 19;
            run_cached(setup, &users[..1], true, Some(&cache), None, true);
            for (i, u) in users.iter_mut().enumerate().skip(1) {
                *u = question(i + 1, if i % 2 == 0 { 4096 } else { 8192 });
            }
            let before = cache.snapshot_stats();
            let warm = run_cached(setup, &users, true, Some(&cache), None, false);
            parity(&baseline(setup, &users), &warm);
            let expected: Vec<_> = users.iter().map(|u| (u.prompt.len() - 3) as u64).collect();
            restored(&warm, &expected);
            assert_eq!(warm.persistence.hits_ram, lanes as u64);
            let after = cache.snapshot_stats();
            assert_eq!(after.hits - before.hits, lanes as u64);
            assert_eq!(after.prefetched_hits - before.prefetched_hits, 1);
        }
    }
}

#[test]
fn flash_mixed_disk_turns_cancel_retry_and_reload_match_four_rank_k0() {
    for lanes in [2, 4, 8, 16] {
        for sampled in [false, true] {
            let files = Directory::new(&format!("flash-turns-{lanes}-{sampled}"), SaveAt::Last);
            let setup = prefix_setup(lanes, sampled);
            let mut users: Vec<_> = (0..lanes).map(|id| question(id, 8192)).collect();
            let mut previous = run_cached(setup, &users, true, None, Some(&files.0), false);
            parity(&baseline(setup, &users), &previous);
            assert_eq!(previous.persistence.files.saved, 1);
            let mut base = 8192;
            for (index, next) in [16384, 32768].into_iter().enumerate() {
                // Only lane zero extends. Other users continue from older
                // anchors and must remain exact even when its save is cancelled.
                users[0].prompt.extend(&previous.replies[0].0);
                users[0].prompt.resize(next, 7);
                users[0].prompt.extend([22, 23, 24]);
                if index > 0 && lanes > 2 {
                    users[1].prompt = users[0].prompt[..base].to_vec();
                    users[1].prompt.extend([32, 33, 34]);
                }
                let mut expected = vec![8192; lanes];
                expected[0] = base as u64;
                if index > 0 && lanes > 2 {
                    expected[1] = base as u64;
                }
                let reference = baseline(setup, &users);
                if index == 0 {
                    let cancelled = run_with_capture_cancel(
                        setup,
                        &users,
                        true,
                        None,
                        Some(&files.0),
                        false,
                        Some(2),
                    );
                    parity(&reference, &cancelled);
                    restored(&cancelled, &expected);
                    assert_eq!(
                        cancelled.seen.downloads.lock().unwrap().last().unwrap().0,
                        2
                    );
                    let s = cancelled.persistence;
                    assert_eq!((s.rollbacks, s.files.saved, s.queue_depth), (1, 0, 0));
                    assert_eq!(fs::read_dir(&files.0.dir).unwrap().count(), 1);
                }
                let out = run_cached(setup, &users, true, None, Some(&files.0), false);
                parity(&reference, &out);
                restored(&out, &expected);
                let s = out.persistence;
                assert_eq!(
                    (s.hits_disk, s.catalog_entries),
                    (lanes as u64, index as u64 + 1)
                );
                assert_eq!((s.files.saved, s.dropped_writes, s.queue_depth), (1, 0, 0));
                assert_eq!(
                    (s.parent_read_bytes, s.parent_read_passes),
                    (88 + 32 * base as u64, 1)
                );
                assert_eq!(
                    (s.capture_reused_base_rows, s.capture_delta_rows),
                    (base as u64, (next - base) as u64)
                );
                let frames = out.seen.downloads.lock().unwrap();
                assert_eq!(frames.len(), 4);
                for (rank, &frame) in frames.iter().enumerate() {
                    assert_eq!(frame, (rank, base as u64, (next - base) * 8));
                }
                drop(frames);
                previous = out;
                base = next;
            }
            let warm = run_cached(setup, &users, true, None, Some(&files.reader()), false);
            parity(&baseline(setup, &users), &warm);
            assert_eq!(warm.persistence.catalog_entries, 3);
            assert_eq!(warm.reused[0], 32768);
            assert!(warm.seen.downloads.lock().unwrap().is_empty());
        }
    }
}
