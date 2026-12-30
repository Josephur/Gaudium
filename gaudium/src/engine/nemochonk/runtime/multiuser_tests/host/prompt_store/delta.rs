//! Turns saved as a difference to the turn before: exact rows, damaged parents and restarts.

use super::*;
use crate::engine::nemochonk::runtime::scheduler::host::PersistenceStats;

// Restart all workers every turn. The fake image contains eight bytes per
// row per rank, so the wire byte count is an independent check of telemetry.
fn turn(
    ranks: usize,
    n: usize,
    cache: Option<&Arc<SharedCache>>,
    disk: Option<&Config>,
    cancel_capture: bool,
) -> (PersistenceStats, Arc<Seen>, GenReport) {
    let (mut cluster, seen) = cards::cards(prefix_setup(1, false), ranks);
    let mut prefix = PrefixTracker::new(1, 1024);
    let host = Host::new(
        cache.cloned(),
        disk,
        "weights",
        StageFormats::BF16,
        &cluster,
    );
    let stats = disk.map(|_| host.test_io().0);
    prefix.host = Some(host);
    let flag = Arc::new(AtomicBool::new(false));
    if cancel_capture {
        *seen.prefix_fault.lock().unwrap() = Some(cards::PrefixFault {
            rank: ranks - 1,
            upload: false,
            cancel: Some(flag.clone()),
            short_frame: false,
        });
    }
    let mut job = snapshot_job(flag);
    job.prompt = (0..=n).map(|i| (i % 53 + 2) as i32).collect();
    let want = reply_alone(&job.prompt, 8);
    let (tx, rx) = std::sync::mpsc::channel();
    job.out = Box::new(move |ev| {
        if let LaneOut::Done(done) = ev {
            tx.send(done.report.unwrap()).unwrap();
        }
    });
    let cfg = SchedulerConfig::for_cluster(1, MAX_CTX, 1024, ranks)
        .with_builtin_mtp(3, 0)
        .with_adaptive_depth(false);
    serve_single_with_prefix(&mut cluster, &mut NullDrafter, cfg, job, &mut prefix).unwrap();
    let immediate = prefix.host.as_ref().unwrap().persistence_stats();
    drop(prefix);
    cluster.close_all().unwrap();
    let report = rx.recv().unwrap();
    assert_eq!(report.generated_tokens, want);
    let snapshot = stats.map_or(immediate, |s| *s.lock().unwrap());
    assert_eq!(
        snapshot.prewarm_compiled_entries,
        (ranks * (ranks + 1) / 2) as u64
    );
    (snapshot, seen, report)
}

#[test]
fn incremental_turns_reuse_exact_rows_in_ram_and_streamed_files() {
    for ranks in [1, 4] {
        for stream in [false, true] {
            let files = Directory::new(&format!("delta-{ranks}-{stream}"), SaveAt::Last);
            let cache = ram();
            let ram = (!stream).then_some(&cache);
            let disk = stream.then_some(&files.0);
            let mut base = 0;
            for (i, rows) in [16_384, 32_768, 65_536, 131_072, 134_144]
                .into_iter()
                .enumerate()
            {
                let (s, seen, report) = turn(ranks, rows, ram, disk, false);
                assert_eq!(report.reused_tokens, base);
                assert_eq!(s.capture_total_rows, rows as u64);
                assert_eq!(s.capture_reused_base_rows, base);
                assert_eq!(s.capture_delta_rows, rows as u64 - base);
                let expected_read = if stream && base != 0 {
                    (56 + (base + 1) * 8 * ranks as u64, 1)
                } else {
                    (0, 0)
                };
                assert_eq!((s.parent_read_bytes, s.parent_read_passes), expected_read);
                let wire = seen.downloads.lock().unwrap();
                assert_eq!(wire.len(), ranks);
                let bytes = (rows - base as usize) * 8;
                for (rank, &triple) in wire.iter().enumerate() {
                    assert_eq!(triple, (rank, base, bytes));
                }
                assert!(s.capture_d2h_ms > 0.0);
                assert_eq!(
                    s.capture_d2h_gbps,
                    (bytes * ranks) as f64 / (s.capture_d2h_ms * 1e6)
                );
                if base > 0 {
                    assert!(s.restore_h2d_ms > 0.0);
                    assert_eq!(
                        s.restore_h2d_gbps,
                        (base * 8 * ranks as u64) as f64 / (s.restore_h2d_ms * 1e6)
                    );
                }
                if stream {
                    assert_eq!(
                        (s.files.saved, s.catalog_entries, s.dropped_writes),
                        (1, i as u64, 0)
                    );
                }
                base = rows as u64;
            }
            let (_, seen, report) = turn(ranks, base as usize, ram, disk, false);
            assert_eq!(report.reused_tokens, base);
            assert!(seen.downloads.lock().unwrap().is_empty());
        }
    }
}

#[test]
fn damaged_or_evicted_parent_causes_whole_capture_and_cancel_never_publishes() {
    for ranks in [1, 4] {
        for stream in [false, true] {
            let files = Directory::new(&format!("abort-delta-{ranks}-{stream}"), SaveAt::Last);
            let cache = ram();
            let memory = (!stream).then_some(&cache);
            let disk = stream.then_some(&files.0);
            turn(ranks, 16_384, memory, disk, false);
            let (_, seen, _) = turn(ranks, 32_768, memory, disk, true);
            assert_eq!(seen.downloads.lock().unwrap().last().unwrap().1, 16_384);
            if stream {
                assert_eq!(files.files().len(), 1);
                let path = &files.files()[0];
                let mut bytes = fs::read(path).unwrap();
                *bytes.last_mut().unwrap() ^= 1;
                fs::write(path, bytes).unwrap();
            } else {
                assert_eq!(cache.stats().entries, 1);
            }
            let empty = ram();
            let (s, seen, rep) = turn(ranks, 32_768, (!stream).then_some(&empty), disk, false);
            assert_eq!(
                (
                    rep.reused_tokens,
                    s.capture_reused_base_rows,
                    s.capture_delta_rows
                ),
                (0, 0, 32_768)
            );
            assert!(seen.downloads.lock().unwrap().iter().all(|d| d.1 == 0));
        }
    }
}

#[test]
fn restart_catalog_preserves_seeded_and_greedy_answers_and_ignores_orphans() {
    let files = Directory::new("delta-warm", SaveAt::Last);
    let users = [question(0, 16_384)];
    run_cached(
        prefix_setup(1, false),
        &users,
        false,
        None,
        Some(&files.0),
        false,
    );
    let original = files.files()[0].clone();
    let temp = files.0.dir.join(".saving-123-16384");
    fs::write(&temp, b"partial").unwrap();
    let old = std::time::SystemTime::now() - Duration::from_secs(3 * 86400);
    fs::File::open(&temp).unwrap().set_modified(old).unwrap();
    let unrelated = files.0.dir.join(".saving-another-format");
    fs::write(&unrelated, b"other").unwrap();
    fs::File::open(&unrelated)
        .unwrap()
        .set_modified(old)
        .unwrap();
    crate::prompt_store::Store::check_dir(&files.reader()).unwrap();
    assert!(!temp.exists() && original.exists() && unrelated.exists());
    for sampled in [false, true] {
        let setup = prefix_setup(1, sampled);
        let cold = run(
            Setup {
                drafts: false,
                batched: false,
                packed: false,
                ..setup
            },
            &users,
        );
        let warm = run_cached(setup, &users, false, None, Some(&files.reader()), false);
        assert_eq!(warm.reused, [16_384]);
        assert_eq!(cold.replies[0].0, warm.replies[0].0);
    }
    let (mut cluster, _) = four_cards(prefix_setup(1, false));
    for (id, expected) in [("other", 0), ("weights", 1)] {
        let host = Host::new(
            None,
            Some(&files.reader()),
            id,
            StageFormats::BF16,
            &cluster,
        );
        assert_eq!(host.persistence_stats().catalog_entries, expected);
    }
    cluster.close_all().unwrap();
}

#[test]
fn destination_allocation_that_evicts_the_parent_forces_a_complete_download() {
    for ranks in [1, 4] {
        let cache = Arc::new(SharedCache::new(4 << 20, 0, false, false));
        turn(ranks, 16384, Some(&cache), None, false);
        let (s, seen, report) = turn(ranks, 32768, Some(&cache), None, false);
        assert_eq!(report.reused_tokens, 16384);
        assert_eq!(cache.stats().evictions, 1);
        assert_eq!(
            (s.capture_delta_rows, s.capture_reused_base_rows),
            (32768, 0)
        );
        assert!(seen
            .downloads
            .lock()
            .unwrap()
            .iter()
            .all(|&(_, base, bytes)| base == 0 && bytes == 32768 * 8));
    }
}

#[test]
fn disk_damage_after_restore_restarts_all_four_ranks_without_publishing_partial_files() {
    for fault in ["first", "last", "truncated"] {
        damaged_parent(fault);
    }
}

fn damaged_parent(fault: &'static str) {
    let files = Directory::new("delta-late-damage", SaveAt::Last);
    turn(4, 16384, None, Some(&files.0), false);
    let path = files.files().pop().unwrap();
    let (mut cluster, seen) = four_cards(prefix_setup(1, false));
    let mut prefix = PrefixTracker::new(1, 1024);
    let host = Host::new(
        None,
        Some(&files.0),
        "weights",
        StageFormats::BF16,
        &cluster,
    );
    let (counts, _) = host.test_io();
    prefix.host = Some(host);
    if fault == "truncated" {
        *seen.truncate_parent.lock().unwrap() = Some(path.clone());
    }
    let mut job = snapshot_job(Arc::new(AtomicBool::new(false)));
    job.prompt = (0..=32768).map(|i| (i % 53 + 2) as i32).collect();
    job.out = Box::new(move |ev| {
        if let LaneOut::PromptCached(n) = ev {
            assert_eq!(n, 16384);
            if fault != "truncated" {
                let mut image = fs::read(&path).unwrap();
                let first = 28 + u64::from_le_bytes(image[16..24].try_into().unwrap()) as usize;
                let at = if fault == "first" {
                    first + 96
                } else {
                    image.len() - 1
                };
                image[at] ^= 1;
                fs::write(&path, image).unwrap();
            }
        }
    });
    let cfg = SchedulerConfig::for_cluster(1, MAX_CTX, 1024, 4).with_builtin_mtp(3, 0);
    serve_single_with_prefix(&mut cluster, &mut NullDrafter, cfg, job, &mut prefix).unwrap();
    drop(prefix);
    cluster.close_all().unwrap();
    let s = *counts.lock().unwrap();
    assert_eq!(
        (s.hits_disk, s.capture_delta_rows, s.files.saved),
        (1, 32768, 1)
    );
    let bytes = 88 + 16384 * 8 * 4;
    assert_eq!(s.parent_read_passes, 1);
    assert_eq!(
        s.parent_read_bytes,
        match fault {
            "first" => crate::prompt_store::BLOCK as u64,
            "truncated" => bytes - 7,
            _ => bytes,
        }
    );
    let wire = seen.downloads.lock().unwrap();
    let (compact, full) = wire.split_at(wire.len() - 4);
    assert_eq!(compact.is_empty(), fault == "first");
    assert!(compact.iter().all(|d| d.1 == 16384));
    for (rank, &frame) in full.iter().enumerate() {
        assert_eq!(frame, (rank, 0, 32768 * 8));
    }
    assert!(fs::read_dir(&files.0.dir).unwrap().all(|e| !e
        .unwrap()
        .file_name()
        .to_string_lossy()
        .starts_with(".saving-")));
    assert_eq!(
        turn(4, 32768, None, Some(&files.reader()), false)
            .2
            .reused_tokens,
        32768
    );
}

#[test]
fn warm_catalog_checks_rank_directory_but_defers_payload_crc_to_restore() {
    let files = Directory::new("delta-directory", SaveAt::Last);
    turn(4, 16_384, None, Some(&files.0), false);
    let path = files.files().pop().unwrap();
    let good = fs::read(&path).unwrap();
    let directory = 28 + u64::from_le_bytes(good[16..24].try_into().unwrap()) as usize;
    let (mut cluster, _) = four_cards(prefix_setup(1, false));
    let count = || {
        Host::new(
            None,
            Some(&files.reader()),
            "weights",
            StageFormats::BF16,
            &cluster,
        )
        .persistence_stats()
        .catalog_entries
    };
    for at in [0, 8, 38, directory, directory + 56, directory + 80] {
        let mut bad = good.clone();
        bad[at..at + 8].fill(0);
        fs::write(&path, bad).unwrap();
        assert_eq!(count(), 0, "at {at}");
        assert!(path.exists());
    }
    let mut bad = good;
    *bad.last_mut().unwrap() ^= 1;
    fs::write(&path, bad).unwrap();
    assert_eq!(count(), 1);
    assert!(path.exists());
    cluster.close_all().unwrap();
    let (stats, _, rep) = turn(4, 16384, None, Some(&files.reader()), false);
    assert_eq!((rep.reused_tokens, stats.hits_disk), (0, 0));
}

#[test]
fn waiter_telemetry_counts_only_the_jobs_that_waited_for_a_cold_anchor() {
    use crate::engine::nemochonk::runtime::scheduler::{serve_lane_feed_with_prefix, StaticFeed};
    let (mut cluster, _) = four_cards(prefix_setup(4, false));
    let mut prefix = PrefixTracker::new(4, 1024);
    prefix.host = Some(Host::new(
        Some(ram()),
        None,
        "weights",
        StageFormats::BF16,
        &cluster,
    ));
    let mut cfg = SchedulerConfig::for_cluster(4, MAX_CTX, 1024, 4).with_builtin_mtp(3, 0);
    cfg.fair_prefill = true;
    cfg.prefix_checkpoints = true;
    for _ in 0..2 {
        let jobs = (0..4)
            .map(|i| {
                let mut job = snapshot_job(Arc::default());
                job.id = i;
                job.prompt[8192] += i as i32;
                job
            })
            .collect();
        serve_lane_feed_with_prefix(
            &mut cluster,
            &mut NullDrafter,
            cfg,
            &mut StaticFeed { jobs },
            &mut prefix,
        )
        .unwrap();
        let s = prefix.host.as_ref().unwrap().persistence_stats();
        assert_eq!(
            (
                s.coalesced_waiters,
                s.prewarm_compiled_entries,
                s.dropped_writes
            ),
            (3, 10, 0)
        );
    }
    cluster.close_all().unwrap();
}
