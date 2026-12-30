//! Conversations of several users kept in host memory and on disk, over four host workers.

mod delta;
mod flash;
use super::*;
use crate::engine::nemochonk::runtime::scheduler::{serve_lane_feed_with_prefix, StaticFeed};
use crate::engine::{FeedHead, LaneFeed, LaneView};
use crate::prompt_store::{Config, SaveAt};
use std::fs;
use std::path::PathBuf;

struct Directory(Config);
impl Directory {
    fn new(case: &str, at: SaveAt) -> Self {
        let dir = std::env::temp_dir().join(format!("gaudium-nemo-{case}-{}", std::process::id()));
        let (cfg, _) = crate::prompt_store::of_test(&dir, Some(at));
        Self(cfg)
    }
    fn files(&self) -> Vec<PathBuf> {
        fs::read_dir(&self.0.dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|e| e == "prompt"))
            .collect()
    }
    fn reader(&self) -> Config {
        Config {
            save: None,
            ..self.0.clone()
        }
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0.dir);
    }
}
fn ram() -> Arc<SharedCache> {
    Arc::new(SharedCache::new(16 << 20, 0, false, false))
}

#[test]
fn restart_pages_long_checkpoints_into_ram_and_reuses_after_disk_eviction() {
    let files = Directory::new("restart", SaveAt::Last);
    let prompt = (0..131072).map(|i| 2 + i % 61).collect::<Vec<i32>>();
    for (n, kv) in [(1, CACHE_FMT_BF16), (4, CACHE_FMT_FP8)] {
        let run = |cache: &Arc<SharedCache>, disk: &Config, k| {
            run_tiers(
                Some(cache),
                Some(disk),
                n,
                "weights",
                kv,
                StageFormats::BF16,
                &prompt,
                k,
                true,
            )
        };
        let cold = run(&ram(), &files.0, 0).0;
        assert_eq!(cold.reused_tokens, 0);
        assert_eq!(files.files().len(), 1);
        let cache = ram();
        let (warm, seen) = run(&cache, &files.reader(), 3);
        assert_eq!(warm.reused_tokens, 131072 - 1024);
        assert_eq!(warm.generated_tokens, cold.generated_tokens);
        assert_eq!(seen.copies.lock().unwrap().len(), n);
        assert_eq!(cache.stats().entries, 1);
        fs::remove_file(&files.files()[0]).unwrap();
        assert_eq!(
            run(&cache, &files.reader(), 0).0.reused_tokens,
            warm.reused_tokens
        );
        assert_eq!(cache.stats().restores, 2);
    }
}

#[test]
fn requested_tile_reprimes_divergent_suffix_and_checks_every_saved_id() {
    let files = Directory::new("row", SaveAt::Row(35));
    let run = |file: &Config, p: &[i32], allow| {
        run_tiers(
            None,
            Some(file),
            4,
            "weights",
            CACHE_FMT_BF16,
            StageFormats::BF16,
            p,
            3,
            allow,
        )
        .0
    };
    let mut p = vec![2; 80];
    run(&files.0, &p, false);
    run(&files.0, &p[..35], true);
    run(&files.reader(), &p, true);
    assert!(files.files().is_empty());
    assert_eq!(run(&files.0, &p, true).reused_tokens, 0);
    assert_eq!(files.files().len(), 1);
    assert_eq!(run(&files.reader(), &p, false).reused_tokens, 0);
    p[33] = 3;
    assert_eq!(run(&files.reader(), &p, true).reused_tokens, 32);
    p[32] = 4;
    assert_eq!(run(&files.reader(), &p, true).reused_tokens, 32);
    p[31] = 5;
    assert_eq!(run(&files.reader(), &p, true).reused_tokens, 0);
}

#[test]
fn incompatible_checkpoint_formats_and_world_never_reach_workers() {
    let files = Directory::new("formats", SaveAt::Last);
    let p = vec![3; 48];
    let bf = StageFormats::BF16;
    run_tiers(
        Some(&ram()),
        Some(&files.0),
        4,
        "A",
        CACHE_FMT_BF16,
        bf,
        &p,
        0,
        true,
    );
    assert_eq!(files.files().len(), 1);
    for (n, name, kv, formats) in [
        (1, "A", CACHE_FMT_BF16, bf),
        (4, "B", CACHE_FMT_BF16, bf),
        (4, "A", CACHE_FMT_FP8, bf),
        (
            4,
            "A",
            CACHE_FMT_BF16,
            StageFormats {
                v2_experts: true,
                ..bf
            },
        ),
        (
            4,
            "A",
            CACHE_FMT_BF16,
            StageFormats {
                dense: crate::engine::nemochonk::experts::weights::DensePrecision::Fp8,
                ..bf
            },
        ),
    ] {
        let (r, seen) = run_tiers(
            Some(&ram()),
            Some(&files.reader()),
            n,
            name,
            kv,
            formats,
            &p,
            3,
            true,
        );
        assert_eq!(r.reused_tokens, 0);
        assert!(seen.copies.lock().unwrap().is_empty());
    }
}

#[test]
fn bad_header_last_block_and_truncation_never_publish_or_upload_a_prefix() {
    let files = Directory::new("damaged", SaveAt::Last);
    let prompt = vec![7; 4096];
    let run = |disk: &Config| {
        run_tiers(
            Some(&ram()),
            Some(disk),
            4,
            "A",
            CACHE_FMT_BF16,
            StageFormats::BF16,
            &prompt,
            3,
            true,
        )
    };
    let cold = run(&files.0).0;
    let path = files.files().pop().unwrap();
    let good = fs::read(&path).unwrap();
    assert!(good.len() > crate::prompt_store::BLOCK * 2);
    for at in [Some(40), Some(good.len() - 5), None] {
        let mut bad = good.clone();
        if let Some(i) = at {
            bad[i] ^= 1;
        } else {
            bad.truncate(good.len() - 1);
        }
        fs::write(&path, bad).unwrap();
        let (r, seen) = run(&files.reader());
        assert_eq!(r.reused_tokens, 0);
        assert_eq!(r.generated_tokens, cold.generated_tokens);
        assert!(seen.copies.lock().unwrap().is_empty());
        // The shared store deletes a corrupt payload. Recreate with private permissions.
        if !path.exists() {
            use std::os::unix::fs::OpenOptionsExt;
            fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&path)
                .unwrap();
        }
    }
    fs::write(&path, good).unwrap();
    assert_eq!(run(&files.reader()).0.reused_tokens, 3072);
}

#[test]
fn pipeline_identity_distinguishes_indexer_partition_and_layout_independently() {
    let (mut cluster, _) = cards::cards(fast(1, true, LaneSpread::On, CACHE_FMT_BF16), 4);
    let identity = |c: &crate::engine::multi_card::worker::CardCluster| {
        Host::new(Some(ram()), None, "weights", StageFormats::BF16, c).key(&[])
    };
    let original = identity(&cluster);
    cluster.members[2].spec.indexer_format_tag = CACHE_FMT_FP8;
    assert_ne!(original, identity(&cluster));
    cluster.members[2].spec.indexer_format_tag = CACHE_FMT_BF16;
    cluster.members[1].spec.block_end += 1;
    cluster.members[2].spec.block_start += 1;
    assert_ne!(original, identity(&cluster));
    cluster.members[1].spec.block_end -= 1;
    cluster.members[2].spec.block_start -= 1;
    cluster.members[0].spec.tile_rows *= 2;
    assert_ne!(original, identity(&cluster));
    cluster.members[0].spec.tile_rows /= 2;
    assert_eq!(original, identity(&cluster));
    cluster.close_all().unwrap();
}

#[test]
fn promote_resident_ram_without_recapturing_and_refuse_over_budget_import() {
    let files = Directory::new("promote", SaveAt::Last);
    let prompt = [6; 48];
    let cache = ram();
    run_one(Some(&cache), 1, "weights", CACHE_FMT_BF16, &prompt, 0, true);
    let run = |shared: &Arc<SharedCache>, store: &Config| {
        run_tiers(
            Some(shared),
            Some(store),
            1,
            "weights",
            CACHE_FMT_BF16,
            StageFormats::BF16,
            &prompt,
            3,
            true,
        )
    };
    assert_eq!(run(&cache, &files.0).0.reused_tokens, 32);
    assert_eq!(cache.stats().saves, 1);
    assert_eq!(files.files().len(), 1);
    let tiny = Arc::new(SharedCache::new(1, 0, false, false));
    let (result, seen) = run(&tiny, &files.reader());
    assert_eq!(result.reused_tokens, 0);
    assert!(seen.copies.lock().unwrap().is_empty());
    assert_eq!(tiny.stats().held_bytes, 0);
    assert_eq!(run(&ram(), &files.reader()).0.reused_tokens, 32);
}

#[test]
fn near_one_million_tokens_crosses_worker_frames_and_preserves_the_last_tile() {
    let files = Directory::new("million", SaveAt::Last);
    let prompt = (0..MAX_CTX - 64)
        .map(|i| 2 + (i % 59) as i32)
        .collect::<Vec<_>>();
    let run = |store: &Config, k| {
        run_tiers(
            None,
            Some(store),
            4,
            "weights",
            CACHE_FMT_FP8,
            StageFormats::BF16,
            &prompt,
            k,
            true,
        )
    };
    let cold = run(&files.0, 0).0;
    let (warm, seen) = run(&files.reader(), 3);
    assert_eq!(warm.reused_tokens, MAX_CTX - 1024);
    assert_eq!(warm.generated_tokens, cold.generated_tokens);
    assert_eq!(seen.copies.lock().unwrap().len(), 4);
    assert_eq!(
        warm.host_tier.unwrap().restore_bytes,
        4 * 8 * (MAX_CTX - 1024)
    );
}

struct Release(Arc<Mutex<crate::prompt_store::Stall>>);
impl Drop for Release {
    fn drop(&mut self) {
        *self.0.lock().unwrap() = Default::default();
    }
}

#[test]
fn two_through_eight_lanes_decode_during_saturated_writeback_and_drain_on_drop() {
    use crate::engine::nemochonk::runtime::scheduler::{serve_lane_feed_with_prefix, StaticFeed};
    use crate::prompt_store::Stall;
    for (lanes, large) in (2..=8).flat_map(|b| [131_072, MAX_CTX as usize - 64].map(|n| (b, n))) {
        let files = Directory::new(&format!("async-{lanes}-{large}"), SaveAt::Last);
        let setup = Setup {
            tile_rows: 1024,
            ..fast(lanes, true, LaneSpread::On, CACHE_FMT_FP8)
        };
        let (mut cluster, _) = cards::cards(setup, 1);
        let mut prefix = PrefixTracker::new(lanes, 1024);
        let host = Host::new(
            None,
            Some(&files.0),
            "weights",
            StageFormats::BF16,
            &cluster,
        );
        let (counts, stall) = host.test_io();
        prefix.host = Some(host);
        let release = Release(stall.clone());
        // Block the second payload block, leaving the shared directory listing available.
        *stall.lock().unwrap() = Stall {
            from: 1,
            each: Stall::HANGS,
        };
        let cfg = SchedulerConfig::for_cluster(lanes, MAX_CTX, 1024, 1)
            .with_builtin_mtp(3, 0)
            .with_adaptive_depth(false);
        let (tx, rx) = std::sync::mpsc::channel();
        let running = Arc::new(AtomicBool::new(false));
        let pending = Arc::new(AtomicBool::new(false));
        let job = |id: usize| {
            let tx = tx.clone();
            let prompt = vec![2 + id as i32; if id == 0 { large } else { 2048 }];
            let want = reply_alone(&prompt, 8);
            LaneJob {
                id: id as u64,
                prompt,
                images: None,
                audio: None,
                params: GenParams {
                    cache_prompt: true,
                    max_new: 8,
                    stop_on_eos: false,
                    ..Default::default()
                },
                cancel: if id == 0 {
                    running.clone()
                } else {
                    pending.clone()
                },
                out: Box::new(move |ev| {
                    if let LaneOut::Done(d) = ev {
                        assert_eq!(d.report.unwrap().generated_tokens, want);
                        tx.send(id).unwrap();
                    }
                }),
            }
        };
        serve_single_with_prefix(&mut cluster, &mut NullDrafter, cfg, job(0), &mut prefix).unwrap();
        assert_eq!(rx.try_recv().unwrap(), 0);
        assert_eq!(counts.lock().unwrap().queue_depth, 1);
        // The writer must already be inside the file write when decoding begins.
        let deadline = std::time::Instant::now() + Duration::from_secs(15);
        while !fs::read_dir(&files.0.dir).unwrap().flatten().any(|entry| {
            entry.file_name().to_string_lossy().starts_with(".saving-")
                && entry.metadata().is_ok_and(|m| m.len() > 4 * large as u64)
        }) {
            assert!(
                std::time::Instant::now() < deadline,
                "writer did not reach the second block"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        let mut feed = StaticFeed {
            jobs: (1..=lanes).map(job).collect(),
        };
        serve_lane_feed_with_prefix(&mut cluster, &mut NullDrafter, cfg, &mut feed, &mut prefix)
            .unwrap();
        assert_eq!(rx.try_iter().count(), lanes);
        let active = *counts.lock().unwrap();
        assert_eq!(
            (active.queue_depth, active.dropped_writes),
            (2, lanes as u64 - 1)
        );
        assert_eq!(active.files.saved, 0);
        assert!(files.files().is_empty());
        if lanes % 2 == 0 {
            pending.store(true, Ordering::Relaxed);
        } else {
            running.store(true, Ordering::Relaxed);
        }
        drop(release);
        drop(prefix);
        cluster.close_all().unwrap();
        let end = *counts.lock().unwrap();
        assert_eq!(end.queue_depth, 0);
        assert_eq!(end.files.saved, 1);
        assert_eq!(end.files.skipped, lanes as u64);
        assert!(end.flush_ms > 0.);
        assert_eq!(files.files().len(), 1);
        assert_eq!(fs::read_dir(&files.0.dir).unwrap().count(), 1);
    }
}

#[test]
fn late_stream_damage_invalidates_partial_upload_and_recomputes_every_rank() {
    let files = Directory::new("stream-damage", SaveAt::Last);
    let prompt = vec![7; 131072];
    let run = |cfg: &Config| {
        run_tiers(
            None,
            Some(cfg),
            4,
            "weights",
            CACHE_FMT_BF16,
            StageFormats::BF16,
            &prompt,
            3,
            true,
        )
    };
    let cold = run(&files.0).0;
    let path = files.files().pop().unwrap();
    let good = fs::read(&path).unwrap();
    fs::write(&path, &good[..good.len() - 1]).unwrap();
    let (short, seen) = run(&files.reader());
    assert_eq!(short.reused_tokens, 0);
    assert!(seen.copies.lock().unwrap().is_empty());
    let mut bad = good;
    let i = bad.len() - 5;
    bad[i] ^= 1;
    fs::write(path, bad).unwrap();
    let (recovered, seen) = run(&files.reader());
    assert_eq!(recovered.reused_tokens, 0);
    assert_eq!(recovered.generated_tokens, cold.generated_tokens);
    assert_eq!(seen.copies.lock().unwrap().len(), 3);
    let states = seen.at_close.lock().unwrap();
    assert!(states.iter().all(|s| s == &states[0]));
}

#[test]
fn admission_reclaims_a_partially_exported_lane_without_publishing_mixed_state() {
    use crate::engine::nemochonk::runtime::scheduler::{serve_lane_feed_with_prefix, StaticFeed};
    let files = Directory::new("reclaim", SaveAt::Last);
    let setup = Setup {
        tile_rows: 1024,
        ..fast(1, true, LaneSpread::On, CACHE_FMT_FP8)
    };
    let (mut cluster, _) = cards::cards(setup, 4);
    let mut prefix = PrefixTracker::new(1, 1024);
    let host = Host::new(
        None,
        Some(&files.0),
        "weights",
        StageFormats::BF16,
        &cluster,
    );
    let (stats, _) = host.test_io();
    prefix.host = Some(host);
    let cfg = SchedulerConfig::for_cluster(1, MAX_CTX, 1024, 4).with_builtin_mtp(3, 0);
    let (tx, rx) = std::sync::mpsc::channel();
    // The first rank fits in one frame. The waiting job needs this lane before the other three are copied.
    let jobs = [vec![5; 131_072], vec![6; 2048]]
        .into_iter()
        .enumerate()
        .map(|(id, prompt)| {
            let tx = tx.clone();
            let want = reply_alone(&prompt, 8);
            LaneJob {
                id: id as u64,
                prompt,
                images: None,
                audio: None,
                params: GenParams {
                    cache_prompt: true,
                    max_new: 8,
                    stop_on_eos: false,
                    ..Default::default()
                },
                cancel: Arc::new(AtomicBool::new(false)),
                out: Box::new(move |ev| {
                    if let LaneOut::Done(d) = ev {
                        assert_eq!(d.report.unwrap().generated_tokens, want);
                        tx.send(id).unwrap();
                    }
                }),
            }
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
    assert_eq!(rx.try_iter().collect::<Vec<_>>(), [0, 1]);
    drop(prefix);
    cluster.close_all().unwrap();
    let end = *stats.lock().unwrap();
    assert_eq!(
        (
            end.queue_depth,
            end.streamed_captures,
            end.files.skipped,
            end.files.saved
        ),
        (0, 2, 1, 1)
    );
    assert_eq!(fs::read_dir(&files.0.dir).unwrap().count(), 1);
    let (warm, _) = run_tiers(
        None,
        Some(&files.reader()),
        4,
        "weights",
        CACHE_FMT_FP8,
        StageFormats::BF16,
        &[6; 2048],
        0,
        true,
    );
    assert_eq!(warm.reused_tokens, 1024);
}

fn prefix_setup(lanes: usize, sampled: bool) -> Setup {
    Setup {
        packed: true,
        batched: true,
        sampled,
        tile_rows: 1024,
        step_time: Duration::ZERO,
        draft_time: Duration::ZERO,
        ..fast(lanes, true, LaneSpread::On, CACHE_FMT_FP8)
    }
}

fn question(id: usize, shared: usize) -> User {
    let mut u = user(id);
    u.prompt = vec![11; shared];
    u.prompt.extend([id as i32 + 15, 3, 6]);
    u.max_new = 10;
    u
}

#[test]
fn divergent_questions_reuse_longest_ram_and_disk_prefix_at_two_to_sixteen_lanes() {
    let files = Directory::new("tree", SaveAt::Last);
    let cache = ram();
    let setup = prefix_setup(1, false);
    let original = [question(0, 8192)];
    run_cached(setup, &original, true, Some(&cache), None, true);
    run_cached(setup, &original, true, None, Some(&files.0), true);
    assert_eq!(cache.stats().entries, 2);
    assert_eq!(files.files().len(), 2);
    for lanes in 2..=16 {
        let mut users: Vec<_> = (1..=lanes)
            .map(|id| question(id, if id % 2 == 0 { 8192 } else { 4096 }))
            .collect();
        users.last_mut().unwrap().leaves_after = Some(4);
        for sampled in [false, true] {
            let setup = prefix_setup(lanes, sampled);
            let baseline = run(
                Setup {
                    drafts: false,
                    packed: false,
                    batched: false,
                    ..setup
                },
                &users,
            );
            for out in [
                run_cached(setup, &users, true, Some(&cache), None, false),
                run_cached(setup, &users, true, None, Some(&files.reader()), false),
            ] {
                assert_eq!(out.seen.copies.lock().unwrap().len(), 4 * lanes);
                for (id, u) in users.iter().enumerate() {
                    assert_eq!(out.reused[id], (u.prompt.len() - 3) as u64);
                    let (got, result) = &out.replies[id];
                    let (want, reference) = &baseline.replies[id];
                    assert!(result.is_ok() && reference.is_ok());
                    if let Some(n) = u.leaves_after {
                        assert!(got.len() >= n && got.len() < u.max_new);
                        assert_eq!(&got[..n], &want[..n]);
                    } else {
                        assert!(result.as_ref().unwrap().0 > 0);
                        assert_eq!(reference.as_ref().unwrap().0, 0);
                        assert_eq!(got, want, "lanes={lanes}, sampled={sampled}, user={id}");
                    }
                }
            }
        }
    }
}

#[test]
fn longer_disk_beats_ram_then_corrupt_tail_falls_back_to_the_next_valid_prefix() {
    let files = Directory::new("longest", SaveAt::Last);
    let cache = ram();
    let setup = prefix_setup(1, false);
    run_cached(setup, &[question(0, 4096)], true, Some(&cache), None, false);
    run_cached(
        setup,
        &[question(0, 8192)],
        true,
        None,
        Some(&files.0),
        true,
    );
    let run = |cache| {
        run_cached(
            setup,
            &[question(1, 8192)],
            true,
            cache,
            Some(&files.reader()),
            false,
        )
    };
    let hit = run(Some(&cache));
    assert_eq!(hit.reused, [8192]);
    let long = files
        .files()
        .into_iter()
        .find(|p| {
            p.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("8192-")
        })
        .unwrap();
    let mut bad = fs::read(&long).unwrap();
    let i = bad.len() - 5;
    bad[i] ^= 1;
    fs::write(&long, bad).unwrap();
    let fallback = run(Some(&cache));
    assert_eq!(fallback.reused, [4096]);
    assert_eq!(fallback.replies, hit.replies);
    assert!(!long.exists());
    assert_eq!(run(None).reused, [4096]);
    let equal = User {
        prompt: vec![11; 4096],
        ..user(0)
    };
    assert_eq!(
        run_cached(setup, &[equal], true, None, Some(&files.reader()), false).reused,
        [0]
    );
}

#[test]
fn boundary_saves_respect_permission_row_limits_and_whole_entry_eviction() {
    let files = Directory::new("row-limit", SaveAt::Row(4512));
    let setup = prefix_setup(1, false);
    let prompt = [question(0, 8192)];
    run_cached(setup, &prompt, true, None, Some(&files.0), true);
    let mut rows: Vec<_> = files
        .files()
        .iter()
        .map(|p| {
            p.file_name()
                .unwrap()
                .to_string_lossy()
                .split('-')
                .next()
                .unwrap()
                .parse::<usize>()
                .unwrap()
        })
        .collect();
    rows.sort();
    assert_eq!(rows, [2048, 4096]);
    let cache = Arc::new(SharedCache::new(4 << 20, 0, false, false));
    run_cached(setup, &prompt, true, Some(&cache), None, true);
    let s = cache.stats();
    assert_eq!((s.entries, s.evictions), (1, 1));
    assert!(s.held_bytes <= s.budget_bytes);
    assert_eq!(
        run_cached(
            setup,
            &[question(1, 8192)],
            true,
            Some(&cache),
            Some(&files.reader()),
            false
        )
        .reused,
        [8192]
    );
    let tight = Arc::new(SharedCache::on_host(64 << 20, 0, |_| 1));
    run_cached(setup, &prompt, true, Some(&tight), None, true);
    assert_eq!(tight.stats().held_bytes, 0);
}

#[test]
fn four_rank_combined_restart_matches_cold_at_128k_and_one_million() {
    for n in [131_072, MAX_CTX as usize - 64] {
        let files = Directory::new(&format!("both-{n}"), SaveAt::Last);
        let prompt: Vec<_> = (0..n).map(|i| 2 + (i % 53) as i32).collect();
        let run = |cache: &Arc<SharedCache>, config: &Config, k| {
            run_tiers(
                Some(cache),
                Some(config),
                4,
                "weights",
                CACHE_FMT_FP8,
                StageFormats::BF16,
                &prompt,
                k,
                true,
            )
        };
        let cache = || Arc::new(SharedCache::new(64 << 20, 0, false, false));
        // This fixture checks the saved content and restart. Let the drive take as
        // long as it needs, using the existing unpaced prompt-store mode.
        let save = Config { ends: true, ..files.0.clone() };
        let cold = run(&cache(), &save, 0).0;
        assert_eq!(cold.reused_tokens, 0, "cold prompt of {n} tokens reused state");
        assert_eq!(
            files.files().len(), 1,
            "cold four-rank prompt of {n} tokens did not leave one restart file; see the writeback outcome above"
        );
        let restarted = cache();
        let saved = ((n - 1) / 1024 * 1024) as u64;
        for k in [3, 0] {
            let (warm, seen) = run(&restarted, &files.reader(), k);
            // Replaying the 960-row tail creates a later RAM checkpoint one
            // token before the end. A full 1024-row tail stays unsplit.
            let expected = if k == 0 && n % 1024 != 0 {
                n as u64 - 1
            } else {
                saved
            };
            assert_eq!(warm.reused_tokens, expected);
            assert_eq!(warm.generated_tokens, cold.generated_tokens);
            assert_eq!(warm.host_tier.unwrap().restore_bytes, expected * 32);
            assert_eq!(restarted.stats().entries, 1);
            assert_eq!(
                seen.copies
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|v| v.0)
                    .collect::<Vec<_>>(),
                [0, 1, 2, 3]
            );
            if k == 3 {
                fs::remove_file(&files.files()[0]).unwrap();
            }
        }
    }
}

#[test]
fn combined_restart_isolates_distinct_prefixes_at_two_through_eight_lanes() {
    let files = Directory::new("mixed-batch", SaveAt::Last);
    let mut prompts = Vec::new();
    for n in 0..8 {
        let mut q = question(n, 4096);
        q.prompt[0] = 2 + n as i32;
        run_cached(
            prefix_setup(1, false),
            &[q.clone()],
            true,
            Some(&ram()),
            Some(&files.0),
            false,
        );
        q.prompt[4096] += 15;
        prompts.push(q);
    }
    assert_eq!(files.files().len(), 8);
    for lanes in 2..=8 {
        let setup = prefix_setup(lanes, false);
        let users = &prompts[..lanes];
        let cache = Arc::new(SharedCache::new(40 << 20, 0, false, false));
        for _ in 0..2 {
            let out = run_cached(
                setup,
                users,
                true,
                Some(&cache),
                Some(&files.reader()),
                false,
            );
            assert_eq!(out.reused, vec![4096; lanes]);
            assert_eq!(out.seen.copies.lock().unwrap().len(), 4 * lanes);
            check(setup, users, &out);
        }
    }
}

fn snapshot_job(cancel: Arc<AtomicBool>) -> LaneJob {
    LaneJob {
        id: 1,
        prompt: vec![7; 8193],
        images: None,
        audio: None,
        params: GenParams {
            cache_prompt: true,
            max_new: 8,
            stop_on_eos: false,
            ..Default::default()
        },
        cancel,
        out: Box::new(|_| {}),
    }
}

#[test]
fn cancelling_the_last_tile_publishes_neither_checkpoint_nor_token() {
    for ranks in [1, 4] {
        let (mut cluster, seen) = cards::cards(prefix_setup(1, false), ranks);
        let mut prefix = PrefixTracker::new(1, 1024);
        for (in_tile, on_progress) in [(true, false), (false, true), (false, false)] {
            let stop = Arc::new(AtomicBool::new(false));
            if in_tile {
                *seen.cancel_tile.lock().unwrap() = Some(stop.clone());
            }
            let mut job = snapshot_job(stop.clone());
            job.prompt.truncate(1024);
            job.params.max_new = 1;
            let (tx, rx) = std::sync::mpsc::channel();
            let (mut progress, mut tokens) = (0, Vec::new());
            job.out = Box::new(move |ev| match ev {
                LaneOut::PromptRead { rows, .. } => {
                    progress = rows;
                    if on_progress {
                        stop.store(true, Ordering::Release);
                    }
                }
                LaneOut::Token(t) => tokens.push(t),
                LaneOut::Done(done) => tx.send((progress, std::mem::take(&mut tokens), done.report.unwrap())).unwrap(),
                _ => {}
            });
            let cfg = SchedulerConfig::for_cluster(1, MAX_CTX, 1024, ranks);
            serve_single_with_prefix(&mut cluster, &mut NullDrafter, cfg, job, &mut prefix).unwrap();
            let (progress, tokens, report) = rx.try_recv().unwrap();
            let saved = std::mem::take(&mut *seen.checkpoints.lock().unwrap());
            assert_eq!(tokens, report.generated_tokens);
            if in_tile || on_progress {
                assert!(saved.is_empty() && tokens.is_empty(), "saved {saved:?}, sent {tokens:?}");
                assert!(report.stopped_by_cancel);
                assert_eq!(progress, if in_tile { 0 } else { 1024 });
            } else {
                assert_eq!(saved, vec![(0, 1024); ranks]);
                assert_eq!(tokens, reply_alone(&[7; 1024], 1));
                assert_eq!(report.reused_tokens, 0);
            }
        }
        cluster.close_all().unwrap();
    }
}

#[test]
fn four_rank_failure_or_late_cancel_never_commits_a_partial_prefix() {
    for (upload, cancel) in [(false, false), (false, true), (true, false), (true, true)] {
        let files = Directory::new(&format!("atomic-{upload}-{cancel}"), SaveAt::Last);
        let cache = ram();
        if upload {
            run_tiers(
                Some(&ram()),
                Some(&files.0),
                4,
                "weights",
                CACHE_FMT_FP8,
                StageFormats::BF16,
                &[7; 8193],
                0,
                true,
            );
            assert_eq!(files.files().len(), 1);
        }
        let (mut cluster, seen) = four_cards(prefix_setup(1, false));
        let mut prefix = PrefixTracker::new(1, 1024);
        let host = Host::new(
            Some(cache.clone()),
            Some(&files.0),
            "weights",
            StageFormats::BF16,
            &cluster,
        );
        let (counts, _) = host.test_io();
        prefix.host = Some(host);
        let flag = Arc::new(AtomicBool::new(false));
        *seen.prefix_fault.lock().unwrap() = Some(cards::PrefixFault {
            rank: if cancel { 3 } else { 2 },
            upload,
            cancel: cancel.then(|| flag.clone()),
            short_frame: false,
        });
        let cfg = SchedulerConfig::for_cluster(1, MAX_CTX, 1024, 4)
            .with_builtin_mtp(3, 0)
            .with_adaptive_depth(false);
        let res = serve_single_with_prefix(
            &mut cluster,
            &mut NullDrafter,
            cfg,
            snapshot_job(flag),
            &mut prefix,
        );
        assert!(seen.prefix_fault.lock().unwrap().is_none());
        assert_eq!(res.is_ok(), cancel);
        if cancel {
            cluster.close_all().unwrap();
        } else {
            assert!(!cluster.is_healthy());
        }
        drop(prefix);
        let stats = *counts.lock().unwrap();
        assert_eq!(
            (stats.queue_depth, stats.files.saved, stats.hits_disk),
            (0, 0, 0)
        );
        assert_eq!(stats.rollbacks, 1);
        assert_eq!(cache.stats().held_bytes, 0);
        assert_eq!(cache.inner.lock().unwrap().stats().entries, 0);
        // Only the already complete source file may remain after a failed import.
        assert_eq!(
            fs::read_dir(&files.0.dir).unwrap().count(),
            usize::from(upload)
        );
        if upload && cancel {
            let states = seen.at_close.lock().unwrap();
            assert!(states.iter().all(|rank| rank[0].0 == 0));
        }
    }
}

#[test]
fn cancelled_checkpoint_read_drains_on_a_bad_frame_before_taking_the_next_job() {
    use crate::engine::nemochonk::runtime::scheduler::{serve_lane_feed_with_prefix, StaticFeed};

    for short_frame in [false, true] {
        let cache = ram();
        let (mut cluster, seen) = four_cards(prefix_setup(1, false));
        let mut prefix = PrefixTracker::new(1, 1024);
        prefix.host = Some(Host::new(
            Some(cache.clone()),
            None,
            "weights",
            StageFormats::BF16,
            &cluster,
        ));
        let cancel = Arc::new(AtomicBool::new(false));
        *seen.prefix_fault.lock().unwrap() = Some(cards::PrefixFault {
            rank: 2,
            upload: false,
            cancel: Some(cancel.clone()),
            short_frame,
        });
        let (tx, rx) = std::sync::mpsc::channel();
        let mut first = snapshot_job(cancel);
        let want = reply_alone(&first.prompt, 8);
        let first_tx = tx.clone();
        first.out = Box::new(move |ev| {
            if let LaneOut::Done(done) = ev {
                first_tx.send(done.report).unwrap();
            }
        });
        let mut second = snapshot_job(Arc::default());
        second.id = 2;
        second.params.cache_prompt = false;
        second.out = Box::new(move |ev| {
            if let LaneOut::Done(done) = ev {
                tx.send(done.report).unwrap();
            }
        });
        let mut feed = StaticFeed { jobs: [first, second].into() };
        let cfg = SchedulerConfig::for_cluster(1, MAX_CTX, 1024, 4);
        let result = serve_lane_feed_with_prefix(
            &mut cluster, &mut NullDrafter, cfg, &mut feed, &mut prefix,
        );

        assert!(seen.prefix_fault.lock().unwrap().is_none());
        assert_eq!(cache.stats().saves, 0);
        assert_eq!(cache.stats().entries, 0);
        let reports = rx.try_iter().collect::<Vec<_>>();
        if short_frame {
            let error = result.unwrap_err();
            assert!(error.contains("inconsistent stage prefix size"), "{error}");
            assert_eq!(reports.len(), 1);
            assert!(reports[0].as_ref().unwrap_err().contains("inconsistent stage prefix size"));
            assert_eq!(feed.jobs.len(), 1);
            assert!(!cluster.is_healthy());
        } else {
            result.unwrap();
            assert_eq!(reports.len(), 2);
            for report in reports {
                assert_eq!(report.unwrap().generated_tokens, want);
            }
            assert!(feed.jobs.is_empty());
            cluster.close_all().unwrap();
        }
    }
}

#[test]
fn stalled_flush_keeps_one_ram_mapping_readable_and_pinned() {
    use crate::engine::nemochonk::runtime::scheduler::host::Monitor;
    use crate::prompt_store::Stall;
    let files = Directory::new("lease", SaveAt::Last);
    let cache = Arc::new(SharedCache::new(4 << 20, 0, false, false));
    let (mut cluster, _) = four_cards(prefix_setup(1, false));
    let mut prefix = PrefixTracker::new(1, 1024);
    let host = Host::new(
        Some(cache.clone()),
        Some(&files.0),
        "weights",
        StageFormats::BF16,
        &cluster,
    );
    let monitor = Monitor::for_load(cluster.teardown.clone()).unwrap();
    let (counts, stall) = host.test_io();
    prefix.host = Some(host);
    let release = Release(stall.clone());
    *stall.lock().unwrap() = Stall {
        from: 1,
        each: Stall::HANGS,
    };
    let cfg = SchedulerConfig::for_cluster(1, MAX_CTX, 1024, 4)
        .with_builtin_mtp(3, 0)
        .with_adaptive_depth(false);
    for turn in 0..3 {
        if turn == 1 {
            prefix.clear_lane(0);
        }
        let mut job = snapshot_job(Arc::new(AtomicBool::new(false)));
        if turn == 2 {
            // The full local prompt now has a fresh token after it.
            job.prompt.push(8);
        }
        serve_single_with_prefix(&mut cluster, &mut NullDrafter, cfg, job, &mut prefix).unwrap();
        let stats = monitor.snapshot().unwrap();
        assert_eq!(stats.queue_depth, 1);
        assert_eq!(
            (stats.hits_ram, stats.hits_local),
            (u64::from(turn >= 1), u64::from(turn == 2))
        );
        assert_eq!(cache.stats().entries, 1);
        assert_eq!(cache.stats().saves, 1);
        assert_eq!(cache.stats().evictions, 0);
        let mut store = cache.inner.lock().unwrap();
        assert_eq!(store.mapped_bytes(), cache.stats().held_bytes);
        assert!(store
            .open_incoming([1, 2], 1, &[1], &[], 1, [1, 1])
            .is_err());
    }
    drop(release);
    drop(prefix);
    cluster.close_all().unwrap();
    let stats = *counts.lock().unwrap();
    assert_eq!(
        (stats.queue_depth, stats.files.saved, stats.disk_entries),
        (0, 1, 1)
    );
    assert_eq!(stats.disk_bytes, files.files()[0].metadata().unwrap().len());
    assert!(stats.restore_ms > 0.0);
}

#[test]
fn concurrent_shared_saves_reserve_each_row_once_even_with_both_slots_full() {
    use crate::engine::nemochonk::runtime::scheduler::{serve_lane_feed_with_prefix, StaticFeed};
    use crate::prompt_store::Stall;
    for lanes in [8, 16] {
        for with_ram in [false, true] {
            let files = Directory::new(&format!("coalesce-{lanes}-{with_ram}"), SaveAt::Last);
            let (mut cluster, _) = cards::cards(prefix_setup(lanes, false), 1);
            let mut prefix = PrefixTracker::new(lanes, 1024);
            let host = Host::new(
                with_ram.then(ram),
                Some(&files.0),
                "weights",
                StageFormats::BF16,
                &cluster,
            );
            let (counts, stall) = host.test_io();
            prefix.host = Some(host);
            let release = Release(stall.clone());
            *stall.lock().unwrap() = Stall {
                from: 1,
                each: Stall::HANGS,
            };
            let mut cfg = SchedulerConfig::for_cluster(lanes, MAX_CTX, 1024, 1)
                .with_builtin_mtp(3, 0)
                .with_adaptive_depth(false);
            cfg.prefix_checkpoints = true;
            let run = |cluster: &mut _, prefix: &mut _| {
                let jobs = (0..lanes)
                    .map(|i| {
                        let mut job = snapshot_job(Arc::new(AtomicBool::new(false)));
                        job.id = i as u64;
                        job.prompt[8192] = i as i32 + 12;
                        let want = reply_alone(&job.prompt, 8);
                        job.out = Box::new(move |ev| {
                            if let LaneOut::Done(done) = ev {
                                assert_eq!(done.report.unwrap().generated_tokens, want);
                            }
                        });
                        job
                    })
                    .collect();
                serve_lane_feed_with_prefix(
                    cluster,
                    &mut NullDrafter,
                    cfg,
                    &mut StaticFeed { jobs },
                    prefix,
                )
                .unwrap();
            };
            run(&mut cluster, &mut prefix);
            let busy = *counts.lock().unwrap();
            assert_eq!(
                (busy.queue_depth, busy.enqueued_writes, busy.dropped_writes),
                (2, 2, 0)
            );
            assert_eq!(busy.coalesced_writes, 2 * (lanes as u64 - 1));
            drop(release);
            prefix.host.as_ref().unwrap().wait_for_test_writes();
            run(&mut cluster, &mut prefix);
            drop(prefix);
            cluster.close_all().unwrap();
            let end = *counts.lock().unwrap();
            assert_eq!(
                (end.files.saved, end.enqueued_writes, end.dropped_writes),
                (2, 2, 0)
            );
            assert_eq!(files.files().len(), 2);
        }
    }
}

#[test]
fn lone_reply_precedes_export_with_packed_and_fair_scheduling_enabled() {
    for lanes in [2, 8, 16] {
        let cache = ram();
        let (mut cluster, seen) = cards::cards(prefix_setup(lanes, false), 1);
        let mut prefix = PrefixTracker::new(lanes, 1024);
        prefix.host = Some(Host::new(
            Some(cache.clone()),
            None,
            "weights",
            StageFormats::BF16,
            &cluster,
        ));
        let mut cfg = SchedulerConfig::for_cluster(lanes, MAX_CTX, 1024, 1)
            .with_builtin_mtp(3, 0)
            .with_adaptive_depth(false);
        cfg.prefix_checkpoints = true;
        cfg.packed_step = true;
        cfg.batched_draft = true;
        cfg.fair_prefill = true;
        let mut job = snapshot_job(Arc::new(AtomicBool::new(false)));
        job.params.spec_k = Some(3);
        let want = reply_alone(&job.prompt, 8);
        let at_reply = cache.clone();
        job.out = Box::new(move |ev| {
            if let LaneOut::Done(done) = ev {
                let report = done.report.unwrap();
                assert_eq!(report.generated_tokens, want);
                assert!(report.drafted > 0);
                assert_eq!(at_reply.stats().saves, 0);
            }
        });
        serve_single_with_prefix(&mut cluster, &mut NullDrafter, cfg, job, &mut prefix).unwrap();
        assert_eq!(cache.stats().saves, 2);
        assert_eq!(*seen.batched.lock().unwrap(), 0);
        assert_eq!(seen.packed.lock().unwrap()[0], 0);
        cluster.close_all().unwrap();
    }
}

struct CompletionFeed(StaticFeed);

impl LaneFeed for CompletionFeed {
    fn finishes_requests_independently(&self) -> bool {
        true
    }

    fn head(&mut self, idle: bool) -> FeedHead {
        self.0.head(idle)
    }

    fn take(&mut self) -> Option<LaneJob> {
        self.0.take()
    }

    fn lanes(&mut self, view: &[LaneView]) {
        self.0.lanes(view);
    }
}

#[test]
fn one_lane_replies_before_saving_and_keeps_the_lane_until_the_save_finishes() {
    let cache = ram();
    let (mut cluster, _) = cards::cards(prefix_setup(1, false), 4);
    let mut prefix = PrefixTracker::new(1, 1024);
    prefix.host = Some(Host::new(
        Some(cache.clone()),
        None,
        "weights",
        StageFormats::BF16,
        &cluster,
    ));
    let cfg = SchedulerConfig::for_cluster(1, MAX_CTX, 1024, 4)
        .with_builtin_mtp(3, 0)
        .with_adaptive_depth(false);
    let mut first = snapshot_job(Arc::default());
    first.params.spec_k = Some(3);
    let want = reply_alone(&first.prompt, 8);
    let before_save = cache.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    let fresh = tx.clone();
    first.out = Box::new(move |ev| {
        if let LaneOut::Done(done) = ev {
            assert_eq!(before_save.stats().saves, 0);
            fresh.send(done.report.unwrap()).unwrap();
        }
    });
    let mut replay = snapshot_job(Arc::default());
    replay.id = 2;
    replay.params.non_speculative = true;
    let after_save = cache.clone();
    replay.out = Box::new(move |ev| match ev {
        LaneOut::Started { .. } => assert_eq!(after_save.stats().saves, 1),
        LaneOut::Done(done) => tx.send(done.report.unwrap()).unwrap(),
        _ => {}
    });

    let mut feed = CompletionFeed(StaticFeed { jobs: [first, replay].into() });
    serve_lane_feed_with_prefix(&mut cluster, &mut NullDrafter, cfg, &mut feed, &mut prefix).unwrap();
    let reports = rx.try_iter().collect::<Vec<_>>();
    assert_eq!(reports.len(), 2);
    assert_eq!(reports[0].generated_tokens, want);
    assert_eq!(reports[1].generated_tokens, want);
    assert!(reports[0].drafted > 0);
    assert_eq!(reports[1].drafted, 0);
    assert!(reports[1].reused_tokens > 0);
    assert_eq!(cache.stats().saves, 1);
    cluster.close_all().unwrap();
}

#[test]
fn a_failed_post_reply_save_does_not_publish_a_checkpoint_or_admit_the_next_request() {
    let cache = ram();
    let (mut cluster, seen) = four_cards(prefix_setup(1, false));
    let mut prefix = PrefixTracker::new(1, 1024);
    prefix.host = Some(Host::new(
        Some(cache.clone()),
        None,
        "weights",
        StageFormats::BF16,
        &cluster,
    ));
    *seen.prefix_fault.lock().unwrap() = Some(cards::PrefixFault {
        rank: 2,
        upload: false,
        cancel: None,
        short_frame: false,
    });
    let cfg = SchedulerConfig::for_cluster(1, MAX_CTX, 1024, 4);
    let (tx, rx) = std::sync::mpsc::channel();
    let mut first = snapshot_job(Arc::default());
    let want = reply_alone(&first.prompt, 8);
    first.out = Box::new(move |ev| {
        if let LaneOut::Done(done) = ev {
            tx.send(done.report.unwrap()).unwrap();
        }
    });
    let mut replay = snapshot_job(Arc::default());
    replay.id = 2;
    let mut feed = CompletionFeed(StaticFeed { jobs: [first, replay].into() });

    let err = serve_lane_feed_with_prefix(&mut cluster, &mut NullDrafter, cfg, &mut feed, &mut prefix)
        .unwrap_err();
    assert!(
        err.contains("post-reply checkpoint export failed:")
            && err.contains("injected prefix copy failure"),
        "{err}"
    );
    let reports = rx.try_iter().collect::<Vec<_>>();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].generated_tokens, want);
    assert_eq!(reports[0].host_tier.unwrap().save_bytes, 0);
    assert_eq!(cache.stats().saves, 0);
    assert_eq!(cache.stats().entries, 0);
    assert_eq!(feed.0.jobs.len(), 1);
    assert!(!cluster.is_healthy());
}

#[test]
fn fair_cold_burst_reads_shared_tiles_once_and_replays_only_divergent_tails() {
    for lanes in [2, 4, 8, 16] {
        let setup = prefix_setup(lanes, false);
        let users: Vec<_> = (0..lanes).map(|id| question(id, 16384)).collect();
        let cache = ram();
        let out = run_cached(setup, &users, true, Some(&cache), None, true);
        check(setup, &users, &out);
        assert_eq!(out.reused[0], 0);
        assert_eq!(out.reused[1..], vec![16384; lanes - 1]);
        assert_eq!(out.stats.total_tiles, (16 + lanes) as u64);
        assert_eq!(cache.stats().saves, 2);
    }
}

#[test]
fn cancelled_and_evicted_rows_can_be_reserved_again_without_recapture() {
    use crate::prompt_store::Stall;
    let mut files = Directory::new("retry-save", SaveAt::Last);
    files.0.limit = 120 << 10; // One 8K image and its token directory.
    let cache = ram();
    let (mut cluster, _) = cards::cards(prefix_setup(1, false), 1);
    let mut prefix = PrefixTracker::new(1, 1024);
    let host = Host::new(
        Some(cache.clone()),
        Some(&files.0),
        "weights",
        StageFormats::BF16,
        &cluster,
    );
    let (_, stall) = host.test_io();
    prefix.host = Some(host);
    let cfg = SchedulerConfig::for_cluster(1, MAX_CTX, 1024, 1)
        .with_builtin_mtp(3, 0)
        .with_adaptive_depth(false);
    let flag = Arc::new(AtomicBool::new(false));
    let release = Release(stall.clone());
    *stall.lock().unwrap() = Stall {
        from: 1,
        each: Stall::HANGS,
    };
    serve_single_with_prefix(
        &mut cluster,
        &mut NullDrafter,
        cfg,
        snapshot_job(flag.clone()),
        &mut prefix,
    )
    .unwrap();
    flag.store(true, Ordering::Release);
    drop(release);
    let cancelled = prefix.host.as_ref().unwrap().wait_for_test_writes();
    assert_eq!(cancelled.rollbacks, 1);
    assert!(files.files().is_empty());
    for (i, token) in [7, 8, 7].into_iter().enumerate() {
        let mut job = snapshot_job(Arc::new(AtomicBool::new(false)));
        job.prompt.fill(token);
        serve_single_with_prefix(&mut cluster, &mut NullDrafter, cfg, job, &mut prefix).unwrap();
        let s = prefix.host.as_ref().unwrap().wait_for_test_writes();
        assert_eq!(files.files().len(), 1);
        assert_eq!((s.files.saved, s.dropped_writes), (i as u64 + 1, 0));
    }
    assert_eq!(cache.stats().saves, 2);
    cluster.close_all().unwrap();
}

#[test]
fn cancelling_leader_or_follower_releases_waiters_and_keeps_other_answers_exact() {
    use crate::engine::nemochonk::runtime::scheduler::{serve_lane_feed_with_prefix, StaticFeed};
    for cancelled in [0, 1] {
        let (mut cluster, _) = cards::cards(prefix_setup(3, false), 1);
        let mut prefix = PrefixTracker::new(3, 1024);
        prefix.host = Some(Host::new(
            Some(ram()),
            None,
            "weights",
            StageFormats::BF16,
            &cluster,
        ));
        let mut cfg = SchedulerConfig::for_cluster(3, MAX_CTX, 1024, 1).with_builtin_mtp(3, 0);
        cfg.fair_prefill = true;
        cfg.prefix_checkpoints = true;
        let stop = Arc::new(AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::channel();
        let jobs = (0..3)
            .map(|i| {
                let stop = stop.clone();
                let tx = tx.clone();
                let mut job = snapshot_job(if i == cancelled {
                    stop.clone()
                } else {
                    Arc::default()
                });
                job.id = i as u64;
                job.prompt[8192] += i;
                let want = reply_alone(&job.prompt, 8);
                job.out = Box::new(move |ev| match ev {
                    LaneOut::PromptRead { .. } if i == 0 => stop.store(true, Ordering::Release),
                    LaneOut::Done(done) => {
                        let rep = done.report.unwrap();
                        if i != cancelled {
                            assert_eq!(rep.generated_tokens, want);
                        } else {
                            assert!(rep.stopped_by_cancel);
                        }
                        tx.send(i).unwrap();
                    }
                    _ => {}
                });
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
        let mut ids = rx.try_iter().collect::<Vec<_>>();
        ids.sort();
        assert_eq!(ids, [0, 1, 2]);
        cluster.close_all().unwrap();
    }
}
