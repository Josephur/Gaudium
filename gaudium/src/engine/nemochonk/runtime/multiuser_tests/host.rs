//! Round trips through the real scheduler, framed sockets and shared store with
//! independent host workers. Each invocation starts with empty lane state.
use super::super::scheduler::{host::Host, serve_single_with_prefix, PrefixTracker};
use super::*;
use crate::cache_ram::SharedCache;
use crate::engine::nemochonk::cards::stage_loader::StageFormats;
use crate::engine::shared::tier_report::Tier;
use crate::engine::GenReport;

fn run_one(
    cache: Option<&Arc<SharedCache>>,
    n: usize,
    checkpoint: &str,
    kv: u8,
    prompt: &[i32],
    k: usize,
    cache_prompt: bool,
) -> (GenReport, Arc<Seen>) {
    run_tiers(
        cache,
        None,
        n,
        checkpoint,
        kv,
        StageFormats::BF16,
        prompt,
        k,
        cache_prompt,
    )
}

fn run_tiers(
    cache: Option<&Arc<SharedCache>>,
    disk: Option<&crate::prompt_store::Config>,
    n: usize,
    checkpoint: &str,
    kv: u8,
    formats: StageFormats,
    prompt: &[i32],
    k: usize,
    cache_prompt: bool,
) -> (GenReport, Arc<Seen>) {
    let mut setup = fast(1, true, LaneSpread::On, kv);
    if prompt.len() > 1024 {
        setup.tile_rows = 1024;
    }
    let (mut cluster, seen) = cards::cards(setup, n);
    let mut prefix = PrefixTracker::new(1, setup.tile_rows);
    prefix.host = (cache.is_some() || disk.is_some())
        .then(|| Host::new(cache.cloned(), disk, checkpoint, formats, &cluster));
    let mut cfg = SchedulerConfig::for_cluster(1, MAX_CTX, setup.tile_rows, n)
        .with_builtin_mtp(3, 0)
        .with_adaptive_depth(false);
    cfg.committed_observations = true;
    let (tx, rx) = std::sync::mpsc::channel();
    let job = LaneJob {
        id: 1,
        prompt: prompt.to_vec(),
        images: None,
        audio: None,
        params: GenParams {
            max_new: 18,
            stop_on_eos: false,
            spec_k: Some(k as u64),
            non_speculative: k == 0,
            cache_prompt,
            ..GenParams::default()
        },
        cancel: Arc::new(AtomicBool::new(false)),
        out: Box::new(move |ev| {
            if let LaneOut::Done(d) = ev {
                tx.send(d).unwrap();
            }
        }),
    };
    serve_single_with_prefix(&mut cluster, &mut NullDrafter, cfg, job, &mut prefix).unwrap();
    let d = rx.recv().unwrap();
    let report = d.report.unwrap();
    assert_eq!(report.generated_tokens, reply_alone(prompt, 18));
    {
        use crate::engine::multi_card::worker::Observation;
        let events = seen.observed.lock().unwrap();
        for rank in 0..n {
            let mut events = events.iter().filter(|(r,_,_,_)| *r == rank);
            let (_, 0, 1, Observation::Begin { prompt: read, cached, .. }) = events.next().unwrap() else { panic!("missing restored prompt") };
            assert_eq!(read, prompt);
            assert_eq!(*cached, report.reused_tokens);
            assert!(matches!(events.next_back(), Some((_,0,1,Observation::End))));
            let inputs: Vec<_> = events.flat_map(|(_,_,_,event)| match event {
                Observation::Commit { inputs, .. } => inputs.iter().copied(),
                _ => panic!("unexpected event after restore"),
            }).collect();
            assert_eq!(inputs, report.generated_tokens[..17]);
        }
    }
    assert_eq!(d.host_tier.map(|h| h.last), report.host_tier);
    if disk.is_some() && cache.is_none() {
        let stats = prefix.host.as_ref().unwrap().persistence_stats();
        if disk.unwrap().save.is_some()
            && report.host_tier.is_some()
            && prompt.len() >= 131_072
            && cache_prompt
        {
            assert_eq!(stats.streamed_captures, 1);
            assert!(stats.pinned_captures <= stats.streamed_captures);
        }
        assert_eq!(stats.streamed_restores, u64::from(report.reused_tokens > 0));
        assert_eq!(
            stats.streaming_restore_bytes,
            report.reused_tokens * 8 * n as u64
        );
        assert_eq!(
            stats.streaming_restore_gbps() > 0.0,
            report.reused_tokens > 0
        );
        assert!(stats.pinned_restores <= stats.streamed_restores);
    }
    if disk.is_some_and(|cfg| cfg.ends && cfg.save.is_some()) {
        prefix.host.as_ref().unwrap().assert_test_write_saved(prompt.len());
    }
    cluster.close_all().unwrap();
    (report, seen)
}

#[test]
fn cache_ram_cold_workers_restore_all_stages_and_prime_the_new_shifted_token() {
    for n in [1, 4] {
        for kv in [CACHE_FMT_BF16, CACHE_FMT_FP8] {
            let cache = Arc::new(SharedCache::new(64 << 20, 0, false, false));
            let mut prompt = (0..48).map(|i| i + 2).collect::<Vec<_>>();
            let call = |p: &[i32], k| run_one(Some(&cache), n, "model", kv, p, k, true);
            let cold = call(&prompt, 0).0;
            assert_eq!(cold.reused_tokens, 0);
            assert_eq!(cold.drafted, 0);
            assert_eq!(cache.stats().saves, 1);
            assert_eq!(cache.stats().held_rows, 32);
            assert_eq!(cache.stats().save_bytes, 32 * 8 * n as u64);
            for k in [3, 0, 3] {
                let (warm, workers) = call(&prompt, k);
                assert_eq!(warm.reused_tokens, 32);
                assert_eq!(warm.drafted > 0, k > 0);
                let tier = warm.host_tier.unwrap();
                assert_eq!(tier.tier, Tier::Host);
                assert_eq!(tier.restore_bytes, 32 * 8 * n as u64);
                assert_eq!(
                    *workers.copies.lock().unwrap(),
                    (0..n).map(|i| (i, 32, 31)).collect::<Vec<_>>()
                );
                assert_eq!(*workers.primes.lock().unwrap(), [(32, vec![prompt[32]])]);
                prompt[32] ^= 1;
            }
            assert_eq!(cache.stats().restores, 3);
        }
    }
}

#[test]
fn cache_ram_bypasses_disabled_private_and_incompatible_requests() {
    let cache = Arc::new(SharedCache::new(64 << 20, 0, false, false));
    let mut p = vec![2; 48];
    let run = |c: Option<&Arc<SharedCache>>, n, id: &str, kv, p: &[i32], enabled| {
        run_one(c, n, id, kv, p, 0, enabled).0
    };
    assert!(run(None, 1, "A", CACHE_FMT_BF16, &p, true)
        .host_tier
        .is_none());
    run(Some(&cache), 1, "A", CACHE_FMT_BF16, &p, true);
    let before = cache.stats();
    assert!(run(Some(&cache), 1, "A", CACHE_FMT_BF16, &p, false)
        .host_tier
        .is_none());
    assert_eq!(cache.stats(), before);
    for (n, id, kv) in [
        (4, "A", CACHE_FMT_BF16),
        (1, "B", CACHE_FMT_BF16),
        (1, "A", CACHE_FMT_FP8),
    ] {
        assert_eq!(run(Some(&cache), n, id, kv, &p, true).reused_tokens, 0);
    }
    p[31] += 1;
    assert_eq!(
        run(Some(&cache), 1, "A", CACHE_FMT_BF16, &p, true).reused_tokens,
        0
    );
    assert_eq!(cache.stats().restores, 0);
}

#[test]
fn cache_ram_refuses_a_short_budget_or_cgroup_and_evicts_whole_snapshots() {
    let p = vec![2; 48];
    let run =
        |c: &Arc<SharedCache>, name: &str| run_one(Some(c), 1, name, CACHE_FMT_BF16, &p, 0, true).0;
    for c in [
        SharedCache::new(1, 0, false, false),
        SharedCache::on_host(64 << 20, 0, |_| 1),
    ] {
        let c = Arc::new(c);
        run(&c, "tiny");
        assert_eq!(c.stats().refused, 1);
        assert_eq!(c.stats().held_bytes, 0);
        assert_eq!(c.stats().entries, 0);
    }
    let c = Arc::new(SharedCache::new(8 << 20, 0, false, false));
    run(&c, "a");
    run(&c, "b");
    assert_eq!(run(&c, "a").reused_tokens, 32);
    run(&c, "c");
    assert_eq!(c.stats().entries, 2);
    assert_eq!(c.stats().evictions, 1);
    assert_eq!(run(&c, "a").reused_tokens, 32);
    assert_eq!(run(&c, "b").reused_tokens, 0);
    assert!(c.stats().held_bytes <= c.stats().budget_bytes);
}

#[test]
fn cache_ram_k0_single_tile_carries_the_entire_unprimed_hidden_tail() {
    for n in [1, 4] {
        let cache = Arc::new(SharedCache::new(16 << 20, 0, false, false));
        let mut prompt = (2..12).collect::<Vec<_>>();
        run_one(Some(&cache), n, "model", CACHE_FMT_BF16, &prompt, 0, true);
        prompt.push(42);
        let (warm, workers) = run_one(Some(&cache), n, "model", CACHE_FMT_BF16, &prompt, 3, true);
        assert_eq!(warm.reused_tokens, 10);
        let valid = if n == 1 { 0 } else { 9 };
        assert_eq!(
            *workers.primes.lock().unwrap(),
            [(10, prompt[valid + 1..].to_vec())]
        );
        assert_eq!(warm.host_tier.unwrap().tier, Tier::Host);
    }
}

#[test]
fn cache_ram_exact_boundary_replay_from_k0_matches_mtp_on_both_pipelines() {
    for n in [1, 4] {
        for rows in [32_768, 65_536, 131_072] {
            let cache = Arc::new(SharedCache::new(16 << 20, 0, false, false));
            let prompt = (0..rows).map(|i| (i % 61 + 2) as i32).collect::<Vec<_>>();
            let run = |k| run_one(Some(&cache), n, "model", CACHE_FMT_FP8, &prompt, k, true).0;
            let cold = run(0);
            let warm = run(3);
            assert_eq!(warm.reused_tokens, rows - 1024);
            assert_eq!(warm.host_tier.unwrap().tier, Tier::Host);
            assert_eq!(cold.generated_tokens, warm.generated_tokens);
        }
    }
}

#[test]
fn shared_snapshot_isolated_across_two_through_sixteen_lanes() {
    use super::super::scheduler::{serve_lane_feed_with_prefix, StaticFeed};
    for (ranks, lanes) in (2..=16).map(|n| (4, n)).chain([(1, 4), (1, 8), (1, 16)]) {
        let kv = if lanes % 2 == 0 {
            CACHE_FMT_FP8
        } else {
            CACHE_FMT_BF16
        };
        let cache = Arc::new(SharedCache::new(4 << 20, 0, false, false));
        let base = (2..50).collect::<Vec<_>>();
        let cold = |p: &[i32]| run_one(Some(&cache), ranks, "model", kv, p, 0, true).0;
        assert_eq!(cold(&base).reused_tokens, 0);
        let setup = fast(lanes, true, LaneSpread::On, kv);
        let (mut cluster, seen) = cards::cards(setup, ranks);
        let mut prefix = PrefixTracker::new(lanes, TILE_ROWS);
        prefix.host = Some(Host::new(
            Some(cache.clone()),
            None,
            "model",
            StageFormats::BF16,
            &cluster,
        ));
        let mut cfg = SchedulerConfig::for_cluster(lanes, MAX_CTX, TILE_ROWS, ranks)
            .with_builtin_mtp(3, 0)
            .with_adaptive_depth(false)
            .with_lane_spread(true);
        cfg.packed_step = true;
        cfg.wave_pack = true;
        cfg.committed_observations = true;
        cfg.batched_draft = true;
        cfg.vocab_size = cards::VOCAB as usize;
        let (tx, rx) = std::sync::mpsc::channel();
        let prompt = |id: usize| {
            let mut p = base.clone();
            p[32] = 2 + id as i32;
            p
        };
        let jobs = (0..lanes)
            .map(|id| {
                let tx = tx.clone();
                let cancel = Arc::new(AtomicBool::new(false));
                let stop = cancel.clone();
                LaneJob {
                    id: id as u64,
                    prompt: prompt(id),
                    params: GenParams {
                        max_new: 18,
                        stop_on_eos: false,
                        spec_k: Some(if id % 2 == 0 { 3 } else { 0 }),
                        non_speculative: id % 2 == 1,
                        cache_prompt: true,
                        ..GenParams::default()
                    },
                    images: None,
                    audio: None,
                    cancel,
                    out: Box::new(move |ev| match ev {
                        LaneOut::Token(_) if id + 1 == lanes => stop.store(true, Ordering::Relaxed),
                        LaneOut::Done(d) => tx.send((id, d.report.unwrap())).unwrap(),
                        _ => {}
                    }),
                }
            })
            .collect();
        drop(tx);
        serve_lane_feed_with_prefix(
            &mut cluster,
            &mut NullDrafter,
            cfg,
            &mut StaticFeed { jobs },
            &mut prefix,
        )
        .unwrap();
        cluster.close_all().unwrap();
        let mut finished = vec![false; lanes];
        for (id, r) in rx {
            assert!(!std::mem::replace(&mut finished[id], true));
            assert_eq!(r.reused_tokens, 32);
            assert_eq!(r.host_tier.unwrap().tier, Tier::Host);
            let want = reply_alone(&prompt(id), 18);
            assert_eq!(r.stopped_by_cancel, id + 1 == lanes);
            if r.stopped_by_cancel {
                assert!(r.generated_tokens.len() < 18);
                assert!(want.starts_with(&r.generated_tokens));
            } else {
                assert_eq!(r.generated_tokens, want);
            }
        }
        assert!(finished.iter().all(|&x| x));
        let states = seen.at_close.lock().unwrap();
        assert_eq!(states[0].len(), lanes);
        assert!(states.iter().all(|s| s == &states[0]));
        assert_eq!(seen.copies.lock().unwrap().len(), ranks * lanes);
        let mut primes = seen.primes.lock().unwrap().clone();
        primes.sort();
        assert_eq!(
            primes,
            (0..lanes)
                .map(|id| (32, vec![prompt(id)[32]]))
                .collect::<Vec<_>>()
        );
        let s = cache.snapshot_stats();
        assert_eq!(
            (s.hits, s.misses, s.restored_tokens),
            (lanes as u64, 1, 32 * lanes as u64)
        );
        assert_eq!(s.restore_bytes, cache.stats().restore_bytes);
        assert_eq!(cache.stats().saves, 1);
        let mut other = base.clone();
        other[0] += 1;
        assert_eq!(cold(&other).reused_tokens, 0);
        assert_eq!(cache.stats().evictions, 1);
        assert_eq!(cold(&base).reused_tokens, 0);
        assert!(cache.stats().held_bytes <= cache.stats().budget_bytes);
    }
}

#[test]
fn cache_ram_rechecks_host_headroom_before_restoring_a_resident_entry() {
    static PRESSURE: AtomicBool = AtomicBool::new(false);
    let cache = Arc::new(SharedCache::on_host(4 << 20, 0, |_| {
        if PRESSURE.load(Ordering::Relaxed) {
            1
        } else {
            64 << 20
        }
    }));
    let run = || run_one(Some(&cache), 4, "model", CACHE_FMT_BF16, &[2; 48], 3, true);
    assert_eq!(run().0.reused_tokens, 0);
    let held = cache.stats().held_bytes;
    assert!(held > 0);
    PRESSURE.store(true, Ordering::Relaxed);
    let (uncached, seen) = run();
    PRESSURE.store(false, Ordering::Relaxed);
    assert_eq!(uncached.reused_tokens, 0);
    assert!(seen.copies.lock().unwrap().is_empty());
    assert_eq!(cache.stats().held_bytes, held);
    assert_eq!(run().0.reused_tokens, 32);
    let stats = cache.snapshot_stats();
    assert_eq!((stats.hits, stats.misses), (1, 2));
}

mod prompt_store;

#[test]
fn scheduler_checks_width_on_every_stage_before_admission() {
    use super::super::scheduler::{serve_lane_feed_with_prefix, StaticFeed};
    let (mut cluster, seen) = four_cards(fast(16, false, LaneSpread::Off, CACHE_FMT_BF16));
    cluster.members[2].spec.lanes = 15;
    let cfg = SchedulerConfig::for_cluster(16, MAX_CTX, TILE_ROWS, 4);
    let err = serve_lane_feed_with_prefix(
        &mut cluster,
        &mut NullDrafter,
        cfg,
        &mut StaticFeed {
            jobs: Default::default(),
        },
        &mut PrefixTracker::new(16, TILE_ROWS),
    )
    .unwrap_err();
    assert!(err.contains("16 lanes"));
    assert!(seen.order.lock().unwrap().is_empty());
    cluster.members[2].spec.lanes = 16;
    cluster.close_all().unwrap();
}
