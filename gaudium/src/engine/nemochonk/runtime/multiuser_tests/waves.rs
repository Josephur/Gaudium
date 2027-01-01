//! Steps that several users share, with prompts, cancellations and reused lanes between them.

use super::super::scheduler::{serve_lane_feed_with_prefix, PrefixTracker, StaticFeed};
use super::*;
use crate::engine::{FeedHead, LaneFeed, LaneView};
use std::collections::VecDeque;

fn setup(lanes: usize, sampled: bool, drafts: bool) -> Setup {
    Setup {
        wave_pack: true,
        synchronize_first_decode: true,
        packed: true,
        batched: drafts,
        sampled,
        ..fast(lanes, drafts, LaneSpread::On, CACHE_FMT_FP8)
    }
}

fn cohort(lanes: usize) -> Vec<User> {
    (0..lanes)
        .map(|i| {
            let mut u = user(i);
            u.prompt.truncate(7);
            u.max_new = 18;
            u
        })
        .collect()
}

#[test]
fn four_stage_wave_pack_balances_ready_cohorts_and_matches_k0() {
    for lanes in [1, 2, 3, 4, 5, 6, 7, 8, 12, 16] {
        for sampled in [false, true] {
            let users = cohort(lanes);
            let run_one = |drafts| {
                let cfg = setup(lanes, sampled, drafts);
                let out = run(cfg, &users);
                let depth = lanes.div_ceil(4).max(lanes.min(4));
                assert!((depth..=lanes.min(4)).contains(&out.stats.peak_wave_depth), "{cfg:?}");
                assert_eq!(out.stats.peak_decode_lanes, lanes);
                let traces = out.seen.waves.lock().unwrap();
                let mut first = Vec::with_capacity(depth);
                let mut cursor = 0usize;
                for rem in (1..=depth).rev() {
                    let take = (lanes - cursor).div_ceil(rem);
                    first.push((cursor..cursor + take).collect::<Vec<_>>());
                    cursor += take;
                }
                for rank in traces.iter() {
                    assert_eq!(rank, &traces[0]);
                    assert_eq!(&rank[..depth], &first, "{cfg:?}");
                }
                assert_eq!(
                    traces[0].iter().map(Vec::len).sum::<usize>(),
                    out.stats.total_decode_steps as usize
                );
                let rolled = *out.seen.rollbacks.lock().unwrap();
                assert!(rolled.iter().all(|&n| n == rolled[0]));
                if drafts && lanes > 1 {
                    assert!(rolled[0] > 0);
                    if lanes > 4 {
                        assert!(*out.seen.batched.lock().unwrap() > 0);
                    }
                }
                let end = out.seen.at_close.lock().unwrap();
                assert!(end.iter().all(|r| r.len() == lanes && r == &end[0]));
                for (tokens, result) in &out.replies {
                    assert_eq!(tokens.len(), 18);
                    assert_eq!(result.as_ref().unwrap().0 > 0, drafts);
                }
                out.replies.into_iter().map(|r| r.0).collect::<Vec<_>>()
            };
            let k0 = run_one(false);
            assert_eq!(k0, run_one(true));
            let single = run(
                Setup {
                    wave_pack: false,
                    packed: false,
                    ..setup(lanes, sampled, false)
                },
                &users,
            );
            for (reply, (expected, result)) in k0.iter().zip(single.replies) {
                assert!(result.is_ok());
                assert_eq!(reply, &expected);
            }
        }
    }
}

#[test]
fn wave_pack_mixed_prefill_cancellation_and_lane_reuse() {
    for lanes in [2, 4, 8, 16] {
        for sampled in [false, true] {
            let mut users = cohort(lanes + 1);
            users[0].leaves_after = Some(4);
            users[1].prompt.resize(2048, 7);
            for drafts in [false, true] {
                let cfg = Setup {
                    synchronize_first_decode: false,
                    ..setup(lanes, sampled, drafts)
                };
                let out = compare_schedule(cfg, &users, true);
                assert!((1..=4).contains(&out.stats.peak_wave_depth));
                assert!(out.stats.peak_decode_lanes <= lanes);
                let order = out.seen.order.lock().unwrap();
                let last_tile = order.iter().rposition(|&e| e == (1, true)).unwrap();
                assert!(order[..last_tile].contains(&(0, false)));
                assert!(out.replies[lanes].1.is_ok());
            }
        }
    }
}

#[derive(Default)]
struct Feed {
    jobs: VecDeque<LaneJob>,
    free: usize,
}

impl LaneFeed for Feed {
    fn head(&mut self, idle: bool) -> FeedHead {
        if !self.jobs.is_empty() {
            FeedHead::Job { exclusive: false }
        } else if idle {
            FeedHead::End
        } else {
            FeedHead::Empty
        }
    }
    fn take(&mut self) -> Option<LaneJob> {
        self.jobs.pop_front()
    }
    fn lanes(&mut self, view: &[LaneView]) {
        self.free = view.iter().filter(|v| v.state == "free").count();
    }
}

fn jobs(lanes: usize, done: &Arc<Mutex<Vec<(usize, bool)>>>) -> VecDeque<LaneJob> {
    cohort(lanes)
        .into_iter()
        .enumerate()
        .map(|(id, u)| {
            let done = done.clone();
            LaneJob {
                id: id as u64,
                prompt: u.prompt,
                params: GenParams {
                    max_new: 12,
                    stop_on_eos: false,
                    ..Default::default()
                },
                images: None,
                audio: None,
                cancel: Arc::default(),
                out: Box::new(move |event| {
                    if let LaneOut::Done(d) = event {
                        done.lock().unwrap().push((id, d.report.is_ok()));
                    }
                }),
            }
        })
        .collect()
}

#[test]
fn wave_pack_worker_failure_drains_every_rank_and_releases_all_lanes() {
    for rank in 0..4 {
        let lanes = 16;
        let (mut cluster, seen) = four_cards(setup(lanes, false, false));
        *seen.fail_step.lock().unwrap() = Some(rank);
        let mut cfg = SchedulerConfig::for_cluster(lanes, MAX_CTX, TILE_ROWS, 4);
        cfg.packed_step = true;
        cfg.wave_pack = true;
        cfg.synchronize_first_decode = true;
        let done = Arc::default();
        let mut feed = Feed {
            jobs: jobs(lanes, &done),
            free: 0,
        };
        let err = serve_lane_feed_with_prefix(
            &mut cluster,
            &mut NullDrafter,
            cfg,
            &mut feed,
            &mut PrefixTracker::new(lanes, TILE_ROWS),
        )
        .unwrap_err();
        assert!(!err.is_empty() && !cluster.is_healthy());
        assert_eq!(feed.free, lanes);
        assert!(feed.jobs.is_empty());
        let mut reports = done.lock().unwrap().clone();
        reports.sort();
        assert_eq!(
            reports,
            (0..lanes).map(|id| (id, false)).collect::<Vec<_>>()
        );
        assert!(seen
            .at_close
            .lock()
            .unwrap()
            .iter()
            .all(|r| r.len() == lanes));
        assert_eq!(seen.waves.lock().unwrap()[rank][0].len(), 4);
        cluster.close_all().unwrap();
    }
}

#[test]
fn wave_pack_default_and_single_rank_preserve_greedy_packing() {
    assert!(!SchedulerConfig::for_cluster(16, MAX_CTX, TILE_ROWS, 4).wave_pack);
    for ranks in [1, 4] {
        for enabled in [false, true] {
            let lanes = 4;
            let (mut cluster, seen) = cards::cards(setup(lanes, false, false), ranks);
            let mut cfg = SchedulerConfig::for_cluster(lanes, MAX_CTX, TILE_ROWS, ranks);
            cfg.packed_step = true;
            cfg.wave_pack = enabled;
            cfg.synchronize_first_decode = true;
            let done = Arc::default();
            let mut feed = StaticFeed {
                jobs: jobs(lanes, &done),
            };
            let stats = serve_lane_feed_with_prefix(
                &mut cluster,
                &mut NullDrafter,
                cfg,
                &mut feed,
                &mut PrefixTracker::new(lanes, TILE_ROWS),
            )
            .unwrap();
            cluster.close_all().unwrap();
            assert_eq!(done.lock().unwrap().len(), lanes);
            let changed = enabled && ranks > 1;
            assert_eq!(
                seen.waves.lock().unwrap()[0][0].len(),
                if changed { 1 } else { 4 }
            );
            assert_eq!(stats.peak_wave_depth, if changed { 4 } else { 0 });
        }
    }
}

#[test]
fn wave_pack_paces_batched_drafts_with_unsynchronized_arrivals() {
    for (lanes, spread) in [(4, LaneSpread::Off), (8, LaneSpread::Off), (16, LaneSpread::Off),
                            (8, LaneSpread::On), (16, LaneSpread::On)] {
        let cfg = Setup {
            synchronize_first_decode: false,
            spread,
            step_time: Duration::from_millis(2),
            draft_time: Duration::from_micros(200),
            ..setup(lanes, false, true)
        };
        let users = cohort(lanes);
        let out = compare_schedule(cfg, &users, false);
        // The original ungrouped clock still runs at four lanes. A larger
        // run can also become ungrouped when its last few users drain.
        if lanes == 4 || spread.is_on() {
            assert!(out.stats.paced_waits > 0, "lanes={lanes} {:?}", out.stats);
        }
        assert!((1..=4).contains(&out.stats.peak_wave_depth));
        assert_eq!(out.replies.len(), lanes);
        eprintln!(
            "B={lanes} asynchronous MTP peak_wave_depth={} peak_decode_lanes={} paced_waits={}",
            out.stats.peak_wave_depth, out.stats.peak_decode_lanes, out.stats.paced_waits
        );
    }
}

/// Keep the server width and context split fixed while the number of callers
/// changes. Distinct histories produce different numbers of accepted drafts.
#[test]
fn sixteen_slot_decode_cache_parity_across_wave_modes() {
    for ranks in [1, 4] {
        for wave in [false, true] {
            for active in [4, 8, 16] {
                for seeded in [false, true] {
                    let mut reference = None;
                    for k in [0, 3] {
                        let setup = Setup {
                            step_time: Duration::ZERO, draft_time: Duration::ZERO, tile_rows: 1024,
                            ..fast(16, true, LaneSpread::Off, CACHE_FMT_FP8)
                        };
                        let (mut cluster, seen) = cards::cards(setup, ranks);
                        let mut cfg = SchedulerConfig::for_cluster(16, 4096, 1024, ranks)
                            .with_builtin_mtp(3, 0);
                        cfg.packed_step = true;
                        cfg.batched_draft = true;
                        cfg.wave_pack = wave;
                        cfg.synchronize_first_decode = true;
                        cfg.vocab_size = cards::VOCAB as usize;
                        let (tx, rx) = std::sync::mpsc::channel();
                        let jobs = (0..active).map(|id| {
                            let tx = tx.clone();
                            LaneJob {
                                id,
                                prompt: (0..1200).map(|i| 2 + ((i + id) % 60) as i32).collect(),
                                params: GenParams {
                                    spec_k: Some(k), seed: 42000 + id, max_new: 192,
                                    temperature: if seeded { 0.7 } else { 0.0 },
                                    stop_on_eos: false, cache_prompt: false, ..Default::default()
                                },
                                images: None, audio: None, cancel: Arc::default(),
                                out: Box::new(move |event| {
                                    if let LaneOut::Done(done) = event {
                                        tx.send((id, done.report.unwrap().generated_tokens)).unwrap();
                                    }
                                }),
                            }
                        }).collect();
                        serve_pipelined(&mut cluster, &mut NullDrafter, cfg, jobs).unwrap();
                        cluster.close_all().unwrap();
                        drop(tx);
                        let replies = rx.into_iter().collect::<std::collections::BTreeMap<_, _>>();
                        assert_eq!(replies.len(), active as usize);
                        assert!(replies.values().all(|tokens| tokens.len() == 192));
                        assert_eq!(reference.get_or_insert_with(|| replies.clone()), &replies);
                        let waves = seen.waves.lock().unwrap();
                        assert!(waves[..ranks].iter().all(|steps| steps == &waves[0]));
                        if active > 4 {
                            // No new combinations occur until the first lane retires.
                            let rounds = if k == 0 { 191 } else { 47 };
                            let groups = if wave && ranks > 1 {
                                (active as usize).div_ceil(4).max((active as usize).min(ranks))
                            } else {
                                active as usize / 4
                            };
                            let width = active as usize / groups;
                            let prefix = &waves[0][..rounds * groups];
                            let keys = prefix.iter().collect::<std::collections::BTreeSet<_>>();
                            assert_eq!(keys.len(), groups, "ranks={ranks} wave={wave} B={active} K={k}");
                            assert!(keys.iter().all(|g| g.len() == width));
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn prefill_interleave_honors_wave_pack_opt_out_on_four_stages() {
    let mut reference = None;
    for wave_pack in [false, true] {
        let setup = Setup {
            step_time: Duration::ZERO,
            draft_time: Duration::ZERO,
            tile_rows: 1024,
            ..fast(8, true, LaneSpread::Off, CACHE_FMT_FP8)
        };
        let (mut cluster, seen) = cards::cards(setup, 4);
        let mut cfg = SchedulerConfig::for_cluster(8, 4096, 1024, 4).with_builtin_mtp(3, 0);
        cfg.packed_step = true;
        cfg.batched_draft = true;
        cfg.prefill_interleave = true;
        cfg.wave_pack = wave_pack;
        cfg.synchronize_first_decode = true;
        cfg.vocab_size = cards::VOCAB as usize;
        let (tx, rx) = std::sync::mpsc::channel();
        let jobs = (0..8u64)
            .map(|id| {
                let tx = tx.clone();
                LaneJob {
                    id,
                    prompt: (0..1200).map(|i| 2 + ((i + id) % 60) as i32).collect(),
                    params: GenParams {
                        spec_k: Some(0),
                        seed: 51000 + id,
                        max_new: 16,
                        temperature: 0.0,
                        stop_on_eos: false,
                        cache_prompt: false,
                        ..Default::default()
                    },
                    images: None,
                    audio: None,
                    cancel: Arc::default(),
                    out: Box::new(move |event| {
                        if let LaneOut::Done(done) = event {
                            tx.send((id, done.report.unwrap().generated_tokens)).unwrap();
                        }
                    }),
                }
            })
            .collect();
        serve_pipelined(&mut cluster, &mut NullDrafter, cfg, jobs).unwrap();
        cluster.close_all().unwrap();
        drop(tx);
        let replies = rx.into_iter().collect::<std::collections::BTreeMap<_, _>>();
        assert_eq!(replies.len(), 8);
        assert_eq!(reference.get_or_insert_with(|| replies.clone()), &replies);
        let waves = seen.waves.lock().unwrap();
        assert!(waves[..4].iter().all(|steps| steps == &waves[0]));
        let want_width = if wave_pack { 2 } else { 4 };
        let want_groups = 8 / want_width;
        let first_round: std::collections::BTreeSet<_> = waves[0][..want_groups].iter().collect();
        assert_eq!(first_round.len(), want_groups, "wave_pack={wave_pack} trace={:?}", &waves[0][..want_groups]);
        assert!(first_round.iter().all(|g| g.len() == want_width), "wave_pack={wave_pack} groups={first_round:?}");
    }
}

#[test]
fn wide_uniform_mtp_draft_batches_exceed_four_lanes_without_packed_steps() {
    let setup = Setup {
        step_time: Duration::ZERO,
        draft_time: Duration::ZERO,
        tile_rows: 1024,
        ..fast(6, true, LaneSpread::Off, CACHE_FMT_FP8)
    };
    let (mut cluster, seen) = cards::cards(setup, 4);
    let mut cfg = SchedulerConfig::for_cluster(6, 4096, 1024, 4).with_builtin_mtp(3, 0);
    cfg.packed_step = false;
    cfg.batched_draft = true;
    cfg.wave_pack = true;
    cfg.synchronize_first_decode = true;
    cfg.vocab_size = cards::VOCAB as usize;
    let prompts: Vec<Vec<i32>> = (0..6u64)
        .map(|id| (0..1200).map(|i| 2 + ((i + id) % 60) as i32).collect())
        .collect();
    let expected: std::collections::BTreeMap<u64, Vec<i32>> = prompts
        .iter()
        .enumerate()
        .map(|(id, p)| (id as u64, cards::reply_alone(p, 16)))
        .collect();
    let (tx, rx) = std::sync::mpsc::channel();
    let jobs = prompts
        .into_iter()
        .enumerate()
        .map(|(id, prompt)| {
            let id = id as u64;
            let tx = tx.clone();
            LaneJob {
                id,
                prompt,
                params: GenParams {
                    spec_k: Some(3),
                    seed: 52000 + id,
                    max_new: 16,
                    temperature: 0.0,
                    stop_on_eos: false,
                    cache_prompt: false,
                    ..Default::default()
                },
                images: None,
                audio: None,
                cancel: Arc::default(),
                out: Box::new(move |event| {
                    if let LaneOut::Done(done) = event {
                        tx.send((id, done.report.unwrap().generated_tokens)).unwrap();
                    }
                }),
            }
        })
        .collect();
    serve_pipelined(&mut cluster, &mut NullDrafter, cfg, jobs).unwrap();
    cluster.close_all().unwrap();
    drop(tx);
    let replies = rx.into_iter().collect::<std::collections::BTreeMap<_, _>>();
    assert_eq!(replies, expected);
    let groups = seen.draft_groups.lock().unwrap();
    assert!(
        groups.iter().any(|g| g.len() >= 5),
        "expected a real worker MtpDraftBatch with >= 5 uniform lanes, saw {groups:?}"
    );
}
