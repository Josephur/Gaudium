//! Several users at once on a pipeline of four cards: every user gets the reply it gets alone,
//! whatever the others do, with and without drafts from the last card, with and without
//! `GAUDIUM_LANE_SPREAD`.
//!
//! The cards here keep the text of every lane and refuse what a real card would get wrong in
//! silence: a step that does not start where its lane ends, a row of another lane or position in
//! the residual stream, a lane whose text differs from the same lane on the card before, drafts
//! asked before the lane's last step ran, a lane beyond its slot.

mod cards;
mod continuous_tests;
mod host;
mod lookup;
mod waves;

use super::drafter::{DrafterKind, NullDrafter, DEFAULT_MTP_DEPTH};
use super::engine::{plan_from_spec_with_formats, NEMOCHONK_TILE_ROWS};
use super::scheduler::{serve_pipelined, ScheduleStats, SchedulerConfig};
use crate::engine::multi_card::lane_spread::LaneSpread;
use crate::engine::multi_card::pci::parse_pci_list;
use crate::engine::multi_card::placement::{CardBudget, CardStagePlan};
use crate::engine::multi_card::transport::TransportConfig;
use crate::engine::multi_card::worker::{CACHE_FMT_BF16, CACHE_FMT_FP8};
use crate::engine::nemochonk::spec::{IndexerCacheFormat, KvCacheFormat};
use crate::engine::{GenParams, LaneJob, LaneOut};
use cards::{four_cards, reply_alone, Seen, Setup, CARDS, MAX_CTX, TILE_ROWS};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// One user: its prompt, how many tokens it asks for, and after how many it leaves, if early.
#[derive(Clone, Debug)]
struct User {
    prompt: Vec<i32>,
    max_new: usize,
    leaves_after: Option<usize>,
}

fn user(n: usize) -> User {
    // Prompts of different lengths, one of them longer than a tile.
    let len = [3, 21, 5, 9, 2, 17, 4, 11][n % 8] + n / 8;
    User { prompt: (0..len).map(|i| 2 + ((7 * n + 3 * i) % 60) as i32).collect(), max_new: 14 + n % 5, leaves_after: None }
}

struct Outcome {
    persistence: super::scheduler::host::PersistenceStats,
    stats: ScheduleStats,
    reused: Vec<u64>,
    wall: Duration,
    /// Per user: its tokens, and how its request ended (the drafts it saw checked and kept).
    replies: Vec<(Vec<i32>, Result<(u64, u64), String>)>,
    /// Per user: when its first token came and when its request ended, from the start of the run.
    times: Vec<(Duration, Duration)>,
    seen: Arc<Seen>,
}

fn run(setup: Setup, users: &[User]) -> Outcome {
    run_schedule(setup, users, false)
}

fn run_schedule(setup: Setup, users: &[User], fair: bool) -> Outcome {
    run_cached(setup, users, fair, None, None, false)
}

fn run_cached(
    setup: Setup, users: &[User], fair: bool,
    cache: Option<&Arc<crate::cache_ram::SharedCache>>,
    disk: Option<&crate::prompt_store::Config>, boundaries: bool,
) -> Outcome {
    run_with_capture_cancel(setup, users, fair, cache, disk, boundaries, None)
}

fn run_with_capture_cancel(
    setup: Setup, users: &[User], fair: bool,
    cache: Option<&Arc<crate::cache_ram::SharedCache>>,
    disk: Option<&crate::prompt_store::Config>, boundaries: bool,
    cancel_rank: Option<usize>,
) -> Outcome {
    let (mut cluster, seen) = four_cards(setup);
    let mut cfg = SchedulerConfig::for_cluster(setup.lanes, MAX_CTX, setup.tile_rows, 4)
        .with_adaptive_depth(false)
        .with_lane_spread(setup.spread.is_on());
    cfg.fair_prefill = fair;
    cfg.prefix_checkpoints = boundaries;
    let cached = cache.is_some() || disk.is_some();
    let reused = Arc::new(Mutex::new(vec![0; users.len()]));
    cfg.packed_step = setup.packed;
    cfg.wave_pack = setup.wave_pack;
    cfg.synchronize_first_decode = setup.synchronize_first_decode;
    cfg.batched_draft = setup.batched;
    cfg.vocab_size = cards::VOCAB as usize;
    if setup.drafts {
        cfg = cfg.with_builtin_mtp(3, 0);
    }
    let got: Vec<_> = users.iter().map(|_| (Arc::new(Mutex::new(Vec::new())), Arc::new(Mutex::new(None)))).collect();
    let times: Vec<_> = users.iter().map(|_| Arc::new(Mutex::new((Duration::ZERO, Duration::ZERO)))).collect();
    let t0 = std::time::Instant::now();
    let jobs: Vec<_> = users
        .iter()
        .zip(got.iter().zip(&times))
        .enumerate()
        .map(|(id, (u, ((tokens, end), times)))| {
            let (tokens, end, leaves_after) = (Arc::clone(tokens), Arc::clone(end), u.leaves_after);
            let times = Arc::clone(times);
            let cancel = Arc::new(AtomicBool::new(false));
            let leave = Arc::clone(&cancel);
            let reused = reused.clone();
            LaneJob {
                id: id as u64,
                prompt: u.prompt.clone(),
                params: GenParams {
                    max_new: u.max_new as u64,
                    cache_prompt: cached || GenParams::default().cache_prompt,
                    stop_on_eos: false,
                    seed: 1234 + id as u64,
                    temperature: if setup.sampled { 0.85 } else { 0.0 },
                    spec_k: (setup.drafts && (setup.batched || setup.packed)).then_some(3),
                    ..GenParams::default()
                },
                images: None,
                audio: None,
                cancel,
                out: Box::new(move |ev| match ev {
                    LaneOut::PromptCached(n) => reused.lock().unwrap()[id] = n,
                    LaneOut::Token(t) => {
                        let mut all = tokens.lock().unwrap();
                        if all.is_empty() {
                            times.lock().unwrap().0 = t0.elapsed();
                            // Model a slow streaming consumer. Other cards can finish work
                            // while the scheduler delivers this first token.
                            if (setup.batched || setup.packed) && setup.tile_rows == TILE_ROWS {
                                std::thread::sleep(Duration::from_millis(5));
                            }
                        }
                        all.push(t);
                        if leaves_after.is_some_and(|n| all.len() >= n) {
                            leave.store(true, Ordering::Relaxed);
                        }
                    }
                    LaneOut::Done(d) => {
                        times.lock().unwrap().1 = t0.elapsed();
                        *end.lock().unwrap() = Some(d.report.map(|r| (r.drafted, r.draft_accepted)));
                    }
                    _ => {}
                }),
            }
        })
        .collect();
    if let Some(rank) = cancel_rank {
        *seen.prefix_fault.lock().unwrap() = Some(cards::PrefixFault {
            rank, upload: false, cancel: Some(jobs[0].cancel.clone()),
            short_frame: false,
        });
    }
    let mut persistence = Default::default();
    let stats = if cached {
        use super::scheduler::{host::Host, serve_lane_feed_with_prefix, PrefixTracker, StaticFeed};
        use crate::engine::nemochonk::cards::stage_loader::StageFormats;
        let mut prefix = PrefixTracker::new(setup.lanes, setup.tile_rows);
        prefix.host = Some(Host::new(cache.cloned(), disk, "weights", StageFormats::BF16, &cluster));
        let mut feed = StaticFeed { jobs: jobs.into() };
        let stats = serve_lane_feed_with_prefix(&mut cluster, &mut NullDrafter, cfg, &mut feed, &mut prefix).unwrap();
        let host = prefix.host.as_ref().unwrap();
        let counts = disk.map(|_| host.test_io().0);
        persistence = host.persistence_stats();
        drop(prefix); // Join the writer before sampling disk counters.
        if let Some(counts) = counts {
            persistence = *counts.lock().unwrap();
        }
        stats
    } else {
        serve_pipelined(&mut cluster, &mut NullDrafter, cfg, jobs).unwrap()
    };
    let wall = t0.elapsed();
    cluster.close_all().unwrap();
    let replies = got
        .iter()
        .map(|(tokens, end)| (tokens.lock().unwrap().clone(), end.lock().unwrap().take().expect("every request ends")))
        .collect();
    let times = times.iter().map(|t| *t.lock().unwrap()).collect();
    let reused = reused.lock().unwrap().clone();
    Outcome { stats, wall, replies, times, seen, reused, persistence }
}

/// Every user got what it gets alone, and the four cards agree on every lane at the end.
// TODO(proof #1217): what enters the pipeline for a lane leaves it on every card: at the
// end all cards hold the same text for every lane.
fn check(setup: Setup, users: &[User], out: &Outcome) {
    let (mut drafted, mut kept) = (0, 0);
    for (n, (u, (tokens, end))) in users.iter().zip(&out.replies).enumerate() {
        let alone = reply_alone(&u.prompt, u.max_new);
        match u.leaves_after {
            None => assert_eq!(tokens, &alone, "user {n} of {setup:?}"),
            Some(after) => {
                assert!(tokens.len() >= after && tokens.len() < u.max_new, "user {n} left after {after}: {tokens:?}");
                assert_eq!(tokens[..], alone[..tokens.len()], "user {n} of {setup:?}");
            }
        }
        let (d, k) = end.clone().unwrap_or_else(|e| panic!("user {n} of {setup:?}: {e}"));
        drafted += d;
        kept += k;
    }
    if setup.drafts {
        assert!(kept > 0 && kept < drafted, "drafts are kept and thrown away: {kept} of {drafted}");
    } else {
        assert_eq!((drafted, kept), (0, 0));
    }
    let at_close = out.seen.at_close.lock().unwrap();
    assert_eq!(at_close.len(), 4);
    for card in at_close.iter() {
        assert_eq!(card.len(), setup.lanes);
        assert_eq!(card, &at_close[0], "the cards differ on a lane at the end");
    }
    let token_bytes = if setup.kv_tag == CACHE_FMT_FP8 { 528 } else { 1_024 };
    let peak = *out.seen.peak_lane_bytes.lock().unwrap();
    assert!(peak > 0 && peak <= MAX_CTX * token_bytes, "a lane held {peak} bytes");
    if !(setup.spread.is_on() && setup.drafts) {
        assert_eq!(out.stats.paced_waits, 0, "only drafted steps are held, and only with the switch: {:?}", out.stats);
    }
}

fn fast(lanes: usize, drafts: bool, spread: LaneSpread, kv_tag: u8) -> Setup {
    let (step_time, draft_time) = (Duration::from_micros(150), Duration::from_micros(100));
    Setup {
        lanes, drafts, spread, kv_tag, step_time, draft_time, measured: false,
        packed: false, batched: false, sampled: false, tile_rows: TILE_ROWS,
        wave_pack: false, synchronize_first_decode: false,
    }
}

fn compare_replies(setup: Setup, users: &[User]) -> Outcome {
    compare_schedule(setup, users, false)
}

fn compare_schedule(setup: Setup, users: &[User], fair: bool) -> Outcome {
    let reference = run(Setup { drafts: false, packed: false, batched: false, ..setup }, users);
    let out = run_schedule(setup, users, fair);
    for (id, ((got, result), (want, baseline))) in out.replies.iter().zip(&reference.replies).enumerate() {
        assert!(result.is_ok() && baseline.is_ok(), "{result:?} {baseline:?}");
        if let Some(n) = users[id].leaves_after {
            assert!(got.len() >= n && got.len() < users[id].max_new);
            assert_eq!(&got[..n], &want[..n]);
        } else {
            assert_eq!(got, want, "user {id} of {setup:?}");
            assert_eq!(got.len(), users[id].max_new);
        }
    }
    let end = out.seen.at_close.lock().unwrap();
    assert!(end.iter().all(|card| card == &end[0]));
    drop(end);
    out
}

/// [`compare_replies`] until steps and drafts of different users met as often as `setup` groups them.
///
/// Whether two users are ready at the same moment depends on the machine, so one run may group
/// nothing. Every run compares all replies, and no run may group what the setup keeps apart.
fn compare_grouped(setup: Setup, users: &[User]) -> Outcome {
    let wanted = [setup.packed && setup.lanes > 1, setup.batched && setup.lanes > 1];
    for _ in 0..20 {
        let out = compare_replies(setup, users);
        let met = [out.seen.packed.lock().unwrap()[0] > 0, *out.seen.batched.lock().unwrap() > 0];
        assert!(met[0] <= wanted[0] && met[1] <= wanted[1], "{met:?} in {setup:?}");
        if met == wanted {
            return out;
        }
    }
    panic!("no two users met in 20 runs: {setup:?}");
}

#[test]
fn packed_drafts_match_greedy_and_seeded_single_steps_through_cancellation_and_reuse() {
    for lanes in 1..=8 {
        for sampled in [false, true] {
            let setup = Setup {
                packed: true, batched: true, sampled,
                ..fast(lanes, true, LaneSpread::On, CACHE_FMT_FP8)
            };
            let mut users: Vec<_> = (0..=lanes).map(user).collect();
            for u in &mut users {
                u.prompt.truncate(TILE_ROWS as usize);
                u.max_new = 24;
            }
            users[0].leaves_after = Some(5);
            let out = compare_grouped(setup, &users);
            let steps = out.seen.packed.lock().unwrap();
            assert!(steps.iter().all(|&n| n == steps[0]));
            if !sampled {
                check(setup, &users, &out);
            } else {
                assert!(out.replies.iter().enumerate().any(|(i, (tokens, _))|
                    *tokens != reply_alone(&users[i].prompt, tokens.len())));
            }
        }
    }
}

#[test]
fn independent_batch_switches_only_group_the_requested_work() {
    for (packed, batched) in [(true, false), (false, true)] {
        let setup = Setup { packed, batched, ..fast(4, batched, LaneSpread::On, CACHE_FMT_BF16) };
        let users: Vec<_> = (0..4).map(|id| {
            let mut u = user(id);
            u.prompt.truncate(8);
            u
        }).collect();
        compare_grouped(setup, &users);
    }
}

#[test]
fn fair_prefill_rotates_long_prompts_and_decodes_before_128k_finishes() {
    assert!(!SchedulerConfig::for_cluster(8, MAX_CTX, 1024, 4).fair_prefill);
    for lanes in 2..=8 {
        for sampled in [false, true] {
            let setup = Setup {
                packed: true, batched: true, sampled, tile_rows: 1024,
                step_time: Duration::ZERO, draft_time: Duration::ZERO,
                ..fast(lanes, true, LaneSpread::On, CACHE_FMT_FP8)
            };
            let users: Vec<_> = (0..lanes).map(|id| {
                let mut u = user(id);
                let len = if id == 0 { 131_072 } else if id == 1 { 5 } else { 8192 };
                u.prompt = u.prompt.iter().copied().cycle().take(len).collect();
                u
            }).collect();
            let out = compare_schedule(setup, &users, true);
            let order = out.seen.order.lock().unwrap();
            let tiles: Vec<_> = order.iter().filter_map(|&(lane, tile)| tile.then_some(lane)).collect();
            let expected: Vec<_> = (0..8).flat_map(|round|
                (0..lanes).filter(move |&lane| round == 0 || lane != 1)
            ).collect();
            assert!(tiles.starts_with(&expected), "unfair tile order {tiles:?}");
            assert_eq!(tiles.len(), 128 + 1 + (lanes - 2) * 8);
            let last_long = order.iter().rposition(|&event| event == (0, true)).unwrap();
            for lane in 1..lanes {
                assert!(order[..last_long].contains(&(lane, false)), "lane {lane} waited for the whole prompt");
            }
        }
    }
}

#[test]
fn mixed_8k_and_256k_contexts_match_k0_on_four_stages() {
    for lanes in [2, 4, 8] {
        let setup = Setup {
            packed: true, batched: true, sampled: lanes == 4, tile_rows: 1024,
            step_time: Duration::ZERO, draft_time: Duration::ZERO,
            ..fast(lanes, true, LaneSpread::On, CACHE_FMT_BF16)
        };
        let mut users: Vec<_> = (0..lanes).map(user).collect();
        for (id, u) in users.iter_mut().enumerate() {
            u.prompt = u.prompt.iter().copied().cycle().take(if id == 0 { 262_144 } else { 8192 }).collect();
        }
        let out = compare_replies(setup, &users);
        assert!(*out.seen.peak_lane_bytes.lock().unwrap() >= 262_144 * 1024);
    }
}

#[test]
fn two_four_and_eight_users_each_get_the_reply_they_get_alone() {
    for (lanes, kv_tag) in [(2, CACHE_FMT_BF16), (4, CACHE_FMT_FP8), (4, CACHE_FMT_BF16), (8, CACHE_FMT_FP8), (8, CACHE_FMT_BF16)] {
        for drafts in [false, true] {
            for spread in [LaneSpread::Off, LaneSpread::On] {
                let setup = fast(lanes, drafts, spread, kv_tag);
                let users: Vec<User> = (0..lanes).map(user).collect();
                let out = run(setup, &users);
                check(setup, &users, &out);
                // All four cards had work at once: four steps in the pipeline, or as many as users.
                assert!(out.stats.peak_pipeline_depth >= lanes.min(4), "{setup:?}: {:?}", out.stats);
                if !drafts {
                    let steps: usize = users.iter().map(|u| u.max_new - 1).sum();
                    assert_eq!(out.stats.total_decode_steps, steps as u64, "{setup:?}");
                }
            }
        }
    }
}

#[test]
fn more_users_than_lanes_and_one_who_leaves_do_not_touch_the_others() {
    for drafts in [false, true] {
        for spread in [LaneSpread::Off, LaneSpread::On] {
            let setup = fast(4, drafts, spread, CACHE_FMT_BF16);
            // Eleven users for four lanes: seven wait, and each takes the lane another one used.
            let mut users: Vec<User> = (0..11).map(user).collect();
            users[1].leaves_after = Some(3);
            users[6].leaves_after = Some(1);
            users[2].max_new = 40;
            let out = run(setup, &users);
            check(setup, &users, &out);
        }
    }
}

#[test]
fn drafted_steps_of_several_users_enter_apart_and_the_replies_stay() {
    // More users than last-card cycles fit into one round of the pipeline: some must wait.
    for lanes in [4, 8] {
        let slow = |spread| Setup {
            step_time: Duration::from_millis(2),
            draft_time: Duration::from_micros(200),
            ..fast(lanes, true, spread, CACHE_FMT_BF16)
        };
        let mut users: Vec<User> = (0..lanes).map(user).collect();
        users.iter_mut().for_each(|u| u.max_new = 30);
        let on = run(slow(LaneSpread::On), &users);
        check(slow(LaneSpread::On), &users, &on);
        assert!(on.stats.paced_waits > 0, "no drafted step was held: {:?}", on.stats);
        let off = run(slow(LaneSpread::Off), &users);
        check(slow(LaneSpread::Off), &users, &off);
        let tokens = |o: &Outcome| o.replies.iter().map(|(t, _)| t.clone()).collect::<Vec<_>>();
        assert_eq!(tokens(&on), tokens(&off));
    }
}

/// Five users write and keep the last card busy without a pause; the sixth still has the second
/// tile of its prompt to read. With the switch it gets its turn there after a few steps.
#[test]
fn a_new_prompt_is_read_while_other_users_keep_the_last_card_busy() {
    let users: Vec<User> = (0..6).map(|n| User { max_new: 24, ..user(n) }).collect();
    assert!(users[5].prompt.len() > TILE_ROWS as usize && users.iter().take(5).all(|u| u.prompt.len() <= TILE_ROWS as usize + 5));
    let setup = Setup { measured: true, ..fast(6, false, LaneSpread::On, CACHE_FMT_BF16) };
    let out = run(setup, &users);
    check(setup, &users, &out);
    let first_of_the_sixth = out.times[5].0;
    let others_end = out.times[..5].iter().map(|t| t.1).min().unwrap();
    // Without the switch it comes when the others are done (see the replay table).
    assert!(
        first_of_the_sixth < others_end / 2,
        "the sixth user's first token came after {first_of_the_sixth:?}, the first of the others ended after {others_end:?}"
    );
}

#[test]
fn more_than_sixteen_users_match_single_user_replies_with_and_without_drafts() {
    for lanes in [20usize, 24] {
        for drafts in [false, true] {
            let setup = Setup {
                packed: true,
                batched: drafts,
                ..fast(lanes, drafts, LaneSpread::Off, CACHE_FMT_FP8)
            };
            let users: Vec<User> = (0..lanes)
                .map(|id| {
                    let mut u = user(id);
                    u.prompt.truncate(TILE_ROWS as usize);
                    u.max_new = 18;
                    u
                })
                .collect();
            let out = run(setup, &users);
            check(setup, &users, &out);
            let waves = out.seen.waves.lock().unwrap();
            for rank in &waves[..4] {
                let seen_lanes: std::collections::BTreeSet<_> = rank.iter().flatten().copied().collect();
                assert_eq!(seen_lanes.len(), lanes);
                if !drafts {
                    // K=0 waves pack up to 6 lanes per wave on 4 stages at N=24 without a 4-lane cap.
                    assert!(rank.iter().any(|w| w.len() > 4), "expected >4-lane K=0 wave for N={lanes}: {rank:?}");
                }
            }
            if drafts {
                assert!(*out.seen.batched.lock().unwrap() > 0);
            }
        }
    }
}

#[test]
fn one_user_alone_is_never_held() {
    let setup = fast(4, true, LaneSpread::On, CACHE_FMT_FP8);
    let users = [User { max_new: 40, ..user(3) }];
    let out = run(setup, &users);
    assert_eq!(out.stats.paced_waits, 0, "{:?}", out.stats);
    assert_eq!(out.replies[0].0, reply_alone(&users[0].prompt, 40));
}

/// The lanes' slots on the four cards of Flash: the bytes of the caches grow by the same amount
/// with every lane, and a context that does not fit is refused with numbers before a card opens.
// TODO(proof #1217): the cache bytes of `lanes` lanes are `lanes` times those of one, on
// every card, and no card's plan exceeds what it can use.
#[test]
fn up_to_sixteen_users_on_four_stages_are_planned_or_refused_with_numbers() {
    let flash = crate::engine::nemochonk::spec::tests::flash_spec_for_tests();
    let budgets = || parse_pci_list(CARDS).unwrap().into_iter().map(CardBudget::test_hl225).collect::<Vec<_>>();
    let plan = |ctx: u64, lanes: usize, kv: KvCacheFormat, idx: IndexerCacheFormat| {
        plan_from_spec_with_formats(
            &flash,
            CARDS,
            ctx,
            lanes,
            NEMOCHONK_TILE_ROWS,
            false,
            DrafterKind::BuiltInMtp { depth: DEFAULT_MTP_DEPTH },
            Some(kv),
            Some(idx),
            &TransportConfig::default(),
            Some(budgets()),
        )
    };
    let formats = [
        ("BF16", KvCacheFormat::Bf16, IndexerCacheFormat::Bf16),
        ("FP8", KvCacheFormat::Fp8Group128F32Scale, IndexerCacheFormat::Fp8Group128),
    ];
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    println!("format    ctx lanes | caches GiB (all cards) | planned GiB per card | free GiB per card");
    for (name, kv, idx) in formats {
        for ctx in [8_192u64, 32_768, 131_072, 262_144, 1_048_576] {
            let one = plan(ctx, 1, kv, idx).unwrap().placement;
            if ctx == 8192 {
                assert_eq!(plan(ctx, 16, kv, idx).unwrap().placement.lanes, 16);
                assert_eq!(plan(ctx, 20, kv, idx).unwrap().placement.lanes, 20);
                assert_eq!(plan(ctx, 32, kv, idx).unwrap().placement.lanes, 32);
            }
            if ctx == MAX_CTX && name == "BF16" {
                let why = plan(ctx, 16, kv, idx).unwrap_err();
                assert!(why.contains("bytes needed") && why.contains("requested lanes=16") && why.contains("largest fitting lower width="), "{why}");
                let why_big = plan(ctx, 200, kv, idx).unwrap_err();
                assert!(why_big.contains("requested lanes=200") && why_big.contains("largest fitting lower width="), "{why_big}");
            }
            for lanes in [1usize, 2, 4, 8, 9, 12, 16, 20, 24, 32] {
                let p = match plan(ctx, lanes, kv, idx) {
                    Ok(p) => p.placement,
                    Err(e) => {
                        assert!(e.contains("GiB") || e.contains("bytes"), "a refusal names its numbers: {e}");
                        println!("{name:<5} {ctx:>7} {lanes:>5} | refused: {e}");
                        continue;
                    }
                };
                assert_eq!((p.lanes, p.stages.len()), (lanes, 4));
                for (s, s1) in p.stages.iter().zip(&one.stages) {
                    assert_eq!(s.kv_cache_bytes, lanes as u64 * s1.kv_cache_bytes, "{name} {ctx} x{lanes} card {}", s.rank);
                    assert!(s.total_hbm_bytes <= s.usable_hbm_bytes, "{name} {ctx} x{lanes} card {}", s.rank);
                    assert_eq!((s.block_start, s.block_end), (s1.block_start, s1.block_end), "lanes move no block");
                }
                let caches: u64 = p.stages.iter().map(|s| s.kv_cache_bytes + s.state_bytes).sum();
                let per = |f: &dyn Fn(&CardStagePlan) -> u64| {
                    p.stages.iter().map(|s| format!("{:.1}", gib(f(s)))).collect::<Vec<_>>().join("/")
                };
                println!(
                    "{name:<5} {ctx:>7} {lanes:>5} | {:>8.2} | {} | {}",
                    gib(caches),
                    per(&|s| s.total_hbm_bytes),
                    per(&|s| s.headroom_bytes())
                );
            }
        }
        // FP8 caches are smaller than BF16 ones for the same users.
        let bytes = |kv, idx| plan(131_072, 8, kv, idx).unwrap().placement.stages.iter().map(|s| s.kv_cache_bytes).sum::<u64>();
        assert!(bytes(formats[1].1, formats[1].2) < bytes(formats[0].1, formats[0].2));
    }
}

/// A table, not a check of speed: the scheduler and the card workers as they are, on host cards
/// that sleep the times measured on the real ones with one user. It tells what the order of the
/// commands alone is worth if a card is as fast beside working neighbours as it was alone.
#[test]
#[ignore = "prints a timing table for a minute or two; opens no card"]
fn replay_of_the_measured_card_times_with_one_to_eight_users() {
    println!("users drafts | off: s  steps/s  tok/s  last first token s | on: s  steps/s  tok/s  last first token s  waits | on against off");
    for drafts in [true, false] {
        for lanes in [1usize, 2, 3, 4, 6, 8] {
            let mut users: Vec<User> = (0..lanes).map(user).collect();
            users.iter_mut().for_each(|u| u.max_new = 120);
            let tokens = (lanes * 120) as f64;
            let arm = |spread| {
                let setup = Setup { measured: true, ..fast(lanes, drafts, spread, CACHE_FMT_BF16) };
                let out = run(setup, &users);
                check(setup, &users, &out);
                out
            };
            let (off, on) = (arm(LaneSpread::Off), arm(LaneSpread::On));
            assert_eq!(off.stats.total_decode_steps, on.stats.total_decode_steps, "the same work in both");
            let (steps, s_off, s_on) = (off.stats.total_decode_steps as f64, off.wall.as_secs_f64(), on.wall.as_secs_f64());
            let last_first = |o: &Outcome| o.times.iter().map(|t| t.0.as_secs_f64()).fold(0.0, f64::max);
            println!(
                "{lanes:>5} {:>6} | {s_off:>6.2} {:>7.1} {:>6.1} {:>6.2} | {s_on:>6.2} {:>7.1} {:>6.1} {:>6.2} {:>5} | {:+.1} %",
                if drafts { "3" } else { "none" },
                steps / s_off,
                tokens / s_off,
                last_first(&off),
                steps / s_on,
                tokens / s_on,
                last_first(&on),
                on.stats.paced_waits,
                100.0 * (s_off / s_on - 1.0)
            );
        }
    }
}

/// HTTP tests use the same in-process workers and protocol as the parity suite.
pub(crate) struct HttpTrace(Arc<Seen>);

impl HttpTrace {
    pub(crate) fn encoded(&self) -> Vec<(usize, u16)> {
        self.0.encoded.lock().unwrap().clone()
    }

    pub(crate) fn staged(&self) -> Vec<(usize, Vec<u16>)> {
        self.0.staged.lock().unwrap().clone()
    }

    pub(crate) fn draft_count(&self) -> usize {
        self.0.neural.lock().unwrap().len()
    }

    pub(crate) fn assert_text_only(&self, ranks: usize, lanes: usize) {
        assert!(self.encoded().is_empty() && self.staged().is_empty());
        assert!(self.0.observed.lock().unwrap().is_empty());
        assert!(self.0.copies.lock().unwrap().is_empty());
        assert!(self.0.downloads.lock().unwrap().is_empty());
        let waves = self.0.waves.lock().unwrap();
        for rank in &waves[..ranks] {
            assert_eq!(rank.iter().flatten().copied().collect::<std::collections::BTreeSet<_>>().len(), lanes);
            if lanes == 16 {
                assert!(rank.iter().any(|wave| wave.len() > 1));
            }
        }
    }

    pub(crate) fn drafted(&self) -> bool {
        self.0.neural.lock().unwrap().iter().any(|(_, _, depth, _)| *depth == 3)
    }

    pub(crate) fn check_media_overlap(&self, ranks: usize, lanes: usize) {
        let waves = self.0.waves.lock().unwrap();
        for rank in &waves[..ranks] {
            let active: std::collections::BTreeSet<_> = rank.iter().flatten().copied().collect();
            assert_eq!(active.len(), lanes);
        }
        // The long stream was interrupted. A completed 512-token reply would
        // have draft anchors spanning at least 507 positions in this fixture.
        let drafts = self.0.neural.lock().unwrap();
        let first = drafts.first().unwrap().1;
        assert!(drafts.iter().all(|d| d.1 < first + 507));
    }

    pub(crate) fn requests(&self) -> Vec<(u64, usize, u64)> {
        use crate::engine::multi_card::worker::Observation;
        self.0.observed.lock().unwrap().iter().filter_map(|(rank, lane, job, event)| {
            match event {
                Observation::Begin { cached, .. } if *rank == 0 => Some((*job, *lane, *cached)),
                _ => None,
            }
        }).collect()
    }

    pub(crate) fn observed_jobs(&self, rank: usize) -> std::collections::BTreeSet<u64> {
        self.0.observed.lock().unwrap().iter()
            .filter_map(|&(stage, _, id, _)| (stage == rank).then_some(id))
            .collect()
    }

    pub(crate) fn steps(&self, job: u64) -> usize {
        use crate::engine::multi_card::worker::Observation;
        self.0.observed.lock().unwrap().iter().filter(|(rank, _, id, e)|
            *rank == 0 && *id == job && matches!(e, Observation::Commit { .. })).count()
    }
}

pub(crate) fn http_engine(
    spec: crate::model_spec::ModelSpec, ranks: usize, lanes: usize, ctx: u64, probes: bool,
    vision: Option<&crate::vision::media::VisionServe>,
    mtp: bool,
) -> (super::engine::NemoChonkEngine, HttpTrace) {
    let kv = match spec.kv_dtype {
        crate::decisions::KvDtype::KvFp8 => CACHE_FMT_FP8,
        _ => CACHE_FMT_BF16,
    };
    let setup = Setup {
        tile_rows: NEMOCHONK_TILE_ROWS,
        step_time: Duration::from_millis(2),
        ..fast(lanes, false, LaneSpread::Off, kv)
    };
    let (cluster, seen) = match vision {
        Some(v) => cards::cards_with_vision(setup, ranks, spec.hidden as usize, v.max_patches),
        None => cards::cards(setup, ranks),
    };
    seen.reader.set(ranks / 2).unwrap();
    seen.http_vocab.set(spec.vocab as usize).unwrap();
    seen.radar_only.set(!probes).unwrap();
    let mut cfg = SchedulerConfig::for_cluster(lanes, ctx, setup.tile_rows, ranks);
    cfg.prefill_interleave = super::engine::interleave_from_env().unwrap();
    assert!(cfg.prefill_interleave);
    cfg.committed_observations = true;
    cfg.reader_rank = Some(ranks / 2);
    cfg.packed_step = true;
    if mtp {
        cfg = cfg.with_builtin_mtp(3, 0).with_adaptive_depth(false);
        cfg.batched_draft = true;
    }
    let mut engine = super::engine::NemoChonkEngine::new(spec, cluster, Box::new(NullDrafter), cfg, [1; 5]);
    if let Some(v) = vision {
        let mut config = crate::engine::EngineConfig::new("/model".into(), "/kernels".into());
        config.max_ctx = ctx;
        config.vision_max_patches = v.max_patches;
        config.vision_max_tokens = v.max_tokens;
        engine = engine.with_vision_cfg(v.spec.clone(), &config);
    }
    (engine, HttpTrace(seen))
}
