//! Prompt lookup with several users against the replies without drafts.

use crate::engine::shared::spec::DraftTokens;
use super::*;
use crate::engine::GenReport;

struct Run {
    reports: Vec<GenReport>,
    stats: ScheduleStats,
    seen: Arc<Seen>,
}

#[derive(Clone, Copy)]
enum Inputs {
    Distinct,
    Uniform,
    CancelFirst,
}

fn cohort(
    ranks: usize,
    lanes: usize,
    sampled: bool,
    batched: bool,
    lookup: usize,
    inputs: Inputs,
    configure: impl Fn(usize, &mut GenParams),
) -> Run {
    let setup = fast(lanes, true, LaneSpread::Off, CACHE_FMT_FP8);
    let (mut cluster, seen) = cards::cards(setup, ranks);
    let mut cfg = SchedulerConfig::for_cluster(lanes, MAX_CTX, TILE_ROWS, ranks)
        .with_builtin_mtp(3, lookup)
        .with_adaptive_depth(true);
    cfg.committed_observations = batched;
    cfg.batched_draft = batched;
    cfg.packed_step = batched;
    cfg.wave_pack = true;
    cfg.synchronize_first_decode = true;
    cfg.vocab_size = cards::VOCAB as usize;
    let (tx, rx) = std::sync::mpsc::channel();
    let taps: Vec<_> = (0..lanes).map(|id| {
        let t = crate::nic::insight::InsightTap::new();
        t.set_base(id as u64 * 100);
        t
    }).collect();
    let prompt_for = |source: usize| vec![2 + source as i32, 31, 32, 33, 34, 35, 36];
    let jobs = (0..lanes)
        .map(|id| {
            let source = if matches!(inputs, Inputs::Uniform) { 0 } else { id };
            let prompt = prompt_for(source);
            let mut params = GenParams {
                max_new: 17,
                seed: 1234 + source as u64,
                temperature: if sampled { 0.85 } else { 0.0 },
                stop_on_eos: false,
                ..Default::default()
            };
            configure(id, &mut params);
            if batched { params.insight = Some(taps[id].clone()); }
            if !params.lookup_extra_tokens.is_empty() {
                params
                    .lookup_extra_tokens
                    .splice(..0, prompt.iter().copied());
            }
            let tx = tx.clone();
            let cancel = Arc::new(AtomicBool::new(false));
            let leave = cancel.clone();
            let mut emitted = 0;
            LaneJob {
                id: id as u64,
                prompt,
                params,
                images: None,
                audio: None,
                cancel,
                out: Box::new(move |ev| match ev {
                    LaneOut::Token(_) => {
                        emitted += 1;
                        if matches!(inputs, Inputs::CancelFirst) && id == 0 && emitted == 2 {
                            leave.store(true, Ordering::Relaxed);
                        }
                    }
                    LaneOut::Done(done) => tx.send((id, done.report.unwrap())).unwrap(),
                    _ => {}
                }),
            }
        })
        .collect();
    let stats = serve_pipelined(&mut cluster, &mut NullDrafter, cfg, jobs).unwrap();
    cluster.close_all().unwrap();
    drop(tx);
    let mut replies: Vec<_> = rx.into_iter().collect();
    replies.sort_by_key(|r| r.0);
    assert_eq!(replies.len(), lanes);
    let reports: Vec<_> = replies.into_iter().map(|r| r.1).collect();
    check_observations(&seen, &reports, &taps, ranks, batched, |id| {
        prompt_for(if matches!(inputs, Inputs::Uniform) { 0 } else { id })
    });
    Run {
        reports,
        stats,
        seen,
    }
}

#[test]
fn wide_lookup_and_mixed_depth_match_greedy_and_seeded_k0() {
    for ranks in [1, 4] {
        for lanes in [1, 4, 8, 16] {
            for sampled in [false, true] {
                let run = |batched, lookup, configure: &dyn Fn(usize, &mut GenParams)| {
                    cohort(ranks, lanes, sampled, batched, lookup, Inputs::Distinct, configure)
                };
                let k0 = run(false, 0, &|_, p| p.spec_k = Some(0));
                let observed = run(true, 0, &|_, p| p.spec_k = Some(0));
                let mtp = run(true, 0, &|_, p| p.spec_k = Some(3));
                if lanes >= 8 {
                    let group_count = lanes.div_ceil(4).max(lanes.min(ranks));
                    let width = lanes / group_count;
                    let groups: Vec<_> = (0..lanes).step_by(width).map(|i| (i..i+width).collect::<Vec<_>>()).collect();
                    for (k, case) in [(0, &observed), (3, &mtp)] {
                        let waves = case.seen.waves.lock().unwrap();
                        let trace = &waves[0];
                        for rank in &waves[1..ranks] {
                            assert_eq!(rank, trace);
                        }
                        let widths: Vec<_> = (1..=4).map(|n| trace.iter().filter(|w| w.len() == n).count()).collect();
                        eprintln!("ranks={ranks} B={lanes} K={k} sampled={sampled} widths={widths:?}");
                        // Even a perfect MTP draft needs four verifies to generate 16 tokens.
                        let rounds = if k == 0 { 16 } else { 4 };
                        for group in &groups {
                            assert!(trace.iter().filter(|w| *w == group).count() >= rounds, "{trace:?}");
                            if k > 0 {
                                let drafts = case.seen.draft_groups.lock().unwrap();
                                assert!(drafts.iter().filter(|w| *w == group).count() >= rounds, "{drafts:?}");
                            }
                        }
                        if k == 0 {
                            assert_eq!(trace.len(), lanes * rounds / width);
                        }
                    }
                }
                let hit = run(true, 15, &|id, p| {
                    p.lookup_extra_tokens = k0.reports[id].generated_tokens.clone();
                });
                assert_eq!(hit.stats.lookup_attempts, lanes as u64);
                assert_eq!(hit.stats.lookup_hits, lanes as u64);
                assert_eq!(hit.stats.lookup_hit_rate(), 1.0);
                assert_eq!(hit.stats.mean_lookup_accepted_tokens(), 15.0);
                assert!(hit.seen.neural.lock().unwrap().is_empty());
                // Numbers past the depth of the drafter and within the lookup, exactly and at most.
                let past = |id: usize| 4 + id as u32 % 12;
                let long = run(true, 15, &|id, p| {
                    p.lookup_extra_tokens = k0.reports[id].generated_tokens.clone();
                    p.draft_tokens = if id % 2 == 0 { DraftTokens::Fixed(past(id)) } else { DraftTokens::UpTo(past(id)) };
                });
                assert!(long.stats.lookup_hits >= lanes as u64);
                assert!(long.stats.mean_lookup_accepted_tokens() > 3.0);
                let pin = |id: usize, p: &mut GenParams| p.spec_k = Some(1 + id as u64 % 3);
                let serial = run(false, 0, &pin);
                let mixed = run(true, 0, &pin);
                // The number that a request names is the same thing as a pin, with a policy beside it for a maximum.
                let named = run(true, 0, &|id, p| p.draft_tokens = DraftTokens::Fixed(1 + id as u32 % 3));
                let most = run(true, 0, &|id, p| p.draft_tokens = DraftTokens::UpTo(1 + id as u32 % 3));
                assert_eq!(mixed.stats.mixed_depth_draft_batches > 0, lanes > 1);
                assert_eq!(mixed.stats.lookup_hit_rate(), 0.0);
                assert_eq!(mixed.stats.mean_lookup_accepted_tokens(), 0.0);
                // A padded tail must never become part of the next committed prime.
                let primes = |run: &Run| {
                    let mut trace = run.seen.neural.lock().unwrap().clone();
                    trace.sort_by_key(|r| (r.0, r.1));
                    trace
                        .into_iter()
                        .map(|(lane, anchor, _, prime)| (lane, anchor, prime))
                        .collect::<Vec<_>>()
                };
                assert_eq!(primes(&mixed), primes(&serial));
                for id in 0..lanes {
                    let expected = &k0.reports[id].generated_tokens;
                    for case in [&observed, &mtp, &hit, &serial, &mixed, &named, &most, &long] {
                        assert_eq!(&case.reports[id].generated_tokens, expected);
                    }
                    let counts = |r: &GenReport| (r.drafted, r.draft_accepted);
                    assert_eq!(counts(&hit.reports[id]), (15, 15));
                    assert_eq!(counts(&serial.reports[id]), counts(&mixed.reports[id]));
                    assert_eq!(counts(&serial.reports[id]), counts(&named.reports[id]));
                }
            }
        }
    }
}

#[test]
fn wide_lookup_rollback_reprime_and_cancel() {
    for ranks in [1, 4] {
        for sampled in [false, true] {
            let k0 = cohort(ranks, 4, sampled, false, 0, Inputs::Distinct, |_, p| {
                p.spec_k = Some(0)
            });
            let run = cohort(ranks, 4, sampled, true, 15, Inputs::CancelFirst, |id, p| {
                p.spec_k = Some(15);
                p.lookup_extra_tokens = k0.reports[id].generated_tokens.clone();
                // No later suffix should match the corpus again after the first rejection.
                p.lookup_extra_tokens[6..].fill(1);
                p.lookup_extra_tokens[6] = k0.reports[id].generated_tokens[6] ^ 1;
            });
            assert_eq!(run.stats.lookup_hits, 4);
            assert_eq!(run.stats.lookup_accepted_tokens, 4 * 5);
            assert!(run.seen.rollbacks.lock().unwrap()[..ranks]
                .iter()
                .all(|&n| n >= 4));
            let neural = run.seen.neural.lock().unwrap();
            for (id, report) in run.reports.iter().enumerate() {
                let expected = &k0.reports[id].generated_tokens;
                if id == 0 {
                    assert!(report.stopped_by_cancel);
                    assert_eq!(&report.generated_tokens, &expected[..7]);
                    assert!(!neural.iter().any(|r| r.0 == id));
                } else {
                    assert_eq!(&report.generated_tokens, expected);
                    let (_, anchor, _, prime) = neural.iter().find(|r| r.0 == id).unwrap();
                    assert_eq!(*anchor, 13);
                    assert!(prime.ends_with(&expected[..6]));
                }
            }
        }
    }
}

#[test]
fn wide_lookup_respects_per_request_limits_and_k0() {
    let k0 = cohort(4, 4, true, false, 0, Inputs::Distinct, |_, p| p.non_speculative = true);
    let run = cohort(4, 4, true, true, 15, Inputs::Distinct, |id, p| {
        p.lookup_extra_tokens = k0.reports[id].generated_tokens.clone();
        match id {
            0 => p.spec_k = Some(0),
            1 => p.force_draft_k = Some(0),
            2 => p.non_speculative = true,
            _ => p.spec_k = Some(3),
        }
    });
    assert_eq!(run.stats.lookup_hits, 4);
    assert_eq!(run.stats.mean_lookup_accepted_tokens(), 3.0);
    assert!(run.seen.neural.lock().unwrap().is_empty());
    for (id, report) in run.reports.iter().enumerate() {
        assert_eq!(report.generated_tokens, k0.reports[id].generated_tokens);
        assert_eq!(report.drafted, if id == 3 { 12 } else { 0 });
    }
}

#[test]
fn lookup_max_rejects_a_short_stage_before_any_work() {
    for (rows, lookup) in [(15, 15), (0, 0)] {
        let (mut cluster, seen) = cards::cards(fast(1, true, LaneSpread::Off, CACHE_FMT_BF16), 4);
        cluster.members[1].spec.max_step_rows = rows;
        let cfg = SchedulerConfig::for_cluster(1, MAX_CTX, TILE_ROWS, 4).with_builtin_mtp(3, lookup);
        let job = LaneJob {
            id: 0,
            prompt: vec![1, 2],
            params: GenParams::default(),
            images: None,
            audio: None,
            cancel: Arc::default(),
            out: Box::new(|_| panic!("work started before row admission")),
        };
        let error = serve_pipelined(&mut cluster, &mut NullDrafter, cfg, vec![job]).unwrap_err();
        assert!(error.contains(&format!("GAUDIUM_NEMO_LOOKUP_MAX={lookup}")));
        cluster.close_all().unwrap();
        assert!(seen.order.lock().unwrap().is_empty());
    }
}

/// Equal prompts and seeds keep all lanes at the same verify depth. Measure
/// service in target commands, independent of mock worker thread timing.
#[test]
fn steady_packed_waves_sustain_four_lanes_per_command() {
    for ranks in [1, 4] {
        for sampled in [false, true] {
            let mut baseline = [0; 2];
            for lanes in [1, 4, 8, 16] {
                let mut expected = None;
                for (index, k) in [0, 3].into_iter().enumerate() {
                    let case = cohort(ranks, lanes, sampled, true, 0, Inputs::Uniform, |_, p| p.spec_k = Some(k));
                    let tokens = expected.get_or_insert_with(|| case.reports[0].generated_tokens.clone());
                    assert_eq!(tokens.len(), 17);
                    for r in &case.reports {
                        assert_eq!(&r.generated_tokens, tokens);
                    }
                    let waves = case.seen.waves.lock().unwrap();
                    let commands = waves[0].len();
                    if lanes == 4 {
                        baseline[index] = commands;
                    }
                    if lanes >= 8 {
                        let group_count = lanes.div_ceil(4).max(lanes.min(ranks));
                        let width = lanes / group_count;
                        assert!(waves[..ranks].iter().flatten().all(|w| w.len() == width), "{:?}", waves[0]);
                        assert!(commands * width <= baseline[index] * lanes);
                        let batches = case.seen.draft_groups.lock().unwrap();
                        assert!(batches.iter().all(|g| g.len() == width));
                        assert_eq!(batches.len() * width, case.seen.neural.lock().unwrap().len());
                        assert_eq!(!batches.is_empty(), k > 0);
                    }
                    eprintln!("steady ranks={ranks} B={lanes} K={k} sampled={sampled} target_commands={commands} peak_depth={}", case.stats.peak_wave_depth);
                }
            }
        }
    }
}

pub(super) fn check_observations(
    seen: &Seen,
    reports: &[GenReport],
    taps: &[crate::nic::insight::InsightTap],
    ranks: usize,
    batched: bool,
    expected_prompt: impl Fn(usize) -> Vec<i32>,
) {
    for (id, tap) in taps.iter().enumerate() {
        use crate::nic::insight::Item;
        let frames = tap.drain();
        if batched && (ranks == 1 || seen.reader.get().is_some()) {
            assert_eq!(frames.len(), 2 * (reports[id].generated_tokens.len() - 1));
            for (i, pair) in frames.chunks_exact(2).enumerate() {
                let [Item::Radar(r), Item::Probes(p)] = pair else { panic!("unexpected frame") };
                assert_eq!(r.scores, [id as i32]);
                assert_eq!(p.values, [vec![id as f32]]);
                assert_eq!((r.gen_from, p.gen_from), (tap.base()+i as u64, tap.base()+i as u64));
            }
        } else { assert!(frames.is_empty()); }
    }
    let records = seen.observed.lock().unwrap();
    if batched {
        use crate::engine::multi_card::worker::Observation;
        for rank in 0..ranks {
            for (id, report) in reports.iter().enumerate() {
                let mut events = records.iter().filter(|(r,_,job,_)| *r == rank && *job == id as u64);
                let (_, lane, _, Observation::Begin { prompt, cached, base }) = events.next().unwrap() else { panic!("missing request") };
                assert_eq!(prompt, &expected_prompt(id));
                assert_eq!(*cached, report.reused_tokens as u64);
                assert_eq!(*base, Some(taps[id].base()));
                assert!(matches!(events.next_back(), Some((_,slot,_,Observation::End)) if slot == lane));
                let mut offset = 0;
                let tokens = &report.generated_tokens;
                for (_, slot, _, event) in events {
                    assert_eq!(slot, lane);
                    let Observation::Commit { pos, inputs, outputs, .. } = event else { panic!("unexpected event") };
                    assert_eq!(*pos as usize, prompt.len() + offset);
                    let end = offset + outputs.len();
                    assert_eq!(inputs, &tokens[offset..end]);
                    assert_eq!(outputs, &tokens[offset+1..=end]);
                    offset = end;
                }
                assert_eq!(offset + 1, tokens.len());
            }
        }
    } else { assert!(records.is_empty()); }
    drop(records);
    let end = seen.at_close.lock().unwrap();
    assert!(end.iter().all(|r| r == &end[0]));
    drop(end);
}
