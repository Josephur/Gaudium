//! Requests that arrive and leave while others are being answered.
//!
//! A new long prompt arrives during generation. The next request immediately
//! takes the cancelled stream's slot and extends its cached prompt.
use super::super::scheduler::{serve_lane_feed_with_prefix, PrefixTracker};
use super::*;
use crate::engine::{FeedHead, LaneFeed, LaneView};
use crate::grammar::{
    build,
    constraint::Plan,
    vocab::{Kind, TokenTable},
};
use crate::logprobs::{LogprobTap, TokenLogprob};
use crate::nic::insight::InsightTap;
use crate::sampler_penalty::{Bias, Penalties, TokenMask};
use std::collections::VecDeque;

struct Arrivals {
    jobs: VecDeque<LaneJob>,
    delayed: u64,
    release: Arc<AtomicBool>,
}

impl LaneFeed for Arrivals {
    fn head(&mut self, idle: bool) -> FeedHead {
        match self.jobs.front() {
            Some(j) if j.id == self.delayed && !self.release.load(Ordering::Relaxed) => {
                assert!(
                    !idle,
                    "initial stream ended without releasing the next prompt"
                );
                FeedHead::Empty
            }
            Some(_) => FeedHead::Job { exclusive: false },
            None if idle => FeedHead::End,
            None => FeedHead::Empty,
        }
    }
    fn take(&mut self) -> Option<LaneJob> {
        self.jobs.pop_front()
    }
    fn lanes(&mut self, _: &[LaneView]) {}
}

fn integer() -> Arc<Plan> {
    let bytes = (0..cards::VOCAB)
        .map(|i| {
            vec![if (1..=9).contains(&i) {
                b'0' + i as u8
            } else {
                b'x'
            }]
        })
        .collect();
    let table = Arc::new(TokenTable::new(
        bytes,
        vec![Kind::Text; cards::VOCAB as usize],
    ));
    let g = build::schema_doc(&crate::json::parse_json(r#"{"type":"integer"}"#).unwrap()).unwrap();
    let start = g.start().unwrap();
    Arc::new(Plan::new(g, table, None, start, "integer".into()))
}

#[derive(Default)]
struct Stream {
    lane: Option<usize>,
    tokens: Vec<i32>,
    scores: Vec<TokenLogprob>,
}

fn serve(ranks: usize, lanes: usize, sampled: bool, k: u64, interleave: bool) -> Vec<Stream> {
    let tile = NEMOCHONK_TILE_ROWS;
    let setup = Setup {
        tile_rows: tile,
        ..fast(lanes, k > 0, LaneSpread::Off, CACHE_FMT_FP8)
    };
    let (mut cluster, seen) = cards::cards(setup, ranks);
    let run = crate::observatory::new_id();
    *seen.observation_run.lock().unwrap() = Some(run.clone());
    seen.reader.set(ranks / 2).unwrap();
    let mut cfg = SchedulerConfig::for_cluster(lanes, MAX_CTX, tile, ranks)
        .with_builtin_mtp(3, 0)
        .with_adaptive_depth(false);
    cfg.committed_observations = true;
    cfg.reader_rank = Some(ranks / 2);
    cfg.packed_step = interleave;
    cfg.batched_draft = interleave;
    cfg.prefill_interleave = interleave;
    cfg.vocab_size = cards::VOCAB as usize;
    let long = lanes - 1;
    let release = Arc::new(AtomicBool::new(false));
    let (tx, rx) = std::sync::mpsc::channel();
    let taps: Vec<_> = (0..=lanes)
        .map(|i| {
            let tap = InsightTap::new();
            tap.set_base(100 * (1 + i as u64));
            tap
        })
        .collect();
    let grammar = integer();
    let prompt = |i: usize| {
        let mut p = vec![2 + (i % lanes) as i32, 31, 32, 33, 34, 35, 36];
        if i == long {
            p.resize(if lanes == 4 { 4096 } else { 32768 }, 13);
        }
        if i == lanes {
            p.extend([55, 56]);
        }
        p
    };
    let jobs = (0..=lanes)
        .map(|i| {
            let scores = LogprobTap::new(3);
            // Only digit 1 can be emitted on the cancellable lane. The mock
            // drafter never proposes it, so each cancellation boundary is exact.
            let constrained = i % 2 == 0;
            let mut bias = vec![(1, Bias::Add(1.75)), (9, Bias::Ban)];
            if i == 0 {
                bias.extend((2..9).map(|t| (t, Bias::Ban)));
            }
            let params = GenParams {
                max_new: if constrained { 16 } else { 23 },
                stop_on_eos: false,
                temperature: if sampled { 0.85 } else { 0.0 },
                seed: 700 + i as u64,
                spec_k: Some(k),
                cache_prompt: true,
                grammar: constrained.then(|| grammar.clone()),
                penalties: Penalties {
                    repetition: 1.2,
                    presence: 0.5,
                    frequency: 0.25,
                    bias: TokenMask::new(bias),
                    ..Penalties::for_vocab(cards::VOCAB)
                },
                logprobs: Some(scores.clone()),
                insight: Some(taps[i].clone()),
                ..Default::default()
            };
            let cancel = Arc::new(AtomicBool::new(false));
            let leave = cancel.clone();
            let tx = tx.clone();
            let release = release.clone();
            let mut stream = Stream::default();
            LaneJob {
                id: i as u64,
                prompt: prompt(i),
                params,
                images: None,
                audio: None,
                cancel,
                out: Box::new(move |event| match event {
                    LaneOut::Started { lane, .. } => assert!(stream.lane.replace(lane).is_none()),
                    LaneOut::Token(t) => {
                        let score = scores.pop().expect("one score per streamed token");
                        assert_eq!(score.token, t);
                        assert!(score.logprob.is_finite() && !score.top.is_empty());
                        stream.tokens.push(t);
                        stream.scores.push(score);
                        if i == 0 && stream.tokens.len() == 2 {
                            release.store(true, Ordering::Relaxed);
                        }
                        if i == 0 && stream.tokens.len() == 4 {
                            leave.store(true, Ordering::Relaxed);
                        }
                    }
                    LaneOut::Done(done) => {
                        assert!(scores.pop().is_none());
                        tx.send((i, done.report.unwrap(), std::mem::take(&mut stream)))
                            .unwrap();
                    }
                    _ => {}
                }),
            }
        })
        .collect();
    drop(tx);
    let mut feed = Arrivals {
        jobs,
        delayed: long as u64,
        release,
    };
    let mut prefix = PrefixTracker::new(lanes, tile);
    serve_lane_feed_with_prefix(&mut cluster, &mut NullDrafter, cfg, &mut feed, &mut prefix)
        .unwrap();
    cluster.close_all().unwrap();
    let mut replies: Vec<_> = rx.into_iter().collect();
    replies.sort_by_key(|(i, ..)| *i);
    assert_eq!(replies.len(), lanes + 1);
    assert_eq!(replies[0].2.lane, replies[lanes].2.lane);
    let mut reports = Vec::new();
    let mut streams = Vec::new();
    for (i, report, stream) in replies {
        assert_eq!(i, streams.len());
        assert_eq!(report.stopped_by_cancel, i == 0);
        assert_eq!(report.reused_tokens, if i == lanes { 7 } else { 0 });
        assert_eq!(report.generated_tokens, stream.tokens);
        assert_eq!(report.drafted > 0, k > 0);
        assert!(!stream.tokens.contains(&9));
        if i == 0 {
            assert_eq!(stream.tokens, [1; 4]);
        }
        if i % 2 == 0 {
            assert!(stream.tokens.iter().all(|t| (1..=8).contains(t)));
            let digits: String = stream
                .tokens
                .iter()
                .map(|&t| char::from(b'0' + t as u8))
                .collect();
            assert!(crate::json::parse_json(&digits).unwrap().as_u64().is_some());
        }
        {
            let key = format!("{run}-{i}");
            let page =
                crate::observatory::snapshot(None, Some("1024"), None, None, None, Some(&key))
                    .unwrap();
            let lane = stream.lane.unwrap();
            let expected: Vec<_> = stream.tokens[..stream.tokens.len() - 1]
                .iter()
                .enumerate()
                .map(|(step, token)| format!(
                    r#"{{"schema":"gaudium.observatory.v1","run":"{key}","job":{i},"lane":{lane},"step":{step},"input":{token}}}"#
                ))
                .collect();
            assert!(
                page.ends_with(&format!(r#""frames":[{}]}}"#, expected.join(","))),
                "{page}"
            );
        }
        streams.push(stream);
        reports.push(report);
    }
    super::lookup::check_observations(&seen, &reports, &taps, ranks, true, prompt);
    if interleave {
        let order = seen.order.lock().unwrap();
        let long_lane = streams[long].lane.unwrap();
        let tiles: Vec<_> = order
            .iter()
            .enumerate()
            .filter_map(|(n, &e)| (e == (long_lane, true)).then_some(n))
            .collect();
        assert_eq!(tiles.len(), prompt(long).len() / tile as usize);
        assert!(order[..tiles[0]].iter().any(|&(_, tile)| !tile));
        assert!(order[tiles[0]..*tiles.last().unwrap()]
            .iter()
            .any(|&(_, tile)| !tile));
        assert!(*seen.packed.lock().unwrap().first().unwrap() > 0);
        if k > 0 {
            assert!(*seen.batched.lock().unwrap() > 0);
        }
    }
    streams
}

#[test]
fn staggered_streams_replenish_slots_without_leaking_state() {
    // The observatory switch is process-wide. Keep this reader independent of
    // other tests and exercise the real forwarding and run-filtered snapshot.
    const CHILD: &str = "NEMO_INTERLEAVE_TEST_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let out = gaudium_base::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                std::thread::current().name().unwrap(),
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(
            out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        return;
    }
    crate::nic::options::configure(crate::nic::options::Options {
        observatory: true,
        ..Default::default()
    });
    for ranks in [1, 4] {
        for lanes in [4, 8, 16] {
            for sampled in [false, true] {
                let baseline = serve(ranks, lanes, sampled, 0, false);
                for k in [0, 3] {
                    let actual = serve(ranks, lanes, sampled, k, true);
                    for (expected, got) in baseline.iter().zip(actual) {
                        assert_eq!(expected.tokens, got.tokens);
                        assert_eq!(expected.scores, got.scores);
                    }
                }
            }
        }
    }
}
