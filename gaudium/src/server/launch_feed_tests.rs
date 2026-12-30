//! The per-step contract of every reply (#315): whatever serves a request (the engine alone, a
//! lane of an engine that serves its lanes one at a time, a lane of an engine with batched
//! steps), whatever its family and whether its launches commit one token (`K = 0`) or several
//! (speculative), its stream must be cut at whole launches with `timings.launches` on every chunk
//! that carries text, and its details must carry `aseq` with one digit per step whose tokens add
//! up to the decode tokens. The Web UI's tokens-per-step chart is drawn from exactly these. A new
//! family, prediction method or serving mode that does not feed them fails here.
//!
//! The engine is scripted; the lane engine with batched steps reports its launches with
//! `LaneSteps`, as the card's lane engines do (`tests/lane_step_feed.rs` checks that they do).

use super::*;
use crate::engine::{FeedHead, LaneDone, LaneFeed, LaneOut, LaneSteps};
use crate::live_report::LiveReporter;

/// A scripted engine whose launches commit up to `k` tokens each (`k = 1`: `K = 0`), reported to
/// its own launch feed as a card engine reports them. `batched`: it serves its lanes itself, all
/// stepped together (else one at a time, `serve_lanes_serially`).
struct StepEngine {
    spec: ModelSpec,
    tok: Arc<Tokenizer>,
    replies: Arc<Mutex<VecDeque<String>>>,
    k: u64,
    batched: bool,
    /// When set, each request simulates reusing `reused` prompt tokens (`prompt_len - 1` max)
    /// and a prefill time of `ttft_ms`, reporting both on the launch feed and the final report.
    cached_sim: Option<(u64, f64)>,
    live: LiveReporter,
    /// Between a request leaving the line and its `Started`, in a batched engine.
    taken: Option<Box<dyn Fn() + Send>>,
}

#[path = "ignore_eos_tests.rs"]
mod ignore_eos_tests;

impl StepEngine {
    fn reply(&self, params: &GenParams) -> Result<(Vec<i32>, bool), String> {
        let reply = self
            .replies
            .lock()
            .unwrap()
            .pop_front()
            .ok_or("no scripted reply")?;
        let mut ids = self.tok.encode(&reply, true);
        ids.truncate(params.max_new as usize);
        // Model IDs obey the flag. The independent extra IDs model the strictest
        // worker, so leaving a chat terminator behind fails the HTTP test.
        let end = ids.iter().position(|id| {
            (params.stop_on_eos && self.spec.eos_token_ids.contains(id)) || params.extra_eos_ids.contains(id)
        });
        if let Some(i) = end {
            ids.truncate(i + 1);
        }
        if ids.is_empty() {
            return Err("empty scripted reply".into());
        }
        let stopped = end.is_some() || (params.stop_on_eos && ids.len() < params.max_new as usize);
        Ok((ids, stopped))
    }

    fn method(&self) -> String {
        if self.k > 1 {
            format!("scripted K={}", self.k - 1)
        } else {
            "scripted K=0".into()
        }
    }
}

/// One lane of the batched engine: its reply, how much of it went out, its launch reports.
struct Lane {
    out: Box<dyn FnMut(LaneOut) + Send>,
    toks: Vec<i32>,
    stopped_by_eos: bool,
    sent: usize,
    launches: u64,
    drafted: u64,
    accepted: u64,
    prompt_len: usize,
    reused: u64,
    ttft_ms: f64,
    steps: LaneSteps,
    /// The request asked to see the drafts of its steps.
    shows: bool,
}

impl GenEngine for StepEngine {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    fn max_ctx(&self) -> u64 {
        16384
    }

    fn hbm_bytes(&self) -> [u64; 5] {
        [0; 5]
    }

    fn live_profile(&self) -> Option<crate::live_report::ProfileHandle> {
        Some(self.live.profile_handle())
    }

    fn generate_cancellable(
        &mut self,
        prompt_ids: &[i32],
        params: &GenParams,
        _cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Result<GenReport, String> {
        let (ids, stopped_by_eos) = self.reply(params)?;
        let (reused, ttft_ms) = match self.cached_sim {
            Some((r, ms)) => {
                if ms > 0.0 {
                    thread::sleep(Duration::from_secs_f64(ms / 1e3));
                }
                (r.min(prompt_ids.len().saturating_sub(1) as u64), Some(ms))
            }
            None => (0, None),
        };
        self.live
            .begin_request(prompt_ids.len() as u64, self.method(), "");
        if reused > 0 {
            self.live.set_cached(reused);
        }
        self.live.prefill_progress(prompt_ids.len() as u64);
        let mut rep = GenReport {
            prompt_tokens: prompt_ids.len(),
            reused_tokens: reused,
            ttft_ms: ttft_ms.unwrap_or(0.0),
            method: self.method(),
            stopped_by_eos,
            ..GenReport::default()
        };
        // the prefill's token
        self.live.first_token(ttft_ms, 1);
        on_token(ids[0]);
        let mut sent = 1;
        while sent < ids.len() {
            let n = (self.k as usize).min(ids.len() - sent);
            let (d, a) = (self.k - 1, n as u64 - 1);
            if self.k == 1 {
                // a one-token step reports its launch before its token
                self.live.step(1, 0, 0);
                on_token(ids[sent]);
            } else {
                // a speculative step hands over its tokens, then reports the launch
                for &t in &ids[sent..sent + n] {
                    on_token(t);
                }
                self.live.step(n as u64, d, a);
            }
            sent += n;
            rep.launches += 1;
            rep.drafted += d;
            rep.draft_accepted += a;
        }
        rep.generated_tokens = ids;
        self.live.end_request();
        Ok(rep)
    }

    fn lanes(&self) -> usize {
        if self.batched {
            4
        } else {
            1
        }
    }

    fn serve_lanes(&mut self, feed: &mut dyn LaneFeed) -> Result<(), String> {
        if !self.batched {
            return crate::engine::serve_lanes_serially(self, feed);
        }
        let mut lanes: Vec<Lane> = Vec::new();
        loop {
            // admission: every waiting request gets a lane and its prefill's token
            loop {
                match feed.head(lanes.is_empty()) {
                    FeedHead::End => return Ok(()),
                    FeedHead::Empty => break,
                    FeedHead::Job { .. } => {}
                }
                let Some(mut job) = feed.take() else { break };
                if let Some(f) = &self.taken {
                    f();
                }
                (job.out)(LaneOut::Started {
                    lane: lanes.len(),
                    steps: true,
                });
                let reused = self
                    .cached_sim
                    .map_or(0, |(r, _)| r.min(job.prompt.len().saturating_sub(1) as u64));
                let t_pf = Instant::now();
                if let Some((_, ms)) = self.cached_sim {
                    if ms > 0.0 {
                        thread::sleep(Duration::from_secs_f64(ms / 1e3));
                    }
                }
                if reused > 0 {
                    (job.out)(LaneOut::PromptCached(reused));
                }
                (job.out)(LaneOut::PromptRead { rows: job.prompt.len() as u64, cached: reused });
                let ttft_ms = if self.cached_sim.is_some() {
                    t_pf.elapsed().as_secs_f64() * 1e3
                } else {
                    0.0
                };
                match self.reply(&job.params) {
                    Ok((toks, stopped_by_eos)) => {
                        (job.out)(LaneOut::Token(toks[0]));
                        lanes.push(Lane {
                            out: job.out,
                            toks,
                            stopped_by_eos,
                            sent: 1,
                            launches: 0,
                            drafted: 0,
                            accepted: 0,
                            prompt_len: job.prompt.len(),
                            reused,
                            ttft_ms,
                            steps: LaneSteps::default(),
                            shows: job.params.ghost.is_some(),
                        });
                    }
                    Err(e) => (job.out)(LaneOut::Done(Box::new(LaneDone {
                        report: Err(e),
                        vision: None,
                        prefix: None,
                        host_tier: None,
                    }))),
                }
            }
            // one batched step: each lane's share of it, then each lane's launch report
            for l in lanes.iter_mut().filter(|l| l.sent < l.toks.len()) {
                let n = (self.k as usize).min(l.toks.len() - l.sent);
                if l.shows {
                    // (all right but the last, where the step corrects it)
                    let drafts = [&l.toks[l.sent..l.sent + n - 1], &[l.toks[0]]].concat();
                    crate::ghost::GhostDraft::of(&drafts, u64::MAX).into_iter().for_each(|d| (l.out)(LaneOut::Drafts(d)));
                }
                for &t in &l.toks[l.sent..l.sent + n] {
                    (l.out)(LaneOut::Token(t));
                }
                l.sent += n;
                l.launches += 1;
                l.drafted += self.k - 1;
                l.accepted += n as u64 - 1;
            }
            for l in &mut lanes {
                l.steps
                    .report(l.sent as u64, l.drafted, l.accepted, &mut l.out);
            }
            // the lanes whose reply is out deliver it
            let method = self.method();
            lanes.retain_mut(|l| {
                if l.sent < l.toks.len() {
                    return true;
                }
                let report = GenReport {
                    prompt_tokens: l.prompt_len,
                    reused_tokens: l.reused,
                    ttft_ms: l.ttft_ms,
                    generated_tokens: l.toks.clone(),
                    launches: l.launches,
                    drafted: l.drafted,
                    draft_accepted: l.accepted,
                    stopped_by_eos: l.stopped_by_eos,
                    method: method.clone(),
                    ..GenReport::default()
                };
                (l.out)(LaneOut::Done(Box::new(LaneDone {
                    report: Ok(report),
                    vision: None,
                    prefix: None,
                    host_tier: None,
                })));
                false
            });
        }
    }
}

/// How a request is served.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Mode {
    /// The engine alone (no lanes).
    Single,
    /// A lane of an engine that runs its lanes' requests one at a time.
    LanesSerial,
    /// A lane of an engine with batched steps.
    LanesBatched,
}

/// Every model family. (A new family fails to compile here until it is listed.)
fn families() -> Vec<ModelFamily> {
    use ModelFamily::*;
    let all = vec![
        Qwen3,
        Qwen3Moe,
        Qwen35Dense,
        Qwen35Moe,
        Qwen4Moe,
        Gemma4,
        Gemma4Assistant,
        Inkling2,
        MuseGlimmer,
        NemoChonk,
    ];
    for f in &all {
        match f {
            Qwen3 | Qwen3Moe | Qwen35Dense | Qwen35Moe | Qwen4Moe | Gemma4 | Gemma4Assistant
            | Inkling2 | MuseGlimmer | NemoChonk => {}
        }
    }
    all
}

/// A harness whose one model, of `family`, is served by a [`StepEngine`] in `mode`.
pub(super) fn step_harness(family: ModelFamily, mode: Mode, k: u64) -> Harness {
    step_harness_with_cache(family, mode, k, None)
}

fn step_harness_with_cache(
    family: ModelFamily,
    mode: Mode,
    k: u64,
    cached_sim: Option<(u64, f64)>,
) -> Harness {
    let h = lane_harness_family(if mode == Mode::Single { 1 } else { 2 }, family);
    install_step_engine(h, mode, k, cached_sim)
}

fn install_step_engine(h: Harness, mode: Mode, k: u64, cached_sim: Option<(u64, f64)>) -> Harness {
    install_step_engine_with(h, mode, k, cached_sim, None)
}

fn install_step_engine_with(
    h: Harness,
    mode: Mode,
    k: u64,
    cached_sim: Option<(u64, f64)>,
    taken: Option<Box<dyn Fn() + Send>>,
) -> Harness {
    let m = &h.state.models[0];
    let engine = StepEngine {
        spec: m.spec.clone(),
        tok: Arc::clone(&m.tokenizer),
        replies: Arc::clone(&h.replies),
        k,
        batched: mode == Mode::LanesBatched,
        cached_sim,
        live: LiveReporter::in_memory("step-engine", "test", "test"),
        taken,
    };
    h.state.slot.lock().unwrap().engine = Some(Box::new(engine));
    h
}

const REPLY: &str = "The launch feed of this reply is cut into whole steps, one chart bar per step, \
                     and every chunk says how many steps the engine ran so far.";

/// The JSON events of a streamed reply (the `[DONE]` line left out).
fn events(body: &str) -> Vec<JsonValue> {
    body.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|l| *l != "[DONE]")
        .map(|l| json::parse_json(l).unwrap_or_else(|e| panic!("{e}: {l}")))
        .collect()
}

/// The contract, on one streamed reply.
fn check_reply(label: &str, body: &str, k: u64) {
    let evs = events(body);
    let mut text_chunks = 0;
    let mut fin = None;
    for e in &evs {
        if e.get("gaudium").is_some() {
            fin = Some(e);
            continue;
        }
        let delta = e
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|c| c.first())
            .and_then(|c| c.get("delta"));
        let has_text = ["content", "reasoning_content"].iter().any(|f| {
            delta
                .and_then(|d| d.get(f))
                .and_then(|v| v.as_str())
                .is_some_and(|s| !s.is_empty())
        });
        if has_text {
            text_chunks += 1;
            let launches = e
                .get("timings")
                .and_then(|t| t.get("launches"))
                .and_then(|l| l.as_u64());
            assert!(
                launches.is_some(),
                "{label}: a chunk with text carries no timings.launches: {}",
                e.dump()
            );
        }
    }
    assert!(text_chunks > 1, "{label}: the reply streamed {text_chunks} text chunks");
    let fin = fin.unwrap_or_else(|| panic!("{label}: no final chunk with details"));
    let g = fin.get("gaudium").unwrap();
    let aseq = g
        .get("aseq")
        .and_then(|a| a.as_str())
        .unwrap_or_else(|| panic!("{label}: the details carry no aseq: {}", g.dump()));
    let steps = g.get("steps").and_then(|s| s.as_u64());
    assert_eq!(Some(aseq.len() as u64), steps, "{label}: one aseq digit per step");
    let n = fin
        .get("timings")
        .and_then(|t| t.get("predicted_n"))
        .and_then(|n| n.as_u64())
        .unwrap();
    // each digit is a step's tokens less one (up to 31); no step here commits more than 31
    let sum: u64 = aseq
        .chars()
        .map(|c| u64::from(c.to_digit(32).expect("a base-32 digit")) + 1)
        .sum();
    assert_eq!(sum, n - 1, "{label}: aseq {aseq:?} against {n} tokens");
    let widest = char::from_digit((k - 1) as u32, 32).unwrap();
    assert!(aseq.contains(widest), "{label}: aseq {aseq:?} has no {k}-token step");
    assert!(
        aseq.chars().all(|c| c <= widest),
        "{label}: aseq {aseq:?} has a step wider than {k}"
    );
}

/// The stop of the server ends a waiting request in the very moment it gets its lane: it is refused, as if it
/// had never left the line, also where the engine, which has not looked at its cancel, already writes. One
/// that got its lane just before the stop is left alone, and is whole. With one choice and with two.
#[test]
fn a_stop_in_the_moment_a_request_gets_its_lane_refuses_it() {
    for (stops, stream, n) in [(true, false, 1), (true, true, 1), (true, false, 2), (true, true, 2), (false, false, 1), (false, true, 2)] {
        let h = lane_harness_family(2, ModelFamily::Qwen3);
        let state = Arc::downgrade(&h.state);
        let ended = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&ended);
        let taken = move || {
            let state = state.upgrade().unwrap();
            let all: Vec<_> = state.cancels.lock().unwrap().values().cloned().collect();
            assert_eq!(all.len(), 1);
            assert!(stops || all[0].begins());
            seen.lock().unwrap().push(all[0].end_by_stop(false));
        };
        let h = install_step_engine_with(h, Mode::LanesBatched, 1, None, Some(Box::new(taken)));
        (0..n).for_each(|_| h.script(REPLY));
        let ask = format!(r#"{{"stream":{stream},"max_tokens":400,"temperature":1,"n":{n},"messages":[{{"role":"user","content":"Hi"}}]}}"#);
        let (status, raw) = h.post("/v1/chat/completions", &ask);
        let what = format!("stops {stops}, stream {stream}, n {n}, {status}: {raw}");
        // (every choice is a job of its own; the first one's stop ends them all, and the other may leave the
        // line before it gets a lane)
        let ended = ended.lock().unwrap();
        assert_eq!(ended[0], stops.then_some(false), "{what}");
        assert!(ended[1..].iter().all(Option::is_none) && (stops || ended.len() == n), "{what}");
        assert_eq!(raw.contains(crate::server::fault_exit::STOPS), stops, "{what}");
        // (with several choices the details repeat each one's reason)
        let whole = raw.matches(r#""finish_reason":"stop""#).count();
        assert_eq!(whole, if stops { 0 } else { n * n }, "{what}");
        assert!(!raw.contains("cancelled"), "{what}");
        assert_eq!(status, if stops && !stream { 503 } else { 200 }, "{what}");
        assert!(h.state.cancels.lock().unwrap().is_empty() && h.state.lanes.oldest(0).is_none(), "{what}");
    }
}

const CHAT: &str =
    r#"{"stream":true,"max_tokens":400,"messages":[{"role":"user","content":"Hi"}]}"#;

#[test]
fn every_family_mode_and_method_streams_whole_launches_and_reports_its_steps() {
    for family in families() {
        for mode in [Mode::Single, Mode::LanesSerial, Mode::LanesBatched] {
            for k in [1, 4] {
                let label = format!("{family:?} {mode:?} k={k}");
                let h = step_harness(family, mode, k);
                h.script(REPLY);
                let (status, body) = h.post("/v1/chat/completions", CHAT);
                assert_eq!(status, 200, "{label}: {body}");
                check_reply(&label, &body, k);
            }
        }
    }
}

/// A stream that asks for prompt progress is told that its prompt is read before its first text,
/// however the request is served.
#[test]
fn a_stream_is_told_that_its_prompt_is_read_in_every_mode() {
    let asks = CHAT.replacen('{', r#"{"return_progress":true,"#, 1);
    for mode in [Mode::Single, Mode::LanesSerial, Mode::LanesBatched] {
        for (ask, told) in [(&asks[..], true), (CHAT, false)] {
            let h = step_harness(ModelFamily::Qwen4Moe, mode, 4);
            h.script(REPLY);
            let (status, body) = h.post("/v1/chat/completions", ask);
            assert_eq!(status, 200, "{mode:?}: {body}");
            let evs = events(&body);
            let progress = |e: &JsonValue| {
                let p = e.get("prompt_progress")?;
                Some(["processed", "total"].map(|k| p.get(k).and_then(JsonValue::as_u64).unwrap()))
            };
            // (only a chunk with text has times)
            let text = evs.iter().position(|e| e.get("timings").is_some()).unwrap();
            let read: Vec<_> = evs[..text].iter().filter_map(progress).collect();
            assert_eq!(evs.iter().filter_map(progress).count(), read.len(), "{mode:?}: {body}");
            assert_eq!(read.last().is_some_and(|&[done, total]| total > 0 && done == total), told, "{mode:?}: {body}");
        }
    }
}

/// A Direct model with several lanes shows a streamed reply the drafts of each step ahead of the tokens
/// they became, if the request asks. The reply is the same, and nobody else's stream says anything.
#[test]
fn a_lane_s_stream_shows_the_drafts_of_its_steps_when_it_asks() {
    let served = |offered: bool, extra: &str| {
        let mut h = step_harness(ModelFamily::Gemma4, Mode::LanesBatched, 4);
        let state = Arc::get_mut(&mut h.state).unwrap();
        let id = state.models[0].id.clone();
        state.cfg.ghost_drafts = offered;
        state.cfg.per_model = vec![(id.clone(), ModelRunOptions { draft_model: Some("test-dflash2".into()), ..Default::default() })];
        let route = direct::Route::Gemma4 { h6: "unused".into(), profile: None, bytes: 1, beside: None };
        state.comparison = Some(direct::Comparison::Aliases([(id, route)].into()));
        assert_eq!(state.offers_ghosts(0), offered);
        h.script(REPLY);
        h.script(REPLY);
        let (status, body) = h.post("/v1/chat/completions", &CHAT.replacen('{', &format!("{{{extra}"), 1));
        assert_eq!(status, 200, "{body}");
        body
    };
    let text = |evs: &[JsonValue]| -> String {
        // (the family's template opens the reply as thoughts)
        let delta = |e: &JsonValue| {
            let d = e.get("choices")?.as_array()?.first()?.get("delta")?;
            Some(["reasoning_content", "content"].into_iter().filter_map(|k| d.get(k)?.as_str()).collect::<String>())
        };
        evs.iter().filter_map(delta).collect()
    };
    let asks = r#""gaudium_ghost":true,"#;
    let (shown, plain) = (served(true, asks), served(true, ""));
    let evs = events(&shown);
    assert_eq!([text(&evs), text(&events(&plain))].each_ref().map(|t| t.trim()), [REPLY; 2]);
    assert!(!plain.contains("gaudium_ghost"), "{plain}");
    // each step: its drafts in a chunk of their own, then what became of them beside its text
    let (mut said, mut open, mut steps, mut kept) = (String::new(), None::<(String, usize)>, 0, 0);
    for e in &evs {
        said += &text(std::slice::from_ref(e));
        let Some(ghost) = e.get("gaudium_ghost") else { continue };
        if let Some(settle) = ghost.get("settle") {
            let (drafts, n) = open.take().expect("the end of drafts nobody saw");
            let [solid, faded] = ["solid", "faded"].map(|k| settle.get(k).unwrap().as_u64().unwrap() as usize);
            assert_eq!((solid + faded, faded), (n, 1), "{shown}");
            // (the last one was wrong)
            assert!(said.contains(&drafts), "{drafts:?} is not in {said:?}");
            (steps, kept) = (steps + 1, kept + solid);
        }
        if let Some(tokens) = ghost.get("draft").and_then(|d| d.get("tokens")).and_then(|t| t.as_array()) {
            let words: Vec<&str> = tokens.iter().map(|t| t.as_str().unwrap()).collect();
            assert!(open.replace((words[..words.len() - 1].concat(), words.len())).is_none(), "{shown}");
        }
    }
    assert!(open.is_none() && steps > 3 && kept >= 3 * (steps - 1), "{steps} steps, {kept} kept: {shown}");
    // a request that cannot have them is told so
    for (offered, extra) in [(false, asks.to_string()), (true, format!(r#"{asks}"n":2,"temperature":0.7,"#))] {
        let body = served(offered, &extra);
        assert!(body.contains("gaudium_ghost (not applied") && !body.contains(r#""gaudium_ghost":"#), "{body}");
    }
}

/// With `--ghost-drafts` enabled, a model without a Direct preview route or without a drafter
/// offers no ghost drafts in `/props` and reports `gaudium_ghost` as not applied.
#[test]
fn ghost_drafts_stay_off_without_a_route_or_drafter() {
    let asks = r#""gaudium_ghost":true,"#;
    for (has_route, has_drafter) in [(false, false), (false, true), (true, false)] {
        let mut h = step_harness(ModelFamily::Gemma4, Mode::LanesBatched, 4);
        let state = Arc::get_mut(&mut h.state).unwrap();
        let id = state.models[0].id.clone();
        state.cfg.ghost_drafts = true;
        if has_drafter {
            state.cfg.per_model = vec![(
                id.clone(),
                ModelRunOptions { draft_model: Some("test-dflash2".into()), ..Default::default() },
            )];
        }
        if has_route {
            let route = direct::Route::Gemma4 { h6: "unused".into(), profile: None, bytes: 1, beside: None };
            state.comparison = Some(direct::Comparison::Aliases([(id, route)].into()));
        }
        assert!(!state.offers_ghosts(0), "route={has_route} drafter={has_drafter}");
        let props = state.props_json(0, false);
        assert!(!props.contains("ghost_drafts"), "route={has_route} drafter={has_drafter}: {props}");
        h.script(REPLY);
        let (status, body) = h.post("/v1/chat/completions", &CHAT.replacen('{', &format!("{{{asks}"), 1));
        assert_eq!(status, 200, "route={has_route} drafter={has_drafter}: {body}");
        assert!(
            body.contains("gaudium_ghost (not applied") && !body.contains(r#""gaudium_ghost":"#),
            "route={has_route} drafter={has_drafter}: {body}"
        );
    }
}

/// Two requests in the lanes of an engine with batched steps: each reply's steps are its own.
#[test]
fn concurrent_lane_replies_each_report_their_own_steps() {
    let h = Arc::new(step_harness(ModelFamily::Qwen4Moe, Mode::LanesBatched, 4));
    h.script(REPLY);
    h.script("A shorter second reply, stepped beside the first one.");
    let threads: Vec<_> = (0..2)
        .map(|_| {
            let h = Arc::clone(&h);
            thread::spawn(move || h.post("/v1/chat/completions", CHAT))
        })
        .collect();
    for (i, t) in threads.into_iter().enumerate() {
        let (status, body) = t.join().unwrap();
        assert_eq!(status, 200, "{body}");
        check_reply(&format!("concurrent reply {i}"), &body, 4);
    }
}

/// An engine with no launch feed in a lane: its stream goes out token by token (nothing waits
/// for launch reports that never come), with no launch counts and no `aseq`, so a reader shows
/// no per-step record rather than an invented one.
#[test]
fn a_lane_engine_without_a_launch_feed_streams_every_token_and_claims_no_steps() {
    let h = lane_harness(2);
    h.script(REPLY);
    let (status, body) = h.post("/v1/chat/completions", CHAT);
    assert_eq!(status, 200, "{body}");
    let evs = events(&body);
    let texts = evs
        .iter()
        .filter(|e| e.get("gaudium").is_none())
        .filter(|e| {
            e.get("timings")
                .is_some_and(|t| t.get("launches").is_none())
        })
        .count();
    assert!(texts > 10, "token-by-token chunks: {texts}");
    let fin = evs.iter().find_map(|e| e.get("gaudium")).unwrap();
    assert!(fin.get("aseq").is_none(), "{}", fin.dump());
}

/// When a request reuses cached prefix rows, every intermediate SSE chunk must report
/// `timings.cache_n == reused`, `timings.prompt_n == total_prompt - reused`, and
/// `timings.prompt_per_second` computed from `prompt_n / prompt_ms` (never inflated by the cached
/// prefix), matching the final completion chunk across single-stream, serial-lane, and
/// batched-lane serving modes.
#[test]
fn cached_prompt_midstream_timings_match_final_chunk_across_modes() {
    let long_user = "prefix context token ".repeat(20);
    let req = format!(
        r#"{{"stream":true,"max_tokens":400,"messages":[{{"role":"user","content":"{long_user}"}}]}}"#
    );
    for family in [
        ModelFamily::Qwen35Dense,
        ModelFamily::Inkling2,
        ModelFamily::Qwen4Moe,
        ModelFamily::Gemma4,
    ] {
        for mode in [Mode::Single, Mode::LanesSerial, Mode::LanesBatched] {
            for k in [1, 4] {
                let label = format!("{family:?} {mode:?} k={k}");
                // reuse ~90% of the prompt so an uncached rate would be ~10x inflated
                let h = step_harness_with_cache(family, mode, k, Some((400, 5.0)));
                h.script(REPLY);
                let (status, body) = h.post("/v1/chat/completions", &req);
                assert_eq!(status, 200, "{label}: {body}");

                let evs = events(&body);
                let fin = evs
                    .iter()
                    .find(|e| e.get("gaudium").is_some())
                    .unwrap_or_else(|| panic!("{label}: missing final chunk"));
                let fin_t = fin.get("timings").unwrap();
                let fin_cache = fin_t.get("cache_n").and_then(JsonValue::as_u64).unwrap();
                let fin_prompt = fin_t.get("prompt_n").and_then(JsonValue::as_u64).unwrap();
                let total_prompt = fin_cache + fin_prompt;
                assert!(
                    fin_cache > 0 && fin_prompt > 0 && fin_cache > fin_prompt,
                    "{label}: expected majority-cached prompt, got cache_n={fin_cache} prompt_n={fin_prompt}"
                );
                let fin_ms = fin_t.get("prompt_ms").and_then(JsonValue::as_f64).unwrap();
                let fin_pps = fin_t
                    .get("prompt_per_second")
                    .and_then(JsonValue::as_f64)
                    .unwrap();

                let mid: Vec<&JsonValue> = evs
                    .iter()
                    .filter(|e| e.get("gaudium").is_none() && e.get("timings").is_some())
                    .collect();
                assert!(mid.len() > 1, "{label}: expected multiple mid-stream chunks");
                for (i, c) in mid.iter().enumerate() {
                    let t = c.get("timings").unwrap();
                    let cache_n = t.get("cache_n").and_then(JsonValue::as_u64).unwrap();
                    let prompt_n = t.get("prompt_n").and_then(JsonValue::as_u64).unwrap();
                    let prompt_ms = t.get("prompt_ms").and_then(JsonValue::as_f64).unwrap();
                    let pps = t.get("prompt_per_second").and_then(JsonValue::as_f64).unwrap();
                    assert_eq!(
                        cache_n, fin_cache,
                        "{label} chunk {i}: mid-stream cache_n must match final: {}",
                        c.dump()
                    );
                    assert_eq!(
                        prompt_n, fin_prompt,
                        "{label} chunk {i}: mid-stream prompt_n must match final: {}",
                        c.dump()
                    );
                    assert!(prompt_ms > 0.0, "{label} chunk {i}: prompt_ms={prompt_ms}");
                    let expected_pps = 1e3 * prompt_n as f64 / prompt_ms;
                    let inflated_pps = 1e3 * total_prompt as f64 / prompt_ms;
                    // `prompt_ms` is formatted to 2 decimal places while `prompt_per_second` uses the
                    // unrounded one: the time the rate stands for is within 0.005 ms of `prompt_ms`.
                    // (Compared as times: a mock prefill of a few hundredths of a millisecond makes
                    // the same rounding a large, lopsided error of the rate.)
                    let rate_ms = 1e3 * prompt_n as f64 / pps;
                    assert!(
                        (rate_ms - prompt_ms).abs() <= 0.005 + 1e-3 * rate_ms.max(1e-3),
                        "{label} chunk {i}: prompt_per_second {pps} != prompt_n/prompt_ms {expected_pps} (inflated would be {inflated_pps})"
                    );
                    assert!(
                        pps < inflated_pps * 0.5,
                        "{label} chunk {i}: prompt_per_second {pps} looks inflated toward {inflated_pps}"
                    );
                    if mode == Mode::Single {
                        assert!(
                            (prompt_ms - fin_ms).abs() < 0.02 && (pps - fin_pps).abs() < 0.02,
                            "{label} chunk {i}: single-stream mid ({prompt_ms} ms, {pps} tok/s) != final ({fin_ms} ms, {fin_pps} tok/s)"
                        );
                    }
                }
            }
        }
    }
}
