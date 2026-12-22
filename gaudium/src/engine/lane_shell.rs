//! What every engine family's lanes share around their own steps: a lane request's run state
//! ([`LaneCore`]), its tokens, cancellation and report, the `/slots` view, and the live record's
//! lane lifecycle.
//!
//! A family's `Run` holds a `LaneCore` as its `core` field and derefs to it ([`lane_run!`]), so
//! its steps read `run.generated` or call `run.emit(tok)` as before; the family keeps only what
//! its architecture adds (recurrent parity, drafters, host picks, prefix reuse).

use std::hash::Hash;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::core::budget::SequenceBudget;
use crate::core::lanes::LaneTable;
use crate::engine::graph_shared::step_rates;
use crate::engine::{GenParams, GenReport, LaneDone, LaneFeed, LaneOut, LaneSteps, LaneView};
use crate::live_profile::Traffic;
use crate::live_report::LiveReporter;

/// The request state every family's lane run shares.
pub(crate) struct LaneCore {
    pub id: u64,
    pub params: GenParams,
    pub cancel: Arc<AtomicBool>,
    pub out: Box<dyn FnMut(LaneOut) + Send>,
    pub prompt_len: u64,
    pub budget: SequenceBudget,
    pub eos: Vec<i32>,
    /// Rows written so far: the next step reads `cur_tok` at this position.
    pub cursor: u64,
    pub cur_tok: i32,
    /// Does the card sample this lane's tokens (else it picks greedily)?
    pub sampled: bool,
    pub generated: Vec<i32>,
    pub stopped_by_eos: bool,
    pub stopped_by_cancel: bool,
    pub ttft_ms: f64,
    pub prefill_tok_s: f64,
    /// Compile time of recipes the request's prompt waited for.
    pub ttft_recipe_ms: f64,
    pub t_decode: Option<Instant>,
    /// Decode launches the request took part in.
    pub steps: u64,
    /// Prompt tokens served from the lane's kept prefix.
    pub reused: u64,
    /// Drafts verified, and accepted, over the request (speculative lanes).
    pub drafted: u64,
    pub accepted: u64,
    /// The decode launches reported to the request so far (`LaneOut::Step`).
    pub lane_steps: LaneSteps,
    /// `--circuit-breaker`: the request's watcher. A request it ends stops as a cancelled one
    /// does and fails with its reason.
    pub breaker: Option<Arc<crate::circuit_breaker::Breaker>>,
}

impl LaneCore {
    /// A request of `prompt_len` tokens entering a lane: nothing generated, timed or reported
    /// yet, cursor 0. A family sets what else it knows with struct update syntax.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        id: u64,
        params: GenParams,
        cancel: Arc<AtomicBool>,
        out: Box<dyn FnMut(LaneOut) + Send>,
        prompt_len: u64,
        budget: SequenceBudget,
        eos: Vec<i32>,
        breaker: Option<Arc<crate::circuit_breaker::Breaker>>,
    ) -> Self {
        Self {
            id,
            params,
            cancel,
            out,
            prompt_len,
            budget,
            eos,
            cursor: 0,
            cur_tok: 0,
            sampled: false,
            generated: Vec::new(),
            stopped_by_eos: false,
            stopped_by_cancel: false,
            ttft_ms: 0.0,
            prefill_tok_s: 0.0,
            ttft_recipe_ms: 0.0,
            t_decode: None,
            steps: 0,
            reused: 0,
            drafted: 0,
            accepted: 0,
            lane_steps: LaneSteps::default(),
            breaker,
        }
    }

    /// The lane's request ends after this token (or before the next one).
    pub(crate) fn done(&self) -> bool {
        crate::core::lanes::run_done(
            self.stopped_by_eos,
            self.stopped_by_cancel,
            self.budget.remaining(),
        )
    }

    /// Reports the decode launches whose tokens were handed over since the last call.
    pub(crate) fn report_steps(&mut self) {
        LaneSteps::report(
            &mut self.lane_steps,
            self.generated.len() as u64,
            self.drafted,
            self.accepted,
            &mut self.out,
        );
    }

    /// Notes a cancellation of the request (or its circuit breaker's end); whether it ends is
    /// then `done`'s decision.
    pub(crate) fn observe_cancel(&mut self) {
        self.stopped_by_cancel |= self.cancel.load(Ordering::Relaxed) || self.broken();
    }

    /// Has the request's circuit breaker ended it?
    pub(crate) fn broken(&self) -> bool {
        self.breaker.as_ref().is_some_and(|b| b.ended())
    }

    /// The circuit breaker's reason, when it ended the request.
    pub(crate) fn broken_why(&self) -> Option<String> {
        let b = self.breaker.as_ref().filter(|b| b.ended())?;
        Some(b.why().unwrap_or_else(|| "circuit breaker".into()))
    }

    /// Runs `tok` through the circuit breaker's loop detector: `false` (and the request stops as
    /// a cancelled one does) when the breaker ends the request at this token.
    #[inline]
    pub(crate) fn admit_token(&mut self, tok: i32) -> bool {
        if crate::circuit_breaker::passes(self.breaker.as_deref(), tok) {
            true
        } else {
            self.stopped_by_cancel = true;
            false
        }
    }

    /// Hands one admitted token to the request: budget, history, stream, the next step's input,
    /// and the end-of-sequence stop.
    #[inline]
    pub(crate) fn hand_over(&mut self, tok: i32) {
        self.budget.record_emitted(1);
        self.generated.push(tok);
        (self.out)(LaneOut::Token(tok));
        self.cur_tok = tok;
        if self.params.stop_on_eos && self.eos.contains(&tok) {
            self.stopped_by_eos = true;
        }
    }

    /// Takes one generated token (through the circuit breaker's loop detector first: a token it
    /// ends the request at is not handed over).
    pub(crate) fn emit(&mut self, tok: i32) {
        if self.admit_token(tok) {
            self.hand_over(tok);
        }
    }

    /// The request half of the lane's `/slots` row.
    pub(crate) fn job_view(&self) -> LaneJobView {
        LaneJobView {
            id: self.id,
            prompt_tokens: self.prompt_len,
            generated: self.generated.len() as u64,
            reused: self.reused,
        }
    }

    /// The report of a request that ended normally: its tokens (taken from the run), timings,
    /// stops, launches and drafts, under `method`. The launches not yet reported are reported
    /// first, while the run still holds its tokens.
    pub(crate) fn report(&mut self, method: String) -> GenReport {
        self.report_steps();
        let decode_ms = self
            .t_decode
            .map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
        let n_dec = self.generated.len().saturating_sub(1) as u64;
        let rates = step_rates(n_dec, self.steps, decode_ms);
        GenReport {
            prompt_tokens: self.prompt_len as usize,
            generated_tokens: std::mem::take(&mut self.generated),
            ttft_ms: self.ttft_ms,
            prefill_tok_s: self.prefill_tok_s,
            decode_ms,
            decode_tok_s: rates.decode_tok_s,
            ms_per_step: rates.ms_per_step,
            stopped_by_eos: self.stopped_by_eos,
            stopped_by_cancel: self.stopped_by_cancel,
            launches: self.steps,
            tokens_per_launch: rates.tokens_per_launch,
            drafted: self.drafted,
            draft_accepted: self.accepted,
            method,
            ttft_recipe_ms: self.ttft_recipe_ms,
            ..GenReport::default()
        }
    }

    /// Sends the request's last `Step`, then `done` (its [`done_event`]).
    pub(crate) fn finish(&mut self, done: LaneOut) {
        self.report_steps();
        (self.out)(done);
    }
}

/// `impl Deref<Target = LaneCore>` (and `DerefMut`) for a family's run type, which holds its
/// `LaneCore` as `core`.
macro_rules! lane_run {
    ($run:ty) => {
        impl std::ops::Deref for $run {
            type Target = $crate::engine::lane_shell::LaneCore;
            fn deref(&self) -> &Self::Target {
                &self.core
            }
        }
        impl std::ops::DerefMut for $run {
            fn deref_mut(&mut self) -> &mut Self::Target {
                &mut self.core
            }
        }
    };
}
pub(crate) use lane_run;

/// The `Done` event of a lane request.
pub(crate) fn done_event(
    report: Result<GenReport, String>,
    vision: Option<crate::vision::VisionReport>,
    prefix: Option<crate::engine::qwen3::prefix_cache::PrefixStats>,
) -> LaneOut {
    LaneOut::Done(Box::new(LaneDone {
        report,
        vision,
        prefix,
        host_tier: None,
    }))
}

/// Every lane's decode launches handed over since the last report.
pub(crate) fn report_steps<R: std::ops::DerefMut<Target = LaneCore>>(runs: &mut [Option<R>]) {
    for run in runs.iter_mut().flatten() {
        run.report_steps();
    }
}

/// An engine serving lanes: its live record and, once its lanes are set up, their table.
pub(crate) trait LaneHost {
    fn live(&self) -> &LiveReporter;
    fn lane_table(&self) -> Option<&LaneTable>;
}

/// A family's byte model of one batched lane launch of step `K`, from the graph description its
/// recipe is compiled from (no compile, no device). Report-only: it feeds the live record's HBM
/// flow and step split, and the live record builds it once per key ([`mark_launch`],
/// [`step_bytes`]).
pub(crate) trait LaneBytes<K: Hash>: LaneHost {
    /// The family's name in the live record's traffic-cache key.
    const FAMILY: &'static str;
    fn lane_bytes(&self, key: &K) -> Traffic;
}

/// The live record's traffic-cache key of `E`'s batched step `key`.
fn bytes_key<K: Hash, E: LaneBytes<K>>(key: &K) -> u64 {
    crate::live_report::lane_key(&(E::FAMILY, key))
}

/// The live record's mark of a lane launch of step `key`, with its byte model.
pub(crate) fn mark_launch<K: Hash, E: LaneBytes<K>>(eng: &E, key: &K) {
    eng.live()
        .launch_begin_with(bytes_key::<K, E>(key), || eng.lane_bytes(key));
}

/// The live record's step of a launch of `key` the loop did not mark (it keeps launches in
/// flight): `(emitted, drafted, accepted)` tokens, with the launch's byte model.
pub(crate) fn step_bytes<K: Hash, E: LaneBytes<K>>(
    eng: &E,
    (emitted, drafted, accepted): (u64, u64, u64),
    key: &K,
) {
    eng.live()
        .step_with(emitted, drafted, accepted, bytes_key::<K, E>(key), || {
            eng.lane_bytes(key)
        });
}

/// [`step_bytes`] with the launch's start and submission instants, taken on the launch itself.
pub(crate) fn step_timed_bytes<K: Hash, E: LaneBytes<K>>(
    eng: &E,
    (emitted, drafted, accepted): (u64, u64, u64),
    (begin, submitted): (Instant, Instant),
    key: &K,
) {
    let id = bytes_key::<K, E>(key);
    eng.live()
        .step_timed_with(emitted, drafted, accepted, begin, submitted, id, || {
            eng.lane_bytes(key)
        });
}

/// Is the lane being started or ended the only busy one (the live record's lifecycle)? Without
/// lanes the engine serves one request at a time.
fn alone(table: Option<&LaneTable>) -> bool {
    table.is_none_or(|t| t.busy() <= 1)
}

/// [`alone`] of `eng`'s lanes.
pub(crate) fn live_alone(eng: &impl LaneHost) -> bool {
    alone(eng.lane_table())
}

/// How a request ended, as the live record's `outcome` names it.
// TODO(rusty-bends-overhaul): a failed request is "error" whatever else it did; else a cancelled
// one (by the client or its circuit breaker) is "cancelled"; else "done".
pub(crate) fn outcome(failed: bool, cancelled: bool) -> &'static str {
    match (failed, cancelled) {
        (true, _) => "error",
        (false, true) => "cancelled",
        (false, false) => "done",
    }
}

/// Ends the live record's request (`outcome`, see [`outcome`]) when the ending lane was the only
/// busy one.
pub(crate) fn live_end(eng: &impl LaneHost, outcome: &str) {
    if live_alone(eng) {
        eng.live().end_request_with(outcome);
    }
}

/// The request half of one lane's `/slots` row.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct LaneJobView {
    pub id: u64,
    pub prompt_tokens: u64,
    pub generated: u64,
    pub reused: u64,
}

/// The `/slots` view of `n` lanes: each lane's table state, plus its request (`job(i)`) if any.
pub(crate) fn lane_views(
    table: &LaneTable,
    n: usize,
    mut job: impl FnMut(usize) -> Option<LaneJobView>,
) -> Vec<LaneView> {
    (0..n)
        .map(|i| {
            let base = LaneView {
                state: table.state_name(i),
                busy: table.is_busy(i),
                ..LaneView::default()
            };
            match job(i) {
                Some(j) => LaneView {
                    job: Some(j.id),
                    prompt_tokens: j.prompt_tokens,
                    generated: j.generated,
                    reused: j.reused,
                    ..base
                },
                None => base,
            }
        })
        .collect()
}

/// The `/slots` view of a family's lanes: a decoding lane's run, else what `pending(i)` says of
/// a lane whose prompt is being prefilled.
pub(crate) fn run_views<R: std::ops::Deref<Target = LaneCore>>(
    table: &LaneTable,
    n: usize,
    runs: &[Option<R>],
    mut pending: impl FnMut(usize) -> Option<LaneJobView>,
) -> Vec<LaneView> {
    lane_views(table, n, |i| match runs.get(i).and_then(Option::as_ref) {
        Some(r) => Some(r.job_view()),
        None => pending(i),
    })
}

/// Publishes the lanes' view to the live record and the feed.
pub(crate) fn publish(eng: &impl LaneHost, feed: &mut dyn LaneFeed, view: &[LaneView]) {
    eng.live().lane_view(view);
    feed.lanes(view);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn core(out: Box<dyn FnMut(LaneOut) + Send>) -> LaneCore {
        let params = GenParams {
            max_new: 3,
            stop_on_eos: true,
            ..Default::default()
        };
        LaneCore::new(
            7,
            params,
            Arc::new(AtomicBool::new(false)),
            out,
            5,
            SequenceBudget::admit(5, Some(3), 4096).unwrap(),
            vec![2],
            None,
        )
    }

    #[test]
    fn lane_views_fill_the_request_half_only_for_occupied_lanes() {
        let t = LaneTable::new(3);
        let v = lane_views(&t, 3, |i| {
            (i == 1).then_some(LaneJobView {
                id: 9,
                prompt_tokens: 4,
                generated: 2,
                reused: 1,
            })
        });
        assert_eq!(v.len(), 3);
        assert!(v[0].job.is_none() && v[2].job.is_none());
        assert_eq!(
            (v[1].job, v[1].prompt_tokens, v[1].generated, v[1].reused),
            (Some(9), 4, 2, 1)
        );
    }

    #[test]
    fn a_run_hands_over_tokens_stops_at_eos_and_reports_once() {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        let mut c = core(Box::new(move |ev| {
            log.lock().unwrap().push(match ev {
                LaneOut::Token(t) => format!("t{t}"),
                LaneOut::Step { .. } => "step".into(),
                LaneOut::Done(d) => {
                    format!("done {}", d.report.map_or(0, |r| r.generated_tokens.len()))
                }
                _ => "other".into(),
            })
        }));
        c.cur_tok = 1;
        c.steps = 2;
        c.emit(5);
        assert!(!c.done());
        c.emit(2);
        assert!(c.stopped_by_eos && c.done() && c.cur_tok == 2);
        let view = c.job_view();
        assert_eq!((view.id, view.prompt_tokens, view.generated), (7, 5, 2));
        let r = c.report("K=0 BF16 greedy".into());
        assert_eq!(
            (
                r.prompt_tokens,
                r.generated_tokens.clone(),
                r.launches,
                r.stopped_by_eos
            ),
            (5, vec![5, 2], 2, true)
        );
        assert!(c.generated.is_empty(), "the report takes the tokens");
        c.finish(done_event(Ok(r), None, None));
        let seen = seen.lock().unwrap();
        assert_eq!(seen.first().map(String::as_str), Some("t5"));
        assert_eq!(seen.last().map(String::as_str), Some("done 2"));
        // a cancellation is noted, not acted on
        c.stopped_by_eos = false;
        c.cancel.store(true, Ordering::Relaxed);
        c.observe_cancel();
        assert!(c.stopped_by_cancel && c.broken_why().is_none());
    }

    struct Host {
        live: LiveReporter,
        table: LaneTable,
    }
    impl LaneHost for Host {
        fn live(&self) -> &LiveReporter {
            &self.live
        }
        fn lane_table(&self) -> Option<&LaneTable> {
            Some(&self.table)
        }
    }

    /// A lane request that ends cancelled is recorded as such (three families recorded every lane
    /// end as "done"), and only the last busy lane ends the live record's request.
    #[test]
    fn a_cancelled_lane_request_ends_the_live_record_as_cancelled() {
        let dir = std::env::temp_dir().join(format!("gaudium_lane_shell_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut h = Host {
            live: LiveReporter::in_dir(&dir, "gaudium-rust", "test", "engine", false),
            table: LaneTable::new(2),
        };
        let read = |h: &Host| {
            let v =
                crate::json::parse_json(&std::fs::read_to_string(h.live.path().unwrap()).unwrap())
                    .unwrap();
            let get = |k: &str| v.get(k).and_then(|x| x.as_str()).map(str::to_string);
            (get("phase"), get("outcome"))
        };
        h.table.admit(0, false).unwrap();
        h.table.admit(1, false).unwrap();
        h.live.begin_request(4, "K=0 BF16 greedy", "");
        live_end(&h, outcome(false, true));
        assert_eq!(read(&h).1, None, "another lane is still busy");
        h.table.fail(1).unwrap();
        h.table.release(1).unwrap();
        live_end(&h, outcome(false, true));
        assert_eq!(read(&h), (Some("idle".into()), Some("cancelled".into())));
        drop(h);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_live_outcome_names_errors_then_cancellations() {
        assert_eq!(outcome(false, false), "done");
        assert_eq!(outcome(false, true), "cancelled");
        assert_eq!(outcome(true, true), "error");
        assert_eq!(outcome(true, false), "error");
        let mut t = LaneTable::new(2);
        assert!(alone(None) && alone(Some(&t)));
        t.admit(0, false).unwrap();
        assert!(alone(Some(&t)));
        t.admit(1, false).unwrap();
        assert!(!alone(Some(&t)));
    }
}
