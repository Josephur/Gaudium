//! The launch feed of a generation served in a lane. An engine's lanes report each request's
//! decode launches as `LaneOut::Step` events (the lane engines' own reporter counts the whole
//! session, not one request). This turns them into the [`LaunchEvent`]s an engine's reporter hands
//! the writers of a request it serves alone (`StreamOut::on_event`, which cuts the stream at whole
//! launches and puts `timings.launches` on every chunk), and keeps the per-launch log the reply's
//! `aseq` is built from (`readout::aseq`), so both serving modes share that code.

use std::time::Instant;

use crate::live_report::{LaunchEvent, LaunchKind, LaunchRec, RequestSummary};

/// One generation's launches as its lane reported them.
#[derive(Debug, Default)]
pub(super) struct LaneLaunches {
    /// The engine reports this generation's decode launches (`LaneOut::Started { steps }`).
    steps: bool,
    /// The generation's first lane run started (`Started`).
    started: Option<Instant>,
    /// Its first token came.
    first: Option<Instant>,
    ttft_ms: f64,
    /// A run started and its first token, which its prefill made (no decode launch's), is still to
    /// come. (A reply resumed after its thinking budget runs a second time.)
    prefill_token_due: bool,
    /// A second prefill or a forced marker splits this request's decode clock.
    discontinuous: bool,
    /// Prompt tokens the generation's first run took over from a held prefix (`PromptCached`).
    prompt_cached: u64,
    /// Prompt tokens in the context of the generation's first run (`PromptRead`).
    prompt_rows: u64,
    /// Tokens covered so far: each run's prefill token and every launch's tokens.
    gen_tokens: u64,
    launches: u64,
    drafted: u64,
    accepted: u64,
    log: Vec<LaunchRec>,
}

impl LaneLaunches {
    /// Keep the completed launches, replacing the trimmed tail by the forced marker.
    pub fn resume_after_cut(&mut self, kept: u64) {
        self.gen_tokens = kept;
        self.discontinuous = true;
    }

    /// A lane run of the generation started; `steps`: its decode launches will be reported.
    /// The generation's first run gives a prefill event at position 0, as an engine's reporter
    /// does at a request's start: a stream that asked for prefill progress gets its first chunk
    /// now, not with the first token (a reader times its TTFT from that chunk).
    pub fn started(&mut self, steps: bool) -> Option<LaunchEvent> {
        self.steps = steps;
        self.prefill_token_due = true;
        if self.started.is_some() {
            self.discontinuous = true;
            return None;
        }
        let now = Instant::now();
        self.started = Some(now);
        Some(self.event(LaunchKind::Prefill, now, (0, 0, 0)))
    }

    /// Prompt tokens the generation's first run took over from a held prefix (not prefilled).
    /// A resumed run after a thinking-budget cut keeps the first run's count (`resumed_report`).
    /// Emits a `Prefill` event so the stream writer records `prompt_cached` before the first token
    /// (also when the engine reports no decode launches).
    pub fn prompt_cached(&mut self, cached: u64) -> Option<LaunchEvent> {
        if self.first.is_some() {
            return None;
        }
        self.prompt_cached = self.prompt_cached.max(cached);
        Some(self.event(LaunchKind::Prefill, Instant::now(), (0, 0, 0)))
    }

    /// The lane read on: `rows` tokens of the prompt are in its context, `cached` of them from a
    /// held prefix. Gives a stream that asked for prefill progress its next chunk.
    // TODO(rusty-bends-overhaul): the position never goes back, also where a prompt is read again
    // from its start, and none comes behind the first token.
    pub fn prompt_read(&mut self, rows: u64, cached: u64) -> Option<LaunchEvent> {
        if self.first.is_none() {
            self.prompt_rows = self.prompt_rows.max(rows);
        }
        self.prompt_cached(cached)
    }

    /// A token of the generation came: the first of a run is its prefill's, covered at once.
    pub fn token(&mut self) -> Option<LaunchEvent> {
        if !self.steps || !self.prefill_token_due {
            return None;
        }
        self.prefill_token_due = false;
        let now = Instant::now();
        if self.first.is_none() {
            self.first = Some(now);
            self.ttft_ms = self
                .started
                .map_or(0.0, |t| now.duration_since(t).as_secs_f64() * 1e3);
        }
        self.gen_tokens += 1;
        Some(self.event(LaunchKind::First, now, (0, 0, 0)))
    }

    /// One decode launch of the generation (`LaneOut::Step`).
    pub fn step(&mut self, emitted: u64, drafted: u64, accepted: u64) -> Option<LaunchEvent> {
        if !self.steps {
            return None;
        }
        let now = Instant::now();
        self.gen_tokens += emitted;
        self.launches += 1;
        self.drafted += drafted;
        self.accepted += accepted;
        let small = |v: u64| v.min(u64::from(u16::MAX)) as u16;
        self.log.push(LaunchRec {
            decode_ms: self.decode_ms(now) as f32,
            emitted: small(emitted),
            drafted: small(drafted),
            accepted: small(accepted),
        });
        Some(self.event(LaunchKind::Step, now, (emitted, drafted, accepted)))
    }

    /// The request's own live rates. A card profile may cover several active lanes.
    /// Only this lane's committed steps contribute to its window.
    pub fn rates(&self, prompt_tokens: u64) -> Option<RequestSummary> {
        if !self.steps {
            return None;
        }
        let mut s = RequestSummary {
            phase: "decode".to_string(),
            prompt_tokens: Some(prompt_tokens),
            gen_tokens: self.gen_tokens,
            launches: self.launches,
            drafted: self.drafted,
            accepted: self.accepted,
            ttft_ms: self.first.map(|_| self.ttft_ms),
            ..RequestSummary::default()
        };
        if !self.discontinuous && self.first.is_some() {
            self.fill_rates(&mut s);
        }
        Some(s)
    }

    fn fill_rates(&self, s: &mut RequestSummary) {
        let Some(last) = self.log.last() else { return };
        // Same window as live_report: retain the last sample at or before
        // the five-second boundary, with at most 4096 endpoints including it.
        // TODO(rusty-bends-overhaul): include each complete step after the left endpoint once.
        let end = last.decode_ms;
        let start = self
            .log
            .partition_point(|r| r.decode_ms <= end - 5000.0)
            .max(self.log.len().saturating_sub(4095));
        let (past, window) = self.log.split_at(start);
        let dt = (end - past.last().map_or(0., |r| r.decode_ms)) as f64;
        if dt <= 0. || window.is_empty() {
            return;
        }
        let (mut tokens, mut drafted, mut accepted) = (0u64, 0u64, 0u64);
        for r in window {
            tokens += u64::from(r.emitted);
            drafted += u64::from(r.drafted);
            accepted += u64::from(r.accepted);
        }
        s.decode_tok_s = Some(tokens as f64 * 1000. / dt);
        s.tok_per_launch = Some(tokens as f64 / window.len() as f64);
        s.ms_per_launch = Some(dt / window.len() as f64);
        if drafted > 0 {
            s.accept_rate = Some(accepted as f64 / drafted as f64);
        }
        s.decode_tok_s_run = Some(self.gen_tokens.saturating_sub(1) as f64 * 1000. / end as f64);
    }

    /// Only a completed request has the engine's method and end-to-end decode clock.
    /// Keep the per-step log for the reply's acceptance sequence.
    pub fn summary(&self, rep: &crate::engine::GenReport) -> Option<RequestSummary> {
        let mut s = self.rates(rep.prompt_tokens as u64)?;
        s.method.clone_from(&rep.method);
        s.log.clone_from(&self.log);
        s.decode_tok_s_run =
            (self.launches > 0 && rep.decode_ms > 0.0 && rep.decode_tok_s.is_finite())
                .then_some(rep.decode_tok_s);
        Some(s)
    }

    fn decode_ms(&self, now: Instant) -> f64 {
        self.first
            .map_or(0.0, |t| now.duration_since(t).as_secs_f64() * 1e3)
    }

    fn event(&self, kind: LaunchKind, now: Instant, launch: (u64, u64, u64)) -> LaunchEvent {
        LaunchEvent {
            kind,
            gen_tokens: self.gen_tokens,
            launches: self.launches,
            drafted: self.drafted,
            accepted: self.accepted,
            launch_emitted: launch.0,
            launch_drafted: launch.1,
            launch_accepted: launch.2,
            decode_ms: self.decode_ms(now),
            ttft_ms: self.ttft_ms,
            prefill_pos: if kind == LaunchKind::Prefill {
                self.prompt_cached.max(self.prompt_rows)
            } else {
                0
            },
            prompt_cached: self.prompt_cached,
            request_ms: self
                .started
                .map_or(0.0, |t| now.duration_since(t).as_secs_f64() * 1e3),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_log(rows: &[(f32, u16, u16, u16)]) -> LaneLaunches {
        let mut lane = LaneLaunches::default();
        lane.started(true);
        lane.token();
        for &(ms, emitted, drafted, accepted) in rows {
            lane.step(u64::from(emitted), u64::from(drafted), u64::from(accepted));
            lane.log.last_mut().unwrap().decode_ms = ms;
        }
        lane
    }

    #[test]
    fn rolling_lane_rates_count_only_whole_launches_after_the_boundary() {
        let lane =
            with_log(&[(500., 4, 6, 3), (1250., 2, 3, 1), (2500., 3, 3, 2), (6250., 1, 1, 0)]);
        let s = lane.rates(127).unwrap();
        assert!(s.log.is_empty());
        assert_eq!(s.prompt_tokens, Some(127));
        assert_eq!((s.launches, s.gen_tokens), (4, 11));
        assert_eq!(s.decode_tok_s, Some(0.8));
        assert_eq!(s.decode_tok_s_run, Some(1.6));
        assert_eq!(s.ms_per_launch, Some(2500.));
        assert_eq!(s.tok_per_launch, Some(2.));
        assert_eq!(s.accept_rate, Some(0.5));

        // Between endpoints include the step straddling the window boundary.
        let s = with_log(&[(100., 1, 0, 0), (1500., 1, 0, 0), (6100., 1, 0, 0)]).rates(1).unwrap();
        assert_eq!(s.ms_per_launch, Some(3000.));
        assert_eq!(s.tok_per_launch, Some(1.));
        assert_eq!(s.accept_rate, None);
    }

    #[test]
    fn lane_rate_window_caps_the_number_of_endpoints_including_its_origin() {
        let mut rows = vec![(1., 2, 7, 1)];
        rows.extend((2..=4096).map(|i| (i as f32, 1, 0, 0)));
        let s = with_log(&rows).rates(1).unwrap();
        assert_eq!(s.launches, 4096);
        assert_eq!(s.accept_rate, None);
        assert_eq!(s.tok_per_launch, Some(1.));
        assert_eq!(s.decode_tok_s, Some(1000.));
    }

    #[test]
    fn lane_final_uses_the_reply_clock_and_method_but_keeps_its_launch_log() {
        let mut lane = with_log(&[(10., 3, 7, 2), (20., 1, 7, 0)]);
        let rep = crate::engine::GenReport {
            method: "dspine K=7".into(),
            prompt_tokens: 233,
            decode_ms: 25.,
            decode_tok_s: 160.,
            ..Default::default()
        };
        let s = lane.summary(&rep).unwrap();
        assert_eq!(s.method, rep.method);
        assert_eq!(s.prompt_tokens, Some(233));
        assert_eq!(s.decode_tok_s_run, Some(160.));
        assert_eq!(s.decode_tok_s, Some(200.));
        assert_eq!(s.log, lane.log);
        lane.resume_after_cut(2);
        lane.started(true);
        lane.token();
        lane.step(1, 0, 0);
        let s = lane.summary(&rep).unwrap();
        assert_eq!(s.decode_tok_s_run, Some(160.));
        assert!(s.decode_tok_s.is_none() && s.ms_per_launch.is_none() && s.accept_rate.is_none());
        assert_eq!(s.log.len(), 3);
    }

    #[test]
    fn no_lane_decode_rate_before_a_timed_launch() {
        for lane in [with_log(&[]), with_log(&[(0., 1, 0, 0)])] {
            let s = lane.summary(&crate::engine::GenReport::default()).unwrap();
            assert!(s.decode_tok_s.is_none() && s.decode_tok_s_run.is_none());
            assert!(s.ms_per_launch.is_none() && s.accept_rate.is_none());
        }
    }

    #[test]
    fn launches_cover_the_prefill_token_and_each_step_and_log_one_record_per_step() {
        let mut l = LaneLaunches::default();
        let pf = l.started(true).unwrap();
        assert_eq!((pf.kind, pf.prefill_pos, pf.gen_tokens), (LaunchKind::Prefill, 0, 0));
        let first = l.token().unwrap();
        assert_eq!((first.kind, first.gen_tokens, first.launches), (LaunchKind::First, 1, 0));
        // only a run's first token is its prefill's
        assert!(l.token().is_none());
        let a = l.step(3, 7, 2).unwrap();
        assert_eq!((a.kind, a.gen_tokens, a.launches, a.launch_emitted), (LaunchKind::Step, 4, 1, 3));
        let b = l.step(1, 7, 0).unwrap();
        assert_eq!((b.gen_tokens, b.launches, b.drafted, b.accepted), (5, 2, 14, 2));
        let s = l.summary(&crate::engine::GenReport::default()).unwrap();
        assert_eq!(s.launches, 2);
        assert_eq!(super::super::readout::aseq(&s.log), "20");
        // a resumed run starts with a prefill token of its own (and no second prefill event)
        assert!(l.started(true).is_none());
        assert_eq!(l.token().unwrap().gen_tokens, 6);
    }

    #[test]
    fn resume_after_trim_retains_counts_and_offsets_the_next_prefill() {
        let mut l = LaneLaunches::default();
        l.started(true);
        l.token();
        l.step(4, 7, 3);
        l.resume_after_cut(3);
        assert!(l.started(true).is_none());
        assert_eq!(l.token().unwrap().gen_tokens, 4);
        let resumed = l.step(1, 0, 0).unwrap();
        assert_eq!((resumed.gen_tokens, resumed.launches, resumed.drafted), (5, 2, 7));
    }

    #[test]
    fn an_engine_without_steps_feeds_nothing() {
        let mut l = LaneLaunches::default();
        // (the prefill event still comes: prefill progress does not depend on launch reports)
        assert!(l.started(false).is_some());
        let cached = l.prompt_cached(256).unwrap();
        assert_eq!(
            (cached.kind, cached.prompt_cached, cached.prefill_pos),
            (LaunchKind::Prefill, 256, 256)
        );
        assert!(l.token().is_none());
        assert!(l.step(2, 0, 0).is_none());
        assert!(l.rates(32).is_none());
        assert!(l.summary(&crate::engine::GenReport::default()).is_none());
    }

    /// The position a reader is told rises to the end of the prompt. It waits where a prompt is read
    /// again from its start, and nothing comes behind the first token.
    #[test]
    fn a_reader_is_told_how_far_the_prompt_is_read() {
        let mut l = LaneLaunches::default();
        assert_eq!(l.started(true).unwrap().prefill_pos, 0);
        let mut at = |rows, cached| l.prompt_read(rows, cached).map(|e| (e.kind, e.prefill_pos, e.prompt_cached));
        for (rows, told) in [(768, 768), (1024, 1024), (512, 1024), (1500, 1500)] {
            assert_eq!(at(rows, 256), Some((LaunchKind::Prefill, told, 256)));
        }
        assert_eq!(l.token().unwrap().prompt_cached, 256);
        assert!(l.prompt_read(1600, 256).is_none());
        // (a run resumed behind a thinking budget reads its prompt again)
        assert!(l.started(true).is_none() && l.prompt_read(700, 600).is_none());
        assert_eq!(l.step(1, 0, 0).unwrap().prompt_cached, 256);
    }

    #[test]
    fn prompt_cached_propagates_to_first_and_step_events_and_survives_resume() {
        let mut l = LaneLaunches::default();
        let pf0 = l.started(true).unwrap();
        assert_eq!((pf0.kind, pf0.prompt_cached, pf0.prefill_pos), (LaunchKind::Prefill, 0, 0));
        let pf1 = l.prompt_cached(28_160).unwrap();
        assert_eq!(
            (pf1.kind, pf1.prompt_cached, pf1.prefill_pos),
            (LaunchKind::Prefill, 28_160, 28_160)
        );
        let first = l.token().unwrap();
        assert_eq!((first.kind, first.prompt_cached), (LaunchKind::First, 28_160));
        let step1 = l.step(3, 7, 2).unwrap();
        assert_eq!((step1.kind, step1.prompt_cached), (LaunchKind::Step, 28_160));
        // a resumed run (thinking budget) must not overwrite the request's prompt_cached
        assert!(l.started(true).is_none());
        assert!(l.prompt_cached(28_500).is_none());
        let first2 = l.token().unwrap();
        assert_eq!(first2.prompt_cached, 28_160);
        let step2 = l.step(2, 7, 1).unwrap();
        assert_eq!(step2.prompt_cached, 28_160);

        // a cold first run stays 0 even if a resumed run hits the prefix cache
        let mut cold = LaneLaunches::default();
        assert!(cold.started(true).is_some());
        assert_eq!(cold.token().unwrap().prompt_cached, 0);
        assert!(cold.started(true).is_none());
        assert!(cold.prompt_cached(128).is_none());
        assert_eq!(cold.token().unwrap().prompt_cached, 0);
        assert_eq!(cold.step(1, 0, 0).unwrap().prompt_cached, 0);
    }
}
