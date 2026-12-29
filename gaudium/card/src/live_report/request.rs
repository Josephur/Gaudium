//! Request, multi-lane, prefill, decode-step, and launch-profile reporting on
//! [`LiveReporter`], plus the in-process read handle [`ProfileHandle`].

use std::sync::Arc;

use crate::card_meter::Report;
use crate::live_profile::{self, Traffic};

use super::state::{cached_traffic, notify, PREFILL_KEY_BIT};
use super::writer::request_write;
use super::*;

impl LiveReporter {
    pub fn begin_request(
        &self,
        prompt_tokens: u64,
        method: impl Into<String>,
        notes: impl Into<String>,
    ) {
        self.reset_request(prompt_tokens, method, notes);
        if let Some(s) = &self.shared {
            request_write(s, true);
        }
    }

    // Lane admission publishes once, after installing its cursor and count.
    fn reset_request(&self, prompt_tokens: u64, method: impl Into<String>, notes: impl Into<String>) {
        if let Some(s) = &self.shared {
            {
                let mut st = s.state.lock().unwrap();
                st.lanes = None;
                st.phase = "prefill".to_string();
                st.prompt_tokens = Some(prompt_tokens);
                st.prompt_cached = 0;
                st.gen_tokens = 0;
                st.first_n = 0;
                st.launches = 0;
                st.drafted = 0;
                st.accepted = 0;
                st.ttft_ms = None;
                st.rate = None;
                st.rate_run = None;
                st.tok_per_launch = None;
                st.ms_per_launch = None;
                st.accept_rate = None;
                st.method = method.into();
                let n = notes.into();
                let has_notes = !n.is_empty();
                if !n.is_empty() {
                    st.notes = n;
                }
                st.t_begin_s = st.origin.elapsed().as_secs_f64();
                st.clear_profile();
                st.samples.clear();
                st.on_begin_request(has_notes);
            }
            s.count(Report::Begin);
        }
    }

    /// The owner's busy count includes this lane. A lane view may already include it too.
    // TODO(rusty-bends-overhaul): admissions and snapshots assign the same absolute count.
    pub fn begin_lane(&self, lane: usize, prompt: u64, method: &str, running: usize) {
        let Some(s) = &self.shared else { return };
        let alone = running == 1;
        if alone {
            self.reset_request(prompt, method, "");
        }
        {
            let mut st = s.state.lock().unwrap();
            if !alone {
                // A new prompt must not reset the rolling launch samples or generation totals.
                if st.lanes.as_ref().is_none_or(|l| l.cursors.is_empty()) {
                    st.prompt_tokens = Some(0);
                    st.prompt_cached = 0;
                    st.prefill_samples.clear();
                    st.prefill_seen = false;
                    st.prefill_done = 0;
                    st.t_begin_s = st.origin.elapsed().as_secs_f64();
                    st.timeline.reset();
                    st.clear_profile();
                    st.req_seq += 1;
                }
                st.prompt_tokens = Some(st.prompt_tokens.unwrap_or(0) + prompt);
                st.phase = "prefill".into();
                st.method = method.into();
            }
            let l = st.lanes.get_or_insert_with(Lanes::default);
            l.joined |= !alone;
            l.current = lane;
            l.cursors.insert(lane, 0);
            l.running = running;
        }
        self.report_prefill(0, true);
    }

    /// Workers without a lane view publish the count after removing the request.
    // TODO(rusty-bends-overhaul): only the last release ends the session and closes its counters.
    pub fn end_lane(&self, lane: usize, remaining: usize, outcome: &str) {
        if remaining == 0 {
            self.end_request_with(outcome);
            return;
        }
        let Some(s) = &self.shared else { return };
        let mut st = s.state.lock().unwrap();
        let Some(l) = &mut st.lanes else { return };
        l.cursors.remove(&lane);
        l.running = remaining;
        drop(st);
        request_write(s, true);
    }

    /// Interleaved prefill slices can belong to different prompts.
    pub fn select_prefill_lane(&self, lane: usize) {
        if let Some(s) = &self.shared {
            if let Some(l) = &mut s.state.lock().unwrap().lanes {
                l.current = lane;
            }
        }
    }

    pub fn lane_view(&self, view: &[LaneView]) {
        let Some(s) = &self.shared else { return };
        let mut st = s.state.lock().unwrap();
        let Some(l) = &mut st.lanes else { return };
        let n = view.iter().filter(|v| v.busy).count();
        let changed = n != l.running;
        l.running = n;
        if let Some(max) = view.iter().filter(|v| v.busy && v.generated > 0)
            .map(|v| v.prompt_tokens + v.generated).max() {
            l.context = Some(max);
        }
        l.cursors.retain(|&i, _| view.get(i).is_some_and(|v| v.state == "prefill"));
        drop(st);
        if changed {
            request_write(s, true);
        }
    }

    /// Every lane emits a first token, but only the first starts the decode clock.
    pub fn lane_first(&self, ttft_ms: f64) {
        let Some(s) = &self.shared else { return };
        let mut st = s.state.lock().unwrap();
        if st.first_n == 0 {
            drop(st);
            self.first_token(Some(ttft_ms), 1);
            return;
        }
        let t = st.origin.elapsed().as_secs_f64();
        st.first_n += 1;
        st.gen_tokens += 1;
        st.ttft_ms = Some(ttft_ms);
        st.phase = "decode".into();
        // the step that made this token is another lane's too, and ends when the engine reports it
        let step = st.t_prev_tokens.filter(|_| live_profile::marked());
        st.on_first_token(t);
        st.t_prev_tokens = step.or(Some(t));
        drop(st);
        request_write(s, true);
    }

    /// What the card ran since the last step decoded nothing: the next step begins here.
    // TODO(rusty-bends-overhaul): a step's time and its parts begin at the same moment.
    pub fn no_step(&self) {
        let Some(s) = &self.shared else { return };
        let mut st = s.state.lock().unwrap();
        live_profile::begin_steps();
        let t = st.origin.elapsed().as_secs_f64();
        st.t_prev_tokens = st.t_prev_tokens.map(|_| t);
    }

    pub fn set_cached(&self, cached_tokens: u64) {
        if let Some(s) = &self.shared {
            {
                let mut st = s.state.lock().unwrap();
                st.prompt_cached = cached_tokens;
                st.prefill_done = st.prefill_done.max(cached_tokens);
                if let Some(l) = &mut st.lanes {
                    l.cursors.insert(l.current, cached_tokens);
                }
            }
            request_write(s, true);
        }
    }

    pub fn first_token(&self, ttft_ms: Option<f64>, tokens: u64) {
        if let Some(s) = &self.shared {
            s.count(Report::First);
            live_profile::begin_steps();
            let ev = {
                let mut st = s.state.lock().unwrap();
                let t = st.origin.elapsed().as_secs_f64();
                st.ttft_ms = Some(ttft_ms.unwrap_or_else(|| (t - st.t_begin_s) * 1e3));
                st.phase = "decode".to_string();
                st.gen_tokens = tokens;
                st.first_n = tokens;
                st.t_first_s = t;
                st.samples.clear();
                st.samples.push_back(StepSample {
                    t_s: t,
                    decode_tokens: 0,
                    launches: 0,
                    drafted: 0,
                    accepted: 0,
                });
                st.on_first_token(t);
                st.launch_event(LaunchKind::First, t, (0, 0, 0))
            };
            notify(s, &ev);
            request_write(s, true);
        }
    }

    pub fn step(&self, emitted: u64, drafted: u64, accepted: u64) {
        self.step_traffic(emitted, drafted, accepted, None);
    }

    /// `step` for a launch the decode loop did not mark (it keeps launches in flight, as the
    /// batched lane steps do), with its byte model: `build` returns the traffic of the launch
    /// this call consumes (built once per `key`, see [`lane_key`], then reused). Used in place of
    /// a [`LaunchModel`], whose key (drafts and position of one stream) cannot name a batched
    /// launch. A launch mark left pending is dropped: this launch was not marked.
    /// Records a decode launch whose start (`begin`) and submission (`submitted`) instants were
    /// captured on the launch object itself (supports async queue-ahead without colliding on the
    /// single-slot `launch_begin`/`launch_submitted` markers).
    #[allow(clippy::too_many_arguments)]
    pub fn step_timed_with(
        &self,
        emitted: u64,
        drafted: u64,
        accepted: u64,
        begin: Instant,
        submitted: Instant,
        key: u64,
        build: impl FnOnce() -> Traffic,
    ) {
        let Some(s) = &self.shared else {
            note_progress();
            return;
        };
        let tr = cached_traffic(s, key, build);
        {
            let mut st = s.state.lock().unwrap();
            let tb = begin.saturating_duration_since(st.origin).as_secs_f64();
            let ts = submitted
                .saturating_duration_since(st.origin)
                .as_secs_f64()
                .max(tb);
            st.t_launch_begin = Some(tb);
            st.t_launch_submitted = Some(ts);
            st.cur_traffic = Some((key, Arc::clone(&tr)));
            st.profile_auto = true;
        }
        self.step_traffic(emitted, drafted, accepted, Some((key, tr)));
    }

    pub fn step_with(
        &self,
        emitted: u64,
        drafted: u64,
        accepted: u64,
        key: u64,
        build: impl FnOnce() -> Traffic,
    ) {
        let Some(s) = &self.shared else {
            note_progress();
            return;
        };
        let tr = cached_traffic(s, key, build);
        {
            let mut st = s.state.lock().unwrap();
            st.t_launch_begin = None;
            st.t_launch_submitted = None;
        }
        self.step_traffic(emitted, drafted, accepted, Some((key, tr)));
    }

    fn step_traffic(
        &self,
        emitted: u64,
        drafted: u64,
        accepted: u64,
        explicit: Option<(u64, Arc<Traffic>)>,
    ) {
        note_progress(); // every decode launch is progress, also between record writes
        let Some(s) = &self.shared else { return };
        // An unmarked launch takes its byte model from the caller (`step_with`), else from the
        // engine's `LaunchModel`, if it set one.
        let modelled = if explicit.is_some() {
            explicit
        } else {
            let (unmarked, pos) = {
                let st = s.state.lock().unwrap();
                (
                    st.t_launch_begin.is_none(),
                    st.prompt_tokens.unwrap_or(0) + st.gen_tokens.saturating_sub(1),
                )
            };
            if unmarked {
                let key = s
                    .model
                    .lock()
                    .unwrap()
                    .as_ref()
                    .and_then(|m| m.key(drafted, pos));
                key.map(|k| {
                    let ck = k | MODEL_KEY_BIT;
                    (
                        ck,
                        cached_traffic(s, ck, || {
                            s.model
                                .lock()
                                .unwrap()
                                .as_ref()
                                .map_or_else(Traffic::default, |m| m.build(k))
                        }),
                    )
                })
            } else {
                None
            }
        };
        s.count(Report::Step);
        let (due, ev) = {
            let mut st = s.state.lock().unwrap();
            let t = st.origin.elapsed().as_secs_f64();
            if st.t_launch_begin.is_none() {
                st.cur_traffic = modelled;
                if st.cur_traffic.is_some() {
                    st.profile_auto = true;
                }
            }
            if st.samples.is_empty() {
                st.t_first_s = t;
                st.samples.push_back(StepSample {
                    t_s: t,
                    decode_tokens: 0,
                    launches: 0,
                    drafted: 0,
                    accepted: 0,
                });
            }
            st.gen_tokens += emitted;
            st.launches += 1;
            st.drafted += drafted;
            st.accepted += accepted;
            let prev_d = st.samples.back().map_or(0, |b| b.decode_tokens);
            let launches = st.launches;
            let drafted_tot = st.drafted;
            let accepted_tot = st.accepted;
            st.samples.push_back(StepSample {
                t_s: t,
                decode_tokens: prev_d + emitted,
                launches,
                drafted: drafted_tot,
                accepted: accepted_tot,
            });
            while st.samples.len() > 2 && st.samples[1].t_s <= t - 5.0 {
                st.samples.pop_front();
            }
            if st.samples.len() > 4096 {
                st.samples.pop_front();
            }
            let r = *st.samples.front().unwrap();
            let l = *st.samples.back().unwrap();
            let dt = l.t_s - r.t_s;
            let nl = l.launches.saturating_sub(r.launches);
            let dd = l.decode_tokens.saturating_sub(r.decode_tokens);
            let dr = l.drafted.saturating_sub(r.drafted);
            let da = l.accepted.saturating_sub(r.accepted);

            st.rate = if dt > 0.0 { Some(dd as f64 / dt) } else { None };
            st.tok_per_launch = if nl > 0 {
                Some(dd as f64 / nl as f64)
            } else {
                None
            };
            st.ms_per_launch = if nl > 0 {
                Some(dt * 1e3 / nl as f64)
            } else {
                None
            };
            st.accept_rate = if dr > 0 {
                Some(da as f64 / dr as f64)
            } else {
                None
            };
            let run_dt = t - st.t_first_s;
            st.rate_run = if run_dt > 0.0 {
                Some(st.gen_tokens.saturating_sub(st.first_n) as f64 / run_dt)
            } else {
                None
            };
            st.on_step(t);
            st.phase = "decode".to_string();
            if st.launch_log.len() < LAUNCH_LOG_MAX {
                let decode_ms = ((t - st.t_first_s) * 1e3).max(0.0) as f32;
                st.launch_log.push(LaunchRec {
                    decode_ms,
                    emitted: emitted.min(u64::from(u16::MAX)) as u16,
                    drafted: drafted.min(u64::from(u16::MAX)) as u16,
                    accepted: accepted.min(u64::from(u16::MAX)) as u16,
                });
            }
            (
                (t - st.last_write_s) >= 1.0,
                st.launch_event(LaunchKind::Step, t, (emitted, drafted, accepted)),
            )
        };
        notify(s, &ev);
        if due {
            request_write(s, false);
        }
    }

    /// Sets (or clears) the byte model of the launches the decode loop does not mark; see
    /// [`LaunchModel`]. Call it before the request's first `step`.
    pub fn set_launch_model(&self, model: Option<Box<dyn LaunchModel>>) {
        if let Some(s) = &self.shared {
            *s.model.lock().unwrap() = model;
        }
    }

    pub fn end_request(&self) {
        self.end_request_with("done");
    }

    /// Like `end_request`, recording how the request ended (`"done"`, `"cancelled"`, `"error"`,
    /// ...) in the record's `outcome` field. Call exactly one of the two on every exit path of a
    /// request (normal end, cancellation, error return), after the last launch is synchronised.
    pub fn end_request_with(&self, outcome: &str) {
        if let Some(s) = &self.shared {
            s.count(Report::End);
            {
                let mut st = s.state.lock().unwrap();
                st.phase = "idle".to_string();
                st.on_end_request(outcome);
            }
            request_write(s, true);
        }
    }

    /// Changes the method label during a request (e.g. an adaptive speculative mode switching
    /// its draft length); written with the next record.
    pub fn set_method(&self, method: impl Into<String>) {
        if let Some(s) = &self.shared {
            s.state.lock().unwrap().method = method.into();
        }
    }

    /// Prefill progress: `done_tokens` prompt tokens of the current request are now in the
    /// model's context (prefix reuse included). Call once per synchronised prefill tile, never
    /// per launch. The record's `context_pos` follows it while the phase is `prefill`, and
    /// `prefill_tok_s` (rolling ~5 s) / `prefill_tok_s_run` (whole prefill so far) are derived
    /// from the call times. Written at most once per second.
    pub fn prefill_progress(&self, done_tokens: u64) {
        self.report_prefill(done_tokens, false);
    }

    fn report_prefill(&self, done_tokens: u64, admission: bool) {
        let Some(s) = &self.shared else { return };
        s.count_rows(done_tokens);
        let (first, ev) = {
            let mut st = s.state.lock().unwrap();
            let t = st.origin.elapsed().as_secs_f64();
            let first = st.on_prefill(t, done_tokens);
            (first, st.launch_event(LaunchKind::Prefill, t, (0, 0, 0)))
        };
        notify(s, &ev);
        request_write(s, first || admission);
    }

    /// `prefill_progress` plus the byte model of the tile that just finished: its `launches`
    /// launches together moved the traffic `build` returns (built once per `key`, e.g. a key of
    /// tile width and cache chunk count, then reused). Feeds the profile block's `prefill` entry.
    pub fn prefill_tile(
        &self,
        done_tokens: u64,
        launches: u64,
        key: u64,
        build: impl FnOnce() -> Traffic,
    ) {
        let Some(s) = &self.shared else { return };
        let tr = cached_traffic(s, key | PREFILL_KEY_BIT, build);
        s.count_rows(done_tokens);
        let (first, ev) = {
            let mut st = s.state.lock().unwrap();
            let t = st.origin.elapsed().as_secs_f64();
            let t0 = st.t_begin_s;
            st.timeline.prefill_launches(&tr, launches, t, t0);
            st.profile_auto = true;
            let first = st.on_prefill(t, done_tokens);
            (first, st.launch_event(LaunchKind::Prefill, t, (0, 0, 0)))
        };
        notify(s, &ev);
        request_write(s, first);
    }

    /// Builds the byte model of a decode launch's `key` ([`Self::launch_begin_with`]) into the
    /// traffic cache now, for example while the engine loads, so that the first request to use
    /// the recipe does not pay for the build inside its timed launches. Nothing when disabled.
    pub fn prime_launch(&self, key: u64, build: impl FnOnce() -> Traffic) {
        if let Some(s) = &self.shared {
            cached_traffic(s, key, build);
        }
    }

    /// [`Self::prime_launch`] for a prefill tile's `key` ([`Self::prefill_tile`]).
    pub fn prime_prefill_tile(&self, key: u64, build: impl FnOnce() -> Traffic) {
        if let Some(s) = &self.shared {
            cached_traffic(s, key | PREFILL_KEY_BIT, build);
        }
    }

    /// Marks the host time right before the launch call of a decode step (the verify launch of a
    /// speculative step, or the first launch of a group that one `step` call consumes). Together
    /// with `launch_submitted` and `step` it gives the profile block's host timing: launch call,
    /// wait for the tokens, launch-outstanding time and the idle gap between launches. Costs one
    /// clock read under an uncontended lock; no device call.
    pub fn launch_begin(&self) {
        if let Some(s) = &self.shared {
            let mut st = s.state.lock().unwrap();
            st.profile_auto = true;
            st.t_launch_begin = Some(st.origin.elapsed().as_secs_f64());
            st.t_launch_submitted = None;
        }
    }

    /// `launch_begin` plus the byte model of the launch: `build` returns the traffic of one
    /// launch of the step recipe (built once per `key`, e.g. the recipe's chunk count and draft
    /// length, then reused). Feeds the profile block's HBM GB/s and step split.
    pub fn launch_begin_with(&self, key: u64, build: impl FnOnce() -> Traffic) {
        let Some(s) = &self.shared else { return };
        let same = {
            let st = s.state.lock().unwrap();
            st.cur_traffic.as_ref().is_some_and(|c| c.0 == key)
        };
        if !same {
            let tr = cached_traffic(s, key, build);
            s.state.lock().unwrap().cur_traffic = Some((key, tr));
        }
        self.launch_begin();
    }

    /// Marks the host time right after the launch call returned.
    pub fn launch_submitted(&self) {
        if let Some(s) = &self.shared {
            let mut st = s.state.lock().unwrap();
            st.t_launch_submitted = Some(st.origin.elapsed().as_secs_f64());
        }
    }

    /// The current `profile` block (level-0 timing and byte model), if one has been built.
    pub fn profile_snapshot(&self) -> Option<String> {
        let s = self.shared.as_ref()?;
        let st = s.state.lock().unwrap();
        if st.profile.is_empty() {
            None
        } else {
            Some(st.profile.clone())
        }
    }

    /// A cheap cloneable reader of the measured `profile` block, for consumers that cannot hold
    /// the engine while it generates (e.g. an event stream fed from the token callback).
    pub fn profile_handle(&self) -> ProfileHandle {
        ProfileHandle {
            shared: self.shared.clone(),
        }
    }
}

/// Read-only view of a [`LiveReporter`]'s measured `profile` block.
#[derive(Clone)]
pub struct ProfileHandle {
    shared: Option<Arc<Shared>>,
}

impl ProfileHandle {
    /// The current `profile` JSON object, if the engine has built one.
    pub fn snapshot(&self) -> Option<String> {
        let s = self.shared.as_ref()?;
        let st = s.state.lock().unwrap();
        if st.profile.is_empty() {
            None
        } else {
            Some(st.profile.clone())
        }
    }

    /// Like `snapshot`, after rebuilding the block over the newest launches (the block is
    /// otherwise rebuilt at most every 0.5 s, so a request's last launches may be missing).
    pub fn final_snapshot(&self) -> Option<String> {
        let s = self.shared.as_ref()?;
        let mut st = s.state.lock().unwrap();
        if st.profile_auto && st.timeline.steps() > 0 {
            let t = st.origin.elapsed().as_secs_f64();
            st.timeline.invalidate();
            st.timeline.refresh(t, "decode");
            st.profile = st.timeline.block_str().to_string();
        }
        if st.profile.is_empty() {
            None
        } else {
            Some(st.profile.clone())
        }
    }

    /// Whether the engine's reporter keeps request state (so the launch feed will arrive).
    pub fn is_live(&self) -> bool {
        self.shared.is_some()
    }

    /// Sets (or clears) the receiver of the launch feed. The sink runs on the engine's thread
    /// inside `first_token` / `step`, so it must be quick and must not call back into the
    /// engine. Clear it when the request ends.
    pub fn set_launch_sink(&self, sink: Option<LaunchSink>) {
        if let Some(s) = &self.shared {
            *s.sink.lock().unwrap() = sink;
        }
    }

    /// Takes the listener so another thread can deliver the launch feed.
    pub fn take_launch_sink(&self) -> Option<LaunchSink> {
        self.shared.as_ref()?.sink.lock().unwrap().take()
    }

    /// An engine with a separate owner thread must order launch callbacks
    /// with token delivery while a consumer is listening.
    pub fn has_launch_sink(&self) -> bool {
        self.shared
            .as_ref()
            .is_some_and(|s| s.sink.lock().unwrap().is_some())
    }

    /// The current (or last) request's totals, rolling rates and per-launch log.
    pub fn request_summary(&self) -> Option<RequestSummary> {
        self.summary(true)
    }

    /// `request_summary` without the per-launch log (cheap enough to call while decoding).
    pub fn request_rates(&self) -> Option<RequestSummary> {
        self.summary(false)
    }

    fn summary(&self, with_log: bool) -> Option<RequestSummary> {
        let s = self.shared.as_ref()?;
        let st = s.state.lock().unwrap();
        Some(RequestSummary {
            request_seq: st.req_seq,
            phase: st.phase.clone(),
            method: st.method.clone(),
            prompt_tokens: st.prompt_tokens,
            gen_tokens: st.gen_tokens,
            launches: st.launches,
            drafted: st.drafted,
            accepted: st.accepted,
            ttft_ms: st.ttft_ms,
            decode_tok_s: st.rate,
            decode_tok_s_run: st.rate_run,
            tok_per_launch: st.tok_per_launch,
            ms_per_launch: st.ms_per_launch,
            accept_rate: st.accept_rate,
            log: if with_log {
                st.launch_log.clone()
            } else {
                Vec::new()
            },
        })
    }
}
