//! Internal [`State`] and [`Shared`] telemetry accumulators, rolling rates, traffic cache,
//! and lifecycle/progress formatting.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use crate::card_meter::Report;
use crate::live_profile::{self, StepSample as LaunchSample, StepTimeline, Traffic};

use super::writer::{json_opt_f64, json_quote};
use super::*;

impl Shared {
    /// Tells the meter what the engine reports, and the profile what the card counted by then.
    pub(super) fn count(&self, report: Report) {
        let mut meter = self.meter.lock().unwrap();
        let Some(m) = &mut *meter else { return };
        let done = m.at(report);
        let st = &mut *self.state.lock().unwrap();
        let tl = &mut st.timeline;
        tl.counting(m.refused());
        if let Some(c) = done {
            // the prompt's window ends with the first token; one without work is nobody's
            if c.steps + c.tiles > 0 || report == Report::First {
                tl.counted(c.steps > 0, c);
                st.untold.of[usize::from(c.steps > 0)].get_or_insert_default().add(&c);
            }
        }
        if m.refused() != st.told_refused.as_deref() {
            st.told_refused = m.refused().map(str::to_string);
            st.untold.refused = Some(st.told_refused.clone());
        }
    }

    /// [`Self::count`] for prompt rows, if the current lane's cursor moves to `done`.
    pub(super) fn count_rows(&self, done: u64) {
        let at = {
            let st = self.state.lock().unwrap();
            st.lanes.as_ref().map_or(st.prefill_done, |l| l.cursors.get(&l.current).copied().unwrap_or(0))
        };
        if done > at {
            self.count(Report::Tile);
        }
    }
}

/// Hands one launch event to the registered sink, outside the state lock.
pub(super) fn notify(s: &Shared, ev: &LaunchEvent) {
    if let Some(f) = s.sink.lock().unwrap().as_mut() {
        f(ev);
    }
}

/// Keeps prefill tile keys apart from decode step keys in the shared traffic cache.
pub(super) const PREFILL_KEY_BIT: u64 = 1 << 63;

/// Looks `key` up in the reporter's traffic cache, building it outside the state lock on a miss.
pub(super) fn cached_traffic(s: &Shared, key: u64, build: impl FnOnce() -> Traffic) -> Arc<Traffic> {
    if let Some(tr) = s.state.lock().unwrap().traffic_cache.get(&key) {
        return Arc::clone(tr);
    }
    let tr = Arc::new(build());
    let mut st = s.state.lock().unwrap();
    if st.traffic_cache.len() >= 4096 {
        st.traffic_cache.clear();
    }
    Arc::clone(st.traffic_cache.entry(key).or_insert(tr))
}

fn fmt_eta(secs: f64) -> String {
    let s = secs.max(0.0).round() as u64;
    if s >= 3600 {
        format!("{}h{:02}m", s / 3600, (s % 3600) / 60)
    } else if s >= 60 {
        format!("{}m{:02}s", s / 60, s % 60)
    } else {
        format!("{s}s")
    }
}

impl State {
    pub(super) fn new(engine: String, version: String, source: String, owner: String) -> Self {
        Self {
            lanes: None,
            engine,
            version,
            source,
            owner,
            model: String::new(),
            method: String::new(),
            notes: String::new(),
            phase: "idle".to_string(),
            hbm_detail: String::new(),
            hbm_kinds: String::new(),
            sources: String::new(),
            profile: String::new(),
            host_parts: BTreeMap::new(),
            pid: std::process::id(),
            prompt_tokens: None,
            prompt_cached: 0,
            gen_tokens: 0,
            first_n: 0,
            launches: 0,
            drafted: 0,
            accepted: 0,
            ttft_ms: None,
            rate: None,
            rate_run: None,
            tok_per_launch: None,
            ms_per_launch: None,
            accept_rate: None,
            origin: Instant::now(),
            t_begin_s: 0.0,
            t_first_s: 0.0,
            last_write_s: -1e9,
            hbm_gb: None,
            hbm_used_bytes: None,
            sram_mib: None,
            samples: VecDeque::new(),
            req_seq: 0,
            notes_is_status: false,
            outcome: String::new(),
            prefill_reporting: false,
            prefill_seen: false,
            prefill_done: 0,
            prefill_rate: None,
            prefill_rate_run: None,
            prefill_samples: VecDeque::new(),
            t_launch_begin: None,
            t_launch_submitted: None,
            t_prev_tokens: None,
            traffic_cache: HashMap::new(),
            cur_traffic: None,
            timeline: StepTimeline::default(),
            untold: CardCounts::default(),
            told_refused: None,
            profile_auto: false,
            launch_log: Vec::new(),
        }
    }

    pub(super) fn launch_event(&self, kind: LaunchKind, t: f64, launch: (u64, u64, u64)) -> LaunchEvent {
        LaunchEvent {
            kind,
            gen_tokens: self.gen_tokens,
            launches: self.launches,
            drafted: self.drafted,
            accepted: self.accepted,
            launch_emitted: launch.0,
            launch_drafted: launch.1,
            launch_accepted: launch.2,
            decode_ms: if kind == LaunchKind::Prefill {
                0.0
            } else {
                ((t - self.t_first_s) * 1e3).max(0.0)
            },
            ttft_ms: self.ttft_ms.unwrap_or(0.0),
            prefill_pos: self.prefill_done,
            prompt_cached: self.prompt_cached,
            request_ms: ((t - self.t_begin_s) * 1e3).max(0.0),
        }
    }

    pub(super) fn on_begin_request(&mut self, has_notes: bool) {
        self.req_seq += 1;
        if has_notes {
            self.notes_is_status = false;
        } else if self.notes_is_status {
            // a status note of an earlier phase ("ready", "uploading ...") is not this request's
            self.notes.clear();
            self.notes_is_status = false;
        }
        self.outcome.clear();
        self.prefill_seen = false;
        self.prefill_done = 0;
        self.prefill_rate = None;
        self.prefill_rate_run = None;
        self.prefill_samples.clear();
        self.t_launch_begin = None;
        self.t_launch_submitted = None;
        self.t_prev_tokens = None;
        self.cur_traffic = None;
        self.timeline.reset();
        self.profile_auto = self.timeline.counts();
        self.launch_log.clear();
    }

    pub(super) fn clear_profile(&mut self) {
        self.profile.clear();
        if self.timeline.counts() {
            *FORWARD.lock().unwrap() = Some(String::new());
        }
    }

    /// Rebuilds the profile block, if it is due.
    pub(super) fn refresh_profile(&mut self, t: f64, phase: &str) {
        if self.timeline.refresh(t, phase) {
            self.profile = self.timeline.block_str().to_string();
            if self.timeline.counts() {
                *FORWARD.lock().unwrap() = Some(self.profile.clone());
            }
        }
    }

    /// Returns whether this is the request's first progress report (written at once).
    pub(super) fn on_prefill(&mut self, t: f64, done_tokens: u64) -> bool {
        let done_tokens = if let Some(l) = &mut self.lanes {
            self.phase = "prefill".into();
            let prev = l.cursors.insert(l.current, done_tokens).unwrap_or(0);
            self.prefill_done + done_tokens.saturating_sub(prev)
        } else {
            done_tokens
        };
        let first = !self.prefill_seen;
        self.prefill_seen = true;
        self.prefill_reporting = true;
        let prompt = self.prompt_tokens.unwrap_or(u64::MAX);
        let done = done_tokens.min(prompt).max(self.prompt_cached.min(prompt));
        self.prefill_done = done;
        if self.prefill_samples.is_empty() {
            self.prefill_samples
                .push_back((self.t_begin_s, self.prompt_cached.min(done)));
        }
        self.prefill_samples.push_back((t, done));
        while self.prefill_samples.len() > 2 && self.prefill_samples[1].0 <= t - 5.0 {
            self.prefill_samples.pop_front();
        }
        let (rt, rd) = self.prefill_samples[0];
        self.prefill_rate = if t - rt > 0.0 {
            Some(done.saturating_sub(rd) as f64 / (t - rt))
        } else {
            None
        };
        let run_dt = t - self.t_begin_s;
        self.prefill_rate_run = if run_dt > 0.0 {
            Some(done.saturating_sub(self.prompt_cached) as f64 / run_dt)
        } else {
            None
        };
        if self.profile_auto {
            // running prefill entry of the profile block: modelled bytes so far / time so far
            self.timeline.prefill_running(run_dt * 1e3);
            self.refresh_profile(t, "prefill");
        }
        first
    }

    pub(super) fn on_first_token(&mut self, t: f64) {
        let mixed = self.lanes.as_ref().is_some_and(|l| l.joined);
        if let Some(p) = self.prompt_tokens.filter(|_| !mixed) {
            self.prefill_done = p;
            if let Some(ttft) = self.ttft_ms.filter(|&x| x > 0.0) {
                // the request's prefill rate: rows actually prefilled / time to first token
                let r = p.saturating_sub(self.prompt_cached) as f64 / (ttft / 1e3);
                self.prefill_rate_run = Some(r);
                self.prefill_rate = Some(r);
            }
        }
        self.prefill_samples.clear();
        self.t_prev_tokens = Some(t);
        self.t_launch_begin = None;
        self.t_launch_submitted = None;
        if self.profile_auto {
            let ms = if mixed { (t - self.t_begin_s) * 1e3 } else { self.ttft_ms.unwrap_or(0.0) };
            self.timeline.prefill_done(ms);
            self.refresh_profile(t, "decode");
            // the first decode launch replaces the prefill-only block at once
            self.timeline.invalidate();
        }
    }

    pub(super) fn on_step(&mut self, t: f64) {
        let parts = live_profile::end_step();
        let traffic = self.cur_traffic.as_ref().map(|c| Arc::clone(&c.1));
        if let Some(tb) = self.t_launch_begin.take() {
            let ts = self.t_launch_submitted.take().unwrap_or(tb);
            let prev = self.t_prev_tokens;
            // For queue-ahead launches submitted before the previous launch landed on the host
            // (`tb < prev`), the device could not begin this launch until `prev`; clamping keeps
            // `dev_ms + gap_ms == wall_ms` and prevents pipelined steps from inflating `dev_ms`.
            let dev_start = prev.map_or(tb, |p| tb.max(p));
            let wait_start = prev.map_or(ts, |p| ts.max(p));
            self.timeline.add(LaunchSample {
                t_s: t,
                wall_ms: (t - prev.unwrap_or(tb)) * 1e3,
                dev_ms: ((t - dev_start) * 1e3).max(0.0),
                gap_ms: prev.map(|p| ((tb - p) * 1e3).max(0.0)),
                enqueue_us: (ts - tb) * 1e6,
                launch_us: (ts - tb) * 1e6,
                wait_ms: ((t - wait_start) * 1e3).max(0.0),
                marked: true,
                parts,
                traffic,
            });
            self.refresh_profile(t, "decode");
        } else if let Some(prev) = self.t_prev_tokens.filter(|_| traffic.is_some() || self.timeline.counts()) {
            // no launch marks: the token inter-arrival time is the only timing of this launch,
            // beside the parts its engine marked
            self.timeline.add(LaunchSample {
                t_s: t,
                wall_ms: (t - prev) * 1e3,
                dev_ms: 0.0,
                gap_ms: None,
                enqueue_us: 0.0,
                launch_us: 0.0,
                wait_ms: 0.0,
                marked: false,
                parts,
                traffic,
            });
            self.refresh_profile(t, "decode");
        }
        self.t_prev_tokens = Some(t);
    }

    pub(super) fn on_end_request(&mut self, outcome: &str) {
        if self.timeline.counts() {
            // from here on the block is about the whole reply, not its last second
            self.timeline.finish();
            self.refresh_profile(self.origin.elapsed().as_secs_f64(), "decode");
        }
        self.outcome = outcome.to_string();
        self.t_launch_begin = None;
        self.t_launch_submitted = None;
        self.t_prev_tokens = None;
        self.prefill_samples.clear();
    }

    /// Position of the next token in the model's context: the prefill cursor while an engine
    /// that reports prefill progress is prefilling, `prompt + generated` otherwise.
    pub(super) fn context_pos_now(&self, prompt: u64) -> u64 {
        if self.phase == "prefill" && self.prefill_reporting {
            self.prefill_done.max(self.prompt_cached).min(prompt)
        } else {
            self.lanes.as_ref().and_then(|l| l.context).unwrap_or(prompt + self.gen_tokens)
        }
    }

    /// Optional record fields beyond the base protocol (consumers ignore unknown fields).
    pub(super) fn push_lifecycle_fields(&self, j: &mut String) {
        j.push_str(&format!(",\"request_seq\":{}", self.req_seq));
        if self.prefill_reporting && self.req_seq > 0 {
            let prompt = self.prompt_tokens.unwrap_or(0);
            let done = self.prefill_done.min(prompt);
            let eta = match (self.phase.as_str(), self.prefill_rate) {
                ("prefill", Some(r)) if r > 0.0 => Some(prompt.saturating_sub(done) as f64 / r),
                _ => None,
            };
            j.push_str(&format!(
                ",\"prefill_pos\":{done},\"prefill_tok_s\":{},\"prefill_tok_s_run\":{},\"prefill_eta_s\":{}",
                json_opt_f64(self.prefill_rate, 1),
                json_opt_f64(self.prefill_rate_run, 1),
                json_opt_f64(eta, 1),
            ));
        }
        if !self.outcome.is_empty() {
            j.push_str(",\"outcome\":");
            j.push_str(&json_quote(&self.outcome));
        }
    }

    /// One-line progress text for the card-lock holder file, when there is something to say.
    pub(super) fn progress_text(&self) -> Option<String> {
        let prompt = self.prompt_tokens?;
        match self.phase.as_str() {
            "prefill" if self.prefill_reporting => {
                let done = self.prefill_done.min(prompt);
                let pct = if prompt > 0 {
                    100.0 * done as f64 / prompt as f64
                } else {
                    100.0
                };
                let mut s = format!("prefill {done}/{prompt} tok ({pct:.1}%)");
                if let Some(r) = self.prefill_rate.filter(|&r| r > 0.0) {
                    s.push_str(&format!(
                        ", {r:.0} tok/s, ETA {}",
                        fmt_eta(prompt.saturating_sub(done) as f64 / r)
                    ));
                }
                Some(s)
            }
            "prefill" => Some(format!("prefill {prompt} tok")),
            "decode" => {
                let mut s = format!("decode {} tok", self.gen_tokens);
                if let Some(r) = self.rate {
                    s.push_str(&format!(", {r:.1} tok/s"));
                }
                if let Some(tpl) = self.tok_per_launch.filter(|_| self.drafted > 0) {
                    s.push_str(&format!(", {tpl:.2} tok/launch"));
                }
                if let Some(a) = self.accept_rate {
                    s.push_str(&format!(", accept {:.0}%", 100.0 * a));
                }
                s.push_str(&format!(", ctx {}", self.context_pos_now(prompt)));
                Some(s)
            }
            "idle" if !self.outcome.is_empty() => {
                let mut s = format!(
                    "idle, last request {}: {} tok",
                    self.outcome, self.gen_tokens
                );
                if let Some(r) = self.rate_run {
                    s.push_str(&format!(" at {r:.1} tok/s"));
                }
                Some(s)
            }
            _ => None,
        }
    }
}
