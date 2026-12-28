//! Launch-aligned chunk emission, thinking cut/resume, prefill progress, and delta JSON helpers.

use super::sink::PROGRESS_EVERY_MS;
use super::*;

impl StreamOut {
    /// A forced marker replaces the rest of this launch. A one-token launch can
    /// already have reported its counters. Speculative launches usually report later.
    pub fn cut_thinking(&mut self, marker: u64) {
        let end = self.seen + marker;
        self.thinking_cut = Some((self.seen, end));
        if self.covered > self.seen {
            self.covered = end;
            if let Some(ev) = &mut self.last {
                ev.gen_tokens = end;
            }
        }
    }

    /// The first run has finished. Lane feeds carry their own cumulative counters.
    pub fn resume_thinking(&mut self, restarts_feed: bool) {
        self.covered = self.seen;
        self.thinking_cut = None;
        if restarts_feed {
            self.before_resume = self.last;
        }
    }

    /// One generated token: what the output parser made of it (it may be empty, e.g. a special
    /// token, bytes held back by the UTF-8 decoder or text the parser holds).
    pub fn push_token(&mut self, d: Delta) {
        let now = Instant::now();
        self.seen += 1;
        self.first_token_at.get_or_insert(now);
        self.last_token_at = Some(now);
        self.take_in(d);
        if !self.feed
            || (self.seen <= self.covered
                && self.thinking_cut.is_none_or(|(_, end)| self.seen >= end))
        {
            self.flush();
        }
    }

    /// One event of the engine's launch feed.
    pub fn on_event(&mut self, ev: &LaunchEvent) {
        if self.last.is_none() {
            self.prompt_cached = self.prompt_cached.max(ev.prompt_cached);
        }
        if ev.kind == LaunchKind::Prefill {
            if self.before_resume.is_none() {
                self.progress(ev);
            }
            return;
        }
        let mut ev = *ev;
        if let Some(base) = self.before_resume {
            ev.gen_tokens += base.gen_tokens;
            ev.launches += base.launches;
            ev.drafted += base.drafted;
            ev.accepted += base.accepted;
            ev.ttft_ms = base.ttft_ms;
            ev.decode_ms = base.decode_ms + ev.request_ms;
        }
        if let Some((kept, end)) = self.thinking_cut {
            // Only the generated part of the launch can settle a preview as accepted.
            ev.launch_emitted = kept.saturating_sub(self.covered);
            ev.gen_tokens = end;
        }
        self.last = Some(ev);
        self.covered = ev.gen_tokens;
        if let (Some(g), LaunchKind::Step) = (self.ghost.as_mut(), ev.kind) {
            g.step(ev.launch_accepted, ev.launch_emitted);
        }
        if self.seen >= self.covered {
            self.flush();
        }
    }

    pub(super) fn progress(&mut self, ev: &LaunchEvent) {
        // (prefill progress is a chat-completion chunk; a Responses stream carries none)
        if !self.return_progress || self.stream.is_none() || self.resp.is_some() {
            return;
        }
        let now = Instant::now();
        if self
            .last_progress
            .is_some_and(|t| now.duration_since(t).as_millis() < PROGRESS_EVERY_MS)
            && ev.prefill_pos < self.n_prompt
        {
            return;
        }
        self.last_progress = Some(now);
        let progress = format!(
            "\"prompt_progress\":{{\"total\":{},\"cache\":{},\"processed\":{},\"time_ms\":{:.1}}}",
            self.n_prompt,
            self.prompt_cached.min(self.n_prompt),
            ev.prefill_pos.min(self.n_prompt),
            ev.request_ms,
        );
        let chunk = self.text_chunk(None, &format!(",{progress}"));
        self.write(&chunk);
    }

    /// Takes the output not written yet (the caller puts it into the final chunk).
    pub fn take_pending(&mut self) -> Delta {
        std::mem::take(&mut self.pending)
    }

    /// Takes the block or item events not written yet (the caller writes them before the final
    /// ones).
    pub fn take_held(&mut self) -> String {
        std::mem::take(&mut self.held)
    }

    pub(super) fn flush(&mut self) {
        // whole calls are for the final message; the stream carries their fragments
        self.pending.tool_calls.clear();
        let has_text = !self.pending.is_empty();
        // blocks and items were built as the output came (`take_in`): a launch's events go out
        if self.anth.is_some() || self.resp.is_some() {
            // these streams carry no `gaudium_insight`: the readouts that arrived are let go
            // here, not held until the reply ends
            if let Some(t) = &self.insight {
                drop(t.drain());
                drop(t.take_no_readout());
            }
            let events = std::mem::take(&mut self.held);
            if !events.is_empty() {
                self.chunks += 1;
                self.write(&events);
            }
            return;
        }
        if self.stream.is_none() {
            return;
        }
        // ghost drafts ride on the chunk of the launch they follow
        let ghost = self.ghost.as_mut().map(|g| g.take_member()).unwrap_or_default();
        if !has_text && !self.timings_per_token && ghost.is_empty() {
            return;
        }
        let pending = std::mem::take(&mut self.pending);
        let mut timings = if self.timings_per_token {
            format!(",\"timings\":{}", self.timings().json())
        } else {
            String::new()
        };
        timings.push_str(&ghost);
        // readouts of the features on the NIC cores ride on the chunk that follows them
        timings.push_str(&self.take_insight_json());
        // a chunk without text keeps the entries for the next one that has text
        let lp = if has_text {
            self.take_logprobs_json()
        } else {
            String::new()
        };
        let chunk = self.text_chunk_lp(Some(&pending), &lp, &timings);
        self.chunks += 1;
        self.write(&chunk);
    }

    /// One framed chunk of this stream's form that has not ended: `d` its text (`None`: no
    /// text), `extra` further top-level members (each led by a comma).
    pub fn text_chunk(&self, d: Option<&Delta>, extra: &str) -> String {
        self.text_chunk_lp(d, "", extra)
    }

    /// [`Self::text_chunk`] whose choice carries `lp`, a `"logprobs":..,` member (empty: none;
    /// a text completion's chunk then says `"logprobs":null`).
    pub(super) fn text_chunk_lp(&self, d: Option<&Delta>, lp: &str, extra: &str) -> String {
        match self.form {
            ChunkForm::Chat => format!(
                "data: {{{},\"choices\":[{{\"index\":{},\"delta\":{},{lp}\"finish_reason\":null}}]{extra}}}\n\n",
                self.chunk_head,
                self.index,
                d.map_or_else(|| "{}".to_string(), delta_json),
            ),
            ChunkForm::Text => format!(
                "data: {{{},\"choices\":[{{\"index\":{},\"text\":{},{}\"finish_reason\":null}}]{extra}}}\n\n",
                self.chunk_head,
                self.index,
                jq(&d.map(plain_text).unwrap_or_default()),
                if lp.is_empty() { "\"logprobs\":null," } else { lp },
            ),
            ChunkForm::Native => format!(
                "data: {{\"content\":{},\"stop\":false{extra}}}\n\n",
                jq(&d.map(plain_text).unwrap_or_default()),
            ),
        }
    }

    /// Writes one already-framed SSE payload; a failed write cancels the request.
    pub fn write(&mut self, payload: &str) {
        if self.write_failed {
            return;
        }
        if let Some(s) = self.stream.as_ref() {
            if s.write(payload.as_bytes()).is_err() {
                self.write_failed = true;
                self.cancel.cancel();
            }
        }
    }
}


/// The text of a completion's output: a completion splits off no reasoning and parses no tool
/// calls, so this is its content (with any reasoning first).
pub(in crate::server) fn plain_text(d: &Delta) -> String {
    let mut s = d.reasoning.clone();
    s.push_str(&d.content);
    s
}

/// The `delta` object of a chat-completion chunk: reasoning, content and tool-call fragments
/// (a call's first fragment carries its index, id, type and name).
pub(in crate::server) fn delta_json(d: &Delta) -> String {
    let mut parts = Vec::new();
    if !d.reasoning.is_empty() {
        parts.push(format!("\"reasoning_content\":{}", jq(&d.reasoning)));
    }
    if !d.content.is_empty() {
        parts.push(format!("\"content\":{}", jq(&d.content)));
    }
    if !d.tool_deltas.is_empty() {
        let calls: Vec<String> = d
            .tool_deltas
            .iter()
            .map(|t| {
                if t.header {
                    format!(
                        "{{\"index\":{},\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                        t.index,
                        jq(&t.id),
                        jq(&t.name),
                        jq(&t.arguments)
                    )
                } else {
                    format!(
                        "{{\"index\":{},\"function\":{{\"arguments\":{}}}}}",
                        t.index,
                        jq(&t.arguments)
                    )
                }
            })
            .collect();
        parts.push(format!("\"tool_calls\":[{}]", calls.join(",")));
    }
    format!("{{{}}}", parts.join(","))
}

