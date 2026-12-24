//! Writer of one streamed chat completion: the text of a decode launch goes out as ONE
//! server-sent chunk when that launch is complete, with the request's cumulative `timings`.
//!
//! A client that draws tokens per decode step reads consecutive chunks' `timings.predicted_n`
//! and `timings.launches`, so a chunk must never show part of a launch. Two things tell this
//! writer where a launch ends:
//!
//! - the engine's token callback ([`StreamOut::push_token`]), once per generated token;
//! - the engine's launch feed ([`StreamOut::on_event`], `live_report::LaunchEvent`), once per
//!   consumed launch, carrying the tokens generated so far.
//!
//! The two arrive in either order (a one-token step reports its launch before its token, a
//! speculative step hands over its tokens and then reports the launch), so text is written when
//! the reported launches cover every token seen. An engine without a launch feed gets one chunk
//! per token and no launch counts.

use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use super::anthropic::Builder;
use super::conn::{Conn, CLIENT_CHECK};
use super::outparse::Delta;
use super::readout::{jq, Timings};
use crate::live_report::{LaunchEvent, LaunchKind};

/// What a keep-alive or a write that finds the client gone cancels: the request's entry in the
/// cancel table, which reaches every generation the request runs (each choice of a chat request
/// with `n > 1`, whichever round of a reply with server-side tools runs then), or a flag.
pub(super) trait Cancel: Send + Sync {
    fn cancel(&self);
}

impl Cancel for AtomicBool {
    fn cancel(&self) {
        self.store(true, Ordering::Relaxed);
    }
}

/// Least time between two prefill progress chunks.
const PROGRESS_EVERY_MS: u128 = 100;

/// The connection of one streamed reply, shared by everything that writes to it: the request's
/// own writer, the engine's launch feed and the keep-alive. Each write takes the lock, so a
/// keep-alive line never lands inside another chunk, and the time of the last write tells the
/// keep-alive when the stream has been quiet for a whole heartbeat.
#[derive(Clone)]
pub(super) struct SseSink {
    inner: Arc<(Mutex<SinkState>, Condvar)>,
}

struct SinkState {
    conn: Conn,
    last_write: Instant,
    /// A write failed (the client went away): every later write fails at once.
    failed: bool,
    /// The stream ended, or its writer is gone: the keep-alive writes nothing more.
    done: bool,
    /// What a failed keep-alive cancels: the request's entry in the cancel table (every
    /// generation it runs, whichever runs now), or, in tests, a flag.
    cancel: Option<Arc<dyn Cancel>>,
    /// In tests: when each chunk was written (`last_write` after it) and whether it was a
    /// keep-alive.
    #[cfg(test)]
    log: Vec<(Instant, bool)>,
}

impl SseSink {
    /// A sink on a connection whose response head is already written.
    pub fn new(conn: Conn) -> Self {
        Self {
            inner: Arc::new((
                Mutex::new(SinkState {
                    conn,
                    last_write: Instant::now(),
                    failed: false,
                    done: false,
                    cancel: None,
                    #[cfg(test)]
                    log: vec![(Instant::now(), false)],
                }),
                Condvar::new(),
            )),
        }
    }

    fn state(&self) -> MutexGuard<'_, SinkState> {
        self.inner.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Writes one already-framed SSE payload as one chunk.
    pub fn write(&self, payload: &[u8]) -> io::Result<()> {
        let mut s = self.state();
        if s.failed || s.done {
            return Err(io::ErrorKind::BrokenPipe.into());
        }
        match super::write_sse_chunk(&mut s.conn, payload) {
            Ok(()) => {
                s.last_write = Instant::now();
                #[cfg(test)]
                {
                    let t = s.last_write;
                    s.log.push((t, false));
                }
                Ok(())
            }
            Err(e) => {
                s.failed = true;
                self.inner.1.notify_all();
                Err(e)
            }
        }
    }

    /// A write failed: the client went away.
    pub fn failed(&self) -> bool {
        self.state().failed
    }

    /// Ends the stream: the terminating chunk, unless a write failed. Nothing is written after
    /// it, by the keep-alive or anyone else.
    pub fn end(&self) {
        let mut s = self.state();
        if !s.failed && !s.done {
            super::write_sse_end(&mut s.conn);
        }
        s.done = true;
        self.inner.1.notify_all();
    }

    /// Starts writing `line` whenever `every` passes without a write, until the stream ends or
    /// the returned guard is dropped. A keep-alive write that fails calls `cancel` (the client
    /// went away). `None`: the keep-alive thread could not start (the stream still works).
    pub fn keep_alive(
        &self,
        line: String,
        every: Duration,
        cancel: Arc<dyn Cancel>,
    ) -> Option<KeepAlive> {
        self.state().cancel = Some(cancel);
        let sink = self.clone();
        thread::Builder::new()
            .name("gaudium-sse-keepalive".into())
            .spawn(move || sink.keep_alive_loop(line.as_bytes(), every))
            .ok()
            .map(|_| KeepAlive(self.clone()))
    }

    fn keep_alive_loop(&self, line: &[u8], every: Duration) {
        let every = every.max(Duration::from_millis(1));
        let mut s = self.state();
        let mut probed = false;
        loop {
            if s.done || s.failed {
                return;
            }
            let quiet = s.last_write.elapsed();
            // A client that left is found at once, not a heartbeat later: the card may be reading
            // a long prompt for it, with the next request waiting. One that closed only its
            // sending side looks the same until something is written, so it gets one line early.
            // TODO(rusty-bends-overhaul): at most one line goes out before its heartbeat, and only
            // to a client whose sending side is closed.
            let left = s.conn.dead();
            let ask = !probed && s.conn.peer_closed();
            if quiet < every && !left && !ask {
                s = self
                    .inner
                    .1
                    .wait_timeout(s, (every - quiet).min(CLIENT_CHECK))
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
                continue;
            }
            probed |= ask;
            #[cfg(test)]
            s.log.push((Instant::now(), true));
            // under the lock: no other chunk is half written
            if left || super::write_sse_chunk(&mut s.conn, line).is_err() {
                s.failed = true;
                if let Some(c) = &s.cancel {
                    c.cancel();
                }
                return;
            }
            s.last_write = Instant::now();
        }
    }
}

/// The keep-alive of a streamed reply; dropping it stops it (the stream itself stays open).
pub(super) struct KeepAlive(SseSink);

impl Drop for KeepAlive {
    fn drop(&mut self) {
        let mut s = self.0.state();
        s.done = true;
        self.0.inner.1.notify_all();
    }
}

/// The shape of the text chunks a stream carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ChunkForm {
    /// Chat-completion chunks (`choices[].delta`).
    Chat,
    /// Text-completion chunks (`choices[].text`).
    Text,
    /// The native completion shape (`content`, `stop`).
    Native,
}

pub(super) struct StreamOut {
    /// `None`: a non-streaming request (nothing is written; counters still run).
    stream: Option<SseSink>,
    /// `"id":..,"object":..,"created":..,"model":..` of every chunk (not of native chunks).
    chunk_head: String,
    form: ChunkForm,
    timings_per_token: bool,
    return_progress: bool,
    n_prompt: u64,
    /// The engine reports its launches (else: one chunk per token).
    feed: bool,
    /// Cancels the request (a write to the client failed).
    cancel: Arc<dyn Cancel>,
    /// The choice this writer streams (`choices[].index` of its chunks).
    index: u64,
    /// Parsed output not written yet.
    pending: Delta,
    /// Block-structured framing (the Messages API) instead of chat-completion chunks. It is fed
    /// every delta as it arrives, streamed or not, so its blocks keep the order of the output.
    pub anth: Option<Builder>,
    /// Output-item framing (the Responses API) instead of chat-completion chunks; like `anth`,
    /// it is fed every delta as it arrives.
    pub resp: Option<super::responses::Builder>,
    /// Block or item events built but not written yet (they go out when their launch is
    /// complete).
    held: String,
    /// Tokens handed over by the token callback.
    seen: u64,
    /// Tokens covered by the launches reported so far.
    covered: u64,
    /// Reply length before a forced thinking close and length including its marker.
    thinking_cut: Option<(u64, u64)>,
    /// Single-request engines restart their counters for the answer after the cut.
    before_resume: Option<LaunchEvent>,
    /// Prompt tokens taken over from a held prefix during this request's first prefill.
    prompt_cached: u64,
    last: Option<LaunchEvent>,
    started: Instant,
    first_token_at: Option<Instant>,
    last_token_at: Option<Instant>,
    last_progress: Option<Instant>,
    pub write_failed: bool,
    /// Text chunks written (the role chunk and progress chunks are not counted).
    pub chunks: u64,
    /// The request asks for per-token log-probabilities (`choices[].logprobs`).
    pub logprobs: bool,
    /// Log-probability entries not written yet (one per token, in order).
    lp_pending: Vec<LpEntry>,
    /// Ghost drafts (`server/ghost.rs`): `None` unless the request asked and the server offers
    /// them.
    ghost: Option<super::ghost::GhostOut>,
    /// The readouts of the features on the NIC cores for this choice's generation
    /// (`server/insight.rs`); `None`: the request did not ask.
    insight: Option<crate::nic::insight::InsightTap>,
    /// The texts of the tokens generated since the last chunk that carried them, and the reply
    /// index of the first (kept only when the mind reader's panel needs them).
    ins_tokens: Vec<String>,
    /// Bytes of generated tokens that do not end a character yet.
    ins_partial: Vec<u8>,
    ins_from: u64,
    /// The request's number, which the readouts carry.
    ins_job: u64,
    ins_want_tokens: bool,
}

/// One generated token's log-probability entry, in the shape of the stream's form (each field
/// already JSON).
#[derive(Clone)]
pub(super) enum LpEntry {
    /// An entry of a chat completion's `logprobs.content`.
    Chat(String),
    /// A text completion's token: its `tokens`, `token_logprobs`, `top_logprobs` (an object of
    /// text to logprob) and `text_offset` values.
    Text {
        token: String,
        logprob: String,
        top: String,
        offset: u64,
    },
}

/// Takes the characters `pending` holds whole and leaves the bytes of an unfinished last one.
/// Bytes that can never become a character are taken as U+FFFD, so that nothing waits for ever.
fn take_whole_chars(pending: &mut Vec<u8>) -> String {
    let mut out = String::new();
    loop {
        match std::str::from_utf8(pending) {
            Ok(s) => {
                out.push_str(s);
                pending.clear();
                return out;
            }
            Err(e) => {
                let good = e.valid_up_to();
                // (the prefix is valid: `valid_up_to` says so)
                out.push_str(std::str::from_utf8(&pending[..good]).unwrap_or_default());
                match e.error_len() {
                    // an unfinished character at the end: it waits for the next token
                    None => {
                        pending.drain(..good);
                        return out;
                    }
                    Some(bad) => {
                        out.push('\u{FFFD}');
                        pending.drain(..good + bad);
                    }
                }
            }
        }
    }
}

impl StreamOut {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        stream: Option<SseSink>,
        req_id: &str,
        model_id: &str,
        created: u64,
        timings_per_token: bool,
        return_progress: bool,
        n_prompt: u64,
        feed: bool,
        cancel: Arc<dyn Cancel>,
        form: ChunkForm,
    ) -> Self {
        let object = match form {
            ChunkForm::Chat => "chat.completion.chunk",
            ChunkForm::Text | ChunkForm::Native => "text_completion",
        };
        Self {
            stream,
            chunk_head: format!(
                "\"id\":{},\"object\":\"{object}\",\"created\":{created},\"model\":{}",
                jq(req_id),
                jq(model_id)
            ),
            form,
            timings_per_token,
            return_progress,
            n_prompt,
            feed,
            cancel,
            index: 0,
            pending: Delta::default(),
            anth: None,
            resp: None,
            held: String::new(),
            seen: 0,
            covered: 0,
            thinking_cut: None,
            before_resume: None,
            prompt_cached: 0,
            last: None,
            started: Instant::now(),
            first_token_at: None,
            last_token_at: None,
            last_progress: None,
            write_failed: false,
            chunks: 0,
            logprobs: false,
            lp_pending: Vec::new(),
            ghost: None,
            insight: None,
            ins_tokens: Vec::new(),
            ins_partial: Vec::new(),
            ins_from: 0,
            ins_job: 0,
            ins_want_tokens: false,
        }
    }

    /// A writer whose chunks carry ghost drafts (`gaudium_ghost`, `server/ghost.rs`). `on` is
    /// the verified decision (`ghost_on`): a streamed chat choice with the engine's launch feed,
    /// whose launches pair each draft with its settling.
    pub fn with_ghost(mut self, on: bool) -> Self {
        self.ghost = on.then(super::ghost::GhostOut::default);
        self
    }

    /// The drafts of the step running now, as text pieces (`ghost::pieces`). A draft read
    /// before the report of the step collected just before it goes out with that report;
    /// otherwise it goes out at once, in a chunk of its own.
    pub fn on_ghost(&mut self, pieces: &[String], width: u64, before_report: bool) {
        if self.thinking_cut.is_some() {
            return;
        }
        let Some(g) = self.ghost.as_mut() else {
            return;
        };
        if let Some(member) = g.draft(pieces, width, !before_report) {
            let chunk = format!("data: {{{},\"choices\":[],{member}}}\n\n", self.chunk_head);
            self.write(&chunk);
        }
    }

    /// Whether the engine reports this writer's launches (a lane's request says so when its
    /// lane starts, before its first token).
    pub fn set_feed(&mut self, feed: bool) {
        self.feed = feed;
    }

    /// The writer of choice `index` (0 unless set).
    pub fn with_index(mut self, index: u64) -> Self {
        self.index = index;
        self
    }

    /// A writer whose chunks carry the readouts that arrive in `tap` (`gaudium_insight`), as
    /// those of request `job`; `tokens`: the mind reader runs for the request's model (its
    /// panel needs the reply's token texts).
    pub fn with_insight(mut self, tap: Option<crate::nic::insight::InsightTap>, job: u64, tokens: bool) -> Self {
        self.ins_want_tokens = tap.is_some() && tokens;
        self.insight = tap;
        self.ins_job = job;
        self
    }

    /// The bytes of the next generated token, for the mind reader's panel (ignored unless the
    /// request asked for readouts and the mind reader runs). Every token gets one text: the
    /// characters its bytes complete. A character spread over several tokens is the text of the
    /// token that ends it, and the tokens before it have an empty text.
    pub fn insight_token(&mut self, bytes: &[u8]) {
        // (a Messages or Responses stream carries no readouts: nothing is kept for them)
        if self.ins_want_tokens && self.anth.is_none() && self.resp.is_none() {
            self.ins_partial.extend_from_slice(bytes);
            self.ins_tokens.push(take_whole_chars(&mut self.ins_partial));
        }
    }

    /// The `gaudium_insight` member (led by a comma) for the readouts that arrived since the
    /// last call, or nothing.
    pub fn take_insight_json(&mut self) -> String {
        let Some(t) = &self.insight else {
            return String::new();
        };
        let toks = std::mem::take(&mut self.ins_tokens);
        let from = self.ins_from;
        self.ins_from += toks.len() as u64;
        super::insight::chunk_member(&t.drain(), Some((from, &toks)), self.ins_job, t.take_no_readout().as_deref())
    }

    /// A writer whose choices carry `logprobs` (the request asks for them).
    pub fn with_logprobs(mut self, logprobs: bool) -> Self {
        self.logprobs = logprobs;
        self
    }

    pub fn chunk_head(&self) -> &str {
        &self.chunk_head
    }

    /// Tokens the engine has handed over so far.
    pub fn seen_tokens(&self) -> u64 {
        self.seen
    }

    /// Server-clock time from this writer's creation (the engine took the request) to the first
    /// token; `None` before it.
    pub fn first_token_ms(&self) -> Option<f64> {
        self.first_token_at
            .map(|t| t.duration_since(self.started).as_secs_f64() * 1e3)
    }

    /// The request's cumulative timings as of the newest complete launch.
    pub fn timings(&self) -> Timings {
        match (&self.last, self.feed) {
            (Some(ev), true) if ev.kind != LaunchKind::Prefill => Timings {
                prompt_ms: ev.ttft_ms,
                predicted_n: ev.gen_tokens,
                predicted_ms: ev.decode_ms,
                launches: Some(ev.launches),
                draft_n: ev.drafted,
                draft_n_accepted: ev.accepted,
                ..Timings::of_prompt(self.n_prompt, self.prompt_cached)
            },
            (_, true) => Timings::of_prompt(self.n_prompt, self.prompt_cached),
            // no launch feed: this writer's own clock around the token callback; the prompt
            // time then includes whatever the engine did before its prefill
            (_, false) => Timings {
                prompt_ms: self.first_token_ms().unwrap_or(0.0),
                predicted_n: self.seen,
                predicted_ms: match (self.first_token_at, self.last_token_at) {
                    (Some(a), Some(b)) => b.duration_since(a).as_secs_f64() * 1e3,
                    _ => 0.0,
                },
                launches: None,
                draft_n: 0,
                draft_n_accepted: 0,
                ..Timings::of_prompt(self.n_prompt, self.prompt_cached)
            },
        }
    }

    /// Parsed output that belongs to no generated token (a forced call's opening).
    pub fn add(&mut self, d: Delta) {
        self.take_in(d);
    }

    /// One delta in: the block or item builder takes it at once (merged deltas would lose the
    /// order of text and calls within a launch, #139); chat-completion chunks merge it into
    /// `pending`.
    fn take_in(&mut self, d: Delta) {
        let events = if let Some(b) = self.anth.as_mut() {
            b.feed(&d)
        } else if let Some(b) = self.resp.as_mut() {
            b.feed(&d)
        } else {
            self.pending.append(d);
            return;
        };
        if self.stream.is_some() {
            self.held.push_str(&events);
        }
    }

    /// One generated token's log-probability entry (before its [`Self::push_token`]). It goes
    /// out with the first chunk that carries text from then on (or the final chunk / message).
    pub fn push_logprob(&mut self, entry: LpEntry) {
        self.lp_pending.push(entry);
    }

    /// The `"logprobs":..,` member of a choice with the entries not written yet: a chat
    /// completion's `{"content": [..]}`, a text completion's `{"tokens": [..],
    /// "token_logprobs": [..], "top_logprobs": [..], "text_offset": [..]}`. A request that does
    /// not ask gets no member (chat) or `null` (text); a native completion none.
    pub fn take_logprobs_json(&mut self) -> String {
        let entries = std::mem::take(&mut self.lp_pending);
        match self.form {
            ChunkForm::Native => String::new(),
            ChunkForm::Chat if !self.logprobs => String::new(),
            ChunkForm::Text if !self.logprobs => "\"logprobs\":null,".to_string(),
            ChunkForm::Chat => {
                let content: Vec<&str> = entries
                    .iter()
                    .filter_map(|e| match e {
                        LpEntry::Chat(c) => Some(c.as_str()),
                        LpEntry::Text { .. } => None,
                    })
                    .collect();
                format!(
                    "\"logprobs\":{{\"content\":[{}],\"refusal\":null}},",
                    content.join(",")
                )
            }
            ChunkForm::Text => {
                let (mut tokens, mut lps, mut tops, mut offs) =
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for e in &entries {
                    if let LpEntry::Text {
                        token,
                        logprob,
                        top,
                        offset,
                    } = e
                    {
                        tokens.push(token.as_str());
                        lps.push(logprob.as_str());
                        tops.push(top.as_str());
                        offs.push(offset.to_string());
                    }
                }
                format!(
                    "\"logprobs\":{{\"tokens\":[{}],\"token_logprobs\":[{}],\"top_logprobs\":[{}],\"text_offset\":[{}]}},",
                    tokens.join(","),
                    lps.join(","),
                    tops.join(","),
                    offs.join(",")
                )
            }
        }
    }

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

    fn progress(&mut self, ev: &LaunchEvent) {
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

    fn flush(&mut self) {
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
    fn text_chunk_lp(&self, d: Option<&Delta>, lp: &str, extra: &str) -> String {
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
pub(super) fn plain_text(d: &Delta) -> String {
    let mut s = d.reasoning.clone();
    s.push_str(&d.content);
    s
}

/// The `delta` object of a chat-completion chunk: reasoning, content and tool-call fragments
/// (a call's first fragment carries its index, id, type and name).
pub(super) fn delta_json(d: &Delta) -> String {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_character_spread_over_tokens_is_the_text_of_the_token_that_ends_it() {
        let mut pending = Vec::new();
        let mut text = |bytes: &[u8]| {
            pending.extend_from_slice(bytes);
            take_whole_chars(&mut pending)
        };
        // "é" then a four-byte emoji cut 1 + 3, then a CJK character cut 2 + 1 after an ASCII letter
        let emoji = "😀".as_bytes();
        let han = "我".as_bytes();
        assert_eq!(text("é".as_bytes()), "é");
        assert_eq!(text(&emoji[..1]), "");
        assert_eq!(text(&emoji[1..]), "😀");
        assert_eq!(text(&[b"a".as_slice(), &han[..2]].concat()), "a");
        assert_eq!(text(&han[2..]), "我");
        // bytes that can never be a character do not hold the rest back
        assert_eq!(text(&[0xff, b'b']), "\u{FFFD}b");
        assert_eq!(text(&[0xe6, 0x88, b'c']), "\u{FFFD}c");
        assert!(pending.is_empty());
    }
    use crate::json::{self, JsonValue};
    use std::io::Read;
    use std::net::{TcpListener, TcpStream};

    fn pair() -> (TcpStream, TcpStream) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let a = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let (b, _) = l.accept().unwrap();
        (a, b)
    }

    /// Reads everything the writer sent and returns the JSON payload of every `data:` line.
    fn payloads(mut rx: TcpStream) -> Vec<JsonValue> {
        let mut raw = String::new();
        rx.read_to_string(&mut raw).unwrap();
        raw.lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .map(|d| json::parse_json(d).expect("valid chunk JSON"))
            .collect()
    }

    fn ev(
        kind: LaunchKind,
        gen_tokens: u64,
        launches: u64,
        drafted: u64,
        accepted: u64,
        ms: f64,
    ) -> LaunchEvent {
        LaunchEvent {
            kind,
            gen_tokens,
            launches,
            drafted,
            accepted,
            launch_emitted: 0,
            launch_drafted: 0,
            launch_accepted: 0,
            decode_ms: ms,
            ttft_ms: 80.0,
            prefill_pos: 50,
            prompt_cached: 0,
            request_ms: 0.0,
        }
    }

    fn writer(tx: TcpStream, feed: bool, progress: bool) -> StreamOut {
        StreamOut::new(
            Some(SseSink::new(tx.into())),
            "chatcmpl-1",
            "m",
            7,
            true,
            progress,
            50,
            feed,
            Arc::new(AtomicBool::new(false)),
            ChunkForm::Chat,
        )
    }

    /// A writer's text chunks carry its choice's index, in the chat and the text-completion
    /// shapes alike (the native shape has no choices).
    #[test]
    fn text_chunks_carry_the_writers_choice_index() {
        for (form, key) in [(ChunkForm::Chat, "delta"), (ChunkForm::Text, "text")] {
            let w = StreamOut::new(None, "x", "m", 7, false, false, 5, false, Arc::new(AtomicBool::new(false)), form)
                .with_index(2);
            let chunk = w.text_chunk(Some(&text("", "hi")), "");
            let body = chunk.strip_prefix("data: ").unwrap().trim_end();
            let j = json::parse_json(body).unwrap();
            let c = &j.get("choices").and_then(JsonValue::as_array).unwrap()[0];
            assert_eq!(c.get("index").and_then(JsonValue::as_u64), Some(2), "{chunk}");
            assert!(c.get(key).is_some(), "{chunk}");
        }
    }

    fn text(reasoning: &str, content: &str) -> Delta {
        Delta {
            reasoning: reasoning.into(),
            content: content.into(),
            ..Delta::default()
        }
    }

    fn timing(v: &JsonValue, k: &str) -> Option<u64> {
        v.get("timings")
            .and_then(|t| t.get(k))
            .and_then(JsonValue::as_u64)
    }

    fn content(v: &JsonValue) -> String {
        v.get("choices")
            .and_then(JsonValue::as_array)
            .and_then(|c| c[0].get("delta"))
            .and_then(|d| d.get("content"))
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string()
    }

    #[test]
    fn speculative_launches_go_out_as_one_chunk_each() {
        let (tx, rx) = pair();
        let mut w = writer(tx, true, false);
        // the first token: reported, then handed over
        w.on_event(&ev(LaunchKind::First, 1, 0, 0, 0, 0.0));
        w.push_token(text("", "A"));
        // launch 1 commits three tokens, then reports itself
        for t in ["b", "c", "d"] {
            w.push_token(text("", t));
        }
        w.on_event(&ev(LaunchKind::Step, 4, 1, 7, 2, 30.0));
        // launch 2: one token whose bytes the decoder held back
        w.push_token(text("", ""));
        w.on_event(&ev(LaunchKind::Step, 5, 2, 14, 2, 60.0));
        // launch 3: two tokens
        w.push_token(text("", "e"));
        w.push_token(text("", "f"));
        w.on_event(&ev(LaunchKind::Step, 7, 3, 21, 3, 90.0));
        assert_eq!(w.chunks, 4);
        assert!(w.take_pending().is_empty());
        drop(w);

        let c = payloads(rx);
        assert_eq!(c.len(), 4);
        assert_eq!(
            c.iter().map(content).collect::<Vec<_>>(),
            vec!["A", "bcd", "", "ef"]
        );
        let seq: Vec<(u64, u64)> = c
            .iter()
            .map(|v| {
                (
                    timing(v, "predicted_n").unwrap(),
                    timing(v, "launches").unwrap(),
                )
            })
            .collect();
        assert_eq!(seq, vec![(1, 0), (4, 1), (5, 2), (7, 3)]);
        assert_eq!(timing(&c[3], "draft_n"), Some(21));
        assert_eq!(timing(&c[3], "draft_n_accepted"), Some(3));
        assert_eq!(timing(&c[0], "prompt_n"), Some(50));
        // every chunk shows whole launches: tokens per launch = the differences
        let bars: Vec<u64> = seq.windows(2).map(|w| w[1].0 - w[0].0).collect();
        assert_eq!(bars, vec![3, 1, 2]);
    }

    #[test]
    fn one_token_steps_report_the_launch_before_the_token() {
        let (tx, rx) = pair();
        let mut w = writer(tx, true, false);
        w.on_event(&ev(LaunchKind::First, 1, 0, 0, 0, 0.0));
        w.push_token(text("think", ""));
        for (i, t) in ["x", "y"].iter().enumerate() {
            w.on_event(&ev(
                LaunchKind::Step,
                2 + i as u64,
                1 + i as u64,
                0,
                0,
                25.0 * (i + 1) as f64,
            ));
            w.push_token(text("", t));
        }
        drop(w);
        let c = payloads(rx);
        let seq: Vec<(u64, u64)> = c
            .iter()
            .map(|v| {
                (
                    timing(v, "predicted_n").unwrap(),
                    timing(v, "launches").unwrap(),
                )
            })
            .collect();
        assert_eq!(seq, vec![(1, 0), (2, 1), (3, 2)]);
        let d0 = c[0].get("choices").and_then(JsonValue::as_array).unwrap()[0]
            .get("delta")
            .unwrap();
        assert_eq!(
            d0.get("reasoning_content").and_then(JsonValue::as_str),
            Some("think")
        );
        assert_eq!(content(&c[1]), "x");
    }

    #[test]
    fn without_a_launch_feed_every_token_is_a_chunk_and_no_launch_count_is_claimed() {
        let (tx, rx) = pair();
        let mut w = writer(tx, false, false);
        w.push_token(text("", "a"));
        w.push_token(text("", "b"));
        drop(w);
        let c = payloads(rx);
        assert_eq!(c.len(), 2);
        assert_eq!(timing(&c[1], "predicted_n"), Some(2));
        assert!(c[1].get("timings").unwrap().get("launches").is_none());
        assert!(c[1].get("timings").unwrap().get("draft_n").is_none());
    }

    /// The launches of a short speculative reply: the first token, then two steps of two
    /// tokens (one accepted draft each). `ghosts`: hand the writer the drafts the engine would.
    fn ghost_run(w: &mut StreamOut, ghosts: bool) {
        let step = |gen: u64, n: u64| LaunchEvent {
            launch_emitted: 2,
            launch_drafted: 3,
            launch_accepted: 1,
            ..ev(LaunchKind::Step, gen, n, 3 * n, n, 5.0)
        };
        let s = |x: &[&str]| x.iter().map(|v| v.to_string()).collect::<Vec<_>>();
        w.push_token(text("", "A"));
        w.on_event(&ev(LaunchKind::First, 1, 0, 0, 0, 0.0));
        if ghosts {
            // step 1 launched with nothing in flight: its drafts go at once
            w.on_ghost(&s(&["b", "x", "y"]), 3, false);
        }
        w.push_token(text("", "b"));
        w.push_token(text("", "c"));
        if ghosts {
            // step 2 was in flight when step 1 landed: its drafts go with step 1's report
            w.on_ghost(&s(&["d", "z"]), 3, true);
        }
        w.on_event(&step(3, 1));
        w.push_token(text("", "d"));
        w.push_token(text("", "e"));
        w.on_event(&step(5, 2));
    }

    fn raw(mut rx: TcpStream) -> String {
        let mut s = String::new();
        rx.read_to_string(&mut s).unwrap();
        s
    }

    #[test]
    fn ghost_drafts_go_before_their_step_and_settle_with_it() {
        let (tx, rx) = pair();
        let mut w = writer(tx, true, false).with_ghost(true);
        ghost_run(&mut w, true);
        drop(w);
        let c = payloads(rx);
        assert_eq!(c.len(), 4, "first token, a ghost of its own, two steps");
        let g = |i: usize| c[i].get("gaudium_ghost");
        assert!(g(0).is_none());
        // the ghost of step 1 has no text and no choice
        assert_eq!(c[1].get("choices").and_then(JsonValue::as_array).map(|a| a.len()), Some(0));
        let d = g(1).unwrap().get("draft").unwrap();
        assert_eq!(d.get("width").and_then(JsonValue::as_u64), Some(3));
        assert_eq!(d.get("tokens").and_then(JsonValue::as_array).map(|a| a.len()), Some(3));
        assert!(g(1).unwrap().get("settle").is_none());
        // step 1's chunk: its text, its settling (one of three became text), step 2's drafts
        let content = c[2]
            .get("choices")
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|x| x.get("delta"))
            .and_then(|d| d.get("content"))
            .and_then(JsonValue::as_str);
        assert_eq!(content, Some("bc"));
        let st = g(2).unwrap().get("settle").unwrap();
        assert_eq!(st.get("solid").and_then(JsonValue::as_u64), Some(1));
        assert_eq!(st.get("faded").and_then(JsonValue::as_u64), Some(2));
        assert!(g(2).unwrap().get("draft").is_some());
        // step 2's chunk settles step 2's drafts and shows nothing new
        let st = g(3).unwrap().get("settle").unwrap();
        assert_eq!(st.get("solid").and_then(JsonValue::as_u64), Some(1));
        assert_eq!(st.get("faded").and_then(JsonValue::as_u64), Some(1));
        assert!(g(3).unwrap().get("draft").is_none());
    }

    /// A writer that did not ask writes the same bytes as before the feature, also when the
    /// engine hands it drafts; one that asked but got none writes them too.
    #[test]
    fn without_ghost_drafts_the_stream_is_byte_identical() {
        let run = |ghost: Option<bool>, drafts: bool| {
            let (tx, rx) = pair();
            let w = writer(tx, true, false);
            let mut w = match ghost {
                Some(on) => w.with_ghost(on),
                None => w,
            };
            ghost_run(&mut w, drafts);
            drop(w);
            raw(rx)
        };
        let before = run(None, false);
        assert!(!before.contains("gaudium_ghost"));
        assert_eq!(run(Some(false), true), before);
        assert_eq!(run(None, true), before);
        assert_eq!(run(Some(true), false), before);
        assert_ne!(run(Some(true), true), before);
    }

    #[test]
    fn prefill_progress_is_sent_only_when_asked_for() {
        let (tx, rx) = pair();
        let mut w = writer(tx, true, true);
        let mut p = ev(LaunchKind::Prefill, 0, 0, 0, 0, 0.0);
        p.prefill_pos = 25;
        p.request_ms = 12.0;
        w.on_event(&p);
        p.prefill_pos = 50; // the last tile is always reported
        w.on_event(&p);
        assert_eq!(w.timings().predicted_n, 0, "progress is not a launch");
        drop(w);
        let c = payloads(rx);
        assert_eq!(c.len(), 2);
        let pr = c[1].get("prompt_progress").unwrap();
        assert_eq!(pr.get("total").and_then(JsonValue::as_u64), Some(50));
        assert_eq!(pr.get("processed").and_then(JsonValue::as_u64), Some(50));

        let (tx, rx) = pair();
        let mut w = writer(tx, true, false);
        w.on_event(&p);
        drop(w);
        assert!(payloads(rx).is_empty());
    }

    #[test]
    fn tool_call_fragments_go_out_with_their_launch() {
        use super::super::outparse::ToolDelta;
        let (tx, rx) = pair();
        let mut w = writer(tx, true, false);
        // a forced call's opening belongs to no token: it goes out with the first launch
        w.add(Delta {
            tool_deltas: vec![ToolDelta {
                index: 0,
                header: true,
                id: "call_x".into(),
                name: "f".into(),
                arguments: String::new(),
            }],
            ..Delta::default()
        });
        w.on_event(&ev(LaunchKind::First, 1, 0, 0, 0, 0.0));
        let mut d = text("", "");
        d.push_tool_delta(ToolDelta {
            index: 0,
            arguments: "{\"a\":".into(),
            ..ToolDelta::default()
        });
        d.push_tool_delta(ToolDelta {
            index: 0,
            arguments: "1}".into(),
            ..ToolDelta::default()
        });
        w.push_token(d);
        assert!(w.take_pending().is_empty());
        drop(w);
        let c = payloads(rx);
        assert_eq!(c.len(), 1);
        let calls = c[0].get("choices").and_then(JsonValue::as_array).unwrap()[0]
            .get("delta")
            .and_then(|d| d.get("tool_calls"))
            .and_then(JsonValue::as_array)
            .unwrap()
            .to_vec();
        // fragments of one call join: the header carries the arguments that came with it
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].get("index").and_then(JsonValue::as_u64), Some(0));
        assert_eq!(
            calls[0].get("id").and_then(JsonValue::as_str),
            Some("call_x")
        );
        assert_eq!(
            calls[0].get("type").and_then(JsonValue::as_str),
            Some("function")
        );
        let f0 = calls[0].get("function").unwrap();
        assert_eq!(f0.get("name").and_then(JsonValue::as_str), Some("f"));
        assert_eq!(
            f0.get("arguments").and_then(JsonValue::as_str),
            Some("{\"a\":1}")
        );
        // a later fragment of the same call carries only its index and text
        let later = Delta {
            tool_deltas: vec![ToolDelta {
                index: 0,
                arguments: ",".into(),
                ..ToolDelta::default()
            }],
            ..Delta::default()
        };
        let j = json::parse_json(&delta_json(&later)).unwrap();
        let t = &j.get("tool_calls").and_then(JsonValue::as_array).unwrap()[0];
        assert!(t.get("id").is_none() && t.get("type").is_none());
        assert_eq!(
            t.get("function")
                .and_then(|f| f.get("arguments"))
                .and_then(JsonValue::as_str),
            Some(",")
        );
    }

    #[test]
    fn a_client_that_leaves_is_found_long_before_the_heartbeat() {
        let (tx, rx) = pair();
        let sink = SseSink::new(tx.into());
        let cancel = Arc::new(AtomicBool::new(false));
        let _guard = sink.keep_alive(": ka\n\n".into(), Duration::from_secs(600), cancel.clone()).unwrap();
        thread::sleep(CLIENT_CHECK * 2);
        assert!(!cancel.load(Ordering::Relaxed) && !sink.failed());
        assert_eq!(sink.state().log.len(), 1, "a client that stays gets no early line");
        drop(rx);
        let left = Instant::now();
        while !cancel.load(Ordering::Relaxed) {
            assert!(left.elapsed() < Duration::from_secs(20), "the client that left was not found");
            thread::sleep(Duration::from_millis(5));
        }
        assert!(sink.failed());
    }

    #[test]
    fn a_client_that_closed_only_its_sending_side_keeps_its_stream() {
        let (tx, mut rx) = pair();
        rx.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let sink = SseSink::new(tx.into());
        let cancel = Arc::new(AtomicBool::new(false));
        let guard = sink.keep_alive(": ka\n\n".into(), Duration::from_secs(600), cancel.clone()).unwrap();
        rx.shutdown(std::net::Shutdown::Write).unwrap();
        thread::sleep(CLIENT_CHECK * 4);
        sink.write(b"data: here\n\n").unwrap();
        sink.end();
        // (the last handle closes the connection, which ends the read)
        drop(guard);
        drop(sink);
        let mut raw = String::new();
        rx.read_to_string(&mut raw).unwrap();
        assert!(raw.contains("data: here") && raw.matches(": ka").count() <= 1, "{raw:?}");
        assert!(!cancel.load(Ordering::Relaxed));
    }

    #[test]
    fn keep_alive_goes_out_only_when_the_stream_is_quiet_and_never_after_its_end() {
        let (tx, mut rx) = pair();
        rx.set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let sink = SseSink::new(tx.into());
        let cancel = Arc::new(AtomicBool::new(false));
        let every = Duration::from_millis(60);
        let guard = sink
            .keep_alive(": ka\n\n".into(), every, cancel.clone())
            .expect("the keep-alive thread starts");
        // writes closer together than the heartbeat: no keep-alive between them
        for i in 0..10 {
            sink.write(format!("data: {i}\n\n").as_bytes()).unwrap();
            thread::sleep(Duration::from_millis(15));
        }
        // a quiet stream gets keep-alives: wait for two (a fixed sleep is not enough on a
        // loaded machine, where the keep-alive thread may not run for a while)
        let kas = |sink: &SseSink| sink.state().log.iter().filter(|(_, ka)| *ka).count();
        let waited = Instant::now();
        while kas(&sink) < 2 {
            assert!(waited.elapsed() < Duration::from_secs(10), "no keep-alives");
            thread::sleep(Duration::from_millis(5));
        }
        sink.end();
        // nothing is written after the end, by the keep-alive or by the writer
        thread::sleep(every * 2);
        assert!(sink.write(b"data: late\n\n").is_err());
        drop(guard);
        let log = sink.state().log.clone();
        drop(sink);
        let mut raw = String::new();
        rx.read_to_string(&mut raw).unwrap();
        // a keep-alive goes out only after `every` without a write (of data or a keep-alive),
        // measured where the sink wrote, so the machine's load cannot make this fail: when the
        // data writes come closer together than `every`, none falls between them
        for w in log.windows(2) {
            if w[1].1 {
                let quiet = w[1].0 - w[0].0;
                assert!(quiet >= every, "a keep-alive after {quiet:?} of quiet: {log:?}");
            }
        }
        let n = raw.matches(": ka").count();
        assert_eq!(n, log.iter().filter(|(_, ka)| *ka).count(), "{raw:?}");
        assert!(n >= 2, "{n} keep-alives: {raw:?}");
        let data: Vec<_> = raw.match_indices("data: ").map(|(i, _)| &raw[i..i + 7]).collect();
        assert_eq!(data, (0..10).map(|i| format!("data: {i}")).collect::<Vec<_>>());
        assert!(raw.ends_with("0\r\n\r\n"), "{raw:?}");
        assert!(!raw.contains("late"));
        assert!(!cancel.load(Ordering::Relaxed));
    }

    #[test]
    fn a_keep_alive_to_a_client_that_left_cancels_the_request() {
        let (tx, rx) = pair();
        drop(rx);
        let sink = SseSink::new(tx.into());
        let cancel = Arc::new(AtomicBool::new(false));
        let _guard = sink.keep_alive(
            ": ka\n\n".into(),
            Duration::from_millis(10),
            cancel.clone(),
        );
        let t = Instant::now();
        while !cancel.load(Ordering::Relaxed) && t.elapsed() < Duration::from_secs(5) {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(
            cancel.load(Ordering::Relaxed),
            "the failed write cancels the request"
        );
        // and the writer's next write fails at once
        assert!(sink.write(b"data: x\n\n").is_err());
    }

    /// Block events of one launch keep the order of its tokens: a call that ends and the text
    /// after it in the same launch stay two blocks, the call with all of its arguments (#139).
    #[test]
    fn a_launch_that_ends_a_call_and_starts_text_keeps_both_in_order() {
        use super::super::outparse::ToolDelta;
        let call = |index: usize, header: bool, arguments: &str| Delta {
            tool_deltas: vec![ToolDelta {
                index,
                header,
                id: format!("call_{index}"),
                name: if header { "f".into() } else { String::new() },
                arguments: arguments.into(),
            }],
            ..Delta::default()
        };
        let tokens = [
            text("", "A."),
            call(0, true, "{\"x\":"),
            call(0, false, "1}"),
            text("", "B."),
            call(1, true, "{\"x\":2}"),
        ];
        // streamed: the first token, then one speculative launch of the other four
        let (tx, rx) = pair();
        let mut w = writer(tx, true, false);
        w.anth = Some(Builder::new(true));
        w.on_event(&ev(LaunchKind::First, 1, 0, 0, 0, 0.0));
        for d in tokens.clone() {
            w.push_token(d);
        }
        w.on_event(&ev(LaunchKind::Step, 5, 1, 4, 4, 30.0));
        assert_eq!(w.chunks, 2);
        let mut b = w.anth.take().unwrap();
        let tail = w.take_held() + &b.close();
        w.write(&tail);
        drop(w);
        let events = payloads(rx);
        let starts: Vec<String> = events
            .iter()
            .filter_map(|e| e.get("content_block"))
            .map(|c| {
                c.get("type")
                    .and_then(JsonValue::as_str)
                    .unwrap()
                    .to_string()
            })
            .collect();
        assert_eq!(starts, ["text", "tool_use", "text", "tool_use"]);
        let args: String = events
            .iter()
            .filter(|e| e.get("index").and_then(JsonValue::as_u64) == Some(1))
            .filter_map(|e| e.get("delta").and_then(|d| d.get("partial_json")))
            .map(|j| j.as_str().unwrap().to_string())
            .collect();
        assert_eq!(args, "{\"x\":1}");
        // not streamed: the same blocks, whole
        let mut w = StreamOut::new(
            None,
            "msg-1",
            "m",
            7,
            false,
            false,
            50,
            true,
            Arc::new(AtomicBool::new(false)),
            ChunkForm::Chat,
        );
        w.anth = Some(Builder::new(true));
        for d in tokens {
            w.push_token(d);
        }
        w.on_event(&ev(LaunchKind::Step, 5, 1, 4, 4, 30.0));
        assert!(w.take_held().is_empty() && w.take_pending().is_empty());
        let mut b = w.anth.take().unwrap();
        b.close();
        let msg = json::parse_json(&b.message("msg-1", "m", "tool_use", "", "{}", "")).unwrap();
        let blocks: Vec<String> = msg
            .get("content")
            .and_then(JsonValue::as_array)
            .unwrap()
            .iter()
            .map(
                |c| match c.get("type").and_then(JsonValue::as_str).unwrap() {
                    "text" => c
                        .get("text")
                        .and_then(JsonValue::as_str)
                        .unwrap()
                        .to_string(),
                    _ => c.get("input").unwrap().dump(),
                },
            )
            .collect();
        assert_eq!(blocks, ["A.", "{\"x\":1}", "B.", "{\"x\":2}"]);
    }

    fn timing_f64(v: &JsonValue, k: &str) -> Option<f64> {
        v.get("timings")
            .and_then(|t| t.get(k))
            .and_then(JsonValue::as_f64)
    }

    #[test]
    fn cached_prompt_timings_match_final_completion_across_all_intermediate_chunks() {
        let total_prompt = 28_296u64;
        let reused = 28_160u64;
        let uncached = total_prompt - reused;
        let ttft_ms = 67.07f64;

        let (tx, rx) = pair();
        let mut w = StreamOut::new(
            Some(SseSink::new(tx.into())),
            "chatcmpl-cache",
            "m",
            7,
            true,
            false,
            total_prompt,
            true,
            Arc::new(AtomicBool::new(false)),
            ChunkForm::Chat,
        );
        let with_cache = |kind: LaunchKind, gen: u64, launches: u64, ms: f64| LaunchEvent {
            ttft_ms,
            prefill_pos: total_prompt,
            prompt_cached: reused,
            ..ev(kind, gen, launches, 0, 0, ms)
        };
        w.on_event(&with_cache(LaunchKind::Prefill, 0, 0, 0.0));
        assert_eq!(w.timings().cache_n, reused);
        assert_eq!(w.timings().prompt_n, uncached);

        w.on_event(&with_cache(LaunchKind::First, 1, 0, 0.0));
        w.push_token(text("", "Hello"));
        for (i, piece) in [" world", "!"].iter().enumerate() {
            w.push_token(text("", piece));
            w.on_event(&with_cache(
                LaunchKind::Step,
                2 + i as u64,
                1 + i as u64,
                10.0 * (i + 1) as f64,
            ));
        }
        drop(w);

        let final_timings = Timings {
            prompt_ms: ttft_ms,
            predicted_n: 3,
            predicted_ms: 20.0,
            launches: Some(2),
            ..Timings::of_prompt(total_prompt, reused)
        };
        let fin = json::parse_json(&format!("{{\"timings\":{}}}", final_timings.json())).unwrap();
        let fin_pps = timing_f64(&fin, "prompt_per_second").unwrap();
        let expected_pps = 1e3 * uncached as f64 / ttft_ms;
        let inflated_pps = 1e3 * total_prompt as f64 / ttft_ms;
        assert!((fin_pps - expected_pps).abs() < 0.02, "{fin_pps} vs {expected_pps}");
        assert!(fin_pps < inflated_pps / 100.0);

        let chunks = payloads(rx);
        assert_eq!(chunks.len(), 3);
        for (i, c) in chunks.iter().enumerate() {
            assert_eq!(timing(c, "cache_n"), Some(reused), "chunk {i}: {}", c.dump());
            assert_eq!(timing(c, "prompt_n"), Some(uncached), "chunk {i}: {}", c.dump());
            assert_eq!(
                timing_f64(c, "prompt_per_second"),
                Some(fin_pps),
                "chunk {i} must match final prompt_per_second with zero jump: {}",
                c.dump()
            );
        }
    }

    #[test]
    fn prompt_cached_is_preserved_when_subsequent_decode_events_omit_it() {
        let total_prompt = 28_296u64;
        let reused = 28_160u64;
        let uncached = total_prompt - reused;
        let ttft_ms = 67.07f64;

        // Case 1: Prefill sets prompt_cached; First and Step carry 0.
        let (tx, rx) = pair();
        let mut w = StreamOut::new(
            Some(SseSink::new(tx.into())),
            "chatcmpl-1",
            "m",
            7,
            true,
            true,
            total_prompt,
            true,
            Arc::new(AtomicBool::new(false)),
            ChunkForm::Chat,
        );
        w.on_event(&LaunchEvent {
            prefill_pos: reused,
            prompt_cached: reused,
            request_ms: 1.0,
            ..ev(LaunchKind::Prefill, 0, 0, 0, 0, 0.0)
        });
        assert_eq!(w.timings().cache_n, reused);
        assert_eq!(w.timings().prompt_n, uncached);
        w.on_event(&LaunchEvent {
            ttft_ms,
            prompt_cached: 0,
            ..ev(LaunchKind::First, 1, 0, 0, 0, 0.0)
        });
        w.push_token(text("", "A"));
        w.push_token(text("", "B"));
        w.on_event(&LaunchEvent {
            ttft_ms,
            prompt_cached: 0,
            ..ev(LaunchKind::Step, 2, 1, 0, 0, 12.0)
        });
        drop(w);
        let chunks = payloads(rx);
        assert_eq!(chunks.len(), 3, "progress + 2 text chunks");
        assert_eq!(
            chunks[0]
                .get("prompt_progress")
                .and_then(|p| p.get("cache"))
                .and_then(JsonValue::as_u64),
            Some(reused)
        );
        let expected_pps = (1e3 * uncached as f64 / ttft_ms * 100.0).round() / 100.0;
        for c in &chunks[1..] {
            assert_eq!(timing(c, "cache_n"), Some(reused), "{}", c.dump());
            assert_eq!(timing(c, "prompt_n"), Some(uncached), "{}", c.dump());
            assert!(
                (timing_f64(c, "prompt_per_second").unwrap() - expected_pps).abs() < 0.02,
                "{}",
                c.dump()
            );
        }

        // Case 2: First sets prompt_cached; Step carries 0.
        let (tx, rx) = pair();
        let mut w = StreamOut::new(
            Some(SseSink::new(tx.into())),
            "chatcmpl-2",
            "m",
            7,
            true,
            false,
            total_prompt,
            true,
            Arc::new(AtomicBool::new(false)),
            ChunkForm::Chat,
        );
        w.on_event(&LaunchEvent {
            ttft_ms,
            prompt_cached: reused,
            ..ev(LaunchKind::First, 1, 0, 0, 0, 0.0)
        });
        w.push_token(text("", "A"));
        w.push_token(text("", "B"));
        w.on_event(&LaunchEvent {
            ttft_ms,
            prompt_cached: 0,
            ..ev(LaunchKind::Step, 2, 1, 0, 0, 12.0)
        });
        drop(w);
        for c in payloads(rx) {
            assert_eq!(timing(&c, "cache_n"), Some(reused), "{}", c.dump());
            assert_eq!(timing(&c, "prompt_n"), Some(uncached), "{}", c.dump());
        }

        // Case 3: No decode launch feed (feed == false), Prefill carried prompt_cached.
        let (tx, rx) = pair();
        let mut w = StreamOut::new(
            Some(SseSink::new(tx.into())),
            "chatcmpl-3",
            "m",
            7,
            true,
            false,
            total_prompt,
            false,
            Arc::new(AtomicBool::new(false)),
            ChunkForm::Chat,
        );
        w.on_event(&LaunchEvent {
            prefill_pos: reused,
            prompt_cached: reused,
            ..ev(LaunchKind::Prefill, 0, 0, 0, 0, 0.0)
        });
        w.push_token(text("", "A"));
        drop(w);
        let chunks = payloads(rx);
        assert_eq!(chunks.len(), 1);
        assert_eq!(timing(&chunks[0], "cache_n"), Some(reused));
        assert_eq!(timing(&chunks[0], "prompt_n"), Some(uncached));
    }

    #[test]
    fn thinking_cut_trims_speculative_previews_and_resume_keeps_launch_totals() {
        let (tx, rx) = pair();
        let mut w = writer(tx, true, true).with_ghost(true);
        w.push_token(text("a", ""));
        w.on_event(&ev(LaunchKind::First, 1, 0, 0, 0, 0.0));
        w.on_ghost(&["b".into(), "c".into(), "d".into()], 3, false);
        w.push_token(text("b", ""));
        w.cut_thinking(1);
        w.push_token(text("", ""));
        w.on_ghost(&["dropped".into()], 1, true);
        w.on_event(&LaunchEvent {
            launch_emitted: 4,
            launch_drafted: 3,
            launch_accepted: 3,
            ..ev(LaunchKind::Step, 5, 1, 3, 3, 10.0)
        });
        w.resume_thinking(true);
        w.on_event(&ev(LaunchKind::Prefill, 0, 0, 0, 0, 0.0));
        w.on_event(&LaunchEvent {
            request_ms: 25.0,
            ttft_ms: 25.0,
            ..ev(LaunchKind::First, 1, 0, 0, 0, 0.0)
        });
        w.push_token(text("", "answer"));
        w.push_token(text("", "!"));
        w.on_event(&LaunchEvent {
            request_ms: 28.0,
            ..ev(LaunchKind::Step, 2, 1, 1, 0, 3.0)
        });
        let t = w.timings();
        assert_eq!((t.predicted_n, t.launches), (5, Some(2)));
        assert_eq!((t.draft_n, t.draft_n_accepted), (4, 3));
        assert_eq!((t.prompt_ms, t.predicted_ms), (80.0, 38.0));
        drop(w);
        let c = payloads(rx);
        assert_eq!(c.len(), 5);
        assert_eq!(timing(&c[2], "predicted_n"), Some(3));
        assert_eq!(timing(&c[3], "predicted_n"), Some(4));
        assert_eq!(timing(&c[3], "launches"), Some(1));
        let g = c[2].get("gaudium_ghost").unwrap();
        assert!(g.get("draft").is_none());
        let settle = g.get("settle").unwrap();
        assert_eq!(settle.get("solid").and_then(JsonValue::as_u64), Some(1));
        assert_eq!(settle.get("faded").and_then(JsonValue::as_u64), Some(2));
    }

    #[test]
    fn thinking_close_replaces_an_already_reported_token_and_keeps_lane_offsets() {
        let (tx, rx) = pair();
        let mut w = writer(tx, true, false);
        w.on_event(&ev(LaunchKind::First, 1, 0, 0, 0, 0.0));
        w.push_token(text("hi", ""));
        w.on_event(&ev(LaunchKind::Step, 2, 1, 0, 0, 5.0));
        w.cut_thinking(2);
        w.push_token(text("", ""));
        w.push_token(text("", ""));
        w.resume_thinking(false);
        w.on_event(&ev(LaunchKind::First, 4, 1, 0, 0, 16.0));
        w.push_token(text("", "answer"));
        drop(w);
        let c = payloads(rx);
        assert_eq!(c.len(), 3);
        assert_eq!(timing(&c[1], "predicted_n"), Some(3));
        assert_eq!(timing(&c[2], "predicted_n"), Some(4));
        assert_eq!(timing(&c[2], "launches"), Some(1));
    }

    #[test]
    fn resumed_run_after_first_token_does_not_overwrite_prompt_cached() {
        for run1_cached in [0u64, 24u64] {
            let (tx, rx) = pair();
            let mut w = writer(tx, true, false);
            w.on_event(&LaunchEvent {
                prompt_cached: run1_cached,
                ..ev(LaunchKind::First, 1, 0, 0, 0, 0.0)
            });
            w.push_token(text("think", ""));
            // a resumed run (thinking budget) reuses more tokens than the original prompt
            w.on_event(&LaunchEvent {
                prompt_cached: 48,
                ..ev(LaunchKind::Prefill, 0, 0, 0, 0, 0.0)
            });
            w.on_event(&LaunchEvent {
                prompt_cached: 48,
                ..ev(LaunchKind::First, 2, 0, 0, 0, 10.0)
            });
            w.push_token(text("", "answer"));
            drop(w);
            let chunks = payloads(rx);
            assert_eq!(chunks.len(), 2);
            for c in chunks {
                assert_eq!(timing(&c, "cache_n"), Some(run1_cached));
                assert_eq!(timing(&c, "prompt_n"), Some(50 - run1_cached));
            }
        }
    }
}
