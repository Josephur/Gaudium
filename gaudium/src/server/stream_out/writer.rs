//! `StreamOut` state, constructors, timings, insight/logprob staging, and UTF-8 char draining.

use super::*;

/// The shape of the text chunks a stream carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::server) enum ChunkForm {
    /// Chat-completion chunks (`choices[].delta`).
    Chat,
    /// Text-completion chunks (`choices[].text`).
    Text,
    /// The native completion shape (`content`, `stop`).
    Native,
}

pub(in crate::server) struct StreamOut {
    /// `None`: a non-streaming request (nothing is written; counters still run).
    pub(super) stream: Option<SseSink>,
    /// `"id":..,"object":..,"created":..,"model":..` of every chunk (not of native chunks).
    pub(super) chunk_head: String,
    pub(super) form: ChunkForm,
    pub(super) timings_per_token: bool,
    pub(super) return_progress: bool,
    pub(super) n_prompt: u64,
    /// The engine reports its launches (else: one chunk per token).
    pub(super) feed: bool,
    /// Cancels the request (a write to the client failed).
    pub(super) cancel: Arc<dyn Cancel>,
    /// The choice this writer streams (`choices[].index` of its chunks).
    pub(super) index: u64,
    /// Parsed output not written yet.
    pub(super) pending: Delta,
    /// Block-structured framing (the Messages API) instead of chat-completion chunks. It is fed
    /// every delta as it arrives, streamed or not, so its blocks keep the order of the output.
    pub anth: Option<Builder>,
    /// Output-item framing (the Responses API) instead of chat-completion chunks; like `anth`,
    /// it is fed every delta as it arrives.
    pub resp: Option<crate::server::responses::Builder>,
    /// Block or item events built but not written yet (they go out when their launch is
    /// complete).
    pub(super) held: String,
    /// Tokens handed over by the token callback.
    pub(super) seen: u64,
    /// Tokens covered by the launches reported so far.
    pub(super) covered: u64,
    /// Reply length before a forced thinking close and length including its marker.
    pub(super) thinking_cut: Option<(u64, u64)>,
    /// Single-request engines restart their counters for the answer after the cut.
    pub(super) before_resume: Option<LaunchEvent>,
    /// Prompt tokens taken over from a held prefix during this request's first prefill.
    pub(super) prompt_cached: u64,
    pub(super) last: Option<LaunchEvent>,
    pub(super) started: Instant,
    pub(super) first_token_at: Option<Instant>,
    pub(super) last_token_at: Option<Instant>,
    pub(super) last_progress: Option<Instant>,
    pub write_failed: bool,
    /// Text chunks written (the role chunk and progress chunks are not counted).
    pub chunks: u64,
    /// The request asks for per-token log-probabilities (`choices[].logprobs`).
    pub logprobs: bool,
    /// Log-probability entries not written yet (one per token, in order).
    pub(super) lp_pending: Vec<LpEntry>,
    /// Ghost drafts (`server/ghost.rs`): `None` unless the request asked and the server offers
    /// them.
    pub(super) ghost: Option<crate::server::ghost::GhostOut>,
    /// The readouts of the features on the NIC cores for this choice's generation
    /// (`server/insight.rs`); `None`: the request did not ask.
    pub(super) insight: Option<crate::nic::insight::InsightTap>,
    /// The texts of the tokens generated since the last chunk that carried them, and the reply
    /// index of the first (kept only when the mind reader's panel needs them).
    pub(super) ins_tokens: Vec<String>,
    /// Bytes of generated tokens that do not end a character yet.
    pub(super) ins_partial: Vec<u8>,
    pub(super) ins_from: u64,
    /// The request's number, which the readouts carry.
    pub(super) ins_job: u64,
    pub(super) ins_want_tokens: bool,
}

/// One generated token's log-probability entry, in the shape of the stream's form (each field
/// already JSON).
#[derive(Clone)]
pub(in crate::server) enum LpEntry {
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
pub(super) fn take_whole_chars(pending: &mut Vec<u8>) -> String {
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
        self.ghost = on.then(crate::server::ghost::GhostOut::default);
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
        crate::server::insight::chunk_member(&t.drain(), Some((from, &toks)), self.ins_job, t.take_no_readout().as_deref())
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

    /// When the first and the last token so far came.
    pub fn token_times(&self) -> (Option<Instant>, Option<Instant>) {
        (self.first_token_at, self.last_token_at)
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
    pub(super) fn take_in(&mut self, d: Delta) {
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

}
