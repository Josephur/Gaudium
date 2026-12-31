//! Request cancellation, API error/stream shaping, prompt rendering/tokenization, and `run_chat`.

use super::*;

/// Whether a resumed answer (after a thinking budget's forced close) carries the penalties' state
/// over: the answer's generation counts the kept reasoning and the marker as its own tokens
/// (`Qwen3GenParams::pen_carried`), and a bias that bans a token of the marker is refused with
/// the budget (`think_marker_banned`).
pub(super) const THINK_RESUME_CARRIES_PENALTIES: bool = true;

/// Whether a resumed answer carries a grammar's state over (its reasoning phase). Not yet: a
/// budgeted request with structured output is refused (`think_penalties_ok`).
pub(super) const THINK_RESUME_CARRIES_GRAMMAR: bool = false;

/// Whether `bias` bans a token of the end-of-thinking marker: the forced close would write a
/// token the request does not allow.
pub(super) fn think_marker_banned(bias: &crate::sampler_penalty::TokenMask, marker: &[i32]) -> bool {
    marker.iter().any(|&t| {
        u32::try_from(t).map_or(true, |t| {
            matches!(bias.class(t), crate::decisions::PenBias::PbBan)
        })
    })
}

/// Whether a resumed answer (after a thinking budget's forced close) runs for each choice of a
/// request with `n > 1` on its own. Not yet: such a request is refused (`ch_think_ok`).
pub(super) const THINK_RESUME_PER_CHOICE: bool = false;

/// What a cancel by one reply id reaches: the reply's own flag, and the generations it runs now
/// (a request's [`choices::ChoiceGroup`]: one generation, or one per choice of a chat request with
/// `n > 1`). A reply with server-side tools runs one generation per round under the one id its
/// client saw first (`tool_loop.rs`): a cancel reaches whichever round runs, and the loop between
/// rounds. A stop the parser asks for (a stop string, the call limit) sets only the generation's
/// own flag, never the reply's.
pub(super) struct CancelEntry {
    pub(super) reply: AtomicBool,
    pub(super) engine: Mutex<Option<Arc<choices::ChoiceGroup>>>,
    /// The engine has it: it reads its prompt or writes.
    pub(super) runs: AtomicBool,
    /// The stop of the server ended it ([`fault_exit::end_replies`]).
    pub(super) by_stop: AtomicBool,
}

impl CancelEntry {
    /// A reply of one request, whose generations are `group`'s.
    pub(super) fn single(group: &Arc<choices::ChoiceGroup>) -> Arc<CancelEntry> {
        Arc::new(CancelEntry {
            reply: AtomicBool::new(false),
            engine: Mutex::new(Some(Arc::clone(group))),
            runs: AtomicBool::new(false),
            by_stop: AtomicBool::new(false),
        })
    }

    /// A reply of several rounds, none running yet.
    pub(super) fn rounds() -> Arc<CancelEntry> {
        Arc::new(CancelEntry {
            reply: AtomicBool::new(false),
            engine: Mutex::new(None),
            runs: AtomicBool::new(false),
            by_stop: AtomicBool::new(false),
        })
    }

    /// The engine has the request from here on. `false`: the stop of the server ended it while it waited, and
    /// it is refused, also where it just got the card.
    // TODO(proof #1217): a request that the stop ended while it waited never becomes a reply.
    pub(super) fn begins(&self) -> bool {
        // under the lock, as `end_by_stop`: one of the two comes first
        let _e = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        self.runs.store(true, Ordering::SeqCst);
        !self.ended_by_stop()
    }

    /// Ends the reply for a server that stops, as a cancel does: at its next step. One that still waits for
    /// the card is refused instead, as a request that comes during the stop. One that runs is left alone
    /// unless it is `late`, and one that was cancelled before stays so. Whether it ran, if this ended it.
    pub(super) fn end_by_stop(&self, late: bool) -> Option<bool> {
        let e = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let runs = self.runs.load(Ordering::SeqCst);
        if self.cancelled() || runs && !late {
            return None;
        }
        self.by_stop.store(true, Ordering::SeqCst);
        self.reply.store(true, Ordering::Relaxed);
        if let Some(g) = e.as_ref() {
            g.cancel_all();
        }
        Some(runs)
    }

    pub(super) fn ended_by_stop(&self) -> bool {
        self.by_stop.load(Ordering::SeqCst)
    }

    /// Who cut a reply that was cut, for its details.
    pub(super) fn cut_by(&self) -> &'static str {
        if self.ended_by_stop() { "stop" } else { "cancel" }
    }

    /// Cancels the reply and every generation it runs. Idempotent.
    pub(super) fn cancel(&self) {
        // under the lock, so an `attach` never misses it
        let e = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        self.reply.store(true, Ordering::Relaxed);
        if let Some(g) = e.as_ref() {
            g.cancel_all();
        }
    }

    /// The reply was cancelled (or its client went away: the keep-alive or a write found it
    /// gone).
    pub(super) fn cancelled(&self) -> bool {
        self.reply.load(Ordering::Relaxed)
    }

    /// `group` holds the generations the reply runs now; a reply already cancelled cancels them
    /// at once.
    pub(super) fn attach(&self, group: &Arc<choices::ChoiceGroup>) {
        let mut e = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        *e = Some(Arc::clone(group));
        if self.reply.load(Ordering::Relaxed) {
            group.cancel_all();
        }
    }
}

/// A heartbeat of the reply's stream, or a write to it, that finds the client gone cancels the
/// reply and every generation it runs then, as a cancel by its id does.
impl stream_out::Cancel for CancelEntry {
    fn cancel(&self) {
        CancelEntry::cancel(self);
    }
}

/// Which API a chat request came in on: the shape of its reply and of its errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Api {
    /// `/v1/chat/completions`.
    Chat,
    /// `/v1/messages`; thinking blocks carry their text unless `show_thinking` is off.
    Messages { show_thinking: bool },
    /// `/v1/completions` and `/completions` (the text-completion shape), or `/completion`
    /// (`native`: the native completion shape).
    Completion { native: bool },
    /// `/v1/responses`: output items and semantic events (`responses.rs`).
    Responses,
}

impl Api {
    pub(super) fn error(self, stream: &mut Conn, status: u16, err_type: &str, msg: &str) {
        match self {
            Api::Chat | Api::Completion { .. } => write_error(stream, status, err_type, msg),
            Api::Messages { .. } => {
                // an engine that cannot take the request now is "overloaded" to these clients
                let status = if status == 503 { 529 } else { status };
                write_json(stream, status, &anthropic::error_json(status, msg));
            }
            Api::Responses => write_json(stream, status, &responses::error_json(msg, err_type, None)),
        }
    }

    /// What keeps a streamed reply open while nothing else is written: a `ping` event on the
    /// Messages stream, a comment line on the chat-completions, completions and Responses
    /// streams (clients skip both).
    pub(super) fn keep_alive_line(self) -> String {
        match self {
            Api::Chat | Api::Completion { .. } | Api::Responses => ": keep-alive\n\n".to_string(),
            Api::Messages { .. } => anthropic::sse("ping", "{\"type\":\"ping\"}"),
        }
    }

    /// An error after the event stream began (framed; the caller ends the stream).
    pub(super) fn stream_error(self, status: u16, msg: &str) -> String {
        match self {
            Api::Chat | Api::Completion { native: false } => format!(
                "data: {{\"error\":{{\"message\":{},\"type\":\"server_error\"}}}}\n\ndata: [DONE]\n\n",
                jq(msg)
            ),
            // a native stream has no end marker
            Api::Completion { native: true } => format!(
                "data: {{\"error\":{{\"message\":{},\"type\":\"server_error\"}}}}\n\n",
                jq(msg)
            ),
            Api::Messages { .. } => anthropic::sse("error", &anthropic::error_json(status, msg)),
            Api::Responses => responses::stream_error(msg),
        }
    }
}

/// A request's entry in the cancel table (`AppState::cancels`); dropping it removes the entry,
/// so a request leaves no entry behind on any way out.
pub(super) struct CancelSlot<'a> {
    pub(super) cancels: &'a Mutex<HashMap<String, Arc<CancelEntry>>>,
    pub(super) id: &'a str,
}

impl Drop for CancelSlot<'_> {
    fn drop(&mut self) {
        self.cancels.lock().unwrap().remove(self.id);
    }
}

/// Ends a response: closes its open item, keeps it in the store unless the request said
/// `store: false`, a DELETE reached it, or the store can not take it, and hands the response
/// object to a cancel waiting for it. Returns the events still to write (the terminal one last)
/// and the response object.
pub(super) fn end_response(
    state: &AppState,
    b: &mut responses::Builder,
    req_id: &str,
    ending: responses::Ending,
    usage: &str,
    extra: &str,
) -> (String, String) {
    let mut events = b.close(ending);
    let stored = match state.responses.put(req_id, b.head().store, || {
        response_store::StoredResponse {
            id: req_id.to_string(),
            response: b.response(ending, None, usage, true, extra, false),
            input: b.head().input.clone(),
            own_from: b.head().own_from,
        }
    }) {
        Ok(kept) => kept,
        Err(e) => {
            crate::log_behind!("[server] response {req_id} not stored: {e}");
            false
        }
    };
    let resp = b.response(ending, None, usage, stored, extra, false);
    state.responses.settle(req_id, &resp);
    events.push_str(&b.finish(ending, &resp));
    (events, resp)
}

/// The events that end a stream that failed: a response that began ends as `response.failed`
/// in its own sequence (`resp`: its builder); every other stream gets its API's error event.
pub(super) fn stream_fail_events(
    api: Api,
    resp: Option<&mut responses::Builder>,
    status: u16,
    msg: &str,
) -> String {
    match resp {
        Some(b) => {
            let mut events = b.close(responses::Ending::Failed);
            let r = b.response(responses::Ending::Failed, Some(msg), "null", false, "", false);
            events.push_str(&b.finish(responses::Ending::Failed, &r));
            events
        }
        None => api.stream_error(status, msg),
    }
}

/// The prompt of a chat request: rendered with the model's own chat template, else with the
/// built-in text template of its family (which has no tools).
pub(super) fn prepare_prompt(
    a2ui_enabled: bool,
    m: &RegisteredModel,
    body: &JsonValue,
) -> Result<ChatPrompt, String> {
    // a request that declares A2UI renderer capabilities gets the instructions in its system turn
    let (with_a2ui, a2ui_note) = match a2ui::apply(a2ui_enabled, body)? {
        a2ui::Applied::Injected(b) => (Some(b), None),
        a2ui::Applied::Unchanged { note } => (None, note),
    };
    let body = with_a2ui.as_ref().unwrap_or(body);
    let mut prompt = render_prompt(m, body)?;
    prompt.ignored.extend(a2ui_note);
    Ok(prompt)
}

pub(super) fn render_prompt(m: &RegisteredModel, body: &JsonValue) -> Result<ChatPrompt, String> {
    // an image, a video or a clip the model does not take is settled before its template sees the part
    let without = chat::without_untaken(body, &untaken(m))?;
    // A prior image is part of the Pixtral prompt and its prefix identity too.
    if let Some((_, reasons)) = &without {
        if m.spec.family == ModelFamily::NemoChonk {
            return Err(reasons.join(", "));
        }
    }
    let (body, told) = without.as_ref().map_or((body, &[][..]), |(b, told)| (b, told));
    let mut prompt = if m.tekken_meta.is_some() {
        chat::render_mistral_chat(&m.format, body, m.tekken_meta.as_ref())?
    } else if m.qwen4_protocol {
        chat::render_qwen4_chat(&m.format, body)?
    } else {
        // a marker someone typed is text: only the template's own are an attachment's place
        typed_markers::Markers::of(m).render(body, |body| match &m.chat {
            Some(t) => chat::render_chat(t, body),
            None => render_builtin(m, body),
        })?
    };
    prompt.ignored.extend_from_slice(told);
    Ok(prompt)
}

/// The media the model does not take, and the refusal of each.
pub(super) fn untaken(m: &RegisteredModel) -> chat::Untaken {
    if m.chat.is_none() && !m.qwen4_protocol && m.tekken_meta.is_none() {
        let why = |what: &str| Some(format!("this model has no chat template, and the built-in text template takes no {what}"));
        return chat::Untaken { visual: why("images or videos"), audio: why("audio") };
    }
    chat::Untaken {
        visual: m.vision.is_none().then(|| no_vision(m)),
        audio: m.audio.is_none().then(|| no_audio(m)),
    }
}

pub(super) fn no_vision(m: &RegisteredModel) -> String {
    if let Some(why) = &m.images_left_out {
        why.clone()
    } else if m.spec.minicpm_o.is_some() {
        "the images and videos of a MiniCPM-o model are not read yet (#1560, #1562): it is served as text only".into()
    } else if m.spec.has_vision {
        "this model is served without its vision tower (text only)".into()
    } else {
        "this model takes no images or videos (text only)".into()
    }
}

pub(super) fn no_audio(m: &RegisteredModel) -> String {
    let heard = m.spec.gemma4.as_ref().is_some_and(|g| g.has_audio);
    if let Some(why) = m.images_left_out.as_ref().filter(|_| heard) {
        // (audio goes with the image path)
        why.clone()
    } else if heard {
        "this model is served without audio input (--audio-max-tokens 0, or without its image path)".into()
    } else if m.spec.minicpm_o.is_some() {
        "the audio of a MiniCPM-o model is not read yet (#1561): it is served as text only".into()
    } else {
        "audio input is not supported by this model".into()
    }
}

/// The prompt of a model without a chat template of its own.
pub(super) fn render_builtin(m: &RegisteredModel, body: &JsonValue) -> Result<ChatPrompt, String> {
    // (it writes no date, and what is no day is refused as for every other model)
    chat::day_of(body)?;
    let text = build_model_chat_prompt(m, body, m.spec.family == ModelFamily::Qwen35Dense)?;
    let reasoning_open = match (
        text.rfind(&m.format.think_open),
        text.rfind(&m.format.think_close),
    ) {
        (Some(open), Some(close)) => close < open,
        (Some(_), None) => true,
        _ => false,
    };
    let mut ignored = Vec::new();
    if body
        .get("tools")
        .and_then(JsonValue::as_array)
        .is_some_and(|a| !a.is_empty())
    {
        ignored.push("tools (this model has no chat template)".to_string());
    }
    Ok(ChatPrompt {
        text,
        reasoning_open,
        reasoning_off: false,
        tools: None,
        forced_prefix: String::new(),
        single_call: false,
        continue_final: false,
        ignored,
        media: Vec::new(),
        segments: None,
        typed: None,
    })
}

/// The token ids of a rendered prompt and its prepared images and videos. Each video is written
/// into the text as its timed temporal patches first; after tokenising, every image / video pad
/// is expanded to its tower input's token count. `with_pixels` false computes sizes only (a
/// token count without decoding pixels).
#[cfg(test)]
pub(super) fn tokenize_prompt(
    m: &RegisteredModel,
    prompt: &ChatPrompt,
    with_pixels: bool,
) -> Result<(Vec<i32>, Option<RequestMedia>, audio_in::RequestClips), String> {
    tokenize_prompt_with_media(m, prompt, with_pixels, None)
}

pub(super) fn tokenize_prompt_with_media(
    m: &RegisteredModel,
    prompt: &ChatPrompt,
    with_pixels: bool,
    media_rt: Option<DecodePass<'_>>,
) -> Result<(Vec<i32>, Option<RequestMedia>, audio_in::RequestClips), String> {
    let limits = m.vision.as_ref().map_or_else(MediaLimits::default, |v| v.limits);
    let (audio, visual): (Vec<_>, Vec<_>) = prompt.media.iter().partition(|r| r.is_audio());
    // audio clips: decoded here (their features are small)
    let clips = if audio.is_empty() {
        audio_in::RequestClips::default()
    } else {
        audio_in::prepare_clips(&audio, m.audio.as_ref().ok_or_else(|| no_audio(m))?, &limits)?
    };
    let media = if visual.is_empty() {
        None
    } else {
        let visual: Vec<_> = visual.into_iter().cloned().collect();
        let prepared = RequestMedia::prepare_pass(&visual, m.vision.as_ref().ok_or_else(|| no_vision(m))?, with_pixels, media_rt)?;
        // TODO(proof #1217): a Pixtral request either retains every image or fails before admission.
        if m.spec.family == ModelFamily::NemoChonk {
            if let Some(reason) = prepared.left_out().next() {
                return Err(reason.to_owned());
            }
        }
        Some(prepared)
    };
    Ok((ids_with_media(m, prompt, media.as_ref(), &clips)?, media, clips))
}

/// The token ids of a rendered prompt with its prepared media written in. In a segment-protocol prompt
/// the placeholders are expanded in the scaffolding segments only (a placeholder string a user typed is
/// data and stays text), and each segment is encoded with its own special-token flag, so message data
/// never becomes a control token.
pub(super) fn ids_with_media(
    m: &RegisteredModel,
    prompt: &ChatPrompt,
    media: Option<&RequestMedia>,
    clips: &audio_in::RequestClips,
) -> Result<Vec<i32>, String> {
    let write = |text: &str| -> Result<String, String> {
        // the clips' runs first, then the pictures
        let text = if clips.is_empty() { text.to_string() } else { audio_in::expand_text(text, clips)? };
        match media {
            Some(md) => md.expand_text(&text),
            None => Ok(text),
        }
    };
    let plain = clips.is_empty() && media.is_none();
    let ids = match &prompt.segments {
        Some(segs) if plain => crate::model_text::encode_qwen4_segments(&m.tokenizer, segs),
        Some(segs) => {
            let mut segs = segs.clone();
            expand_control_segments(&mut segs, write)?;
            crate::model_text::encode_qwen4_segments(&m.tokenizer, &segs)
        }
        None if plain => prompt.encode(&m.tokenizer, prompt.to_expand()),
        None => prompt.encode(&m.tokenizer, &write(prompt.to_expand())?),
    };
    match (media, &m.vision) {
        (Some(md), Some(serve)) => md.expand_ids(&ids, &serve.spec),
        _ => Ok(ids),
    }
}

/// Applies a placeholder expansion to the scaffolding segments as one text (the expansion counts
/// and orders the placeholders across the whole prompt) and puts each piece back in its segment.
/// Data segments are left as they are.
pub(super) fn expand_control_segments(
    segs: &mut [crate::model_text::qwen4_chat::Qwen4Segment],
    expand: impl FnOnce(&str) -> Result<String, String>,
) -> Result<(), String> {
    const SEP: char = '\u{0}';
    let control: Vec<usize> = (0..segs.len()).filter(|&i| segs[i].allow_special).collect();
    if control.iter().any(|&i| segs[i].text.contains(SEP)) {
        return Err("a chat protocol segment holds a NUL character".into());
    }
    let joined = control
        .iter()
        .map(|&i| segs[i].text.as_str())
        .collect::<Vec<_>>()
        .join(&SEP.to_string());
    let expanded = expand(&joined)?;
    let pieces: Vec<&str> = expanded.split(SEP).collect();
    if pieces.len() != control.len() {
        return Err("the media expansion changed the chat protocol's segments".into());
    }
    for (&i, piece) in control.iter().zip(pieces) {
        segs[i].text = piece.to_string();
    }
    Ok(())
}

/// Turns a request's binary documents into their text (`documents.rs`): Messages `document`
/// blocks, chat `file` parts or Responses `input_file` parts. An uploaded file (`file_id`) becomes
/// inline data first (`files.rs`), so it is read like an inline one. A document `url` is fetched only through the MCP
/// proxy's rules (`McpProxy::fetch`), and only when the proxy is on. Returns the fields accepted
/// but not applied, and the files of earlier messages left out because they cannot be read.
pub(super) fn expand_documents(
    state: &AppState,
    req: &HttpRequest,
    val: &mut JsonValue,
    shape: DocShape,
) -> Result<Vec<String>, String> {
    let mut told = match shape {
        DocShape::Messages => files::resolve_messages(state, req, val),
        DocShape::Chat => files::resolve_chat(state, req, val),
        DocShape::Responses => files::resolve_responses(state, req, val),
    }?;
    // one verdict on the request's key, hosts and site decides a document fetch, as it decides
    // a page's request through the proxy and a request of the MCP connector: the proxy's gate
    // (`px_gate`, in `McpProxy::fetch`), which also refuses it when the proxy is off
    let caller = state.proxy.caller(req, check_auth(&state.cfg, req));
    let fetch = |url: &str, max: u64| state.proxy.fetch_document(caller, url, max);
    // a model that takes images reads a scanned page as the images it draws, within its media
    // limits
    let model = state.find_model(val.get("model").and_then(JsonValue::as_str));
    let page_images = state.models[model].vision.as_ref().map(|v| crate::pdf::ImageLimits {
        max_bytes: v.limits.max_bytes,
        max_pixels: v.limits.max_pixels,
        max_items: v.limits.max_items,
    });
    let ctx = documents::Ctx {
        limits: state.cfg.pdf,
        fetch: Some(&fetch),
        page_images,
    };
    told.extend(match shape {
        DocShape::Messages => documents::expand_messages(val, &ctx),
        DocShape::Chat => documents::expand_chat(val, &ctx),
        DocShape::Responses => documents::expand_responses(val, &ctx),
    }?);
    Ok(told)
}

/// The API shape of a request whose documents are expanded (`expand_documents`).
#[derive(Clone, Copy)]
pub(super) enum DocShape {
    /// Messages `document` blocks.
    Messages,
    /// Chat-completions `file` parts.
    Chat,
    /// Responses `input_file` parts.
    Responses,
}

/// Messages and Responses pass even null through to the same type checks as chat.
pub(super) fn forward_controls(body: &JsonValue, chat: &mut Vec<(&str, JsonValue)>) {
    for name in [fusion::ENABLE_FIELD, fusion::CATEGORY_FIELD, "ignore_eos"] {
        if let Some(value) = body.get(name) {
            chat.push((name, value.clone()));
        }
    }
}


/// The report of a reply resumed after a forced end of thinking: `first` up to the cut, then
/// `second` (whose prefill counts as decode time, after the reply's first token). The caller sets
/// the generated tokens to the reply as kept.
pub(super) fn resumed_report(
    first: crate::engine::GenReport,
    second: crate::engine::GenReport,
) -> crate::engine::GenReport {
    let decode_ms = first.decode_ms + second.ttft_ms + second.decode_ms;
    let launches = first.launches + second.launches;
    let mut generated_tokens = first.generated_tokens;
    generated_tokens.extend(second.generated_tokens);
    let mut forks = first.forks;
    forks.extend(second.forks);
    let mut rep = crate::engine::GenReport {
        generated_tokens,
        decode_ms,
        ms_per_step: if launches > 0 {
            decode_ms / launches as f64
        } else {
            0.0
        },
        stopped_by_eos: second.stopped_by_eos,
        stopped_by_cancel: second.stopped_by_cancel,
        forks,
        launches,
        drafted: first.drafted + second.drafted,
        draft_accepted: first.draft_accepted + second.draft_accepted,
        sample_check_rows: first.sample_check_rows + second.sample_check_rows,
        sample_check_mismatches: first.sample_check_mismatches + second.sample_check_mismatches,
        shortlist_rows: first.shortlist_rows + second.shortlist_rows,
        full_rows: first.full_rows + second.full_rows,
        ..first
    };
    set_token_rates(&mut rep);
    rep
}

/// Decode tok/s and tokens per launch from the report's own token list (reported only), for a
/// report whose tokens the server replaced or joined.
pub(super) fn set_token_rates(rep: &mut crate::engine::GenReport) {
    let n = rep.generated_tokens.len().saturating_sub(1) as f64;
    rep.decode_tok_s = if rep.decode_ms > 0.0 {
        n / rep.decode_ms * 1e3
    } else {
        0.0
    };
    rep.tokens_per_launch = if rep.launches > 0 {
        n / rep.launches as f64
    } else {
        0.0
    };
}

/// The events of a request's lane jobs, each tagged with its generation: first those that came
/// while the request waited for its first job's lane, then the channel's.
pub(super) struct LaneEvents {
    pub(super) state: Arc<AppState>,
    pub(super) idx: usize,
    /// The jobs' stop flags.
    pub(super) flags: Vec<Arc<AtomicBool>>,
    pub(super) rx: std::sync::mpsc::Receiver<(usize, LaneOut)>,
    pub(super) early: VecDeque<(usize, LaneOut)>,
}

impl LaneEvents {
    /// The next event; `None` once every job's sender is gone.
    pub(super) fn recv(&mut self) -> Option<(usize, LaneOut)> {
        self.early.pop_front().or_else(|| self.wait(&|| ()))
    }

    /// The channel's next event; `look` runs four times a second until it comes.
    pub(super) fn wait(&self, look: &dyn Fn()) -> Option<(usize, LaneOut)> {
        use std::sync::mpsc::RecvTimeoutError::{Disconnected, Timeout};
        loop {
            match self.rx.recv_timeout(Duration::from_millis(250)) {
                Ok(ev) => return Some(ev),
                Err(Disconnected) => return None,
                Err(Timeout) => look(),
            }
            // TODO(proof #1217): a cancelled job leaves the line within one wait, also
            // while every lane is busy, and its images with it.
            if self.flags.iter().any(|f| f.load(Ordering::Relaxed)) {
                self.state.lanes.drop_cancelled(self.idx);
            }
        }
    }
}

pub(super) fn lane_output(
    state: Arc<AppState>,
    idx: usize,
    generation: usize,
    tx: std::sync::mpsc::Sender<(usize, LaneOut)>,
) -> impl FnMut(LaneOut) + Send + 'static {
    move |event| {
        if let LaneOut::Done(done) = &event {
            if let Some(prefix) = done.prefix {
                let mut slot = state.slot.lock().unwrap();
                // The lane session owns the engine while sending completion. A request writer
                // may consume this snapshot much later, after another reply or model load.
                if matches!(slot.lifecycle, Lifecycle::Ready(model) if model == idx)
                    && slot.engine.is_none()
                {
                    slot.prefix = Some(prefix);
                }
            }
        }
        let _ = tx.send((generation, event));
    }
}

/// Puts `jobs` (generations `0..`, queued together: the first prefills the prompt, the ones that
/// find a lane beside it copy it from there) in the model's lane session, starting the session
/// when it is not running, and waits for the first one's lane: the jobs' events then come tagged
/// by generation. Each job's `out` is replaced by the channel's sender. A session that can not
/// start ends them all here; with `group` (the jobs are its generations, counted there) the
/// others are told to stop, and the error comes once each one delivered its end. The error says
/// beside its text whether the request had been cancelled before.
pub(super) fn join_lanes(
    state: &Arc<AppState>,
    idx: usize,
    jobs: Vec<LaneJob>,
    group: Option<&choices::ChoiceGroup>,
    gave_up: &dyn Fn() -> bool,
) -> Result<LaneEvents, (String, bool)> {
    let (tx, rx) = crate::engine::generation_events::<(usize, LaneOut)>();
    let flags: Vec<Arc<AtomicBool>> = jobs.iter().map(|j| Arc::clone(&j.cancel)).collect();
    let jobs: Vec<LaneJob> = jobs
        .into_iter()
        .enumerate()
        .map(|(r, mut job)| {
            job.out = Box::new(lane_output(Arc::clone(state), idx, r, tx.clone()));
            job
        })
        .collect();
    drop(tx);
    if state.lanes.submit_all(idx, jobs) {
        let st = Arc::clone(state);
        if let Err(e) = crate::threads::spawn_os(
            thread::Builder::new().name("gaudium-lanes".into()),
            move || drive_lanes(st, idx),
        ) {
            state
                .lanes
                .fail_waiting(idx, &format!("start the lane session: {e}"));
        }
    }
    // the request waits for its first job's lane; a session that cannot start ends it here. While
    // the server waits in the card queue, a request whose client went away is cancelled (its
    // queued jobs then leave the line).
    let mut feed = LaneEvents { state: Arc::clone(state), idx, flags, rx, early: VecDeque::new() };
    let look = || {
        if let Some(g) = group.filter(|_| state.card.as_ref().is_some_and(|cq| !cq.has_turn()) && gave_up()) {
            g.cancel_all();
        }
    };
    let err = loop {
        match feed.wait(&look) {
            // (the reader sees it too: it says whether the launches will be reported)
            Some((0, ev @ LaneOut::Started { .. })) => {
                feed.early.push_front((0, ev));
                break None;
            }
            Some((0, LaneOut::Done(d))) => {
                if let Some(g) = group {
                    g.run_ended();
                }
                break Some(d.report.err().unwrap_or_default());
            }
            Some((0, LaneOut::Token(_))) | None => break Some("the lane session ended".to_string()),
            Some(other) => feed.early.push_back(other),
        }
    };
    let Some(e) = err else {
        return Ok(feed);
    };
    let cancelled = group.is_some_and(choices::ChoiceGroup::cancelled);
    if let Some(g) = group {
        // the other generations are stopped, and the request answers once each has ended
        g.cancel_all();
        while !g.done() {
            match feed.recv() {
                Some((_, LaneOut::Done(_))) => g.run_ended(),
                Some(_) => {}
                None => break,
            }
        }
    }
    Err((e, cancelled))
}

/// A request refused before the engine takes it: a status and an error body, or, for a later round
/// of a reply whose stream began (`begun`), an error event that ends the stream.
pub(super) fn refuse(
    api: Api,
    stream: &mut Conn,
    begun: Option<&SseSink>,
    status: u16,
    kind: &str,
    msg: &str,
) {
    match begun {
        Some(s) => {
            let _ = s.write(api.stream_error(status, msg).as_bytes());
            s.end();
        }
        None => api.error(stream, status, kind, msg),
    }
}

/// Runs one chat request: prompt, card turn, generation, and the reply in the shape of `api`.
/// `ignored`: request fields the caller already found accepted but not applied. `rounds`: the
/// request is one generation round of a Messages reply with server-side tools; its blocks go on
/// from the ones before, and at its end it hands the round's outcome over instead of finishing
/// the reply (`tool_loop.rs`).
pub(super) fn run_chat(
    state: &Arc<AppState>,
    val: &JsonValue,
    stream: &mut Conn,
    api: Api,
    mut ignored: Vec<String>,
    fusion_admission: Option<u64>,
    rounds: Option<&mut tool_loop::Rounds>,
) {
    let t_arrival = Instant::now();
    let mut waited = WaitStages::new(t_arrival);
    let begun = rounds.as_deref().and_then(|r| r.sink.clone());
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if state.is_image_request(val) {
        return refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", "use the image endpoint for this model");
    }
    let idx = state.find_model(val.get("model").and_then(|v| v.as_str()));
    let m = &state.models[idx];
    if m.is_embedding {
        refuse(
            api,
            stream,
            begun.as_ref(),
            400,
            "invalid_request_error",
            &format!("model '{}' is an embedding model; use /v1/embeddings", m.id),
        );
        return;
    }
    if let Some(why) = state.refusal(idx) {
        refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", why);
        return;
    }
    let prompt = match prepare_prompt(state.cfg.a2ui, m, val) {
        Ok(p) => p,
        Err(e) => {
            refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", &e);
            return;
        }
    };
    waited.ends(Stage::Template);
    ignored.extend(prompt.ignored.iter().cloned());
    // CPU media can be prepared before admission. A hardware decoder must
    // borrow the resident context, so only probe sizes in that case. Never
    // supply an unbound decoder to a pixel-producing pass.
    let device_media = !prompt.media.is_empty() && m.vision.as_ref().is_some_and(|serve| {
        crate::vision::media::needs_card_decode(&prompt.media, serve, &state.media)
    });
    let peer = (!prompt.media.is_empty()).then(|| stream.try_clone().ok()).flatten();
    let gone = || peer.as_ref().is_some_and(Conn::peer_closed);
    let pass = if device_media {
        DecodePass::Routed(&state.media, NEVER_GONE)
    } else {
        DecodePass::Cpu(&state.media, &gone)
    };
    let (prompt_ids, media, audio) =
        match tokenize_prompt_with_media(m, &prompt, !device_media, Some(pass)) {
        Ok(x) => x,
        Err(e) => {
            refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", &e);
            return;
        }
    };
    waited.ends(Stage::Tokenizing);
    // a part that is left out has a note to the model in its place (`MediaPart::unusable`)
    for l in media.iter().flat_map(RequestMedia::left_out).chain(audio.left_out()) {
        crate::log_behind!("[server] {l}");
        ignored.push(l.to_string());
    }
    let req_max = val
        .get("max_tokens")
        .or_else(|| val.get("max_completion_tokens"))
        .and_then(|v| v.as_u64())
        .filter(|&v| v > 0);
    run_prompt(
        state,
        val,
        stream,
        api,
        PreparedPrompt {
            t_arrival,
            waited,
            fusion_admission,
            idx,
            prompt,
            ids: prompt_ids,
            media,
            device_media,
            audio,
            req_max,
            ignored,
        },
        rounds,
    );
}

