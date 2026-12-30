//! OpenAI-compatible embeddings endpoint (`POST /v1/embeddings`, `POST /embeddings`) and
//! cross-request dynamic batch coalescing queue (`EmbedHub`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::engine::embed::format_embeddings_json;
use crate::engine::EmbedOpts;
use crate::json::JsonValue;
use crate::model_spec::PoolingType;
use crate::verified::SessionMove;

use super::conn::{Conn, CLIENT_CHECK};
use super::readout::jq;
use super::{write_error, write_json, AppState, HttpRequest, RegisteredModel, TurnLimits};
use crate::vision::PreparedImage;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EncodingFormat {
    Float,
    Base64,
}

/// Queued embedding work item from one HTTP request.
pub(super) struct EmbedJob {
    pub items: Vec<Vec<i32>>,
    /// The images of every item; empty where no item has one.
    pub images: Vec<Vec<PreparedImage>>,
    pub opts: EmbedOpts,
    pub cancel: Arc<AtomicBool>,
    pub done: mpsc::Sender<Result<Vec<Vec<f32>>, String>>,
}

impl EmbedJob {
    /// The rows its texts take in a tile of `cap` rows.
    fn rows(&self, cap: usize) -> usize {
        self.items.iter().map(|ids| crate::engine::embed::slot(ids.len(), cap)).sum()
    }

    /// The encoder may refuse an image, which must fail the request it came with alone.
    fn has_images(&self) -> bool {
        self.images.iter().any(|own| !own.is_empty())
    }
}

fn opts_match(a: &EmbedOpts, b: &EmbedOpts) -> bool {
    a.pooling == b.pooling && a.dimensions == b.dimensions && a.normalize == b.normalize
}

#[derive(Default)]
struct ModelEmbeds {
    active: bool,
    queue: VecDeque<(Instant, EmbedJob)>,
    /// How many requests are likely to wait at this time, and until when they are waited for
    /// ([`EmbedHub::answered`]).
    back: Option<(usize, Instant)>,
}

/// How long the card is kept for the clients just answered. One that sends text after text is back with
/// its next one within a millisecond or two; a tile takes 13 to 38.
const CLIENTS_RETURN: Duration = Duration::from_millis(3);

/// Per-model embedding queues coordinating dynamic batching and card turns.
pub(super) struct EmbedHub {
    mu: Mutex<Vec<ModelEmbeds>>,
    /// A request came.
    came: Condvar,
}

impl EmbedHub {
    pub fn new(models: usize) -> Self {
        Self {
            mu: Mutex::new((0..models).map(|_| ModelEmbeds::default()).collect()),
            came: Condvar::new(),
        }
    }

    /// Notes that `jobs` requests of model `idx` get their answers now. Several clients that send text after
    /// text would else never share a tile again: the first one back would take the card alone.
    // TODO(rusty-bends-overhaul): a request waits for others only behind the answer to another client, and
    // never past CLIENTS_RETURN from that answer.
    pub fn answered(&self, idx: usize, jobs: usize) {
        let mut g = self.mu.lock().unwrap();
        let m = &mut g[idx];
        let all = m.queue.len() + jobs;
        m.back = (all > 1).then(|| (all, Instant::now() + CLIENTS_RETURN));
    }

    /// Waits until the clients just answered are back (up to `max_slots`), their time is over, or
    /// the requests that wait fill a tile of `max_tokens`. With `max_slots <= 1`, no extra wait is
    /// added because only one request can enter each batch.
    pub fn gather(&self, idx: usize, max_tokens: usize, max_slots: usize) {
        let mut g = self.mu.lock().unwrap();
        if max_slots <= 1 {
            g[idx].back = None;
            return;
        }
        while let Some((jobs, until)) = g[idx].back {
            let q = &g[idx].queue;
            let left = until.saturating_duration_since(Instant::now());
            let target = jobs.min(max_slots);
            if left.is_zero()
                || q.len() >= target
                || q.iter().map(|(_, j)| j.rows(max_tokens)).sum::<usize>() >= max_tokens
            {
                g[idx].back = None;
                return;
            }
            g = self.came.wait_timeout(g, left).unwrap().0;
        }
    }

    /// Enqueues an embedding job for model `idx`, returning `true` when the caller must spawn
    /// [`drive_embeddings`].
    pub fn submit(&self, idx: usize, job: EmbedJob) -> bool {
        let mut g = self.mu.lock().unwrap();
        let m = &mut g[idx];
        m.queue.push_back((Instant::now(), job));
        let start = crate::core::lanes::session_starts(m.active);
        m.active = true;
        self.came.notify_all();
        start
    }

    /// Number of models with an active embedding driver session.
    pub fn sessions(&self) -> u64 {
        self.mu.lock().unwrap().iter().filter(|m| m.active).count() as u64
    }

    /// Arrival time of model `idx`'s oldest waiting request.
    pub fn oldest(&self, idx: usize) -> Option<Instant> {
        self.mu.lock().unwrap()[idx].queue.front().map(|(t, _)| *t)
    }

    /// Drops waiting cancelled jobs for model `idx`, returning whether any job remains queued.
    pub fn drop_cancelled(&self, idx: usize) -> bool {
        let (gone, left) = {
            let mut g = self.mu.lock().unwrap();
            let q = &mut g[idx].queue;
            let (gone, keep): (VecDeque<_>, VecDeque<_>) = std::mem::take(q)
                .into_iter()
                .partition(|(_, j)| j.cancel.load(Ordering::Relaxed));
            *q = keep;
            let gone: Vec<EmbedJob> = gone.into_iter().map(|(_, j)| j).collect();
            (gone, !q.is_empty())
        };
        end_jobs(gone, "cancelled while waiting for the card");
        left
    }

    /// Ends model `idx`'s driver session if its queue is empty.
    pub fn end_if_empty(&self, idx: usize) -> bool {
        let mut g = self.mu.lock().unwrap();
        let m = &mut g[idx];
        let next = crate::core::lanes::session_next(true, !m.queue.is_empty(), false);
        if next != SessionMove::SmEnd {
            return false;
        }
        m.active = false;
        true
    }

    /// Fails all waiting jobs of model `idx` and ends its session.
    pub fn fail_waiting(&self, idx: usize, why: &str) {
        let gone: Vec<EmbedJob> = {
            let mut g = self.mu.lock().unwrap();
            let m = &mut g[idx];
            m.active = false;
            std::mem::take(&mut m.queue)
                .into_iter()
                .map(|(_, j)| j)
                .collect()
        };
        end_jobs(gone, why);
    }

    /// Dequeues the oldest active job and coalesces up to `max_slots` compatible non-cancelled jobs
    /// (total rows up to `max_tokens`) when the front job fits within the packed bucket limit. A
    /// job with images is a batch of its own.
    // TODO(rusty-bends-overhaul): a batch holds at most `max_slots.max(1)` jobs and a batch that
    // holds an image holds one job.
    pub fn take_batch(&self, idx: usize, max_tokens: usize, max_slots: usize) -> Vec<EmbedJob> {
        let max_slots = max_slots.max(1);
        let mut cancelled = Vec::new();
        let mut batch = Vec::new();
        {
            let mut g = self.mu.lock().unwrap();
            let q = &mut g[idx].queue;
            let mut first = None;
            while let Some((_, j)) = q.pop_front() {
                if j.cancel.load(Ordering::Relaxed) {
                    cancelled.push(j);
                } else {
                    first = Some(j);
                    break;
                }
            }
            if let Some(head) = first {
                let mut accum_rows = head.rows(max_tokens);
                batch.push(head);
                if batch.len() < max_slots && accum_rows <= max_tokens && !batch[0].has_images() {
                    let mut i = 0;
                    while i < q.len() && batch.len() < max_slots {
                        if q[i].1.cancel.load(Ordering::Relaxed) {
                            if let Some((_, c)) = q.remove(i) {
                                cancelled.push(c);
                            }
                            continue;
                        }
                        let cand_rows = q[i].1.rows(max_tokens);
                        if !q[i].1.has_images()
                            && opts_match(&q[i].1.opts, &batch[0].opts)
                            && accum_rows.saturating_add(cand_rows) <= max_tokens
                        {
                            if let Some((_, next)) = q.remove(i) {
                                accum_rows += cand_rows;
                                batch.push(next);
                            }
                            continue;
                        }
                        i += 1;
                    }
                }
            }
        }
        end_jobs(cancelled, "cancelled while waiting for the card");
        batch
    }
}

fn end_jobs(jobs: Vec<EmbedJob>, why: &str) {
    for j in jobs {
        let _ = j.done.send(Err(why.to_string()));
    }
}

/// Card driver thread for model `idx`'s queued embedding requests.
pub(super) fn drive_embeddings(state: Arc<AppState>, idx: usize) {
    let limits = || TurnLimits::read(state.cfg.queue_config.as_deref());
    let batch_budget = state.models[idx].embed_batch.max(1) as usize;
    let max_slots = state.models[idx].lanes.max(1);
    loop {
        // (before the card is asked for: another model's request may take it meanwhile)
        state.embeds.gather(idx, batch_budget, max_slots);
        let since = state.embeds.oldest(idx).unwrap_or_else(Instant::now);
        let Some(turn) = state.turns.acquire_from_unless(
            idx,
            since,
            || state.resident_state(),
            limits,
            || !state.embeds.drop_cancelled(idx),
        ) else {
            if state.embeds.end_if_empty(idx) {
                return;
            }
            continue;
        };
        let gave_up = std::cell::Cell::new(false);
        let cancelled = || {
            gave_up.set(!state.embeds.drop_cancelled(idx));
            gave_up.get()
        };
        if let Err(e) = state.ensure_loaded_with(idx, false, &cancelled) {
            drop(turn);
            if gave_up.get() {
                if state.embeds.end_if_empty(idx) {
                    return;
                }
                continue;
            }
            state.embeds.fail_waiting(idx, &e);
            return;
        }

        let op = state.card_op.lock().unwrap();
        let mut jobs = state.embeds.take_batch(idx, batch_budget, max_slots);
        if jobs.is_empty() {
            drop(op);
            drop(turn);
            if state.embeds.end_if_empty(idx) {
                state.idle_work();
                return;
            }
            continue;
        }

        let engine = {
            let mut s = state.slot.lock().unwrap();
            match s.engine.take() {
                Some(e) if s.resident_idx == Some(idx) => {
                    s.active_requests = jobs.len() as u64;
                    s.last_activity = Instant::now();
                    Some(e)
                }
                other => {
                    s.engine = other;
                    None
                }
            }
        };
        let Some(mut engine) = engine else {
            drop(op);
            drop(turn);
            end_jobs(jobs, "model unloaded concurrently; retry request");
            state
                .embeds
                .fail_waiting(idx, "model unloaded concurrently; retry request");
            return;
        };
        state.publish_engine_event();

        let opts = jobs[0].opts.clone();
        let single_cancel = (jobs.len() == 1).then(|| Arc::clone(&jobs[0].cancel));
        let mut counts = Vec::with_capacity(jobs.len());
        let mut combined = Vec::new();
        let mut images = Vec::new();
        for job in &mut jobs {
            counts.push(job.items.len());
            images.resize_with(combined.len(), Vec::new);
            images.append(&mut job.images);
            combined.append(&mut job.items);
        }
        // (texts alone cross to a worker without a word about images)
        match images.iter().any(|own| !own.is_empty()) {
            true => images.resize_with(combined.len(), Vec::new),
            false => images.clear(),
        }

        let res = engine.set_embed_images(images).and_then(|()| engine.embed_batch(&combined, &opts, single_cancel.as_deref()));
        let poisoned = engine.is_poisoned();
        if poisoned {
            let why = res
                .err()
                .unwrap_or_else(|| "engine stream drain failed; engine discarded".to_string());
            let full_why = state.dispose_poisoned_engine(engine, why, false);
            drop(op);
            drop(turn);
            end_jobs(jobs, &full_why);
            state.embeds.fail_waiting(idx, &full_why);
            state.publish_engine_event();
            return;
        }

        {
            let mut s = state.slot.lock().unwrap();
            s.engine = Some(engine);
            s.idle_due = state.host_cache.is_some();
            s.active_requests = 0;
            s.last_activity = Instant::now();
        }
        drop(op);
        drop(turn);
        state.publish_engine_event();

        state.embeds.answered(idx, jobs.len());
        match res {
            Ok(report) => {
                let mut iter = report.embeddings.into_iter();
                for (job, count) in jobs.into_iter().zip(counts) {
                    let slice: Vec<Vec<f32>> = iter.by_ref().take(count).collect();
                    let _ = if slice.len() == count {
                        job.done.send(Ok(slice))
                    } else {
                        job.done
                            .send(Err("embedding count mismatch from engine".into()))
                    };
                }
            }
            Err(why) => end_jobs(jobs, &why),
        }

        if state.embeds.end_if_empty(idx) {
            state.idle_work();
            return;
        }
    }
}

fn write_exceed_ctx_error(stream: &mut Conn, n_prompt_tokens: usize, n_ctx: u64) {
    let msg = format!(
        "request ({n_prompt_tokens} tokens) exceeds the available context size ({n_ctx} tokens), try increasing it"
    );
    let body = format!(
        "{{\"error\":{{\"code\":400,\"message\":{},\"type\":\"exceed_context_size_error\",\"n_prompt_tokens\":{n_prompt_tokens},\"n_ctx\":{n_ctx}}}}}",
        jq(&msg)
    );
    write_json(stream, 400, &body);
}

fn parse_token_id_array(arr: &[JsonValue], vocab: u64, what: &str) -> Result<Vec<i32>, String> {
    if arr.is_empty() {
        return Err(format!("{what} must not be empty"));
    }
    let mut ids = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let Some(id) = item.as_i64() else {
            return Err(format!("{what}[{idx}] must be an integer token id"));
        };
        if id < 0 || (id as u64) >= vocab {
            return Err(format!(
                "{what}[{idx}] token id {id} is out of vocabulary range 0..{vocab}"
            ));
        }
        ids.push(id as i32);
    }
    Ok(ids)
}

/// The token ids of every input of a request and its images: `input` as texts, token ids or objects
/// ([`shown_input`]), or one conversation in `messages`.
fn read_inputs(state: &AppState, m: &RegisteredModel, val: &JsonValue) -> Result<(Vec<Vec<i32>>, Vec<Vec<PreparedImage>>), String> {
    let of = |key: &str| val.get(key).filter(|v| !matches!(v, JsonValue::Null));
    let text = |s: &str| m.text.encode_embedding_text(&m.tokenizer, s);
    let shown = |body: &JsonValue| -> Result<(Vec<i32>, Vec<PreparedImage>), String> {
        let prompt = super::prepare_prompt(false, m, body)?;
        let pass = crate::vision::media::DecodePass::Cpu(&state.media, crate::vision::media::NEVER_GONE);
        let (ids, media, audio) = super::tokenize_prompt_with_media(m, &prompt, true, Some(pass))?;
        if let Some(l) = media.iter().flat_map(|v| v.left_out()).chain(audio.left_out()).next() {
            return Err(l.to_string());
        }
        Ok((m.text.embedding_ends(&m.tokenizer, ids), media.map_or_else(Vec::new, |v| v.into_tower_inputs())))
    };
    match (of("input"), of("messages")) {
        (Some(_), Some(_)) => Err("give either 'input' or 'messages'".into()),
        (None, None) => Err("'input' is required".into()),
        (None, Some(messages)) => {
            let body = JsonValue::Object([("messages".to_string(), messages.clone())].into());
            let (ids, images) = shown(&body)?;
            Ok((vec![ids], vec![images]))
        }
        (Some(input), None) => {
            let items = match input {
                JsonValue::Array(items) if items.iter().any(|v| v.as_object().is_some()) => &items[..],
                JsonValue::Object(_) => std::slice::from_ref(input),
                _ => {
                    // (the engine's own limit: an id past it would fail the whole batch there)
                    return Ok((parse_embed_input(input, m.spec.vocab, text)?, vec![]));
                }
            };
            let own = m.text.embedding_instruction();
            let read = |(i, item): (usize, &JsonValue)| match item {
                JsonValue::Str(s) => Ok((text(s), vec![])),
                _ => shown_input(item, own.as_deref()).and_then(|body| shown(&body)).map_err(|e| format!("'input[{i}]': {e}")),
            };
            Ok(items.iter().enumerate().map(read).collect::<Result<Vec<_>, _>>()?.into_iter().unzip())
        }
    }
}

/// The conversation an object of `input` stands for: what the model is asked to do with it
/// (`instruction`, else the checkpoint's own), then the videos, images and text it embeds.
fn shown_input(item: &JsonValue, own: Option<&str>) -> Result<JsonValue, String> {
    let object = |pairs: &[(&str, JsonValue)]| JsonValue::Object(pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect());
    let string = |s: &str| JsonValue::Str(s.to_string());
    let fields = item.as_object().ok_or("must be a string or an object")?;
    if let Some(other) = fields.iter().map(|(k, _)| k).find(|k| !["text", "image", "video", "instruction"].contains(&k.as_str())) {
        return Err(format!("unknown field '{other}' (text, image, video and instruction are known)"));
    }
    let word = |key: &str| match item.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Str(s)) => Ok(Some(s.as_str())),
        Some(_) => Err(format!("'{key}' must be a string")),
    };
    let mut parts = Vec::new();
    for (key, kind) in [("video", "video_url"), ("image", "image_url")] {
        let all = match item.get(key) {
            None | Some(JsonValue::Null) => &[][..],
            Some(JsonValue::Array(all)) => all,
            Some(one) => std::slice::from_ref(one),
        };
        for one in all {
            let url = one.as_str().or_else(|| one.get("url")?.as_str()).ok_or_else(|| format!("'{key}' must be a URL or a list of them"))?;
            parts.push(object(&[("type", string(kind)), (kind, object(&[("url", string(url))]))]));
        }
    }
    if let Some(text) = word("text")? {
        parts.push(object(&[("type", string("text")), ("text", string(text))]));
    }
    if parts.is_empty() {
        return Err("needs a text, an image or a video".into());
    }
    let asked = word("instruction")?.or(own);
    // (these models are asked in whole sentences)
    let sentence = |s: &str| format!("{}{}", s.trim(), if s.trim().ends_with(char::is_alphanumeric) { "." } else { "" });
    let mut messages: Vec<JsonValue> = asked.iter().map(|s| object(&[("role", string("system")), ("content", string(&sentence(s)))])).collect();
    messages.push(object(&[("role", string("user")), ("content", JsonValue::Array(parts))]));
    Ok(object(&[("messages", JsonValue::Array(messages))]))
}

pub(super) fn parse_embed_input<F>(
    val: &JsonValue,
    vocab: u64,
    mut tokenize: F,
) -> Result<Vec<Vec<i32>>, String>
where
    F: FnMut(&str) -> Vec<i32>,
{
    match val {
        JsonValue::Str(s) => Ok(vec![tokenize(s)]),
        JsonValue::Array(items) => {
            if items.is_empty() {
                return Err("'input' array must not be empty".into());
            }
            match &items[0] {
                JsonValue::Str(_) => {
                    let mut out = Vec::with_capacity(items.len());
                    for (i, item) in items.iter().enumerate() {
                        let Some(s) = item.as_str() else {
                            return Err(format!("'input[{i}]' must be a string"));
                        };
                        out.push(tokenize(s));
                    }
                    Ok(out)
                }
                JsonValue::Int(_) | JsonValue::Float(_) => {
                    Ok(vec![parse_token_id_array(items, vocab, "'input'")?])
                }
                JsonValue::Array(_) => {
                    let mut out = Vec::with_capacity(items.len());
                    for (i, item) in items.iter().enumerate() {
                        let Some(sub) = item.as_array() else {
                            return Err(format!("'input[{i}]' must be an array of token ids"));
                        };
                        out.push(parse_token_id_array(
                            sub,
                            vocab,
                            &format!("'input[{i}]'"),
                        )?);
                    }
                    Ok(out)
                }
                _ => Err(
                    "'input' must be a string, array of strings, token id array, or array of token id arrays"
                        .into(),
                ),
            }
        }
        _ => Err(
            "'input' must be a string, array of strings, token id array, or array of token id arrays"
                .into(),
        ),
    }
}

fn encode_response(
    model_id: &str,
    embeddings: &[Vec<f32>],
    prompt_tokens: usize,
    format: EncodingFormat,
) -> String {
    format_embeddings_json(
        model_id,
        embeddings,
        prompt_tokens,
        format == EncodingFormat::Base64,
    )
}

/// `POST /v1/embeddings` and `POST /embeddings`.
pub(super) fn handle_embeddings(state: &Arc<AppState>, req: &HttpRequest, stream: &mut Conn) {
    super::batches::note_generation(state);
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(val) = crate::json::parse_json(&body_str) else {
        write_error(stream, 400, "invalid_request_error", "invalid JSON body");
        return;
    };
    if val.as_object().is_none() {
        write_error(
            stream,
            400,
            "invalid_request_error",
            "the request body must be a JSON object",
        );
        return;
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if state.is_image_request(&val) {
        return write_error(stream, 400, "invalid_request_error", "use the image endpoint for this model");
    }
    let requested_model = match val.get("model") {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::Str(s)) => Some(s.as_str()),
        Some(_) => {
            write_error(stream, 400, "invalid_request_error", "'model' must be a string");
            return;
        }
    };
    let idx = match requested_model {
        Some(name) if !name.is_empty() => state.find_model(Some(name)),
        _ => {
            let res = state.find_model(None);
            if state.models[res].is_embedding {
                res
            } else {
                state
                    .models
                    .iter()
                    .position(|m| m.is_embedding)
                    .unwrap_or(res)
            }
        }
    };
    let m = &state.models[idx];
    if let Some(why) = state.refusal(idx) {
        write_error(stream, 400, "invalid_request_error", why);
        return;
    }
    if !m.is_embedding {
        write_error(
            stream,
            400,
            "invalid_request_error",
            &format!(
                "model '{}' is not an embedding model (serve with --embeddings or load an embedding checkpoint)",
                m.id
            ),
        );
        return;
    }

    let encoding_format = match val.get("encoding_format") {
        None | Some(JsonValue::Null) => EncodingFormat::Float,
        Some(JsonValue::Str(s)) if s == "float" => EncodingFormat::Float,
        Some(JsonValue::Str(s)) if s == "base64" => EncodingFormat::Base64,
        Some(_) => {
            write_error(
                stream,
                400,
                "invalid_request_error",
                "'encoding_format' must be \"float\" or \"base64\"",
            );
            return;
        }
    };

    let dimensions = match val.get("dimensions") {
        None | Some(JsonValue::Null) => None,
        Some(v) => match v.as_u64() {
            Some(d) if d >= 1 && d <= m.spec.hidden => Some(d as usize),
            _ => {
                write_error(
                    stream,
                    400,
                    "invalid_request_error",
                    &format!("'dimensions' must be an integer between 1 and {}", m.spec.hidden),
                );
                return;
            }
        },
    };

    let pooling = match val.get("pooling_type").or_else(|| val.get("pooling")) {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::Str(s)) => match PoolingType::parse(s) {
            Some(p) => Some(p),
            None => {
                write_error(
                    stream,
                    400,
                    "invalid_request_error",
                    &format!("unsupported pooling '{s}'; expected last, mean, or cls"),
                );
                return;
            }
        },
        Some(_) => {
            write_error(
                stream,
                400,
                "invalid_request_error",
                "'pooling_type' must be a string (last, mean, or cls)",
            );
            return;
        }
    };

    let normalize = match val.get("normalize") {
        None | Some(JsonValue::Null) => true,
        Some(v) => match v.as_bool() {
            Some(b) => b,
            None => {
                write_error(stream, 400, "invalid_request_error", "'normalize' must be a boolean");
                return;
            }
        },
    };

    let (items, images) = match read_inputs(state, m, &val) {
        Ok(v) => v,
        Err(e) => {
            write_error(stream, 400, "invalid_request_error", &e);
            return;
        }
    };

    for ids in &items {
        if ids.is_empty() {
            write_error(
                stream,
                400,
                "invalid_request_error",
                "embedding input must contain at least one token",
            );
            return;
        }
        if (ids.len() as u64) > m.max_ctx {
            write_exceed_ctx_error(stream, ids.len(), m.max_ctx);
            return;
        }
    }

    let prompt_tokens: usize = items.iter().map(Vec::len).sum();
    let (tx, rx) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let job = EmbedJob {
        items,
        images,
        opts: EmbedOpts {
            pooling,
            dimensions,
            normalize,
        },
        cancel: Arc::clone(&cancel),
        done: tx,
    };

    // Embeddings use their own queue, but have the same priority over
    // background learning as chat. Do not send any input to the learner.
    let _foreground = state.dfusion.as_ref().map(|(_, f)| {
        let _slot = state.slot.lock().unwrap();
        f.foreground()
    });
    if state.embeds.submit(idx, job) {
        let st = Arc::clone(state);
        if let Err(e) = crate::threads::spawn_os(
            std::thread::Builder::new().name(format!("gaudium-embed-{idx}")),
            move || drive_embeddings(st, idx),
        ) {
            state
                .embeds
                .fail_waiting(idx, &format!("failed to start embedding driver: {e}"));
            write_error(stream, 500, "server_error", &e.to_string());
            return;
        }
    }

    // A client that left gives up its place, or the rest of a long text, for the next request.
    let answer = loop {
        match rx.recv_timeout(CLIENT_CHECK) {
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if stream.client_left() {
                    cancel.store(true, Ordering::Relaxed);
                }
            }
            answer => break answer,
        }
    };
    match answer {
        Ok(Ok(embeddings)) => {
            let body = encode_response(&m.id, &embeddings, prompt_tokens, encoding_format);
            write_json(stream, 200, &body);
        }
        Ok(Err(why)) => {
            // (the same text again may cost one more load of the few a server allows)
            stream.no_retry(crate::engine::direct_close::costs_a_load(&why));
            write_error(stream, 500, "server_error", &why);
        }
        Err(_) => {
            write_error(stream, 500, "server_error", "embedding worker exited unexpectedly");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_job(tokens: usize, opts: EmbedOpts) -> (EmbedJob, mpsc::Receiver<Result<Vec<Vec<f32>>, String>>) {
        let (tx, rx) = mpsc::channel();
        let job = EmbedJob {
            items: vec![vec![1; tokens]],
            images: vec![],
            opts,
            cancel: Arc::new(AtomicBool::new(false)),
            done: tx,
        };
        (job, rx)
    }

    #[test]
    fn a_request_waits_for_the_clients_just_answered_and_not_for_long() {
        let hub = EmbedHub::new(2);
        let mut kept = vec![];
        let mut submit = |tokens: usize| {
            let (job, rx) = mk_job(tokens, EmbedOpts::default());
            hub.submit(0, job);
            kept.push(rx);
        };
        let waits = |idx: usize| {
            let t = Instant::now();
            hub.gather(idx, 512, 16);
            t.elapsed()
        };
        let noted = |idx: usize| hub.mu.lock().unwrap()[idx].back;
        // one client alone never waits, nor does another model; two that take turns do
        hub.answered(0, 1);
        assert!(noted(0).is_none());
        submit(50);
        hub.answered(0, 1);
        assert!(noted(0).is_some_and(|(jobs, _)| jobs == 2));
        hub.answered(0, 2);
        assert!(noted(0).is_some_and(|(jobs, _)| jobs == 3) && noted(1).is_none());
        // two of three are missing: the time runs out, once
        assert!(waits(0) >= CLIENTS_RETURN - Duration::from_millis(1));
        assert!(noted(0).is_none());
        // all are back, or a tile is full: no wait, however far away the time is
        let far = Instant::now() + Duration::from_secs(600);
        submit(50);
        submit(50);
        hub.mu.lock().unwrap()[0].back = Some((3, far));
        assert!(waits(0) < Duration::from_secs(60));
        submit(400);
        hub.mu.lock().unwrap()[0].back = Some((16, far));
        assert!(waits(0) < Duration::from_secs(60));
        // a request that comes ends the wait where it is the last one
        hub.take_batch(0, 512, 16);
        hub.take_batch(0, 512, 16);
        hub.mu.lock().unwrap()[0].back = Some((1, far));
        std::thread::scope(|s| {
            let waiting = s.spawn(|| hub.gather(0, 512, 16));
            submit(50);
            waiting.join().unwrap();
        });
        assert!(noted(0).is_none());
        // max_slots <= 1 never waits for returning clients
        hub.mu.lock().unwrap()[0].back = Some((4, far));
        let t = Instant::now();
        hub.gather(0, 512, 1);
        assert!(t.elapsed() < Duration::from_secs(60) && noted(0).is_none());
    }

    #[test]
    fn embed_hub_caps_joined_batch_at_max_slots() {
        for slots in [1usize, 3, 16] {
            let hub = EmbedHub::new(1);
            let mut rxs = Vec::new();
            let total = slots + 2;
            for _ in 0..total {
                let (job, rx) = mk_job(8, EmbedOpts::default());
                hub.submit(0, job);
                rxs.push(rx);
            }
            let first = hub.take_batch(0, 1024, slots);
            assert_eq!(first.len(), slots, "slots={slots}");
            let mut seen = first.len();
            loop {
                let next = hub.take_batch(0, 1024, slots);
                if next.is_empty() {
                    break;
                }
                assert!(next.len() <= slots, "slots={slots} got {}", next.len());
                seen += next.len();
            }
            assert_eq!(seen, total, "slots={slots}");
            assert!(hub.end_if_empty(0));
        }
    }

    #[test]
    fn embed_hub_coalesces_matching_jobs_up_to_max_tokens_and_avoids_starvation() {
        let hub = EmbedHub::new(1);
        let default_opts = EmbedOpts::default();
        let mrl_opts = EmbedOpts {
            dimensions: Some(1024),
            ..EmbedOpts::default()
        };

        let (j1, _r1) = mk_job(200, default_opts.clone());
        let (j2, _r2) = mk_job(100, mrl_opts.clone());
        let (j3, _r3) = mk_job(250, default_opts.clone());
        let (j4, _r4) = mk_job(400, default_opts);

        assert!(hub.submit(0, j1));
        assert!(!hub.submit(0, j2));
        assert!(!hub.submit(0, j3));
        assert!(!hub.submit(0, j4));

        // First batch picks j1 (200) and coalesces j3 (250), 256 rows each, skipping mrl j2 and huge j4
        let b1 = hub.take_batch(0, 512, 16);
        assert_eq!(b1.len(), 2);
        assert_eq!(b1[0].items[0].len(), 200);
        assert_eq!(b1[1].items[0].len(), 250);
        assert!(!hub.end_if_empty(0));

        // Next batch starts with j2 (mrl_opts), preventing starvation
        let b2 = hub.take_batch(0, 512, 16);
        assert_eq!(b2.len(), 1);
        assert_eq!(b2[0].opts.dimensions, Some(1024));

        // Final batch picks j4
        let b3 = hub.take_batch(0, 512, 16);
        assert_eq!(b3.len(), 1);
        assert_eq!(b3[0].items[0].len(), 400);
        assert!(hub.end_if_empty(0));
    }

    #[test]
    fn a_job_with_images_shares_no_batch() {
        let hub = EmbedHub::new(1);
        let picture = || PreparedImage {
            src_width: 32,
            src_height: 32,
            width: 32,
            height: 32,
            grid_h: 2,
            grid_w: 2,
            row_len: 1,
            merge: 2,
            pixels: vec![0; 4],
        };
        // 1 and 4 hold a picture (4 beside a text without one), 2, 3 and 5 are texts
        for tokens in 1..=5 {
            let (mut job, _) = mk_job(tokens, EmbedOpts::default());
            job.images = match tokens {
                1 => vec![vec![picture()]],
                4 => {
                    job.items.push(vec![1]);
                    vec![vec![], vec![picture()]]
                }
                _ => vec![vec![]],
            };
            hub.submit(0, job);
        }
        let batches = std::iter::from_fn(|| Some(hub.take_batch(0, 512, 16)).filter(|b| !b.is_empty()));
        let got: Vec<Vec<usize>> = batches.map(|b| b.iter().map(|j| j.items[0].len()).collect()).collect();
        assert_eq!(got, [vec![1], vec![2, 3, 5], vec![4]]);
    }

    #[test]
    fn an_object_becomes_an_instruction_and_its_parts() {
        let read = |s: &str, own| shown_input(&crate::json::parse_json(s).unwrap(), own);
        let want = |s: &str| crate::json::parse_json(s).unwrap();
        assert_eq!(
            read(r#"{"text":"a cat","image":["data:1",{"url":"data:2"}]}"#, Some("Represent")).unwrap(),
            want(r#"{"messages":[{"role":"system","content":"Represent."},{"role":"user","content":[
                {"type":"image_url","image_url":{"url":"data:1"}},{"type":"image_url","image_url":{"url":"data:2"}},{"type":"text","text":"a cat"}]}]}"#)
        );
        assert_eq!(
            read(r#"{"video":"data:1","instruction":"Find it"}"#, Some("Represent")).unwrap(),
            want(r#"{"messages":[{"role":"system","content":"Find it."},{"role":"user","content":[{"type":"video_url","video_url":{"url":"data:1"}}]}]}"#)
        );
        assert_eq!(read(r#"{"text":"x"}"#, None).unwrap(), want(r#"{"messages":[{"role":"user","content":[{"type":"text","text":"x"}]}]}"#));
        for bad in [r#"{}"#, r#"{"instruction":"x"}"#, r#"{"text":1}"#, r#"{"image":[3]}"#, r#"{"text":"x","images":"y"}"#, "7"] {
            assert!(read(bad, None).is_err(), "{bad}");
        }
    }

    #[test]
    fn parse_embed_input_accepts_strings_and_token_ids() {
        let mut tok = |s: &str| vec![s.len() as i32, 151643];
        assert_eq!(
            parse_embed_input(&JsonValue::Str("hi".into()), 151936, &mut tok).unwrap(),
            vec![vec![2, 151643]]
        );
        let arr = JsonValue::Array(vec![JsonValue::Str("a".into()), JsonValue::Str("".into())]);
        assert_eq!(
            parse_embed_input(&arr, 151936, &mut tok).unwrap(),
            vec![vec![1, 151643], vec![0, 151643]]
        );
        let ids = JsonValue::Array(vec![JsonValue::Int(10), JsonValue::Int(20)]);
        assert_eq!(
            parse_embed_input(&ids, 151936, &mut tok).unwrap(),
            vec![vec![10, 20]]
        );
        let batch_ids = JsonValue::Array(vec![
            JsonValue::Array(vec![JsonValue::Int(1)]),
            JsonValue::Array(vec![JsonValue::Int(2), JsonValue::Int(3)]),
        ]);
        assert_eq!(
            parse_embed_input(&batch_ids, 151936, &mut tok).unwrap(),
            vec![vec![1], vec![2, 3]]
        );
        assert!(parse_embed_input(&JsonValue::Array(vec![]), 151936, &mut tok).is_err());
        assert!(
            parse_embed_input(&JsonValue::Array(vec![JsonValue::Int(151936)]), 151936, &mut tok)
                .is_err()
        );
    }

    #[test]
    fn encode_response_emits_float_and_base64_ieee754() {
        let emb = vec![vec![0.5f32, -0.25f32]];
        let jf = encode_response("m", &emb, 3, EncodingFormat::Float);
        let pf = crate::json::parse_json(&jf).unwrap();
        assert_eq!(pf.get("object").and_then(JsonValue::as_str), Some("list"));
        assert_eq!(pf.get("model").and_then(JsonValue::as_str), Some("m"));
        assert_eq!(
            pf.get("usage").and_then(|u| u.get("prompt_tokens")).and_then(JsonValue::as_u64),
            Some(3)
        );

        let jb = encode_response("m", &emb, 3, EncodingFormat::Base64);
        let pb = crate::json::parse_json(&jb).unwrap();
        let b64 = pb.get("data").unwrap().as_array().unwrap()[0]
            .get("embedding")
            .unwrap()
            .as_str()
            .unwrap();
        let raw = crate::vision::media::base64_decode(b64).unwrap();
        assert_eq!(raw.len(), 8);
        assert_eq!(f32::from_le_bytes(raw[0..4].try_into().unwrap()), 0.5);
        assert_eq!(f32::from_le_bytes(raw[4..8].try_into().unwrap()), -0.25);
    }
}
