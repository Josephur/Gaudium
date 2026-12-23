//! OpenAI-compatible embeddings endpoint (`POST /v1/embeddings`, `POST /embeddings`) and
//! cross-request dynamic batch coalescing queue (`EmbedHub`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

use crate::engine::embed::format_embeddings_json;
use crate::engine::EmbedOpts;
use crate::json::JsonValue;
use crate::model_spec::PoolingType;
use crate::verified::SessionMove;

use super::conn::{Conn, CLIENT_CHECK};
use super::readout::jq;
use super::{write_error, write_json, AppState, HttpRequest, TurnLimits};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EncodingFormat {
    Float,
    Base64,
}

/// Queued embedding work item from one HTTP request.
pub(super) struct EmbedJob {
    pub items: Vec<Vec<i32>>,
    pub opts: EmbedOpts,
    pub cancel: Arc<AtomicBool>,
    pub done: mpsc::Sender<Result<Vec<Vec<f32>>, String>>,
}

impl EmbedJob {
    fn total_tokens(&self) -> usize {
        self.items.iter().map(Vec::len).sum()
    }
}

fn opts_match(a: &EmbedOpts, b: &EmbedOpts) -> bool {
    a.pooling == b.pooling && a.dimensions == b.dimensions && a.normalize == b.normalize
}

#[derive(Default)]
struct ModelEmbeds {
    active: bool,
    queue: VecDeque<(Instant, EmbedJob)>,
}

/// Per-model embedding queues coordinating dynamic batching and card turns.
pub(super) struct EmbedHub {
    mu: Mutex<Vec<ModelEmbeds>>,
}

impl EmbedHub {
    pub fn new(models: usize) -> Self {
        Self {
            mu: Mutex::new((0..models).map(|_| ModelEmbeds::default()).collect()),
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

    /// Dequeues the oldest active job and coalesces compatible non-cancelled jobs up to
    /// `max_tokens` when the front job fits within the packed bucket limit.
    pub fn take_batch(&self, idx: usize, max_tokens: usize) -> Vec<EmbedJob> {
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
                let mut accum_tokens = head.total_tokens();
                batch.push(head);
                if accum_tokens <= max_tokens {
                    let mut i = 0;
                    while i < q.len() {
                        if q[i].1.cancel.load(Ordering::Relaxed) {
                            if let Some((_, c)) = q.remove(i) {
                                cancelled.push(c);
                            }
                            continue;
                        }
                        let cand_toks = q[i].1.total_tokens();
                        if opts_match(&q[i].1.opts, &batch[0].opts)
                            && accum_tokens.saturating_add(cand_toks) <= max_tokens
                        {
                            if let Some((_, next)) = q.remove(i) {
                                accum_tokens += cand_toks;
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
    loop {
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
        if let Err(e) = state.ensure_loaded_with(idx, false, &cancelled, &cancelled) {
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
        let mut jobs = state.embeds.take_batch(idx, batch_budget);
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
        for job in &mut jobs {
            counts.push(job.items.len());
            combined.append(&mut job.items);
        }

        let res = engine.embed_batch(&combined, &opts, single_cancel.as_deref());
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

    let Some(input_val) = val.get("input") else {
        write_error(stream, 400, "invalid_request_error", "'input' is required");
        return;
    };
    let vocab = (m.tokenizer.vocab_size() as u64).max(m.spec.vocab);
    let items = match parse_embed_input(input_val, vocab, |s| {
        m.text.encode_embedding_text(&m.tokenizer, s)
    }) {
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
        if let Err(e) = std::thread::Builder::new()
            .name(format!("gaudium-embed-{idx}"))
            .spawn(move || drive_embeddings(st, idx))
        {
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
            opts,
            cancel: Arc::new(AtomicBool::new(false)),
            done: tx,
        };
        (job, rx)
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
        let (j3, _r3) = mk_job(300, default_opts.clone());
        let (j4, _r4) = mk_job(400, default_opts);

        assert!(hub.submit(0, j1));
        assert!(!hub.submit(0, j2));
        assert!(!hub.submit(0, j3));
        assert!(!hub.submit(0, j4));

        // First batch picks j1 (200) and coalesces j3 (300) = 500 <= 512, skipping mrl j2 and huge j4
        let b1 = hub.take_batch(0, 512);
        assert_eq!(b1.len(), 2);
        assert_eq!(b1[0].total_tokens(), 200);
        assert_eq!(b1[1].total_tokens(), 300);
        assert!(!hub.end_if_empty(0));

        // Next batch starts with j2 (mrl_opts), preventing starvation
        let b2 = hub.take_batch(0, 512);
        assert_eq!(b2.len(), 1);
        assert_eq!(b2[0].opts.dimensions, Some(1024));

        // Final batch picks j4
        let b3 = hub.take_batch(0, 512);
        assert_eq!(b3.len(), 1);
        assert_eq!(b3[0].total_tokens(), 400);
        assert!(hub.end_if_empty(0));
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
