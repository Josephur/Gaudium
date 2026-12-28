//! HTTP endpoints for `/v1/messages/batches` and `/v1/batches` plus startup summary.

use super::record::{for_each_result, messages_result, Batch, Shape};
use super::*;

// ---------------------------------------------------------------------------------------------
// HTTP

pub(super) const OFF: &str = "batches are off on this server: start it with --batch-dir <dir>";

pub(super) fn error(shape: Shape, stream: &mut Conn, status: u16, msg: &str) {
    match shape {
        Shape::Messages => write_json(stream, status, &anthropic::error_json(status, msg)),
        Shape::OpenAi => {
            let t = match status {
                401 => "authentication_error",
                404 => "not_found_error",
                s if s >= 500 => "server_error",
                _ => "invalid_request_error",
            };
            write_error(stream, status, t, msg)
        }
    }
}

/// The scheme and host the batch's links point at.
pub(super) fn base_of(state: &AppState, req: &HttpRequest) -> String {
    match req.headers.get("host") {
        Some(h) if !h.is_empty() && !h.contains(['/', ' ', '"']) => {
            format!("{}://{h}", if state.tls.is_some() { "https" } else { "http" })
        }
        _ => String::new(),
    }
}

/// Serves `/v1/messages/batches...` and `/v1/batches...`.
pub(in crate::server) fn handle(state: &Arc<AppState>, req: &HttpRequest, stream: &mut Conn) {
    let (shape, rest) = match req.path.strip_prefix("/v1/messages/batches") {
        Some(r) => (Shape::Messages, r),
        None => (Shape::OpenAi, req.path.strip_prefix("/v1/batches").unwrap_or("")),
    };
    let Some(store) = state.batches.as_deref() else {
        return error(shape, stream, 400, OFF);
    };
    let Some(owner) = owner_of(state, req) else {
        return error(shape, stream, 401, "invalid or missing API key");
    };
    let parts: Vec<&str> = rest.trim_start_matches('/').split('/').filter(|p| !p.is_empty()).collect();
    let base = base_of(state, req);
    match (req.method.as_str(), parts.as_slice()) {
        ("POST", []) => {
            let made = match shape {
                Shape::Messages => create_messages(store, &owner, req),
                Shape::OpenAi => create_openai(state, store, &owner, req),
            };
            match made {
                Ok(json) => write_json(stream, 200, &json),
                Err((status, msg)) => error(shape, stream, status, &msg),
            }
        }
        ("GET", []) => list(store, &owner, shape, req, &base, stream),
        ("GET", [id]) => {
            let mut g = store.lock();
            match BatchStore::find(&mut g, &owner, id, shape) {
                Some(b) => {
                    let json = b.json(&base);
                    drop(g);
                    write_json(stream, 200, &json)
                }
                None => {
                    drop(g);
                    error(shape, stream, 404, &format!("no batch {id:?}"))
                }
            }
        }
        ("GET", [id, "results"]) if shape == Shape::Messages => results(store, &owner, id, stream),
        ("POST", [id, "cancel"]) => match store.cancel(&owner, id, shape) {
            Some(json) => {
                let json = if base.is_empty() { json } else {
                    let mut g = store.lock();
                    BatchStore::find(&mut g, &owner, id, shape).map_or(json, |b| b.json(&base))
                };
                write_json(stream, 200, &json)
            }
            None => error(shape, stream, 404, &format!("no batch {id:?}")),
        },
        ("DELETE", [id]) if shape == Shape::Messages => match store.delete(&owner, id, shape) {
            Ok(()) => write_json(stream, 200, &format!("{{\"id\":{},\"type\":\"message_batch_deleted\"}}", jq(id))),
            Err(true) => error(shape, stream, 400, &format!("batch {id:?} has not ended: cancel it first, or wait for it to end")),
            Err(false) => error(shape, stream, 404, &format!("no batch {id:?}")),
        },
        _ => error(shape, stream, 404, &format!("unknown endpoint {} {}", req.method, req.path)),
    }
}

pub(super) fn body_json(req: &HttpRequest) -> Result<JsonValue, (u16, String)> {
    let text = std::str::from_utf8(&req.body).map_err(|_| (400, "the body is not UTF-8".to_string()))?;
    parse_json(text).map_err(|e| (400, format!("the body is not JSON: {e:?}")))
}

pub(super) fn check_custom_id(cid: &str, seen: &mut HashSet<String>, at: &str) -> Result<(), (u16, String)> {
    if cid.is_empty() || cid.len() > MAX_CUSTOM_ID || !cid.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
        return Err((400, format!("{at}: custom_id must be 1 to {MAX_CUSTOM_ID} letters, digits, '_' or '-'")));
    }
    if !seen.insert(cid.to_string()) {
        return Err((400, format!("{at}: custom_id {cid:?} is used twice")));
    }
    Ok(())
}

pub(super) fn check_body(body: &JsonValue, at: &str) -> Result<(), (u16, String)> {
    if !matches!(body, JsonValue::Object(_)) {
        return Err((400, format!("{at} must be an object")));
    }
    if body.get("stream") == Some(&JsonValue::Bool(true)) {
        return Err((400, format!("{at}: a batch request is not streamed (stream: true)")));
    }
    Ok(())
}

pub(super) fn create_messages(store: &BatchStore, owner: &Owner, req: &HttpRequest) -> Result<String, (u16, String)> {
    let v = body_json(req)?;
    let Some(list) = v.get("requests").and_then(JsonValue::as_array) else {
        return Err((400, "requests: must be an array of {custom_id, params}".into()));
    };
    let mut seen = HashSet::new();
    let mut items = Vec::with_capacity(list.len());
    for (k, r) in list.iter().enumerate() {
        let at = format!("requests[{k}]");
        let cid = r.get("custom_id").and_then(JsonValue::as_str).unwrap_or("");
        check_custom_id(cid, &mut seen, &at)?;
        let params = r.get("params").cloned().unwrap_or(JsonValue::Null);
        check_body(&params, &format!("{at}.params"))?;
        items.push((cid.to_string(), MESSAGES.to_string(), params));
    }
    store.create(Shape::Messages, owner, MESSAGES, None, None, items)
}

pub(super) fn create_openai(state: &AppState, store: &BatchStore, owner: &Owner, req: &HttpRequest) -> Result<String, (u16, String)> {
    let v = body_json(req)?;
    let Some(files) = state.files.as_deref() else {
        return Err((400, "a batch reads its requests from the Files API, which is off: start the server with --files-dir <dir>".into()));
    };
    let endpoint = v.get("endpoint").and_then(JsonValue::as_str).unwrap_or("");
    if !ENDPOINTS.contains(&endpoint) {
        return Err((400, format!("endpoint: must be one of {}", ENDPOINTS.join(", "))));
    }
    match v.get("completion_window").and_then(JsonValue::as_str) {
        Some("24h") => {}
        _ => return Err((400, "completion_window: must be \"24h\"".into())),
    }
    let metadata = match v.get("metadata") {
        None | Some(JsonValue::Null) => None,
        Some(m @ JsonValue::Object(o)) if o.len() <= 16 && o.iter().all(|(k, x)| k.len() <= 64 && x.as_str().is_some_and(|s| s.len() <= 512)) => Some(m.clone()),
        Some(_) => return Err((400, "metadata: at most 16 string values (keys up to 64, values up to 512 characters)".into())),
    };
    let Some(fid) = v.get("input_file_id").and_then(JsonValue::as_str) else {
        return Err((400, "input_file_id: must name an uploaded file".into()));
    };
    let content = match files.read_limited(owner, fid, store.opts.max_input_bytes) {
        Ok(Ok((_, bytes))) => bytes,
        Ok(Err(size)) => {
            return Err((413, format!("input file {fid} holds {size} bytes; a batch takes at most {} (--batch-max-mb)", store.opts.max_input_bytes)))
        }
        Err(e) => return Err((e.status(), e.message())),
    };
    let text = std::str::from_utf8(&content).map_err(|_| (400, format!("input file {fid} is not UTF-8")))?;
    let mut seen = HashSet::new();
    let mut items = Vec::new();
    for (k, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let at = format!("input file line {}", k + 1);
        let r = parse_json(line).map_err(|e| (400, format!("{at}: not JSON: {e:?}")))?;
        let cid = r.get("custom_id").and_then(JsonValue::as_str).unwrap_or("");
        check_custom_id(cid, &mut seen, &at)?;
        if r.get("method").and_then(JsonValue::as_str) != Some("POST") {
            return Err((400, format!("{at}: method must be \"POST\"")));
        }
        if r.get("url").and_then(JsonValue::as_str) != Some(endpoint) {
            return Err((400, format!("{at}: url must be the batch's endpoint {endpoint}")));
        }
        let body = r.get("body").cloned().unwrap_or(JsonValue::Null);
        check_body(&body, &format!("{at}: body"))?;
        items.push((cid.to_string(), endpoint.to_string(), body));
    }
    store.create(Shape::OpenAi, owner, endpoint, Some(fid.to_string()), metadata, items)
}

pub(super) fn list(store: &BatchStore, owner: &Owner, shape: Shape, req: &HttpRequest, base: &str, stream: &mut Conn) {
    let q = |k: &str| req.query.get(k).map(String::as_str);
    let (max, default) = match shape {
        Shape::Messages => (1000, 20),
        Shape::OpenAi => (100, 20),
    };
    let limit = match q("limit").map(str::parse::<usize>) {
        None => default,
        Some(Ok(n)) if (1..=max).contains(&n) => n,
        _ => return error(shape, stream, 400, &format!("limit: must be 1 to {max}")),
    };
    let g = store.lock();
    // newest first
    let mine: Vec<&Batch> = g.batches.iter().rev().filter(|b| b.shape == shape && b.owner == owner.recorded()).collect();
    let pos = |id: &str| mine.iter().position(|b| b.id == id);
    let (from, to) = match (q("after_id").or(q("after")), q("before_id")) {
        (Some(a), _) => match pos(a) {
            Some(p) => (p + 1, (p + 1 + limit).min(mine.len())),
            None => return error(shape, stream, 400, &format!("no batch {a:?} to page after")),
        },
        (None, Some(b)) => match pos(b) {
            Some(p) => (p.saturating_sub(limit), p),
            None => return error(shape, stream, 400, &format!("no batch {b:?} to page before")),
        },
        (None, None) => (0, limit.min(mine.len())),
    };
    let page = &mine[from..to];
    let data: Vec<String> = page.iter().map(|b| b.json(base)).collect();
    let first = page.first().map_or("null".to_string(), |b| jq(&b.id));
    let last = page.last().map_or("null".to_string(), |b| jq(&b.id));
    let has_more = if q("before_id").is_some() && q("after_id").is_none() { from > 0 } else { to < mine.len() };
    drop(g);
    let json = match shape {
        Shape::Messages => format!("{{\"data\":[{}],\"has_more\":{has_more},\"first_id\":{first},\"last_id\":{last}}}", data.join(",")),
        Shape::OpenAi => format!(
            "{{\"object\":\"list\",\"data\":[{}],\"first_id\":{first},\"last_id\":{last},\"has_more\":{has_more}}}",
            data.join(",")
        ),
    };
    write_json(stream, 200, &json);
}

pub(super) fn results(store: &BatchStore, owner: &Owner, id: &str, stream: &mut Conn) {
    let (path, ids) = {
        let mut g = store.lock();
        match BatchStore::find(&mut g, owner, id, Shape::Messages) {
            None => {
                drop(g);
                return error(Shape::Messages, stream, 404, &format!("no batch {id:?}"));
            }
            Some(b) if b.life.phase() != Phase::Ended => {
                drop(g);
                return error(Shape::Messages, stream, 400, &format!("batch {id:?} has not ended: its results come once it has"));
            }
            Some(b) => (b.dir(&store.dir).join("results.jsonl"), b.custom_ids.clone()),
        }
    };
    let mut out = Vec::new();
    for_each_result(&path, |i, state, status, body| {
        let cid = ids.get(i).map_or("", String::as_str);
        out.extend_from_slice(messages_result(cid, state, status, body).as_bytes());
    });
    write_response(stream, 200, "OK", "application/x-jsonl", &out);
}

/// The counts of the store's batches by phase, for the start line.
pub(in crate::server) fn summary(store: &BatchStore) -> String {
    let g = store.lock();
    let open = g.batches.iter().filter(|b| b.life.phase() != Phase::Ended).count();
    let c = g.batches.iter().fold(Counts::default(), |mut a, b| {
        a.pending += b.life.counts().pending;
        a
    });
    format!(
        "{} batches ({open} open, {} requests waiting), {} of {} bytes",
        g.batches.len(),
        c.pending,
        g.used,
        store.opts.quota_bytes
    )
}

