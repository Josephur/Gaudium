//! HTTP endpoint handlers (SSE streams, models, control, tokenize, chat, messages, responses, completions, static UI).

use super::*;


mod control;
mod inference;

pub(super) use control::{
    handle_chat_control, handle_count_tokens, handle_detokenize, handle_engine_action,
    handle_insight_passage, handle_model_load, handle_patch_control, handle_streams_lookup,
    handle_tokenize,
};
pub(super) use inference::{
    handle_apply_template, handle_chat_completions, handle_completions, handle_messages,
    handle_messages_count, handle_responses, handle_responses_count, handle_stored_response,
};
#[allow(unused_imports)]
pub(super) use inference::InFlight;

/// The live stream's keep-alive after 10 s of silence (section 9 of `docs/server.md`).
pub(super) const EVENTS_PING: &[u8] = b"event: ping\ndata: {}\n\n";

pub(super) fn handle_events_sse(state: &AppState, stream: &mut Conn) {
    if write_sse_headers(stream).is_err() {
        return;
    }
    let mut seq = state.hub.last_seq();
    let init = [state.hello_json(), state.engine_status_json(true)];
    for msg in &init {
        if write_sse_chunk(stream, format!("data: {msg}\n\n").as_bytes()).is_err() {
            return;
        }
    }
    let last_live = state.slot.lock().unwrap().last_live_json.clone();
    if let Some(live) = last_live {
        if write_sse_chunk(stream, format!("data: {live}\n\n").as_bytes()).is_err() {
            return;
        }
    }
    let mut quiet_since = Instant::now();
    loop {
        // while a source fills the launch waterfall, its new frames go out within a second
        state.publish_waterfall();
        let wait = if crate::synapse::waterfall::active() { Duration::from_secs(1) } else { Duration::from_secs(10) };
        let (evs, closed) = state.hub.since(seq, wait);
        if closed {
            break;
        }
        if evs.is_empty() {
            if quiet_since.elapsed() >= Duration::from_secs(10) {
                // a named event: `onmessage` readers never see it, but a client can listen for it
                // and reopen a stream that has gone quiet without an error (a dead connection)
                if write_sse_chunk(stream, EVENTS_PING).is_err() {
                    break;
                }
                quiet_since = Instant::now();
            }
            continue;
        }
        quiet_since = Instant::now();
        for (s, payload) in evs {
            seq = s;
            if write_sse_chunk(stream, format!("data: {payload}\n\n").as_bytes()).is_err() {
                return;
            }
        }
    }
    write_sse_end(stream);
}

/// `created` of every model entry: the engine has no creation date of its own for a model.
pub(super) const MODEL_CREATED: u64 = 0;
/// [`MODEL_CREATED`] in RFC 3339 (`created_at` of the Messages shape).
pub(super) const MODEL_CREATED_AT: &str = "1970-01-01T00:00:00Z";

/// The API shape of a request's errors outside the chat endpoints: the Messages shape when the
/// request carries an `anthropic-version` header, the OpenAI shape otherwise.
pub(super) fn api_of(req: &HttpRequest) -> Api {
    if req.headers.contains_key("anthropic-version") {
        Api::Messages {
            show_thinking: true,
        }
    } else {
        Api::Chat
    }
}

/// One page of the model list, as the query of `GET /v1/models` asks for it (positions in
/// `AppState::models`; `gaudium/decisions/src/model_list.rs` decides which positions are on the page).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ModelsPage {
    /// The position after the `after_id` model (0: no `after_id`).
    pub(super) lo: u64,
    /// The position of the `before_id` model (the list length: no `before_id`).
    pub(super) hi: u64,
    /// The most entries the page holds (`limit`; no `limit`: the whole list).
    pub(super) limit: u64,
    /// The page ends at the `before_id` cursor (a `before_id` without an `after_id`).
    pub(super) back: bool,
}

impl ModelsPage {
    /// The whole list.
    pub(super) fn all(n: usize) -> Self {
        Self {
            lo: 0,
            hi: n as u64,
            limit: u64::MAX,
            back: false,
        }
    }
}

fn listed_ids(state: &AppState) -> Vec<&str> {
    let ids = state.models.iter().map(|m| m.id.as_str());
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let ids = ids.chain(state.images.iter().flat_map(|i| i.ids()));
    ids.collect()
}

/// The page the query of a `GET /v1/models` request asks for: `limit` (at least 1; none: the
/// whole list), `after_id` and `before_id` (ids of served models). `Err`: the reason the query
/// is refused.
pub(super) fn models_page_of(state: &AppState, req: &HttpRequest) -> Result<ModelsPage, String> {
    let ids = listed_ids(state);
    let mut page = ModelsPage::all(ids.len());
    if let Some(v) = req.query.get("limit") {
        page.limit = match v.trim().parse::<u64>() {
            Ok(n) if n >= 1 => n,
            _ => return Err(format!("limit must be a whole number of at least 1, not {v:?}")),
        };
    }
    let cursor = |key: &str| -> Result<Option<u64>, String> {
        match req.query.get(key) {
            None => Ok(None),
            Some(id) => match ids.iter().position(|&listed| listed == id)
                .or_else(|| ids.iter().position(|listed| listed.eq_ignore_ascii_case(id))) {
                Some(i) => Ok(Some(i as u64)),
                None => Err(format!("{key} {id:?} is not the id of a served model")),
            },
        }
    };
    let after = cursor("after_id")?;
    let before = cursor("before_id")?;
    if let Some(a) = after {
        page.lo = a + 1;
    }
    if let Some(b) = before {
        page.hi = b;
    }
    page.back = before.is_some() && after.is_none();
    Ok(page)
}

/// A page of the served models as `GET /v1/models` lists them: the OpenAI list (`object`,
/// `data`) and the Messages list (`data`, `has_more`, `first_id`, `last_id`) in one object.
pub(super) fn models_page_json(state: &AppState, page: &ModelsPage) -> String {
    let ids = listed_ids(state);
    let n = ids.len() as u64;
    let on_page: Vec<usize> = (0..ids.len())
        .filter(|&i| {
            crate::decisions::ml_on_page(i as u64, n, page.lo, page.hi, page.limit, page.back)
        })
        .collect();
    let more = crate::decisions::ml_more(n, page.lo, page.hi, page.limit);
    let id_of = |i: Option<&usize>| i.map_or("null".to_string(), |&i| jq(ids[i]));
    let entries: Vec<String> = on_page.iter().map(|&i| {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if i >= state.models.len() {
            return state.images.as_ref().unwrap().entry(ids[i]).unwrap();
        }
        state.model_entry_json(i)
    }).collect();
    format!(
        "{{\"object\":\"list\",\"data\":[{}],\"has_more\":{more},\"first_id\":{},\"last_id\":{}}}",
        entries.join(","),
        id_of(on_page.first()),
        id_of(on_page.last()),
    )
}

/// The served models as `GET /v1/models` lists them without a query (the whole list).
pub(super) fn models_list_json(state: &AppState) -> String {
    models_page_json(state, &ModelsPage::all(listed_ids(state).len()))
}

/// `GET /models/sse`: the model list of `GET /v1/models` as server-sent events, for a model
/// picker. The first event is the list as it stands; a new one follows whenever a model's state
/// changes (loading, loaded, unloaded, failed; a switch of the resident model). A comment line
/// goes out whenever 10 s pass without a write, so the connection stays open and a client that
/// went away is noticed, however busy the server is. The stream ends when the server stops or the
/// client goes away.
pub(super) fn handle_models_sse(state: &AppState, stream: &mut Conn) {
    models_sse(state, stream, SSE_HEARTBEAT);
}

/// How long an event stream goes without a write before a comment line keeps it open.
pub(super) const SSE_HEARTBEAT: Duration = Duration::from_secs(10);

/// How often a streamed reply that waits in the card queue gets a new estimate.
pub(super) const CARD_WAIT_NOTICE: Duration = Duration::from_secs(5);

/// [`SSE_HEARTBEAT`] in milliseconds, the start value of `AppState::stream_heartbeat_ms`.
pub(super) const SSE_HEARTBEAT_MS: u64 = SSE_HEARTBEAT.as_secs() * 1000;

/// `handle_models_sse` with the heartbeat interval as a parameter, so a test can run it short.
pub(super) fn models_sse(state: &AppState, stream: &mut Conn, heartbeat: Duration) {
    if write_sse_headers(stream).is_err() {
        return;
    }
    // Every state change publishes `hello` and `engine` events on the hub
    // (`publish_engine_event`): any event is a cue to read the list again, and a list equal to
    // the one last sent is not sent twice.
    let mut seq = state.hub.last_seq();
    let mut sent = models_list_json(state);
    if write_sse_chunk(stream, format!("data: {sent}\n\n").as_bytes()).is_err() {
        return;
    }
    // Most hub events change no model's state (a reply's live telemetry comes every 400 ms), and
    // they wake this loop without a write. So the heartbeat counts from the last write, not from
    // the last wake, or a stream that a long reply keeps waking would never get one.
    let mut last_write = Instant::now();
    loop {
        let wait = heartbeat.saturating_sub(last_write.elapsed());
        let (evs, closed) = state.hub.since(seq, wait);
        if let Some(&(last, _)) = evs.last() {
            seq = last;
            let now = models_list_json(state);
            if now != sent {
                if write_sse_chunk(stream, format!("data: {now}\n\n").as_bytes()).is_err() {
                    return;
                }
                sent = now;
                last_write = Instant::now();
            }
        }
        // a change published just before the server stopped is still sent (above)
        if closed {
            break;
        }
        if last_write.elapsed() >= heartbeat {
            if write_sse_chunk(stream, b":\n\n").is_err() {
                return;
            }
            last_write = Instant::now();
        }
    }
    write_sse_end(stream);
}

// ============================================================================
// Static Gaudium UI File Server
// ============================================================================

pub(super) fn resolve_static_rel(url_path: &str) -> &str {
    match url_path {
        "/" | "" | "/ui" | "/ui/" => "index.html",
        "/sw.js" | "/ui/sw-reset.js" => "sw-reset.js",
        other => other
            .strip_prefix("/ui/")
            .unwrap_or_else(|| other.trim_start_matches('/')),
    }
}

pub(super) fn handle_static_ui(state: &AppState, url_path: &str, stream: &mut Conn, send_body: bool) {
    serve_asset(&state.cfg, Some(&state.ui_page), url_path, stream, send_body)
}

pub(super) fn serve_asset(
    cfg: &ServerConfig,
    page: Option<&ui_page::Page>,
    url_path: &str,
    stream: &mut Conn,
    send_body: bool,
) {
    let Some(ui_root) = cfg.ui_dir.as_deref() else {
        write_error(
            stream,
            404,
            "not_found_error",
            "Web UI disabled (pass --ui-dir <path>)",
        );
        return;
    };

    let rel = resolve_static_rel(url_path);
    let Some(safe_path) = safe_join(ui_root, rel) else {
        write_error(stream, 400, "invalid_request_error", "invalid static path");
        return;
    };

    let target = if safe_path.is_dir() {
        safe_path.join("index.html")
    } else {
        safe_path
    };
    match fs::read(&target) {
        Ok(mut bytes) => {
            if let Some(page) = page.filter(|_| target == ui_root.join("index.html")) {
                bytes = page.stamped(ui_root, bytes);
            }
            let mime = mime_type_for(&target);
            write_response_with_body(stream, 200, "OK", mime, &bytes, send_body);
        }
        Err(_) => write_error(
            stream,
            404,
            "not_found_error",
            &format!("asset not found: {url_path}"),
        ),
    }
}

pub(super) fn safe_join(root: &Path, rel: &str) -> Option<PathBuf> {
    if rel.contains('\0') {
        return None;
    }
    let mut out = root.to_path_buf();
    for comp in Path::new(rel).components() {
        match comp {
            Component::Normal(seg) => out.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    Some(out)
}

pub(super) fn mime_type_for(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "json" | "webmanifest" => "application/json; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "webp" => "image/webp",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "ttf" => "font/ttf",
        "txt" | "md" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}
