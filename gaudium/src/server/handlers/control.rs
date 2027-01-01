//! Handlers of everything that generates no text: model loads, engine controls, tokenizing and counting.

use super::super::*;

/// `POST /v1/streams/lookup`: the streamed chat replies still being written, newest first, in the
/// shape of the `/gaudium/requests` items (`requests.rs`). A body `{"ids": [...]}` keeps only the
/// replies with those ids; an empty body, or one without `ids`, lists them all.
///
/// This tells a client that reloaded (a Web UI page) which of its replies are still running. It
/// can not take over the stream: the reply goes only to the connection that asked for it. A
/// running reply is stopped with `POST /v1/chat/completions/control` and its id.
pub(in crate::server) fn handle_streams_lookup(state: &AppState, req: &HttpRequest, stream: &mut Conn) {
    let body = String::from_utf8_lossy(&req.body);
    let ids: Option<Vec<String>> = if body.trim().is_empty() {
        None
    } else {
        let Ok(val) = json::parse_json(&body) else {
            write_error(stream, 400, "invalid_request_error", "invalid JSON body");
            return;
        };
        match val.get("ids") {
            None | Some(JsonValue::Null) => None,
            Some(JsonValue::Array(arr)) => {
                let mut ids = Vec::with_capacity(arr.len());
                for v in arr {
                    let Some(id) = v.as_str() else {
                        write_error(
                            stream,
                            400,
                            "invalid_request_error",
                            "ids must be an array of reply id strings",
                        );
                        return;
                    };
                    ids.push(id.to_string());
                }
                Some(ids)
            }
            Some(_) => {
                write_error(
                    stream,
                    400,
                    "invalid_request_error",
                    "ids must be an array of reply id strings",
                );
                return;
            }
        }
    };
    write_json(
        stream,
        200,
        &state.recent.running_streams_json(ids.as_deref()),
    );
}

/// A `weights` request selects one startup-registered weight patch on an idle model.
/// Otherwise `POST /gaudium/patch` changes the live steering
/// control of a model's patch (`--steer`) without a reload, and answers with the patch as
/// `/props` shows it. The change reaches a running reply before its next decode step.
pub(in crate::server) fn handle_patch_control(state: &Arc<AppState>, req: &HttpRequest, stream: &mut Conn) {
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(val) = json::parse_json(&body_str) else {
        write_error(stream, 400, "invalid_request_error", "invalid JSON");
        return;
    };
    let idx = match val.get("model").map(|v| v.as_str().filter(|s| !s.is_empty())) {
        // a model that is named must be one this server has: a control is never set on another
        Some(Some(name)) => match state.model_named(name) {
            Some(i) => i,
            None => {
                write_error(stream, 404, "invalid_request_error", &format!("no model '{name}'"));
                return;
            }
        },
        Some(None) => {
            write_error(stream, 400, "invalid_request_error", "'model' must be the name of a served model");
            return;
        }
        None => state.find_model(None),
    };
    let m = &state.models[idx];
    if val.get("weights").is_some() {
        return weight_control::handle(state, idx, &val, stream);
    }
    match insight::steer_set(
        &val,
        state.insight_off(idx).as_deref(),
        &m.id,
        m.spec.family,
    ) {
        Ok(steer) => write_json(stream, 200, &format!("{{\"model\":{},\"steer\":{steer}}}", json::quote_json(&m.id))),
        Err(e) => write_error(stream, 400, "invalid_request_error", &e),
    }
}

pub(in crate::server) fn handle_engine_action(state: &Arc<AppState>, req: &HttpRequest, loopback: bool, stream: &mut Conn) {
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(val) = json::parse_json(&body_str) else {
        write_error(stream, 400, "invalid_request_error", "invalid JSON");
        return;
    };
    let action = val
        .get("action")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let model = val.get("model").and_then(|v| v.as_str());
    if matches!(action.as_str(), "register" | "heads" | "select_head" | "set_context" | "set_formats" | "undo" | "context_limits" | "load_options" | "management") {
        return registry::handle(state, req, loopback, stream, &action, &val);
    }
    // The model screen's catalog follows the rule of `load` and the other engine actions (the
    // route's key when one is set), not the stricter one of the registry's editing actions: the
    // screen reads it to switch models and features from any browser that may switch them, and
    // it changes nothing (#459).
    if action == "setup" {
        write_json(stream, 200, &setup::catalog(state));
        return;
    }
    // a name this server does not have never loads another model in its place
    if let Some(name) = model.filter(|m| !m.is_empty() && state.model_named(m).is_none()) {
        write_error(stream, 400, "invalid_request_error", &format!("no model '{name}'"));
        return;
    }
    let idx = state.find_model(model);
    if let Some(why) = state.refusal(idx).filter(|_| matches!(action.as_str(), "start" | "unpark" | "load")) {
        write_error(stream, 409, "invalid_request_error", why);
        return;
    }
    let selection = if let Some(value) = val.get("disabled_taps") {
        let Some(bits) = value.as_u64().filter(|&b| b <= 7 && action == "load"
            && model.and_then(|id| state.model_named(id)) == Some(idx)
            && b as u8 & !setup::available(state, idx) == 0) else {
            write_error(stream, 400, "invalid_request_error", "Invalid model or NIC selection");
            return;
        };
        Some(bits as u8)
    } else { None };
    let live_views = if let Some(value) = val.get("live_views") {
        let Some(bits) = value.as_u64().filter(|&b| b <= 7 && action == "load"
            && model.and_then(|id| state.model_named(id)) == Some(idx)
            && b as u8 & !setup::views_available(state, idx) == 0) else {
            write_error(stream, 400, "invalid_request_error", "Invalid model or live view selection");
            return;
        };
        Some(bits as u8)
    } else { None };

    let result: Result<String, String> = match action.as_str() {
        "start" | "unpark" | "load" => {
            {
                let mut s = state.slot.lock().unwrap();
                if selection.is_some() || live_views.is_some() {
                    if s.active_requests != 0 || s.switching_for.is_some()
                        || matches!(s.lifecycle, Lifecycle::Loading(_) | Lifecycle::Stopping) {
                        drop(s);
                        write_error(stream, 409, "invalid_request_error", "Engine busy. Wait for the current request or switch to finish.");
                        return;
                    }
                    if let Some(bits) = selection {
                        s.disabled_taps.insert(idx, bits);
                    }
                    if let Some(bits) = live_views {
                        s.live_views.insert(idx, bits);
                    }
                }
                if s.active_requests == 0 {
                    // a loaded model stays the resident one until the switch releases it: the
                    // hello names the model the card holds, the engine event the switch's target
                    if s.engine.is_none() {
                        s.resident_idx = Some(idx);
                    } else if s.resident_idx != Some(idx) {
                        s.switching_for = Some(idx);
                    }
                    s.admin_parked = false;
                }
                let client = load_origin::client_tag(val.get("client").and_then(|v| v.as_str()));
                let by = if client.is_some() { load_origin::By::Screen } else { load_origin::By::Program };
                s.loads.ask(idx, by, client);
            }
            state.publish_engine_event();
            // (the button of the page, not an unpark: only that says which model a person wants)
            let pick = (action == "load").then(|| first_load::Pick::asked(&state.models[idx].id, &val, first_load::by_person(&req.headers, &val)).ok()).flatten();
            let st_clone = Arc::clone(state);
            thread::spawn(move || {
                let loaded = st_clone.switch_to(idx);
                if let Some(pick) = pick.filter(|_| loaded.is_ok()) {
                    first_load::remember(&pick);
                }
                st_clone.slot.lock().unwrap().loads.answered(idx, &loaded);
                st_clone.publish_engine_event();
            });
            Ok(format!("loading {}", state.models[idx].id))
        }
        "park" | "stop" => state
            .park(true, "parked by admin")
            .map(|()| "parked".to_string()),
        "release" => state
            .park(false, "released by admin")
            .map(|()| "released".to_string()),
        "hold" => {
            state.slot.lock().unwrap().hold = true;
            state.publish_engine_event();
            Ok("hold enabled".to_string())
        }
        "unhold" => {
            state.slot.lock().unwrap().hold = false;
            state.publish_engine_event();
            Ok("hold disabled".to_string())
        }
        _ => Err(format!(
            "unknown action '{action}' (expected start, unpark, load, park, release, hold, unhold)"
        )),
    };

    match result {
        Ok(msg) => write_json(
            stream,
            200,
            &format!(
                "{{\"success\":true,\"ok\":true,\"message\":{},\"status\":{}}}",
                jq(&msg),
                state.engine_status_json(false)
            ),
        ),
        Err(msg) => write_error(stream, 409, "invalid_request_error", &msg),
    }
}

pub(in crate::server) fn handle_model_load(state: &AppState, req: &HttpRequest, stream: &mut Conn, load: bool) {
    let body_str = String::from_utf8_lossy(&req.body);
    let val = json::parse_json(&body_str).unwrap_or(JsonValue::Null);
    let model = val.get("model").and_then(|v| v.as_str());
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if let (Some(images), Some(id)) = (&state.images, model) {
        if load && images.contains(id) {
            state.slot.lock().unwrap().loads.withdraw_start();
            return images.preload(Some(state), id, stream);
        }
        if load && state.model_named(id).is_none() {
            return write_error(stream, 400, "invalid_request_error", "unknown model");
        }
    }
    let idx = state.find_model(model);
    if load {
        // (a refused model takes the card from nobody)
        if state.refusal(idx).is_none() {
            state.slot.lock().unwrap().loads.picked(idx);
        }
        match state.switch_to(idx) {
            Ok(()) => write_json(stream, 200, "{\"success\":true}"),
            Err(e) => write_error(stream, 503, "server_error", &e),
        }
    } else {
        match state.park(false, "unloaded via /models/unload") {
            Ok(()) => write_json(stream, 200, "{\"success\":true}"),
            Err(e) => write_error(stream, 409, "invalid_request_error", &e),
        }
    }
}

pub(in crate::server) fn handle_tokenize(state: &AppState, req: &HttpRequest, stream: &mut Conn) {
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(val) = json::parse_json(&body_str) else {
        write_error(stream, 400, "invalid_request_error", "invalid JSON");
        return;
    };
    let Some(content) = val.get("content").and_then(|v| v.as_str()) else {
        write_error(
            stream,
            400,
            "invalid_request_error",
            "'content' must be a string",
        );
        return;
    };
    let idx = state.find_model(val.get("model").and_then(|v| v.as_str()));
    let parse_special = val
        .get("parse_special")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let ids = state.models[idx].tokenizer.encode(content, parse_special);
    let list = ids
        .iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(",");
    write_json(stream, 200, &format!("{{\"tokens\":[{list}]}}"));
}

/// `GET /gaudium/insight/passage?from=<position>&to=<position>[&job=<n>]`: the text of a run of
/// positions of the context of request `job` (the `job` of the caller's `gaudium_insight`
/// member; without one, the newest request that asked for the NIC-core readouts). Each request
/// keeps its own context (`insight::Contexts`), so two requests served at once each answer for
/// themselves; a context no longer kept answers 409, never another request's text.
pub(in crate::server) fn handle_insight_passage(state: &AppState, req: &HttpRequest, stream: &mut Conn) {
    if !insight::offered() {
        write_error(stream, 404, "not_found_error", "no feature on the NIC cores is on");
        return;
    }
    let num = |k: &str| req.query.get(k).and_then(|v| v.parse::<u64>().ok());
    let (Some(from), Some(to)) = (num("from"), num("to")) else {
        write_error(stream, 400, "invalid_request_error", "'from' and 'to' must be positions");
        return;
    };
    let job = req.query.get("job").map(|j| j.parse::<u64>().ok());
    let ctx = match job {
        Some(None) => {
            write_error(stream, 400, "invalid_request_error", "'job' must be a number");
            return;
        }
        Some(Some(j)) => state.insight_ctx.lock().unwrap().get(Some(j)).cloned(),
        None => state.insight_ctx.lock().unwrap().get(None).cloned(),
    };
    let Some(ctx) = ctx else {
        write_error(
            stream,
            409,
            "invalid_request_error",
            "this context is no longer held: newer requests have asked for readouts since",
        );
        return;
    };
    let Some((a, b)) = insight::passage_range(&ctx, from, to, 4096) else {
        write_error(stream, 404, "not_found_error", "no such positions in the last context");
        return;
    };
    let text = state.models[ctx.model].tokenizer.decode(&ctx.ids[a..b], false);
    write_json(
        stream,
        200,
        &format!("{{\"job\":{},\"from\":{a},\"to\":{b},\"positions\":{},\"text\":{}}}", ctx.job, ctx.ids.len(), jq(&text)),
    );
}

pub(in crate::server) fn handle_detokenize(state: &AppState, req: &HttpRequest, stream: &mut Conn) {
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(val) = json::parse_json(&body_str) else {
        write_error(stream, 400, "invalid_request_error", "invalid JSON");
        return;
    };
    let Some(arr) = val.get("tokens").and_then(|v| v.as_array()) else {
        write_error(
            stream,
            400,
            "invalid_request_error",
            "'tokens' must be an array",
        );
        return;
    };
    let Some(raw) = arr.iter().map(JsonValue::as_u64).collect::<Option<Vec<u64>>>() else {
        write_error(
            stream,
            400,
            "invalid_request_error",
            "'tokens' must hold non-negative integer token ids",
        );
        return;
    };
    let idx = state.find_model(val.get("model").and_then(|v| v.as_str()));
    let m = &state.models[idx];
    // every id a row of the embedding and a token the tokenizer names (`prompt_token_ok`)
    let ids = match completion::vocab_ids(&raw, m.spec.vocab, m.tokenizer.vocab_size() as u64, "token") {
        Ok(ids) => ids,
        Err(e) => {
            write_error(stream, 400, "invalid_request_error", &e);
            return;
        }
    };
    let text = m.tokenizer.decode(&ids, false);
    write_json(stream, 200, &format!("{{\"content\":{}}}", jq(&text)));
}

pub(in crate::server) fn handle_count_tokens(state: &AppState, req: &HttpRequest, stream: &mut Conn) {
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(mut val) = json::parse_json(&body_str) else {
        write_error(stream, 400, "invalid_request_error", "invalid JSON");
        return;
    };
    if let Err(e) = expand_documents(state, req, &mut val, DocShape::Chat) {
        write_error(stream, 400, "invalid_request_error", &e);
        return;
    }
    let idx = state.find_model(val.get("model").and_then(|v| v.as_str()));
    let m = &state.models[idx];
    let prompt = match prepare_prompt(state.offers_a2ui(idx), m, &val) {
        Ok(p) => p,
        Err(e) => {
            write_error(stream, 400, "invalid_request_error", &e);
            return;
        }
    };
    // image and video sizes come from the files' headers: no pixels are decoded for a count
    let pass = DecodePass::Routed(&state.media, NEVER_GONE);
    let (ids, media, clips) = match tokenize_prompt_with_media(m, &prompt, false, Some(pass)) {
        Ok(x) => x,
        Err(e) => {
            write_error(stream, 400, "invalid_request_error", &e);
            return;
        }
    };
    let n_prompt = ids.len() as u64;
    let req_max = val.get("max_tokens").and_then(|v| v.as_u64());
    let (fits, max_tokens) = match SequenceBudget::admit(n_prompt, req_max, m.max_ctx) {
        Ok(b) => (true, b.max_new()),
        Err(_) => (false, 0),
    };
    let c = media.map(|md| md.counts()).unwrap_or_default();
    // `return_tokens`: the prompt's token ids too (the ids a chat request with this body runs)
    let tokens = if val.get("return_tokens").and_then(|v| v.as_bool()) == Some(true) {
        format!(",\"tokens\":{}", ids_json(&ids))
    } else {
        String::new()
    };
    write_json(
        stream,
        200,
        &format!(
            "{{\"n_prompt_tokens\":{n_prompt},\"n_ctx\":{},\"max_tokens\":{max_tokens},\"fits\":{fits},\
             \"images\":{},\"videos\":{},\"image_tokens\":{},\"audio_clips\":{},\"audio_tokens\":{}{tokens}}}",
            m.max_ctx,
            c.images,
            c.videos,
            c.tokens,
            clips.heard().count(),
            clips.heard().map(|c| c.tokens).sum::<usize>()
        ),
    );
}


pub(in crate::server) fn handle_chat_control(state: &AppState, req: &HttpRequest, stream: &mut Conn) {
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(val) = json::parse_json(&body_str) else {
        write_error(stream, 400, "invalid_request_error", "invalid JSON");
        return;
    };
    let id = val.get("id").and_then(|v| v.as_str()).unwrap_or("");
    let entry = state.cancels.lock().unwrap().get(id).cloned();
    if let Some(entry) = entry {
        entry.cancel();
        // a request that waits for the card leaves the queue now
        state.turns.wake();
        write_json(stream, 200, "{\"ok\":true}");
    } else {
        write_json(stream, 200, "{\"ok\":false}");
    }
}
