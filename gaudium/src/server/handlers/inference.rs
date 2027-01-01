//! Handlers of the generating routes: chat, Messages, Responses and their stored results.

use super::super::*;

pub(in crate::server) fn handle_chat_completions(state: &Arc<AppState>, req: &HttpRequest, stream: &mut Conn) {
    let fusion_admission = state.fusion_admission();
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(mut val) = json::parse_json(&body_str) else {
        write_error(stream, 400, "invalid_request_error", "invalid JSON body");
        return;
    };
    // fields this server does not apply: reported in the reply, or refused when ignoring them
    // would change the reply without a sign (`chat_fields`)
    let mut ignored = match chat_fields::check(&val) {
        Ok(ignored) => ignored,
        Err(r) => {
            write_param_error(stream, 400, "invalid_request_error", &r.field, &r.message);
            return;
        }
    };
    match expand_documents(state, req, &mut val, DocShape::Chat) {
        Ok(told) => ignored.extend(told),
        Err(e) => {
            write_error(stream, 400, "invalid_request_error", &e);
            return;
        }
    }
    run_chat(state, &val, stream, Api::Chat, ignored, fusion_admission, None);
}

/// `POST /v1/messages`: the request is translated into a chat request and runs on the chat path
/// (a request with `mcp_servers` over the server-side tool loop, `tool_loop.rs`).
pub(in crate::server) fn handle_messages(state: &Arc<AppState>, req: &HttpRequest, stream: &mut Conn) {
    let fusion_admission = state.fusion_admission();
    let api = Api::Messages {
        show_thinking: true,
    };
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(mut val) = json::parse_json(&body_str) else {
        api.error(stream, 400, "invalid_request_error", "invalid JSON body");
        return;
    };
    let ignored = match expand_documents(state, req, &mut val, DocShape::Messages) {
        Ok(i) => i,
        Err(e) => {
            api.error(stream, 400, "invalid_request_error", &e);
            return;
        }
    };
    match anthropic::translate(&val) {
        Ok(t) => {
            let caller = state.proxy.caller(req, check_auth(&state.cfg, req));
            // the documents' notes come first, then the translation's
            tool_loop::run_messages(state, caller, &val, t, ignored, stream, fusion_admission);
        }
        Err(e) => api.error(stream, 400, "invalid_request_error", &e),
    }
}

/// `POST /v1/messages/count_tokens`: the prompt size of a Messages request without running it.
pub(in crate::server) fn handle_messages_count(state: &AppState, req: &HttpRequest, stream: &mut Conn) {
    let api = Api::Messages {
        show_thinking: true,
    };
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(mut val) = json::parse_json(&body_str) else {
        api.error(stream, 400, "invalid_request_error", "invalid JSON body");
        return;
    };
    let caller = state.proxy.caller(req, check_auth(&state.cfg, req));
    let rendered = expand_documents(state, req, &mut val, DocShape::Messages)
        .and_then(|_| anthropic::translate(&val))
        .map_err(tool_loop::Refused::from)
        .and_then(|mut t| {
            // the MCP servers' tools are part of the prompt: they are listed for the count too
            let _tools = tool_loop::open_server_tools(state, caller, &val, &mut t)?;
            let idx = state.find_model(t.chat.get("model").and_then(|v| v.as_str()));
            let m = &state.models[idx];
            if m.is_embedding {
                return Err(tool_loop::Refused::from(format!(
                    "model '{}' is an embedding model; use /v1/embeddings",
                    m.id
                )));
            }
            let p = prepare_prompt(state.offers_a2ui(idx), m, &t.chat)?;
            Ok(tokenize_prompt_with_media(m, &p, false, Some(DecodePass::Routed(&state.media, NEVER_GONE)))
                .map(|(ids, _, _)| ids.len())?)
        });
    match rendered {
        Ok(n) => write_json(stream, 200, &format!("{{\"input_tokens\":{n}}}")),
        Err(e) => api.error(stream, e.status, e.kind, &e.message),
    }
}

/// `POST /v1/responses`: the request is translated into a chat request and runs on the chat
/// path; the response is kept in the response store unless it asks for `store: false`.
pub(in crate::server) fn handle_responses(state: &Arc<AppState>, req: &HttpRequest, stream: &mut Conn) {
    let fusion_admission = state.fusion_admission();
    let api = Api::Responses;
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(mut val) = json::parse_json(&body_str) else {
        api.error(stream, 400, "invalid_request_error", "invalid JSON body");
        return;
    };
    // `input_file` parts become their text, as in the other APIs; the response store keeps the text
    let told = match expand_documents(state, req, &mut val, DocShape::Responses) {
        Ok(told) => told,
        Err(e) => {
            api.error(stream, 400, "invalid_request_error", &e);
            return;
        }
    };
    let id = match responses::new_response_id() {
        Ok(id) => id,
        Err(e) => {
            write_json(stream, 500, &responses::error_json(&e, "server_error", None));
            return;
        }
    };
    let store_on = state.responses.limits().entries > 0;
    let mut t = match responses::translate(&val, &id, &|pid| state.responses.get(pid), store_on) {
        Ok(t) => t,
        Err(r) => {
            write_json(
                stream,
                r.status,
                &responses::error_json(&r.message, "invalid_request_error", r.param.as_deref()),
            );
            return;
        }
    };
    t.ignored.extend(told);
    if let Err(e) = state.responses.begin(&id, t.head) {
        write_json(stream, 503, &responses::error_json(&e, "server_error", None));
        return;
    }
    // released on every way out, a panic in the chat path included
    let _in_flight = InFlight {
        store: &state.responses,
        id: &id,
    };
    run_chat(state, &t.chat, stream, api, t.ignored, fusion_admission, None);
}

/// `POST /v1/responses/input_tokens`: the input tokens `POST /v1/responses` would run for the
/// same body, counted as that request is prepared (the same translation, `input_file` and
/// document expansion, model, prompt and tokenization, so instructions, tools, files, images and
/// `previous_response_id` count). Nothing is generated and no response is stored.
pub(in crate::server) fn handle_responses_count(state: &AppState, req: &HttpRequest, stream: &mut Conn) {
    let api = Api::Responses;
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(mut val) = json::parse_json(&body_str) else {
        api.error(stream, 400, "invalid_request_error", "invalid JSON body");
        return;
    };
    if let Err(e) = expand_documents(state, req, &mut val, DocShape::Responses) {
        api.error(stream, 400, "invalid_request_error", &e);
        return;
    }
    let store_on = state.responses.limits().entries > 0;
    // the id only names the translated request; it is never stored
    let t = match responses::translate(&val, "resp_count", &|pid| state.responses.get(pid), store_on) {
        Ok(t) => t,
        Err(r) => {
            write_json(
                stream,
                r.status,
                &responses::error_json(&r.message, "invalid_request_error", r.param.as_deref()),
            );
            return;
        }
    };
    let idx = state.find_model(t.chat.get("model").and_then(|v| v.as_str()));
    let m = &state.models[idx];
    if m.is_embedding {
        let msg = format!("model '{}' is an embedding model; use /v1/embeddings", m.id);
        api.error(stream, 400, "invalid_request_error", &msg);
        return;
    }
    // image and video sizes come from the files' headers: no pixels are decoded for a count
    let counted = prepare_prompt(state.offers_a2ui(idx), m, &t.chat).and_then(|p| {
        tokenize_prompt_with_media(m, &p, false, Some(DecodePass::Routed(&state.media, NEVER_GONE)))
            .map(|(ids, _, _)| ids.len())
    });
    match counted {
        Ok(n) => write_json(
            stream,
            200,
            &format!("{{\"object\":\"response.input_tokens\",\"input_tokens\":{n}}}"),
        ),
        Err(e) => api.error(stream, 400, "invalid_request_error", &e),
    }
}

/// A response's in-flight entry; dropping it ends the entry (`ResponseStore::end`), so its
/// bytes never stay counted after the request is gone.
pub(in crate::server) struct InFlight<'a> {
    pub(in crate::server) store: &'a response_store::ResponseStore,
    pub(in crate::server) id: &'a str,
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.store.end(self.id);
    }
}

/// `GET` / `DELETE /v1/responses/{id}`, `GET /v1/responses/{id}/input_items` and
/// `POST /v1/responses/{id}/cancel` (`rest`: the path after `/v1/responses/`).
pub(in crate::server) fn handle_stored_response(
    state: &AppState,
    method: &str,
    rest: &str,
    req: &HttpRequest,
    stream: &mut Conn,
) {
    let not_found = |stream: &mut Conn, id: &str| {
        write_json(
            stream,
            404,
            &responses::error_json(
                &format!("No response found with id '{id}'."),
                "invalid_request_error",
                None,
            ),
        );
    };
    let (id, tail) = rest.split_once('/').unwrap_or((rest, ""));
    match (method, tail) {
        ("GET", "") => match state.responses.get(id) {
            Some(_) if req.query.get("stream").map(String::as_str) == Some("true") => write_json(
                stream,
                400,
                &responses::error_json(
                    "stream: replaying a stored response as events is not supported; read it without stream",
                    "invalid_request_error",
                    Some("stream"),
                ),
            ),
            Some(r) => write_json(stream, 200, &r.response),
            None => not_found(stream, id),
        },
        ("DELETE", "") => match state.responses.delete(id) {
            response_store::Deleted::None => not_found(stream, id),
            found => {
                // a response still being generated stops at its next step, or leaves the card's
                // queue if it waits there, and is not kept
                if found == response_store::Deleted::Running {
                    if let Some(entry) = state.cancels.lock().unwrap().get(id) {
                        entry.cancel();
                    }
                    state.turns.wake();
                }
                write_json(
                    stream,
                    200,
                    &format!("{{\"id\":{},\"object\":\"response.deleted\",\"deleted\":true}}", jq(id)),
                );
            }
        },
        ("GET", "input_items") => match state.responses.get(id) {
            Some(r) => match responses::input_items_page(
                &r,
                req.query.get("after").map(String::as_str),
                req.query.get("limit").map(String::as_str),
                req.query.get("order").map(String::as_str),
            ) {
                Ok(page) => write_json(stream, 200, &page),
                Err(e) => write_json(
                    stream,
                    400,
                    &responses::error_json(&e, "invalid_request_error", e.split(':').next()),
                ),
            },
            None => not_found(stream, id),
        },
        ("POST", "cancel") => {
            // a response still being generated stops at its next step; a finished one is final
            // the watch is taken first, so a reply that comes as soon as the flag is set is seen
            let watch = state.responses.watch(id);
            let entry = state.cancels.lock().unwrap().get(id).cloned();
            match (entry, watch) {
                (Some(entry), Some(watch)) => {
                    entry.cancel();
                    // (one that waits for the card leaves the queue now)
                    state.turns.wake();
                    // the reply is the response as its generation ends it (the same object its
                    // own request and a later GET see), once the generation has it
                    match watch.wait(CANCEL_REPLY_WAIT) {
                        Some(r) => write_json(stream, 200, &r),
                        None => {
                            // it ended without a response object (its request failed), or it
                            // did not reach its end in time
                            let head = state.responses.head(id).unwrap_or_default();
                            let created = SystemTime::now()
                                .duration_since(UNIX_EPOCH)
                                .map_or(0, |d| d.as_secs());
                            let b = responses::Builder::new(head, id, "", created, 0.0, 0.0);
                            write_json(
                                stream,
                                200,
                                &b.response(responses::Ending::Cancelled, None, "null", false, "", false),
                            );
                        }
                    }
                }
                _ if state.responses.get(id).is_some() => write_json(
                    stream,
                    400,
                    &responses::error_json(
                        &format!("Response '{id}' has already finished; only a response still being generated can be cancelled."),
                        "invalid_request_error",
                        None,
                    ),
                ),
                _ => not_found(stream, id),
            }
        }
        _ => write_error(
            stream,
            404,
            "not_found_error",
            &format!("unknown endpoint {} {}", req.method, req.path),
        ),
    }
}

/// `POST /apply-template`: the prompt text a chat request renders to.
pub(in crate::server) fn handle_apply_template(state: &AppState, req: &HttpRequest, stream: &mut Conn) {
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(mut val) = json::parse_json(&body_str) else {
        write_error(stream, 400, "invalid_request_error", "invalid JSON body");
        return;
    };
    if let Err(e) = expand_documents(state, req, &mut val, DocShape::Chat) {
        write_error(stream, 400, "invalid_request_error", &e);
        return;
    }
    let idx = state.find_model(val.get("model").and_then(|v| v.as_str()));
    let m = &state.models[idx];
    match prepare_prompt(state.offers_a2ui(idx), m, &val) {
        Ok(p) => write_json(stream, 200, &format!("{{\"prompt\":{}}}", jq(&p.text))),
        Err(e) => write_error(stream, 400, "invalid_request_error", &e),
    }
}


/// `POST /completion` (`native`) and `POST /completions`, `/v1/completions`: the client's own
/// prompt text or token ids, run on the chat path without a chat template.
pub(in crate::server) fn handle_completions(state: &Arc<AppState>, req: &HttpRequest, stream: &mut Conn, native: bool) {
    let fusion_admission = state.fusion_admission();
    let t_arrival = Instant::now();
    let api = Api::Completion { native };
    let body_str = String::from_utf8_lossy(&req.body);
    let Ok(val) = json::parse_json(&body_str) else {
        api.error(stream, 400, "invalid_request_error", "invalid JSON body");
        return;
    };
    let creq = match completion::parse(&val, native) {
        Ok(c) => c,
        Err(e) => {
            api.error(stream, 400, "invalid_request_error", &e);
            return;
        }
    };
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if state.is_image_request(&val) {
        return api.error(stream, 400, "invalid_request_error", "use the image endpoint for this model");
    }
    let idx = state.find_model(val.get("model").and_then(|v| v.as_str()));
    let m = &state.models[idx];
    if m.is_embedding {
        api.error(
            stream,
            400,
            "invalid_request_error",
            &format!("model '{}' is an embedding model; use /v1/embeddings", m.id),
        );
        return;
    }
    if let Some(why) = state.refusal(idx) {
        api.error(stream, 400, "invalid_request_error", why);
        return;
    }
    let (text, ids) = match &creq.prompt {
        completion::CompletionPrompt::Text(t) => {
            let ids = typed_markers::Markers::of(m).encode(&m.tokenizer, t);
            let begin = m.begin_id.filter(|_| creq.add_special);
            (t.clone(), Ok(completion::begun(begin, ids)))
        }
        completion::CompletionPrompt::Ids(ids) => (
            String::new(),
            completion::prompt_ids(ids, m.spec.vocab, m.tokenizer.vocab_size() as u64),
        ),
    };
    let ids = match ids {
        Ok(ids) => ids,
        Err(e) => {
            api.error(stream, 400, "invalid_request_error", &e);
            return;
        }
    };
    let mut waited = WaitStages::new(t_arrival);
    waited.ends(Stage::Tokenizing);
    // no template: no reasoning opening, no tools, no images
    let prompt = ChatPrompt {
        text,
        reasoning_open: false,
        reasoning_off: false,
        tools: None,
        forced_prefix: String::new(),
        single_call: false,
        continue_final: false,
        ignored: Vec::new(),
        media: Vec::new(),
        segments: None,
        typed: None,
    };
    run_prompt(
        state,
        &val,
        stream,
        api,
        PreparedPrompt {
            t_arrival,
            waited,
            fusion_admission,
            idx,
            prompt,
            ids,
            media: None,
            device_media: false,
            audio: audio_in::RequestClips::default(),
            req_max: creq.max_tokens,
            ignored: creq.ignored,
        },
        None,
    );
}
