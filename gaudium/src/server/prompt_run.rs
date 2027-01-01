//! Core request execution pipeline (`PreparedPrompt` and `run_prompt`).

use super::*;
use crate::engine::shared::spec::DraftTokens;

/// A request's prompt, ready for the card: what [`run_prompt`] takes from the endpoint.
pub(super) struct PreparedPrompt {
    /// When the request arrived (its queue time starts here).
    pub(super) t_arrival: Instant,
    /// What it waited for since then.
    pub(super) waited: WaitStages,
    /// Original DFusion controls, including for a subsequent tool round.
    pub(super) fusion_admission: Option<u64>,
    /// The model it runs on.
    pub(super) idx: usize,
    pub(super) prompt: ChatPrompt,
    /// The prompt's token ids, and its prepared images and videos.
    pub(super) ids: Vec<i32>,
    pub(super) media: Option<RequestMedia>,
    /// Sizes only until the model owns the card and lends the decoder its device.
    pub(super) device_media: bool,
    /// The prompt's audio clips (their frontend features), in prompt order.
    pub(super) audio: audio_in::RequestClips,
    /// The generation limit the request names (`None`: none).
    pub(super) req_max: Option<u64>,
    /// Request fields accepted but not applied.
    pub(super) ignored: Vec<String>,
}

/// Runs one prepared request: admission, card turn, generation, and the reply in the shape of
/// `api`. `val`: the request body (sampling and streaming fields). `rounds`: as [`run_chat`].
pub(super) fn run_prompt(
    state: &Arc<AppState>,
    val: &JsonValue,
    stream: &mut Conn,
    api: Api,
    p: PreparedPrompt,
    mut rounds: Option<&mut tool_loop::Rounds>,
) {
    let PreparedPrompt {
        t_arrival,
        mut waited,
        fusion_admission,
        idx,
        prompt,
        ids: prompt_ids,
        mut media,
        mut device_media,
        audio: clips,
        req_max,
        mut ignored,
    } = p;
    batches::note_generation(state);
    let m = &state.models[idx];
    // a later round of a reply with server-side tools writes on the stream its first round began
    let begun = rounds.as_deref().and_then(|r| r.sink.clone());
    let audio: Vec<_> = clips.heard().cloned().collect();
    let has_media = media.is_some() || device_media || !audio.is_empty();
    let sampling_fields::Sampling { temperature, top_k, top_p, min_p, seed } = match sampling_fields::parse(val, &m.gen_defaults) {
        Ok(fields) => fields,
        Err(e) => {
            refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", &e);
            return;
        }
    };
    let (dfusion, fusion_request) = match state.fusion_request(idx, val, has_media, fusion_admission) {
        Ok(selected) => selected,
        Err(e) => {
            refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", e);
            return;
        }
    };
    let media_counts: MediaCounts = media.as_ref().map(|md| md.counts()).unwrap_or_default();
    let mut media_host_ms = media.as_ref().map_or(0.0, |md| md.host_ms);
    let n_images = media_counts.images + media_counts.videos;
    let n_prompt = prompt_ids.len() as u64;
    let stream_mode = val.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    // `reasoning_format: "none"` leaves the reasoning in the content; a completion's output is
    // its text as generated
    let split_reasoning = !matches!(api, Api::Completion { .. })
        && val.get("reasoning_format").and_then(|v| v.as_str()) != Some("none");
    // Sampled drafts follow the verify's noise unless the request turns that off.
    let coupled = val.get("coupled").and_then(|v| v.as_bool()).unwrap_or(true);
    let draft_trunc = val
        .get("draft_trunc")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let seed_named = seed.is_some();
    let seed = seed.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(42, |d| d.as_nanos() as u64)
    });
    // A request that names no limit may generate to the end of the model's context.
    let budget = match SequenceBudget::admit(n_prompt, req_max, m.max_ctx) {
        Ok(b) => b,
        Err(e) => {
            let msg = match api {
                Api::Chat => format!(
                    "prompt ({n_prompt} tokens) exceeds context budget {}: {e:?}",
                    m.max_ctx
                ),
                // (a completion's prompt is the client's own, and may be empty)
                Api::Completion { .. } => format!(
                    "prompt ({n_prompt} tokens) is empty or exceeds context budget {}: {e:?}",
                    m.max_ctx
                ),
                // the words these clients match to compact their context
                Api::Messages { .. } => format!(
                    "prompt is too long: {n_prompt} tokens > {} maximum",
                    crate::core::budget::advertised_served_ctx(m.max_ctx).saturating_sub(1)
                ),
                Api::Responses => format!(
                    "Your input ({n_prompt} tokens) exceeds the context window of this model ({} tokens).",
                    crate::core::budget::advertised_served_ctx(m.max_ctx)
                ),
            };
            refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", &msg);
            return;
        }
    };

    let stop_seqs: Vec<String> = match val.get("stop") {
        Some(JsonValue::Str(s)) if !s.is_empty() => vec![s.clone()],
        Some(JsonValue::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_str().filter(|s| !s.is_empty()).map(str::to_string))
            .collect(),
        _ => Vec::new(),
    };
    let is_greedy = temperature <= 0.0;
    // Presence / frequency / repetition penalties and logit_bias: refused out of range, and
    // refused where the model's engine would pick the tokens without them.
    // the ids a request may name and emit: the logits row's, but never a padding id past the
    // tokenizer's tokens
    let emit_vocab =
        crate::decisions::pen_emit_vocab(m.spec.vocab, m.tokenizer.vocab_size() as u64);
    let penalties = penalty_fields::parse(val, emit_vocab).and_then(|mut p| p.ban(state.host_bans(idx)).map(|()| p));
    let penalties = match penalties {
        Ok(p) => p,
        Err(e) => {
            refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", &e);
            return;
        }
    };
    // The repetition guard of this request (`loop_guard.rs`): the server's, unless the request
    // sets its own.
    let loop_cfg = match loop_guard::Config::of_request(state.cfg.loop_guard, val) {
        Ok(c) => c,
        Err(e) => {
            refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", &e);
            return;
        }
    };
    // The request's own steering control (`gaudium_steer`, `server/insight.rs`): refused on a
    // server or a model without steering, and with a field or a dose the patch does not take.
    let steer_ask = match insight::steer_ask(
        val,
        state.insight_off(idx).as_deref(),
        &state.models[idx].id,
        state.models[idx].spec.family,
    ) {
        Ok(a) => a,
        Err(e) => {
            refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", &e);
            return;
        }
    };
    // Structured output (`response_format`, strict tools): the reply's grammar, applied per
    // position on the same host-picked path.
    let structured_req = match structured::request_for(val, &prompt, &m.format) {
        Ok(r) => r,
        Err(e) => {
            refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", &crate::grammar::build::message(&e));
            return;
        }
    };
    // Resolve once, before admission. All choices, lanes and thinking continuations
    // inherit the same worker settings. A grammar needs its end token to finish,
    // and continuing a tool turn could generate a second call or a tool result.
    // TODO(proof #1217): only an explicit true on unconstrained text disables model stops.
    let stop_on_eos = match val.get("ignore_eos") {
        None | Some(JsonValue::Null) | Some(JsonValue::Bool(false)) => true,
        Some(JsonValue::Bool(true)) => {
            if state.cfg.mock_engine.is_some() {
                refuse(api, stream, begun.as_ref(), 400, "invalid_request_error",
                    "ignore_eos cannot extend the mock engine's fixed reply");
                return;
            }
            let tools = prompt.tools.as_ref().and_then(JsonValue::as_array);
            if structured_req.is_some() || tools.is_some_and(|a| !a.is_empty()) {
                refuse(api, stream, begun.as_ref(), 400, "invalid_request_error",
                    "ignore_eos cannot be true with structured output or enabled tools");
                return;
            }
            false
        }
        Some(_) => {
            refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", "ignore_eos must be a boolean");
            return;
        }
    };
    // A benchmark may contain several turns. Keep the active drafter but
    // never teach it any part of this request, including a resumed answer.
    let fusion_request = fusion_request.for_turn(stop_on_eos);
    let penalised = crate::decisions::gram_host_pick(penalties.active(), structured_req.is_some());
    if !crate::decisions::pen_path_allowed(
        penalised,
        state.host_readout(idx) && crate::engine::applies_penalties(m.spec.family, m.card_lanes()),
    ) {
        let what = match (penalties.active(), &structured_req) {
            (_, Some(r)) if !penalties.active() => r.label.clone(),
            (_, Some(r)) => format!("sampling penalties, logit_bias or {}", r.label),
            _ => "sampling penalties or logit_bias".to_string(),
        };
        refuse(
            api,
            stream,
            begun.as_ref(),
            400,
            "invalid_request_error",
            &format!(
                "model '{}' does not apply {what}{}",
                m.id,
                if m.card_lanes() <= 1 && crate::engine::applies_penalties(m.spec.family, 2) {
                    " on one lane (serve it with --parallel above 1)"
                } else if m.card_lanes() > 1 && crate::engine::applies_penalties(m.spec.family, 1) {
                    " while it is served with lanes (--parallel)"
                } else {
                    " (its engine does not apply them yet)"
                }
            ),
        );
        return;
    }
    let grammar = match &structured_req {
        None => None,
        Some(r) => {
            let mut end_ids = m.spec.eos_token_ids.clone();
            for &id in &m.extra_eos_ids {
                if !end_ids.contains(&id) {
                    end_ids.push(id);
                }
            }
            let table = structured::table(&m.id, &m.tokenizer, emit_vocab, &end_ids, &m.format);
            match structured::plan(r, &prompt, &m.format, table, !split_reasoning) {
                Ok(p) => Some(p),
                Err(e) => {
                    refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", &crate::grammar::build::message(&e));
                    return;
                }
            }
        }
    };
    // Per-token log-probabilities: chat completions (`logprobs`, `top_logprobs`) and text
    // completions in the OpenAI shape (`logprobs: <int>`). (The native completion's `n_probs`,
    // the Messages API and the Responses API report or refuse their fields as not applied.)
    let lp_asked = match api {
        Api::Chat => logprob_request(val),
        Api::Completion { native: false } => completion::logprobs_field(val),
        Api::Completion { native: true } | Api::Messages { .. } | Api::Responses => Ok(None),
    };
    // (the `top_logprobs` count; each generation gets a tap of its own below, `taps`)
    let lp_top = match lp_asked {
        Ok(Some(_)) if !state.host_readout(idx) => {
            api.error(
                stream,
                400,
                "invalid_request_error",
                "logprobs are not available for this model: its engine has no log-probability readout yet",
            );
            return;
        }
        Ok(t) => t,
        Err(e) => {
            api.error(stream, 400, "invalid_request_error", &e);
            return;
        }
    };

    // The method this request takes follows from the model's drafter, sampling mode, and
    // per-slot fallback rules (`ln_slot_uses_spec_req`): a request may name it (`gaudium_method`)
    // but can not pick another one, except `0`: no speculation (the plain K=0 decode). Every
    // engine runs one request without its drafter: a lane proposes nothing for it.
    let run_facts = state.run_facts(idx);
    let drafter = run_facts.drafter.as_ref();
    let (m_greedy, m_sampled, m_loaded, _) = readout::method_set(drafter);
    let want_method = val
        .get("gaudium_method")
        .and_then(|v| v.as_str())
        .filter(|w| !w.is_empty() && *w != "default");
    // How many drafts a step may use: the request's number, else the model's default.
    let named_drafts = match draft_tokens::asked(val) {
        Ok(n) => n,
        Err(e) => {
            refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", &e);
            return;
        }
    };
    let default_drafts = draft_tokens::default_of(&state.cfg, &m.id, drafter);
    let mut drafts = match draft_tokens::settle(named_drafts, want_method, default_drafts, drafter, draft_tokens::lookup_of(m.spec.family, drafter)) {
        Ok(n) => n,
        Err(e) => {
            refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", &e);
            return;
        }
    };
    let spec_off = drafts == DraftTokens::Off;
    // A drafting Direct lane verifies the host's choice against the proposed ID, and scores it.
    // Preserve explicit K=0 and the mock engine's host-pick fallback.
    let host_verified = state.comparison.as_ref().is_some_and(|c| c.verifies_host_picks(&m.id));
    let host_requires_plain = penalised && !host_verified;
    let fusion_ready = dfusion.map_or_else(
        || drafter.is_none_or(|d| d.kind != "dfusion"),
        |runtime| runtime.uses_drafter(&prompt_ids, fusion_request, matches!(drafts, DraftTokens::Fixed(_))),
    );
    let uses_spec = crate::core::lanes::slot_uses_spec_req(
        spec_off,
        drafter.is_some() && fusion_ready,
        host_requires_plain,
        drafter.is_some_and(|d| d.samples),
        !is_greedy,
        lp_top.is_some(),
        (host_verified || (m.card_lanes() <= 1 && crate::engine::spec_logprobs(m.spec.family)))
            && drafter.is_some_and(|d| d.tree.is_none()),
    );
    // A number asked for by name is never dropped in silence. A default or a maximum allows none.
    if let (Some(n @ DraftTokens::Fixed(_)), false) = (named_drafts, uses_spec) {
        let why = draft_tokens::cannot_draft(n, !is_greedy, fusion_ready);
        refuse(api, stream, begun.as_ref(), 400, "invalid_request_error", &why);
        return;
    }
    // A number as the method of a NemoChonk request (`"3"`) is that many drafts, unpaced.
    if let (None, ModelFamily::NemoChonk, Some(n)) = (named_drafts, m.spec.family, want_method.and_then(|w| w.parse().ok())) {
        if n > 0 {
            drafts = DraftTokens::Fixed(n);
        }
    }
    let method = if !uses_spec {
        readout::method_label(None, !is_greedy)
    } else if is_greedy {
        m_greedy
    } else {
        m_sampled
    };
    if let Some(want) = want_method {
        if want != method {
            refuse(
                api,
                stream,
                begun.as_ref(),
                400,
                "invalid_request_error",
                &format!(
                    "method '{want}' is not available for this request: this engine runs {m_loaded} \
                     ({} requests: {method}; selectable: {})",
                    if is_greedy { "greedy" } else { "sampled" },
                    readout::selectable_methods(drafter).join(" "),
                ),
            );
            return;
        }
    }

    // `n` choices (chat completions; the other APIs have none, and the completion endpoints
    // refuse n > 1 when they parse the request): a count the server's bound admits
    let n_choices = match api {
        Api::Chat => match choices::requested_n(val, state.cfg.max_choices) {
            Ok(n) => n,
            Err(e) => {
                api.error(stream, 400, "invalid_request_error", &e);
                return;
            }
        },
        Api::Messages { .. } | Api::Completion { .. } | Api::Responses => 1,
    };

    let req_num = state.next_req_id.fetch_add(1, Ordering::Relaxed);
    // a round of a reply with server-side tools goes by the reply's id: the one its client saw
    // first and cancels by
    let req_id = match rounds.as_deref() {
        Some(r) => r.id.clone(),
        None => match api {
            Api::Chat => format!("chatcmpl-gaudium-{req_num}"),
            Api::Messages { .. } => format!("msg_gaudium_{req_num}"),
            Api::Completion { .. } => format!("cmpl-gaudium-{req_num}"),
            // the id the translation gave the response
            Api::Responses => val
                .get("gaudium_response_id")
                .and_then(|v| v.as_str())
                .map_or_else(|| format!("resp_gaudium_{req_num}"), str::to_string),
        },
    };
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let max_new = budget.max_new().max(1);
    // `thinking_budget_tokens` (the Messages API's `thinking.budget_tokens`): when the reasoning
    // span reaches the budget, the family's end-of-thinking marker is written in its place and
    // the reply goes on with its answer (`core::think_budget`).
    // A budget that can not be applied is listed in `ignored` with the reason. A completion has
    // no reasoning span (its output is its text as generated): its parser already reported the
    // field as unknown.
    let think_close_ids: Vec<i32> = m.tokenizer.encode(&m.format.think_close, true);
    // (the Responses translation sets no budget: its reasoning control is `reasoning.effort`)
    let think_field = match api {
        Api::Chat | Api::Completion { .. } | Api::Responses => "thinking_budget_tokens",
        Api::Messages { .. } => "thinking.budget_tokens",
    };
    let think_budget = match val.get("thinking_budget_tokens").and_then(|v| v.as_u64()) {
        None => None,
        Some(_) if matches!(api, Api::Completion { .. }) => None,
        Some(_) if think_close_ids.is_empty() => {
            ignored.push(format!(
                "{think_field} (this model family has no end-of-thinking marker to close the reasoning with)"
            ));
            None
        }
        Some(b) => Some(ThinkBudget::new(b, max_new, think_close_ids.len() as u64)),
    };
    // The answer after a forced close is a second generation. The penalties' counts carry over
    // to it (it counts the kept reasoning and the marker as its own), but a grammar's reasoning
    // phase would not: a constrained reply is picked on the host as a penalised one is, and is
    // refused with a budget.
    let carried_refused = !crate::decisions::think_penalties_ok(
        think_budget.is_some(),
        penalties.active(),
        THINK_RESUME_CARRIES_PENALTIES,
    ) || !crate::decisions::think_penalties_ok(
        think_budget.is_some(),
        structured_req.is_some(),
        THINK_RESUME_CARRIES_GRAMMAR,
    );
    if carried_refused {
        let what = match &structured_req {
            Some(r) => r.label.clone(),
            None => "sampling penalties or logit_bias".to_string(),
        };
        refuse(
            api,
            stream,
            begun.as_ref(),
            400,
            "invalid_request_error",
            &format!("{think_field} can not be combined with {what} yet: send one or the other"),
        );
        return;
    }
    // the forced close writes the marker whatever the bias says: a bias that bans it is refused
    if think_budget.is_some() && think_marker_banned(&penalties.bias, &think_close_ids) {
        refuse(
            api,
            stream,
            begun.as_ref(),
            400,
            "invalid_request_error",
            &format!(
                "logit_bias bans a token of the end-of-thinking marker, which {think_field} writes when the budget is reached: lift the ban or leave the budget out"
            ),
        );
        return;
    }
    // A budgeted reply is cut and resumed as one second generation: with more than one choice,
    // each would need a think gate and a resume of its own.
    if !crate::decisions::ch_think_ok(n_choices, think_budget.is_some(), THINK_RESUME_PER_CHOICE) {
        api.error(
            stream,
            400,
            "invalid_request_error",
            &format!(
                "{think_field} can not be combined with n > 1 yet: send n = 1, or leave the budget out"
            ),
        );
        return;
    }
    // The request's generations (`ch_runs`: one per sampled choice, one for all the choices of a
    // greedy request), each with a stop flag of its own; a cancel of the request stops them all.
    let runs = crate::decisions::ch_runs(n_choices, is_greedy) as usize;
    let group = Arc::new(choices::ChoiceGroup::new(runs));
    // The request can be cancelled from now on (`/v1/chat/completions/control`, a DELETE or a
    // cancel of a response), while it waits for the card too: a cancelled request leaves the
    // queue and never reaches the engine. Its entry goes when this function returns. A round of
    // a reply with server-side tools is reached through the reply's entry instead, which the
    // loop holds for all its rounds (`tool_loop.rs`); a stop the parser asks for sets only this
    // generation's flag.
    let round_cancel: Option<Arc<CancelEntry>> = rounds.as_deref().map(|r| Arc::clone(&r.cancel));
    let own_cancel = round_cancel.is_none();
    // what a cancel by id, a failed write to the client and its keep-alive reach: every
    // generation of the request, through the reply's entry
    let entry: Arc<CancelEntry> = match &round_cancel {
        Some(entry) => {
            entry.attach(&group);
            Arc::clone(entry)
        }
        None => {
            let entry = CancelEntry::single(&group);
            state
                .cancels
                .lock()
                .unwrap()
                .insert(req_id.clone(), Arc::clone(&entry));
            entry
        }
    };
    batches::note_cancel(&entry);
    let fusion_request = fusion_request.cut_by(&entry.reply);
    let cancel: Arc<dyn stream_out::Cancel> = entry.clone();
    let _cancel_slot = own_cancel.then(|| CancelSlot {
        cancels: &state.cancels,
        id: &req_id,
    });
    // (an early removal of the request's own entry; a round's is the loop's)
    let release_cancel = || {
        if own_cancel {
            state.cancels.lock().unwrap().remove(&req_id);
        }
    };
    // Verified RequestGuard tracks request lifecycle transitions!
    let mut rguard = RequestGuard::new();
    fn step_request_guard(rguard: &mut RequestGuard, ev: ReqEvent, req_id: &str) {
        if let Err(e) = rguard.apply(ev) {
            eprintln!("[server] request {req_id} invalid lifecycle transition: {e:?}");
            debug_assert!(false, "request {req_id} invalid lifecycle transition: {e:?}");
        }
    }
    // A streamed request is admitted: its stream begins now, before it waits for the card (the
    // queue, a model load, a lane) and for its prefill, and a keep-alive goes out whenever a
    // heartbeat passes without a write, so no idle timeout cuts a reply that has not begun. A
    // failure from here on is an error event in the stream. (The refusals above are a status.)
    // (A later round goes on with the stream the first round began: one `message_start` and one
    // keep-alive for the whole reply, which also covers the tool calls between rounds.)
    let sink = if begun.is_some() {
        begun.clone()
    } else if stream_mode {
        match stream.try_clone() {
            Ok(c) if write_sse_headers(stream).is_ok() => Some(SseSink::new(c)),
            // the client went away
            _ => return,
        }
    } else {
        None
    };
    // (a reply with server-side tools may have begun its stream before its first round, while it
    // reached its MCP servers: its first round writes the `message_start`)
    let started = rounds.as_deref().is_some_and(|r| r.started);
    if let (Some(s), Api::Messages { .. }, false) = (&sink, api, started) {
        // the message as it begins; the client gets its blocks once the engine generates
        let _ = s.write(anthropic::Builder::message_start(&req_id, &m.id, n_prompt).as_bytes());
        if let Some(r) = rounds.as_deref_mut() {
            r.started = true;
        }
    }
    // A response's output items are built from admission on: its stream begins with
    // `response.created` and `response.in_progress`, so the client has the response's id (to
    // cancel or delete it) while it waits for the card.
    let mut resp_start = (api == Api::Responses).then(|| {
        let head = state.responses.head(&req_id).unwrap_or_default();
        responses::Builder::new(head, &req_id, &m.id, created, temperature, top_p)
    });
    if let (Some(s), Some(b)) = (&sink, resp_start.as_mut()) {
        let _ = s.write(b.start().as_bytes());
    }
    let heartbeat = Duration::from_millis(state.stream_heartbeat_ms.load(Ordering::Relaxed));
    let mut _keep_alive = None;
    let mut _client_watch = None;
    match (rounds.as_deref_mut(), &sink) {
        // the reply's own: it outlives this round (a keep-alive that stops ends its stream), and
        // a heartbeat that finds the client gone cancels the reply and the round it runs then
        (Some(r), Some(s)) if r.sink.is_none() => {
            r.sink = Some(s.clone());
            r.keep_alive = s.keep_alive(api.keep_alive_line(), heartbeat, r.cancel.clone());
        }
        (Some(_), _) => {}
        // a request's own: a heartbeat that finds the client gone stops every generation
        (None, Some(s)) => {
            _keep_alive = s.keep_alive(api.keep_alive_line(), heartbeat, Arc::clone(&cancel));
        }
        // a reply in one piece writes nothing until it is whole, so its client is watched (the
        // loop watches the client of a reply with server-side tools, over all its rounds)
        (None, None) => {
            _client_watch = stream.watch_client(heartbeat.min(conn::CLIENT_CHECK), Arc::clone(&cancel));
        }
    }
    // An error after the stream began: an error event, then the end of the stream.
    let stream_fail = |resp: &mut Option<responses::Builder>, status: u16, msg: &str| {
        if let Some(s) = &sink {
            let _ = s.write(stream_fail_events(api, resp.as_mut(), status, msg).as_bytes());
            s.end();
        }
    };
    // the fields every `request` event of this job starts with
    let req_base = |phase: &str, queued_ms: f64| {
        format!(
            "\"type\":\"request\",\"job\":{req_num},\"id\":{},\"phase\":{},\"background\":false,\
             \"method\":{},\"greedy\":{is_greedy},\"prompt_tokens\":{n_prompt},\"images\":{n_images},\
             \"max_new\":{max_new},\"queued_ms\":{queued_ms:.1}",
            jq(&req_id),
            jq(phase),
            jq(&method),
        )
    };
    // The recent-requests table holds the request as running until this handle is dropped,
    // which is when this function returns, whatever the way out.
    let _tracked = state.recent.begin(requests::RequestMeta {
        job: req_num,
        id: req_id.clone(),
        endpoint: match api {
            Api::Chat => "chat",
            Api::Messages { .. } => "messages",
            Api::Completion { native: false } => "completions",
            Api::Completion { native: true } => "completion",
            Api::Responses => "responses",
        },
        model: m.id.clone(),
        stream: stream_mode,
        created,
    });
    state.publish_request(req_num, format!("{{{}}}", req_base("queued", 0.0)));
    // Counts this request in the card queue until it holds the card; any early return leaves it.
    let mut ticket = WaitTicket::enter(state, idx);
    let cache_prompt = val.get("cache_prompt").and_then(|v| v.as_bool()).unwrap_or(true);
    // The lane session owns the engine until all reads finish. For a single text generation
    // with a host checkpoint, that ownership lets the request writer close the reply first.
    // A thinking budget can resume with a second generation under the same card turn.
    let deferred_export = m.lanes == 1
        && runs == 1
        && think_budget.is_none()
        && !has_media
        && cache_prompt
        && state.host_cache.is_some()
        && dfusion.is_none()
        && !state.cfg.turn_prefill
        && state.comparison.as_ref()
            .is_some_and(|c| c.can_defer_single_lane_export(&m.id));
    let lane_mode = m.lanes > 1 || deferred_export;
    if lane_mode && !audio.is_empty() && m.audio.is_none() {
        refuse(
            api,
            stream,
            begun.as_ref(),
            400,
            "invalid_request_error",
            "audio input is not served with --parallel lanes without an audio budget",
        );
        return;
    }
    // A loaded Direct model lends its decoder cores while it writes other replies, so the media is
    // ready when the turn comes.
    let peer = stream.try_clone().ok();
    let request_cancelled = || group.cancelled() || sink.as_ref().is_some_and(SseSink::failed);
    let nobody_waits = || request_cancelled() || peer.as_ref().is_some_and(Conn::peer_closed);
    let work = state.refused_prompts.begin(req_num, idx, lane_mode);
    let known = refused_prompts::Known {
        model: idx,
        ids: &prompt_ids,
        media: &prompt.media,
        audio: &audio,
        steer: refused_prompts::steer(steer_ask),
        body: val,
    };
    let not_again = || state.refused_prompts.knows(&known).map_or(Ok(()), |why| Err((422, why.to_string())));
    let mut early = not_again();
    if let (true, true, Some(sized)) = (early.is_ok(), device_media, &media) {
        match state.decode_beside(idx, &prompt, &prompt_ids, sized, &nobody_waits) {
            Ok(Some(pixels)) => {
                media_host_ms += pixels.host_ms;
                media = Some(pixels);
                device_media = false;
            }
            Ok(None) => {}
            Err(e) => early = Err(e),
        }
    }
    // One turn covers the model load and the generation, so no request for another model can swap the card
    // between them; a request for the model already on the card may go ahead of older ones (TurnQueue).
    // A request cancelled while it waits leaves the queue (`None`).
    // A lane session owns the turn during inference. If the media is
    // still to be decoded, take a short turn first and return it before joining lanes.
    let needs_turn = early.is_ok() && (!lane_mode || device_media);
    waited.ends(Stage::Fields);
    let mut turn = needs_turn
        .then(|| {
            state.turns.acquire_unless(
                idx,
                || state.resident_state(),
                || TurnLimits::read(state.cfg.queue_config.as_deref()),
                || group.cancelled(),
            )
        })
        .flatten();
    waited.ends(Stage::QueueTurn);

    // Cancelled while it waited (a cancel, a DELETE of its response, the client gone, or the server
    // stops): the request ends here, without the engine.
    let end_cancelled = |resp: &mut Option<responses::Builder>, stream: &mut Conn| {
        if entry.ended_by_stop() {
            state.publish_request(
                req_num,
                format!(
                    "{{{},\"message\":{}}}",
                    req_base("error", t_arrival.elapsed().as_secs_f64() * 1e3),
                    jq(fault_exit::STOPS)
                ),
            );
            if stream_mode {
                stream_fail(resp, 503, fault_exit::STOPS);
            } else {
                api.error(stream, 503, "server_error", fault_exit::STOPS);
            }
            return;
        }
        state.publish_request(
            req_num,
            format!(
                "{{{}}}",
                req_base("cancelled", t_arrival.elapsed().as_secs_f64() * 1e3)
            ),
        );
        let client_gone = sink.as_ref().is_some_and(SseSink::failed);
        if let Some(mut b) = resp.take() {
            // the response ends as cancelled, with no output; kept unless it was deleted
            let (events, r) =
                end_response(state, &mut b, &req_id, responses::Ending::Cancelled, "null", "");
            match &sink {
                Some(s) => {
                    let _ = s.write(events.as_bytes());
                    s.end();
                }
                None => write_json(stream, 200, &r),
            }
        } else if !client_gone {
            let msg = "the request was cancelled before it started";
            match &sink {
                Some(s) => {
                    let _ = s.write(api.stream_error(409, msg).as_bytes());
                    s.end();
                }
                None => api.error(stream, 409, "cancelled", msg),
            }
        }
    };
    // (before any model load: a deleted request never swaps the card's model)
    if group.cancelled() {
        drop(turn);
        rguard.cancel();
        debug_assert!(rguard.is_terminal());
        end_cancelled(&mut resp_start, stream);
        return;
    }

    // Ensure target model is loaded on Gaudi 2 before starting generation. While the server waits
    // in the card queue, a streamed reply says where it stands (an SSE comment), and a client
    // that went away stops waiting.
    let told = std::cell::RefCell::new((Instant::now(), None::<(Option<usize>, String)>));
    let gave_up = || {
        if let (Some(cq), Some(sk)) = (&state.card, &sink) {
            let mut told = told.borrow_mut();
            let start_s = state.slot.lock().unwrap().last_warmup_s;
            let due = told.0.elapsed() >= CARD_WAIT_NOTICE;
            // a new place in line at once, a new estimate now and then
            let news = cq.waiting_text(start_s).filter(|now| match &told.1 {
                None => true,
                Some(old) => old.0 != now.0 || (due && old != now),
            });
            if let Some(now) = news {
                let line = now.1.replace(['\r', '\n'], " ");
                let _ = sk.write(format!(": {line}\n\n").as_bytes());
                *told = (Instant::now(), Some(now));
            }
        }
        nobody_waits()
    };
    if let Err((status, e)) = needs_turn
        .then(|| -> Result<(), (u16, String)> {
            let busy = |e: String| (503, e);
            if turn.is_none() {
                return Err(busy("request lost its card turn".into()));
            }
            // (while it waited, the same request may have been refused)
            not_again()?;
            state.ensure_loaded_with(idx, false, &gave_up).map_err(busy)?;
            if device_media && !request_cancelled() {
                let sized = media.as_ref().ok_or_else(|| busy("missing media sizes at admission".into()))?;
                let pixels = state.decode_on_resident(idx, &prompt, &prompt_ids, sized, &gave_up)?;
                media_host_ms += pixels.host_ms;
                media = Some(pixels);
            }
            Ok(())
        })
        .unwrap_or(early)
    {
        // a request cancelled while the server waited for the card ends as cancelled
        if entry.ended_by_stop() || state.card.is_some() && gave_up() {
            drop(turn);
            rguard.cancel();
            debug_assert!(rguard.is_terminal());
            end_cancelled(&mut resp_start, stream);
            return;
        }
        step_request_guard(&mut rguard, ReqEvent::EvReqFail, &req_id);
        state.publish_request(
            req_num,
            format!(
                "{{{},\"message\":{}}}",
                req_base("error", t_arrival.elapsed().as_secs_f64() * 1e3),
                jq(&e)
            ),
        );
        if stream_mode {
            stream_fail(&mut resp_start, status, &e);
        } else {
            stream.no_retry(status == 422);
            api.error(stream, status, if status == 503 { "unavailable_error" } else { "invalid_request_error" }, &e);
        }
        return;
    }

    if lane_mode {
        drop(turn.take());
    }
    // A half-close after sending the HTTP request still permits a reply.
    if request_cancelled() {
        drop(turn);
        rguard.cancel();
        debug_assert!(rguard.is_terminal());
        end_cancelled(&mut resp_start, stream);
        return;
    }

    waited.ends(Stage::ModelLoad);
    let lookup_extra_tokens = if !spec_off && !m.is_embedding {
        crate::engine::qwen3::spec::lookup::line_stripped_lookup_tokens(&prompt.text, |block| {
            m.tokenizer.encode(block, false)
        })
    } else {
        Vec::new()
    };
    let params = Qwen3GenParams {
        max_new,
        temperature,
        top_p,
        top_k,
        min_p,
        seed,
        coupled,
        draft_trunc,
        stop_on_eos,
        // Some owners check these chat terminators independently of the model IDs.
        extra_eos_ids: if stop_on_eos { m.extra_eos_ids.clone() } else { Vec::new() },
        lookup_extra_tokens,
        // `cache_prompt: false` asks for a whole prefill (the reference a resumed one equals)
        cache_prompt,
        penalties,
        grammar,
        // no drafts: the plain K=0 decode, the drafter left out of this request
        non_speculative: spec_off,
        draft_tokens: drafts,
        ..Qwen3GenParams::default()
    };
    // Each generation's own log-probability tap (the engine pushes one entry per token it
    // emits, so a tap follows one stream of tokens): the choices that read generation `r` take
    // their entries from `taps[r]` (both single-stream and in lanes).
    let taps: Vec<Option<crate::logprobs::LogprobTap>> = (0..runs)
        .map(|_| lp_top.map(|top| crate::logprobs::LogprobTap {
            first: crate::prompt_capture::FirstRow::asked(),
            ..crate::logprobs::LogprobTap::new(top)
        }))
        .collect();

    // generation `r` runs with the seed of choice `r` (a greedy request's one generation with the
    // request's seed)
    // The readouts of the features on the NIC cores (`server/insight.rs`): for a streamed
    // request that asks, on a server that offers them. They follow the reply's first generation.
    let insight_off = state.insight_off(idx);
    let disabled_taps = setup::disabled(state, idx);
    let insight_tap = (stream_mode
        && insight::asked_for(val, insight_off.as_deref(), &m.id, m.spec.family, disabled_taps))
    .then(crate::nic::insight::InsightTap::new);
    // Steering: every generation runs with the request's own control, and the runs of one
    // generation (a reply resumed after its thinking budget) share its prompt's verdict.
    let turn_steer = turn_prefill::Steer::new(insight::steering_of(insight_off.as_deref(), &state.models[idx].id), steer_ask);
    let steer: Vec<crate::steer::Request> = (0..runs).map(|_| crate::steer::Request::new(steer_ask)).collect();
    let insight_tokens = insight::wants_tokens_for(insight_off.as_deref(), &state.models[idx].id, disabled_taps);
    if insight_tap.is_some() {
        state.insight_ctx.lock().unwrap().begin(insight::Context { job: req_num, model: idx, ids: prompt_ids.clone() });
    }
    // Ghost drafts (`ghost.rs`): on a server that offers them, for a request that asks, when the
    // reply is one streamed chat choice the engine reports its launches for.
    let shows_ghosts = |reported: bool| {
        crate::decisions::ghost_on(
            state.offers_ghosts(idx),
            ghost::asked(val),
            stream_mode && matches!(api, Api::Chat) && n_choices == 1 && reported,
        )
    };
    // (the lanes of a Direct model hand their steps' drafts over as events, `LaneOut::Drafts`)
    let lane_ghosts = lane_mode && shows_ghosts(true);
    let run_params = |r: usize| Qwen3GenParams {
        ghost: lane_ghosts.then(|| crate::ghost::GhostTap::new(|_| ())),
        seed: choices::choice_seed(seed, r as u64),
        logprobs: taps[r].clone(),
        insight: insight_tap.clone().filter(|_| r == 0),
        // Only models served with steering receive a steering request handle.
        steer: insight::steering_of(insight_off.as_deref(), &state.models[idx].id)
            .is_some()
            .then(|| steer[r].clone()),
        ..params.clone()
    };

    // The engine takes the request: alone (the engine out of the slot for this request), or in
    // lanes of the model's lane session (its generations queued together). Every generation, and
    // a reply resumed after its thinking budget, gives the engine the same images.
    // (every part left out: a text request)
    let turn_media = if state.cfg.turn_prefill { turn_prefill::Media::new(media.clone(), clips) } else { Default::default() };
    let tower = media.map(|md| md.into_tower_inputs()).filter(|t| !t.is_empty());
    let audio_clips = (!audio.is_empty()).then(|| audio.clone());
    let lane_training = dfusion.filter(|_| lane_mode && !spec_off)
        .and_then(|runtime| runtime.lane_capture(&prompt_ids, fusion_request));
    let mut lane_feed: Option<LaneEvents> = None;
    let mut _op = None;
    waited.ends(Stage::Parameters);
    let (mut engine, hbm_bytes) = if lane_mode {
        let jobs: Vec<LaneJob> = (0..runs)
            .map(|r| LaneJob {
                id: req_num,
                prompt: prompt_ids.clone(),
                params: run_params(r),
                images: tower.clone(),
                audio: audio_clips.clone(),
                cancel: group.flag(r),
                out: Box::new(|_| {}),
            })
            .collect();
        let started = join_lanes(state, idx, jobs, Some(&group), &gave_up).and_then(|mut feed| {
            if entry.begins() {
                return Ok(feed);
            }
            // it got its lane in the moment the stop ended it: its jobs, all cancelled, leave first
            while !group.done() {
                match feed.recv() {
                    Some((_, LaneOut::Done(_))) => group.run_ended(),
                    Some(_) => {}
                    None => break,
                }
            }
            Err((String::new(), true))
        });
        waited.ends(Stage::CardLock);
        let (feed, err) = match started {
            Ok(feed) => (Some(feed), None),
            Err(e) => (None, Some(e)),
        };
        if let Some((e, cancelled)) = err {
            release_cancel();
            // a request cancelled while the server waited for the card ends as cancelled
            if cancelled {
                rguard.cancel();
                debug_assert!(rguard.is_terminal());
                end_cancelled(&mut resp_start, stream);
                return;
            }
            step_request_guard(&mut rguard, ReqEvent::EvReqFail, &req_id);
            debug_assert!(rguard.is_terminal());
            state.publish_request(
                req_num,
                format!(
                    "{{{},\"message\":{}}}",
                    req_base("error", t_arrival.elapsed().as_secs_f64() * 1e3),
                    jq(&e)
                ),
            );
            if stream_mode {
                stream_fail(&mut resp_start, 503, &e);
            } else {
                api.error(stream, 503, "unavailable_error", &e);
            }
            return;
        }
        let hbm = {
            let mut s = state.slot.lock().unwrap();
            ticket.leave(&mut s);
            s.last_activity = Instant::now();
            s.hbm_bytes
        };
        state.publish_engine_event();
        step_request_guard(&mut rguard, ReqEvent::EvReqStartPrefill, &req_id);
        lane_feed = feed;
        (None, hbm)
    } else {
        // Acquire card op lock for exclusive Gaudi 2 execution.
        _op = Some(state.card_op.lock().unwrap());
        waited.ends(Stage::CardLock);
        if !entry.begins() {
            release_cancel();
            rguard.cancel();
            debug_assert!(rguard.is_terminal());
            end_cancelled(&mut resp_start, stream);
            return;
        }
        {
            let mut s = state.slot.lock().unwrap();
            s.active_requests += 1;
            ticket.leave(&mut s);
            s.last_activity = Instant::now();
        }
        state.publish_engine_event();
        step_request_guard(&mut rguard, ReqEvent::EvReqStartPrefill, &req_id);

        // Take engine temporarily out of slot so status endpoints never block while generating!
        let mut s = state.slot.lock().unwrap();
        match s.engine.take() {
            Some(e) if s.resident_idx == Some(idx) => (Some(e), s.hbm_bytes),
            other => {
                s.engine = other;
                s.active_requests = s.active_requests.saturating_sub(1);
                drop(s);
                release_cancel();
                step_request_guard(&mut rguard, ReqEvent::EvReqFail, &req_id);
                debug_assert!(rguard.is_terminal());
                let msg = "model unloaded concurrently; retry request";
                state.publish_request(
                    req_num,
                    format!(
                        "{{{},\"message\":{}}}",
                        req_base("error", t_arrival.elapsed().as_secs_f64() * 1e3),
                        jq(msg)
                    ),
                );
                if stream_mode {
                    stream_fail(&mut resp_start, 503, msg);
                } else {
                    api.error(stream, 503, "unavailable_error", msg);
                }
                return;
            }
        }
    };
    // From here the engine has the request: everything before was the wait for the card (the
    // model load, or another request).
    let taken = Instant::now();
    let queued_ms = taken.duration_since(t_arrival).as_secs_f64() * 1e3;
    waited.ends(Stage::Engine);
    if let Some(line) = waited.line() {
        crate::log_behind!("[server] request {req_num} ({req_id}): {line}");
    }
    state.publish_request(req_num, format!("{{{}}}", req_base("prefill", queued_ms)));

    // Each generation's text -> reasoning, content and tool calls (and the request's stop
    // strings); the choices it answers, those that read it (`ch_run_of`: greedy, one generation
    // for all of them; sampled, its own). (A completion's text passes through as generated: its
    // parser looks for no family tags.)
    struct Gen<'t> {
        decoder: StreamDecoder<'t>,
        parser: OutputParser,
        /// With `reasoning_format: "none"` and a thinking budget: a parser that reads the same
        /// text with the reasoning split off, only to tell where the reasoning span is (the
        /// reply's own parser leaves it in the content and does not track it).
        think_span: Option<OutputParser>,
        choices: Vec<usize>,
    }
    impl Gen<'_> {
        /// The text read so far leaves the reply inside its reasoning span.
        fn in_reasoning(&self) -> bool {
            self.think_span
                .as_ref()
                .map_or_else(|| self.parser.in_reasoning(), OutputParser::in_reasoning)
        }

        fn feed(&mut self, text: &str) -> Delta {
            if let Some(span) = &mut self.think_span {
                span.feed(text);
            }
            self.parser.feed(text)
        }
    }
    let n_out = n_choices as usize;
    let mut gens: Vec<Gen<'_>> = (0..runs)
        .map(|r| {
            let mut parser = OutputParser::new(
                prompt.reasoning_open,
                split_reasoning,
                prompt.tools.clone(),
                stop_seqs.clone(),
                match api {
                    Api::Completion { .. } => outparse::OutputFormat::default(),
                    _ => m.format.clone(),
                },
            );
            // a JSON answer and the rest of the caller's own message have no message header
            if structured_req.as_ref().is_some_and(|r| r.answer.is_some()) || prompt.continue_final && !prompt.reasoning_open {
                parser.begin_answer();
            }
            if prompt.single_call {
                parser.set_max_calls(1);
            }
            if !stop_on_eos {
                parser.read_past_end();
            }
            let think_span = (think_budget.is_some() && !split_reasoning).then(|| {
                let mut span = OutputParser::new(prompt.reasoning_open, true, None, Vec::new(), m.format.clone());
                if !stop_on_eos {
                    span.read_past_end();
                }
                span
            });
            Gen {
                decoder: StreamDecoder::new(&m.tokenizer),
                parser,
                think_span,
                choices: choices::choices_of(r, runs, n_out),
            }
        })
        .collect();
    let gen_choices: Vec<Vec<usize>> = gens.iter().map(|g| g.choices.clone()).collect();
    let format = &m.format;
    let mut started_decode = false;
    let tok_ref = Arc::clone(&m.tokenizer);
    let model_id = m.id.clone();
    let timings_per_token = val
        .get("timings_per_token")
        .and_then(|v| v.as_bool())
        .unwrap_or(stream_mode);
    let return_progress = val
        .get("return_progress")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    // The engine's launch feed and profile block (both measured by the engine's own reporter).
    // (lanes: the engine's launch feed belongs to the whole session, not to one request)
    let live = engine
        .as_ref()
        .and_then(|e| e.live_profile())
        .filter(|h| h.is_live());
    // In a lane the engine runs on the lane session's thread: its profile block (HBM flow, step
    // split) is read through the lane hub once the session serves (`drive_lanes`), and covers
    // the whole card's launches (every busy lane's). It is taken at this reply's first token and
    // kept to its end. Only the block: the reporter's request rates mix the lanes, so a lane's
    // records carry the rates of its own lane events (`lane_launches`).
    let lane_mode = engine.is_none();
    let lane_profile: RefCell<Option<crate::live_report::ProfileHandle>> = RefCell::new(None);
    let ghost_on = if lane_mode { lane_ghosts } else { shows_ghosts(live.is_some()) };
    if ghost::asked(val) && !ghost_on {
        ignored.push(ghost::not_shown(state.offers_ghosts(idx)).into());
    }
    // one writer per choice, all on the request's one stream
    let outs: Vec<Arc<Mutex<StreamOut>>> = (0..n_out)
        .map(|c| {
            Arc::new(Mutex::new(
                StreamOut::new(
                    sink.clone(),
                    &req_id,
                    &model_id,
                    created,
                    timings_per_token,
                    return_progress,
                    n_prompt,
                    live.is_some(),
                    Arc::clone(&cancel),
                    match api {
                        Api::Chat | Api::Messages { .. } | Api::Responses => ChunkForm::Chat,
                        Api::Completion { native: false } => ChunkForm::Text,
                        Api::Completion { native: true } => ChunkForm::Native,
                    },
                )
                .with_index(c as u64)
                .with_logprobs(lp_top.is_some())
                .with_insight(insight_tap.clone().filter(|_| c == 0), req_num, insight_tokens)
                .with_ghost(ghost_on),
            ))
        })
        .collect();
    for (c, out) in outs.iter().enumerate() {
        // The chat role chunk goes out now, so a client times its request from the moment the
        // engine took it. (The Messages stream began with `message_start` at admission.)
        let mut o = out.lock().unwrap();
        match api {
            Api::Chat => {
                let init_chunk = format!(
                    "data: {{{},\"choices\":[{{\"index\":{c},\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"finish_reason\":null}}]}}\n\n",
                    o.chunk_head(),
                );
                o.write(&init_chunk);
            }
            // (one choice: the Messages API has no `n`; a later round of a reply with
            // server-side tools goes on with the blocks of the rounds before)
            Api::Messages { show_thinking, .. } => {
                o.anth = Some(
                    rounds
                        .as_mut()
                        .and_then(|r| r.builder.take())
                        .unwrap_or_else(|| anthropic::Builder::new(show_thinking)),
                );
            }
            // an empty text chunk
            Api::Completion { .. } => {
                let init_chunk = o.text_chunk(None, "");
                o.write(&init_chunk);
            }
            // (the Responses stream began with `response.created` at admission; one choice)
            Api::Responses => o.resp = resp_start.take(),
        }
    }
    // A forced tool call's opening is already in the prompt: each parser reads it first.
    if !prompt.forced_prefix.is_empty() {
        for g in gens.iter_mut() {
            let d = g.feed(&prompt.forced_prefix);
            for &c in &g.choices {
                outs[c].lock().unwrap().add(d.clone());
            }
        }
    }

    // Ghost drafts: per generation, the bytes its decoder holds back (kept after every token)
    // and the tap the engine hands each step's drafts to. The tap reads them with a copy of the
    // decoder, so the reply's own decoder never sees a draft.
    let ghost_pending: Vec<Option<Arc<Mutex<Vec<u8>>>>> = (0..runs)
        .map(|_| ghost_on.then(|| Arc::new(Mutex::new(Vec::new()))))
        .collect();
    let ghost_taps: Vec<Option<crate::ghost::GhostTap>> = (0..runs)
        .map(|r| {
            let pending = Arc::clone(ghost_pending[r].as_ref()?);
            let tok = Arc::clone(&tok_ref);
            let writers: Vec<Arc<Mutex<StreamOut>>> =
                gen_choices[r].iter().map(|&c| Arc::clone(&outs[c])).collect();
            Some(crate::ghost::GhostTap::new(move |d| {
                let held = pending.lock().unwrap().clone();
                let pieces = ghost::pieces(&tok, &held, &d.ids);
                for o in &writers {
                    o.lock().unwrap().on_ghost(&pieces, d.width, d.before_report);
                }
            }))
        })
        .collect();
    // A generation served in a lane: its launch feed comes as lane events (`lane_launches.rs`)
    // and goes to the writers of its choices as an engine's own feed does.
    let lane_launches: RefCell<Vec<lane_launches::LaneLaunches>> =
        RefCell::new((0..runs).map(|_| lane_launches::LaneLaunches::default()).collect());
    // how long the launch feed's writers took per event (`--verbose` reports it; nothing reads
    // it): the engine's sink of a request the engine serves alone, `on_launch` of a lane's
    let feed_clock = Arc::new(Mutex::new(callback_clock::CallbackClock::default()));
    let on_launch = |r: usize, ev: &LaneOut| {
        let t0 = Instant::now();
        let launch = {
            let mut l = lane_launches.borrow_mut();
            match *ev {
                LaneOut::Drafts(ref d) => {
                    ghost_taps[r].iter().for_each(|tap| tap.emit(d));
                    None
                }
                LaneOut::Started { steps, .. } => {
                    let pf = l[r].started(steps);
                    for &c in &gen_choices[r] {
                        outs[c].lock().unwrap().set_feed(steps);
                    }
                    pf
                }
                LaneOut::PromptCached(cached) => l[r].prompt_cached(cached),
                LaneOut::PromptRead { rows, cached } => l[r].prompt_read(rows, cached),
                LaneOut::Token(_) => l[r].token(),
                LaneOut::Step {
                    emitted,
                    drafted,
                    accepted,
                } => l[r].step(emitted, drafted, accepted),
                LaneOut::Done(_) => None,
            }
        };
        if let Some(launch) = launch {
            for &c in &gen_choices[r] {
                outs[c].lock().unwrap().on_event(&launch);
            }
        }
        feed_clock.lock().unwrap().record(t0.elapsed());
    };
    let mut last_live_pub = Instant::now();
    let mut lane_done: Option<Box<LaneDone>> = None;
    // The thinking budget's gate, which every generated token passes first (one choice:
    // `ch_think_ok`); each generation's tokens as kept (a reply resumed after a forced end of
    // thinking is prompted with them); whether the client cancelled before a cut.
    let think = RefCell::new(think_budget);
    let think_cut: Cell<Option<ThinkStep>> = Cell::new(None);
    // the prompt of the answer behind a cut: the engine has seen that one last
    let given: RefCell<Option<Vec<i32>>> = RefCell::new(None);
    let client_cancelled = Cell::new(false);
    let kept: RefCell<Vec<Vec<i32>>> = RefCell::new(vec![Vec::new(); runs]);
    // The repetition guard of each generation (`loop_guard.rs`; `None`: not watched). It reads
    // the tokens as they are kept, so every decode method and lane is cut at the same token.
    let guards: RefCell<Vec<Option<loop_guard::Guard>>> =
        RefCell::new((0..runs).map(|_| loop_guard::Guard::begin(loop_cfg)).collect());
    let loop_cut = |r: usize| guards.borrow()[r].as_ref().and_then(loop_guard::Guard::cut);
    // each generation's characters of output text before its next token (a text completion's
    // `text_offset`)
    let mut lp_chars: Vec<u64> = vec![0; runs];
    // how long the callback below took per token (`--verbose` reports it; nothing reads it)
    let mut callback_clock = callback_clock::CallbackClock::default();
    let reports: Vec<Result<crate::engine::GenReport, String>> = {
        let mut token_out = |r: usize, tok_id: i32| {
            let g = &mut gens[r];
            // The token's log-probability entry: the engine pushed it on this generation's own
            // tap before the token. It is taken for every token handed over, kept or dropped, so
            // the tap stays in step.
            let mut lp_read = taps[r].as_ref().map(|tap| tap.pop());
            // a token that arrives after the repetition guard's cut is not part of the reply:
            // the thinking budget does not count it, and the guard drops it below
            let loop_cut_before = guards.borrow()[r].as_ref().is_some_and(loop_guard::Guard::is_cut);
            let mut forced = false;
            let mut toks: &[i32] = std::slice::from_ref(&tok_id);
            if let Some(tb) = think
                .borrow_mut()
                .as_mut()
                .filter(|_| !g.parser.stopped() && !loop_cut_before)
            {
                // the rest of the launch after a cut is dropped
                if think_cut.get().is_some() {
                    return;
                }
                match tb.step(g.in_reasoning()) {
                    ThinkStep::Keep => {}
                    step @ (ThinkStep::Close | ThinkStep::End) => {
                        // The engine stops this generation; what runs next runs under a fresh
                        // flag, which a cancel of the request reaches like the old one.
                        think_cut.set(Some(step));
                        let marker = if step == ThinkStep::Close { think_close_ids.len() } else { 0 };
                        outs[0].lock().unwrap().cut_thinking(marker as u64);
                        // the readouts of this run end with the tokens kept so far: the rest of
                        // the step's rows are of tokens that are dropped here
                        if let Some(t) = insight_tap.as_ref().filter(|_| r == 0) {
                            t.cut_run(kept.borrow()[r].len() as u64);
                        }
                        let (_fresh, cancelled) = group.renew(r);
                        client_cancelled.set(cancelled);
                        if step == ThinkStep::End {
                            return;
                        }
                        // the marker goes in as if generated (no draw picked it: its
                        // log-probability entries report it as forced)
                        toks = &think_close_ids;
                        forced = true;
                    }
                }
            }
            for &tok_id in toks {
                // TODO(proof #1217): keep through the token completing a stop or
                // tool call, then discard the rest of this launch, including forced pieces.
                // The logprobs tap above still consumes one entry per engine token.
                if g.parser.stopped() {
                    break;
                }
                // a token the launch delivers after the client cancelled is not read either: the
                // cancel ends the reply, not a repeat in the launch's tail (#351)
                let take = guards.borrow_mut()[r]
                    .as_mut()
                    .map(|x| x.token(tok_id, g.parser.stopped() || group.cancelled()));
                if take == Some(loop_guard::Take::Dropped) {
                    break;
                }
                kept.borrow_mut()[r].push(tok_id);
                // the token that trips a run is the reply's last: the generation ends here, as
                // it does at a stop string
                if take == Some(loop_guard::Take::Last) {
                    group.flag(r).store(true, Ordering::Relaxed);
                    // the readouts of this run end with it: the rest of the step's rows are of
                    // tokens that are dropped
                    if let Some(t) = insight_tap.as_ref().filter(|_| r == 0) {
                        t.cut_run(kept.borrow()[r].len() as u64);
                    }
                }
                let piece = if tok_ref.is_special(tok_id) {
                    // a special token is text only when it is part of the family's tags
                    let text = String::from_utf8_lossy(tok_ref.token_bytes(tok_id)).into_owned();
                    if format.is_marker_piece(&text) {
                        g.decoder.flush() + &text
                    } else {
                        String::new()
                    }
                } else {
                    g.decoder.push(tok_id)
                };
                if let Some(held) = &ghost_pending[r] {
                    let mut h = held.lock().unwrap();
                    h.clear();
                    h.extend_from_slice(g.decoder.pending());
                }
                let delta = if piece.is_empty() {
                    Delta::default()
                } else {
                    g.feed(&piece)
                };
                // a stop string, or the call limit: this generation ends here
                if g.parser.stopped() {
                    group.flag(r).store(true, Ordering::Relaxed);
                    if let Some(t) = insight_tap.as_ref().filter(|_| r == 0) {
                        t.cut_run(kept.borrow()[r].len() as u64);
                    }
                }
                let lp_entry = taps[r].as_ref().map(|_| {
                    let src = if forced {
                        LpSrc::Forced
                    } else {
                        LpSrc::Read(lp_read.take().flatten())
                    };
                    logprob_entry(api, &tok_ref, tok_id, src, lp_chars[r])
                });
                lp_chars[r] += piece.chars().count() as u64;
                let mut timings = None;
                let mut seen = 0;
                for &c in &g.choices {
                    let mut o = outs[c].lock().unwrap();
                    if let Some(e) = &lp_entry {
                        o.push_logprob(e.clone());
                    }
                    o.insight_token(tok_ref.token_bytes(tok_id));
                    o.push_token(delta.clone());
                    if timings.is_none() {
                        timings = Some(o.timings());
                        seen = o.seen_tokens();
                    }
                }
                if !started_decode {
                    started_decode = true;
                    step_request_guard(&mut rguard, ReqEvent::EvReqPrefillDone, &req_id);
                    state.publish_request(
                        req_num,
                        format!(
                            "{{{},\"timings\":{}}}",
                            req_base("decode", queued_ms),
                            timings.unwrap_or_default().json()
                        ),
                    );
                }
                if lane_mode && lane_profile.borrow().is_none() {
                    *lane_profile.borrow_mut() = state.lanes.profile(idx);
                }
                let now = Instant::now();
                if seen >= 3 && now.duration_since(last_live_pub).as_millis() >= 400 {
                    last_live_pub = now;
                    let rec = if let Some(h) = &live {
                        Some(readout::live_record_json(
                            "decode",
                            &method,
                            h.request_rates().as_ref(),
                            hbm_bytes,
                            h.snapshot().as_deref(),
                        ))
                    } else if lane_mode {
                        let prof = lane_profile.borrow().as_ref().and_then(|h| h.snapshot());
                        let sum = lane_launches.borrow()[r].rates(n_prompt);
                        Some(readout::live_record_json(
                            "decode",
                            &method,
                            sum.as_ref(),
                            hbm_bytes,
                            prof.as_deref(),
                        ))
                    } else {
                        None
                    };
                    if let Some(rec) = rec {
                        let msg = format!(
                            "{{\"type\":\"live\",\"job\":{req_num},\"source\":\"engine\",\"record\":{rec}}}"
                        );
                        state.slot.lock().unwrap().last_live_json = Some(msg.clone());
                        state.hub.publish(msg);
                    }
                }
            }
        };
        let mut on_token = |r: usize, tok_id: i32| {
            let t0 = Instant::now();
            token_out(r, tok_id);
            callback_clock.record(t0.elapsed());
        };
        // One generation `r` on the engine, or in a lane (it joins the lane session here),
        // under the generation's current flag; a lane's end comes with it.
        let mut generate = |r: usize,
                            prompt: &[i32],
                            params: &Qwen3GenParams,
                            images: Option<Vec<crate::vision::PreparedImage>>,
                            on_token: &mut dyn FnMut(usize, i32)|
         -> (
            Result<crate::engine::GenReport, String>,
            Option<Box<LaneDone>>,
        ) {
            let flag = group.flag(r);
            match engine.as_mut() {
                Some(engine) => {
                    // the launch feed goes to the writers of this generation's choices
                    if let Some(h) = &live {
                        let sink_outs: Vec<Arc<Mutex<StreamOut>>> =
                            gen_choices[r].iter().map(|&c| Arc::clone(&outs[c])).collect();
                        let sink_clock = Arc::clone(&feed_clock);
                        h.set_launch_sink(Some(Box::new(move |ev| {
                            let t0 = Instant::now();
                            for o in &sink_outs {
                                o.lock().unwrap().on_event(ev);
                            }
                            sink_clock.lock().unwrap().record(t0.elapsed());
                        })));
                    }
                    // The request's tower inputs go to the engine first; it runs the tower
                    // inside its prefill.
                    let images_set = match images {
                        Some(v) => engine.set_request_images(v),
                        None => Ok(()),
                    }
                    .and_then(|()| engine.set_request_audio(audio.clone()));
                    // a generation with ghost drafts hands its steps' drafts to its tap
                    let with_ghost;
                    let params = match &ghost_taps[r] {
                        Some(tap) => {
                            with_ghost = Qwen3GenParams {
                                ghost: Some(tap.clone()),
                                ..params.clone()
                            };
                            &with_ghost
                        }
                        None => params,
                    };
                    let rep = images_set.and_then(|()| {
                        crate::dfusion::generate_request_with_cancel(
                            dfusion, engine.as_mut(), prompt, params, fusion_request,
                            crate::engine::GenerationCancel::Shared(&flag), &mut |t| on_token(r, t),
                        )
                    });
                    engine.release_vision_embeddings();
                    (rep, None)
                }
                None => {
                    // a lane: tokens and the end come from the lane session
                    let job = LaneJob {
                        id: req_num,
                        prompt: prompt.to_vec(),
                        params: params.clone(),
                        images,
                        audio: (!audio.is_empty()).then(|| audio.clone()),
                        cancel: flag,
                        out: Box::new(|_| {}),
                    };
                    let mut feed = match join_lanes(state, idx, vec![job], None, &|| false) {
                        Ok(f) => f,
                        Err((e, _)) => return (Err(e), None),
                    };
                    loop {
                        match feed.recv() {
                            Some((_, ev @ LaneOut::Token(t))) => {
                                on_token(r, t);
                                on_launch(r, &ev);
                            }
                            Some(
                                (_, ev @ (LaneOut::Started { .. } | LaneOut::PromptCached(_) | LaneOut::PromptRead { .. } | LaneOut::Drafts(_) | LaneOut::Step { .. })),
                            ) => {
                                on_launch(r, &ev)
                            }
                            Some((_, LaneOut::Done(mut d))) => {
                                let rep = std::mem::replace(&mut d.report, Err(String::new()));
                                break (rep, Some(d));
                            }
                            None => break (Err("the lane session ended".to_string()), None),
                        }
                    }
                }
            }
        };
        let mut reports: Vec<Option<Result<crate::engine::GenReport, String>>> =
            (0..runs).map(|_| None).collect();
        match lane_feed.take() {
            // lanes: the generations already joined; their tokens and ends come tagged by
            // generation, and the request goes on once every one delivered its end
            Some(mut feed) => {
                while !group.done() {
                    match feed.recv() {
                        Some((r, ev @ LaneOut::Token(t))) => {
                            on_token(r, t);
                            on_launch(r, &ev);
                        }
                        Some(
                            (r, ev @ (LaneOut::Started { .. } | LaneOut::PromptCached(_) | LaneOut::PromptRead { .. } | LaneOut::Drafts(_) | LaneOut::Step { .. })),
                        ) => {
                            on_launch(r, &ev)
                        }
                        Some((r, LaneOut::Done(mut d))) => {
                            reports[r] = Some(std::mem::replace(&mut d.report, Err(String::new())));
                            lane_done = Some(d);
                            group.run_ended();
                        }
                        None => break,
                    }
                }
            }
            // one generation after the other in the one lane: each later one resumes from the
            // position the engine's prefix table kept for the prompt
            None => {
                for (r, report) in reports.iter_mut().enumerate() {
                    let (rep, _) = generate(r, &prompt_ids, &run_params(r), tower.clone(), &mut on_token);
                    *report = Some(rep);
                    group.run_ended();
                }
            }
        }
        let mut reports: Vec<Result<crate::engine::GenReport, String>> = reports
            .into_iter()
            .map(|r| r.unwrap_or_else(|| Err("the lane session ended".to_string())))
            .collect();
        // A forced end of thinking with room left (one choice, `ch_think_ok`): the reply resumes
        // from the prompt, the tokens kept and the marker, with what is left of its token budget.
        if think.borrow().is_some() {
            let first = std::mem::replace(&mut reports[0], Err(String::new()));
            let resume = match (&first, think_cut.get()) {
                // (a reply the repetition guard cut does not go on)
                (Ok(_), Some(ThinkStep::Close)) if !client_cancelled.get() && loop_cut(0).is_none() => think
                    .borrow()
                    .as_ref()
                    .map(ThinkBudget::remaining)
                    .filter(|&r| r > 0),
                _ => None,
            };
            let joined = match (first, resume) {
                (Ok(rep1), Some(room)) => {
                    // (every entry of the first generation was taken with its token)
                    if let Some(tap) = taps[0].as_ref() {
                        while tap.pop().is_some() {}
                    }
                    let prompt2: Vec<i32> = prompt_ids
                        .iter()
                        .chain(kept.borrow()[0].iter())
                        .copied()
                        .collect();
                    // the answer's penalties count the kept reasoning and the marker as its own
                    let params2 = Qwen3GenParams {
                        max_new: room,
                        pen_carried: kept.borrow()[0].clone(),
                        ..run_params(0)
                    };
                    think_cut.set(None);
                    outs[0].lock().unwrap().resume_thinking(!lane_mode);
                    given.replace(Some(prompt2.clone()));
                    if lane_mode {
                        lane_launches.borrow_mut()[0].resume_after_cut(kept.borrow()[0].len() as u64);
                    }
                    // the readouts of the resumed run number its tokens after the kept ones
                    if let Some(t) = params2.insight.as_ref() {
                        t.set_base(kept.borrow()[0].len() as u64);
                    }
                    let (rep2, done2) =
                        generate(0, &prompt2, &params2, tower.clone(), &mut on_token);
                    if done2.is_some() {
                        lane_done = done2;
                    }
                    rep2.map(|rep2| resumed_report(rep1, rep2))
                }
                (r, _) => r,
            };
            // a reply the thinking budget cut reports the tokens it kept, and ends at its length
            reports[0] = joined.map(|mut rep| {
                if think_cut.get().is_some() || resume.is_some() {
                    // the rest of a launch past the cut was dropped: the rates count the kept
                    // tokens
                    rep.generated_tokens = kept.borrow()[0].clone();
                    set_token_rates(&mut rep);
                }
                if think_cut.get().is_some() {
                    rep.stopped_by_eos = false;
                    rep.stopped_by_cancel = client_cancelled.get();
                }
                rep
            });
        }
        // The parser and repetition guard can both stop inside a multi-token launch.
        // Return and bill only the prefix the same single-token decoder would have seen.
        for (r, report) in reports.iter_mut().enumerate() {
            if !gens[r].parser.stopped() && loop_cut(r).is_none() {
                continue;
            }
            if let Ok(rep) = report {
                rep.generated_tokens = kept.borrow()[r].clone();
                set_token_rates(rep);
            }
        }
        reports
    };
    if let Some(training) = lane_training {
        training.finish(&prompt_ids, &reports);
    }
    for r in 0..runs {
        if let Some(cut) = loop_cut(r) {
            crate::log_behind!(
                "[server] request {req_num} ({req_id}): the repetition guard cut generation {r} at reply token {}: its last {} tokens repeated a {}-token passage ({}; {})",
                cut.at,
                cut.run + cut.period,
                cut.period,
                loop_guard::FLAG,
                loop_cfg.describe()
            );
        }
    }
    if state.cfg.verbose {
        // a lane's tokens reach the callback through the lane's channel, on this thread
        let thread = if engine.is_some() {
            "engine thread"
        } else {
            "request thread (lane)"
        };
        if let Some(line) = callback_clock.line("token callback", thread) {
            crate::log_behind!("[server] request {req_num} ({req_id}): {line}");
        }
        if let Some(line) = feed_clock.lock().unwrap().line("launch feed", thread) {
            crate::log_behind!("[server] request {req_num} ({req_id}): {line}");
        }
    }
    if let Some(h) = &live {
        h.set_launch_sink(None);
    }
    // the tower's own timings of this request (kept apart from the decoder's prefill)
    let (vision_report, prefix_stats, host_tier) = match (engine.as_ref(), lane_done.as_ref()) {
        (Some(e), _) => (
            e.last_vision_report().filter(|_| n_images > 0),
            e.prefix_stats(),
            e.host_tier_facts(),
        ),
        (None, Some(d)) => (
            d.vision.clone().filter(|_| n_images > 0),
            d.prefix,
            d.host_tier,
        ),
        (None, None) => (None, None, None),
    };

    // (before the card can read ahead again)
    let reused = reports.first().and_then(|r| r.as_ref().ok()).map_or(0, |r| r.reused_tokens);
    let turn_ran = state.turn.ran(idx, m.lanes, &prompt_ids, reused, &turn_steer, steer[0].steered());
    if let Some(engine) = engine.take() {
        if engine.is_poisoned() {
            let why = reports
                .iter()
                .find_map(|r| r.as_ref().err().cloned())
                .unwrap_or_else(|| "engine stream drain failed; engine discarded".to_string());
            let full_why = state.dispose_poisoned_engine(engine, why, true);
            drop(_op.take());
            eprintln!(
                "[server] engine '{}' poisoned during request: {full_why}",
                state.models[idx].id
            );
            state.publish_engine_event();
        } else {
            // Return engine cleanly to slot & decrement active counter!
            let mut s = state.slot.lock().unwrap();
            s.engine = Some(engine);
            s.prefix = prefix_stats;
            s.host_tier = host_tier;
            // once this connection is closed, the engine gets its idle time (`AppState::idle_work`)
            s.idle_due = state.host_cache.is_some();
            s.active_requests = s.active_requests.saturating_sub(1);
            s.last_activity = Instant::now();
            drop(s);
            drop(_op.take());
        }
    } else {
        let mut s = state.slot.lock().unwrap();
        s.last_activity = Instant::now();
    }
    drop(turn);
    release_cancel();

    // Flush each decoder's and parser's tail, after any output the last launch left unwritten
    for g in gens.iter_mut() {
        let tail = g.decoder.flush();
        let mut tail_delta = g.parser.feed(&tail);
        tail_delta.append(g.parser.finish());
        for &c in &g.choices {
            outs[c].lock().unwrap().add(tail_delta.clone());
        }
    }
    let (builder, mut resp_builder, first_token_ms, (first_token, last_token)) = {
        let mut o = outs[0].lock().unwrap();
        (o.anth.take(), o.resp.take(), o.first_token_ms(), o.token_times())
    };

    // How the request ends: a generation that failed fails the request (`ch_end`).
    let failed: Vec<&String> = reports.iter().filter_map(|r| r.as_ref().err()).collect();
    if !crate::decisions::ch_end_ok(crate::decisions::ch_end(failed.len() as u64)) {
        use crate::engine::direct_close;
        let e = direct_close::telling(&failed).cloned().unwrap_or_default();
        if direct_close::tells_broken_scores(&e) && !direct_close::tells_of_another(&e) {
            let how = refused_prompts::How {
                last: refused_prompts::own_rows(&prompt_ids, val, |ids| m.tokenizer.decode(ids, false)),
                step: direct_close::refused_rows(&e),
                replied: first_token_ms.is_some(),
                fixed: is_greedy || seed_named,
                own: direct_close::tells_own_scores(&e),
                doubt: direct_close::tells_of_doubt(&e),
            };
            state.refused_prompts.note(&work, &known, how);
        }
        step_request_guard(&mut rguard, ReqEvent::EvReqFail, &req_id);
        debug_assert!(rguard.is_terminal());
        state.publish_request(
            req_num,
            format!(
                "{{{},\"message\":{}}}",
                req_base("error", queued_ms),
                jq(&e)
            ),
        );
        if stream_mode {
            // a response that began ends as failed, in its own sequence (after the events
            // its output already built)
            let mut out = outs[0].lock().unwrap();
            let mut events = String::new();
            if resp_builder.is_some() {
                events.push_str(&out.take_held());
            }
            events.push_str(&stream_fail_events(api, resp_builder.as_mut(), 500, &e));
            out.write(&events);
            if let Some(s) = &sink {
                s.end();
            }
        } else {
            stream.no_retry(direct_close::costs_a_load(&e));
            api.error(stream, 500, "server_error", &e);
        }
        return;
    }
    let reports: Vec<crate::engine::GenReport> =
        reports.into_iter().map(|r| r.unwrap_or_default()).collect();

    // How each generation ended and what the client is told: the verified selection.
    let ends: Vec<(GenEnd, bool, bool)> = gens
        .iter()
        .zip(&reports)
        .enumerate()
        .map(|(r, (g, rep))| {
            let has_calls = !g.parser.tool_calls().is_empty();
            let stop_string = !g.parser.matched_stop().is_empty();
            // a call the parser closed at the end (cut by the length limit or a cancel) never
            // counts as the call limit
            let end = generation_end(
                loop_cut(r).is_some(),
                stop_string,
                g.parser.stopped(),
                g.parser.repaired(),
                rep.stopped_by_eos,
                rep.stopped_by_cancel,
            );
            (end, has_calls, stop_string)
        })
        .collect();
    // the request's lifecycle follows its first generation
    let (end, has_calls, stop_string) = ends[0];
    match end {
        GenEnd::GeCancelled => {
            rguard.cancel();
        }
        GenEnd::GeLength => {
            step_request_guard(&mut rguard, ReqEvent::EvReqFinishLength, &req_id);
        }
        GenEnd::GeEos | GenEnd::GeStopString | GenEnd::GeCallLimit => {
            if !started_decode {
                step_request_guard(&mut rguard, ReqEvent::EvReqPrefillDone, &req_id);
            }
            step_request_guard(&mut rguard, ReqEvent::EvReqFinishStop, &req_id);
        }
    }
    debug_assert!(rguard.is_terminal());
    let rep = &reports[0];
    let parser = &gens[0].parser;
    let finish_reason = finish_reason_name(end, has_calls);
    // the readout's phases are stop / length / cancelled
    let phase = if has_calls && end != GenEnd::GeCancelled {
        "stop"
    } else {
        finish_reason
    };
    let n_gen = rep.generated_tokens.len() as u64;
    if insight_tap.is_some() {
        state.insight_ctx.lock().unwrap().extend(req_num, &rep.generated_tokens);
    }
    // The reply's launches as its feed reported them: the engine's reporter, or (a lane) the
    // lane's launch events of the first generation.
    let mut lane_summary = lane_launches.borrow()[0].summary(rep);
    let mut summary = live
        .as_ref()
        .and_then(|h| h.request_summary())
        .or_else(|| lane_summary.clone());
    // A reply that ended inside its decode (a stop string, the call limit, the repetition guard)
    // counts its steps up to its last kept token, whatever ran after it (#351).
    let ended_inside = parser.stopped() || loop_cut(0).is_some();
    let decode_kept = n_gen.saturating_sub(1);
    let keep = |s: Option<&mut crate::live_report::RequestSummary>| {
        ended_inside && s.is_some_and(|s| readout::keep_launches(s, decode_kept))
    };
    let (lane_covers, summary_covers) = (keep(lane_summary.as_mut()), keep(summary.as_mut()));
    // Launches: the engine's report; an engine whose report carries none is taken at its
    // launch feed; with neither, the count is unknown and left out. A lane's report counts the
    // lane's steps, its feed the launches that committed tokens of the reply (the `aseq`
    // digits): the feed's count goes with the digits.
    let launches = if let Some(s) = lane_summary.as_ref().filter(|_| n_gen > 1) {
        Some(s.launches)
    } else if rep.launches > 0 || n_gen <= 1 {
        Some(rep.launches)
    } else {
        summary.as_ref().map(|s| s.launches)
    };
    // the steps of a reply that ended inside its decode: its kept log's, or (no log covers it)
    // at most one per kept decode token
    let lane_path = lane_summary.is_some() && n_gen > 1;
    let launches = match (ended_inside, lane_path) {
        (false, _) => launches,
        (true, true) if lane_covers => lane_summary.as_ref().map(|s| s.launches),
        (true, false) if summary_covers => summary.as_ref().map(|s| s.launches),
        (true, _) => launches.map(|l| l.min(decode_kept)),
    };
    let timings = Timings {
        prompt_ms: rep.ttft_ms,
        predicted_n: n_gen,
        predicted_ms: rep.decode_ms,
        launches,
        draft_n: rep.drafted,
        draft_n_accepted: rep.draft_accepted,
        shortlist_rows: rep.shortlist_rows,
        full_rows: rep.full_rows,
        // the prompt as reused + prefilled rows
        ..Timings::of_prompt(rep.prompt_tokens as u64, rep.reused_tokens)
    };
    let timings_json = timings.json();

    let profile = live.as_ref().and_then(|h| h.final_snapshot()).or_else(|| {
        // a lane: the card's block as of this reply's end (the reader taken at its first token)
        lane_profile
            .borrow_mut()
            .take()
            .or_else(|| lane_mode.then(|| state.lanes.profile(idx)).flatten())
            .and_then(|h| h.final_snapshot())
    });
    let final_live = format!(
        "{{\"type\":\"live\",\"job\":{req_num},\"final\":true,\"source\":\"engine\",\"record\":{}}}",
        readout::live_record_json(
            "decode",
            &method,
            summary.as_ref(),
            hbm_bytes,
            profile.as_deref(),
        )
    );
    state.slot.lock().unwrap().last_live_json = Some(final_live.clone());
    state.hub.publish(final_live);

    // The generation each choice reads, and what it generated (a greedy request's choices are
    // copies of its one generation, and count as the tokens they return).
    let gen_of = |c: usize| choices::run_of(c, runs);
    let per_run: Vec<u64> = reports
        .iter()
        .map(|r| r.generated_tokens.len() as u64)
        .collect();
    let completion = choices::completion_tokens(&per_run, n_out);
    // usage: the prompt once, the completions of every choice
    let usage = format!(
        "{{\"prompt_tokens\":{},\"completion_tokens\":{completion},\"total_tokens\":{},\
         \"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}",
        rep.prompt_tokens,
        rep.prompt_tokens as u64 + completion,
        timings.cache_n,
    );
    let seed_json = |s: u64| {
        if is_greedy {
            "null".to_string()
        } else {
            s.to_string()
        }
    };
    let return_tokens = val.get("gaudium_return_tokens").and_then(|v| v.as_bool()) == Some(true);
    // The request's details. Times: `queued_ms` request received -> the engine took it
    // (model load, other requests); `reset_ms` the engine took it -> its prefill began
    // (per-request state reset); `prefill_ms` the engine's own prefill clock up to the
    // first token; `ttft_ms` the engine took it -> first token (reset + prefill).
    let mut details = format!(
        "{{\"method\":{},\"engine_method\":{},\"prefill_ms\":{:.2},\"decode_loop_ms\":{:.2},\
         \"queued_ms\":{queued_ms:.2}",
        jq(&method),
        jq(&rep.method),
        rep.ttft_ms,
        rep.decode_ms,
    );
    if let Some(t) = first_token_ms {
        details.push_str(&format!(
            ",\"ttft_ms\":{t:.2},\"reset_ms\":{:.2}",
            (t - rep.ttft_ms).max(0.0)
        ));
    }
    // the number of drafts the reply was made with, in the words of the request field
    if drafter.is_some() {
        details.push_str(&format!(",\"draft_tokens\":{}", jq(&(if uses_spec { drafts } else { DraftTokens::Off }).to_string())));
    }
    if let Some(l) = launches {
        details.push_str(&format!(",\"steps\":{l}"));
        if l > 0 {
            details.push_str(&format!(
                ",\"ms_per_step\":{:.3},\"tok_per_step\":{:.3},\"decode_tok_s\":{:.2}",
                rep.decode_ms / l as f64,
                n_gen.saturating_sub(1) as f64 / l as f64,
                rep.decode_tok_s,
            ));
        }
    }
    // A forced marker and the second prefill cannot be encoded as ordinary
    // decode launches. Never present the last generation's log as the full reply.
    let cut = think_cut.get().is_some() || think.borrow().as_ref().is_some_and(ThinkBudget::forced);
    if let Some(sum) = summary.as_ref().filter(|s| !cut && !s.log.is_empty()) {
        details.push_str(&format!(",\"aseq\":{}", jq(&readout::aseq(&sum.log))));
    }
    if let Some(sec) = readout::spec_section_json(&timings) {
        details.push_str(&format!(",\"spec\":{sec}"));
    }
    if has_calls {
        details.push_str(&format!(",\"tool_calls\":{}", parser.tool_calls().len()));
    }
    // the thinking budget: the reasoning cap, the reasoning tokens kept, and whether the
    // end of thinking was forced
    if let Some(tb) = think.borrow().as_ref() {
        details.push_str(&format!(
            ",\"thinking\":{{\"cap\":{},\"reasoning_tokens\":{},\"forced_close\":{}}}",
            tb.cap(),
            tb.kept(),
            tb.forced()
        ));
    }
    // prefix reuse: rows taken over from the previous request, and how many rows of
    // the prompt equal the one the engine held (a resume point lies below that)
    if prefix_stats.is_some_and(|p| p.slots > 0) {
        // `tier`: where the reused rows came from (device, host, or prefilled: none
        // were reused); `host`: what the host-RAM tier copied for this request
        details.push_str(&format!(
            ",\"prefix\":{{\"hit\":{},\"reused_tokens\":{},\"common_tokens\":{},\"tier\":\"{}\"",
            timings.cache_n > 0,
            timings.cache_n,
            rep.prefix_common,
            readout::tier_name(rep.host_tier.as_ref(), timings.cache_n),
        ));
        if let Some(t) = rep.host_tier.as_ref() {
            details.push_str(&format!(",\"host\":{}", readout::tier_json(t)));
        }
        // `park`: what prefix parking copied on the card for this request
        if let Some(p) = rep.park.as_ref() {
            details.push_str(&format!(",\"park\":{}", readout::park_json(p)));
        }
        details.push('}');
    }
    if n_images > 0 {
        details.push_str(&format!(
            ",\"vision\":{}",
            readout::vision_section_json(
                &media_counts,
                media_host_ms,
                vision_report.as_ref(),
                rep.ttft_ms,
            )
        ));
    }
    // the reply is not whole (with several choices: at least one is not), and who cut it
    if ends.iter().any(|e| e.0 == GenEnd::GeCancelled) {
        details.push_str(&format!(",\"cut\":\"{}\"", entry.cut_by()));
    }
    // the repetition guard cut the reply: where, and at which period
    if let Some(cut) = loop_cut(0) {
        details.push_str(&format!(",\"loop_guard\":{}", cut.json()));
    }
    // `gaudium_return_tokens`: the generated token ids (exactness checks between runs)
    if return_tokens {
        details.push_str(&format!(",\"tokens\":{}", ids_json(&rep.generated_tokens)));
    }
    if n_out > 1 {
        // every choice: its seed (choice `i` equals the request sent alone with that seed and
        // n = 1), what it generated and how it ended, and the prompt rows its generation took
        // over (from the lane that prefilled the prompt, or the position the lane kept)
        let per: Vec<String> = (0..n_out)
            .map(|c| {
                let r = gen_of(c);
                let (e, calls, _) = ends[r];
                let g = &reports[r];
                let mut s = format!(
                    "{{\"index\":{c},\"seed\":{},\"completion_tokens\":{},\"finish_reason\":{},\
                     \"prompt_ms\":{:.2},\"reused_tokens\":{},\"decode_tok_s\":{:.2}",
                    seed_json(choices::choice_seed(seed, r as u64)),
                    g.generated_tokens.len(),
                    jq(finish_reason_name(e, calls)),
                    g.ttft_ms,
                    g.reused_tokens,
                    g.decode_tok_s,
                );
                if g.drafted > 0 {
                    s.push_str(&format!(
                        ",\"draft_n\":{},\"draft_n_accepted\":{}",
                        g.drafted, g.draft_accepted
                    ));
                }
                if let Some(cut) = loop_cut(r) {
                    s.push_str(&format!(",\"loop_guard\":{}", cut.json()));
                }
                if return_tokens {
                    s.push_str(&format!(",\"tokens\":{}", ids_json(&g.generated_tokens)));
                }
                s.push('}');
                s
            })
            .collect();
        details.push_str(&format!(
            ",\"n\":{n_out},\"generations\":{runs},\"choices\":[{}]",
            per.join(",")
        ));
    }
    if !ignored.is_empty() {
        details.push_str(&format!(
            ",\"ignored\":[{}]",
            ignored.iter().map(|i| jq(i)).collect::<Vec<_>>().join(",")
        ));
    }
    details.push_str(&format!(
        ",\"sampling\":{{\"greedy\":{is_greedy},\"temperature\":{temperature:.3},\"top_k\":{top_k},\
         \"top_p\":{top_p:.3},\"min_p\":{min_p:.3},\"seed\":{}}}}}",
        seed_json(seed)
    ));
    state.publish_request(
        req_num,
        format!(
            "{{{},\"timings\":{timings_json},\"details\":{details}}}",
            req_base(phase, queued_ms)
        ),
    );

    // the next turn's opening (`--turn-prefill`): a reply of one choice on a chat-shaped API whose
    // turns the client sends (not a round of the server's own tool loop)
    let turn_offer = n_out == 1
        && rounds.is_none()
        && !matches!(api, Api::Completion { .. });
    if api == Api::Responses {
        // (one choice: the Responses API has no `n`)
        let mut out = outs[0].lock().unwrap();
        let pending = out.take_pending();
        let mut b = resp_builder.unwrap_or_else(|| {
            responses::Builder::new(
                state.responses.head(&req_id).unwrap_or_default(),
                &req_id,
                &model_id,
                created,
                temperature,
                top_p,
            )
        });
        let ending = match end {
            GenEnd::GeCancelled => responses::Ending::Cancelled,
            GenEnd::GeLength => responses::Ending::Incomplete,
            GenEnd::GeEos | GenEnd::GeStopString | GenEnd::GeCallLimit => {
                responses::Ending::Completed
            }
        };
        // reasoning tokens: the reasoning text as the tokenizer counts it
        let reasoning_tokens = if parser.reasoning().is_empty() {
            0
        } else {
            tok_ref.encode(parser.reasoning(), false).len() as u64
        };
        let usage = responses::usage_json(
            rep.prompt_tokens as u64,
            rep.reused_tokens,
            n_gen,
            reasoning_tokens,
        );
        let extra = format!(",\"timings\":{timings_json},\"gaudium\":{details}");
        let mut events = out.take_held() + &b.feed(&pending);
        let (end_events, resp) = end_response(state, &mut b, &req_id, ending, &usage, &extra);
        events.push_str(&end_events);
        if stream_mode {
            out.write(&events);
            if let Some(s) = &sink {
                s.end();
            }
        } else {
            write_json(stream, 200, &resp);
        }
    } else if let Api::Messages { show_thinking, .. } = api {
        // (one choice: the Messages API has no `n`)
        let mut out = outs[0].lock().unwrap();
        let pending = out.take_pending();
        let mut b = builder.unwrap_or_else(|| anthropic::Builder::new(show_thinking));
        if let Some(r) = rounds {
            // one round of several: its blocks so far go out, the loop decides the rest
            let events = out.take_held() + &b.feed(&pending);
            if stream_mode {
                out.write(&events);
            }
            r.builder = Some(b);
            r.end = Some(tool_loop::RoundEnd {
                model: model_id.clone(),
                end,
                calls: parser.tool_calls().to_vec(),
                content: parser.content().to_string(),
                reasoning: parser.reasoning().to_string(),
                stop_sequence: parser.matched_stop().to_string(),
                prompt_tokens: rep.prompt_tokens as u64,
                reused: rep.reused_tokens,
                output_tokens: n_gen,
                timings: timings_json,
                details,
                repaired: parser.repaired(),
                write_failed: out.write_failed,
            });
            return;
        }
        let stop = stop_reason_name(end, has_calls, entry.ended_by_stop());
        let usage = anthropic::usage_json_cached(rep.prompt_tokens as u64, rep.reused_tokens, n_gen);
        let extra = format!(",\"timings\":{timings_json},\"gaudium\":{details}");
        let events = out.take_held() + &b.feed(&pending);
        if stream_mode {
            out.write(&events);
            out.write(&b.finish(stop, parser.matched_stop(), &usage, &extra));
            if let Some(s) = &sink {
                s.end();
            }
        } else {
            b.close();
            let msg = b.message(
                &req_id,
                &model_id,
                stop,
                parser.matched_stop(),
                &usage,
                &extra,
            );
            write_json(stream, 200, &msg);
        }
    } else if let Api::Completion { native } = api {
        // (one choice: the completion endpoints refuse n > 1)
        let mut out = outs[0].lock().unwrap();
        let pending = out.take_pending();
        // the generated text; in a stream, what the chunks before have not carried
        let text = if stream_mode {
            stream_out::plain_text(&pending)
        } else {
            format!("{}{}", parser.reasoning(), parser.content())
        };
        let body = if native {
            // the native shape names how the generation ended
            let stop_type = match finish_reason {
                "length" => "limit",
                "cancelled" => "none",
                _ if stop_string => "word",
                _ => "eos",
            };
            format!(
                "{{\"content\":{},\"id\":{},\"model\":{},\"stop\":true,\"stop_type\":\"{stop_type}\",\
                 \"stopping_word\":{},\"tokens_predicted\":{n_gen},\"tokens_evaluated\":{},\
                 \"tokens_cached\":{},\"truncated\":false,\"usage\":{usage},\"timings\":{timings_json},\
                 \"gaudium\":{details}}}",
                jq(&text),
                jq(&req_id),
                jq(&model_id),
                jq(parser.matched_stop()),
                rep.prompt_tokens,
                timings.cache_n,
            )
        } else {
            let head = if stream_mode {
                out.chunk_head().to_string()
            } else {
                format!(
                    "\"id\":{},\"object\":\"text_completion\",\"created\":{created},\"model\":{}",
                    jq(&req_id),
                    jq(&model_id)
                )
            };
            let lp = out.take_logprobs_json();
            format!(
                "{{{head},\"choices\":[{{\"index\":0,\"text\":{},{lp}\"finish_reason\":{}}}],\
                 \"usage\":{usage},\"timings\":{timings_json},\"gaudium\":{details}}}",
                jq(&text),
                jq(finish_reason),
            )
        };
        if stream_mode {
            // a native stream has no end marker
            let end = if native { "" } else { "data: [DONE]\n\n" };
            out.write(&format!("data: {body}\n\n{end}"));
            if !out.write_failed {
                write_sse_end(stream);
            }
        } else {
            write_json(stream, 200, &body);
        }
    } else if stream_mode {
        // each choice's last chunk with its finish reason; the last of them carries the
        // request's usage, timings and details
        for (c, out) in outs.iter().enumerate() {
            let mut out = out.lock().unwrap();
            let pending = out.take_pending();
            let (e, calls, _) = ends[gen_of(c)];
            let tail = if c + 1 == n_out {
                // the readouts of the last steps: the cores answer within milliseconds of the
                // last token
                let ins = match &insight_tap {
                    Some(t) => {
                        t.wait_idle(std::time::Duration::from_millis(300));
                        // (the readouts follow choice 0, whose writer is `out` itself when the
                        // reply has one choice)
                        if c == 0 {
                            out.take_insight_json()
                        } else {
                            outs[0].lock().unwrap().take_insight_json()
                        }
                    }
                    None => String::new(),
                };
                format!(
                    "{ins},\"usage\":{usage},\"timings\":{timings_json},\"gaudium\":{details}}}\n\ndata: [DONE]\n\n"
                )
            } else {
                "}\n\n".to_string()
            };
            // (the choice's log-probability entries its chunks have not carried)
            let lp = out.take_logprobs_json();
            let chunk = format!(
                "data: {{{},\"choices\":[{{\"index\":{c},\"delta\":{},{lp}\"finish_reason\":{}}}]{tail}",
                out.chunk_head(),
                stream_out::delta_json(&pending),
                jq(finish_reason_name(e, calls)),
            );
            out.write(&chunk);
        }
        if let Some(s) = &sink {
            s.end();
        }
    } else {
        let choices_json: Vec<String> = (0..n_out)
            .map(|c| {
                let g = &gens[gen_of(c)];
                let (e, calls, _) = ends[gen_of(c)];
                // each choice's own log-probability entries (its generation's tap)
                let lp = outs[c].lock().unwrap().take_logprobs_json();
                format!(
                    "{{\"index\":{c},\"message\":{},{lp}\"finish_reason\":{}}}",
                    assistant_message_json(&g.parser),
                    jq(finish_reason_name(e, calls)),
                )
            })
            .collect();
        let resp = format!(
            "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{created},\"model\":{},\
             \"choices\":[{}],\"usage\":{usage},\"timings\":{timings_json},\"gaudium\":{details}}}",
            jq(&req_id),
            jq(&model_id),
            choices_json.join(","),
        );
        write_json(stream, 200, &resp);
    }
    // (several generations run beside or behind each other: their times do not add up to the reply's)
    if runs == 1 {
        let reply = ReplyTimes { taken, first_token, last_token, read_ms: rep.ttft_ms, written_ms: rep.decode_ms };
        if let Some(line) = reply.line(Instant::now()) {
            crate::log_behind!("[server] request {req_num} ({req_id}): {line}");
        }
    }
    if turn_offer {
        // a reply cut by its token limit still goes back in the next turn; a cancelled one may not
        let ended = !crate::decisions::ge_is_cancelled(end);
        let last = given.into_inner().unwrap_or_else(|| prompt_ids.clone());
        turn_prefill::offer(state, idx, val, &gens[0].parser, ended, last, turn_media, params.cache_prompt, turn_steer, turn_ran);
    }
}

