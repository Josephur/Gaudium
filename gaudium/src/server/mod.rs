//! Zero-dependency OpenAI-compatible HTTP/SSE + Gaudium Web UI server.
//!
//! Serves:
//! - Gaudium Web UI static assets (`GET /`, `/sw.js`, `/css/*`, `/js/*`, `/img/*`, `/vendor/*`)
//! - OpenAI-compatible chat & model endpoints (`/v1/models`, `/v1/chat/completions`, `/props`,
//!   `/health`, `/tokenize`, `/detokenize`, `/slots`, `/models/load`, `/models/unload`)
//! - Plain text completions without a chat template (`/v1/completions`, `/completions` in the
//!   OpenAI text-completion shape, `/completion` in the native shape; see `completion.rs`)
//! - The OpenAI Responses API (`POST /v1/responses`; stored responses at `GET` / `DELETE
//!   /v1/responses/{id}`, `GET /v1/responses/{id}/input_items`, `POST /v1/responses/{id}/cancel`;
//!   input token counting at `POST /v1/responses/input_tokens`; see `responses.rs`,
//!   `response_store.rs`)
//! - The model list as server-sent events for a model picker (`/models/sse`)
//! - Gaudium UI telemetry & card-lifecycle endpoints (`/gaudium/ui`, `/gaudium/engine`,
//!   `/gaudium/live`, `/gaudium/events`, `/gaudium/count_tokens`, `/v1/chat/completions/control`)
//! - The streamed replies still running (`/v1/streams/lookup`) and, with `--debug-endpoints`,
//!   the recent requests (`/gaudium/requests`); see `requests.rs`
//! - A2UI interfaces as a per-request option (`--a2ui`, the request field `gaudium_a2ui`,
//!   `/gaudium/a2ui`, instructions hot-reloaded from `--a2ui-prompt <file>`; see `a2ui.rs`)
//! - The MCP proxy for the Web UI's MCP servers (`--mcp-proxy`, `/cors-proxy`, `/gaudium/proxy`;
//!   see `proxy.rs`), which also carries the Messages MCP connector (`mcp_servers`: the server
//!   runs those tools itself over several generation rounds; see `tool_loop.rs`, `mcp_client.rs`)
//! - The Files API in the OpenAI and the Messages-API shapes (`/v1/files`, `--files-dir`), and
//!   `file_id` sources in chat and Messages requests; see `files.rs` and `file_store.rs`
//!
//! HTTP and HTTPS share the port (`--tls-cert`, `--tls-key`; see `conn.rs`): the first byte of a
//! connection says which of the two the client speaks. With HTTPS served, a plain-HTTP request is
//! answered or sent to HTTPS as `--tls-http` says (`gaudium/decisions/src/tls_listener.rs`, `ls_plain_act`),
//! and responses over TLS carry Strict-Transport-Security (`--hsts-max-age`).
//!
//! Single-card safety & decision crate invariants:
//! - Uses `core::lifecycle::can_switch_resident_model` before switching resident models or parking.
//! - Uses `core::lifecycle::RequestGuard` and `core::budget::SequenceBudget` per request.
//! - Supports `--lazy` startup and `--idle-park` automatic card release so `/dev/accel/accel0` is
//!   only held while actively serving or within the idle window.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::core::budget::SequenceBudget;
use crate::core::card_share::{idle_releases, IdleFacts, IdleLimits};
use crate::core::think_budget::{ThinkBudget, ThinkStep};
use crate::core::effort::EffortLevels;
use crate::core::lifecycle::{can_switch_resident_model, is_backend_card_released, RequestGuard};
use crate::core::tool_calls::{finish_reason_name, generation_end, stop_reason_name, GenEnd};
use crate::core::vision::{drafter_runs_with_vision, planned_image_tokens, MediaLimits};
use crate::engine::qwen3::{Qwen3Config, Qwen3GenParams, KV_CHUNK};
use crate::engine::{GenEngine, LaneDone, LaneJob, LaneOut};
use crate::json::{self, JsonValue};
use crate::model_spec::{ModelFamily, ModelSpec, SamplerDefaults};
use crate::model_text::ModelText;
use crate::tokenizer::{StreamDecoder, Tokenizer};
use crate::decisions::{BackendState, CsState, ReqEvent};
use crate::vision::media::{DecodePass, MediaCounts, RequestMedia, VisionServe, NEVER_GONE};
use crate::vision::VisionSpec;

mod a2ui;
mod callback_clock;
mod card_queue;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use direct::check_q4_choice;
pub use direct::check_routed_options;
pub use card_queue::{CardLane, CardQueueConfig, Control as CardControl};
pub(crate) use card_queue::{device_state as card_state, DevState as CardState};
mod anthropic;
pub mod batches;
mod audio_in;
mod documents;
pub mod draft_tokens;
mod chat;
mod chat_fields;
mod choices;
pub use choices::{DEFAULT_MAX_CHOICES, MAX_CHOICES};
mod completion;
mod conn;
mod ctx_budget;
mod embeddings;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod images;
pub mod fault_exit;
pub mod file_store;
mod files;
pub(crate) use files::rfc3339;
mod http_head;
mod insight;
mod weight_control;
mod ghost;
mod jinja;
mod lane_launches;
mod first_load;
mod ui_page;
mod load_origin;
mod lanes;
pub mod loop_guard;
mod mcp_client;
mod multipart;
mod outparse;
mod turn_prefill;
mod typed_markers;
mod penalty_fields;
mod sampling_fields;
mod proxy;
mod fusion;
mod direct;
mod context;
mod room;
mod setup;
mod formats;
mod registry;
pub use direct::{
    complete_direct_selection, run_alias_server, run_direct_server, run_dspine_server,
    run_managed_server_with_defaults, run_routed_server, run_routed_server_with_defaults,
    DirectAliases, DirectDefaults,
};
pub use registry::{managed as registry_managed, require_model_alias};
mod media_lease;
mod readout;
mod requests;
mod routes;
mod refused_prompts;
mod response_store;
pub mod telemetry;
mod responses;
mod structured;
mod stream_out;
mod tool_loop;

use chat::{ChatPrompt, ChatTemplate};


mod admission;
mod handlers;
mod http_io;
mod lifecycle;
mod prompt_fmt;
mod prompt_prep;
mod prompt_run;
mod shutdown;
mod state;
mod status;
mod turn_queue;
mod wait_stages;

use conn::Conn;
pub use http_head::{HeadLimits, DEFAULT_HTTP_MAX_HEADERS, DEFAULT_HTTP_MAX_HEADER_KB};
use http_head::RequestError;
pub use proxy::ProxyOptions;
pub use response_store::{StoreLimits as ResponseStoreLimits, DEFAULT_ENTRIES as DEFAULT_RESPONSE_STORE_ENTRIES, DEFAULT_MIB as DEFAULT_RESPONSE_STORE_MIB};
use outparse::{Delta, OutputFormat, OutputParser};
use readout::{DrafterFacts, RunFacts, Timings};
use stream_out::{ChunkForm, LpEntry, SseSink, StreamOut};


pub use state::{DEFAULT_HSTS_MAX_AGE, hsts_max_age_for, DEFAULT_VISION_MAX_PATCHES, DEFAULT_VISION_MAX_TOKENS, DEFAULT_AUDIO_MAX_TOKENS, ModelSpecEntry, ServerConfig, MAX_SWITCH_HOLD_SECS, ModelRunOptions};
use state::{MAX_REQUEST_BODY_BYTES, CANCEL_REPLY_WAIT, OWN_MTP_DRAFT_VOCAB, RegisteredModel, sampler_defaults_for_model, Lifecycle, EngineSlot, EventHub, AppState};
use admission::{host_cache_of, planned_drafter_of, planned_widths, check_draft_k_target, check_startup_drafters, check_draft_format_of, cards_of, stage_cards_of, check_model_cards, switch_hold_of, embed_settings_of, lanes_of, planned_moe_routed, effort_override, jq_list, input_modalities_json, template_family, served_max_ctx, resolved_lanes, engine_runs_tower, vision_plan_of, vision_serve_of, engine_config_of, launch_checks_with, Refusals, serves_several_models};
#[cfg(test)]
use admission::{check_draft_format, copying_cards, CopyMemory, check_second_drafter, launch_checks};
pub use shutdown::run_server;
use shutdown::run_server_with;
use http_io::{HttpRequest, read_http_request, write_response_with_body, write_response, write_json, health, write_error, write_param_error, write_sse_headers, write_sse_chunk, write_sse_end, Credential, credential, check_auth, handle_connection, write_https_redirect, drain_refused};
use turn_queue::{TurnLimits, TurnQueue, ResidentState, WaitTicket, drive_lanes};
use handlers::{handle_events_sse, MODEL_CREATED, MODEL_CREATED_AT, api_of, models_page_of, models_page_json, handle_models_sse, CARD_WAIT_NOTICE, SSE_HEARTBEAT_MS, handle_streams_lookup, handle_patch_control, handle_engine_action, handle_model_load, handle_tokenize, handle_insight_passage, handle_detokenize, handle_count_tokens, handle_chat_control, handle_chat_completions, handle_messages, handle_messages_count, handle_responses, handle_responses_count, handle_stored_response, handle_apply_template, handle_completions, handle_static_ui};
use prompt_prep::{THINK_RESUME_CARRIES_PENALTIES, THINK_RESUME_CARRIES_GRAMMAR, think_marker_banned, THINK_RESUME_PER_CHOICE, CancelEntry, Api, CancelSlot, end_response, stream_fail_events, prepare_prompt, render_prompt, tokenize_prompt_with_media, ids_with_media, expand_documents, DocShape, forward_controls, resumed_report, set_token_rates, LaneEvents, join_lanes, refuse, run_chat};
use prompt_run::{PreparedPrompt, run_prompt};
use wait_stages::{ReplyTimes, Stage, WaitStages};
pub use prompt_fmt::{build_gemma4_chat_prompt, build_chat_prompt, OneTurnTemplate, apply_chat_template, parse_model_arg};
pub(crate) use prompt_fmt::render_messages;
use prompt_fmt::{assistant_message_json, logprob_request, LpSrc, logprob_entry, build_model_chat_prompt, builtin_format, ids_json, jq, dir_name, percent_decode, parse_query};

#[cfg(test)]
use admission::{draft_step_of, own_mtp_width, planned_method, served_lanes, served_lanes_with_opts, widths_with_lookup, widths_within_block};
#[cfg(test)]
use handlers::{models_sse, resolve_static_rel, safe_join, InFlight};
#[cfg(test)]
use http_io::{https_location, key_matches};
#[cfg(test)]
use prompt_fmt::requested_thinking;
#[cfg(test)]
use prompt_prep::{expand_control_segments, tokenize_prompt, untaken};
#[cfg(test)]
use shutdown::{accept_requests, shut_down, start_tls};
#[cfg(test)]
use state::sampler_defaults_from_generation_config;
#[cfg(test)]
use turn_queue::{next_turn, next_turn_with_hold, TurnWaiter};

/// Says in the server's log which build runs, before anything is checked or loaded, so that a start
/// that fails names its executable too. Every way into a server calls it, and the first call speaks.
/// The page shows the same text in the engine dialog.
fn say_build() {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| eprintln!("[server] gaudium {}", crate::version()));
}

fn observation_page(state: Option<&AppState>, req: &HttpRequest, stream: &mut Conn) {
    let param = |key: &str| req.query.get(key).map(String::as_str);
    match crate::observatory::snapshot(
        param("since"), param("limit"), param("stream"),
        param("view"), param("layer"), param("run"),
    ) {
        Ok(mut json) => {
            if let Some(prefix) = state.and_then(|s| s.prefix_status(None)) {
                json.pop();
                json.push_str(&format!(",\"prefix_cache\":{prefix}}}"));
            }
            write_json(stream, 200, &json);
        }
        Err(msg) => write_error(stream, 400, "invalid_request_error", msg),
    }
}

/// Read the bounded request and apply the listener policy before route authorization.
fn incoming(cfg: &ServerConfig, tls: bool, stream: &mut Conn, loopback: bool) -> Option<HttpRequest> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let req = match read_http_request(stream, cfg.http_head) {
        Ok(Some(r)) => r,
        Ok(None) => return None,
        Err(e) => {
            write_error(stream, e.status, "invalid_request_error", &e.msg);
            drain_refused(stream);
            return None;
        }
    };
    let _ = stream.set_read_timeout(None);
    if !crate::core::listener::request_served(
        stream.protocol(),
        tls,
        cfg.tls_http,
        loopback,
    ) {
        write_https_redirect(stream, &req);
        return None;
    }

    if req.method == "OPTIONS" {
        write_response(stream, 204, "No Content", "text/plain", &[]);
        return None;
    }

    Some(req)
}

/// `loopback`: the client connected over this machine's loopback interface.
fn handle_request(state: Arc<AppState>, mut stream: Conn, loopback: bool) {
    let Some(req) = incoming(&state.cfg, state.tls.is_some(), &mut stream, loopback) else { return };
    // (an event stream has no end of its own)
    let endless = req.method == "GET" && matches!(req.path.as_str(), "/gaudium/events" | "/models/sse" | "/cors-proxy");
    let _answering = (!endless).then(|| state.fault_exit.answering());

    // Which routes need the API key: the route table (`routes.rs`) and the verified gate
    // (`gaudium/decisions/src/route_auth.rs`). Closed by default: a route the table does not list needs it.
    let key_ok = check_auth(&state.cfg, &req);
    if state.fault_exit.stopping().is_some() && !matches!(req.path.as_str(), "/health" | "/v1/health") {
        api_of(&req).error(&mut stream, 503, "server_error", fault_exit::STOPS);
        return;
    }

    if !routes::admits(&req.method, &req.path, state.cfg.api_key.is_some(), key_ok) {
        write_error(
            &mut stream,
            401,
            "authentication_error",
            "invalid or missing API key",
        );
        return;
    }

    match (req.method.as_str(), req.path.as_str()) {
        // every method: the proxy answers the ones it does not forward itself
        (_, "/cors-proxy") => {
            state.proxy.handle(&req, key_ok, &mut stream);
        }
        ("GET", "/gaudium/proxy") => {
            write_json(&mut stream, 200, &state.proxy.status_json());
        }
        ("GET", "/health") | ("GET", "/v1/health") => {
            let stopping = state.fault_exit.stopping().map(|since| (since, state.waits()));
            // (a server that stops waits for no lock here)
            let (closed, failed) = if stopping.is_some() {
                (false, false)
            } else {
                let slot = state.slot.lock().unwrap_or_else(|p| p.into_inner());
                (slot.teardown_failed.is_some(), slot.worker_failed())
            };
            let (status, json) = health(closed, failed, stopping);
            write_json(&mut stream, status, &json);
        }
        ("GET", "/props") => {
            let model_q = req.query.get("model").map(|s| s.as_str());
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            if let Some(entry) = model_q.and_then(|id| state.images.as_ref()?.entry(id)) {
                return write_json(&mut stream, 200, &entry);
            }
            let idx = state.find_model(model_q);
            let json = state.props_json(idx, model_q.is_none());
            write_json(&mut stream, 200, &json);
        }
        ("GET", "/v1/models") | ("GET", "/models") => match models_page_of(&state, &req) {
            Ok(page) => write_json(&mut stream, 200, &models_page_json(&state, &page)),
            Err(msg) => api_of(&req).error(&mut stream, 400, "invalid_request_error", &msg),
        },
        ("GET", p) if p.starts_with("/v1/models/") => {
            let id = &p["/v1/models/".len()..];
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            if let Some(entry) = state.images.as_ref().and_then(|images| images.entry(id)) {
                return write_json(&mut stream, 200, &entry);
            }
            match state.model_named(id) {
                Some(idx) => write_json(&mut stream, 200, &state.model_entry_json(idx)),
                None => api_of(&req).error(
                    &mut stream,
                    404,
                    "not_found_error",
                    &format!("model {id:?} is not served here"),
                ),
            }
        }
        ("GET", "/models/sse") => handle_models_sse(&state, &mut stream),
        ("POST", "/models/load") => handle_model_load(&state, &req, &mut stream, true),
        ("POST", "/models/unload") => handle_model_load(&state, &req, &mut stream, false),
        ("GET", "/gaudium/ui") => {
            // `llama` is the path of a second, legacy Web UI; this server serves none
            let body = format!(
                "{{\"root\":\"gaudium\",\"gaudium\":\"/\",\"llama\":null,\"events\":true,\"files\":{}}}",
                if state.cfg.ui_dir.is_some() { 1 } else { 0 }
            );
            write_json(&mut stream, 200, &body);
        }
        ("GET", "/gaudium/a2ui") => {
            write_json(
                &mut stream,
                200,
                &a2ui::capabilities_json(state.cfg.a2ui, true),
            );
        }
        ("GET", "/gaudium/insight/passage") => handle_insight_passage(&state, &req, &mut stream),
        ("GET", "/gaudium/engine") => {
            write_json(&mut stream, 200, &state.engine_status_json(false));
        }
        ("POST", "/gaudium/engine") => handle_engine_action(&state, &req, loopback, &mut stream),
        ("GET", "/gaudium/dfusion") => fusion::handle(&state, &req, loopback, &mut stream),
        ("POST", "/gaudium/dfusion") => fusion::handle(&state, &req, loopback, &mut stream),
        ("POST", "/gaudium/patch") => handle_patch_control(&state, &req, &mut stream),
        ("GET", "/gaudium/observatory") => observation_page(Some(&state), &req, &mut stream),
        ("GET", "/gaudium/waterfall") => {
            let since = req.query.get("since").and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
            let w = crate::synapse::waterfall::snapshot(since);
            write_json(&mut stream, 200, &readout::waterfall_json(&w, None));
        }
        ("GET", "/gaudium/live") => {
            write_json(&mut stream, 200, &state.live_snapshot_json());
        }
        ("GET", "/gaudium/events") => handle_events_sse(&state, &mut stream),
        ("GET", "/slots") => {
            write_json(&mut stream, 200, &state.slots_json());
        }
        ("GET", "/gaudium/requests") => {
            if state.cfg.debug_endpoints {
                write_json(&mut stream, 200, &state.recent.list_json());
            } else {
                write_error(
                    &mut stream,
                    404,
                    "not_found_error",
                    "debug endpoints are off: start the server with --debug-endpoints",
                );
            }
        }
        ("POST", "/v1/streams/lookup") => handle_streams_lookup(&state, &req, &mut stream),
        ("POST", "/tokenize") => handle_tokenize(&state, &req, &mut stream),
        ("POST", "/detokenize") => handle_detokenize(&state, &req, &mut stream),
        ("POST", "/gaudium/count_tokens") => handle_count_tokens(&state, &req, &mut stream),
        ("POST", "/v1/chat/completions/control") => handle_chat_control(&state, &req, &mut stream),
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
            handle_chat_completions(&state, &req, &mut stream);
        }
        ("POST", "/v1/images/generations") | ("POST", "/v1/images/edits") => {
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            if let Some(images) = &state.images {
                return images.render(Some(&state), &req, &mut stream);
            }
            write_error(&mut stream, 404, "not_found_error", "this server has no image generator");
        }
        ("POST", "/v1/embeddings") | ("POST", "/embeddings") => {
            embeddings::handle_embeddings(&state, &req, &mut stream);
        }
        ("POST", "/v1/messages") => handle_messages(&state, &req, &mut stream),
        ("POST", "/completion") => handle_completions(&state, &req, &mut stream, true),
        ("POST", "/completions") | ("POST", "/v1/completions") => {
            handle_completions(&state, &req, &mut stream, false);
        }
        ("GET", "/completion") | ("GET", "/completions") | ("GET", "/v1/completions") => {
            write_error(
                &mut stream,
                405,
                "invalid_request_error",
                &format!("{} takes POST with a JSON body holding a 'prompt'", req.path),
            );
        }
        ("POST", "/v1/files") => files::handle_upload(&state, &req, &mut stream),
        ("GET", "/v1/files") => files::handle_list(&state, &req, &mut stream),
        ("GET", p) if p.starts_with("/v1/files/") => files::handle_file(&state, &req, &mut stream),
        ("DELETE", p) if p.starts_with("/v1/files/") => {
            files::handle_file(&state, &req, &mut stream)
        }
        ("POST", "/v1/messages/count_tokens") => handle_messages_count(&state, &req, &mut stream),
        ("POST", "/v1/messages/batches") => batches::handle(&state, &req, &mut stream),
        ("GET", "/v1/messages/batches") => batches::handle(&state, &req, &mut stream),
        ("GET", p) if p.starts_with("/v1/messages/batches/") => batches::handle(&state, &req, &mut stream),
        ("POST", p) if p.starts_with("/v1/messages/batches/") => {
            batches::handle(&state, &req, &mut stream)
        }
        ("DELETE", p) if p.starts_with("/v1/messages/batches/") => {
            batches::handle(&state, &req, &mut stream)
        }
        ("POST", "/v1/batches") => batches::handle(&state, &req, &mut stream),
        ("GET", "/v1/batches") => batches::handle(&state, &req, &mut stream),
        ("GET", p) if p.starts_with("/v1/batches/") => batches::handle(&state, &req, &mut stream),
        ("POST", p) if p.starts_with("/v1/batches/") => batches::handle(&state, &req, &mut stream),
        ("POST", "/v1/responses") => handle_responses(&state, &req, &mut stream),
        ("POST", "/v1/responses/input_tokens") => handle_responses_count(&state, &req, &mut stream),
        ("GET", p) if p.starts_with("/v1/responses/") => {
            handle_stored_response(&state, "GET", &p["/v1/responses/".len()..], &req, &mut stream);
        }
        ("DELETE", p) if p.starts_with("/v1/responses/") => {
            handle_stored_response(&state, "DELETE", &p["/v1/responses/".len()..], &req, &mut stream);
        }
        ("POST", p) if p.starts_with("/v1/responses/") => {
            handle_stored_response(&state, "POST", &p["/v1/responses/".len()..], &req, &mut stream);
        }
        ("POST", "/apply-template") => handle_apply_template(&state, &req, &mut stream),
        ("GET", _) => handle_static_ui(&state, &req.path, &mut stream, true),
        ("HEAD", _) => handle_static_ui(&state, &req.path, &mut stream, false),
        _ => write_error(
            &mut stream,
            404,
            "not_found_error",
            &format!("unknown endpoint {} {}", req.method, req.path),
        ),
    }
}


/// Helper to keep unused import warning clean when tests build cleanly.
#[allow(dead_code)]
fn _keep_btree(_: BTreeMap<String, String>) {}

#[cfg(test)]
mod http_tests;

/// Runs the process of a test of the panic guard, if `arg` names one.
#[cfg(all(test, any(feature = "rattle-trial", not(feature = "openrattle-native")), target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn panic_peer(arg: &str) {
    http_tests::panics::peer(arg);
}


#[cfg(test)]
mod mod_tests;
