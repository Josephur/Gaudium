//! Messages API (`POST /v1/messages`, `/v1/messages/count_tokens`) as a translation layer onto
//! the chat pipeline.
//!
//! A Messages request is rewritten into the chat-completions body the chat path takes, so
//! rendering, tokenisation, tool calling, reasoning and sampling are the chat path's. The output
//! side turns the output parser's deltas into content blocks: server-sent events while
//! streaming, the same blocks in the non-streaming body (both come from one [`Builder`], so a
//! stream accumulates to exactly the non-streaming message).
//!
//! Which block is open, when a new one starts and when a stop event is owed follow the verified
//! block lifecycle (`core::tool_calls::BlockTrack`).

#[cfg(test)]
use super::outparse::Delta;
use super::readout::jq;
use crate::base64;
#[cfg(test)]
use crate::json::parse_json;
use crate::json::JsonValue;

mod content;
mod output;
mod translate;

#[cfg(test)]
mod tests;

pub(super) use content::{document_text, has_tool_reference, mcp_result_text};
pub use output::Builder;
pub use translate::{translate, translate_with, Translated};

const SIG_PREFIX: &str = "Gdm1";
/// A per-request header block some clients put first in the system prompt; it changes every
/// request, so it is dropped.
const BILLING: &str = "x-anthropic-billing-header:";

type R<T> = Result<T, String>;

fn bad<T>(m: impl Into<String>) -> R<T> {
    Err(m.into())
}

fn at(path: &str, i: usize) -> String {
    format!("{path}.{i}")
}

fn s(v: &str) -> JsonValue {
    JsonValue::Str(v.to_string())
}

fn obj(pairs: Vec<(&str, JsonValue)>) -> JsonValue {
    JsonValue::Object(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

fn text_of<'a>(o: &'a JsonValue, key: &str, path: &str) -> R<&'a str> {
    match o.get(key).and_then(JsonValue::as_str) {
        Some(v) => Ok(v),
        None => bad(format!("{path}.{key}: Field required (a string)")),
    }
}

fn kind(o: &JsonValue) -> &str {
    o.get("type").and_then(JsonValue::as_str).unwrap_or("")
}

/// The smallest `thinking.budget_tokens` the Messages API accepts.
const MIN_THINKING_BUDGET: u64 = 1024;

fn present(o: &JsonValue, key: &str) -> Option<JsonValue> {
    o.get(key)
        .filter(|v| !matches!(v, JsonValue::Null))
        .cloned()
}



/// The opaque thinking signature: it carries the reasoning text, so a thinking block sent back
/// with its text omitted still re-renders the turn exactly.
pub fn thinking_signature(reasoning: &str) -> String {
    format!("{SIG_PREFIX}{}", base64::encode(reasoning.as_bytes()))
}

/// The reasoning a signature of ours carries (`None`: not one of ours).
pub fn signature_reasoning(signature: &str) -> Option<String> {
    let body = signature.strip_prefix(SIG_PREFIX)?;
    String::from_utf8(base64::decode(body)?).ok()
}

/// `call_X` -> `toolu_X`.
pub fn tool_use_id(call_id: &str) -> String {
    format!("toolu_{}", call_id.strip_prefix("call_").unwrap_or(call_id))
}

/// `call_X` -> `mcptoolu_X`: the id of a call the server runs itself (an MCP tool).
pub fn server_tool_use_id(call_id: &str) -> String {
    format!(
        "mcptoolu_{}",
        call_id.strip_prefix("call_").unwrap_or(call_id)
    )
}

/// The error type of an HTTP status.
pub fn error_type(status: u16) -> &'static str {
    match status {
        400 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        503 | 529 => "overloaded_error",
        s if s >= 500 => "api_error",
        _ => "invalid_request_error",
    }
}

/// `{"type":"error","error":{"type","message"}}`.
pub fn error_json(status: u16, message: &str) -> String {
    format!(
        "{{\"type\":\"error\",\"error\":{{\"type\":{},\"message\":{}}}}}",
        jq(error_type(status)),
        jq(message)
    )
}

/// `event: <name>\ndata: <json>\n\n`.
pub fn sse(event: &str, data: &str) -> String {
    format!("event: {event}\ndata: {data}\n\n")
}

/// Input / output token counts in the Messages shape.
pub fn usage_json(input_tokens: u64, output_tokens: u64) -> String {
    usage_json_cached(input_tokens, 0, output_tokens)
}

/// The usage of a request whose prompt of `prompt_tokens` took `reused` tokens over from the
/// request before it (prefix reuse): those are reported as read from the cache, the rest as
/// input.
pub fn usage_json_cached(prompt_tokens: u64, reused: u64, output_tokens: u64) -> String {
    usage_json_parts(
        crate::decisions::pc_prefill_rows(prompt_tokens, reused),
        crate::decisions::pc_reused_rows(prompt_tokens, reused),
        output_tokens,
    )
}

/// The usage of the given input (prefilled), cache-read (reused) and output token counts (a
/// reply over several generation rounds reports the sums of its rounds).
pub fn usage_json_parts(input_tokens: u64, cache_read: u64, output_tokens: u64) -> String {
    format!(
        "{{\"input_tokens\":{input_tokens},\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":{cache_read},\"output_tokens\":{output_tokens}}}"
    )
}
