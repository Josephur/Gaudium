//! The OpenAI Responses API (`POST /v1/responses` and the stored-response endpoints) as a
//! translation layer onto the chat pipeline.
//!
//! A Responses request is rewritten into the chat-completions body the chat path takes (input
//! items -> chat messages, `instructions` -> the system turn, function tools, `tool_choice`,
//! `max_output_tokens`, `reasoning.effort`), so rendering, tokenisation, tool calling, reasoning,
//! sampling, budgets and lanes are the chat path's. The output side turns the output parser's
//! deltas into output items (`reasoning`, `message` with `output_text`, `function_call`): the
//! semantic server-sent events while streaming, the same items in the non-streaming response
//! (both come from one [`Builder`], so a stream accumulates to exactly the stored response).
//! Which item is open, when a new one starts and when its closing events are owed follow the
//! verified block lifecycle (`core::tool_calls::BlockTrack`), as on the Messages endpoint.
//!
//! Each top-level request field is in one class (the same rule as the chat endpoint's table):
//! applied, ignored and reported in `gaudium.ignored`, or refused with a 400 that names it when
//! ignoring it would change the reply without a sign (`background`, `conversation`, built-in
//! tools, log probabilities). `text.format` (`json_object`, `json_schema`) becomes the chat
//! `response_format` and a function tool's `strict` stays on it, so both are held to the reply
//! grammar of the chat path (`server::structured`). A field outside the table is reported as
//! unknown, never refused. This is request parsing and an outside wire format (AGENTS.md 3a,
//! second list); the store's bound and accounting are verified (`response_store.rs`).

#[cfg(test)]
use std::sync::Arc;
#[cfg(test)]
use std::time::UNIX_EPOCH;

#[cfg(test)]
use super::anthropic::thinking_signature;
#[cfg(test)]
use super::outparse::Delta;
#[cfg(test)]
use super::response_store::StoredResponse;
use crate::json::JsonValue;

mod messages;
mod output;
mod translate;

#[cfg(test)]
mod tests;

pub use output::{error_json, input_items_page, stream_error, usage_json, Builder, Ending};
pub use translate::translate;

// ============================================================================
// Request fields
// ============================================================================

/// What the translation does with a top-level field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    Applied,
    Ignored(&'static str),
    Refused(&'static str),
}

struct Field {
    name: &'static str,
    class: Class,
    /// Values that change nothing (never reported or refused); `null` changes nothing for all.
    noop: fn(&JsonValue) -> bool,
}

const fn applied(name: &'static str) -> Field {
    Field {
        name,
        class: Class::Applied,
        noop: never,
    }
}

const fn ignored(name: &'static str, why: &'static str, noop: fn(&JsonValue) -> bool) -> Field {
    Field {
        name,
        class: Class::Ignored(why),
        noop,
    }
}

const fn refused(name: &'static str, why: &'static str, noop: fn(&JsonValue) -> bool) -> Field {
    Field {
        name,
        class: Class::Refused(why),
        noop,
    }
}

const END_USER: &str = "not applied: end-user ids are not recorded";

/// The table. One entry per field; a later change moves a field between classes.
const FIELDS: &[Field] = &[
    // the API's own fields the translation applies (nested parts are checked below)
    applied("model"),
    applied("input"),
    applied("instructions"),
    applied("tools"),
    applied("tool_choice"),
    applied("parallel_tool_calls"),
    applied("max_output_tokens"),
    applied("temperature"),
    applied("top_p"),
    applied("stream"),
    applied("store"),
    applied("previous_response_id"),
    applied("reasoning"),
    applied("text"),
    applied("include"),
    applied("metadata"),
    // extensions, as on the chat endpoint
    applied("seed"),
    applied("top_k"),
    applied("min_p"),
    applied("stop"),
    applied("chat_template_kwargs"),
    applied("gaudium_date"),
    applied("reasoning_format"),
    applied("cache_prompt"),
    applied("ignore_eos"),
    applied("coupled"),
    applied("draft_trunc"),
    applied("gaudium_method"),
    applied(super::draft_tokens::FIELD),
    applied(super::fusion::ENABLE_FIELD),
    applied(super::fusion::CATEGORY_FIELD),
    applied("gaudium_a2ui"),
    applied("gaudium_return_tokens"),
    applied("gaudium_loop_guard"),
    // refused: ignoring them changes the reply without a sign
    refused(
        "background",
        "background responses are not supported yet; send background: false and keep the connection open (stream: true sends events as they come)",
        is_false,
    ),
    refused(
        "conversation",
        "conversations are not kept by this server; chain responses with previous_response_id",
        never,
    ),
    refused(
        "prompt",
        "stored prompt templates are not available on this server; send instructions and input",
        never,
    ),
    refused(
        "top_logprobs",
        "token log probabilities are not returned yet",
        is_zero,
    ),
    // ignored and reported
    ignored(
        "truncation",
        "not applied: the input is never truncated; a prompt over the context is refused",
        is_disabled,
    ),
    ignored(
        "max_tool_calls",
        "not applied: no built-in tools run on this server",
        never,
    ),
    ignored("user", END_USER, never),
    ignored("safety_identifier", END_USER, never),
    ignored(
        "prompt_cache_key",
        "not applied: prompt reuse is automatic",
        never,
    ),
    ignored(
        "prompt_cache_retention",
        "not applied: prompt reuse is automatic",
        never,
    ),
    ignored(
        "prompt_cache_options",
        "not applied: prompt reuse is automatic",
        never,
    ),
    ignored("service_tier", "not applied: there is one tier", never),
    ignored(
        "stream_options",
        "not applied: stream events carry no obfuscation",
        never,
    ),
    ignored("context_management", "not applied", never),
    ignored("moderation", "not applied", never),
    ignored(
        "background_options",
        "not applied: background responses are not supported",
        never,
    ),
];

fn never(_: &JsonValue) -> bool {
    false
}

fn is_false(v: &JsonValue) -> bool {
    matches!(v, JsonValue::Bool(false))
}

fn is_zero(v: &JsonValue) -> bool {
    v.as_f64() == Some(0.0)
}

fn is_disabled(v: &JsonValue) -> bool {
    v.as_str() == Some("disabled")
}

/// The built-in tool types of the API. They run on the server; this one runs none yet, so a
/// request that offers one is refused with the type named (server-side tools are #118 / #119: a
/// served built-in tool is taken out of this list where `convert_tools` meets it).
const BUILTIN_TOOLS: &[&str] = &[
    "file_search",
    "web_search",
    "web_search_2025_08_26",
    "web_search_preview",
    "web_search_preview_2025_03_11",
    "computer",
    "computer_use",
    "computer_use_preview",
    "mcp",
    "code_interpreter",
    "image_generation",
    "local_shell",
    "shell",
    "apply_patch",
    "tool_search",
    "programmatic_tool_calling",
];

// ============================================================================
// Translation
// ============================================================================

/// A request this server does not serve: the status, the field it names and the message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    pub status: u16,
    pub param: Option<String>,
    pub message: String,
}

type R<T> = Result<T, Refusal>;

fn refuse<T>(param: &str, message: impl Into<String>) -> R<T> {
    Err(Refusal {
        status: 400,
        param: (!param.is_empty()).then(|| param.to_string()),
        message: message.into(),
    })
}

/// The value as an error shows it, cut to a readable length.
fn short(v: &JsonValue) -> String {
    let s = v.dump();
    match s.char_indices().nth(80) {
        Some((i, _)) => format!("{}...", &s[..i]),
        None => s,
    }
}

fn s(v: &str) -> JsonValue {
    JsonValue::Str(v.to_string())
}

fn obj(pairs: Vec<(&str, JsonValue)>) -> JsonValue {
    JsonValue::Object(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

fn kind(o: &JsonValue) -> &str {
    o.get("type").and_then(JsonValue::as_str).unwrap_or("")
}

fn present<'a>(o: &'a JsonValue, key: &str) -> Option<&'a JsonValue> {
    o.get(key).filter(|v| !matches!(v, JsonValue::Null))
}

fn text_field<'a>(o: &'a JsonValue, key: &str, path: &str) -> R<&'a str> {
    o.get(key).and_then(JsonValue::as_str).map_or_else(
        || {
            refuse(
                &format!("{path}.{key}"),
                format!("{path}.{key}: a string is required"),
            )
        },
        Ok,
    )
}

/// The request context a response carries from its request to its reply and into the store:
/// the request fields the response object echoes, and the conversation's input items.
#[derive(Debug, Clone)]
pub struct Head {
    pub store: bool,
    pub previous_response_id: Option<String>,
    pub instructions: Option<String>,
    pub max_output_tokens: Option<u64>,
    /// The request's tools as it sent them, as one JSON array text. The JSON fields a response
    /// echoes are held as text, like `input`, so that [`Head::size`] counts what they hold.
    pub tools: String,
    /// `tool_choice` as sent (JSON text).
    pub tool_choice: String,
    pub parallel_tool_calls: bool,
    pub reasoning_effort: Option<String>,
    pub reasoning_summary: Option<String>,
    pub text_verbosity: Option<String>,
    /// `text.format` as sent (JSON text), `{"type":"text"}` when not given.
    pub text_format: String,
    /// `metadata` as sent (JSON text).
    pub metadata: String,
    /// Echoed as sent (they are not applied), each value as JSON text.
    pub echo: Vec<(&'static str, String)>,
    /// The conversation's input items as one JSON array: those of the responses it continues,
    /// then its own (held as text while the response runs; the store keeps it so).
    pub input: String,
    /// Where its own input items begin in `input`.
    pub own_from: usize,
    /// Reasoning items carry `encrypted_content` (asked for in `include`, or `store: false`).
    pub encrypted: bool,
}

impl Default for Head {
    fn default() -> Self {
        Self {
            store: false,
            previous_response_id: None,
            instructions: None,
            max_output_tokens: None,
            tools: "[]".to_string(),
            tool_choice: "\"auto\"".to_string(),
            parallel_tool_calls: true,
            reasoning_effort: None,
            reasoning_summary: None,
            text_verbosity: None,
            text_format: "{\"type\":\"text\"}".to_string(),
            metadata: "{}".to_string(),
            echo: Vec::new(),
            input: "[]".to_string(),
            own_from: 0,
            encrypted: false,
        }
    }
}

/// A Responses request as the chat pipeline takes it.
#[derive(Debug)]
pub struct Translated {
    /// The chat-completions body.
    pub chat: JsonValue,
    /// Accepted, not applied.
    pub ignored: Vec<String>,
    pub head: Head,
}

impl Head {
    /// The bytes this context holds, as the in-flight account counts them: the capacity of
    /// every text it holds (every field it keeps from the request is text, none a parsed tree),
    /// the slots of its echo list, and a fixed overhead for the struct itself.
    pub fn size(&self) -> u64 {
        let opt = |o: &Option<String>| o.as_ref().map_or(0, String::capacity);
        let texts = self.input.capacity()
            + self.tools.capacity()
            + self.tool_choice.capacity()
            + self.metadata.capacity()
            + self.text_format.capacity()
            + self.echo.capacity() * std::mem::size_of::<(&'static str, String)>()
            + self.echo.iter().map(|(_, v)| v.capacity()).sum::<usize>()
            + opt(&self.previous_response_id)
            + opt(&self.instructions)
            + opt(&self.reasoning_effort)
            + opt(&self.reasoning_summary)
            + opt(&self.text_verbosity);
        (texts as u64).saturating_add(std::mem::size_of::<Self>() as u64 + 64)
    }

    /// The conversation's input items (parsed from the held text).
    #[cfg(test)]
    pub fn input_items(&self) -> Vec<JsonValue> {
        match crate::json::parse_json(&self.input) {
            Ok(JsonValue::Array(items)) => items,
            _ => Vec::new(),
        }
    }
}

/// Bytes of randomness in a response id (128 bits).
const ID_RANDOM_BYTES: usize = 16;

/// A new response id: `resp_` and 32 hex digits, 128 bits read from the operating system's
/// random source, so that a caller cannot guess the id of another caller's response (an id is
/// what reads, deletes, cancels and continues a stored conversation). The ids of its items
/// carry the same digits. `Err`: the random source cannot be read.
pub fn new_response_id() -> Result<String, String> {
    use std::io::Read;
    let mut b = [0u8; ID_RANDOM_BYTES];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut b))
        .map_err(|e| format!("cannot read /dev/urandom for a response id: {e}"))?;
    let mut id = String::with_capacity(5 + 2 * ID_RANDOM_BYTES);
    id.push_str("resp_");
    for x in b {
        id.push_str(&format!("{x:02x}"));
    }
    Ok(id)
}

/// The id suffix shared by a response's item ids (`msg_<suffix>_<n>`, ...).
fn suffix(id: &str) -> &str {
    id.strip_prefix("resp_").unwrap_or(id)
}
