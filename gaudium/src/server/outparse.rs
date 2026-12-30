//! Streaming output parser: generated text -> reasoning, content and tool calls.
//!
//! 1. Stop strings (`stop`): matched on the raw generated text; text that could still become a
//!    stop string is held back; the match and everything after it are dropped.
//! 2. Reasoning: text between the family's reasoning tags goes to `reasoning`, the rest to
//!    `content`. A request whose prompt ends inside the opening tag starts in reasoning.
//!    Whitespace around the tags is trimmed, as the chat template trims it when the turn is
//!    rendered back.
//! 3. Tool calls (when the request has tools), streamed as fragments: the call's header
//!    `{index, id, name}` as soon as the name is complete, then its `arguments` JSON text piece by
//!    piece. The concatenated fragments equal [`ToolCall::arguments`] of the finished call. Three
//!    forms are read:
//!    - parameter blocks,
//!      `<tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n...</function>\n</tool_call>`:
//!      string-typed parameters stream character by character (one leading and one trailing
//!      newline are dropped, exactly what the template adds when it renders the call back),
//!      other parameters arrive whole at `</parameter>`, typed by the tool's JSON schema;
//!    - a JSON object, `<tool_call>\n{"name": NAME, "arguments": {...}}\n</tool_call>`, read
//!      when its closing tag arrives;
//!    - the call form `<open>NAME{key:value,...}<close>` of a model whose
//!      `tokenizer_config.json` carries a `response_template` (unquoted keys, strings between
//!      the template's delimiters, bare numbers / true / false / null, nested `{}` and `[]`),
//!      transcribed to JSON as it arrives.
//!
//!    A block that turns out not to be a call is given back as content. A call cut by the end of
//!    generation is closed and kept (its header was already streamed).

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::core::tool_calls::CallStream;
#[cfg(all(test, feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
use crate::json::parse_json;
use crate::json::{escape_json_into, JsonValue};
use crate::decisions::MbState;

mod blocks;
mod calls;
mod format;
mod muse_glimmer;
mod parser;
#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
mod rattle;
mod scan;
mod steps;

pub use format::{CallStyle, OutputFormat};

use scan::Words;
use steps::Balance;

const FN_OPEN: &str = "<function=";
const FN_CLOSE: &str = "</function>";
const P_OPEN: &str = "<parameter=";
const P_CLOSE: &str = "</parameter>";

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// JSON object text.
    pub arguments: String,
}

/// One streamed fragment of a tool call; `header` marks the first fragment of the call (id and
/// name).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolDelta {
    pub index: usize,
    pub header: bool,
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Delta {
    pub reasoning: String,
    pub content: String,
    /// Calls completed in this delta (whole).
    pub tool_calls: Vec<ToolCall>,
    /// Streamed fragments.
    pub tool_deltas: Vec<ToolDelta>,
}

impl Delta {
    pub fn is_empty(&self) -> bool {
        self.reasoning.is_empty()
            && self.content.is_empty()
            && self.tool_calls.is_empty()
            && self.tool_deltas.is_empty()
    }

    pub fn append(&mut self, o: Delta) {
        self.reasoning.push_str(&o.reasoning);
        self.content.push_str(&o.content);
        self.tool_calls.extend(o.tool_calls);
        for x in o.tool_deltas {
            self.push_tool_delta(x);
        }
    }

    /// Adds a fragment, joining it to the previous fragment of the same call.
    pub fn push_tool_delta(&mut self, x: ToolDelta) {
        match self.tool_deltas.last_mut() {
            Some(last) if last.index == x.index && !x.header => {
                last.arguments.push_str(&x.arguments)
            }
            _ => self.tool_deltas.push(x),
        }
    }
}

fn is_ws(c: u8) -> bool {
    matches!(c, b' ' | b'\n' | b'\r' | b'\t')
}

fn ws_prefix_len(s: &str) -> usize {
    s.bytes().take_while(|c| is_ws(*c)).count()
}

fn ws_suffix_start(s: &str) -> usize {
    s.len() - s.bytes().rev().take_while(|c| is_ws(*c)).count()
}

fn trim_one_newline(v: &str) -> &str {
    let v = v.strip_prefix('\n').unwrap_or(v);
    v.strip_suffix('\n').unwrap_or(v)
}

fn jesc(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 8);
    escape_json_into(&mut o, s);
    o
}

fn jstr(s: &str) -> String {
    format!("\"{}\"", jesc(s))
}

/// `call_<24 letters and digits>`.
fn random_call_id() -> String {
    static STATE: AtomicU64 = AtomicU64::new(0);
    const ALNUM: &[u8; 62] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    let next = || {
        // splitmix64 over a counter seeded with the clock
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0x9e37_79b9, |d| d.as_nanos() as u64);
        let _ = STATE.compare_exchange(0, seed | 1, Ordering::Relaxed, Ordering::Relaxed);
        let mut z = STATE.fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let mut s = String::from("call_");
    while s.len() < 5 + 24 {
        let mut r = next();
        for _ in 0..8 {
            if s.len() < 5 + 24 {
                s.push(ALNUM[(r % 62) as usize] as char);
            }
            r /= 62;
        }
    }
    s
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Reasoning,
    Content,
    Tool,
}

/// Where the parameter-block (and JSON-object) reader is inside a tool block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ts {
    Open,
    Name,
    Body,
    PName,
    Value,
    After,
    Json,
}

/// Where the call-form reader is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cs {
    Name,
    Key,
    Value,
    Str,
    Scalar,
    Next,
    Close,
}

pub struct OutputParser {
    f: OutputFormat,
    stops: Words,
    think_close: Words,
    tool_open: Words,
    stop_buf: String,
    matched_stop: String,
    stopped: bool,
    /// The request reads on past the model's end of turn (`ignore_eos`).
    past_end: bool,
    split: bool,
    tools_on: bool,
    tools: Option<JsonValue>,
    state: State,
    /// Text after the stop filter not yet routed (partial tags).
    buf: String,
    /// Trailing whitespace held back.
    ws_hold: String,
    /// The whitespace that stood before the tool block being parsed.
    tool_ws: String,
    at_reasoning_start: bool,
    at_content_start: bool,
    content: String,
    reasoning: String,
    calls: Vec<ToolCall>,
    /// The last call was closed by the end of generation, not by the model ([`Self::repaired`]).
    repaired: bool,
    /// The verified lifecycle of this reply's tool calls (header before fragments, call limit).
    stream: CallStream,
    // the tool call being parsed
    ts: Ts,
    /// Unprocessed text inside the current tool block.
    tb: String,
    /// The whole raw block (given back as content if it is not a call).
    raw: String,
    cur: ToolCall,
    nparams: usize,
    ptype: String,
    vraw: String,
    vemit: usize,
    // the call form: the open containers, whether each already has a member, the separator owed
    cs: Cs,
    cstack: Vec<u8>,
    cfilled: Vec<bool>,
    csep: String,
    /// Call form: the string being read is streamed (else held and cast when it closes).
    str_streamed: bool,
    /// Message blocks: where the verified block reader is, the open block's name and the open
    /// call's text.
    mb: MbState,
    mb_name: String,
    mb_call: String,
    mg_state: muse_glimmer::MgState,
    /// Balanced JSON object tracking for [`CallStyle::MistralArgs`].
    json: Balance,
}

#[cfg(all(test, feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
mod both_tests;

#[cfg(test)]
mod tests;
