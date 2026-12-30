//! Responses API output builder, SSE event emission, usage/error formatting, and
//! `GET /v1/responses/{id}/input_items` pagination.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use super::super::anthropic::thinking_signature;
use super::super::outparse::Delta;
use super::super::readout::jq;
use super::super::response_store::StoredResponse;
use super::{suffix, Head};
use crate::core::tool_calls::{BlockKind, BlockTrack};
use crate::json::JsonValue;

// ============================================================================
// Output
// ============================================================================

/// `{"error":{"message","type","param","code"}}`.
pub fn error_json(message: &str, err_type: &str, param: Option<&str>) -> String {
    format!(
        "{{\"error\":{{\"message\":{},\"type\":{},\"param\":{},\"code\":null}}}}",
        jq(message),
        jq(err_type),
        param.map_or_else(|| "null".to_string(), jq)
    )
}

/// The `error` event of a stream that failed before its response began.
pub fn stream_error(message: &str) -> String {
    sse(
        "error",
        &format!(
            "{{\"type\":\"error\",\"code\":\"server_error\",\"message\":{},\"param\":null,\"sequence_number\":0}}",
            jq(message)
        ),
    )
}

fn sse(event: &str, data: &str) -> String {
    format!("event: {event}\ndata: {data}\n\n")
}

/// The usage object: `prompt_tokens` with `reused` of them taken over from the request before
/// (reported as cached), `output_tokens` generated, `reasoning_tokens` of them reasoning.
pub fn usage_json(
    prompt_tokens: u64,
    reused: u64,
    output_tokens: u64,
    reasoning_tokens: u64,
) -> String {
    format!(
        "{{\"input_tokens\":{prompt_tokens},\"input_tokens_details\":{{\"cached_tokens\":{}}},\
         \"output_tokens\":{output_tokens},\"output_tokens_details\":{{\"reasoning_tokens\":{}}},\
         \"total_tokens\":{}}}",
        crate::decisions::pc_reused_rows(prompt_tokens, reused),
        reasoning_tokens.min(output_tokens),
        prompt_tokens.saturating_add(output_tokens),
    )
}

/// How a response ended, as its `status` tells it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ending {
    Completed,
    /// The output limit (or the context) ended it.
    Incomplete,
    Cancelled,
    Failed,
}

impl Ending {
    fn status(self) -> &'static str {
        match self {
            Ending::Completed => "completed",
            Ending::Incomplete => "incomplete",
            Ending::Cancelled => "cancelled",
            Ending::Failed => "failed",
        }
    }

    /// The status of the item open at the end.
    fn item_status(self) -> &'static str {
        match self {
            Ending::Completed => "completed",
            _ => "incomplete",
        }
    }

    /// The terminal event's type.
    fn event(self) -> &'static str {
        match self {
            Ending::Completed => "response.completed",
            Ending::Incomplete => "response.incomplete",
            // the API has no event of its own for a cancelled response
            Ending::Cancelled => "response.incomplete",
            Ending::Failed => "response.failed",
        }
    }
}

enum Item {
    Reasoning {
        id: String,
        text: String,
    },
    Message {
        id: String,
        text: String,
    },
    Call {
        id: String,
        call_id: String,
        name: String,
        arguments: String,
    },
}

/// Output items from parser deltas, in arrival order (reasoning, message, function_call; a kind
/// change closes the open item), with the stream's semantic events. Each [`Builder::feed`]
/// returns the events it produced (written only when streaming).
pub struct Builder {
    head: Arc<Head>,
    id: String,
    model: String,
    created: u64,
    // The store and the client can render the same response in different seconds.
    completed_at: Option<u64>,
    temperature: f32,
    top_p: f32,
    seq: u64,
    items: Vec<Item>,
    /// Each item's status.
    status: Vec<&'static str>,
    track: BlockTrack,
    /// The open item's text (its arguments for a call).
    buf: String,
}

impl Builder {
    pub fn new(
        head: Arc<Head>,
        id: &str,
        model: &str,
        created: u64,
        temperature: f32,
        top_p: f32,
    ) -> Self {
        Self {
            head,
            id: id.to_string(),
            model: model.to_string(),
            created,
            completed_at: None,
            temperature,
            top_p,
            seq: 0,
            items: Vec::new(),
            status: Vec::new(),
            track: BlockTrack::new(),
            buf: String::new(),
        }
    }

    pub fn head(&self) -> &Head {
        &self.head
    }

    /// One event: `fields` are the members after `type` and `sequence_number`.
    fn ev(&mut self, ty: &str, fields: &str) -> String {
        let n = self.seq;
        self.seq += 1;
        let sep = if fields.is_empty() { "" } else { "," };
        sse(
            ty,
            &format!(
                "{{\"type\":{},\"sequence_number\":{n}{sep}{fields}}}",
                jq(ty)
            ),
        )
    }

    /// `response.created` and `response.in_progress`.
    pub fn start(&mut self) -> String {
        let r = self.response(Ending::Completed, None, "null", self.head.store, "", true);
        let mut out = self.ev("response.created", &format!("\"response\":{r}"));
        out.push_str(&self.ev("response.in_progress", &format!("\"response\":{r}")));
        out
    }

    fn index(&self) -> usize {
        self.items.len().saturating_sub(1)
    }

    fn item_json(&self, i: usize) -> String {
        let st = self.status[i];
        match &self.items[i] {
            Item::Reasoning { id, text } => {
                let enc = if self.head.encrypted {
                    format!(",\"encrypted_content\":{}", jq(&thinking_signature(text)))
                } else {
                    String::new()
                };
                let content = if text.is_empty() && st == "in_progress" {
                    "[]".to_string()
                } else {
                    format!("[{}]", reasoning_part(text))
                };
                format!(
                    "{{\"id\":{},\"type\":\"reasoning\",\"status\":\"{st}\",\"summary\":[],\"content\":{content}{enc}}}",
                    jq(id)
                )
            }
            Item::Message { id, text } => {
                let content = if st == "in_progress" {
                    "[]".to_string()
                } else {
                    format!("[{}]", text_part(text))
                };
                format!(
                    "{{\"id\":{},\"type\":\"message\",\"status\":\"{st}\",\"role\":\"assistant\",\"content\":{content}}}",
                    jq(id)
                )
            }
            Item::Call { id, call_id, name, arguments } => format!(
                "{{\"id\":{},\"type\":\"function_call\",\"status\":\"{st}\",\"call_id\":{},\"name\":{},\"arguments\":{}}}",
                jq(id),
                jq(call_id),
                jq(name),
                jq(arguments)
            ),
        }
    }

    fn open(&mut self, kind: BlockKind, item: Item) -> String {
        let mut out = self.close_item("completed");
        self.items.push(item);
        self.status.push("in_progress");
        self.track.opened(kind);
        self.buf.clear();
        let i = self.index();
        let item = self.item_json(i);
        out.push_str(&self.ev(
            "response.output_item.added",
            &format!("\"output_index\":{i},\"item\":{item}"),
        ));
        let part = match kind {
            BlockKind::BkThinking => Some(reasoning_part("")),
            BlockKind::BkText => Some(text_part("")),
            _ => None,
        };
        if let Some(part) = part {
            let item_id = jq(self.item_id(i));
            out.push_str(&self.ev(
                "response.content_part.added",
                &format!("\"item_id\":{item_id},\"output_index\":{i},\"content_index\":0,\"part\":{part}"),
            ));
        }
        out
    }

    fn item_id(&self, i: usize) -> &str {
        match &self.items[i] {
            Item::Reasoning { id, .. } | Item::Message { id, .. } | Item::Call { id, .. } => id,
        }
    }

    /// Closes the open item with `status` (its final text is recorded; its closing events are
    /// owed once).
    fn close_item(&mut self, status: &'static str) -> String {
        if !self.track.close() {
            return String::new();
        }
        let i = self.index();
        let buf = std::mem::take(&mut self.buf);
        let item_id = jq(self.item_id(i));
        let mut out = String::new();
        let head = format!("\"item_id\":{item_id},\"output_index\":{i}");
        match self.items.last_mut() {
            Some(Item::Reasoning { text, .. }) => {
                *text = buf.clone();
                out.push_str(&self.ev(
                    "response.reasoning_text.done",
                    &format!("{head},\"content_index\":0,\"text\":{}", jq(&buf)),
                ));
                out.push_str(&self.ev(
                    "response.content_part.done",
                    &format!(
                        "{head},\"content_index\":0,\"part\":{}",
                        reasoning_part(&buf)
                    ),
                ));
            }
            Some(Item::Message { text, .. }) => {
                *text = buf.clone();
                out.push_str(&self.ev(
                    "response.output_text.done",
                    &format!(
                        "{head},\"content_index\":0,\"text\":{},\"logprobs\":[]",
                        jq(&buf)
                    ),
                ));
                out.push_str(&self.ev(
                    "response.content_part.done",
                    &format!("{head},\"content_index\":0,\"part\":{}", text_part(&buf)),
                ));
            }
            Some(Item::Call { arguments, .. }) => {
                // the streamed text is the call's arguments: a JSON object, or nothing
                *arguments = if buf.trim().is_empty() {
                    "{}".into()
                } else {
                    buf
                };
                let args = jq(arguments);
                out.push_str(&self.ev(
                    "response.function_call_arguments.done",
                    &format!("{head},\"arguments\":{args}"),
                ));
            }
            None => return out,
        }
        self.status[i] = status;
        let item = self.item_json(i);
        out.push_str(&self.ev(
            "response.output_item.done",
            &format!("\"output_index\":{i},\"item\":{item}"),
        ));
        out
    }

    fn delta(&mut self, ty: &str, text: &str, content_index: bool) -> String {
        let i = self.index();
        let item_id = jq(self.item_id(i));
        let ci = if content_index {
            ",\"content_index\":0"
        } else {
            ""
        };
        let lp = if ty == "response.output_text.delta" {
            ",\"logprobs\":[]"
        } else {
            ""
        };
        self.ev(
            ty,
            &format!(
                "\"item_id\":{item_id},\"output_index\":{i}{ci},\"delta\":{}{lp}",
                jq(text)
            ),
        )
    }

    pub fn feed(&mut self, d: &Delta) -> String {
        let mut out = String::new();
        let sfx = suffix(&self.id).to_string();
        if !d.reasoning.is_empty() {
            if self.track.must_open(BlockKind::BkThinking) {
                let id = format!("rs_{sfx}_{}", self.items.len());
                out.push_str(&self.open(
                    BlockKind::BkThinking,
                    Item::Reasoning {
                        id,
                        text: String::new(),
                    },
                ));
            }
            self.buf.push_str(&d.reasoning);
            out.push_str(&self.delta("response.reasoning_text.delta", &d.reasoning, true));
        }
        if !d.content.is_empty() {
            if self.track.must_open(BlockKind::BkText) {
                let id = format!("msg_{sfx}_{}", self.items.len());
                out.push_str(&self.open(
                    BlockKind::BkText,
                    Item::Message {
                        id,
                        text: String::new(),
                    },
                ));
            }
            self.buf.push_str(&d.content);
            out.push_str(&self.delta("response.output_text.delta", &d.content, true));
        }
        for td in &d.tool_deltas {
            // a header starts the call's own item
            if td.header && self.track.must_open(BlockKind::BkTool) {
                let call_id = td.id.clone();
                let id = format!("fc_{}", call_id.strip_prefix("call_").unwrap_or(&call_id));
                out.push_str(&self.open(
                    BlockKind::BkTool,
                    Item::Call {
                        id,
                        call_id,
                        name: td.name.clone(),
                        arguments: String::new(),
                    },
                ));
            }
            if self.track.open() != BlockKind::BkTool || td.arguments.is_empty() {
                continue;
            }
            self.buf.push_str(&td.arguments);
            out.push_str(&self.delta(
                "response.function_call_arguments.delta",
                &td.arguments,
                false,
            ));
        }
        out
    }

    /// Closes the open item as the response ends (`ending` sets its status).
    pub fn close(&mut self, ending: Ending) -> String {
        self.close_at(ending, SystemTime::now())
    }

    pub(super) fn close_at(&mut self, ending: Ending, now: SystemTime) -> String {
        self.completed_at = (ending == Ending::Completed)
            .then(|| now.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()));
        self.close_item(ending.item_status())
    }

    /// The output items as JSON values (after [`Builder::close`]).
    #[cfg(test)]
    pub fn output_items(&self) -> Vec<JsonValue> {
        (0..self.items.len())
            .filter_map(|i| crate::json::parse_json(&self.item_json(i)).ok())
            .collect()
    }

    /// The response object. `usage`: its JSON (`null` while in progress); `extra`: further
    /// members as `,"key":value` text; `in_progress`: the object of `response.created`.
    pub fn response(
        &self,
        ending: Ending,
        error: Option<&str>,
        usage: &str,
        stored: bool,
        extra: &str,
        in_progress: bool,
    ) -> String {
        let h = &*self.head;
        let status = if in_progress {
            "in_progress"
        } else {
            ending.status()
        };
        let output: Vec<String> = if in_progress {
            Vec::new()
        } else {
            (0..self.items.len()).map(|i| self.item_json(i)).collect()
        };
        let completed_at = self
            .completed_at
            .filter(|_| !in_progress && ending == Ending::Completed)
            .map_or_else(|| "null".to_string(), |t| t.to_string());
        let error = match error {
            Some(m) if !in_progress => {
                format!("{{\"code\":\"server_error\",\"message\":{}}}", jq(m))
            }
            _ => "null".into(),
        };
        let incomplete = if !in_progress && ending == Ending::Incomplete {
            "{\"reason\":\"max_output_tokens\"}"
        } else {
            "null"
        };
        let opt = |v: &Option<String>| v.as_ref().map_or_else(|| "null".to_string(), |x| jq(x));
        let opt_n = |v: Option<u64>| v.map_or_else(|| "null".to_string(), |x| x.to_string());
        let echo: String = h
            .echo
            .iter()
            .map(|(k, v)| format!(",{}:{v}", jq(k)))
            .collect();
        let verbosity = h
            .text_verbosity
            .as_ref()
            .map_or_else(String::new, |v| format!(",\"verbosity\":{}", jq(v)));
        format!(
            "{{\"id\":{},\"object\":\"response\",\"created_at\":{},\"status\":\"{status}\",\"background\":false,\
             \"completed_at\":{completed_at},\"error\":{error},\"incomplete_details\":{incomplete},\
             \"instructions\":{},\"max_output_tokens\":{},\"model\":{},\"output\":[{}],\
             \"parallel_tool_calls\":{},\"previous_response_id\":{},\
             \"reasoning\":{{\"effort\":{},\"summary\":{}}},\"store\":{stored},\
             \"temperature\":{},\"text\":{{\"format\":{}{verbosity}}},\
             \"tool_choice\":{},\"tools\":{},\"top_logprobs\":0,\"top_p\":{},\
             \"truncation\":\"disabled\",\"usage\":{usage},\"metadata\":{}{echo}{extra}}}",
            jq(&self.id),
            self.created,
            opt(&h.instructions),
            opt_n(h.max_output_tokens),
            jq(&self.model),
            output.join(","),
            h.parallel_tool_calls,
            opt(&h.previous_response_id),
            opt(&h.reasoning_effort),
            opt(&h.reasoning_summary),
            num(self.temperature),
            h.text_format,
            h.tool_choice,
            h.tools,
            num(self.top_p),
            h.metadata,
        )
    }

    /// The terminal event (`response.completed`, `.incomplete`, `.cancelled` or `.failed`)
    /// carrying the response object `response`.
    pub fn finish(&mut self, ending: Ending, response: &str) -> String {
        self.ev(ending.event(), &format!("\"response\":{response}"))
    }
}

/// A sampling parameter as JSON (three decimals, as given within float precision).
fn num(v: f32) -> String {
    let r = (f64::from(v) * 1000.0).round() / 1000.0;
    JsonValue::Float(r).dump()
}

fn text_part(text: &str) -> String {
    format!(
        "{{\"type\":\"output_text\",\"text\":{},\"annotations\":[],\"logprobs\":[]}}",
        jq(text)
    )
}

fn reasoning_part(text: &str) -> String {
    format!("{{\"type\":\"reasoning_text\",\"text\":{}}}", jq(text))
}

/// `GET /v1/responses/{id}/input_items`: a page of the response's own input items. `order`
/// "asc" or "desc" (the default), `after` an item id, `limit` 1..=100 (default 20).
pub fn input_items_page(
    r: &StoredResponse,
    after: Option<&str>,
    limit: Option<&str>,
    order: Option<&str>,
) -> Result<String, String> {
    let limit = match limit {
        None => 20,
        Some(l) => match l.parse::<usize>() {
            Ok(n) if (1..=100).contains(&n) => n,
            _ => return Err("limit: must be an integer from 1 to 100".into()),
        },
    };
    let all = r.input_items();
    let mut items: Vec<&JsonValue> = all.iter().skip(r.own_from).collect();
    match order.unwrap_or("desc") {
        "desc" => items.reverse(),
        "asc" => {}
        _ => return Err("order: must be \"asc\" or \"desc\"".into()),
    }
    let id_of = |i: &JsonValue| {
        i.get("id")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string()
    };
    let start = match after {
        None => 0,
        Some(a) => match items.iter().position(|i| id_of(i) == a) {
            Some(p) => p + 1,
            None => return Err(format!("after: no input item '{a}' in this response")),
        },
    };
    let page: Vec<&JsonValue> = items.iter().skip(start).take(limit).copied().collect();
    let has_more = start + page.len() < items.len();
    let first = page
        .first()
        .map_or_else(|| "null".to_string(), |i| jq(&id_of(i)));
    let last = page
        .last()
        .map_or_else(|| "null".to_string(), |i| jq(&id_of(i)));
    let data: Vec<String> = page.iter().map(|i| i.dump()).collect();
    Ok(format!(
        "{{\"object\":\"list\",\"data\":[{}],\"first_id\":{first},\"last_id\":{last},\"has_more\":{has_more}}}",
        data.join(",")
    ))
}
