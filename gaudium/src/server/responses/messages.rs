//! Responses API conversation-item conversion (`message`, `reasoning`, `function_call`,
//! `function_call_output`) into chat messages.

use super::super::anthropic::signature_reasoning;
use super::translate::item_kind;
use super::{kind, obj, present, refuse, s, text_field, Head, R};
use crate::json::JsonValue;

/// An assistant turn being put together from consecutive output items.
#[derive(Default)]
struct Turn {
    text: String,
    reasoning: String,
    calls: Vec<JsonValue>,
}

impl Turn {
    fn is_empty(&self) -> bool {
        self.text.is_empty() && self.reasoning.is_empty() && self.calls.is_empty()
    }

    fn flush(&mut self, msgs: &mut Vec<JsonValue>) {
        if self.is_empty() {
            return;
        }
        let t = std::mem::take(self);
        let mut m = vec![
            ("role", s("assistant")),
            ("content", JsonValue::Str(t.text)),
        ];
        if !t.reasoning.is_empty() {
            m.push(("reasoning_content", JsonValue::Str(t.reasoning)));
        }
        if !t.calls.is_empty() {
            m.push(("tool_calls", JsonValue::Array(t.calls)));
        }
        msgs.push(obj(m));
    }
}

/// A user, system or developer message's content in the chat shape: a string, or its parts.
fn user_content(c: &JsonValue, path: &str) -> R<JsonValue> {
    let parts = match c {
        JsonValue::Str(_) => return Ok(c.clone()),
        JsonValue::Array(p) => p,
        _ => {
            return refuse(
                path,
                format!("{path}: must be a string or an array of content parts"),
            )
        }
    };
    let mut out = Vec::with_capacity(parts.len());
    for (i, p) in parts.iter().enumerate() {
        let pp = format!("{path}[{i}]");
        if p.as_object().is_none() {
            return refuse(&pp, format!("{pp}: must be an object"));
        }
        match kind(p) {
            "input_text" | "output_text" | "text" => {
                out.push(obj(vec![("type", s("text")), ("text", s(text_field(p, "text", &pp)?))]));
            }
            // parts with file_id became image_url data URLs before (`files::resolve_responses`)
            "input_image" => match present(p, "image_url").and_then(JsonValue::as_str) {
                Some(url) => out.push(obj(vec![("type", s("input_image")), ("image_url", s(url))])),
                None if present(p, "file_id").is_some() => {
                    return refuse(
                        &format!("{pp}.file_id"),
                        format!("{pp}: unresolved file_id (file_id sources need the Files API, --files-dir <dir>); send image_url as a data: URL"),
                    )
                }
                None => return refuse(&format!("{pp}.image_url"), format!("{pp}.image_url: a string is required")),
            },
            // parts with file_data, file_url or file_id became text before (`documents.rs`)
            "input_file" => {
                return refuse(
                    &pp,
                    format!("{pp}: an input_file part needs file_data (a base64 data: URL of a PDF or a text file), file_url or file_id"),
                )
            }
            // a WAV clip (`input_audio: {data, format}`), decoded on the chat path for the models
            // with audio input
            "input_audio" => match present(p, "input_audio").filter(|x| x.as_object().is_some()) {
                Some(ia) => out.push(obj(vec![("type", s("input_audio")), ("input_audio", ia.clone())])),
                None => return refuse(&format!("{pp}.input_audio"), format!("{pp}.input_audio: an object with data (a WAV file as base64) is required")),
            },
            k => return refuse(&format!("{pp}.type"), format!("{pp}.type: '{k}' content parts are not supported here")),
        }
    }
    Ok(JsonValue::Array(out))
}

/// An assistant message's text (its output_text and refusal parts).
fn assistant_text(c: &JsonValue, path: &str) -> R<String> {
    match c {
        JsonValue::Str(t) => Ok(t.clone()),
        JsonValue::Array(parts) => {
            let mut t = String::new();
            for (i, p) in parts.iter().enumerate() {
                let pp = format!("{path}[{i}]");
                match kind(p) {
                    "output_text" | "input_text" | "text" => {
                        t.push_str(text_field(p, "text", &pp)?)
                    }
                    "refusal" => t.push_str(text_field(p, "refusal", &pp)?),
                    k => {
                        return refuse(
                            &format!("{pp}.type"),
                            format!(
                                "{pp}.type: '{k}' parts are not supported in assistant messages"
                            ),
                        )
                    }
                }
            }
            Ok(t)
        }
        _ => refuse(
            path,
            format!("{path}: must be a string or an array of content parts"),
        ),
    }
}

/// The text of a system or developer message (text parts only).
fn system_text(c: &JsonValue, path: &str) -> R<String> {
    match user_content(c, path)? {
        JsonValue::Str(t) => Ok(t),
        JsonValue::Array(parts) => parts
            .iter()
            .enumerate()
            .map(|(i, p)| match p.get("text").and_then(JsonValue::as_str) {
                Some(t) => Ok(t.to_string()),
                None => refuse(
                    &format!("{path}[{i}]"),
                    format!("{path}[{i}]: system and developer messages take text only"),
                ),
            })
            .collect::<R<Vec<_>>>()
            .map(|v| v.concat()),
        _ => Ok(String::new()),
    }
}

/// The reasoning a reasoning item carries: its reasoning text, else what its opaque
/// `encrypted_content` holds (ours carries the text), else its summary.
fn reasoning_text(item: &JsonValue) -> String {
    let join = |key: &str| -> String {
        item.get(key)
            .and_then(JsonValue::as_array)
            .map(|parts| {
                parts
                    .iter()
                    .filter_map(|p| p.get("text").and_then(JsonValue::as_str))
                    .collect::<Vec<_>>()
                    .join("\n\n")
            })
            .unwrap_or_default()
    };
    let content = join("content");
    if !content.is_empty() {
        return content;
    }
    if let Some(r) = item
        .get("encrypted_content")
        .and_then(JsonValue::as_str)
        .and_then(signature_reasoning)
    {
        return r;
    }
    join("summary")
}

fn is_system_message(item: &JsonValue) -> bool {
    item_kind(item) == "message"
        && matches!(
            item.get("role").and_then(JsonValue::as_str),
            Some("system" | "developer")
        )
}

/// The chat messages of a conversation: the instructions and any leading system or developer
/// messages as the system turn, then the items in order (consecutive reasoning, assistant
/// message and function_call items are one assistant turn).
pub(super) fn messages(head: &Head, items: &[JsonValue]) -> R<Vec<JsonValue>> {
    // paths name the request's own input; items of a stored response are named by their id
    let path = |i: usize| -> String {
        if i >= head.own_from {
            format!("input[{}]", i - head.own_from)
        } else {
            let id = items[i]
                .get("id")
                .and_then(JsonValue::as_str)
                .unwrap_or("?");
            format!("previous_response_id (item {id})")
        }
    };
    let mut msgs = Vec::new();
    let mut sys = head.instructions.clone().unwrap_or_default();
    let mut i = 0;
    while i < items.len() && is_system_message(&items[i]) {
        let t = system_text(
            items[i].get("content").unwrap_or(&JsonValue::Null),
            &format!("{}.content", path(i)),
        )?;
        if !sys.is_empty() && !t.is_empty() {
            sys.push_str("\n\n");
        }
        sys.push_str(&t);
        i += 1;
    }
    if !sys.is_empty() {
        msgs.push(obj(vec![
            ("role", s("system")),
            ("content", JsonValue::Str(sys)),
        ]));
    }
    let mut turn = Turn::default();
    for (i, item) in items.iter().enumerate().skip(i) {
        let p = path(i);
        match item_kind(item) {
            "message" => {
                let role = item.get("role").and_then(JsonValue::as_str).unwrap_or("");
                let Some(content) = item.get("content") else {
                    return refuse(&format!("{p}.content"), format!("{p}.content: Field required"));
                };
                let cp = format!("{p}.content");
                match role {
                    "assistant" => {
                        if !turn.text.is_empty() || !turn.calls.is_empty() {
                            turn.flush(&mut msgs);
                        }
                        turn.text.push_str(&assistant_text(content, &cp)?);
                    }
                    "user" => {
                        turn.flush(&mut msgs);
                        msgs.push(obj(vec![("role", s("user")), ("content", user_content(content, &cp)?)]));
                    }
                    "system" | "developer" => {
                        turn.flush(&mut msgs);
                        msgs.push(obj(vec![("role", s("system")), ("content", JsonValue::Str(system_text(content, &cp)?))]));
                    }
                    _ => {
                        return refuse(
                            &format!("{p}.role"),
                            format!("{p}.role: must be \"user\", \"assistant\", \"system\" or \"developer\""),
                        )
                    }
                }
            }
            "reasoning" => {
                if !turn.text.is_empty() || !turn.calls.is_empty() {
                    turn.flush(&mut msgs);
                }
                let r = reasoning_text(item);
                if !r.is_empty() {
                    if !turn.reasoning.is_empty() {
                        turn.reasoning.push_str("\n\n");
                    }
                    turn.reasoning.push_str(&r);
                }
            }
            "function_call" => {
                let args = match item.get("arguments") {
                    Some(JsonValue::Str(a)) => a.clone(),
                    None | Some(JsonValue::Null) => "{}".into(),
                    Some(_) => return refuse(&format!("{p}.arguments"), format!("{p}.arguments: must be a JSON string")),
                };
                turn.calls.push(obj(vec![
                    ("id", s(text_field(item, "call_id", &p)?)),
                    ("type", s("function")),
                    (
                        "function",
                        obj(vec![("name", s(text_field(item, "name", &p)?)), ("arguments", JsonValue::Str(args))]),
                    ),
                ]));
            }
            "function_call_output" => {
                turn.flush(&mut msgs);
                let content = match item.get("output") {
                    Some(o @ JsonValue::Array(_)) => user_content(o, &format!("{p}.output"))?,
                    Some(JsonValue::Str(t)) => JsonValue::Str(t.clone()),
                    _ => return refuse(&format!("{p}.output"), format!("{p}.output: a string or an array of parts is required")),
                };
                msgs.push(obj(vec![
                    ("role", s("tool")),
                    ("tool_call_id", s(text_field(item, "call_id", &p)?)),
                    ("content", content),
                ]));
            }
            "item_reference" => {
                return refuse(
                    &p,
                    format!("{p}: item references are not supported by this server; send the item itself, or continue with previous_response_id"),
                )
            }
            "" => return refuse(&format!("{p}.type"), format!("{p}.type: a string is required")),
            k => {
                return refuse(
                    &format!("{p}.type"),
                    format!("{p}.type: '{k}' items are not supported by this server"),
                )
            }
        }
    }
    turn.flush(&mut msgs);
    if msgs.is_empty() {
        return refuse(
            "input",
            "input: Field required (a string or an array of input items)",
        );
    }
    Ok(msgs)
}
