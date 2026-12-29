//! Messages API content block conversion: system prompts, documents, images/audio,
//! tool results, MCP tool results, and user/assistant message turns.

use super::super::mcp_client::model_name;
use super::{at, bad, kind, obj, s, signature_reasoning, text_of, BILLING, R};
use crate::json::{parse_json, JsonValue};

/// A system prompt's text (a string or text blocks).
pub(super) fn system_text(v: &JsonValue, path: &str, ignored: &mut Vec<String>) -> R<String> {
    match v {
        JsonValue::Null => Ok(String::new()),
        JsonValue::Str(t) => Ok(t.clone()),
        JsonValue::Array(blocks) => {
            let mut out = String::new();
            for (i, b) in blocks.iter().enumerate() {
                let p = at(path, i);
                if kind(b) != "text" {
                    return bad(format!("{p}: system content must be text blocks"));
                }
                let t = text_of(b, "text", &p)?;
                if t.starts_with(BILLING) {
                    ignored.push(format!(
                        "{p} billing header (dropped: it changes every request)"
                    ));
                    continue;
                }
                out.push_str(t);
            }
            Ok(out)
        }
        _ => bad(format!(
            "{path}: must be a string or an array of text blocks"
        )),
    }
}

/// A document block as text. Only `text` and `content` sources are read here: PDF and text
/// documents (`base64`, `url`, uploaded files) became text sources before, counted with the
/// request's other documents (`documents.rs`), so nothing is decoded here.
pub(in super::super) fn document_text(b: &JsonValue, path: &str) -> R<String> {
    let Some(src) = b.get("source").filter(|x| x.as_object().is_some()) else {
        return bad(format!("{path}.source: Field required"));
    };
    let sp = format!("{path}.source");
    let mut text = match kind(src) {
        "text" => text_of(src, "data", &sp)?.to_string(),
        "content" => match src.get("content") {
            Some(JsonValue::Str(t)) => t.clone(),
            Some(JsonValue::Array(parts)) => {
                let mut t = String::new();
                for (i, part) in parts.iter().enumerate() {
                    let pp = at(&format!("{sp}.content"), i);
                    if kind(part) != "text" {
                        return bad(format!("{pp}: only text blocks are supported in a content document"));
                    }
                    t.push_str(text_of(part, "text", &pp)?);
                }
                t
            }
            _ => return bad(format!("{sp}.content: Field required")),
        },
        "base64" => {
            // the documents this server reads arrive as text sources; a base64 source left
            // here is of a type it does not read
            let media = src.get("media_type").and_then(JsonValue::as_str).unwrap_or("");
            let what = if media.is_empty() { "this" } else { media };
            return bad(format!(
                "{path}: {what} documents are not supported by this server (PDF and plain-text documents are); send the text"
            ));
        }
        "url" => {
            return bad(format!(
                "{sp}: document url sources are fetched through the server's outbound proxy, which is off; send the document as base64"
            ))
        }
        "file" => {
            return bad(format!(
                "{sp}: document file sources are not supported by this server; send the document as base64 or as text"
            ))
        }
        k => return bad(format!("{sp}.type: unknown document source type '{k}'")),
    };
    // `context`: what the client says about the document, read before it
    if let Some(context) = b
        .get("context")
        .and_then(JsonValue::as_str)
        .filter(|t| !t.is_empty())
    {
        text = format!("{context}\n\n{text}");
    }
    if let Some(title) = b
        .get("title")
        .and_then(JsonValue::as_str)
        .filter(|t| !t.is_empty())
    {
        text = format!("{title}\n\n{text}");
    }
    Ok(text)
}

/// Content under construction: text, and image blocks in their place. Without an image it is
/// one string (as a text-only request was always translated); with one it is a list of parts.
#[derive(Default)]
struct Parts {
    parts: Vec<JsonValue>,
    has_image: bool,
}

impl Parts {
    fn push_str(&mut self, t: &str) {
        match self.parts.last_mut() {
            Some(JsonValue::Object(e))
                if e.iter()
                    .any(|(k, v)| k == "type" && v.as_str() == Some("text")) =>
            {
                if let Some((_, JsonValue::Str(prev))) = e.iter_mut().find(|(k, _)| k == "text") {
                    prev.push_str(t);
                }
            }
            _ => self
                .parts
                .push(obj(vec![("type", s("text")), ("text", s(t))])),
        }
    }

    /// An `image` block (`source`: base64 or url), passed on for the chat path to resolve.
    fn push_image(&mut self, b: &JsonValue, path: &str) -> R<()> {
        let Some(src) = b.get("source").filter(|x| x.as_object().is_some()) else {
            return bad(format!(
                "{path}.source: an image block needs a source object"
            ));
        };
        self.parts
            .push(obj(vec![("type", s("image")), ("source", src.clone())]));
        self.has_image = true;
        Ok(())
    }

    /// An audio block (`audio` with a base64 `source` of a WAV file, or the chat form
    /// `input_audio`), passed on for the chat path to decode. The Messages API defines no audio
    /// block; this server takes these for the models with audio input.
    fn push_audio(&mut self, b: &JsonValue, path: &str) -> R<()> {
        if let Some(ia) = b.get("input_audio").filter(|x| x.as_object().is_some()) {
            self.parts
                .push(obj(vec![("type", s("input_audio")), ("input_audio", ia.clone())]));
        } else if let Some(src) = b.get("source").filter(|x| x.as_object().is_some()) {
            self.parts
                .push(obj(vec![("type", s("audio")), ("source", src.clone())]));
        } else {
            return bad(format!(
                "{path}: an audio block needs a source object (type base64, a WAV file) or input_audio"
            ));
        }
        self.has_image = true;
        Ok(())
    }

    fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    fn into_content(self) -> JsonValue {
        if self.has_image {
            return JsonValue::Array(self.parts);
        }
        let mut text = String::new();
        for p in &self.parts {
            if let Some(t) = p.get("text").and_then(JsonValue::as_str) {
                text.push_str(t);
            }
        }
        JsonValue::Str(text)
    }
}

/// The content of a `tool_result` block: its text, with its images in place.
fn tool_result_content(b: &JsonValue, path: &str, all_tools: &[JsonValue]) -> R<JsonValue> {
    let mut text = Parts::default();
    if b.get("is_error").and_then(JsonValue::as_bool) == Some(true) {
        text.push_str("Error: ");
    }
    match b.get("content") {
        None | Some(JsonValue::Null) => {}
        Some(JsonValue::Str(t)) => text.push_str(t),
        Some(JsonValue::Array(parts)) => {
            for (i, x) in parts.iter().enumerate() {
                let p = at(&format!("{path}.content"), i);
                if x.as_object().is_none() {
                    return bad(format!("{p}: must be an object"));
                }
                match kind(x) {
                    "text" => text.push_str(text_of(x, "text", &p)?),
                    "document" => text.push_str(&document_text(x, &p)?),
                    "image" => text.push_image(x, &p)?,
                    // a tool search result: the deferred tool's definition, inline
                    "tool_reference" => {
                        let name = text_of(x, "tool_name", &p)?;
                        let def = all_tools.iter().find(|t| {
                            t.get("function")
                                .and_then(|f| f.get("name"))
                                .and_then(JsonValue::as_str)
                                == Some(name)
                        });
                        text.push_str(&match def {
                            Some(d) => format!(
                                "Tool {name} is now available:\n<tools>\n{}\n</tools>\n",
                                d.dump()
                            ),
                            None => format!("Tool {name} is not available."),
                        });
                    }
                    k => {
                        return bad(format!(
                        "{p}.type: '{k}' blocks are not supported in a tool_result by this server"
                    ))
                    }
                }
            }
        }
        Some(_) => {
            return bad(format!(
                "{path}.content: must be a string or an array of blocks"
            ))
        }
    }
    Ok(text.into_content())
}

/// The text a server-side tool's result puts into the prompt: its parts joined by a newline,
/// after `Error: ` when the tool reported an error. The live loop (`ToolOutput::prompt_text`) and
/// a history sent back (`mcp_tool_result` blocks) both use it, so the model sees the same result
/// either way.
pub(in super::super) fn mcp_result_text<T: AsRef<str>>(is_error: bool, texts: &[T]) -> String {
    let text = texts.iter().map(|s| s.as_ref()).collect::<Vec<&str>>().join("\n");
    if is_error {
        format!("Error: {text}")
    } else {
        text
    }
}

/// The prompt text of an `mcp_tool_result` block in the history: its text parts as the live loop
/// put them into the prompt ([`mcp_result_text`]).
fn mcp_result_content(b: &JsonValue, path: &str) -> R<JsonValue> {
    let is_error = b.get("is_error").and_then(JsonValue::as_bool) == Some(true);
    let mut texts: Vec<&str> = Vec::new();
    match b.get("content") {
        None | Some(JsonValue::Null) => {}
        Some(JsonValue::Str(t)) => texts.push(t),
        Some(JsonValue::Array(parts)) => {
            for (i, x) in parts.iter().enumerate() {
                let p = at(&format!("{path}.content"), i);
                if x.as_object().is_none() {
                    return bad(format!("{p}: must be an object"));
                }
                match kind(x) {
                    "text" => texts.push(text_of(x, "text", &p)?),
                    k => {
                        return bad(format!(
                            "{p}.type: '{k}' blocks are not supported in an mcp_tool_result by this server (text only)"
                        ))
                    }
                }
            }
        }
        Some(_) => {
            return bad(format!(
                "{path}.content: must be a string or an array of text blocks"
            ))
        }
    }
    Ok(JsonValue::Str(mcp_result_text(is_error, &texts)))
}

/// The request's history holds a `tool_reference` block (a tool search result) in a tool result.
pub(in super::super) fn has_tool_reference(body: &JsonValue) -> bool {
    body.get("messages")
        .and_then(JsonValue::as_array)
        .into_iter()
        .flatten()
        .filter_map(|m| m.get("content").and_then(JsonValue::as_array))
        .flatten()
        .filter_map(|b| b.get("content").and_then(JsonValue::as_array))
        .flatten()
        .any(|x| kind(x) == "tool_reference")
}

pub(super) fn convert_user(
    content: &JsonValue,
    path: &str,
    msgs: &mut Vec<JsonValue>,
    all_tools: &[JsonValue],
) -> R<()> {
    let user = |content: JsonValue| obj(vec![("role", s("user")), ("content", content)]);
    let blocks = match content {
        JsonValue::Str(t) => {
            msgs.push(user(JsonValue::Str(t.clone())));
            return Ok(());
        }
        JsonValue::Array(b) => b,
        _ => {
            return bad(format!(
                "{path}.content: must be a string or an array of content blocks"
            ))
        }
    };
    let mut text: Option<Parts> = None;
    let mut any = false;
    for (i, b) in blocks.iter().enumerate() {
        let p = at(&format!("{path}.content"), i);
        if b.as_object().is_none() {
            return bad(format!("{p}: must be an object"));
        }
        any = true;
        match kind(b) {
            "text" => text
                .get_or_insert_with(Parts::default)
                .push_str(text_of(b, "text", &p)?),
            "document" => text
                .get_or_insert_with(Parts::default)
                .push_str(&document_text(b, &p)?),
            "image" => text.get_or_insert_with(Parts::default).push_image(b, &p)?,
            "audio" | "input_audio" => text.get_or_insert_with(Parts::default).push_audio(b, &p)?,
            "tool_result" => {
                if let Some(t) = text.take() {
                    msgs.push(user(t.into_content()));
                }
                msgs.push(obj(vec![
                    ("role", s("tool")),
                    ("tool_call_id", s(text_of(b, "tool_use_id", &p)?)),
                    ("content", tool_result_content(b, &p, all_tools)?),
                ]));
            }
            k @ ("thinking" | "redacted_thinking" | "tool_use") => {
                return bad(format!("{p}: '{k}' blocks belong in assistant messages"))
            }
            k => {
                return bad(format!(
                    "{p}.type: '{k}' content blocks are not supported by this server"
                ))
            }
        }
    }
    if !any {
        msgs.push(user(JsonValue::Str(String::new())));
    } else if let Some(t) = text.filter(|t| !t.is_empty()) {
        msgs.push(user(t.into_content()));
    }
    Ok(())
}

/// The `input` of a `tool_use` / `mcp_tool_use` block as a JSON object.
fn call_input(b: &JsonValue, p: &str) -> R<JsonValue> {
    let input = match b.get("input") {
        None | Some(JsonValue::Null) => JsonValue::Object(Vec::new()),
        Some(JsonValue::Str(t)) => match parse_json(t) {
            Ok(v) => v,
            Err(_) => return bad(format!("{p}.input: not valid JSON")),
        },
        Some(v) => v.clone(),
    };
    if input.as_object().is_none() {
        return bad(format!("{p}.input: must be an object"));
    }
    Ok(input)
}

/// One assistant message under construction.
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

    fn push_to(self, msgs: &mut Vec<JsonValue>) {
        let mut m = vec![
            ("role", s("assistant")),
            ("content", JsonValue::Str(self.text)),
        ];
        if !self.reasoning.is_empty() {
            m.push(("reasoning_content", JsonValue::Str(self.reasoning)));
        }
        if !self.calls.is_empty() {
            m.push(("tool_calls", JsonValue::Array(self.calls)));
        }
        msgs.push(obj(m));
    }
}

/// Adds the assistant message; returns the text of its last part (for the prefill check). An
/// `mcp_tool_result` block (a call the server ran itself) ends the assistant message it follows:
/// the result becomes a tool message, and the blocks after it a new assistant message.
pub(super) fn convert_assistant(
    content: &JsonValue,
    path: &str,
    msgs: &mut Vec<JsonValue>,
    ignored: &mut Vec<String>,
) -> R<String> {
    let mut turn = Turn::default();
    // the message ends with a tool result: no assistant part follows it
    let mut after_result = false;
    match content {
        JsonValue::Str(t) => turn.text.push_str(t),
        JsonValue::Array(blocks) => {
            for (i, b) in blocks.iter().enumerate() {
                let p = at(&format!("{path}.content"), i);
                if b.as_object().is_none() {
                    return bad(format!("{p}: must be an object"));
                }
                after_result = false;
                match kind(b) {
                    "text" => turn.text.push_str(text_of(b, "text", &p)?),
                    "thinking" => {
                        let mut r = b.get("thinking").and_then(JsonValue::as_str).unwrap_or("").to_string();
                        if r.is_empty() {
                            r = b
                                .get("signature")
                                .and_then(JsonValue::as_str)
                                .and_then(signature_reasoning)
                                .unwrap_or_default();
                        }
                        if !r.is_empty() {
                            if !turn.reasoning.is_empty() {
                                turn.reasoning.push_str("\n\n");
                            }
                            turn.reasoning.push_str(&r);
                        }
                    }
                    "redacted_thinking" => ignored.push(format!("{p} redacted_thinking (dropped)")),
                    "tool_use" => {
                        let input = call_input(b, &p)?;
                        turn.calls.push(obj(vec![
                            ("id", s(text_of(b, "id", &p)?)),
                            ("type", s("function")),
                            ("function", obj(vec![("name", s(text_of(b, "name", &p)?)), ("arguments", input)])),
                        ]));
                    }
                    // a call the server ran itself, under the name the model saw
                    "mcp_tool_use" => {
                        let input = call_input(b, &p)?;
                        let name = model_name(text_of(b, "server_name", &p)?, text_of(b, "name", &p)?);
                        turn.calls.push(obj(vec![
                            ("id", s(text_of(b, "id", &p)?)),
                            ("type", s("function")),
                            ("function", obj(vec![("name", s(&name)), ("arguments", input)])),
                        ]));
                    }
                    "mcp_tool_result" => {
                        let id = text_of(b, "tool_use_id", &p)?.to_string();
                        // results that follow each other answer one assistant turn: only a turn
                        // with something in it ends here
                        if !turn.is_empty() {
                            std::mem::take(&mut turn).push_to(msgs);
                        }
                        msgs.push(obj(vec![
                            ("role", s("tool")),
                            ("tool_call_id", s(&id)),
                            ("content", mcp_result_content(b, &p)?),
                        ]));
                        after_result = true;
                    }
                    k => return bad(format!("{p}.type: '{k}' blocks are not supported in assistant messages by this server")),
                }
            }
        }
        _ => {
            return bad(format!(
                "{path}.content: must be a string or an array of content blocks"
            ))
        }
    }
    let text = turn.text.clone();
    if !(after_result && turn.is_empty()) {
        turn.push_to(msgs);
    }
    Ok(text)
}
