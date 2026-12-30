//! Assistant message formatting, logprobs, built-in chat prompt templates, and model arg parsing.

use super::*;

/// The `message` of a non-streaming chat choice: content, reasoning and tool calls as the output
/// parser read them.
pub(super) fn assistant_message_json(parser: &OutputParser) -> String {
    let has_calls = !parser.tool_calls().is_empty();
    // a reply that is only tool calls has no content
    let content = if parser.content().is_empty() && has_calls {
        "null".to_string()
    } else {
        jq(parser.content())
    };
    let mut msg = format!("{{\"role\":\"assistant\",\"content\":{content}");
    if !parser.reasoning().is_empty() {
        msg.push_str(&format!(
            ",\"reasoning_content\":{}",
            jq(parser.reasoning())
        ));
    }
    if has_calls {
        msg.push_str(&format!(
            ",\"tool_calls\":{}",
            chat::tool_calls_json(parser.tool_calls()).dump()
        ));
    }
    msg.push('}');
    msg
}

/// The request's `logprobs` / `top_logprobs`: `Some(n)` asks for every token's log-probability
/// with `n` alternatives each, `None` asks for none. `top_logprobs` needs `logprobs: true` and is
/// an integer in the verified range (`crate::logprobs::top_ok`).
pub(super) fn logprob_request(val: &JsonValue) -> Result<Option<u64>, String> {
    let want = match val.get("logprobs") {
        None | Some(JsonValue::Null) => false,
        Some(v) => v
            .as_bool()
            .ok_or("logprobs must be a boolean (true or false)")?,
    };
    let top = match val.get("top_logprobs") {
        None | Some(JsonValue::Null) => None,
        Some(v) => {
            let n = v
                .as_u64()
                .filter(|&n| v.as_f64() == Some(n as f64))
                .ok_or_else(|| {
                    format!(
                        "top_logprobs must be an integer from 0 to {}",
                        crate::logprobs::max_top()
                    )
                })?;
            if !crate::logprobs::top_ok(n) {
                return Err(format!(
                    "top_logprobs must be an integer from 0 to {} (got {n})",
                    crate::logprobs::max_top()
                ));
            }
            Some(n)
        }
    };
    match (want, top) {
        (false, Some(n)) if n > 0 => Err("top_logprobs needs logprobs: true".to_string()),
        (false, _) => Ok(None),
        (true, t) => Ok(Some(t.unwrap_or(0))),
    }
}

/// What a token's log-probability entry reports.
pub(super) enum LpSrc {
    /// The readout's entry (`None`: none was pushed, never for an engine with a readout).
    Read(Option<crate::logprobs::TokenLogprob>),
    /// A token the server put in, which no draw picked: the end-of-thinking marker a thinking
    /// budget forces. It reports `logprob` 0 (it was certain) and no alternatives; a chat entry
    /// also says `"gaudium_forced": true`.
    Forced,
}

/// One token's log-probability entry in the shape of the request's API. `offset`: characters
/// of output text before the token (a text completion's `text_offset`).
pub(super) fn logprob_entry(api: Api, tok: &Tokenizer, id: i32, src: LpSrc, offset: u64) -> LpEntry {
    use crate::logprobs::{logprob_json, token_text};
    match api {
        Api::Completion { native: false } => {
            let (lp, top) = match &src {
                LpSrc::Read(Some(e)) => (e.logprob, e.top.as_slice()),
                LpSrc::Read(None) => (f64::NEG_INFINITY, &[][..]),
                LpSrc::Forced => (0.0, &[][..]),
            };
            // `{text: logprob}` of the alternatives; two ids with one text keep the likelier
            let mut seen: Vec<String> = Vec::new();
            let mut parts = Vec::new();
            for &(t, l) in top {
                let text = token_text(tok.token_bytes(t));
                if !seen.contains(&text) {
                    parts.push(format!("{}:{}", jq(&text), logprob_json(l)));
                    seen.push(text);
                }
            }
            LpEntry::Text {
                token: jq(&token_text(tok.token_bytes(id))),
                logprob: logprob_json(lp),
                top: format!("{{{}}}", parts.join(",")),
                offset,
            }
        }
        _ => LpEntry::Chat(match src {
            LpSrc::Read(e) => logprob_entry_json(tok, id, e),
            LpSrc::Forced => {
                let b = tok.token_bytes(id);
                format!(
                    "{{\"token\":{},\"logprob\":0.0,\"bytes\":[{}],\"top_logprobs\":[],\"gaudium_forced\":true}}",
                    jq(&token_text(b)),
                    b.iter()
                        .map(|x| x.to_string())
                        .collect::<Vec<_>>()
                        .join(",")
                )
            }
        }),
    }
}

/// One token's entry of `choices[].logprobs.content`: `token`, `logprob`, `bytes` (the token's
/// exact bytes, also when they are not whole UTF-8) and `top_logprobs`.
pub(super) fn logprob_entry_json(
    tok: &Tokenizer,
    id: i32,
    e: Option<crate::logprobs::TokenLogprob>,
) -> String {
    use crate::logprobs::{logprob_json, token_text};
    let one = |id: i32, lp: f64| {
        let b = tok.token_bytes(id);
        format!(
            "\"token\":{},\"logprob\":{},\"bytes\":[{}]",
            jq(&token_text(b)),
            logprob_json(lp),
            b.iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(",")
        )
    };
    match e {
        Some(e) => {
            let tops: Vec<String> = e
                .top
                .iter()
                .map(|&(t, lp)| format!("{{{}}}", one(t, lp)))
                .collect();
            format!(
                "{{{},\"top_logprobs\":[{}]}}",
                one(id, e.logprob),
                tops.join(",")
            )
        }
        // (never for a token of an engine with a readout: the engine pushes every entry)
        None => format!("{{{},\"top_logprobs\":[]}}", one(id, f64::NEG_INFINITY)),
    }
}


// ============================================================================
// Built-in Text Templates (models without a chat template)
// ============================================================================

/// Builds the chat prompt in the registered model's own template family.
pub(super) fn build_model_chat_prompt(
    m: &RegisteredModel,
    body: &JsonValue,
    preopen_think: bool,
) -> Result<String, String> {
    if builtin_template(m.spec.family) == BuiltinTemplate::Gemma4 {
        build_gemma4_chat_prompt(
            body,
            requested_thinking(body, false),
            m.gemma_closes_thought,
        )
    } else {
        build_chat_prompt(body, preopen_think)
    }
}

/// `chat_template_kwargs.enable_thinking` of a request body, else the family's `default`.
pub(super) fn requested_thinking(body: &JsonValue, default: bool) -> bool {
    body.get("chat_template_kwargs")
        .and_then(|v| v.get("enable_thinking"))
        .and_then(|v| v.as_bool())
        .unwrap_or(default)
}

/// Builds a Gemma 4 turn-template prompt from an OpenAI `/v1/chat/completions` JSON body, as the
/// model's chat template renders a text conversation without tools:
/// - a system turn first when the conversation starts with a system message or thinking is on;
///   with thinking it opens with `<|think|>`;
/// - one turn per further message (`assistant` is `model`);
/// - the generation prompt `<|turn>model\n`, followed by an empty closed thought channel for a
///   non-thinking request when the model's template writes one (`close_empty_thought`).
///
/// A thinking reply opens its thought channel itself; [`ChannelSplitter`] takes it apart.
pub fn build_gemma4_chat_prompt(
    body: &JsonValue,
    enable_thinking: bool,
    close_empty_thought: bool,
) -> Result<String, String> {
    let Some(msgs) = body.get("messages").and_then(|v| v.as_array()) else {
        return Err("'messages' must be a non-empty array".into());
    };
    if msgs.is_empty() {
        return Err("'messages' must not be empty".into());
    }
    fn role_of(msg: &JsonValue) -> &str {
        msg.get("role").and_then(|v| v.as_str()).unwrap_or("user")
    }
    let first_is_system = matches!(role_of(&msgs[0]), "system" | "developer");
    let mut out = String::from("<bos>");
    if enable_thinking || first_is_system {
        out.push_str("<|turn>system\n");
        if enable_thinking {
            out.push_str("<|think|>\n");
        }
        if first_is_system {
            out.push_str(extract_message_text(msgs[0].get("content")).trim());
        }
        out.push_str("<turn|>\n");
    }
    for msg in &msgs[usize::from(first_is_system)..] {
        let role = match role_of(msg) {
            "assistant" => "model",
            other => other,
        };
        let content = extract_message_text(msg.get("content"));
        out.push_str("<|turn>");
        out.push_str(role);
        out.push('\n');
        out.push_str(content.trim());
        out.push_str("<turn|>\n");
    }
    out.push_str("<|turn>model\n");
    if !enable_thinking && close_empty_thought {
        out.push_str("<|channel>thought\n<channel|>");
    }
    Ok(out)
}

/// The built-in text template of a family (a model without a chat template of its own). Every
/// family answers, so a new one does not fall through to ChatML unseen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BuiltinTemplate {
    ChatMl,
    Gemma4,
}

pub(super) fn builtin_template(family: ModelFamily) -> BuiltinTemplate {
    match family {
        ModelFamily::Qwen3
        | ModelFamily::Qwen3Moe
        | ModelFamily::Qwen35Dense
        | ModelFamily::Qwen35Moe
        | ModelFamily::Qwen4Moe => BuiltinTemplate::ChatMl,
        ModelFamily::Gemma4 | ModelFamily::Gemma4Assistant => BuiltinTemplate::Gemma4,
        // their checkpoints carry their own template; ChatML is only the fallback of a copy
        // without one
        ModelFamily::Inkling2 | ModelFamily::MuseGlimmer | ModelFamily::NemoChonk => BuiltinTemplate::ChatMl,
    }
}

/// The reasoning tags of a family's built-in text template (a model without a chat template).
pub(super) fn builtin_format(family: ModelFamily) -> OutputFormat {
    let mut f = OutputFormat::default();
    if builtin_template(family) == BuiltinTemplate::Gemma4 {
        // Gemma 4 writes its reasoning as a channel between two special tokens
        f.think_open = "<|channel>thought\n".into();
        f.think_close = "<channel|>".into();
    }
    f
}

/// Builds a Qwen3 / Qwen3.5 ChatML prompt from an OpenAI `/v1/chat/completions` JSON body.
pub fn build_chat_prompt(body: &JsonValue, preopen_think: bool) -> Result<String, String> {
    let Some(msgs) = body.get("messages").and_then(|v| v.as_array()) else {
        return Err("'messages' must be a non-empty array".into());
    };
    if msgs.is_empty() {
        return Err("'messages' must not be empty".into());
    }
    let enable_thinking = body
        .get("chat_template_kwargs")
        .and_then(|v| v.get("enable_thinking"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let mut out = String::new();
    for msg in msgs {
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        let content = extract_message_text(msg.get("content"));
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        out.push_str(&content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    if !enable_thinking {
        out.push_str("<think>\n\n</think>\n\n");
    } else if preopen_think {
        out.push_str("<think>\n");
    }
    Ok(out)
}

pub(super) fn extract_message_text(content: Option<&JsonValue>) -> String {
    match content {
        Some(JsonValue::Str(s)) => s.clone(),
        Some(JsonValue::Array(parts)) => {
            let mut joined = String::new();
            for p in parts {
                if p.get("type").and_then(|v| v.as_str()) == Some("text") {
                    if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                        joined.push_str(t);
                    }
                }
            }
            joined
        }
        _ => String::new(),
    }
}

/// Token ids as a JSON array.
pub(super) fn ids_json(ids: &[i32]) -> String {
    let list: Vec<String> = ids.iter().map(|x| x.to_string()).collect();
    format!("[{}]", list.join(","))
}

pub(super) fn jq(s: &str) -> String {
    readout::jq(s)
}

/// Last component of a path, as a name (never a whole path) for descriptions.
pub(super) fn dir_name(p: &Path) -> Option<String> {
    p.file_name().and_then(|n| n.to_str()).map(str::to_string)
}

pub(super) fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(b) = u8::from_str_radix(hex, 16) {
                    out.push(b);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub(super) fn parse_query(q: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for pair in q.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        map.insert(
            percent_decode(&k.replace('+', " ")),
            percent_decode(&v.replace('+', " ")),
        );
    }
    map
}

/// A model's own chat template, for the one-turn prompts of `gaudium --generate --chat` with a
/// model whose family has no built-in chat form.
pub struct OneTurnTemplate(chat::ChatTemplate);

impl OneTurnTemplate {
    /// The model's template; `None`: it has none.
    pub fn load(text: &ModelText) -> Result<Option<Self>, String> {
        Ok(chat::ChatTemplate::load_model(text)?.map(|(t, _)| Self(t)))
    }

    /// The prompt of one user turn (after an optional system turn), with reasoning on or off.
    pub fn render(&self, user: &str, system: Option<&str>, think: bool) -> Result<String, String> {
        self.render_effort(user, system, (!think).then_some("none"))
    }

    /// A short background response needs an explicit level when the template
    /// ignores the thinking flag and cannot turn reasoning off.
    pub(crate) fn brief_effort(&self) -> &'static str {
        self.0.least_effort()
    }

    pub(crate) fn render_effort(
        &self,
        user: &str,
        system: Option<&str>,
        effort: Option<&str>,
    ) -> Result<String, String> {
        let mut msgs = Vec::new();
        if let Some(sys) = system.filter(|s| !s.is_empty()) {
            msgs.push(format!("{{\"role\":\"system\",\"content\":{}}}", jq(sys)));
        }
        msgs.push(format!("{{\"role\":\"user\",\"content\":{}}}", jq(user)));
        let effort = effort.map_or_else(String::new, |level| format!(",\"reasoning_effort\":{}", jq(level)));
        let body = json::parse_json(&format!("{{\"messages\":[{}]{effort}}}", msgs.join(",")))
            .map_err(|e| e.to_string())?;
        chat::render_chat(&self.0, &body).map(|p| p.text)
    }
}

/// The prompt text a chat-completions request body renders to with the chat template of the
/// model at `model_dir`, a checkpoint directory or a GGUF file (`gaudium --apply-template`).
pub fn apply_chat_template(model_dir: &Path, body_json: &str) -> Result<String, String> {
    render_body(model_dir, &json::parse_json(body_json).map_err(|e| e.to_string())?)
}

/// [`apply_chat_template`] of a conversation.
pub(crate) fn render_messages(model_dir: &Path, messages: Vec<JsonValue>) -> Result<String, String> {
    render_body(model_dir, &JsonValue::Object([("messages".to_string(), JsonValue::Array(messages))].into()))
}

pub(super) fn render_body(model_dir: &Path, body: &JsonValue) -> Result<String, String> {
    let Some((template, note)) = chat::ChatTemplate::load(model_dir)? else {
        return Err(format!("{} has no chat template", model_dir.display()));
    };
    if let Some(note) = note {
        crate::log_behind!("[template] {note}");
    }
    chat::render_chat(&template, body).map(|p| p.text)
}

/// Parses `--model` spec: either `/path/to/ModelDir` (alias = basename) or `alias=/path/to/ModelDir`.
pub fn parse_model_arg(raw: &str) -> ModelSpecEntry {
    if let Some((alias, path)) = raw.split_once('=') {
        if !alias.is_empty() && !path.is_empty() {
            return ModelSpecEntry {
                id: alias.to_string(),
                dir: PathBuf::from(path),
            };
        }
    }
    let dir = PathBuf::from(raw);
    let id = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("gaudium")
        .to_string();
    ModelSpecEntry { id, dir }
}

