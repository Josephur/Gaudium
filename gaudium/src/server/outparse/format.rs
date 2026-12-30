//! How each model family writes its reasoning and its tool calls, found from the chat template.

use crate::json::JsonValue;

use super::{blocks, muse_glimmer, FN_OPEN};

/// How a model family writes its tool calls between the tool tags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallStyle {
    /// `<function=NAME><parameter=P>VALUE</parameter>...</function>`.
    Params,
    /// `{"name": NAME, "arguments": {...}}`.
    Json,
    /// `NAME{key:value,...}` right after the opening tag.
    Call,
    /// Typed message blocks the model opens itself (`blocks`): reasoning, text and calls each in
    /// a block of their own, a call as `{"name": NAME, "args": {...}}`.
    Blocks,
    /// Muse Glimmer recipient-framed channels (`to=self`/`commentary`/`user`/`<tool>`) with
    /// XML-style `<atem:function_calls>` invocations (`muse_glimmer`).
    MuseGlimmer,
    /// Mistral v15 / Tekken tool calls: `[TOOL_CALLS]NAME[ARGS]{...}` (balanced JSON arguments,
    /// no closing tag; multiple calls concatenated directly).
    MistralArgs,
}

/// How a model family writes its reasoning and its tool calls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputFormat {
    pub think_open: String,
    pub think_close: String,
    pub tool_open: String,
    pub tool_close: String,
    pub style: CallStyle,
    /// Call form: the string delimiters.
    pub str_open: String,
    pub str_close: String,
}

impl Default for OutputFormat {
    fn default() -> Self {
        Self {
            think_open: "<think>".into(),
            think_close: "</think>".into(),
            tool_open: "<tool_call>".into(),
            tool_close: "</tool_call>".into(),
            style: CallStyle::Params,
            str_open: String::new(),
            str_close: String::new(),
        }
    }
}

impl OutputFormat {
    /// Mistral v15 / Tekken (NemoChonk) output form: `[THINK]...[/THINK]` reasoning and
    /// `[TOOL_CALLS]NAME[ARGS]{...}` tool calls.
    pub fn mistral_v15() -> Self {
        Self {
            think_open: "[THINK]".into(),
            think_close: "[/THINK]".into(),
            tool_open: "[TOOL_CALLS]".into(),
            tool_close: "[ARGS]".into(),
            style: CallStyle::MistralArgs,
            str_open: String::new(),
            str_close: String::new(),
        }
    }

    /// The form a model directory names: its `tokenizer_config.json` `response_template`
    /// (reasoning tags; tool calls as `<literal>(?P<name>\w+)` with JSON-like content and string
    /// delimiters), else the default tags, with JSON-object calls when the chat template shows
    /// that form. The second value says what was not understood (the form is then the default).
    pub fn detect(
        tokenizer_config: Option<&JsonValue>,
        chat_template: &str,
    ) -> (Self, Option<String>) {
        if blocks::is_block_template(chat_template) {
            // the template's own block markers say everything (a `response_template` of the
            // tokenizer configuration describes the same blocks)
            return (blocks::block_format(), None);
        }
        if muse_glimmer::is_muse_glimmer_template(chat_template) {
            return (muse_glimmer::muse_glimmer_format(), None);
        }
        let mut f = Self::default();
        if !chat_template.contains(FN_OPEN) && chat_template.contains("\"arguments\"") {
            f.style = CallStyle::Json;
        }
        let Some(rt) = tokenizer_config.and_then(|c| c.get("response_template")) else {
            // (files made before Gemma 4 had a `response_template`: the chat template shows the form)
            let known = chat_template.contains("'<|tool_call>call:'") && chat_template.contains("<tool_call|>");
            return (if known { Self::gemma4() } else { f }, None);
        };
        let no = |why: &str| (Self::default(), Some(format!("response_template: {why}")));
        let Some(fields) = rt.get("fields").filter(|x| x.as_object().is_some()) else {
            return no("no fields");
        };
        let text = |o: &JsonValue, k: &str| {
            o.get(k)
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string()
        };
        if let Some(t) = fields.get("thinking") {
            let (open, close) = (text(t, "open"), text(t, "close"));
            if open.is_empty() || close.is_empty() {
                return no("thinking needs a literal open and close");
            }
            f.think_open = open;
            f.think_close = close;
        }
        if let Some(t) = fields.get("tool_calls") {
            const GROUP: &str = "(?P<name>\\w+)";
            let pattern = text(t, "open_pattern");
            let close = text(t, "close");
            let literal = pattern.strip_suffix(GROUP).and_then(regex_literal);
            let Some(literal) = literal.filter(|l| !l.is_empty()) else {
                return no("tool_calls is not the form <literal>NAME{json}<close>");
            };
            if close.is_empty() || text(t, "content") != "json" {
                return no("tool_calls is not the form <literal>NAME{json}<close>");
            }
            f.tool_open = literal;
            f.tool_close = close;
            f.style = CallStyle::Call;
            let delims = t
                .get("content_args")
                .and_then(|a| a.get("string_delims"))
                .and_then(JsonValue::as_array)
                .and_then(|a| a.first())
                .and_then(JsonValue::as_array)
                .filter(|p| p.len() == 2)
                .and_then(|p| p[0].as_str().zip(p[1].as_str()));
            (f.str_open, f.str_close) = match delims {
                Some((a, b)) if !a.is_empty() && !b.is_empty() => (a.to_string(), b.to_string()),
                _ => ("\"".to_string(), "\"".to_string()),
            };
        }
        (f, None)
    }

    /// What the `response_template` of Gemma 4 says.
    pub(super) fn gemma4() -> Self {
        Self {
            think_open: "<|channel>thought\n".into(),
            think_close: "<channel|>".into(),
            tool_open: "<|tool_call>call:".into(),
            tool_close: "<tool_call|>".into(),
            style: CallStyle::Call,
            str_open: "<|\"|>".into(),
            str_close: "<|\"|>".into(),
        }
    }

    /// The opening of a forced call (`tool_choice` required: `name` empty; or a named function):
    /// what the content must start with.
    pub fn forced_prefix(&self, name: &str) -> String {
        let named = !name.is_empty();
        match self.style {
            // a call without a name cannot be opened: its name comes first
            CallStyle::Blocks if !named => String::new(),
            CallStyle::Blocks => blocks::forced_call_prefix(name),
            CallStyle::MuseGlimmer => muse_glimmer::forced_call_prefix(name),
            CallStyle::Call => format!(
                "{}{}",
                self.tool_open,
                if named {
                    format!("{name}{{")
                } else {
                    String::new()
                }
            ),
            CallStyle::Json => format!(
                "{}\n{{\"name\": \"{}",
                self.tool_open,
                if named {
                    format!("{name}\", \"arguments\": ")
                } else {
                    String::new()
                }
            ),
            // unnamed: the opening tag only, so the model writes `<function=NAME>` whole (cut
            // after `<function=` it does not continue with a bare name)
            CallStyle::Params if !named => format!("{}\n", self.tool_open),
            CallStyle::Params => format!("{}\n{FN_OPEN}{name}>\n", self.tool_open),
            CallStyle::MistralArgs if !named => self.tool_open.clone(),
            CallStyle::MistralArgs => format!("{}{name}{}", self.tool_open, self.tool_close),
        }
    }

    /// What opens a plain answer after the generation prompt, so that no reasoning comes before
    /// it (empty: this form has no such opening).
    pub fn answer_prefix(&self) -> &'static str {
        match self.style {
            CallStyle::MuseGlimmer => muse_glimmer::ANSWER_OPEN,
            CallStyle::Blocks => blocks::ANSWER_OPEN,
            CallStyle::Params | CallStyle::Json | CallStyle::Call | CallStyle::MistralArgs => "",
        }
    }

    /// Whether this form can write the opening of a forced call (`name` empty: `tool_choice`
    /// required, any function).
    pub fn can_force(&self, name: &str) -> bool {
        !self.forced_prefix(name).is_empty()
    }

    /// The tokens that end a reply of this form besides the model's own end-of-sequence ids.
    pub fn stop_markers(&self) -> &'static [&'static str] {
        match self.style {
            CallStyle::Blocks => &blocks::STOP_MARKERS,
            CallStyle::MuseGlimmer => &muse_glimmer::STOP_MARKERS,
            _ => &[],
        }
    }

    /// Whether `text` is part of one of this form's tags (a special token whose text must reach
    /// the parser).
    pub fn is_marker_piece(&self, text: &str) -> bool {
        if self.style == CallStyle::Blocks {
            return blocks::is_marker(text);
        }
        if self.style == CallStyle::MuseGlimmer {
            return muse_glimmer::is_marker(text);
        }
        !text.is_empty()
            && [
                &self.think_open,
                &self.think_close,
                &self.tool_open,
                &self.tool_close,
                &self.str_open,
                &self.str_close,
            ]
            .iter()
            .any(|m| m.contains(text))
    }
}

/// A regular expression that is one literal: its text (`None` when it has an operator).
fn regex_literal(re: &str) -> Option<String> {
    let mut o = String::new();
    let mut it = re.chars();
    while let Some(c) = it.next() {
        if c == '\\' {
            match it.next() {
                Some(e) if !e.is_alphanumeric() => o.push(e),
                _ => return None,
            }
        } else if ".*+?()[]{}^$|".contains(c) {
            return None;
        } else {
            o.push(c);
        }
    }
    Some(o)
}
