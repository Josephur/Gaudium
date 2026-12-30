//! Chat request -> prompt: the request's messages and tools become the context of the model's
//! own chat template (what the reference tokenizer library's `apply_chat_template` gets), which
//! is rendered to the prompt text.
//!
//! The tool-choice decisions (are the tools offered, is a call forced, may the model reason
//! first) come from the verified core (`core::tool_calls::ToolPolicy`).

use std::path::Path;

use super::jinja::{self, Template, Value};
use super::outparse::{CallStyle, OutputFormat};
use crate::core::effort::{Effort, EffortForm, EffortLevels, NumberEffort, OFF};
use crate::core::tool_calls::{ForcePlace, ToolChoice, ToolPolicy};
use crate::json::{parse_json, JsonValue};
use crate::model_text::mistral_chat::{
    format_mistral_segments, render_mistral_string, ChatSegment, MistralChatOptions,
    MISTRAL_DEFAULT_EFFORT_LEVELS,
};
use crate::model_text::qwen4_chat::{
    format_qwen4_segments, qwen4_effective_effort, render_qwen4_string, Qwen4ChatOptions,
    Qwen4Effort, Qwen4Segment, THINK_CLOSE, THINK_OPEN, TOOL_CALL_OPEN,
};
use crate::model_text::ModelText;
use crate::vision::media::{DataUrl, LeftOut, MediaKind, MediaPart, MediaRef};

/// A model's chat template with what rendering and parsing its turns needs.
#[derive(Debug)]
pub struct ChatTemplate {
    template: Template,
    source: String,
    /// The special-token strings the template may name (`bos_token`, `eos_token`, ...).
    tokens: Vec<(String, String)>,
    /// How the family writes its reasoning and its tool calls.
    pub format: OutputFormat,
    /// The template renders a tool list.
    pub supports_tools: bool,
    /// The levels of the effort scale the template accepts for `reasoning_effort`.
    pub effort: EffortLevels,
    /// How the template takes reasoning off and numeric efforts.
    pub effort_form: EffortForm,
    /// The template reads the reasoning flag and leaves reasoning off when it is not given.
    pub off_by_default: bool,
    /// The template reads the reasoning flag and leaves reasoning off when it says so.
    reads_off: bool,
}

impl ChatTemplate {
    /// Builds from the template text and the parsed `tokenizer_config.json` (when there is one).
    /// The second value is a note for the log (an output form that was not understood).
    pub fn from_parts(
        source: &str,
        tokenizer_config: Option<&JsonValue>,
    ) -> Result<(Self, Option<String>), String> {
        let template = Template::parse(source).map_err(|e| e.to_string())?;
        let mut tokens = Vec::new();
        if let Some(entries) = tokenizer_config.and_then(JsonValue::as_object) {
            for (k, v) in entries {
                if k.len() < 7 || !k.ends_with("_token") {
                    continue;
                }
                // a token is a string, or an object with its `content`
                if let Some(s) = v
                    .as_str()
                    .or_else(|| v.get("content").and_then(JsonValue::as_str))
                {
                    tokens.push((k.clone(), s.to_string()));
                }
            }
        }
        if tokens.is_empty() {
            // no tokenizer configuration: the names a ChatML template may use
            tokens.push(("eos_token".into(), "<|im_end|>".into()));
            tokens.push(("pad_token".into(), "<|endoftext|>".into()));
        }
        let (format, note) = OutputFormat::detect(tokenizer_config, source);
        let mut t = Self {
            template,
            source: source.to_string(),
            tokens,
            format,
            supports_tools: source.contains("tools"),
            effort: EffortLevels::NONE,
            effort_form: EffortForm::default(),
            off_by_default: false,
            reads_off: false,
        };
        if source.contains("enable_thinking") {
            let off = t.probe(None, Some(false)).ok();
            let differs = off != t.probe(None, Some(true)).ok();
            t.off_by_default = differs && off == t.probe(None, None).ok();
            t.reads_off = differs && off.is_some();
        }
        if source.contains("reasoning_effort") {
            t.effort = t.detect_effort();
            t.effort_form = t.detect_effort_form();
        }
        Ok((t, note))
    }

    /// Whether the template's text has `marker` in it.
    pub(super) fn names(&self, marker: &str) -> bool {
        self.source.contains(marker)
    }

    /// A one-message chat rendered with reasoning on and `reasoning_effort` set to `level`.
    fn probe_effort(&self, level: &str) -> Result<String, jinja::Error> {
        self.probe(Some(Value::str(level)), Some(true))
    }

    /// A one-message chat rendered with the reasoning flag `thinking` and `reasoning_effort`
    /// set to `effort` (`None`: not set).
    fn probe(&self, effort: Option<Value>, thinking: Option<bool>) -> Result<String, jinja::Error> {
        let mut ctx: Vec<(String, Value)> = vec![
            (
                "messages".into(),
                Value::from_json(&parse_json(r#"[{"role":"user","content":"Hi"}]"#).unwrap()),
            ),
            ("add_generation_prompt".into(), Value::Bool(true)),
        ];
        for (k, v) in &self.tokens {
            ctx.push((k.clone(), Value::str(v)));
        }
        if let Some(thinking) = thinking {
            ctx.push(("enable_thinking".into(), Value::Bool(thinking)));
        }
        if let Some(e) = effort {
            ctx.push(("reasoning_effort".into(), e));
        }
        self.template.render(ctx)
    }

    /// The request's word for the least reasoning this template can be asked for: `none`
    /// where the reasoning can be switched off (the flag, or an off level), else the lowest of
    /// its effort levels. A short background reply and a probes calibration ask for it.
    pub(crate) fn least_effort(&self) -> &'static str {
        let form = self.effort_form;
        if !form.reads_flag && !form.off_level {
            if let Some(level) = self.effort.advertised().first() {
                return level;
            }
        }
        OFF
    }

    /// Whether a request can switch the reasoning off, with the flag or an off level.
    pub(crate) fn can_answer_directly(&self) -> bool {
        self.reads_off || self.effort_form.off_level
    }

    /// The off level, numbers and the flag, found like the levels: a value is accepted when the
    /// template renders with it and tells it apart from a value it cannot know.
    fn detect_effort_form(&self) -> EffortForm {
        let unknown = self.probe_effort("gaudium-unknown-effort").ok();
        let accepted = |v: Value| match (self.probe(Some(v), Some(true)), &unknown) {
            (Ok(text), Some(u)) => text != *u,
            (Ok(_), None) => true,
            (Err(_), _) => false,
        };
        EffortForm {
            off_level: accepted(Value::str(OFF)),
            numbers: accepted(Value::Float(0.5)),
            reads_flag: self.probe(None, Some(true)).ok() != self.probe(None, Some(false)).ok(),
        }
    }

    /// The template renders with this level (it does not raise).
    pub fn effort_renders(&self, level: &str) -> bool {
        self.probe_effort(level).is_ok()
    }

    /// The levels the template accepts, found by rendering it with each level of the scale: a
    /// level is accepted when the render succeeds and the template tells it apart from a value
    /// it cannot know (that value raises, or renders differently). A level is never reported
    /// unless the template rendered with it.
    fn detect_effort(&self) -> EffortLevels {
        let unknown = self.probe_effort("gaudium-unknown-effort").ok();
        EffortLevels::from_fn(|level| match (self.probe_effort(level), &unknown) {
            (Ok(text), Some(u)) => text != *u,
            (Ok(_), None) => true,
            (Err(_), _) => false,
        })
    }

    /// Reads a model path (a checkpoint directory: `chat_template.jinja`, else the
    /// `chat_template` of its `tokenizer_config.json`; a GGUF file: its `tokenizer.chat_template`).
    /// `Ok(None)`: the model has no template.
    pub fn load(path: &Path) -> Result<Option<(Self, Option<String>)>, String> {
        Self::load_model(&ModelText::open(path)?)
    }

    /// The template of a model's text resources (`ModelText::chat_template`).
    pub fn load_model(text: &ModelText) -> Result<Option<(Self, Option<String>)>, String> {
        match text.chat_template() {
            (Some(s), config) => Self::from_parts(&s, config.as_ref()).map(Some),
            (None, _) => Ok(None),
        }
    }

    /// The text of a special token the template names (`bos_token`, `eos_token`).
    pub fn token(&self, name: &str) -> &str {
        self.tokens
            .iter()
            .find(|(k, _)| k == name)
            .map_or("", |(_, v)| v.as_str())
    }
}

/// A rendered chat request.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatPrompt {
    pub text: String,
    /// The prompt ends inside the family's reasoning opening (the model starts in its reasoning).
    pub reasoning_open: bool,
    /// Reasoning is off for this request, asked for or by the template's default: the model may
    /// not be offered a reasoning block where the prompt leaves one possible.
    pub reasoning_off: bool,
    /// The tool list the reply is parsed against; `None`: tool blocks are plain content.
    pub tools: Option<JsonValue>,
    /// The opening of a forced tool call or of an answer without reasoning, already at the end of
    /// `text`; fed to the output parser
    /// before the generated text.
    pub forced_prefix: String,
    /// `parallel_tool_calls` false: the reply ends after its first call.
    pub single_call: bool,
    /// The reply continues the final message.
    pub continue_final: bool,
    /// Request fields that were accepted but not applied.
    pub ignored: Vec<String>,
    /// The request's images and videos in the order of their placeholders in `text`.
    pub media: Vec<MediaPart>,
    /// A model with a segment protocol (Qwen4): `text` cut into scaffolding and data, each
    /// tokenized with its own special-token flag (`None`: `text` is tokenized whole, with
    /// special tokens recognized).
    pub segments: Option<Vec<Qwen4Segment>>,
    /// The message data holds media markers, which stay text (`None`: it holds none, or the model has
    /// a segment protocol).
    pub typed: Option<super::typed_markers::Typed>,
}

mod media;
mod protocols;
mod render;
#[cfg(test)]
mod protocol_tests;
#[cfg(test)]
mod tests;

pub use media::{is_media_part, without_untaken, Untaken};
pub(super) use media::{convert_tool_call, last_user, NEEDS_FILE_DATA};
pub use render::render_chat;
pub(super) use render::day_of;
#[allow(unused_imports)]
pub use protocols::qwen4_reasoning_open;
pub use protocols::{
    render_mistral_chat, render_qwen4_chat, tool_calls_json, QWEN4_EFFORT_LEVELS,
};
#[cfg(test)]
pub(super) use protocols::{BLOCK_TEMPLATE, EFFORT_TEMPLATE, TEST_TEMPLATE};
