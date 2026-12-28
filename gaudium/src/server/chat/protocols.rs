//! Native Qwen4 and Mistral/Tekken chat protocol renderers and tool-call JSON shaping.

use super::media::{convert_messages, flag, object};
use super::render::{parse_tools, tool_setup};
use super::*;

/// The reasoning-effort levels of the Qwen4 protocol, as `/props` lists them.
pub const QWEN4_EFFORT_LEVELS: [&str; 4] = ["off", "low", "high", "xhigh"];

/// A request's `reasoning_effort` for the Qwen4 protocol: a level name (`none` is `off`), or the
/// number 0 (off).
pub(super) fn qwen4_effort_of(v: &JsonValue) -> Result<Qwen4Effort, String> {
    let levels = QWEN4_EFFORT_LEVELS.join(", ");
    match v {
        JsonValue::Str(s) if s == "none" => Ok(Qwen4Effort::Off),
        JsonValue::Str(s) => Qwen4Effort::parse(s).ok_or_else(|| {
            format!("reasoning_effort '{s}' is not a level of this model (its levels: {levels})")
        }),
        n @ (JsonValue::Int(_) | JsonValue::Float(_)) if n.as_f64() == Some(0.0) => {
            Ok(Qwen4Effort::Off)
        }
        _ => Err(format!(
            "reasoning_effort must be a level name for this model (its levels: {levels})"
        )),
    }
}

/// Whether the prompt ends inside a think block: the last think tag of the scaffolding is an
/// opening one (data segments are not looked at: a `</think>` a user typed closes nothing).
pub fn qwen4_reasoning_open(segs: &[Qwen4Segment]) -> bool {
    let mut open = false;
    for s in segs.iter().filter(|s| s.allow_special) {
        match (s.text.rfind(THINK_OPEN), s.text.rfind(THINK_CLOSE)) {
            (Some(o), Some(c)) => open = c < o,
            (Some(_), None) => open = true,
            (None, Some(_)) => open = false,
            (None, None) => {}
        }
    }
    open
}

/// The protocol's tool results of one run are put in the order of their calls, so their images
/// would no longer be in the order of the request's: at most one tool result of a run may hold
/// media.
pub(super) fn qwen4_check_tool_media(msgs: &[JsonValue]) -> Result<(), String> {
    let has_media = |m: &JsonValue| {
        m.get("content")
            .and_then(JsonValue::as_array)
            .is_some_and(|ps| {
                ps.iter()
                    .any(|p| p.get("type").and_then(JsonValue::as_str) != Some("text"))
            })
    };
    let mut in_run = 0usize;
    for m in msgs {
        if m.get("role").and_then(JsonValue::as_str) != Some("tool") {
            in_run = 0;
        } else if has_media(m) {
            in_run += 1;
            if in_run > 1 {
                return Err(
                    "images, videos or audio in more than one tool result of a run are not supported by this model's chat protocol".into(),
                );
            }
        }
    }
    Ok(())
}

/// Renders a chat-completions request body with the Qwen4 segment protocol: scaffolding and
/// message data are kept apart (`segments`), so that data is never tokenized as control tokens.
/// `format` is the model's output form (the opening of a forced tool call).
pub fn render_qwen4_chat(format: &OutputFormat, body: &JsonValue) -> Result<ChatPrompt, String> {
    if body.as_object().is_none() {
        return Err("the request body must be a JSON object".into());
    }
    let Some(raw_msgs) = body.get("messages") else {
        return Err("'messages' is required".into());
    };
    // (the protocol writes no date)
    day_of(body)?;
    let continue_final = flag(body, "continue_final_message").unwrap_or(false);
    // each text part stays a part of its own, as the protocol encodes it
    let (msgs, media) = convert_messages(raw_msgs, true)?;
    qwen4_check_tool_media(&msgs)?;
    let mut ignored = Vec::new();

    let kwargs = match body.get("chat_template_kwargs") {
        None | Some(JsonValue::Null) => None,
        Some(k @ JsonValue::Object(_)) => Some(k),
        Some(_) => return Err("chat_template_kwargs must be an object".into()),
    };
    let kw = |k: &str| {
        kwargs
            .and_then(|o| o.get(k))
            .filter(|v| !matches!(v, JsonValue::Null))
    };
    let kw_bool = |k: &str| match kw(k) {
        None => Ok(None),
        Some(JsonValue::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(format!("chat_template_kwargs.{k} must be true or false")),
    };
    // the template argument wins over the request field, as for a template model
    let mut reasoning_effort = kw("reasoning_effort")
        .or_else(|| body.get("reasoning_effort").filter(|v| !matches!(v, JsonValue::Null)))
        .map(qwen4_effort_of)
        .transpose()?;
    let mut enable_thinking = kw_bool("enable_thinking")?;
    let preserve_thinking = kw_bool("preserve_thinking")?;
    // a contradiction is refused before anything else changes the settings
    let thinks = qwen4_effective_effort(enable_thinking, reasoning_effort)? != Qwen4Effort::Off;

    let add_generation_prompt = flag(body, "add_generation_prompt").unwrap_or(!continue_final);
    if continue_final && add_generation_prompt {
        return Err("continue_final_message and add_generation_prompt cannot both be true".into());
    }

    let (tools, force_name, policy) = tool_setup(body, continue_final, &mut ignored)?;
    // a forced call opens the reply, so the model cannot reason first
    if policy.forces && !policy.thinking(thinks) {
        if thinks && (enable_thinking.is_some() || reasoning_effort.is_some()) {
            ignored
                .push("enable_thinking with a forced tool call (the call opens the reply)".into());
        }
        enable_thinking = Some(false);
        reasoning_effort = Some(Qwen4Effort::Off);
    }
    let offered: Vec<JsonValue> = tools
        .filter(|_| policy.offers)
        .and_then(JsonValue::as_array)
        .map(<[JsonValue]>::to_vec)
        .unwrap_or_default();
    let opts = Qwen4ChatOptions {
        add_generation_prompt,
        enable_thinking,
        reasoning_effort,
        preserve_thinking,
        continue_final,
    };
    let mut segs = format_qwen4_segments(&msgs, &offered, &opts)?;

    if continue_final {
        let final_content = msgs.last().and_then(|m| m.get("content"));
        if let Some(JsonValue::Array(parts)) = final_content {
            if parts
                .iter()
                .any(|p| p.get("type").and_then(JsonValue::as_str) != Some("text"))
            {
                return Err(
                    "continue_final_message: the final message must be text (it holds an image or a video)".into(),
                );
            }
        }
        // cut right after the final message's content: its closing scaffolding goes
        while segs.last().is_some_and(|s| {
            s.allow_special && s.tag.ends_with("/role") && !s.text.starts_with("<|im_start|>")
        }) {
            segs.pop();
        }
    }

    let mut forced_prefix = String::new();
    match policy.placement(qwen4_reasoning_open(&segs), format.can_force(&force_name)) {
        ForcePlace::FpPlace => {
            forced_prefix = format.forced_prefix(&force_name);
            // the call opening is scaffolding, the function name is data
            let open = format!("{TOOL_CALL_OPEN}\n");
            let (sp, dt) = match forced_prefix.strip_prefix(open.as_str()) {
                Some(rest) => (open.as_str(), rest),
                None => match forced_prefix.strip_prefix(format.tool_open.as_str()) {
                    Some(rest) => (format.tool_open.as_str(), rest),
                    None => ("", forced_prefix.as_str()),
                },
            };
            for (text, allow_special) in [(sp, true), (dt, false)] {
                if !text.is_empty() {
                    segs.push(Qwen4Segment {
                        text: text.to_string(),
                        allow_special,
                        trainable: false,
                        tag: "forced",
                    });
                }
            }
        }
        ForcePlace::FpInReasoning => {
            ignored.push("tool_choice with a template that always reasons (not forced)".into())
        }
        ForcePlace::FpCannotWrite => ignored.push(
            "tool_choice=required with a model whose calls open with their name (not forced; name the function to force it)".into(),
        ),
        ForcePlace::FpNone => {}
    }

    Ok(ChatPrompt {
        reasoning_open: qwen4_reasoning_open(&segs),
        reasoning_off: enable_thinking == Some(false) || !thinks,
        text: render_qwen4_string(&segs),
        tools: parse_tools(body, tools, policy),
        forced_prefix,
        single_call: flag(body, "parallel_tool_calls") == Some(false),
        continue_final,
        ignored,
        media,
        segments: Some(segs),
        typed: None,
    })
}

/// Renders a chat-completions request body with the Mistral v15 / Tekken segment protocol
/// (NemoChonk): control tokens are scaffolding, message data never injects control tokens,
/// `reasoning_effort` (`low`, `high`, `max`) and `response_format` JSON schemas go into
/// `[MODEL_SETTINGS]`, and tool calls follow `[TOOL_CALLS]NAME[ARGS]{...}`.
pub fn render_mistral_chat(
    format: &OutputFormat,
    body: &JsonValue,
    meta: Option<&crate::tokenizer::tekken::TekkenMeta>,
) -> Result<ChatPrompt, String> {
    if body.as_object().is_none() {
        return Err("the request body must be a JSON object".into());
    }
    let Some(raw_msgs) = body.get("messages") else {
        return Err("'messages' is required".into());
    };
    day_of(body)?;
    let continue_final = flag(body, "continue_final_message").unwrap_or(false);
    let (msgs, media) = convert_messages(raw_msgs, true)?;
    let mut ignored = Vec::new();

    let kwargs = match body.get("chat_template_kwargs") {
        None | Some(JsonValue::Null) => None,
        Some(k @ JsonValue::Object(_)) => Some(k),
        Some(_) => return Err("chat_template_kwargs must be an object".into()),
    };
    let kw = |k: &str| {
        kwargs
            .and_then(|o| o.get(k))
            .filter(|v| !matches!(v, JsonValue::Null))
    };

    let mut opts = MistralChatOptions::from_meta(meta);
    if let Some(v) = kw("reasoning_effort")
        .or_else(|| body.get("reasoning_effort").filter(|v| !matches!(v, JsonValue::Null)))
    {
        let Some(s) = v.as_str() else {
            let levels = if opts.allowed_efforts.is_empty() {
                MISTRAL_DEFAULT_EFFORT_LEVELS.join(", ")
            } else {
                opts.allowed_efforts.join(", ")
            };
            return Err(format!(
                "reasoning_effort must be a string level name for this model (supported: {levels})"
            ));
        };
        opts.reasoning_effort = Some(s.to_string());
    }
    if let Some(et) = kw("enable_thinking") {
        match et.as_bool() {
            Some(true) => {}
            Some(false) => {
                // Only refuse if the model's builder does not accept "none".
                if opts.allowed_efforts.iter().any(|l| l == "none") {
                    opts.reasoning_effort = Some("none".into());
                } else {
                    return Err(format!(
                        "enable_thinking=false is not supported by this model's Mistral v15 settings (supported reasoning_effort levels: {})",
                        opts.allowed_efforts.join(", ")
                    ));
                }
            }
            None => return Err("chat_template_kwargs.enable_thinking must be true or false".into()),
        }
    }
    // Validate reasoning_effort early.
    let eff = opts.resolve_effort()?;

    // Extract response_format json_schema / json_object for `[MODEL_SETTINGS]` when enabled.
    if opts.supports_json_schema {
        if let Some(rf) = body.get("response_format").filter(|v| !matches!(v, JsonValue::Null)) {
            let rf_type = rf
                .get("type")
                .and_then(JsonValue::as_str)
                .unwrap_or("text");
            match rf_type {
                "text" => {}
                "json_object" => {
                    opts.json_schema = Some(JsonValue::Object(vec![(
                        "anyOf".into(),
                        JsonValue::Array(vec![
                            JsonValue::Object(vec![("type".into(), JsonValue::Str("object".into()))]),
                            JsonValue::Object(vec![("type".into(), JsonValue::Str("array".into()))]),
                        ]),
                    )]));
                }
                "json_schema" => {
                    if let Some(schema) = rf.get("json_schema").and_then(|j| j.get("schema")) {
                        if !matches!(schema, JsonValue::Null) {
                            opts.json_schema = Some(schema.clone());
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let add_generation_prompt = flag(body, "add_generation_prompt").unwrap_or(!continue_final);
    if continue_final && add_generation_prompt {
        return Err("continue_final_message and add_generation_prompt cannot both be true".into());
    }
    opts.continue_final = continue_final;

    let (tools, force_name, policy) = tool_setup(body, continue_final, &mut ignored)?;
    let offered: Vec<JsonValue> = tools
        .filter(|_| policy.offers)
        .and_then(JsonValue::as_array)
        .map(<[JsonValue]>::to_vec)
        .unwrap_or_default();

    let mut segs = format_mistral_segments(&msgs, &offered, &opts)?;

    if continue_final {
        let final_content = msgs.last().and_then(|m| m.get("content"));
        if let Some(JsonValue::Array(parts)) = final_content {
            if parts
                .iter()
                .any(|p| p.get("type").and_then(JsonValue::as_str) != Some("text"))
            {
                return Err(
                    "continue_final_message: the final message must be text (it holds an image or a video)".into(),
                );
            }
        }
    }

    let mut forced_prefix = String::new();
    match policy.placement(false, format.can_force(&force_name)) {
        ForcePlace::FpPlace => {
            forced_prefix = format.forced_prefix(&force_name);
            // `[TOOL_CALLS]` and `[ARGS]` are scaffolding; function name is data.
            if let Some(rest) = forced_prefix.strip_prefix(format.tool_open.as_str()) {
                segs.push(ChatSegment {
                    text: format.tool_open.clone(),
                    allow_special: true,
                    trainable: false,
                    tag: "forced",
                });
                if let Some(name) = rest.strip_suffix(format.tool_close.as_str()) {
                    if !name.is_empty() {
                        segs.push(ChatSegment {
                            text: name.to_string(),
                            allow_special: false,
                            trainable: false,
                            tag: "forced",
                        });
                    }
                    segs.push(ChatSegment {
                        text: format.tool_close.clone(),
                        allow_special: true,
                        trainable: false,
                        tag: "forced",
                    });
                } else if !rest.is_empty() {
                    segs.push(ChatSegment {
                        text: rest.to_string(),
                        allow_special: false,
                        trainable: false,
                        tag: "forced",
                    });
                }
            }
        }
        ForcePlace::FpInReasoning => {
            ignored.push("tool_choice with a template that always reasons (not forced)".into())
        }
        ForcePlace::FpCannotWrite => ignored.push(
            "tool_choice=required with a model whose calls open with their name (not forced; name the function to force it)".into(),
        ),
        ForcePlace::FpNone => {}
    }

    Ok(ChatPrompt {
        reasoning_open: false,
        reasoning_off: eff.as_deref() == Some("none"),
        text: render_mistral_string(&segs),
        tools: parse_tools(body, tools, policy),
        forced_prefix,
        single_call: flag(body, "parallel_tool_calls") == Some(false),
        continue_final,
        ignored,
        media,
        segments: Some(segs),
        typed: None,
    })
}

/// An assistant message of a conversation, as a client sends it back (`tool_calls` with JSON
/// text arguments).
pub fn tool_calls_json(calls: &[crate::server::outparse::ToolCall]) -> JsonValue {
    JsonValue::Array(
        calls
            .iter()
            .map(|c| {
                object(vec![
                    ("id", JsonValue::Str(c.id.clone())),
                    ("type", JsonValue::Str("function".into())),
                    (
                        "function",
                        object(vec![
                            ("name", JsonValue::Str(c.name.clone())),
                            ("arguments", JsonValue::Str(c.arguments.clone())),
                        ]),
                    ),
                ])
            })
            .collect(),
    )
}

/// A small ChatML-style template with tools, tool calls and tool results (the tests' own).
#[cfg(test)]
pub(in crate::server) const TEST_TEMPLATE: &str = r#"{%- if tools %}
    {{- '<|im_start|>system\n# Tools\n<tools>' }}
    {%- for tool in tools %}
        {{- '\n' ~ (tool | tojson) }}
    {%- endfor %}
    {{- '\n</tools><|im_end|>\n' }}
{%- endif %}
{%- for m in messages %}
    {%- if m.role == 'tool' %}
        {{- '<|im_start|>user\n<tool_response>\n' ~ m.content ~ '\n</tool_response><|im_end|>\n' }}
    {%- else %}
        {{- '<|im_start|>' ~ m.role ~ '\n' ~ (m.content or '') }}
        {%- for tc in m.tool_calls or [] %}
            {{- '<tool_call>\n<function=' ~ tc.function.name ~ '>\n' }}
            {%- for k, v in tc.function.arguments | items %}
                {{- '<parameter=' ~ k ~ '>\n' ~ (v if v is string else v | tojson) ~ '\n</parameter>\n' }}
            {%- endfor %}
            {{- '</function>\n</tool_call>' }}
        {%- endfor %}
        {%- if not (loop.last and continue_final_message is defined) %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- else %}
        {{- '<think>\n' }}
    {%- endif %}
{%- endif %}"#;

/// A small template with an effort setting: three levels, the highest by default, anything
/// else raises (the tests' own).
#[cfg(test)]
pub(in crate::server) const EFFORT_TEMPLATE: &str = r#"{%- set thinking = enable_thinking is undefined or enable_thinking %}
{%- if thinking %}
    {%- set level = reasoning_effort | default('xhigh') %}
    {%- if level not in ('low', 'medium', 'xhigh') %}
        {{- raise_exception('No effort ' ~ level ~ ' here.') }}
    {%- endif %}
    {%- if level != 'medium' %}
        {{- '<|im_start|>system\nThink at ' ~ level ~ '.<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- for m in messages %}
    {{- '<|im_start|>' ~ m.role ~ '\n' ~ m.content ~ '<|im_end|>\n' }}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' ~ ('<think>\n' if thinking else '<think>\n\n</think>\n\n') }}
{%- endif %}"#;

/// A small template in the message-block form: typed blocks, an effort block whose level is a
/// name or a number (0 = no reasoning), and the reasoning flag ignored (the tests' own).
#[cfg(test)]
pub(in crate::server) const BLOCK_TEMPLATE: &str = r#"{%- set levels = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99} -%}
{%- macro effort() -%}
{%- set e = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}
{%- set n = levels[e | trim] if e is string else e | float -%}
{%- if n is undefined or n < 0.0 or n > 0.99 -%}{{ raise_exception("Unknown effort: " ~ e) }}{%- endif -%}
<|message_system|><|content_text|>Effort: {{ n }}<|end_message|>
{%- endmacro -%}
{%- if tools -%}<|message_system|>tool_declare<|content_xml|>{{ tools | tojson(sort_keys=true, separators=(",", ":")) }}<|end_message|>{%- endif -%}
{{- effort() -}}
{%- for m in messages -%}
{%- set r = "<|message_model|>" if m.role == "assistant" else "<|message_" ~ m.role ~ "|>" -%}
{%- if m.content is string and m.content -%}{{ r }}<|content_text|>{{ m.content }}<|end_message|>
{%- elif m.content is sequence -%}{%- for p in m.content -%}{{ r }}{{ "<|content_image|><|unused_200054|>" if p.type == "image" else "<|content_text|>" ~ p.text }}<|end_message|>{%- endfor -%}
{%- endif -%}
{%- for tc in m.tool_calls or [] -%}<|message_model|>{{ tc.function.name }}<|content_invoke_tool_json|>{"name":{{ tc.function.name | tojson }},"args":{{ tc.function.arguments | tojson(sort_keys=true, separators=(",", ":")) }}}<|end_message|>{%- endfor -%}
{%- if m.role == "assistant" -%}<|content_model_end_sampling|>{%- endif -%}
{%- endfor -%}"#;

