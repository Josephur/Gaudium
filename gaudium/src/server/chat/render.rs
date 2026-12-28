//! Jinja chat template rendering, tool-choice policy resolution, and date injection.

use super::media::{convert_messages, flag, set};
use super::*;

pub(super) fn tool_name(tool: &JsonValue) -> Option<&str> {
    tool.get("function")
        .unwrap_or(tool)
        .get("name")
        .and_then(JsonValue::as_str)
}

/// `tool_choice` of the request: the choice and, for a named function, its name.
pub(super) fn parse_tool_choice(body: &JsonValue) -> Result<(ToolChoice, String), String> {
    match body.get("tool_choice") {
        None | Some(JsonValue::Null) => Ok((ToolChoice::TcAuto, String::new())),
        Some(JsonValue::Str(s)) => match s.as_str() {
            "auto" => Ok((ToolChoice::TcAuto, String::new())),
            "none" => Ok((ToolChoice::TcNone, String::new())),
            "required" => Ok((ToolChoice::TcRequired, String::new())),
            _ => Err("tool_choice must be \"auto\", \"none\", \"required\" or {\"type\": \"function\", \"function\": {\"name\": ...}}".into()),
        },
        Some(tc @ JsonValue::Object(_)) => match tool_name(tc).filter(|n| !n.is_empty()) {
            Some(name) => Ok((ToolChoice::TcNamed, name.to_string())),
            None => Err("tool_choice: a named tool choice needs function.name".into()),
        },
        Some(_) => Err("tool_choice must be a string or an object".into()),
    }
}

/// The day a request names in `gaudium_date`: a template that writes the date into the prompt is told this
/// one, not the clock's. A chat that keeps its day keeps its prompt: with another day in front, all of it
/// would be read again.
pub(in crate::server) fn day_of(body: &JsonValue) -> Result<Option<i64>, String> {
    match body.get("gaudium_date") {
        None | Some(JsonValue::Null) => Ok(None),
        Some(day) => match day.as_str().and_then(jinja::day_start) {
            Some(start) => Ok(Some(start)),
            None => Err("gaudium_date must be a day such as \"2026-12-24\"".into()),
        },
    }
}

/// Renders a chat-completions request body with the model's template.
pub fn render_chat(t: &ChatTemplate, body: &JsonValue) -> Result<ChatPrompt, String> {
    if body.as_object().is_none() {
        return Err("the request body must be a JSON object".into());
    }
    let Some(raw_msgs) = body.get("messages") else {
        return Err("'messages' is required".into());
    };
    let day = day_of(body)?;
    let continue_final = flag(body, "continue_final_message").unwrap_or(false);
    // a block template renders each text part as its own block (a continued final message is
    // cut after its text, which must then be one string)
    let keep_lists = t.format.style == CallStyle::Blocks && !continue_final;
    let (msgs, media) = convert_messages(raw_msgs, keep_lists)?;
    let mut ignored = Vec::new();

    let mut kwargs = match body.get("chat_template_kwargs") {
        None | Some(JsonValue::Null) => JsonValue::Object(Vec::new()),
        Some(k @ JsonValue::Object(_)) => k.clone(),
        Some(_) => return Err("chat_template_kwargs must be an object".into()),
    };
    // the request's effort turned reasoning off
    let mut effort_off = false;
    if let Some(n @ (JsonValue::Int(_) | JsonValue::Float(_))) = body.get("reasoning_effort") {
        if kwargs.get("reasoning_effort").is_none() {
            match t.effort_form.number(n.as_f64() == Some(0.0)) {
                NumberEffort::Pass { thinks } => {
                    effort_off = !thinks;
                    if kwargs.get("enable_thinking").is_none() {
                        set(&mut kwargs, "enable_thinking", JsonValue::Bool(thinks));
                    }
                    set(&mut kwargs, "reasoning_effort", n.clone());
                }
                NumberEffort::Refuse => return Err(format!(
                    "reasoning_effort must be a level name for this model (its levels: none{}{})",
                    if t.effort.supported() { ", " } else { "" },
                    t.effort.advertised().join(", ")
                )),
            }
        }
    }
    if let Some(effort) = body.get("reasoning_effort").and_then(JsonValue::as_str) {
        if kwargs.get("reasoning_effort").is_none() {
            // the verified plan: reasoning off, on at one of the template's levels, or on alone
            let plan = t.effort.plan(effort);
            effort_off = plan == Effort::Off;
            let (thinks, level) = match plan {
                Effort::Off => (false, None),
                Effort::Level(l) => (true, Some(l)),
                Effort::ThinkOnly => (true, None),
                Effort::Refuse => {
                    return Err(format!(
                        "reasoning_effort '{effort}' is not a level of this model (its levels: none, {})",
                        t.effort.advertised().join(", ")
                    ))
                }
            };
            if kwargs.get("enable_thinking").is_none() {
                set(&mut kwargs, "enable_thinking", JsonValue::Bool(thinks));
            }
            if let Some(level) = level {
                set(
                    &mut kwargs,
                    "reasoning_effort",
                    JsonValue::Str(level.into()),
                );
            }
        }
    }

    let add_generation_prompt = flag(body, "add_generation_prompt").unwrap_or(!continue_final);
    if continue_final && add_generation_prompt {
        return Err("continue_final_message and add_generation_prompt cannot both be true".into());
    }

    let (tools, force_name, policy) = tool_setup(body, continue_final, &mut ignored)?;
    // a forced call opens the reply, so the model cannot reason first
    let wants_thinking = kwargs.get("enable_thinking").and_then(JsonValue::as_bool);
    if policy.forces && !policy.thinking(wants_thinking.unwrap_or(true)) {
        if wants_thinking == Some(true) {
            ignored
                .push("enable_thinking with a forced tool call (the call opens the reply)".into());
        }
        set(&mut kwargs, "enable_thinking", JsonValue::Bool(false));
    }
    // reasoning off reaches a template that ignores the flag through its off level
    let off =
        effort_off || kwargs.get("enable_thinking").and_then(JsonValue::as_bool) == Some(false);
    let by_level = t
        .effort_form
        .off_by_level(off, kwargs.get("reasoning_effort").is_some());
    if by_level {
        set(&mut kwargs, "reasoning_effort", JsonValue::Str(OFF.into()));
    }
    // a template that cannot switch reasoning off: its lowest level, and the answer opened for
    // the model where nothing but an answer can follow (a forced call opens the reply itself,
    // and keeps the rest of the prompt as the turns before it had it)
    let asked_off = effort_off || wants_thinking == Some(false);
    let no_switch = asked_off
        && !t.effort_form.reads_flag
        && !t.effort_form.off_level;
    if no_switch && kwargs.get("reasoning_effort").is_none() {
        if let Some(level) = t.effort.advertised().first() {
            set(&mut kwargs, "reasoning_effort", JsonValue::Str((*level).into()));
        }
    }
    // an off level a model may still reason at (it opens its own blocks): the same opening
    let open_answer = (no_switch || (asked_off && (by_level || effort_off)))
        && add_generation_prompt
        && !(tools.is_some() && policy.offers)
        && !holds_json(body);

    let mut ctx: Vec<(String, Value)> = vec![(
        "messages".into(),
        Value::from_json(&JsonValue::Array(msgs.clone())),
    )];
    if let Some(tools) = tools.filter(|_| policy.offers) {
        ctx.push(("tools".into(), Value::from_json(tools)));
    }
    ctx.push((
        "add_generation_prompt".into(),
        Value::Bool(add_generation_prompt),
    ));
    for (k, v) in &t.tokens {
        ctx.push((k.clone(), Value::str(v)));
    }
    for (k, v) in kwargs.as_object().unwrap_or(&[]) {
        ctx.retain(|(name, _)| name != k);
        ctx.push((k.clone(), Value::from_json(v)));
    }
    let mut text = t.template.render_on(ctx, day).map_err(|e| match e {
        jinja::Error::Raised(m) => format!("chat template: {m}"),
        other => format!("chat template error: {other}"),
    })?;

    if continue_final {
        // cut the rendered text right after the final message's content
        let final_content = msgs.last().and_then(|m| m.get("content"));
        if matches!(final_content, Some(JsonValue::Array(_))) {
            return Err(
                "continue_final_message: the final message must be text (it holds an image or a video)".into(),
            );
        }
        let final_text = final_content.and_then(JsonValue::as_str).unwrap_or("");
        let ws = |c: char| c.is_ascii_whitespace();
        let stripped = final_text.trim_matches(ws);
        let Some(loc) = text.rfind(stripped) else {
            return Err(
                "continue_final_message: the final message does not appear in the rendered chat"
                    .into(),
            );
        };
        let lstripped = final_text.trim_start_matches(ws);
        let keep = if text[loc..].starts_with(lstripped) {
            lstripped.len()
        } else {
            stripped.len()
        };
        text.truncate(loc + keep);
    }

    let reasoning_open = |text: &str| match (
        text.rfind(&t.format.think_open),
        text.rfind(&t.format.think_close),
    ) {
        (Some(open), Some(close)) => close < open,
        (Some(_), None) => true,
        _ => false,
    };
    let mut forced_prefix = String::new();
    let in_reasoning = reasoning_open(&text);
    match policy.placement(in_reasoning, t.format.can_force(&force_name)) {
        ForcePlace::FpPlace => {
            forced_prefix = t.format.forced_prefix(&force_name);
            text.push_str(&forced_prefix);
        }
        // the template opened the reasoning anyway: the call cannot be placed
        ForcePlace::FpInReasoning => {
            ignored.push("tool_choice with a template that always reasons (not forced)".into())
        }
        // the model writes a call's name first, so a call to any tool cannot be opened for it
        ForcePlace::FpCannotWrite => ignored.push(
            "tool_choice=required with a model whose calls open with their name (not forced; name the function to force it)".into(),
        ),
        ForcePlace::FpNone => {}
    }
    if open_answer && forced_prefix.is_empty() && !in_reasoning {
        forced_prefix = t.format.answer_prefix().into();
        text.push_str(&forced_prefix);
    }

    Ok(ChatPrompt {
        reasoning_open: reasoning_open(&text),
        reasoning_off: off || t.off_by_default && kwargs.get("enable_thinking").is_none(),
        text,
        tools: parse_tools(body, tools, policy),
        forced_prefix,
        single_call: flag(body, "parallel_tool_calls") == Some(false),
        continue_final,
        ignored,
        media,
        segments: None,
        typed: None,
    })
}

/// The request holds its reply to a JSON form, whose grammar starts at the reply's first byte.
pub(super) fn holds_json(body: &JsonValue) -> bool {
    body.get("response_format")
        .and_then(|f| f.get("type"))
        .and_then(JsonValue::as_str)
        .is_some_and(|k| k != "text")
}

/// The request's tool list (`None`: none, or empty), the function a named `tool_choice` forces,
/// and the verified tool policy. A request the policy refuses, or one naming a function that is
/// not in its tools, is an error; a choice that cannot apply is noted in `ignored`.
pub(super) fn tool_setup<'a>(
    body: &'a JsonValue,
    continue_final: bool,
    ignored: &mut Vec<String>,
) -> Result<(Option<&'a JsonValue>, String, ToolPolicy), String> {
    let tools = body
        .get("tools")
        .filter(|t| t.as_array().is_some_and(|a| !a.is_empty()));
    let (choice, force_name) = parse_tool_choice(body)?;
    let Some(policy) = ToolPolicy::decide(choice, tools.is_some(), continue_final) else {
        let word = if choice == ToolChoice::TcNamed {
            "function"
        } else {
            "required"
        };
        return Err(format!(
            "tool_choice '{word}' needs a non-empty 'tools' list"
        ));
    };
    if choice == ToolChoice::TcNamed {
        let known = tools
            .and_then(JsonValue::as_array)
            .is_some_and(|a| a.iter().any(|x| tool_name(x) == Some(force_name.as_str())));
        if !known {
            return Err(format!(
                "tool_choice names the function '{force_name}', which is not in 'tools'"
            ));
        }
        if continue_final {
            ignored.push("tool_choice=function with continue_final_message (not forced)".into());
        }
    } else if choice == ToolChoice::TcRequired && continue_final {
        ignored.push("tool_choice=required with continue_final_message (not forced)".into());
    }
    Ok((tools, force_name, policy))
}

/// The tools the reply is parsed against: the offered tools, plus tools known but not rendered.
pub(super) fn parse_tools(body: &JsonValue, tools: Option<&JsonValue>, policy: ToolPolicy) -> Option<JsonValue> {
    let mut parse_tools = tools.filter(|_| policy.offers).cloned();
    if let Some(hidden) = body
        .get("gaudium_hidden_tools")
        .and_then(JsonValue::as_array)
        .filter(|a| !a.is_empty() && policy.offers)
    {
        let mut all = parse_tools
            .as_ref()
            .and_then(JsonValue::as_array)
            .map(<[JsonValue]>::to_vec)
            .unwrap_or_default();
        all.extend(hidden.iter().cloned());
        parse_tools = Some(JsonValue::Array(all));
    }
    parse_tools
}

