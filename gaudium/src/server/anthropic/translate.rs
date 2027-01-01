//! Messages API request translation: `mcp_servers`, `mcp_toolset`, client tools,
//! `tool_choice`, `thinking`, `output_config`, and chat-completions body assembly.

use super::super::mcp_client::{model_name, ServerSpec, ToolFilter};
use super::content::{convert_assistant, convert_user, system_text};
use super::{at, bad, kind, obj, present, s, text_of, MIN_THINKING_BUDGET, R};
use crate::json::JsonValue;

/// A request's `mcp_servers` (the MCP connector): the servers and, from the older form, which of
/// their tools are offered (`tool_configuration`).
fn mcp_servers(body: &JsonValue) -> R<Vec<ServerSpec>> {
    let list = match body.get("mcp_servers") {
        None | Some(JsonValue::Null) => return Ok(Vec::new()),
        Some(JsonValue::Array(a)) => a,
        Some(_) => return bad("mcp_servers: must be an array"),
    };
    let mut out: Vec<ServerSpec> = Vec::new();
    for (i, x) in list.iter().enumerate() {
        let p = at("mcp_servers", i);
        if x.as_object().is_none() {
            return bad(format!("{p}: must be an object"));
        }
        match x.get("type").and_then(JsonValue::as_str) {
            Some("url") => {}
            Some(t) => return bad(format!("{p}.type: '{t}' is not supported (only \"url\" is)")),
            None => return bad(format!("{p}.type: Field required (\"url\")")),
        }
        let url = text_of(x, "url", &p)?.to_string();
        let name = text_of(x, "name", &p)?.to_string();
        if name.is_empty() {
            return bad(format!("{p}.name: must not be empty"));
        }
        if out.iter().any(|o| o.name == name) {
            return bad(format!("{p}.name: '{name}' names another server too (names must be unique)"));
        }
        let token = match present(x, "authorization_token") {
            None => None,
            Some(JsonValue::Str(t)) => Some(t),
            Some(_) => return bad(format!("{p}.authorization_token: must be a string")),
        };
        let mut filter = ToolFilter::default();
        if let Some(tc) = present(x, "tool_configuration") {
            let tp = format!("{p}.tool_configuration");
            if tc.as_object().is_none() {
                return bad(format!("{tp}: must be an object"));
            }
            if let Some(e) = present(&tc, "enabled") {
                filter.enabled = e
                    .as_bool()
                    .ok_or_else(|| format!("{tp}.enabled: must be a boolean"))?;
            }
            if let Some(list) = present(&tc, "allowed_tools") {
                let Some(names) = list.as_array().filter(|a| a.iter().all(|n| n.as_str().is_some())) else {
                    return bad(format!("{tp}.allowed_tools: must be an array of tool names"));
                };
                // an allow-list offers the tools it names only
                let on = filter.enabled;
                filter.enabled = false;
                filter.configs = names
                    .iter()
                    .filter_map(JsonValue::as_str)
                    .map(|n| (n.to_string(), Some(on), None))
                    .collect();
            }
        }
        out.push(ServerSpec {
            name,
            url,
            token,
            filter,
        });
    }
    Ok(out)
}

/// One per-tool setting object of an `mcp_toolset` (`enabled`, `defer_loading`).
fn tool_setting(v: &JsonValue, p: &str) -> R<(Option<bool>, Option<bool>)> {
    if v.as_object().is_none() {
        return bad(format!("{p}: must be an object"));
    }
    let flag = |k: &str| -> R<Option<bool>> {
        match present(v, k) {
            None => Ok(None),
            Some(JsonValue::Bool(b)) => Ok(Some(b)),
            Some(_) => bad(format!("{p}.{k}: must be a boolean")),
        }
    };
    Ok((flag("enabled")?, flag("defer_loading")?))
}

/// An `mcp_toolset` tool: which tools of the server it names are offered, and which are held
/// back for a tool search. It replaces the server's `tool_configuration`.
fn apply_toolset(x: &JsonValue, p: &str, servers: &mut [ServerSpec], seen: &mut Vec<String>) -> R<()> {
    let name = text_of(x, "mcp_server_name", p)?;
    let Some(server) = servers.iter_mut().find(|s| s.name == name) else {
        return bad(format!("{p}.mcp_server_name: '{name}' is not in mcp_servers"));
    };
    if seen.iter().any(|n| n == name) {
        return bad(format!("{p}: the server '{name}' has another mcp_toolset too (one per server)"));
    }
    seen.push(name.to_string());
    let mut filter = ToolFilter::default();
    if let Some(d) = present(x, "default_config") {
        let (e, l) = tool_setting(&d, &format!("{p}.default_config"))?;
        filter.enabled = e.unwrap_or(true);
        filter.defer = l.unwrap_or(false);
    }
    if let Some(c) = present(x, "configs") {
        let Some(entries) = c.as_object() else {
            return bad(format!("{p}.configs: must be an object of tool names"));
        };
        for (tool, v) in entries {
            let (e, l) = tool_setting(v, &format!("{p}.configs.{tool}"))?;
            filter.configs.push((tool.clone(), e, l));
        }
    }
    server.filter = filter;
    Ok(())
}

/// A Messages request as the chat pipeline takes it.
#[derive(Debug)]
pub struct Translated {
    /// The chat-completions body.
    pub chat: JsonValue,
    /// `thinking.display` "omitted": thinking blocks carry only the signature.
    pub show_thinking: bool,
    /// Accepted, not applied.
    pub ignored: Vec<String>,
    /// The MCP servers whose tools the server runs itself (`mcp_servers`); their tools join the
    /// chat body once they are listed.
    pub mcp: Vec<ServerSpec>,
}

/// Messages request -> chat body. `Err`: what this server cannot serve (unknown block types,
/// server tools, images, binary documents, ...).
/// `output_config.format` `{"type": "json_schema", "schema": {...}}` as a chat
/// `response_format` (the text block's JSON follows the schema).
fn output_format(fmt: &JsonValue, at: &str) -> R<JsonValue> {
    if fmt.as_object().is_none() {
        return bad(format!("{at}: must be an object {{\"type\": \"json_schema\", \"schema\": {{...}}}}"));
    }
    if kind(fmt) != "json_schema" {
        return bad(format!("{at}.type: must be \"json_schema\""));
    }
    let Some(schema) = fmt.get("schema").filter(|x| x.as_object().is_some()) else {
        return bad(format!("{at}.schema: must be a JSON schema object"));
    };
    Ok(obj(vec![
        ("type", s("json_schema")),
        (
            "json_schema",
            obj(vec![
                ("name", s("output")),
                ("schema", schema.clone()),
                ("strict", JsonValue::Bool(true)),
            ]),
        ),
    ]))
}

pub fn translate(body: &JsonValue) -> R<Translated> {
    translate_with(body, &[])
}

/// [`translate`], with `known` tool definitions (chat `tools` form) that `tool_reference` blocks
/// in the history may name besides the request's own tools: the tools of its MCP servers, once
/// they are listed.
pub fn translate_with(body: &JsonValue, known: &[JsonValue]) -> R<Translated> {
    if body.as_object().is_none() {
        return bad("the request body must be a JSON object");
    }
    let mut ignored = Vec::new();
    let Some(messages) = body.get("messages").and_then(JsonValue::as_array) else {
        return bad("messages: Field required (an array of messages)");
    };
    if messages.is_empty() {
        return bad("messages: at least one message is required");
    }
    if body.get("model").is_some_and(|m| m.as_str().is_none()) {
        return bad("model: must be a string");
    }

    // tools first: tool_reference blocks in the history look their definitions up
    let mut mcp = mcp_servers(body)?;
    let mut toolsets: Vec<String> = Vec::new();
    let (mut tools, mut hidden, mut all) = (Vec::new(), Vec::new(), Vec::new());
    match body.get("tools") {
        None | Some(JsonValue::Null) => {}
        Some(JsonValue::Array(list)) => {
            for (i, x) in list.iter().enumerate() {
                let p = at("tools", i);
                if x.as_object().is_none() {
                    return bad(format!("{p}: must be an object"));
                }
                let ty = x
                    .get("type")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("custom");
                if ty == "mcp_toolset" {
                    apply_toolset(x, &p, &mut mcp, &mut toolsets)?;
                    continue;
                }
                if ty != "custom" {
                    let name = x
                        .get("name")
                        .and_then(JsonValue::as_str)
                        .map(|n| format!(" ({n})"))
                        .unwrap_or_default();
                    return bad(format!(
                        "{p}: '{ty}'{name} is a server tool; this server runs no tools itself. Define it as a client tool (name, description, input_schema) and run it in the client"
                    ));
                }
                let mut f = vec![("name", s(text_of(x, "name", &p)?))];
                if let Some(d) = x.get("description").and_then(JsonValue::as_str) {
                    f.push(("description", s(d)));
                }
                f.push((
                    "parameters",
                    match x.get("input_schema") {
                        None | Some(JsonValue::Null) => obj(vec![
                            ("type", s("object")),
                            ("properties", JsonValue::Object(Vec::new())),
                        ]),
                        Some(schema @ JsonValue::Object(_)) => schema.clone(),
                        Some(_) => {
                            return bad(format!("{p}.input_schema: must be a JSON schema object"))
                        }
                    },
                ));
                // strict: a call's input follows input_schema (constrained decoding)
                match x.get("strict") {
                    None | Some(JsonValue::Null) => {}
                    Some(JsonValue::Bool(b)) => f.push(("strict", JsonValue::Bool(*b))),
                    Some(_) => return bad(format!("{p}.strict: must be a boolean")),
                }
                let tool = obj(vec![("type", s("function")), ("function", obj(f))]);
                all.push(tool.clone());
                if x.get("defer_loading").and_then(JsonValue::as_bool) == Some(true) {
                    hidden.push(tool);
                } else {
                    tools.push(tool);
                }
            }
        }
        Some(_) => return bad("tools: must be an array"),
    }
    all.extend(known.iter().cloned());

    // a leading system-role message joins the system prompt; a later one becomes a user turn
    let mut msgs = Vec::new();
    let mut sys = match body.get("system") {
        Some(v) => system_text(v, "system", &mut ignored)?,
        None => String::new(),
    };
    let role_of = |m: &JsonValue| {
        m.get("role")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string()
    };
    let mut i = 0;
    while i < messages.len() && role_of(&messages[i]) == "system" {
        sys.push_str(&system_text(
            messages[i].get("content").unwrap_or(&JsonValue::Null),
            &format!("{}.content", at("messages", i)),
            &mut ignored,
        )?);
        i += 1;
    }
    if !sys.is_empty() {
        msgs.push(obj(vec![
            ("role", s("system")),
            ("content", JsonValue::Str(sys)),
        ]));
    }
    let mut last_text = String::new();
    let mut last_role = String::new();
    for (i, m) in messages.iter().enumerate().skip(i) {
        let p = at("messages", i);
        if m.as_object().is_none() {
            return bad(format!("{p}: must be an object"));
        }
        let Some(content) = m.get("content") else {
            return bad(format!("{p}.content: Field required"));
        };
        last_role = role_of(m);
        match last_role.as_str() {
            "user" => convert_user(content, &p, &mut msgs, &all)?,
            "assistant" => {
                last_text = convert_assistant(content, &p, &mut msgs, &mut ignored)?
            }
            "system" => {
                let t = system_text(content, &format!("{p}.content"), &mut ignored)?;
                msgs.push(obj(vec![
                    ("role", s("user")),
                    (
                        "content",
                        JsonValue::Str(format!("<system-reminder>\n{t}\n</system-reminder>")),
                    ),
                ]));
            }
            _ => return bad(format!("{p}.role: must be \"user\" or \"assistant\"")),
        }
    }
    // a final assistant turn is a prefill: the model continues its text
    let mut prefill = false;
    if last_role == "assistant" {
        if !last_text.is_empty() {
            prefill = true;
        } else if msgs.last().is_some_and(|m| {
            m.get("role").and_then(JsonValue::as_str) == Some("assistant")
                && m.get("tool_calls").is_none()
                && m.get("reasoning_content").is_none()
        }) {
            msgs.pop(); // empty: nothing to continue
        }
    }

    let mut chat: Vec<(&str, JsonValue)> = vec![("messages", JsonValue::Array(msgs))];
    if prefill {
        chat.push(("continue_final_message", JsonValue::Bool(true)));
        chat.push(("add_generation_prompt", JsonValue::Bool(false)));
    }
    let have_tools = !tools.is_empty();
    let tool_names: Vec<String> = tools
        .iter()
        .filter_map(|t| {
            t.get("function")
                .and_then(|f| f.get("name"))
                .and_then(JsonValue::as_str)
                .map(str::to_string)
        })
        .collect();
    if have_tools {
        chat.push(("tools", JsonValue::Array(tools)));
    }
    if !hidden.is_empty() {
        chat.push(("gaudium_hidden_tools", JsonValue::Array(hidden)));
    }

    if let Some(tc) = present(body, "tool_choice") {
        if tc.as_object().is_none() {
            return bad("tool_choice: must be an object {\"type\": \"auto\" | \"any\" | \"tool\" | \"none\"}");
        }
        match kind(&tc) {
            "auto" => chat.push(("tool_choice", s("auto"))),
            "none" => chat.push(("tool_choice", s("none"))),
            ty @ ("any" | "tool") => {
                if !have_tools && mcp.is_empty() {
                    return bad(format!(
                        "tool_choice: type '{ty}' needs a non-empty 'tools' list"
                    ));
                }
                if ty == "any" {
                    chat.push(("tool_choice", s("required")));
                } else {
                    let name = text_of(&tc, "name", "tool_choice")?;
                    // A declared MCP server lists its tools after admission. Defer only
                    // a possible model-facing name. Both counting and generation use
                    // chat::tool_setup to check the exact offered list after discovery.
                    let pending = mcp.iter().any(|server| {
                        name.strip_prefix(&model_name(&server.name, ""))
                            .is_some_and(|tool| {
                                !tool.is_empty() && model_name(&server.name, tool) == name
                            })
                    });
                    if !pending && !tool_names.iter().any(|n| n == name) {
                        return bad(format!("tool_choice: the tool '{name}' is not in 'tools'"));
                    }
                    chat.push((
                        "tool_choice",
                        obj(vec![
                            ("type", s("function")),
                            ("function", obj(vec![("name", s(name))])),
                        ]),
                    ));
                }
            }
            _ => return bad("tool_choice.type: must be \"auto\", \"any\", \"tool\" or \"none\""),
        }
        if let Some(off) = tc
            .get("disable_parallel_tool_use")
            .and_then(JsonValue::as_bool)
        {
            chat.push(("parallel_tool_calls", JsonValue::Bool(!off)));
        }
    }

    // thinking: enabled / adaptive -> on, disabled -> off, absent -> the template's default
    let mut show_thinking = true;
    let mut kwargs: Vec<(String, JsonValue)> = Vec::new();
    if let Some(th) = present(body, "thinking") {
        if th.as_object().is_none() {
            return bad(
                "thinking: must be an object {\"type\": \"enabled\" | \"adaptive\" | \"disabled\"}",
            );
        }
        match kind(&th) {
            "enabled" | "adaptive" => {
                kwargs.push(("enable_thinking".into(), JsonValue::Bool(true)))
            }
            "disabled" => kwargs.push(("enable_thinking".into(), JsonValue::Bool(false))),
            _ => return bad("thinking.type: must be \"enabled\", \"adaptive\" or \"disabled\""),
        }
        // `enabled` takes a budget of at least 1024 tokens, below `max_tokens`; the reasoning
        // is closed when it reaches the budget (`run_chat`). `adaptive` has no budget.
        if let Some(b) = present(&th, "budget_tokens") {
            if kind(&th) == "enabled" {
                let Some(n) = b.as_u64().filter(|_| !matches!(b, JsonValue::Float(_))) else {
                    return bad("thinking.budget_tokens: must be an integer");
                };
                if n < MIN_THINKING_BUDGET {
                    return bad(format!(
                        "thinking.budget_tokens: must be at least {MIN_THINKING_BUDGET}"
                    ));
                }
                if let Some(mt) = body.get("max_tokens").and_then(JsonValue::as_u64) {
                    if n >= mt {
                        return bad(format!(
                            "thinking.budget_tokens: must be less than max_tokens ({n} >= {mt})"
                        ));
                    }
                }
                chat.push(("thinking_budget_tokens", JsonValue::Int(n as i64)));
            } else {
                ignored.push(format!(
                    "thinking.budget_tokens (only thinking.type \"enabled\" takes a budget, not \"{}\")",
                    kind(&th)
                ));
            }
        }
        if th.get("display").and_then(JsonValue::as_str) == Some("omitted") {
            show_thinking = false;
        }
    }
    if let Some(oc) = body
        .get("output_config")
        .filter(|o| o.as_object().is_some())
    {
        if let Some(e) = oc.get("effort").and_then(JsonValue::as_str) {
            if !matches!(e, "low" | "medium" | "high" | "xhigh" | "max") {
                return bad("output_config.effort: must be low, medium, high, xhigh or max");
            }
            chat.push(("reasoning_effort", s(e)));
        }
        if let Some(fmt) = present(oc, "format") {
            chat.push(("response_format", output_format(&fmt, "output_config.format")?));
        }
    }
    // the deprecated name of output_config.format
    if let Some(fmt) = present(body, "output_format") {
        chat.push(("response_format", output_format(&fmt, "output_format")?));
    }
    // extension: explicit template arguments win
    if let Some(extra) = body
        .get("chat_template_kwargs")
        .and_then(JsonValue::as_object)
    {
        for (k, v) in extra {
            kwargs.retain(|(name, _)| name != k);
            kwargs.push((k.clone(), v.clone()));
        }
    }
    if !kwargs.is_empty() {
        chat.push(("chat_template_kwargs", JsonValue::Object(kwargs)));
    }

    if let Some(mt) = present(body, "max_tokens") {
        if mt.as_u64().is_none() || matches!(mt, JsonValue::Float(_)) {
            return bad("max_tokens: must be a non-negative integer");
        }
        chat.push(("max_tokens", mt));
    }
    for k in ["temperature", "top_p", "top_k"] {
        if let Some(v) = present(body, k) {
            if v.as_f64().is_none() {
                return bad(format!("{k}: must be a number"));
            }
            chat.push((k, v));
        }
    }
    if let Some(seqs) = present(body, "stop_sequences") {
        let Some(list) = seqs.as_array() else {
            return bad("stop_sequences: must be an array of strings");
        };
        if list.iter().any(|x| x.as_str().is_none()) {
            return bad("stop_sequences: must be an array of strings");
        }
        let kept: Vec<JsonValue> = list
            .iter()
            .filter(|x| x.as_str() != Some(""))
            .cloned()
            .collect();
        if !kept.is_empty() {
            chat.push(("stop", JsonValue::Array(kept)));
        }
    }
    if let Some(st) = body.get("stream") {
        if st.as_bool().is_none() {
            return bad("stream: must be a boolean");
        }
        chat.push(("stream", st.clone()));
    }
    for k in [
        "service_tier",
        "context_management",
        "container",
        "inference_geo",
    ] {
        if present(body, k).is_some() {
            ignored.push(format!("{k} (ignored)"));
        }
    }
    // extensions (as on the chat endpoint)
    for k in [
        "model",
        "seed",
        "min_p",
        // the day a template that writes the date is told
        "gaudium_date",
        "gaudium_method",
        super::super::draft_tokens::FIELD,
        "gaudium_a2ui",
        // the generated token ids in the reply's details (exactness checks between runs)
        "gaudium_return_tokens",
        // the repetition guard of this request (`loop_guard.rs`)
        "gaudium_loop_guard",
        "reasoning_effort",
        "coupled",
        "draft_trunc",
        // false = a whole prefill: neither the device nor host memory is resumed from
        "cache_prompt",
    ] {
        if let Some(v) = present(body, k) {
            if !chat.iter().any(|(name, _)| *name == k) {
                chat.push((k, v));
            }
        }
    }
    super::super::forward_controls(body, &mut chat);
    Ok(Translated {
        chat: obj(chat),
        show_thinking,
        ignored,
        mcp,
    })
}
