//! Responses API request translation: top-level field validation, input item normalization,
//! `text.format`, function tools, and `tool_choice` conversion onto the chat body.

use std::sync::Arc;

use super::super::response_store::StoredResponse;
use super::messages::messages;
use super::{
    kind, obj, present, refuse, s, short, suffix, text_field, Class, Head, Translated,
    BUILTIN_TOOLS, FIELDS, R,
};
use crate::json::JsonValue;

/// Responses request -> chat body. `id`: the new response's id; `prev`: the stored response of
/// an id, for `previous_response_id`; `store_on`: the server keeps responses at all.
pub fn translate(
    body: &JsonValue,
    id: &str,
    prev: &dyn Fn(&str) -> Option<Arc<StoredResponse>>,
    store_on: bool,
) -> R<Translated> {
    let Some(entries) = body.as_object() else {
        return refuse("", "the request body must be a JSON object");
    };
    let mut ignored = Vec::new();
    for (name, value) in entries {
        if matches!(value, JsonValue::Null) {
            continue;
        }
        let Some(field) = FIELDS.iter().find(|f| f.name == name) else {
            ignored.push(format!("{name} (unknown field)"));
            continue;
        };
        if (field.noop)(value) {
            continue;
        }
        match field.class {
            Class::Applied => {}
            Class::Ignored(why) => ignored.push(format!("{name} ({why})")),
            Class::Refused(why) => return refuse(name, format!("{name}={}: {why}", short(value))),
        }
    }
    if body
        .get("model")
        .is_some_and(|m| !matches!(m, JsonValue::Str(_) | JsonValue::Null))
    {
        return refuse("model", "model: must be a string");
    }

    let mut head = Head {
        store: match present(body, "store") {
            None => true,
            Some(JsonValue::Bool(b)) => *b,
            Some(_) => return refuse("store", "store: must be a boolean"),
        },
        ..Head::default()
    };
    for k in [
        "user",
        "safety_identifier",
        "prompt_cache_key",
        "service_tier",
        "max_tool_calls",
    ] {
        if let Some(v) = present(body, k) {
            head.echo.push((k, v.dump()));
        }
    }
    if let Some(m) = present(body, "metadata") {
        let Some(pairs) = m.as_object() else {
            return refuse("metadata", "metadata: must be an object of string values");
        };
        if pairs.iter().any(|(_, v)| v.as_str().is_none()) {
            return refuse("metadata", "metadata: every value must be a string");
        }
        head.metadata = m.dump();
    }

    // text: the format becomes the chat response_format (the reply grammar holds it)
    let mut response_format = None;
    if let Some(t) = present(body, "text") {
        if t.as_object().is_none() {
            return refuse("text", "text: must be an object");
        }
        if let Some(f) = present(t, "format") {
            response_format = convert_text_format(f)?;
            head.text_format = f.dump();
        }
        if let Some(v) = present(t, "verbosity") {
            head.text_verbosity = v.as_str().map(str::to_string);
            ignored.push(format!("text.verbosity={} (not applied)", v.dump()));
        }
    }

    // reasoning: the effort goes to the chat path; there are no summaries
    let mut effort = None;
    if let Some(r) = present(body, "reasoning") {
        if r.as_object().is_none() {
            return refuse("reasoning", "reasoning: must be an object");
        }
        if let Some(e) = present(r, "effort") {
            let Some(e) = e.as_str() else {
                return refuse("reasoning.effort", "reasoning.effort: must be a string");
            };
            effort = Some(e.to_string());
        }
        for k in ["summary", "generate_summary"] {
            if let Some(v) = present(r, k) {
                head.reasoning_summary = v.as_str().map(str::to_string);
                ignored.push(format!(
                    "reasoning.{k}={} (no summaries are written; the reasoning text is in the reasoning item's content)",
                    v.dump()
                ));
            }
        }
        for k in ["context", "mode"] {
            if let Some(v) = present(r, k) {
                ignored.push(format!("reasoning.{k}={} (not applied)", v.dump()));
            }
        }
    }
    head.reasoning_effort = effort.clone();

    // include: reasoning.encrypted_content is served; the rest name items this server never makes
    let mut encrypted = !head.store;
    if let Some(inc) = present(body, "include") {
        let Some(list) = inc.as_array() else {
            return refuse("include", "include: must be an array of strings");
        };
        for v in list {
            match v.as_str() {
                Some("reasoning.encrypted_content") => encrypted = true,
                Some("message.output_text.logprobs") => {
                    return refuse("include", "include=message.output_text.logprobs: token log probabilities are not returned yet")
                }
                Some(other) => ignored.push(format!("include={other} (no such items are made by this server)")),
                None => return refuse("include", "include: must be an array of strings"),
            }
        }
    }
    head.encrypted = encrypted;

    if let Some(i) = present(body, "instructions") {
        let Some(t) = i.as_str() else {
            return refuse("instructions", "instructions: must be a string");
        };
        head.instructions = Some(t.to_string());
    }

    // the conversation: the stored one it continues, then this request's input
    let mut items: Vec<JsonValue> = Vec::new();
    if let Some(p) = present(body, "previous_response_id") {
        let Some(pid) = p.as_str() else {
            return refuse(
                "previous_response_id",
                "previous_response_id: must be a string",
            );
        };
        let Some(prior) = prev(pid) else {
            let why = if store_on {
                ""
            } else {
                " (this server keeps no responses: it runs with --response-store 0)"
            };
            return refuse(
                "previous_response_id",
                format!("Previous response with id '{pid}' not found.{why}"),
            );
        };
        items.extend(prior.input_items());
        items.extend(prior.output_items());
        head.previous_response_id = Some(pid.to_string());
    }
    head.own_from = items.len();
    let own = own_items(body.get("input"), id)?;
    items.extend(own);

    // tools
    let tools = convert_tools(body.get("tools"))?;
    if let Some(t) = present(body, "tools") {
        if t.as_array().is_some() {
            head.tools = t.dump();
        }
    }
    let names: Vec<String> = tools
        .iter()
        .filter_map(|t| t.get("function")?.get("name")?.as_str().map(str::to_string))
        .collect();

    let mut chat: Vec<(&str, JsonValue)> = vec![("messages", JsonValue::Array(messages(&head, &items)?))];
    let mut offered = tools;
    if let Some(tc) = present(body, "tool_choice") {
        head.tool_choice = tc.dump();
        let (choice, allowed) = convert_tool_choice(tc, &names)?;
        if let Some(allowed) = allowed {
            offered.retain(|t| {
                t.get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(JsonValue::as_str)
                    .is_some_and(|n| allowed.iter().any(|a| a == n))
            });
        }
        chat.push(("tool_choice", choice));
    }
    if !offered.is_empty() {
        chat.push(("tools", JsonValue::Array(offered)));
    }
    if let Some(p) = present(body, "parallel_tool_calls") {
        let Some(b) = p.as_bool() else {
            return refuse(
                "parallel_tool_calls",
                "parallel_tool_calls: must be a boolean",
            );
        };
        head.parallel_tool_calls = b;
        chat.push(("parallel_tool_calls", JsonValue::Bool(b)));
    }
    if let Some(mt) = present(body, "max_output_tokens") {
        match mt.as_u64().filter(|&n| n > 0) {
            Some(n) if !matches!(mt, JsonValue::Float(_)) => {
                head.max_output_tokens = Some(n);
                chat.push(("max_tokens", mt.clone()));
            }
            _ => {
                return refuse(
                    "max_output_tokens",
                    "max_output_tokens: must be a positive integer",
                )
            }
        }
    }
    for k in ["temperature", "top_p"] {
        if let Some(v) = present(body, k) {
            if v.as_f64().is_none() {
                return refuse(k, format!("{k}: must be a number"));
            }
            chat.push((k, v.clone()));
        }
    }
    if let Some(e) = effort {
        chat.push(("reasoning_effort", JsonValue::Str(e)));
    }
    if let Some(rf) = response_format {
        chat.push(("response_format", rf));
    }
    if let Some(st) = present(body, "stream") {
        if st.as_bool().is_none() {
            return refuse("stream", "stream: must be a boolean");
        }
        chat.push(("stream", st.clone()));
    }
    for k in [
        "model",
        "seed",
        "top_k",
        "min_p",
        "stop",
        "chat_template_kwargs",
        "gaudium_date",
        "reasoning_format",
        "cache_prompt",
        "coupled",
        "draft_trunc",
        "gaudium_method",
        super::super::draft_tokens::FIELD,
        "gaudium_a2ui",
        "gaudium_return_tokens",
        "gaudium_loop_guard",
    ] {
        if let Some(v) = present(body, k) {
            chat.push((k, v.clone()));
        }
    }
    super::super::forward_controls(body, &mut chat);
    // the chat path names its reply with the response id
    chat.push(("gaudium_response_id", s(id)));
    head.input = JsonValue::Array(items).dump();
    Ok(Translated {
        chat: obj(chat),
        ignored,
        head,
    })
}

/// This request's input as items, each with an id: a string is one user message.
fn own_items(input: Option<&JsonValue>, id: &str) -> R<Vec<JsonValue>> {
    let sfx = suffix(id);
    let with_id = |item: &JsonValue, i: usize| -> JsonValue {
        let mut it = item.clone();
        if it.get("id").and_then(JsonValue::as_str).is_none() {
            let prefix = match item_kind(item) {
                "function_call" => "fc",
                "function_call_output" => "fco",
                "reasoning" => "rs",
                _ => "msg",
            };
            if let JsonValue::Object(e) = &mut it {
                e.retain(|(k, _)| k != "id");
                e.push(("id".into(), s(&format!("{prefix}_in{sfx}_{i}"))));
            }
        }
        it
    };
    match input {
        None | Some(JsonValue::Null) => Ok(Vec::new()),
        Some(JsonValue::Str(t)) => Ok(vec![with_id(
            &obj(vec![
                ("type", s("message")),
                ("role", s("user")),
                (
                    "content",
                    JsonValue::Array(vec![obj(vec![("type", s("input_text")), ("text", s(t))])]),
                ),
            ]),
            0,
        )]),
        Some(JsonValue::Array(items)) => items
            .iter()
            .enumerate()
            .map(|(i, it)| {
                if it.as_object().is_none() {
                    return refuse(
                        &format!("input[{i}]"),
                        format!("input[{i}]: must be an object"),
                    );
                }
                Ok(with_id(it, i))
            })
            .collect(),
        Some(_) => refuse(
            "input",
            "input: must be a string or an array of input items",
        ),
    }
}

/// An item's type: `type`, or `message` for an item that has only a role.
pub(super) fn item_kind(item: &JsonValue) -> &str {
    match item.get("type").and_then(JsonValue::as_str) {
        Some(t) => t,
        None if item.get("role").is_some() => "message",
        None => "",
    }
}

/// `text.format` as a chat `response_format` (`None`: plain text, nothing to hold).
fn convert_text_format(f: &JsonValue) -> R<Option<JsonValue>> {
    if f.as_object().is_none() {
        return refuse("text.format", "text.format: must be an object");
    }
    match kind(f) {
        "text" => Ok(None),
        "json_object" => Ok(Some(obj(vec![("type", s("json_object"))]))),
        "json_schema" => {
            let mut js = Vec::new();
            match present(f, "name") {
                None => {}
                Some(JsonValue::Str(n)) => js.push(("name", s(n))),
                Some(_) => return refuse("text.format.name", "text.format.name: must be a string"),
            }
            if let Some(d) = present(f, "description") {
                js.push(("description", d.clone()));
            }
            match present(f, "schema") {
                Some(schema @ JsonValue::Object(_)) => js.push(("schema", schema.clone())),
                _ => {
                    return refuse(
                        "text.format.schema",
                        "text.format.schema: a JSON schema object is required for 'json_schema'",
                    )
                }
            }
            match present(f, "strict") {
                None => {}
                Some(b @ JsonValue::Bool(_)) => js.push(("strict", b.clone())),
                Some(_) => return refuse("text.format.strict", "text.format.strict: must be a boolean"),
            }
            Ok(Some(obj(vec![
                ("type", s("json_schema")),
                ("json_schema", obj(js)),
            ])))
        }
        _ => refuse(
            "text.format",
            "text.format.type: must be \"text\", \"json_object\" or \"json_schema\"",
        ),
    }
}

/// The function tools of the request, in the chat shape (`strict` kept: a strict tool's
/// arguments are held to its parameters).
fn convert_tools(tools: Option<&JsonValue>) -> R<Vec<JsonValue>> {
    let list = match tools {
        None | Some(JsonValue::Null) => return Ok(Vec::new()),
        Some(JsonValue::Array(l)) => l,
        Some(_) => return refuse("tools", "tools: must be an array"),
    };
    let mut out = Vec::new();
    for (i, t) in list.iter().enumerate() {
        let p = format!("tools[{i}]");
        if t.as_object().is_none() {
            return refuse(&p, format!("{p}: must be an object"));
        }
        match kind(t) {
            "function" => {}
            ty if BUILTIN_TOOLS.contains(&ty) => {
                return refuse(
                    &format!("{p}.type"),
                    format!("{p}: '{ty}' is a built-in tool; this server runs no built-in tools yet. Define it as a function tool (name, description, parameters) and run it in the client"),
                )
            }
            "" => return refuse(&format!("{p}.type"), format!("{p}.type: a string is required")),
            ty => {
                return refuse(
                    &format!("{p}.type"),
                    format!("{p}: '{ty}' tools are not supported by this server; only function tools are"),
                )
            }
        }
        let mut f = vec![("name", s(text_field(t, "name", &p)?))];
        if let Some(d) = t.get("description").and_then(JsonValue::as_str) {
            f.push(("description", s(d)));
        }
        f.push((
            "parameters",
            match present(t, "parameters") {
                None => obj(vec![
                    ("type", s("object")),
                    ("properties", JsonValue::Object(Vec::new())),
                ]),
                Some(schema @ JsonValue::Object(_)) => schema.clone(),
                Some(_) => {
                    return refuse(
                        &format!("{p}.parameters"),
                        format!("{p}.parameters: must be a JSON schema object"),
                    )
                }
            },
        ));
        match present(t, "strict") {
            None => {}
            Some(b @ JsonValue::Bool(_)) => f.push(("strict", b.clone())),
            Some(_) => return refuse(&format!("{p}.strict"), format!("{p}.strict: must be a boolean")),
        }
        out.push(obj(vec![("type", s("function")), ("function", obj(f))]));
    }
    Ok(out)
}

/// `tool_choice` in the chat shape, and the names an `allowed_tools` choice keeps offered.
fn convert_tool_choice(tc: &JsonValue, names: &[String]) -> R<(JsonValue, Option<Vec<String>>)> {
    let named = |name: &str, param: &str| -> R<()> {
        if names.iter().any(|n| n == name) {
            Ok(())
        } else {
            refuse(
                param,
                format!("{param}: the function '{name}' is not in 'tools'"),
            )
        }
    };
    match tc {
        JsonValue::Str(w) if matches!(w.as_str(), "auto" | "none" | "required") => {
            Ok((tc.clone(), None))
        }
        JsonValue::Str(_) => refuse("tool_choice", "tool_choice: must be \"auto\", \"none\", \"required\" or an object"),
        JsonValue::Object(_) => match kind(tc) {
            "function" => {
                let name = text_field(tc, "name", "tool_choice")?;
                named(name, "tool_choice.name")?;
                Ok((
                    obj(vec![("type", s("function")), ("function", obj(vec![("name", s(name))]))]),
                    None,
                ))
            }
            "allowed_tools" => {
                let mode = tc.get("mode").and_then(JsonValue::as_str).unwrap_or("auto");
                if !matches!(mode, "auto" | "required") {
                    return refuse("tool_choice.mode", "tool_choice.mode: must be \"auto\" or \"required\"");
                }
                let Some(list) = tc.get("tools").and_then(JsonValue::as_array) else {
                    return refuse("tool_choice.tools", "tool_choice.tools: an array of tools is required");
                };
                let mut keep = Vec::new();
                for (i, t) in list.iter().enumerate() {
                    let p = format!("tool_choice.tools[{i}]");
                    if kind(t) != "function" {
                        return refuse(&p, format!("{p}: only function tools can be allowed on this server"));
                    }
                    let name = text_field(t, "name", &p)?;
                    named(name, &p)?;
                    keep.push(name.to_string());
                }
                Ok((s(mode), Some(keep)))
            }
            ty if BUILTIN_TOOLS.contains(&ty) || ty == "custom" => refuse(
                "tool_choice.type",
                format!("tool_choice: '{ty}' names a tool this server does not run; choose a function tool"),
            ),
            _ => refuse("tool_choice.type", "tool_choice.type: must be \"function\" or \"allowed_tools\""),
        },
        _ => refuse("tool_choice", "tool_choice: must be a string or an object"),
    }
}
