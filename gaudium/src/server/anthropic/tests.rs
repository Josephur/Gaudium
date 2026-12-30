//! Tests of the Messages API translation.

use super::super::outparse::ToolDelta;
use super::*;

fn translate_str(body: &str) -> R<Translated> {
    translate(&parse_json(body).unwrap())
}

#[test]
fn a_messages_request_becomes_a_chat_request() {
    let t = translate_str(
        r#"{"model":"m","max_tokens":4096,"system":[{"type":"text","text":"x-anthropic-billing-header: abc"},{"type":"text","text":"Be brief."}],
            "tools":[{"name":"get_weather","description":"Weather.","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}},
                     {"name":"later","defer_loading":true}],
            "tool_choice":{"type":"tool","name":"get_weather","disable_parallel_tool_use":true},
            "thinking":{"type":"enabled","budget_tokens":2000,"display":"omitted"},
            "stop_sequences":["END",""],"temperature":0.5,"stream":true,
            "messages":[
              {"role":"user","content":"Weather in Oslo?"},
              {"role":"assistant","content":[{"type":"thinking","thinking":"","signature":"Gdm1bmVlZCB0aGUgdG9vbA=="},
                 {"type":"text","text":"Checking."},{"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Oslo"}}]},
              {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","is_error":true,"content":[{"type":"text","text":"timeout"}]},
                 {"type":"text","text":"Try again."}]}]}"#,
    )
    .unwrap();
    assert!(!t.show_thinking);
    assert_eq!(t.ignored.len(), 1, "{:?}", t.ignored);
    let c = &t.chat;
    let msgs = c.get("messages").and_then(JsonValue::as_array).unwrap();
    let roles: Vec<&str> = msgs
        .iter()
        .map(|m| m.get("role").and_then(JsonValue::as_str).unwrap())
        .collect();
    assert_eq!(roles, ["system", "user", "assistant", "tool", "user"]);
    assert_eq!(
        msgs[0].get("content").and_then(JsonValue::as_str),
        Some("Be brief.")
    );
    assert_eq!(
        msgs[2].get("reasoning_content").and_then(JsonValue::as_str),
        Some("need the tool")
    );
    assert_eq!(
        msgs[2].get("tool_calls").unwrap().dump(),
        r#"[{"id":"toolu_1","type":"function","function":{"name":"get_weather","arguments":{"city":"Oslo"}}}]"#
    );
    assert_eq!(
        msgs[3].get("tool_call_id").and_then(JsonValue::as_str),
        Some("toolu_1")
    );
    assert_eq!(
        msgs[3].get("content").and_then(JsonValue::as_str),
        Some("Error: timeout")
    );
    assert_eq!(
        msgs[4].get("content").and_then(JsonValue::as_str),
        Some("Try again.")
    );
    assert_eq!(
        c.get("tools").and_then(JsonValue::as_array).unwrap().len(),
        1
    );
    assert_eq!(
        c.get("gaudium_hidden_tools")
            .and_then(JsonValue::as_array)
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        c.get("tool_choice").unwrap().dump(),
        r#"{"type":"function","function":{"name":"get_weather"}}"#
    );
    assert_eq!(
        c.get("parallel_tool_calls").and_then(JsonValue::as_bool),
        Some(false)
    );
    assert_eq!(
        c.get("chat_template_kwargs").unwrap().dump(),
        r#"{"enable_thinking":true}"#
    );
    assert_eq!(c.get("stop").unwrap().dump(), r#"["END"]"#);
    assert_eq!(c.get("max_tokens").and_then(JsonValue::as_u64), Some(4096));
    assert_eq!(
        c.get("thinking_budget_tokens").and_then(JsonValue::as_u64),
        Some(2000)
    );
    assert_eq!(c.get("stream").and_then(JsonValue::as_bool), Some(true));
    assert_eq!(c.get("model").and_then(JsonValue::as_str), Some("m"));
}

#[test]
fn prefill_any_choice_and_refusals() {
    let t = translate_str(r#"{"messages":[{"role":"user","content":"Count"},{"role":"assistant","content":"One, "}]}"#).unwrap();
    assert_eq!(
        t.chat
            .get("continue_final_message")
            .and_then(JsonValue::as_bool),
        Some(true)
    );
    assert_eq!(
        t.chat
            .get("add_generation_prompt")
            .and_then(JsonValue::as_bool),
        Some(false)
    );
    // an empty final assistant turn is nothing to continue
    let t = translate_str(
        r#"{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":""}]}"#,
    )
    .unwrap();
    assert_eq!(
        t.chat
            .get("messages")
            .and_then(JsonValue::as_array)
            .unwrap()
            .len(),
        1
    );
    assert!(t.chat.get("continue_final_message").is_none());
    let t = translate_str(r#"{"tools":[{"name":"f"}],"tool_choice":{"type":"any"},"messages":[{"role":"user","content":"x"}]}"#).unwrap();
    assert_eq!(
        t.chat.get("tool_choice").and_then(JsonValue::as_str),
        Some("required")
    );
    for (body, want) in [
        (r#"{"messages":[]}"#, "at least one"),
        (r#"{"messages":[{"role":"robot","content":"x"}]}"#, "role"),
        (
            r#"{"tools":[{"type":"web_search_20250305","name":"web_search"}],"messages":[{"role":"user","content":"x"}]}"#,
            "server tool",
        ),
        (
            r#"{"tool_choice":{"type":"any"},"messages":[{"role":"user","content":"x"}]}"#,
            "non-empty 'tools'",
        ),
        (
            r#"{"tools":[{"name":"f"}],"tool_choice":{"type":"tool","name":"g"},"messages":[{"role":"user","content":"x"}]}"#,
            "not in 'tools'",
        ),
        (
            r#"{"messages":[{"role":"user","content":[{"type":"image"}]}]}"#,
            "needs a source object",
        ),
        (
            r#"{"messages":[{"role":"user","content":[{"type":"tool_use","id":"a","name":"f","input":{}}]}]}"#,
            "assistant messages",
        ),
        (
            r#"{"max_tokens":-1,"messages":[{"role":"user","content":"x"}]}"#,
            "max_tokens",
        ),
        (
            r#"{"mcp_servers":[{"url":"u"}],"messages":[{"role":"user","content":"x"}]}"#,
            "mcp_servers.0.type",
        ),
        (
            r#"{"mcp_servers":[{"type":"url","url":"u","name":"a"},{"type":"url","url":"v","name":"a"}],"messages":[{"role":"user","content":"x"}]}"#,
            "unique",
        ),
        (
            r#"{"mcp_servers":[{"type":"url","url":"u","name":"a"}],"tools":[{"type":"mcp_toolset","mcp_server_name":"b"}],"messages":[{"role":"user","content":"x"}]}"#,
            "not in mcp_servers",
        ),
        (
            r#"{"mcp_servers":[{"type":"url","url":"u","name":"a"}],"tools":[{"type":"mcp_toolset","mcp_server_name":"a"},{"type":"mcp_toolset","mcp_server_name":"a"}],"messages":[{"role":"user","content":"x"}]}"#,
            "one per server",
        ),
        (
            r#"{"max_tokens":4096,"thinking":{"type":"enabled","budget_tokens":1023},"messages":[{"role":"user","content":"x"}]}"#,
            "at least 1024",
        ),
        (
            r#"{"max_tokens":2048,"thinking":{"type":"enabled","budget_tokens":2048},"messages":[{"role":"user","content":"x"}]}"#,
            "less than max_tokens",
        ),
        (
            r#"{"max_tokens":4096,"thinking":{"type":"enabled","budget_tokens":1500.5},"messages":[{"role":"user","content":"x"}]}"#,
            "must be an integer",
        ),
    ] {
        let err = translate_str(body).unwrap_err();
        assert!(err.contains(want), "{body}: {err}");
    }
}

#[test]
fn only_enabled_thinking_takes_a_budget() {
    let t = translate_str(
        r#"{"model":"m","max_tokens":4096,"thinking":{"type":"adaptive","budget_tokens":2000},
            "messages":[{"role":"user","content":"hi"}]}"#,
    )
    .unwrap();
    assert!(t.chat.get("thinking_budget_tokens").is_none());
    assert!(
        t.ignored.iter().any(|i| i.contains("budget_tokens")),
        "{:?}",
        t.ignored
    );
    let t = translate_str(
        r#"{"model":"m","max_tokens":1025,"thinking":{"type":"enabled","budget_tokens":1024},
            "messages":[{"role":"user","content":"hi"}]}"#,
    )
    .unwrap();
    assert_eq!(
        t.chat.get("thinking_budget_tokens").and_then(JsonValue::as_u64),
        Some(1024)
    );
    assert!(t.ignored.is_empty(), "{:?}", t.ignored);
}

#[test]
fn mcp_servers_and_their_blocks_in_the_history() {
    let t = translate_str(
        r#"{"mcp_servers":[{"type":"url","url":"https://mcp.example.com/mcp","name":"docs","authorization_token":"T",
                            "tool_configuration":{"allowed_tools":["search"]}},
                           {"type":"url","url":"https://b.example.com/mcp","name":"b"}],
            "tools":[{"type":"mcp_toolset","mcp_server_name":"b","default_config":{"defer_loading":true},"configs":{"x":{"enabled":false}}}],
            "tool_choice":{"type":"any"},
            "messages":[{"role":"user","content":"Find it"},
              {"role":"assistant","content":[{"type":"text","text":"Searching."},
                 {"type":"mcp_tool_use","id":"mcptoolu_1","name":"search","server_name":"docs","input":{"q":"it"}},
                 {"type":"mcp_tool_result","tool_use_id":"mcptoolu_1","is_error":false,"content":[{"type":"text","text":"found"}]},
                 {"type":"text","text":"Here it is."}]},
              {"role":"user","content":"Again"},
              {"role":"assistant","content":[{"type":"mcp_tool_use","id":"mcptoolu_2","name":"search","server_name":"docs","input":{}},
                 {"type":"mcp_tool_result","tool_use_id":"mcptoolu_2","is_error":true,"content":"down"}]}]}"#,
    )
    .unwrap();
    assert_eq!(t.mcp.len(), 2);
    let docs = &t.mcp[0];
    assert_eq!((docs.name.as_str(), docs.token.as_deref()), ("docs", Some("T")));
    assert!(docs.filter.offers("search") && !docs.filter.offers("other"));
    let b = &t.mcp[1];
    assert!(b.filter.offers("y") && b.filter.defers("y") && !b.filter.offers("x"));
    // the toolsets are not client tools; "any" counts the servers' tools
    assert!(t.chat.get("tools").is_none());
    assert_eq!(t.chat.get("tool_choice").and_then(JsonValue::as_str), Some("required"));
    let msgs = t.chat.get("messages").and_then(JsonValue::as_array).unwrap();
    let roles: Vec<&str> = msgs
        .iter()
        .map(|m| m.get("role").and_then(JsonValue::as_str).unwrap())
        .collect();
    // a result splits the assistant turn; a turn that ends with a result is generated on
    assert_eq!(
        roles,
        ["user", "assistant", "tool", "assistant", "user", "assistant", "tool"]
    );
    assert_eq!(
        msgs[1].get("tool_calls").unwrap().dump(),
        r#"[{"id":"mcptoolu_1","type":"function","function":{"name":"mcp__docs__search","arguments":{"q":"it"}}}]"#
    );
    assert_eq!(msgs[2].get("content").and_then(JsonValue::as_str), Some("found"));
    assert_eq!(msgs[3].get("content").and_then(JsonValue::as_str), Some("Here it is."));
    assert_eq!(msgs[6].get("content").and_then(JsonValue::as_str), Some("Error: down"));
    assert!(t.chat.get("continue_final_message").is_none());
    // the token is kept for the server, never in the chat body
    assert!(!t.chat.dump().contains("\"T\""));
}

#[test]
fn mcp_results_replay_as_the_live_loop_put_them() {
    // two calls, then their two results: one assistant turn, then both tool messages, as the
    // live loop has them
    let t = translate_str(
        r#"{"messages":[{"role":"user","content":"Two"},
              {"role":"assistant","content":[
                 {"type":"mcp_tool_use","id":"mcptoolu_1","name":"a","server_name":"s","input":{}},
                 {"type":"mcp_tool_use","id":"mcptoolu_2","name":"b","server_name":"s","input":{}},
                 {"type":"mcp_tool_result","tool_use_id":"mcptoolu_1","content":[{"type":"text","text":"12"},{"type":"text","text":"34"}]},
                 {"type":"mcp_tool_result","tool_use_id":"mcptoolu_2","is_error":true,"content":[{"type":"text","text":"x"},{"type":"text","text":"y"}]},
                 {"type":"text","text":"Done."}]}]}"#,
    )
    .unwrap();
    let msgs = t.chat.get("messages").and_then(JsonValue::as_array).unwrap();
    let roles: Vec<&str> = msgs
        .iter()
        .map(|m| m.get("role").and_then(JsonValue::as_str).unwrap())
        .collect();
    assert_eq!(roles, ["user", "assistant", "tool", "tool", "assistant"]);
    assert_eq!(msgs[1].get("tool_calls").and_then(JsonValue::as_array).map(<[JsonValue]>::len), Some(2));
    // the parts are joined as the live loop joins them (`ToolOutput::prompt_text`)
    let live = crate::server::tool_loop::ToolOutput {
        is_error: false,
        texts: vec!["12".into(), "34".into()],
    };
    assert_eq!(msgs[2].get("content").and_then(JsonValue::as_str), Some(&*live.prompt_text()));
    assert_eq!(msgs[2].get("content").and_then(JsonValue::as_str), Some("12\n34"));
    assert_eq!(msgs[3].get("content").and_then(JsonValue::as_str), Some("Error: x\ny"));
    assert_eq!(msgs[4].get("content").and_then(JsonValue::as_str), Some("Done."));
    // only text parts come back in a server-side result
    let e = translate_str(
        r#"{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":[
            {"type":"mcp_tool_use","id":"m","name":"a","server_name":"s","input":{}},
            {"type":"mcp_tool_result","tool_use_id":"m","content":[{"type":"image","source":{}}]}]}]}"#,
    )
    .unwrap_err();
    assert!(e.contains("mcp_tool_result"), "{e}");
}

#[test]
fn tool_references_find_the_known_definitions() {
    let body = parse_json(
        r#"{"messages":[{"role":"user","content":"Find a tool"},
              {"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"search","input":{}}]},
              {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[{"type":"tool_reference","tool_name":"mcp__clock__get_time"}]}]}]}"#,
    )
    .unwrap();
    assert!(has_tool_reference(&body));
    let tool_text = |t: &Translated| {
        t.chat.get("messages").and_then(JsonValue::as_array).unwrap()[2]
            .get("content")
            .and_then(JsonValue::as_str)
            .unwrap()
            .to_string()
    };
    assert_eq!(tool_text(&translate(&body).unwrap()), "Tool mcp__clock__get_time is not available.");
    let def = parse_json(r#"{"type":"function","function":{"name":"mcp__clock__get_time","parameters":{"type":"object"}}}"#).unwrap();
    let t = translate_with(&body, &[def]).unwrap();
    let text = tool_text(&t);
    assert!(text.starts_with("Tool mcp__clock__get_time is now available:"), "{text}");
    assert!(!has_tool_reference(&parse_json(r#"{"messages":[{"role":"user","content":"x"}]}"#).unwrap()));
}

#[test]
fn mcp_blocks_of_the_builder() {
    let header = ToolDelta {
        index: 0,
        header: true,
        id: "call_A".into(),
        name: "mcp__docs__search".into(),
        arguments: "{\"q\":1}".into(),
    };
    let mut b = Builder::new(true).with_server_tools(vec![(
        "mcp__docs__search".into(),
        "docs".into(),
        "search".into(),
    )]);
    let mut ev = b.feed(&Delta {
        tool_deltas: vec![header],
        ..Delta::default()
    });
    assert_eq!(b.call_block_id("call_A", "mcp__docs__search"), "mcptoolu_A");
    assert_eq!(b.call_block_id("call_B", "client_tool"), "toolu_B");
    ev.push_str(&b.push_result("mcptoolu_A", false, &["hit".to_string()]));
    ev.push_str(&b.finish("end_turn", "", &usage_json(1, 2), ""));
    let names: Vec<String> = events(&ev).into_iter().map(|e| e.0).collect();
    assert_eq!(
        names,
        [
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "content_block_start",
            "content_block_stop",
            "message_delta",
            "message_stop"
        ]
    );
    let msg = parse_json(&b.message("m", "m", "end_turn", "", &usage_json(1, 2), "")).unwrap();
    assert_eq!(
        msg.get("content").unwrap().dump(),
        r#"[{"type":"mcp_tool_use","id":"mcptoolu_A","name":"search","server_name":"docs","input":{"q":1}},{"type":"mcp_tool_result","tool_use_id":"mcptoolu_A","is_error":false,"content":[{"type":"text","text":"hit"}]}]"#
    );
    assert_eq!(
        usage_json_parts(3, 4, 5),
        r#"{"input_tokens":3,"cache_creation_input_tokens":0,"cache_read_input_tokens":4,"output_tokens":5}"#
    );
}

#[test]
fn the_engine_s_own_request_fields_reach_the_chat_request() {
    // `cache_prompt: false` asks for a whole prefill (no rows taken over from the device or
    // from host memory): a Messages client must be able to ask for it too
    let t = translate_str(
        r#"{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],
            "cache_prompt":false,"seed":7,"min_p":0.05,"coupled":false,"gaudium_date":"2026-12-24"}"#,
    )
    .unwrap();
    assert_eq!(t.chat.get("gaudium_date").and_then(JsonValue::as_str), Some("2026-12-24"));
    assert_eq!(t.chat.get("cache_prompt").and_then(JsonValue::as_bool), Some(false));
    assert_eq!(t.chat.get("seed").and_then(JsonValue::as_u64), Some(7));
    assert_eq!(t.chat.get("coupled").and_then(JsonValue::as_bool), Some(false));
    assert!(t.ignored.is_empty(), "{:?}", t.ignored);
    // a request that does not name it leaves the chat endpoint's default (reuse allowed)
    let t = translate_str(
        r#"{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#,
    )
    .unwrap();
    assert!(t.chat.get("cache_prompt").is_none());
    let t = translate_str(
        r#"{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"cache_prompt":true}"#,
    )
    .unwrap();
    assert_eq!(t.chat.get("cache_prompt").and_then(JsonValue::as_bool), Some(true));
}

#[test]
fn signatures_ids_and_errors() {
    for text in ["", "a", "ab", "abc", "need the tool ü😀\n"] {
        assert_eq!(
            signature_reasoning(&thinking_signature(text)).as_deref(),
            Some(text)
        );
    }
    assert_eq!(
        thinking_signature("need the tool"),
        "Gdm1bmVlZCB0aGUgdG9vbA=="
    );
    assert_eq!(signature_reasoning("EqQBCkgIA..."), None);
    assert_eq!(
        (tool_use_id("call_abc"), tool_use_id("xyz")),
        ("toolu_abc".to_string(), "toolu_xyz".to_string())
    );
    assert_eq!(
        error_json(503, "busy"),
        r#"{"type":"error","error":{"type":"overloaded_error","message":"busy"}}"#
    );
    assert_eq!(error_type(500), "api_error");
}

/// The events of a stream as `(event name, data)`.
fn events(stream: &str) -> Vec<(String, JsonValue)> {
    stream
        .split("\n\n")
        .filter(|e| !e.is_empty())
        .map(|e| {
            let (name, data) = e.split_once('\n').unwrap();
            (
                name.strip_prefix("event: ").unwrap().to_string(),
                parse_json(data.strip_prefix("data: ").unwrap()).unwrap(),
            )
        })
        .collect()
}

#[test]
fn a_stream_accumulates_to_the_non_streaming_message() {
    let header = |index, id: &str, name: &str| ToolDelta {
        index,
        header: true,
        id: id.into(),
        name: name.into(),
        arguments: String::new(),
    };
    let frag = |index, a: &str| ToolDelta {
        index,
        arguments: a.into(),
        ..ToolDelta::default()
    };
    let deltas = vec![
        Delta {
            reasoning: "I should ".into(),
            ..Delta::default()
        },
        Delta {
            reasoning: "check.".into(),
            content: "Let me ".into(),
            ..Delta::default()
        },
        Delta {
            content: "look.".into(),
            tool_deltas: vec![header(0, "call_A", "get_weather"), frag(0, "{\"city\":")],
            ..Delta::default()
        },
        Delta {
            tool_deltas: vec![frag(0, "\"Oslo\"}"), header(1, "call_B", "now")],
            ..Delta::default()
        },
    ];
    let mut b = Builder::new(true);
    let mut stream = Builder::message_start("msg_1", "m", 12);
    for d in &deltas {
        stream.push_str(&b.feed(d));
    }
    let usage = usage_json(12, 30);
    stream.push_str(&b.finish("tool_use", "", &usage, ",\"x\":1"));
    // closing again owes nothing
    assert_eq!(b.close(), "");

    let ev = events(&stream);
    let names: Vec<&str> = ev.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "content_block_start",
            "content_block_stop",
            "message_delta",
            "message_stop"
        ]
    );
    // every block starts once and stops once, with growing indices
    let idx = |name: &str| -> Vec<u64> {
        ev.iter()
            .filter(|(n, _)| n == name)
            .map(|(_, d)| d.get("index").and_then(JsonValue::as_u64).unwrap())
            .collect()
    };
    assert_eq!(idx("content_block_start"), [0, 1, 2, 3]);
    assert_eq!(idx("content_block_stop"), [0, 1, 2, 3]);
    // the deltas of each block rebuild the final message's block
    let msg = parse_json(&b.message("msg_1", "m", "tool_use", "", &usage, "")).unwrap();
    let blocks = msg.get("content").and_then(JsonValue::as_array).unwrap();
    let joined = |i: u64, kind: &str, field: &str| -> String {
        ev.iter()
            .filter(|(n, d)| {
                n == "content_block_delta"
                    && d.get("index").and_then(JsonValue::as_u64) == Some(i)
            })
            .filter_map(|(_, d)| {
                d.get("delta")
                    .filter(|x| x.get("type").and_then(JsonValue::as_str) == Some(kind))
            })
            .map(|x| {
                x.get(field)
                    .and_then(JsonValue::as_str)
                    .unwrap()
                    .to_string()
            })
            .collect()
    };
    assert_eq!(
        blocks[0].get("thinking").and_then(JsonValue::as_str),
        Some("I should check.")
    );
    assert_eq!(joined(0, "thinking_delta", "thinking"), "I should check.");
    assert_eq!(
        blocks[0]
            .get("signature")
            .and_then(JsonValue::as_str)
            .map(str::to_string),
        Some(joined(0, "signature_delta", "signature"))
    );
    assert_eq!(
        blocks[1].get("text").and_then(JsonValue::as_str),
        Some("Let me look.")
    );
    assert_eq!(joined(1, "text_delta", "text"), "Let me look.");
    assert_eq!(
        blocks[2].dump(),
        r#"{"type":"tool_use","id":"toolu_A","name":"get_weather","input":{"city":"Oslo"}}"#
    );
    assert_eq!(
        joined(2, "input_json_delta", "partial_json"),
        "{\"city\":\"Oslo\"}"
    );
    assert_eq!(
        blocks[3].dump(),
        r#"{"type":"tool_use","id":"toolu_B","name":"now","input":{}}"#
    );
    assert_eq!(
        msg.get("stop_reason").and_then(JsonValue::as_str),
        Some("tool_use")
    );
    assert_eq!(
        msg.get("usage")
            .and_then(|u| u.get("output_tokens"))
            .and_then(JsonValue::as_u64),
        Some(30)
    );
    let (_, md) = &ev[ev.len() - 2];
    assert_eq!(md.get("x").and_then(JsonValue::as_u64), Some(1));
    assert_eq!(
        md.get("delta")
            .and_then(|d| d.get("stop_reason"))
            .and_then(JsonValue::as_str),
        Some("tool_use")
    );

    // thinking not shown: the block carries only its signature
    let mut hidden = Builder::new(false);
    let out = hidden.feed(&Delta {
        reasoning: "secret".into(),
        ..Delta::default()
    }) + &hidden.finish("end_turn", "", &usage, "");
    assert!(!out.contains("thinking_delta") && out.contains("signature_delta"));
    let msg = parse_json(&hidden.message("m", "m", "end_turn", "END", &usage, "")).unwrap();
    let block = &msg.get("content").and_then(JsonValue::as_array).unwrap()[0];
    assert_eq!(block.get("thinking").and_then(JsonValue::as_str), Some(""));
    assert_eq!(
        block
            .get("signature")
            .and_then(JsonValue::as_str)
            .and_then(signature_reasoning)
            .as_deref(),
        Some("secret")
    );
    assert_eq!(
        msg.get("stop_sequence").and_then(JsonValue::as_str),
        Some("END")
    );
}
