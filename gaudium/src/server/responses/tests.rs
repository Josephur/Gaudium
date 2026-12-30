//! Tests of the Responses API translation and store.

use super::super::outparse::ToolDelta;
use super::*;
use crate::json::parse_json;

#[test]
fn response_ids_are_128_random_bits() {
    let ids: Vec<String> = (0..64).map(|_| new_response_id().unwrap()).collect();
    for id in &ids {
        let hex = id.strip_prefix("resp_").unwrap();
        assert_eq!(hex.len(), 32, "{id}");
        assert!(hex.bytes().all(|b| b.is_ascii_hexdigit()), "{id}");
    }
    // ids made one after another share no clock or counter prefix: every pair differs early
    for w in ids.windows(2) {
        assert_ne!(w[0][..13], w[1][..13], "{} {}", w[0], w[1]);
    }
    // and the item ids carry the same digits
    assert_eq!(suffix(&ids[0]).len(), 32);
}

fn tr(body: &str) -> R<Translated> {
    translate(&parse_json(body).unwrap(), "resp_abc", &|_| None, true)
}

fn msgs(t: &Translated) -> String {
    t.chat.get("messages").unwrap().dump()
}

#[test]
fn a_context_with_many_small_json_nodes_is_counted_as_held() {
    // A tool schema of many small properties, many metadata pairs and an echoed field: as
    // parsed trees these would hold far more than their serialised length (a node, a vector
    // slot and a string per value); the context holds them as text, and its size counts
    // every byte of that text.
    let props: Vec<String> = (0..4000)
        .map(|i| format!("\"p{i}\":{{\"type\":\"string\"}}"))
        .collect();
    let meta: Vec<String> = (0..200).map(|i| format!("\"k{i}\":\"v\"")).collect();
    let body = format!(
        r#"{{"model":"m","input":"Hi","user":"u",
        "tools":[{{"type":"function","name":"f","parameters":{{"type":"object","properties":{{{}}}}}}}],
        "tool_choice":{{"type":"function","name":"f"}},"metadata":{{{}}}}}"#,
        props.join(","),
        meta.join(",")
    );
    let req = parse_json(&body).unwrap();
    let h = tr(&body).unwrap().head;
    // the fields are the request's own JSON, as text
    assert_eq!(h.tools, req.get("tools").unwrap().dump());
    assert_eq!(h.tool_choice, req.get("tool_choice").unwrap().dump());
    assert_eq!(h.metadata, req.get("metadata").unwrap().dump());
    assert_eq!(h.echo, vec![("user", "\"u\"".to_string())]);
    // the account covers every text the context holds, and stays within a fixed overhead of it
    let texts = h.input.capacity()
        + h.tools.capacity()
        + h.tool_choice.capacity()
        + h.metadata.capacity()
        + h.echo.iter().map(|(_, v)| v.capacity()).sum::<usize>();
    let size = h.size();
    assert!(size >= texts as u64, "{size} < {texts}");
    assert!(size <= texts as u64 + 4096, "{size} > {texts} + 4096");
    assert!(h.tools.len() > 4000 * 20);
}

#[test]
fn a_string_input_is_one_user_message_after_the_instructions() {
    let t = tr(
        r#"{"model":"m","instructions":"Be brief.","input":"Hi","max_output_tokens":64,
        "temperature":0.2,"reasoning":{"effort":"low"},"stream":true}"#,
    )
    .unwrap();
    assert_eq!(
        msgs(&t),
        r#"[{"role":"system","content":"Be brief."},{"role":"user","content":[{"type":"text","text":"Hi"}]}]"#
    );
    assert_eq!(t.chat.get("max_tokens").unwrap().as_u64(), Some(64));
    assert_eq!(
        t.chat.get("reasoning_effort").unwrap().as_str(),
        Some("low")
    );
    assert_eq!(t.chat.get("stream").unwrap().as_bool(), Some(true));
    assert_eq!(
        t.chat.get("gaudium_response_id").unwrap().as_str(),
        Some("resp_abc")
    );
    assert!(t.ignored.is_empty(), "{:?}", t.ignored);
    // the item kept for the store has an id
    assert_eq!(t.head.input_items().len(), 1);
    assert!(t.head.input_items()[0]
        .get("id")
        .unwrap()
        .as_str()
        .unwrap()
        .starts_with("msg_"));
    assert!(t.head.store);
}

#[test]
fn a_function_call_round_trip_becomes_an_assistant_call_and_a_tool_message() {
    let t = tr(r#"{"input":[
        {"role":"developer","content":"Use tools."},
        {"role":"user","content":[{"type":"input_text","text":"Weather in Oslo?"}]},
        {"type":"reasoning","id":"rs_1","summary":[],"content":[{"type":"reasoning_text","text":"Need the tool."}]},
        {"type":"function_call","id":"fc_1","call_id":"call_1","name":"get_weather","arguments":"{\"city\":\"Oslo\"}"},
        {"type":"function_call_output","call_id":"call_1","output":"sunny"}],
        "tools":[{"type":"function","name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}},"strict":true}],
        "tool_choice":{"type":"function","name":"get_weather"}}"#)
    .unwrap();
    assert_eq!(
        msgs(&t),
        concat!(
            r#"[{"role":"system","content":"Use tools."},{"role":"user","content":[{"type":"text","text":"Weather in Oslo?"}]},"#,
            r#"{"role":"assistant","content":"","reasoning_content":"Need the tool.","tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Oslo\"}"}}]},"#,
            r#"{"role":"tool","tool_call_id":"call_1","content":"sunny"}]"#
        )
    );
    assert_eq!(
        t.chat.get("tool_choice").unwrap().dump(),
        r#"{"type":"function","function":{"name":"get_weather"}}"#
    );
    assert_eq!(
        t.chat.get("tools").unwrap().dump(),
        r#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}},"strict":true}}]"#
    );
    // strict is applied (the chat path holds the arguments to the parameters)
    assert!(t.ignored.is_empty(), "{:?}", t.ignored);
}

#[test]
fn text_format_becomes_the_chat_response_format() {
    let rf = |body: &str| tr(body).unwrap().chat.get("response_format").map(JsonValue::dump);
    assert_eq!(rf(r#"{"input":"x"}"#), None);
    assert_eq!(rf(r#"{"input":"x","text":{"format":{"type":"text"}}}"#), None);
    assert_eq!(
        rf(r#"{"input":"x","text":{"format":{"type":"json_object"}}}"#).as_deref(),
        Some(r#"{"type":"json_object"}"#)
    );
    let t = tr(r#"{"input":"x","text":{"format":{"type":"json_schema","name":"p","description":"d",
        "schema":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]},"strict":true}}}"#)
    .unwrap();
    assert_eq!(
        t.chat.get("response_format").unwrap().dump(),
        r#"{"type":"json_schema","json_schema":{"name":"p","description":"d","schema":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]},"strict":true}}"#
    );
    assert!(t.ignored.is_empty(), "{:?}", t.ignored);
    // the response echoes the format as sent
    assert!(t.head.text_format.contains("\"json_schema\""), "{}", t.head.text_format);
}

#[test]
fn allowed_tools_narrow_the_offered_tools() {
    let t = tr(r#"{"input":"x","tools":[{"type":"function","name":"a"},{"type":"function","name":"b"}],
        "tool_choice":{"type":"allowed_tools","mode":"required","tools":[{"type":"function","name":"b"}]}}"#)
    .unwrap();
    assert_eq!(
        t.chat.get("tool_choice").unwrap().as_str(),
        Some("required")
    );
    let tools = t.chat.get("tools").unwrap().dump();
    assert!(
        tools.contains("\"b\"") && !tools.contains("\"a\""),
        "{tools}"
    );
}

#[test]
fn refusals_name_the_field() {
    for (body, param) in [
        (r#"{"input":"x","background":true}"#, "background"),
        (r#"{"input":"x","conversation":"conv_1"}"#, "conversation"),
        (r#"{"input":"x","top_logprobs":3}"#, "top_logprobs"),
        (
            r#"{"input":"x","text":{"format":{"type":"xml"}}}"#,
            "text.format",
        ),
        (
            r#"{"input":"x","text":{"format":{"type":"json_schema","name":"n"}}}"#,
            "text.format.schema",
        ),
        (
            r#"{"input":"x","text":{"format":{"type":"json_schema","name":3,"schema":{}}}}"#,
            "text.format.name",
        ),
        (
            r#"{"input":"x","tools":[{"type":"function","name":"f","strict":"yes"}]}"#,
            "tools[0].strict",
        ),
        (
            r#"{"input":"x","tools":[{"type":"web_search"}]}"#,
            "tools[0].type",
        ),
        (
            r#"{"input":"x","tools":[{"type":"code_interpreter","container":{"type":"auto"}}]}"#,
            "tools[0].type",
        ),
        (
            r#"{"input":"x","include":["message.output_text.logprobs"]}"#,
            "include",
        ),
        (
            r#"{"input":"x","previous_response_id":"resp_nope"}"#,
            "previous_response_id",
        ),
        (
            r#"{"input":[{"type":"item_reference","id":"msg_1"}]}"#,
            "input[0]",
        ),
        (
            r#"{"input":[{"role":"user","content":[{"type":"input_image","file_id":"file_1"}]}]}"#,
            "input[0].content[0].file_id",
        ),
        (
            r#"{"input":[{"role":"user","content":[{"type":"input_file","filename":"a.pdf"}]}]}"#,
            "input[0].content[0]",
        ),
        (
            r#"{"input":"x","max_output_tokens":0}"#,
            "max_output_tokens",
        ),
        (
            r#"{"input":"x","tools":[{"type":"function","name":"a"}],"tool_choice":{"type":"function","name":"b"}}"#,
            "tool_choice.name",
        ),
    ] {
        let e = tr(body).unwrap_err();
        assert_eq!(e.param.as_deref(), Some(param), "{body}: {}", e.message);
        assert_eq!(e.status, 400);
    }
    // the built-in tool is named in the message
    let e = tr(r#"{"input":"x","tools":[{"type":"web_search"}]}"#).unwrap_err();
    assert!(
        e.message.contains("'web_search' is a built-in tool"),
        "{}",
        e.message
    );
    // unresolved input_image file_id points to the Files API instead of claiming no files exist
    let e = tr(r#"{"input":[{"role":"user","content":[{"type":"input_image","file_id":"file_1"}]}]}"#).unwrap_err();
    assert!(e.message.contains("--files-dir"), "{}", e.message);
    assert!(!e.message.contains("keeps no files"), "{}", e.message);
}

#[test]
fn values_that_change_nothing_pass_and_others_are_reported() {
    let t = tr(r#"{"input":"x","background":false,"top_logprobs":0,"truncation":"disabled",
        "text":{"format":{"type":"text"}},"store":false,"user":"u1","service_tier":"auto","future":1,"gaudium_date":"2026-12-24"}"#)
    .unwrap();
    assert_eq!(t.chat.get("gaudium_date").and_then(JsonValue::as_str), Some("2026-12-24"));
    assert_eq!(t.ignored.len(), 3, "{:?}", t.ignored);
    assert!(t.ignored[0].starts_with("user (not applied"));
    assert!(t.ignored[1].starts_with("service_tier (not applied"));
    assert_eq!(t.ignored[2], "future (unknown field)");
    assert!(!t.head.store && t.head.encrypted);
}

#[test]
fn a_previous_response_is_prepended_without_its_instructions() {
    let prior = Arc::new(StoredResponse {
        id: "resp_1".into(),
        response: r#"{"id":"resp_1","output":[{"type":"message","id":"msg_b","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Hello.","annotations":[]}]}]}"#.into(),
        input: r#"[{"type":"message","id":"msg_a","role":"user","content":"Hi"}]"#.into(),
        own_from: 0,
    });
    let t = translate(
        &parse_json(
            r#"{"previous_response_id":"resp_1","instructions":"New.","input":"And?"}"#,
        )
        .unwrap(),
        "resp_2",
        &|id| (id == "resp_1").then(|| Arc::clone(&prior)),
        true,
    )
    .unwrap();
    assert_eq!(
        msgs(&t),
        r#"[{"role":"system","content":"New."},{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello."},{"role":"user","content":[{"type":"text","text":"And?"}]}]"#
    );
    assert_eq!(t.head.own_from, 2);
    assert_eq!(t.head.input_items().len(), 3);
}

#[test]
fn our_encrypted_reasoning_comes_back_as_the_reasoning_text() {
    let enc = thinking_signature("hidden thought");
    let t = tr(&format!(
        r#"{{"input":[{{"role":"user","content":"q"}},{{"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"{enc}"}},
        {{"type":"message","role":"assistant","content":[{{"type":"output_text","text":"a"}}]}},{{"role":"user","content":"q2"}}]}}"#
    ))
    .unwrap();
    assert!(
        msgs(&t).contains(
            r#"{"role":"assistant","content":"a","reasoning_content":"hidden thought"}"#
        ),
        "{}",
        msgs(&t)
    );
}

fn header(id: &str, name: &str) -> ToolDelta {
    ToolDelta {
        index: 0,
        header: true,
        id: id.into(),
        name: name.into(),
        arguments: String::new(),
    }
}

fn events(s: &str) -> Vec<JsonValue> {
    s.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .map(|d| parse_json(d).unwrap())
        .collect()
}

#[test]
fn completion_time_belongs_to_the_response_even_when_rendered_again() {
    let mut b = Builder::new(Arc::new(Head::default()), "resp_x", "m", 7, 0.5, 1.0);
    let render = |b: &Builder, in_progress| {
        parse_json(&b.response(Ending::Completed, None, "null", true, "", in_progress)).unwrap()
    };
    assert_eq!(render(&b, true).get("completed_at"), Some(&JsonValue::Null));
    b.close_at(
        Ending::Completed,
        UNIX_EPOCH + std::time::Duration::from_secs(11),
    );
    let stored = render(&b, false);
    assert_eq!(stored.get("completed_at").unwrap().as_u64(), Some(11));
    assert_eq!(render(&b, false), stored);
}

#[test]
fn the_builder_streams_items_in_order_with_rising_sequence_numbers() {
    let mut b = Builder::new(Arc::new(Head::default()), "resp_x", "m", 7, 0.5, 1.0);
    let mut out = b.start();
    out.push_str(&b.feed(&Delta {
        reasoning: "think".into(),
        ..Delta::default()
    }));
    out.push_str(&b.feed(&Delta {
        content: "Hi".into(),
        ..Delta::default()
    }));
    out.push_str(&b.feed(&Delta {
        content: " there".into(),
        ..Delta::default()
    }));
    let mut d = Delta::default();
    d.tool_deltas.push(header("call_9", "f"));
    d.tool_deltas.push(ToolDelta {
        index: 0,
        header: false,
        id: String::new(),
        name: String::new(),
        arguments: "{\"a\":1}".into(),
    });
    out.push_str(&b.feed(&d));
    out.push_str(&b.close(Ending::Completed));
    let r = b.response(
        Ending::Completed,
        None,
        &usage_json(5, 0, 4, 1),
        true,
        "",
        false,
    );
    out.push_str(&b.finish(Ending::Completed, &r));
    let ev = events(&out);
    let kinds: Vec<&str> = ev
        .iter()
        .map(|e| e.get("type").unwrap().as_str().unwrap())
        .collect();
    assert_eq!(
        kinds,
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.reasoning_text.delta",
            "response.reasoning_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.output_item.added",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.output_item.done",
            "response.completed",
        ]
    );
    for (i, e) in ev.iter().enumerate() {
        assert_eq!(e.get("sequence_number").unwrap().as_u64(), Some(i as u64));
    }
    // the event name of each frame is its type
    assert!(out.contains(
        "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\""
    ));
    let done = ev.last().unwrap().get("response").unwrap();
    let output = done.get("output").unwrap().as_array().unwrap();
    assert_eq!(output.len(), 3);
    assert_eq!(
        output[1].get("content").unwrap().dump(),
        r#"[{"type":"output_text","text":"Hi there","annotations":[],"logprobs":[]}]"#
    );
    assert_eq!(output[2].get("call_id").unwrap().as_str(), Some("call_9"));
    assert_eq!(output[2].get("id").unwrap().as_str(), Some("fc_9"));
    assert_eq!(
        output[2].get("arguments").unwrap().as_str(),
        Some("{\"a\":1}")
    );
    assert_eq!(done.get("status").unwrap().as_str(), Some("completed"));
    assert_eq!(
        done.get("usage")
            .unwrap()
            .get("total_tokens")
            .unwrap()
            .as_u64(),
        Some(9)
    );
    // the stored items are the response's output
    assert_eq!(b.output_items().len(), 3);
}

#[test]
fn an_output_limit_leaves_the_open_item_incomplete() {
    let mut b = Builder::new(Arc::new(Head::default()), "resp_x", "m", 7, 0.5, 1.0);
    b.feed(&Delta {
        content: "Hal".into(),
        ..Delta::default()
    });
    b.close(Ending::Incomplete);
    let r =
        parse_json(&b.response(Ending::Incomplete, None, "null", false, "", false)).unwrap();
    assert_eq!(r.get("status").unwrap().as_str(), Some("incomplete"));
    assert_eq!(r.get("completed_at"), Some(&JsonValue::Null));
    assert_eq!(
        r.get("incomplete_details").unwrap().dump(),
        r#"{"reason":"max_output_tokens"}"#
    );
    assert_eq!(
        r.get("output").unwrap().as_array().unwrap()[0]
            .get("status")
            .unwrap()
            .as_str(),
        Some("incomplete")
    );
}

#[test]
fn input_items_are_paged_newest_first() {
    let r = StoredResponse {
        id: "resp_1".into(),
        response: "{}".into(),
        input: format!(
            "[{}]",
            (0..5)
                .map(|i| format!(r#"{{"type":"message","id":"m{i}","role":"user","content":"x"}}"#))
                .collect::<Vec<_>>()
                .join(",")
        ),
        own_from: 1,
    };
    let p = parse_json(&input_items_page(&r, None, Some("2"), None).unwrap()).unwrap();
    assert_eq!(p.get("first_id").unwrap().as_str(), Some("m4"));
    assert_eq!(p.get("last_id").unwrap().as_str(), Some("m3"));
    assert_eq!(p.get("has_more").unwrap().as_bool(), Some(true));
    let p = parse_json(&input_items_page(&r, Some("m3"), None, None).unwrap()).unwrap();
    assert_eq!(p.get("data").unwrap().as_array().unwrap().len(), 2);
    assert_eq!(p.get("has_more").unwrap().as_bool(), Some(false));
    let p = parse_json(&input_items_page(&r, None, None, Some("asc")).unwrap()).unwrap();
    assert_eq!(p.get("first_id").unwrap().as_str(), Some("m1"));
    assert!(input_items_page(&r, None, Some("0"), None).is_err());
}
