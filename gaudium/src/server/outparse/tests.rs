//! Tests of the reply reader, in pieces of every size.

use super::*;
use crate::json::parse_json;
use std::collections::BTreeMap;

#[derive(Default)]
struct Streamed {
    r: String,
    c: String,
    calls: Vec<ToolCall>,
    args: BTreeMap<usize, String>,
    names: BTreeMap<usize, String>,
    ids: BTreeMap<usize, String>,
    headers: BTreeMap<usize, usize>,
    order_ok: bool,
}

impl Streamed {
    fn add(&mut self, d: Delta) {
        self.r.push_str(&d.reasoning);
        self.c.push_str(&d.content);
        self.calls.extend(d.tool_calls);
        for x in d.tool_deltas {
            if x.header {
                *self.headers.entry(x.index).or_default() += 1;
                self.names.insert(x.index, x.name.clone());
                self.ids.insert(x.index, x.id.clone());
            } else if !self.headers.contains_key(&x.index) {
                self.order_ok = false; // a fragment before its header
            }
            self.args.entry(x.index).or_default().push_str(&x.arguments);
        }
    }

    /// Every call's streamed header and fragments agree with the finished call.
    fn consistent(&self) -> bool {
        self.order_ok
            && self.headers.len() == self.calls.len()
            && self.calls.iter().enumerate().all(|(i, c)| {
                self.headers.get(&i) == Some(&1)
                    && self.args.get(&i) == Some(&c.arguments)
                    && self.names.get(&i) == Some(&c.name)
                    && self.ids.get(&i) == Some(&c.id)
                    && parse_json(&c.arguments).is_ok_and(|j| j.as_object().is_some())
            })
    }
}

/// Feeds `text` in pieces of `step` characters.
fn stream_parse(p: &mut OutputParser, text: &str, step: usize) -> Streamed {
    let mut s = Streamed {
        order_ok: true,
        ..Streamed::default()
    };
    let chars: Vec<char> = text.chars().collect();
    for piece in chars.chunks(step.max(1)) {
        if p.stopped() {
            break;
        }
        s.add(p.feed(&piece.iter().collect::<String>()));
    }
    s.add(p.finish());
    s
}

fn tools() -> JsonValue {
    parse_json(
        r#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{
             "city":{"type":"string"},"days":{"type":"integer"},"opts":{"type":"object"},"ok":{"type":"boolean"}}}}},
            {"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{
             "path":{"type":"string"},"content":{"type":"string"}}}}}]"#,
    )
    .unwrap()
}

fn params(reasoning_open: bool) -> OutputParser {
    OutputParser::new(
        reasoning_open,
        true,
        Some(tools()),
        Vec::new(),
        OutputFormat::default(),
    )
}

fn gemma() -> OutputFormat {
    let cfg = parse_json(
        r#"{"response_template": {"fields": {
            "thinking": {"close": "<channel|>", "content": "text", "open": "<|channel>thought\n"},
            "tool_calls": {"close": "<tool_call|>", "content": "json",
              "content_args": {"string_delims": [["<|\"|>", "<|\"|>"]], "unquoted_keys": true},
              "open_pattern": "<\\|tool_call>call:(?P<name>\\w+)", "repeats": true}}}}"#,
    )
    .unwrap();
    OutputFormat::detect(Some(&cfg), "").0
}

fn args_of(c: &ToolCall) -> JsonValue {
    parse_json(&c.arguments).unwrap()
}

#[test]
fn reasoning_and_content_split_at_every_piece_size() {
    let text = "\n First I think. \n</think>\n\nThe answer is 4.\n";
    for step in 1..=text.len() {
        let mut p = OutputParser::new(true, true, None, Vec::new(), OutputFormat::default());
        let s = stream_parse(&mut p, text, step);
        assert_eq!(
            (s.r.as_str(), s.c.as_str()),
            ("First I think.", "The answer is 4.\n"),
            "step {step}"
        );
    }
    // the model opens its reasoning itself; a reply without reasoning is all content
    let mut p = OutputParser::new(false, true, None, Vec::new(), OutputFormat::default());
    let s = stream_parse(&mut p, "<think>\nhm\n</think>\n\nHi", 3);
    assert_eq!((s.r.as_str(), s.c.as_str()), ("hm", "Hi"));
    let mut p = OutputParser::new(false, true, None, Vec::new(), OutputFormat::default());
    assert_eq!(
        stream_parse(&mut p, "<thin air> is content", 2).c,
        "<thin air> is content"
    );
    // reasoning left in the content when it is not split out
    let mut p = OutputParser::new(true, false, None, Vec::new(), OutputFormat::default());
    assert_eq!(stream_parse(&mut p, "a</think>b", 2).c, "a</think>b");
    // generation cut inside the reasoning
    let mut p = OutputParser::new(true, true, None, Vec::new(), OutputFormat::default());
    let s = stream_parse(&mut p, "still thinking </thi", 4);
    assert_eq!((s.r.as_str(), s.c.as_str()), ("still thinking </thi", ""));
}

#[test]
fn stop_strings_cut_the_text_and_are_never_emitted() {
    for step in 1..=12 {
        let mut p = OutputParser::new(
            false,
            true,
            None,
            vec!["STOP".into(), "\n\n##".into()],
            OutputFormat::default(),
        );
        let s = stream_parse(&mut p, "one STO two\n\n## three STOP four", step);
        assert_eq!(s.c, "one STO two", "step {step}");
        assert!(p.stopped());
        assert_eq!(p.matched_stop(), "\n\n##");
    }
    // text that only looked like a stop string comes out at the end
    let mut p = OutputParser::new(
        false,
        true,
        None,
        vec!["STOP".into()],
        OutputFormat::default(),
    );
    let s = stream_parse(&mut p, "almost STO", 1);
    assert_eq!(s.c, "almost STO");
    assert!(!p.stopped() && p.matched_stop().is_empty());
}

#[test]
fn parameter_block_calls_stream_at_every_split_point() {
    // reasoning, content, three calls; a string value with quotes / backslashes / a tab /
    // non-ASCII / a fake tag / a control character, a value that is only newlines, typed
    // values, an untyped parameter (JSON when it parses)
    let body2 = "line \"one\"\\n\ttab\nü€😀 <parameter=fake> x</paramet\u{1}y\n\nend";
    let text = format!(
        "Thinking it over.\n</think>\n\nOk.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nNew \"York\"\n</parameter>\n<parameter=days>\n3\n</parameter>\n\
         <parameter=opts>\n{{\"u\": \"c\", \"n\": [1, 2]}}\n</parameter>\n<parameter=ok>\nTrue\n</parameter>\n<parameter=extra>\n[1,2]\n</parameter>\n</function>\n</tool_call>\n\
         <tool_call>\n<function=write_file>\n<parameter=path>\n/tmp/a b.txt\n</parameter>\n<parameter=content>\n{body2}\n</parameter>\n</function>\n</tool_call>\n\
         <tool_call>\n<function=write_file>\n<parameter=path>\n\n\n</parameter>\n<parameter=content>\n\n</parameter>\n</function>\n</tool_call>"
    );
    for step in 1..=text.chars().count() {
        let mut p = params(true);
        let s = stream_parse(&mut p, &text, step);
        assert_eq!(
            (s.r.as_str(), s.c.as_str()),
            ("Thinking it over.", "Ok."),
            "step {step}"
        );
        assert_eq!(s.calls.len(), 3, "step {step}");
        assert!(s.consistent(), "step {step}");
        assert_eq!(
            args_of(&s.calls[0]),
            parse_json(r#"{"city":"New \"York\"","days":3,"opts":{"u":"c","n":[1,2]},"ok":true,"extra":[1,2]}"#).unwrap(),
            "step {step}"
        );
        let a1 = args_of(&s.calls[1]);
        assert_eq!(
            a1.get("path").and_then(JsonValue::as_str),
            Some("/tmp/a b.txt")
        );
        assert_eq!(
            a1.get("content").and_then(JsonValue::as_str),
            Some(body2),
            "step {step}"
        );
        assert_eq!(
            s.calls[1].arguments,
            a1.dump(),
            "the streamed text is compact JSON"
        );
        let a2 = args_of(&s.calls[2]);
        assert_eq!(a2.get("path").and_then(JsonValue::as_str), Some("\n"));
        assert_eq!(a2.get("content").and_then(JsonValue::as_str), Some(""));
        assert_eq!(p.tool_calls(), s.calls.as_slice());
    }
}

#[test]
fn a_call_header_goes_out_first_and_strings_stream() {
    let mut p = params(false);
    let d = p.feed("<tool_call>\n<function=write_file>\n");
    assert_eq!(d.tool_deltas.len(), 1);
    assert!(d.tool_deltas[0].header && d.tool_deltas[0].name == "write_file");
    assert!(d.tool_deltas[0].id.starts_with("call_") && d.tool_deltas[0].id.len() == 29);
    let d = p.feed("<parameter=content>\nhello wor");
    assert_eq!(d.tool_deltas[0].arguments, "{\"content\":\"hello wor");
    // the trailing newline is held (it may be the template's)
    let d = p.feed("ld\n");
    assert_eq!(d.tool_deltas[0].arguments, "ld");
    p.feed("x\n</parameter>\n</function>\n</tool_call>");
    assert_eq!(
        p.tool_calls()[0].arguments,
        "{\"content\":\"hello world\\nx\"}"
    );
    // two calls never share an id
    let mut q = params(false);
    stream_parse(&mut q, "<tool_call>\n<function=a>\n</function>\n</tool_call>\n<tool_call>\n<function=b>\n</function>\n</tool_call>", 7);
    assert_eq!(q.tool_calls().len(), 2);
    assert_ne!(q.tool_calls()[0].id, q.tool_calls()[1].id);
}

#[test]
fn cut_malformed_and_limited_calls() {
    // a call cut by the end of generation is closed and kept
    let mut p = params(false);
    let s = stream_parse(
        &mut p,
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nPar",
        3,
    );
    assert_eq!(s.calls.len(), 1);
    assert_eq!(s.calls[0].arguments, "{\"city\":\"Par\"}");
    assert!(s.consistent());
    // a block without a function is content; so is one cut before its name is complete
    let mut p = params(false);
    let s = stream_parse(&mut p, "See <tool_call> the docs </tool_call> ok", 2);
    assert!(s.calls.is_empty());
    assert_eq!(s.c, "See<tool_call> the docs </tool_call> ok");
    let mut p = params(false);
    let s = stream_parse(&mut p, "text <tool_call>\n<function=x", 4);
    assert!(s.calls.is_empty());
    assert_eq!(s.c, "text<tool_call>\n<function=x");
    // two functions in one block are two calls
    let mut p = params(false);
    let s = stream_parse(&mut p, "<tool_call>\n<function=a>\n</function>\n<function=b>\n<parameter=k>\n1\n</parameter>\n</function>\n</tool_call>", 5);
    assert_eq!(
        s.calls.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(),
        ["a", "b"]
    );
    assert_eq!(s.calls[1].arguments, "{\"k\":1}");
    assert!(s.consistent());
    // parallel_tool_calls false: the first call ends the generation
    let mut p = params(false);
    p.set_max_calls(1);
    let s = stream_parse(&mut p, "<tool_call>\n<function=a>\n</function>\n</tool_call>\n<tool_call>\n<function=b>\n</function>\n</tool_call>", 5);
    assert_eq!(s.calls.len(), 1);
    assert_eq!(
        (s.calls[0].name.as_str(), s.calls[0].arguments.as_str()),
        ("a", "{}")
    );
    assert!(p.stopped() && p.matched_stop().is_empty());
    // without tools in the request a tool block is plain content
    let mut p = OutputParser::new(false, true, None, Vec::new(), OutputFormat::default());
    let s = stream_parse(
        &mut p,
        "<tool_call>\n<function=a>\n</function>\n</tool_call>",
        5,
    );
    assert!(s.calls.is_empty() && s.c.starts_with("<tool_call>"));
}

#[test]
fn json_object_calls_are_read_at_their_closing_tag() {
    let text = "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\", \"days\": 2}}\n</tool_call>\n\
                <tool_call>\n{\"name\": \"write_file\", \"arguments\": \"{\\\"path\\\": \\\"a\\\"}\"}\n</tool_call>";
    for step in 1..=text.len() {
        let mut p = params(false);
        let s = stream_parse(&mut p, text, step);
        assert_eq!(s.c, "Let me check.", "step {step}");
        assert_eq!(s.calls.len(), 2, "step {step}");
        assert!(s.consistent(), "step {step}");
        assert_eq!(s.calls[0].arguments, "{\"city\":\"Oslo\",\"days\":2}");
        assert_eq!(s.calls[1].arguments, "{\"path\":\"a\"}");
    }
    // not an object with a name: content
    let mut p = params(false);
    let s = stream_parse(&mut p, "<tool_call>\n{\"nope\": 1}\n</tool_call> after", 4);
    assert!(s.calls.is_empty());
    assert_eq!(s.c, "<tool_call>\n{\"nope\": 1}\n</tool_call> after");
    // cut before the closing tag but complete: kept
    let mut p = params(false);
    let s = stream_parse(
        &mut p,
        "<tool_call>\n{\"name\": \"a\", \"arguments\": {}}",
        6,
    );
    assert_eq!(s.calls.len(), 1);
}

#[test]
fn gemma4_files_without_a_response_template_have_the_same_form() {
    let template = "{{- '<|tool_call>call:' + function['name'] + '{' -}}{{- '}<tool_call|>' -}}";
    for config in [None, Some(parse_json(r#"{"response_schema": {"type": "object"}}"#).unwrap())] {
        assert_eq!(OutputFormat::detect(config.as_ref(), template), (gemma(), None));
    }
    assert_eq!(OutputFormat::detect(None, "a <|tool_call> of another kind").0, OutputFormat::default());
}

#[test]
fn call_form_is_transcribed_to_json_at_every_split_point() {
    let f = gemma();
    assert_eq!(f.style, CallStyle::Call);
    assert_eq!(
        (f.tool_open.as_str(), f.tool_close.as_str()),
        ("<|tool_call>call:", "<tool_call|>")
    );
    assert_eq!(
        (f.think_open.as_str(), f.think_close.as_str()),
        ("<|channel>thought\n", "<channel|>")
    );
    let text = "<|channel>thought\nNeed the weather.\n<channel|>Sure.\n<|tool_call>call:get_weather{city:<|\"|>New \"York\", NY<|\"|>,days:<|\"|>3<|\"|>,ok:true,\
                opts:{u:<|\"|>c<|\"|>,n:[1,2.5,null,[<|\"|>x<|\"|>]],e:{}},extra:7,}<tool_call|>\
                <|tool_call>call:write_file{path:7,content:<|\"|>a\n{b}<|\"|>}<tool_call|>";
    for step in 1..=text.chars().count() {
        let mut p = OutputParser::new(false, true, Some(tools()), Vec::new(), f.clone());
        let s = stream_parse(&mut p, text, step);
        assert_eq!(
            (s.r.as_str(), s.c.as_str()),
            ("Need the weather.", "Sure."),
            "step {step}"
        );
        assert_eq!(s.calls.len(), 2, "step {step}");
        assert!(s.consistent(), "step {step}: {:?}", s.calls);
        // a string for an integer parameter is cast; a bare number for a string one is a string
        assert_eq!(
            s.calls[0].arguments,
            r#"{"city":"New \"York\", NY","days":3,"ok":true,"opts":{"u":"c","n":[1,2.5,null,["x"]],"e":{}},"extra":7}"#,
            "step {step}"
        );
        assert_eq!(
            s.calls[1].arguments, "{\"path\":\"7\",\"content\":\"a\\n{b}\"}",
            "step {step}"
        );
    }
    // cut inside a string: closed and kept; no name: content
    let mut p = OutputParser::new(false, true, Some(tools()), Vec::new(), f.clone());
    let s = stream_parse(&mut p, "<|tool_call>call:write_file{path:<|\"|>/tm", 3);
    assert_eq!(s.calls[0].arguments, "{\"path\":\"/tm\"}");
    assert!(s.consistent());
    let mut p = OutputParser::new(false, true, Some(tools()), Vec::new(), f.clone());
    let s = stream_parse(&mut p, "x <|tool_call>call: nothing", 3);
    assert!(s.calls.is_empty());
    assert_eq!(s.c, "x <|tool_call>call: nothing");
    let mut p = OutputParser::new(false, true, Some(tools()), Vec::new(), f);
    let s = stream_parse(&mut p, "<|tool_call>call:noargs{}<tool_call|>", 2);
    assert_eq!(s.calls[0].arguments, "{}");
}

#[test]
fn formats_are_detected_and_forced_prefixes_parse() {
    let d = OutputFormat::default();
    assert_eq!(
        OutputFormat::detect(None, "... <function=example> ..."),
        (d.clone(), None)
    );
    let json = OutputFormat::detect(
        None,
        "{\"name\": <function-name>, \"arguments\": <args-json-object>}",
    )
    .0;
    assert_eq!(json.style, CallStyle::Json);
    let bad = parse_json(r#"{"response_template": {"fields": {"tool_calls": {"open_pattern": "a.*", "close": "b", "content": "json"}}}}"#).unwrap();
    let (fallback, why) = OutputFormat::detect(Some(&bad), "");
    assert_eq!(fallback, d);
    assert!(why.is_some_and(|w| w.contains("tool_calls")));

    assert_eq!(d.forced_prefix(""), "<tool_call>\n");
    assert_eq!(
        d.forced_prefix("get_weather"),
        "<tool_call>\n<function=get_weather>\n"
    );
    assert_eq!(
        json.forced_prefix("f"),
        "<tool_call>\n{\"name\": \"f\", \"arguments\": "
    );
    assert_eq!(gemma().forced_prefix("f"), "<|tool_call>call:f{");
    assert_eq!(gemma().forced_prefix(""), "<|tool_call>call:");
    assert!(gemma().is_marker_piece("<|\"|>") && gemma().is_marker_piece("<|channel>"));
    assert!(!gemma().is_marker_piece("<turn|>") && !d.is_marker_piece(""));

    // the forced opening is fed first; the model's text completes the call
    for (f, name, rest, want) in [
        (
            d.clone(),
            "get_weather",
            "<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>",
            "{\"city\":\"Oslo\"}",
        ),
        (
            d.clone(),
            "",
            "<function=get_weather>\n</function>\n</tool_call>",
            "{}",
        ),
        (
            json.clone(),
            "get_weather",
            "{\"city\": \"Oslo\"}}\n</tool_call>",
            "{\"city\":\"Oslo\"}",
        ),
        (
            json.clone(),
            "",
            "get_weather\", \"arguments\": {}}\n</tool_call>",
            "{}",
        ),
        (
            gemma(),
            "get_weather",
            "city:<|\"|>Oslo<|\"|>}<tool_call|>",
            "{\"city\":\"Oslo\"}",
        ),
        (gemma(), "", "get_weather{}<tool_call|>", "{}"),
    ] {
        let mut p = OutputParser::new(false, true, Some(tools()), Vec::new(), f.clone());
        let mut s = Streamed {
            order_ok: true,
            ..Streamed::default()
        };
        s.add(p.feed(&f.forced_prefix(name)));
        s.add(p.feed(rest));
        s.add(p.finish());
        assert_eq!(s.calls.len(), 1, "{:?} {name}", f.style);
        assert_eq!(
            (s.calls[0].name.as_str(), s.calls[0].arguments.as_str()),
            ("get_weather", want)
        );
        assert!(s.consistent() && s.c.is_empty());
    }
}

fn blocks() -> OutputFormat {
    OutputFormat::detect(
        None,
        "{{ '<|message_user|><|content_text|>' ~ m ~ '<|end_message|><|message_model|>' }}",
    )
    .0
}

fn block_parser(tools_on: bool, split: bool) -> OutputParser {
    OutputParser::new(false, split, tools_on.then(tools), Vec::new(), blocks())
}

const H: &str = "<|message_model|>";
const E: &str = "<|end_message|>";

#[test]
fn message_blocks_split_at_every_piece_size() {
    let reply = format!(
        "{H}<|content_thinking|>Let me think <about> it.{E}{H}<|content_text|>Hello <|world!{E}\
         {H}get_weather<|content_invoke_tool_json|>{{\"name\":\"get_weather\",\"args\":{{\"city\":\"Oslo\",\"days\":2}}}}{E}\
         {H}<|content_invoke_tool_json|>{{\"name\":\"write_file\",\"args\":{{\"path\":\"a\",\"content\":\"x<|y\"}}}}{E}\
         <|content_model_end_sampling|>trailing text is not read"
    );
    for step in 1..reply.chars().count() {
        let mut p = block_parser(true, true);
        let s = stream_parse(&mut p, &reply, step);
        assert_eq!(s.r, "Let me think <about> it.", "step {step}");
        assert_eq!(s.c, "Hello <|world!", "step {step}");
        assert!(s.consistent(), "step {step}");
        assert_eq!(s.calls.len(), 2, "step {step}");
        assert_eq!(s.calls[0].name, "get_weather");
        assert_eq!(args_of(&s.calls[0]).get("days").unwrap().as_i64(), Some(2));
        assert_eq!(s.calls[1].name, "write_file");
        assert_eq!(
            args_of(&s.calls[1]).get("content").unwrap().as_str(),
            Some("x<|y")
        );
        assert_eq!((p.content(), p.reasoning()), (s.c.as_str(), s.r.as_str()));
    }
}

#[test]
fn message_blocks_without_split_tools_or_ends() {
    let reply = format!(
        "{H}<|content_thinking|>hmm{E}{H}x<|content_invoke_tool_json|>{{\"name\":\"x\",\"args\":{{}}}}{E}"
    );
    // reasoning stays in the content; without tools a call block is text
    let s = stream_parse(&mut block_parser(false, false), &reply, 3);
    assert_eq!(
        (s.r.as_str(), s.c.as_str()),
        ("", "hmm{\"name\":\"x\",\"args\":{}}")
    );
    assert!(s.calls.is_empty());
    // a call cut off by the end of generation: kept when whole, dropped (never shown) when not
    let whole = format!("{H}<|content_invoke_tool_json|>{{\"name\":\"get_weather\",\"args\":{{\"city\":\"Oslo\"}}}}");
    let s = stream_parse(&mut block_parser(true, true), &whole, 2);
    assert_eq!(s.calls.len(), 1);
    assert!(s.consistent());
    let cut = format!("{H}<|content_text|>Sure.{E}{H}get_weather<|content_invoke_tool_json|>{{\"name\":\"get_weather\",\"args\":{{\"ci");
    for step in 1..cut.len() {
        let s = stream_parse(&mut block_parser(true, true), &cut, step);
        assert_eq!((s.c.as_str(), s.calls.len()), ("Sure.", 0), "step {step}");
    }
    // a closed block that is no call is given back as content
    let bad = format!("{H}<|content_invoke_tool_json|>not json{E}{H}<|content_text|>!{E}");
    let s = stream_parse(&mut block_parser(true, true), &bad, 4);
    assert_eq!((s.c.as_str(), s.calls.len()), ("not json!", 0));
    // the name before the call marker stands in for a JSON without one
    let named =
        format!("{H}get_weather<|content_invoke_tool_json|>{{\"args\":{{\"days\":1}}}}{E}");
    let s = stream_parse(&mut block_parser(true, true), &named, 5);
    assert_eq!(s.calls[0].name, "get_weather");
    // another role's header ends the reply
    let over = format!("{H}<|content_text|>Done.{E}<|message_user|><|content_text|>more{E}");
    let s = stream_parse(&mut block_parser(true, true), &over, 1);
    assert_eq!(s.c, "Done.");
    // one call only: the reply ends after it
    let mut p = block_parser(true, true);
    p.set_max_calls(1);
    let two = format!(
        "{H}<|content_invoke_tool_json|>{{\"name\":\"a\",\"args\":{{}}}}{E}{H}<|content_invoke_tool_json|>{{\"name\":\"b\",\"args\":{{}}}}{E}"
    );
    let s = stream_parse(&mut p, &two, 7);
    assert!(p.stopped() && s.calls.len() == 1 && s.calls[0].name == "a");
    // a prompt that ends inside a reasoning block starts there
    let mut p = OutputParser::new(true, true, None, Vec::new(), blocks());
    let s = stream_parse(
        &mut p,
        &format!("still thinking{E}{H}<|content_text|>ok{E}"),
        2,
    );
    assert_eq!((s.r.as_str(), s.c.as_str()), ("still thinking", "ok"));
}

#[test]
fn message_block_form_is_detected_and_forces_named_calls() {
    let f = blocks();
    assert_eq!(f.style, CallStyle::Blocks);
    assert_eq!(
        (f.think_open.as_str(), f.think_close.as_str()),
        ("<|content_thinking|>", E)
    );
    assert!(f.is_marker_piece(E) && f.is_marker_piece("<|content_model_end_sampling|>"));
    assert!(!f.is_marker_piece("<|endoftext|>") && !f.is_marker_piece(""));
    assert!(f.stop_markers().contains(&"<|message_user|>"));
    assert!(OutputFormat::default().stop_markers().is_empty());
    // a call to any tool cannot be opened (its name comes first); a named one can
    assert!(
        !f.can_force("") && f.can_force("get_weather") && OutputFormat::default().can_force("")
    );
    let prefix = f.forced_prefix("get_weather");
    assert_eq!(
        prefix,
        format!(
            "{H}get_weather<|content_invoke_tool_json|>{{\"name\":\"get_weather\",\"args\":"
        )
    );
    let mut p = block_parser(true, true);
    let opened = p.feed(&prefix);
    let rest = format!("{{\"city\":\"Oslo\"}}}}{E}<|content_model_end_sampling|>");
    let t = stream_parse(&mut p, &rest, 3);
    assert_eq!(t.calls.len(), 1);
    assert_eq!(args_of(&t.calls[0]).dump(), "{\"city\":\"Oslo\"}");
    assert!(t.c.is_empty() && opened.is_empty());
}

#[test]
fn mistral_v15_streams_reasoning_and_parallel_tool_calls() {
    let fmt = OutputFormat::mistral_v15();
    assert_eq!(fmt.style, CallStyle::MistralArgs);
    assert!(fmt.is_marker_piece("[THINK]") && fmt.is_marker_piece("[/THINK]"));
    assert!(fmt.is_marker_piece("[TOOL_CALLS]") && fmt.is_marker_piece("[ARGS]"));
    assert!(!fmt.is_marker_piece("</s>"));

    let tools = parse_json(
        r#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}]"#,
    )
    .unwrap();
    let text = concat!(
        "[THINK]Check both cities.[/THINK]",
        "Looking it up...",
        r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "note": "a \"}\""}"#,
        r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Rome"}"#
    );
    for step in [1, 2, 3, 7, 19, text.len()] {
        let mut p = OutputParser::new(false, true, Some(tools.clone()), Vec::new(), fmt.clone());
        let s = stream_parse(&mut p, text, step);
        assert_eq!(s.r, "Check both cities.", "step {step}");
        assert_eq!(s.c, "Looking it up...", "step {step}");
        assert_eq!(s.calls.len(), 2, "step {step}");
        assert_eq!(s.calls[0].name, "get_weather");
        assert_eq!(
            args_of(&s.calls[0]).dump(),
            r#"{"city":"Paris","note":"a \"}\""}"#
        );
        assert_eq!(s.calls[1].name, "get_weather");
        assert_eq!(args_of(&s.calls[1]).dump(), r#"{"city":"Rome"}"#);
        assert!(s.consistent(), "step {step}");
    }

    // max_calls=1 stops after the first call.
    let mut p = OutputParser::new(false, true, Some(tools.clone()), Vec::new(), fmt.clone());
    p.set_max_calls(1);
    let s = stream_parse(&mut p, text, 5);
    assert!(p.stopped() && s.calls.len() == 1);

    // Forced named call prefix streams cleanly.
    assert_eq!(fmt.forced_prefix(""), "[TOOL_CALLS]");
    assert_eq!(fmt.forced_prefix("get_weather"), "[TOOL_CALLS]get_weather[ARGS]");
    let mut p = OutputParser::new(false, true, Some(tools.clone()), Vec::new(), fmt.clone());
    let d0 = p.feed(&fmt.forced_prefix("get_weather"));
    assert_eq!(d0.tool_deltas.len(), 1);
    assert!(d0.tool_deltas[0].header && d0.tool_deltas[0].name == "get_weather");
    let s = stream_parse(&mut p, r#"{"city": "Berlin"}"#, 4);
    assert_eq!(s.calls.len(), 1);
    assert_eq!(args_of(&s.calls[0]).dump(), r#"{"city":"Berlin"}"#);

    // Truncated call at EOF is repaired and kept.
    let mut p = OutputParser::new(false, true, Some(tools), Vec::new(), fmt);
    let s = stream_parse(&mut p, r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Par"#, 5);
    assert!(p.repaired() && s.calls.len() == 1);
    assert_eq!(args_of(&s.calls[0]).dump(), r#"{"city":"Par"}"#);
}
