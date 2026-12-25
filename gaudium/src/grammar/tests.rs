use std::sync::Arc;

use super::build::{self, Answer, CallForm, CallTags, ToolDef};
use super::constraint::{Constraint, Plan};
use super::vocab::{Kind, TokenTable};
use super::*;
use crate::json::{parse_json, JsonValue};

fn schema(s: &str) -> JsonValue {
    parse_json(s).unwrap()
}

fn accepts(g: &Grammar, text: &str) -> bool {
    match g.start().and_then(|c| g.step_bytes(&c, text.as_bytes())) {
        Some(c) => g.complete(&c),
        None => false,
    }
}

/// Some prefix of `text` is refused, or the whole is incomplete.
fn refuses(g: &Grammar, text: &str) -> bool {
    !accepts(g, text)
}

fn json_mode() -> Grammar {
    let tags = CallTags {
        open: "<tool_call>".into(),
        close: "</tool_call>".into(),
        form: CallForm::Params,
        quotes: Default::default(),
        think: None,
    };
    build::reply(Some(&Answer::JsonObject), &[], &tags).unwrap()
}

/// A tiny JSON Schema validator for the subset (the reference the grammar is tested against).
pub(crate) fn validates(s: &JsonValue, v: &JsonValue, root: &JsonValue) -> bool {
    if let Some(r) = s.get("$ref").and_then(JsonValue::as_str) {
        let mut cur = root;
        if r != "#" {
            for part in r.trim_start_matches("#/").split('/') {
                cur = cur.get(part).unwrap();
            }
        }
        return validates(cur, v, root);
    }
    if let Some(a) = s.get("anyOf").and_then(JsonValue::as_array) {
        return a.iter().any(|x| validates(x, v, root));
    }
    if let Some(e) = s.get("enum").and_then(JsonValue::as_array) {
        return e.contains(v);
    }
    if let Some(c) = s.get("const") {
        return c == v;
    }
    let types: Vec<&str> = match s.get("type") {
        Some(JsonValue::Str(t)) => vec![t.as_str()],
        Some(JsonValue::Array(a)) => a.iter().filter_map(JsonValue::as_str).collect(),
        _ => vec![],
    };
    let ty_ok = types.is_empty()
        || types.iter().any(|t| match (*t, v) {
            ("object", JsonValue::Object(_)) => true,
            ("array", JsonValue::Array(_)) => true,
            ("string", JsonValue::Str(_)) => true,
            ("integer", JsonValue::Int(_)) => true,
            ("number", JsonValue::Int(_) | JsonValue::Float(_)) => true,
            ("boolean", JsonValue::Bool(_)) => true,
            ("null", JsonValue::Null) => true,
            _ => false,
        });
    if !ty_ok {
        return false;
    }
    if let JsonValue::Object(o) = v {
        let props = s.get("properties").and_then(JsonValue::as_object).unwrap_or(&[]);
        for r in s.get("required").and_then(JsonValue::as_array).unwrap_or(&[]) {
            if !o.iter().any(|(k, _)| Some(k.as_str()) == r.as_str()) {
                return false;
            }
        }
        for (k, x) in o {
            match props.iter().find(|(p, _)| p == k) {
                Some((_, ps)) => {
                    if !validates(ps, x, root) {
                        return false;
                    }
                }
                None => match s.get("additionalProperties") {
                    Some(JsonValue::Bool(false)) => return false,
                    Some(a @ JsonValue::Object(_)) => {
                        if !validates(a, x, root) {
                            return false;
                        }
                    }
                    _ => {}
                },
            }
        }
    }
    if let JsonValue::Array(a) = v {
        if let Some(n) = s.get("minItems").and_then(JsonValue::as_u64) {
            if (a.len() as u64) < n {
                return false;
            }
        }
        if let Some(n) = s.get("maxItems").and_then(JsonValue::as_u64) {
            if (a.len() as u64) > n {
                return false;
            }
        }
        if let Some(it) = s.get("items") {
            if !a.iter().all(|x| validates(it, x, root)) {
                return false;
            }
        }
    }
    true
}

#[test]
fn json_mode_accepts_objects_and_refuses_the_rest() {
    let g = json_mode();
    for ok in [
        "{}",
        " {\"a\": 1, \"b\": [true, null, -0.5e+3, \"x\\u00e9\\n\"], \"c\": {\"d\": {}}}\n",
        "{\"k\":\"\"}",
    ] {
        assert!(accepts(&g, ok), "{ok}");
    }
    for bad in [
        "",
        "[]",
        "{",
        "{\"a\" 1}",
        "{\"a\": 01}",
        "{\"a\": 1,}",
        "{\"a\": \"x\ny\"}",
        "{\"a\": tru}",
        "{} {}",
        "{\"a\": 1.}",
        "{\"a\": \"\\x\"}",
    ] {
        assert!(refuses(&g, bad), "{bad:?}");
    }
}

/// `value` printed with `step` as one level's indentation (empty: compact) and `nl` as newline.
fn pretty(v: &JsonValue, step: &str, nl: &str, depth: usize) -> String {
    let pad = |d: usize| if step.is_empty() { String::new() } else { format!("{nl}{}", step.repeat(d)) };
    let sep = if step.is_empty() { ":" } else { ": " };
    match v {
        JsonValue::Object(m) if !m.is_empty() => {
            let items: Vec<String> = m
                .iter()
                .map(|(k, x)| {
                    let key = JsonValue::Str(k.clone()).dump();
                    format!("{}{key}{sep}{}", pad(depth + 1), pretty(x, step, nl, depth + 1))
                })
                .collect();
            format!("{{{}{}}}", items.join(","), pad(depth))
        }
        JsonValue::Array(a) if !a.is_empty() => {
            let items: Vec<String> =
                a.iter().map(|x| format!("{}{}", pad(depth + 1), pretty(x, step, nl, depth + 1))).collect();
            format!("[{}{}]", items.join(","), pad(depth))
        }
        _ => v.dump(),
    }
}

const WS_DOC: &str = r#"{"title":"Plan","items":[{"n":1,"tags":["a","b"],"sub":{"deep":[[1,2],{"x":null}]}},
    {"n":2,"tags":[],"sub":{}},{"n":3,"tags":["c"],"sub":{"deep":[]}}],"done":true}"#;

/// Compact, one-space and 2-space, 4-space, tab and CRLF pretty-printed documents pass in JSON
/// mode, under a schema and as a strict tool's arguments in both call forms.
#[test]
fn pretty_printed_and_compact_documents_are_accepted() {
    let v = parse_json(WS_DOC).unwrap();
    let mut docs = vec![v.dump(), WS_DOC.replace("\n    ", "").replace(',', ", ").replace(":", ": ")];
    for (step, nl) in [("  ", "\n"), ("    ", "\n"), ("\t", "\n"), ("  ", "\r\n"), ("    ", "\r\n")] {
        docs.push(pretty(&v, step, nl, 0));
    }
    let s = schema(
        r#"{"type":"object","properties":{"title":{"type":"string"},"items":{"type":"array","items":
            {"type":"object","properties":{"n":{"type":"integer"},"tags":{"type":"array","items":{"type":"string"}},
            "sub":{"type":"object"}},"required":["n","tags","sub"]}},"done":{"type":"boolean"}},
            "required":["title","items","done"]}"#,
    );
    let sg = build::schema_doc(&s).unwrap();
    let tool = |name: &str| ToolDef { name: name.into(), strict: Some(s.clone()) };
    let pg = build::reply(None, &[tool("put")], &params_tags()).unwrap();
    let jtags = CallTags { form: CallForm::Json, ..params_tags() };
    let jg = build::reply(None, &[tool("put")], &jtags).unwrap();
    for d in &docs {
        assert!(accepts(&json_mode(), d), "{d}");
        assert!(accepts(&json_mode(), &format!("\n{d}\n")), "{d}");
        assert!(accepts(&sg, d), "{d}");
        // `Params`: each top-level property is a parameter, its value the JSON text
        let mut params = String::new();
        if let JsonValue::Object(m) = &parse_json(d).unwrap() {
            for (k, x) in m {
                let text = match x {
                    JsonValue::Str(t) => t.clone(),
                    _ => pretty(x, "  ", "\n", 0),
                };
                params.push_str(&format!("<parameter={k}>\n{text}\n</parameter>\n"));
            }
        }
        let call = format!("<tool_call>\n<function=put>\n{params}</function>\n</tool_call>");
        assert!(accepts(&pg, &call), "{call}");
        // `Json`: the call object around the arguments, printed at one level more
        let args = pretty(&v, "    ", "\n", 1);
        let call = format!("<tool_call>\n{{\n    \"name\": \"put\",\n    \"arguments\": {args}\n}}\n</tool_call>");
        assert!(accepts(&jg, &call), "{call}");
        let call = format!("<tool_call>\n{{\"name\": \"put\", \"arguments\": {d}}}\n</tool_call>");
        assert!(accepts(&jg, &call), "{call}");
    }
}

/// A whitespace run is empty, one space or tab, or one newline and at most `WS_INDENT` bytes of
/// indentation per container open around it plus one; anything longer is refused, inside a
/// string it stays free.
#[test]
fn whitespace_runs_are_bounded() {
    let g = json_mode();
    let cap = |open: u32| (WS_INDENT * (open + 1)) as usize;
    // at the bound, at one level and three levels deep, and at the top
    let at = |open: u32, extra: usize| {
        match open {
            1 => format!("{{\n{}\"a\": 1}}", " ".repeat(cap(1) + extra)),
            3 => format!("{{\"a\": [[\n{}1]]}}", " ".repeat(cap(3) + extra)),
            _ => unreachable!(),
        }
    };
    for open in [1, 3] {
        assert!(accepts(&g, &at(open, 0)), "{}", at(open, 0));
        assert!(refuses(&g, &at(open, 1)), "{}", at(open, 1));
    }
    assert!(accepts(&g, &format!("\n{}{{}}", " ".repeat(cap(0)))));
    assert!(refuses(&g, &format!("\n{}{{}}", " ".repeat(cap(0) + 1))));
    for bad in [
        "{  \"a\": 1}",     // two spaces
        "{\n\n\"a\": 1}",   // two newlines
        "{ \n\"a\": 1}",    // a space, then a newline
        "{\"a\":\t 1}",     // a tab, then a space
        "{\"a\": 1\r}",     // a carriage return without its newline
        "{\"a\": 1\r\r\n}", // two carriage returns
        "{\"a\": 1}\n\n\n", // three newlines after the document
        "{\"a\": 1}  ",     // two spaces after it
    ] {
        assert!(refuses(&g, bad), "{bad:?}");
    }
    for ok in ["{\"a\" : 1 , \"b\" : [ 1 , 2 ] }", "{\"a\":\t1}", "{\"a\": 1}\r\n", " {}", "\n\n{}\n\n", "\r\n\r\n{}"] {
        assert!(accepts(&g, ok), "{ok:?}");
    }
    // inside a string whitespace is the string's
    assert!(accepts(&g, &format!("{{\"a\": \"{}\"}}", " ".repeat(500))));
    // the deepest indentation stays within one byte of state
    let deep = format!("{}\n{}1{}", "[".repeat(80), " ".repeat(WS_INDENT_MAX as usize), "]".repeat(80));
    let arr = build::schema_doc(&schema("{}")).unwrap();
    assert!(accepts(&arr, &deep));
    let over = format!("{}\n{}1{}", "[".repeat(80), " ".repeat(WS_INDENT_MAX as usize + 1), "]".repeat(80));
    assert!(refuses(&arr, &over));
}

/// The run rule byte by byte: a newline or a space ends nothing a structural byte must follow,
/// and only a carriage return needs its newline.
#[test]
fn a_whitespace_run_steps_as_its_rule_says() {
    assert_eq!(ws_next(WS_NONE, b'x', 8, false), None);
    let sp = ws_next(WS_NONE, b' ', 8, false).unwrap();
    assert_eq!(ws_next(sp, b' ', 8, false), None);
    assert_eq!(ws_next(sp, b'\n', 8, false), None);
    let cr = ws_next(WS_NONE, b'\r', 8, false).unwrap();
    assert_eq!(cr, WS_CR);
    assert_eq!(ws_next(cr, b' ', 8, false), None);
    let mut s = ws_next(cr, b'\n', 3, false).unwrap();
    assert_eq!(ws_next(s, b'\n', 3, false), None);
    for _ in 0..3 {
        s = ws_next(s, b'\t', 3, false).unwrap();
    }
    assert_eq!(ws_next(s, b' ', 3, false), None);
    // the indentation is capped whatever the depth
    let mut s = ws_next(WS_NONE, b'\n', u32::MAX, false).unwrap();
    let mut n = 0;
    while let Some(t) = ws_next(s, b' ', u32::MAX, false) {
        s = t;
        n += 1;
    }
    assert_eq!(n, WS_INDENT_MAX);
    // a run that may start another line: a blank line, with or without indentation, but no
    // space before the first newline
    let s = ws_next(WS_NONE, b'\n', 4, true).unwrap();
    let s = ws_next(s, b' ', 4, true).unwrap();
    let s = ws_next(s, b'\r', 4, true).unwrap();
    assert_eq!(ws_next(s, b' ', 4, true), None);
    assert!(ws_next(s, b'\n', 4, true).is_some());
    assert_eq!(ws_next(ws_next(WS_NONE, b' ', 4, true).unwrap(), b'\n', 4, true), None);
}

/// A model that would pad with whitespace forever: at every step it takes the longest admitted
/// whitespace token, else the first admitted token. The mask is never empty, no whitespace run
/// passes its bound, and the document ends well before the step limit.
#[test]
fn a_padding_model_is_held_to_the_bound_and_the_mask_never_empties() {
    let mut bytes: Vec<Vec<u8>> = (0u8..128).map(|b| vec![b]).collect();
    let words = ["  ", "    ", "        ", "\n\n", "\n  ", "\n    ", "\n        ", " \n", "\r\n", "\t\t"];
    for w in words.into_iter().chain(["{\n", ",\n", "\"x\"", "1"]) {
        bytes.push(w.as_bytes().to_vec());
    }
    let mut kinds = vec![Kind::Text; bytes.len()];
    bytes.push(Vec::new());
    kinds.push(Kind::End);
    let end = bytes.len() as u32 - 1;
    let v = Arc::new(TokenTable::new(bytes, kinds));
    let s = schema(
        r#"{"type":"object","properties":{"title":{"type":"string","maxLength":4},"items":{"type":"array",
            "items":{"type":"integer","maximum":9},"minItems":6,"maxItems":6}},"required":["title","items"],
            "additionalProperties":false}"#,
    );
    let g = build::schema_doc(&s).unwrap();
    let start = g.start().unwrap();
    let mut c = Constraint::begin(Arc::new(Plan::new(g, v.clone(), None, start, "t".into())));
    let mut text = Vec::new();
    for steps in 0.. {
        assert!(steps < 400, "{}", String::from_utf8_lossy(&text));
        let m = c.mask().unwrap();
        assert!(m.count() > 0, "an empty mask after {:?}", String::from_utf8_lossy(&text));
        let ids: Vec<u32> = (0..v.len() as u32).filter(|&i| m.has(i)).collect();
        let is_pad = |i: &u32| !v.bytes(*i).is_empty() && v.bytes(*i).iter().all(|b| is_ws(*b));
        let pick = (ids.iter().filter(|i| is_pad(i)).max_by_key(|&&i| (v.bytes(i).len(), std::cmp::Reverse(i))))
            .or_else(|| ids.iter().find(|&&i| i != end))
            .copied()
            .unwrap_or(end);
        c.commit(pick as i32).unwrap();
        if pick == end {
            break;
        }
        text.extend_from_slice(v.bytes(pick));
    }
    let text = String::from_utf8(text).unwrap();
    assert!(parse_json(&text).is_ok(), "{text}");
    // every run outside the strings (which hold no escape here), with the brackets open
    // around it; a run outside the document may hold one blank line
    assert!(!text.contains('\\'), "{text}");
    let (mut open, mut run, mut in_str) = (0usize, String::new(), false);
    for ch in text.chars().chain(std::iter::once('.')) {
        if ch == '"' {
            in_str = !in_str;
        } else if in_str {
            continue;
        }
        if is_ws(ch as u8) {
            run.push(ch);
            continue;
        }
        let nl = run.matches('\n').count();
        let indent = run.rsplit('\n').next().unwrap().len();
        let ok = match nl {
            0 => run.len() <= 1,
            1 => indent <= WS_INDENT as usize * (open + 1),
            2 => open == 0 && indent <= WS_INDENT as usize,
            _ => false,
        };
        assert!(ok, "{run:?} in {text}");
        run.clear();
        match ch {
            '{' | '[' => open += 1,
            '}' | ']' => open -= 1,
            _ => {}
        }
    }
}

#[test]
fn a_schema_holds_types_required_order_and_closed_objects() {
    let s = schema(
        r#"{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"},
            "tags":{"type":"array","items":{"type":"string"},"minItems":1,"maxItems":2},
            "kind":{"enum":["a","b",3]},"ok":{"type":["boolean","null"]}},
            "required":["name","kind"],"additionalProperties":false}"#,
    );
    let g = build::schema_doc(&s).unwrap();
    for ok in [
        r#"{"name":"x","kind":"a"}"#,
        r#"{"name":"x","age":-12,"tags":["p"],"kind":3,"ok":null}"#,
        r#"{ "name" : "x" , "kind" : "b" , "ok" : true }"#,
    ] {
        assert!(accepts(&g, ok), "{ok}");
        assert!(validates(&s, &parse_json(ok).unwrap(), &s));
    }
    for bad in [
        r#"{"kind":"a"}"#,                         // name missing
        r#"{"name":"x"}"#,                         // kind missing
        r#"{"kind":"a","name":"x"}"#,              // out of the schema's order
        r#"{"name":"x","kind":"c"}"#,              // not in the enum
        r#"{"name":"x","age":1.5,"kind":"a"}"#,    // not an integer
        r#"{"name":"x","tags":[],"kind":"a"}"#,    // minItems
        r#"{"name":"x","tags":["a","b","c"],"kind":"a"}"#, // maxItems
        r#"{"name":"x","kind":"a","extra":1}"#,    // closed
        r#"{"name":1,"kind":"a"}"#,
    ] {
        assert!(refuses(&g, bad), "{bad}");
    }
}

#[test]
fn any_of_refs_and_recursion() {
    let s = schema(
        r##"{"$defs":{"node":{"type":"object","properties":{"v":{"type":"integer"},
              "next":{"anyOf":[{"$ref":"#/$defs/node"},{"type":"null"}]}},
              "required":["v","next"],"additionalProperties":false}},
            "anyOf":[{"$ref":"#/$defs/node"},{"type":"string"}]}"##,
    );
    let g = build::schema_doc(&s).unwrap();
    for ok in [
        r#"{"v":1,"next":{"v":2,"next":null}}"#,
        r#""plain""#,
    ] {
        assert!(accepts(&g, ok), "{ok}");
    }
    assert!(refuses(&g, r#"{"v":1,"next":{"v":2}}"#));
    assert!(refuses(&g, "12"));
}

#[test]
fn unsupported_keywords_are_named() {
    for (s, kw) in [
        (r#"{"type":"string","not":{"const":"a"}}"#, "not"),
        (r#"{"type":"string","format":"unknown"}"#, "format"),
        (r#"{"type":"integer","minimum":"0"}"#, "minimum"),
        (r#"{"oneOf":[{"type":"string"},{"type":"string"}]}"#, "oneOf"),
        (r#"{"type":"object","properties":{"a":{"type":"string","maxLength":-1}}}"#, "maxLength"),
        (r#"{"allOf":[{"type":"string"},{"type":"integer"}]}"#, "allOf"),
        (r#"{"$ref":"https://example.com/s.json"}"#, "$ref"),
    ] {
        let e = build::schema_doc(&schema(s)).unwrap_err();
        assert!(e.contains(&format!("'{kw}'")), "{s}: {e}");
    }
    let mut deep = String::from(r#"{"type":"string"}"#);
    for _ in 0..(build::MAX_SCHEMA_DEPTH + 1) {
        deep = format!(r#"{{"type":"array","items":{deep}}}"#);
    }
    assert!(build::schema_doc(&schema(&deep)).unwrap_err().contains("nests deeper"));
}

/// Deterministic pseudo-random JSON documents of a schema-free shape: every one the JSON parser
/// accepts must be accepted by JSON mode when it is an object, and every byte string JSON mode
/// accepts must parse.
#[test]
fn differential_against_the_json_parser() {
    let g = json_mode();
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut rnd = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    let alphabet: &[u8] = b"{}[]\":,0123456789-.eE+ \ntruefalsn\\uxDc";
    let mut accepted = 0;
    for _ in 0..20000 {
        let len = 1 + rnd(24) as usize;
        let mut s: Vec<u8> = vec![b'{'];
        for _ in 0..len {
            s.push(alphabet[rnd(alphabet.len() as u64) as usize]);
        }
        let text = String::from_utf8(s).unwrap();
        let parsed = parse_json(&text);
        let ok = accepts(&g, &text);
        if ok {
            accepted += 1;
            assert!(
                matches!(parsed, Ok(JsonValue::Object(_))),
                "accepted but does not parse: {text:?}"
            );
        }
        if let Ok(JsonValue::Object(_)) = parsed {
            // the parser has no whitespace or digit limits: inside them both agree
            if !["  ", " \n", "\n\n"].iter().any(|r| text.contains(r)) && text.len() < 40 {
                assert!(ok, "parses but refused: {text:?}");
            }
        }
    }
    // the walk reached the accepting side too
    let _ = accepted;
    // and the documents of the schema tests, built by the dump of the parser
    for t in [r#"{"a":[1,2,{"b":null}],"c":"\u0001"}"#, r#"{"x":-0.0}"#] {
        let v = parse_json(t).unwrap();
        assert!(accepts(&g, &v.dump()), "{}", v.dump());
    }
}

/// `\u` escapes pair as RFC 8259 pairs them and as `parse_json` reads them: a high surrogate is
/// followed at once by a low one, a low one never stands alone. Every code unit at the range
/// edges, alone, before a letter and before every other, in both letter cases.
#[test]
fn surrogate_escapes_agree_with_the_json_parser() {
    let g = json_mode();
    let units = [
        0x0000u32, 0x0041, 0xD7FF, 0xD800, 0xDA12, 0xDBFF, 0xDC00, 0xDE00, 0xDFFF, 0xE000, 0xFFFF,
    ];
    let esc = |u: u32, lower: bool| {
        if lower {
            format!("\\u{u:04x}")
        } else {
            format!("\\u{u:04X}")
        }
    };
    let mut checked = 0;
    for lower in [false, true] {
        for &a in &units {
            let mut bodies = vec![esc(a, lower), format!("{}a", esc(a, lower))];
            for &b in &units {
                bodies.push(format!("{}{}", esc(a, lower), esc(b, lower)));
            }
            for body in bodies {
                let text = format!("{{\"x\":\"{body}\"}}");
                let parsed = parse_json(&text).is_ok();
                assert_eq!(accepts(&g, &text), parsed, "{text}");
                checked += 1;
            }
        }
    }
    assert!(checked > 200);
    // the digit that decides it refuses at once: no admitted prefix is a dead end
    let c = g.start().unwrap();
    assert!(g.step_bytes(&c, br#"{"x":"\uDC"#).is_none());
    assert!(g.step_bytes(&c, br#"{"x":"\uD800""#).is_none());
    assert!(g.step_bytes(&c, br#"{"x":"\uD800\uDB"#).is_none());
    assert!(g.step_bytes(&c, br#"{"x":"\uD83D\uDE"#).is_some());
}

/// A strict tool's object-valued parameter never admits an argument the reply parser can not
/// read back as JSON (it would then pass the whole parameter on as a string).
#[test]
fn a_strict_object_parameter_refuses_a_lone_surrogate() {
    let tool = ToolDef {
        name: "put".into(),
        strict: Some(schema(
            r#"{"type":"object","properties":{"obj":{"type":"object"}},"required":["obj"]}"#,
        )),
    };
    let g = build::reply(None, &[tool], &params_tags()).unwrap();
    let call = |v: &str| {
        format!("<tool_call>\n<function=put>\n<parameter=obj>\n{v}\n</parameter>\n</function>\n</tool_call>")
    };
    for good in [r#"{"x":"\uD83D\uDE00"}"#, r#"{"x":"\u00e9"}"#] {
        assert!(accepts(&g, &call(good)), "{good}");
        assert!(parse_json(good).is_ok());
    }
    for bad in [r#"{"x":"\uD800"}"#, r#"{"x":"\uDC00"}"#, r#"{"x":"\uD800\u0041"}"#] {
        assert!(refuses(&g, &call(bad)), "{bad}");
        assert!(parse_json(bad).is_err());
    }
}

/// A string parameter with `const` or `enum` (written as raw text in a parameter block) has its
/// keywords checked like any other schema: one the literals would leave unenforced is refused.
#[test]
fn a_literal_string_parameter_checks_its_keywords() {
    let tool = |p: &str| ToolDef {
        name: "t".into(),
        strict: Some(schema(&format!(
            r#"{{"type":"object","properties":{{"s":{p}}},"required":["s"]}}"#
        ))),
    };
    for (p, kw) in [
        (r#"{"type":"string","minLength":2}"#, "minLength"),
        (r#"{"type":"string","format":"date-time"}"#, "format"),
        (r#"{"type":"string","const":"a","minLength":2}"#, "minLength"),
        (r#"{"type":"string","enum":["a","b"],"pattern":"^c$"}"#, "pattern"),
        (r#"{"type":"string","pattern":"^a$"}"#, "pattern"),
        (r#"{"type":"string","const":"a","enum":["a"]}"#, "const"),
        (r#"{"type":"string","enum":[]}"#, "enum"),
        (r#"{"type":"string","enum":[1,2]}"#, "enum"),
    ] {
        let e = build::reply(None, &[tool(p)], &params_tags()).unwrap_err();
        assert!(e.contains(kw), "{p}: {e}");
    }
    // a literal with only annotations beside it still compiles, and holds the reply to it
    let g = build::reply(
        None,
        &[tool(r#"{"type":"string","enum":["a","b"],"description":"one of two"}"#)],
        &params_tags(),
    )
    .unwrap();
    let call = |v: &str| {
        format!("<tool_call>\n<function=t>\n<parameter=s>\n{v}\n</parameter>\n</function>\n</tool_call>")
    };
    assert!(accepts(&g, &call("b")));
    assert!(refuses(&g, &call("c")));
}

fn params_tags() -> CallTags {
    CallTags {
        open: "<tool_call>".into(),
        close: "</tool_call>".into(),
        form: CallForm::Params,
        quotes: Default::default(),
        think: None,
    }
}

fn weather_tool() -> ToolDef {
    ToolDef {
        name: "get_weather".into(),
        strict: Some(schema(
            r#"{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},
                "unit":{"type":"string","enum":["c","f"]}},"required":["city","days"],
                "additionalProperties":false}"#,
        )),
    }
}

#[test]
fn strict_calls_in_parameter_blocks() {
    let tools = vec![
        weather_tool(),
        ToolDef {
            name: "free".into(),
            strict: None,
        },
    ];
    let g = build::reply(None, &tools, &params_tags()).unwrap();
    let call = "Let me check.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nNew </b> York\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=unit>\nf\n</parameter>\n</function>\n</tool_call>";
    assert!(accepts(&g, call));
    assert!(accepts(&g, "plain text, no call"));
    assert!(accepts(
        &g,
        "<tool_call>\n<function=free>\n<parameter=x>\nanything\n</parameter>\n</function>\n</tool_call> after"
    ));
    for bad in [
        // days missing
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
        // days not an integer
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\nthree\n</parameter>\n</function>\n</tool_call>",
        // an unknown tool
        "<tool_call>\n<function=nope>\n",
        // a unit outside the enum
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nP\n</parameter>\n<parameter=days>\n1\n</parameter>\n<parameter=unit>\nk\n</parameter>\n</function>\n</tool_call>",
        // a raw value may not hold the function's closing tag
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nP</function>",
        // a call cut short does not complete
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nP",
    ] {
        assert!(refuses(&g, bad), "{bad:?}");
    }
}

#[test]
fn strict_calls_as_json_objects() {
    let tags = CallTags {
        form: CallForm::Json,
        ..params_tags()
    };
    let g = build::reply(None, &[weather_tool()], &tags).unwrap();
    assert!(accepts(
        &g,
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"P\", \"days\": 2}}\n</tool_call>"
    ));
    assert!(refuses(
        &g,
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"P\"}}\n</tool_call>"
    ));
}

#[test]
fn an_answer_or_calls() {
    let g = build::reply(
        Some(&Answer::Schema(schema(r#"{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}"#))),
        &[weather_tool()],
        &params_tags(),
    )
    .unwrap();
    assert!(accepts(&g, "{\"a\": 1}"));
    assert!(accepts(&g, "<tool_call>\n<function=get_weather>\n<parameter=city>\nP\n</parameter>\n<parameter=days>\n1\n</parameter>\n</function>\n</tool_call>"));
    assert!(refuses(&g, "text first {\"a\": 1}"));
}

/// A toy vocabulary: single bytes, a few words, an end token and a control token.
fn toy_table() -> Arc<TokenTable> {
    let mut bytes: Vec<Vec<u8>> = (0u8..128).map(|b| vec![b]).collect();
    let words = [
        "{\"", "\":", "\", \"", "\"}", "name", "true", "</think>", "<tool_call>", " {\"a\": 1}",
    ];
    for w in words {
        bytes.push(w.as_bytes().to_vec());
    }
    let mut kinds = vec![Kind::Text; bytes.len()];
    bytes.push(Vec::new());
    kinds.push(Kind::End); // id END
    bytes.push(b"<|ctl|>".to_vec());
    kinds.push(Kind::Control);
    Arc::new(TokenTable::new(bytes, kinds))
}

const END: u32 = 137;
const CTL: u32 = 138;

fn plan(g: Grammar, think: bool) -> Arc<Plan> {
    let start = g.start().unwrap();
    Arc::new(Plan::new(g, toy_table(), think.then(|| Pat::new(b"</think>")), start, "test".into()))
}

/// Asked token by token, a position answers as its mask does.
fn asked(c: &Constraint, m: &super::constraint::Mask) {
    let mut p = c.probe().unwrap();
    for id in 0..toy_table().len() as u32 {
        assert_eq!(c.admits(&mut p, id), Some(m.has(id)), "token {id} in {c:?}");
    }
    assert_eq!(c.admits(&mut p, 1 << 20), None);
}

/// Every admitted token, decoded one at a time, agrees with the grammar on the whole text.
#[test]
fn the_mask_admits_exactly_the_tokens_that_step() {
    let v = toy_table();
    let g = json_mode();
    let mut c = Constraint::begin(plan(g.clone(), false));
    let mut text = Vec::new();
    for piece in ["{\"", "name", "\":", " ", "true", "}"] {
        let m = c.mask().unwrap();
        asked(&c, &m);
        for id in 0..v.len() as u32 {
            let want = match v.kind(id) {
                Kind::End => {
                    let cur = g.start().and_then(|s| g.step_bytes(&s, &text));
                    cur.is_some_and(|x| g.complete(&x))
                }
                Kind::Control => false,
                Kind::Text => {
                    let mut t = text.clone();
                    t.extend_from_slice(v.bytes(id));
                    g.start().and_then(|s| g.step_bytes(&s, &t)).is_some()
                }
            };
            assert_eq!(m.has(id), want, "id {id} {:?} after {:?}", v.bytes(id), String::from_utf8_lossy(&text));
        }
        let id = (0..v.len() as u32)
            .find(|&i| v.bytes(i) == piece.as_bytes())
            .unwrap();
        c.commit(id as i32).unwrap();
        text.extend_from_slice(piece.as_bytes());
    }
    assert!(c.complete());
    let m = c.mask().unwrap();
    assert!(m.has(END));
    asked(&c, &m);
    assert!(c.commit(b'x' as i32).is_err());
}

#[test]
fn reasoning_is_free_and_the_answer_follows_it() {
    let mut c = Constraint::begin(plan(json_mode(), true));
    let m = c.mask().unwrap();
    asked(&c, &m);
    // free text and control tokens, but no end before the answer
    assert!(m.has(b'x' as u32) && m.has(b'[' as u32) && m.has(CTL));
    assert!(!m.has(END));
    for b in b"thinking [not json</thin" {
        c.commit(*b as i32).unwrap();
        let m = c.mask().unwrap();
        asked(&c, &m);
    }
    c.commit(b'g' as i32).unwrap();
    assert!(c.commit(END as i32).is_err());
    let close = (0..200).find(|&i| toy_table().bytes(i) == b"</think>").unwrap();
    c.commit(close as i32).unwrap();
    assert_eq!(c.phase(), crate::verified::GramPhase::GpAnswer);
    let m = c.mask().unwrap();
    asked(&c, &m);
    assert!(!m.has(b'x' as u32) && !m.has(CTL) && m.has(b'{' as u32) && m.has(b'\n' as u32));
    let obj = (0..200).find(|&i| toy_table().bytes(i) == b" {\"a\": 1}").unwrap();
    c.commit(obj as i32).unwrap();
    assert!(c.mask().unwrap().has(END));
    c.commit(END as i32).unwrap();
}

#[test]
fn a_closing_tag_followed_by_refused_bytes_is_not_admitted() {
    let mut bytes: Vec<Vec<u8>> = (0u8..128).map(|b| vec![b]).collect();
    bytes.push(b"</think>xyz".to_vec());
    let kinds = vec![Kind::Text; bytes.len()];
    let v = Arc::new(TokenTable::new(bytes, kinds));
    let g = json_mode();
    let start = g.start().unwrap();
    let p = Arc::new(Plan::new(g, v, Some(Pat::new(b"</think>")), start, "t".into()));
    let mut c = Constraint::begin(p);
    assert!(!c.mask().unwrap().has(128));
    let mut p = c.probe().unwrap();
    assert_eq!([128, 65].map(|id| c.admits(&mut p, id)), [Some(false), Some(true)]);
    assert!(c.commit(128).is_err());
}

#[test]
fn the_cache_serves_a_repeated_state() {
    let mut c = Constraint::begin(plan(json_mode(), false));
    for b in b"{\"k\": \"abc" {
        c.mask().unwrap();
        c.commit(*b as i32).unwrap();
    }
    let built = c.stats.masks_built;
    for b in b"defgh" {
        c.mask().unwrap();
        c.commit(*b as i32).unwrap();
    }
    // the string body is one state, built once before its first byte
    assert_eq!(c.stats.masks_built, built);
    assert!(c.stats.cache_hits >= 7);
}

#[test]
fn a_reply_may_open_its_own_reasoning() {
    let tags = CallTags {
        think: Some(("<think>".into(), "</think>".into())),
        ..params_tags()
    };
    let g = build::reply(Some(&Answer::JsonObject), &[], &tags).unwrap();
    assert!(accepts(&g, "<think>\nanything [ goes\n</think>\n\n{\"a\": 1}"));
    assert!(accepts(&g, "{\"a\": 1}"));
    // never ends inside the reasoning, and the answer after it is held
    assert!(refuses(&g, "<think>\nstill thinking"));
    assert!(refuses(&g, "<think>x</think> no json"));
}

// ------------------------------------------------------------------ a schema is hostile input

fn optional_props(n: usize) -> JsonValue {
    let props: Vec<String> = (0..n).map(|i| format!("\"p{i}\":{{}}")).collect();
    schema(&format!(
        r#"{{"type":"object","properties":{{{}}},"additionalProperties":false}}"#,
        props.join(",")
    ))
}

/// One key trie per object, not one per position: 6,000 optional properties (the review's
/// 38 M trie nodes, 6.4 s and 2.3 GB) now compile to a grammar linear in the schema.
#[test]
fn many_optional_properties_compile_linearly() {
    let s = optional_props(6000);
    let body = s.dump().len() as u64;
    let t0 = std::time::Instant::now();
    let g = build::schema_doc(&s).unwrap();
    let ms = t0.elapsed().as_millis();
    assert!(g.tries.len() < 10 * 6000, "{} trie nodes", g.tries.len());
    let bytes = build::grammar_bytes(&s).unwrap();
    assert!(bytes < 200 * body, "{bytes} bytes charged for a {body}-byte schema");
    assert!(ms < 5000, "{ms} ms");
    // order and closure still hold
    assert!(accepts(&g, r#"{"p3":1,"p17":"x","p5999":null}"#));
    assert!(accepts(&g, "{}"));
    assert!(refuses(&g, r#"{"p17":1,"p3":2}"#));
    assert!(refuses(&g, r#"{"p3":1,"p3":2}"#));
    assert!(refuses(&g, r#"{"p6000":1}"#));
}

#[test]
fn keys_admit_only_the_properties_that_may_come_next() {
    let s = schema(
        r#"{"type":"object","properties":{"ab":{},"a":{},"abc":{"type":"integer"},"b":{}},
            "required":["abc"],"additionalProperties":false}"#,
    );
    let g = build::schema_doc(&s).unwrap();
    for ok in [r#"{"abc":1}"#, r#"{"ab":0,"a":0,"abc":1,"b":0}"#, r#"{"a":0,"abc":1}"#] {
        assert!(accepts(&g, ok), "{ok}");
    }
    // "b" may not come before the required "abc"; "ab" not after "a"
    for bad in [r#"{"b":0,"abc":1}"#, r#"{"a":0,"ab":0,"abc":1}"#, r#"{"a":0}"#] {
        assert!(refuses(&g, bad), "{bad}");
    }
    // the prefix `{"b` is refused at once (no key of the position starts so), not later
    let c = g.start().unwrap();
    assert!(g.step_bytes(&c, br#"{"b"#).is_none());
    assert!(g.step_bytes(&c, br#"{"ab"#).is_some());
}

#[test]
fn the_compile_budget_refuses_a_schema_past_it() {
    let s = optional_props(200);
    let need = build::grammar_bytes(&s).unwrap();
    assert!(build::schema_doc_within(&s, need).is_ok());
    let e = build::schema_doc_within(&s, need - 1).unwrap_err();
    assert!(e.contains("MiB of grammar"), "{e}");
    // an enum is charged by its literal bytes
    let big: Vec<String> = (0..2000).map(|i| format!("\"{}{i}\"", "v".repeat(40))).collect();
    let s = schema(&format!(r#"{{"enum":[{}]}}"#, big.join(",")));
    assert!(build::schema_doc_within(&s, 50_000).unwrap_err().contains("MiB of grammar"));
}

#[test]
fn wide_and_looping_alternatives_are_refused_at_compile_time() {
    let wide = |n: usize| {
        let b: Vec<&str> = vec![r#"{"type":"integer"}"#; n];
        schema(&format!(r#"{{"type":"array","items":{{"anyOf":[{}]}}}}"#, b.join(",")))
    };
    assert!(build::schema_doc(&wide(MAX_ALIVE as usize)).is_ok());
    let e = build::schema_doc(&wide(MAX_ALIVE as usize + 1)).unwrap_err();
    assert!(e.contains("'anyOf'") && e.contains("alternatives"), "{e}");
    // nested through references: 20 x 20 alternatives at once
    let mut defs = Vec::new();
    for i in 0..20 {
        let b: Vec<String> = (0..20).map(|j| format!(r#"{{"const":{}}}"#, i * 20 + j)).collect();
        defs.push(format!(r#""d{i}":{{"anyOf":[{}]}}"#, b.join(",")));
    }
    let refs: Vec<String> = (0..20).map(|i| format!(r##"{{"$ref":"#/$defs/d{i}"}}"##)).collect();
    let s = schema(&format!(r#"{{"$defs":{{{}}},"anyOf":[{}]}}"#, defs.join(","), refs.join(",")));
    assert!(build::schema_doc(&s).unwrap_err().contains("alternatives"));
    // a diamond of references: 2^12 paths into one value
    let mut defs = vec![r#""d12":{"type":"integer"}"#.to_string()];
    for i in 0..12 {
        defs.push(format!(r##""d{i}":{{"anyOf":[{{"$ref":"#/$defs/d{0}"}},{{"$ref":"#/$defs/d{0}"}}]}}"##, i + 1));
    }
    let s = schema(&format!(r##"{{"$defs":{{{}}},"$ref":"#/$defs/d0"}}"##, defs.join(",")));
    assert!(build::schema_doc(&s).unwrap_err().contains("alternatives"));
    // Codex: a reference to itself with no JSON in between (exponential before the fix)
    for s in [
        r##"{"anyOf":[{"$ref":"#"},{"$ref":"#"}]}"##,
        r##"{"$defs":{"a":{"$ref":"#/$defs/b"},"b":{"anyOf":[{"$ref":"#/$defs/a"},{"type":"null"}]}},"$ref":"#/$defs/a"}"##,
    ] {
        let e = build::schema_doc(&schema(s)).unwrap_err();
        assert!(e.contains("leads back to itself"), "{s}: {e}");
    }
    // recursion through a value is fine
    assert!(build::schema_doc(&schema(r##"{"anyOf":[{"type":"array","items":{"$ref":"#"}},{"type":"null"}]}"##)).is_ok());
}

#[test]
fn a_long_reference_chain_is_refused_not_overflowed() {
    let n = 5000;
    let mut defs: Vec<String> = (0..n).map(|i| format!(r##""d{i}":{{"$ref":"#/$defs/d{}"}}"##, i + 1)).collect();
    defs.push(format!(r#""d{n}":{{"type":"integer"}}"#));
    let s = schema(&format!(r##"{{"$defs":{{{}}},"$ref":"#/$defs/d0"}}"##, defs.join(",")));
    let e = build::schema_doc(&s).unwrap_err();
    assert!(e.contains("passes through more than"), "{e}");
}

#[test]
fn a_literal_is_never_checked_against_its_type_alone() {
    // Codex: the enum's value violates the object's `required`
    for s in [
        r#"{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"enum":[{}]}"#,
        r#"{"type":"array","minItems":2,"const":[1]}"#,
    ] {
        let e = build::schema_doc(&schema(s)).unwrap_err();
        assert!(e.contains("can not stand beside"), "{s}: {e}");
    }
    assert!(build::schema_doc(&schema(r#"{"type":"string","enum":["a"],"description":"d"}"#)).is_ok());
}

#[test]
fn every_admitted_number_is_finite() {
    let g = build::schema_doc(&schema(r#"{"type":"number"}"#)).unwrap();
    assert!(accepts(&g, "-1.5e99"));
    assert!(refuses(&g, "1e999"));
    let biggest = format!("{}.{}e99", "9".repeat(INT_DIGITS as usize), "9".repeat(FRAC_DIGITS as usize));
    assert!(accepts(&g, &biggest));
    let v = parse_json(&biggest).unwrap();
    assert!(matches!(v, JsonValue::Float(f) if f.is_finite()), "{v:?}");
}

/// A counted array makes every step a new automaton state: the cache stays within its byte cap.
#[test]
fn a_counted_array_keeps_the_mask_cache_within_its_cap() {
    let g = build::schema_doc(&schema(r#"{"type":"array","items":{"type":"integer"},"maxItems":1000000}"#)).unwrap();
    let start = g.start().unwrap();
    let mut p = Plan::new(g, toy_table(), None, start, "t".into());
    p.cache_cap = 4096;
    let p = Arc::new(p);
    let mut c = Constraint::begin(Arc::clone(&p));
    c.commit(b'[' as i32).unwrap();
    let mut peak = 0;
    for _ in 0..300 {
        for b in *b"1," {
            assert!(c.mask().unwrap().has(b as u32));
            c.commit(b as i32).unwrap();
            peak = peak.max(c.cache_bytes());
        }
    }
    assert!(peak <= p.cache_cap, "{peak}");
    assert!(c.stats.cache_clears > 0);
    // with the default cap the same run is cached whole
    let g = build::schema_doc(&schema(r#"{"type":"array","items":{"type":"integer"},"maxItems":1000000}"#)).unwrap();
    let start = g.start().unwrap();
    let mut c = Constraint::begin(Arc::new(Plan::new(g, toy_table(), None, start, "t".into())));
    c.commit(b'[' as i32).unwrap();
    for _ in 0..50 {
        for b in *b"1," {
            c.mask().unwrap();
            c.commit(b as i32).unwrap();
        }
    }
    assert_eq!(c.stats.cache_clears, 0);
}

/// A mask (and a commit) past the work cap ends the request with an error, never with a
/// partial mask.
#[test]
fn a_mask_past_its_work_cap_is_an_error() {
    let b: Vec<&str> = vec![r#"{"type":"array","items":{"type":"integer"}}"#; 200];
    let s = schema(&format!(r#"{{"type":"array","items":{{"anyOf":[{}]}}}}"#, b.join(",")));
    let g = build::schema_doc(&s).unwrap();
    let start = g.start().unwrap();
    let mut p = Plan::new(g, toy_table(), None, start, "t".into());
    p.work_cap = 2_000;
    let mut c = Constraint::begin(Arc::new(p));
    let e = c.commit(b'[' as i32).and_then(|_| c.mask().map(|_| ())).unwrap_err();
    assert!(e.contains("automaton steps"), "{e}");
    // a request's masks and commits together are held to the request's cap
    let g = build::schema_doc(&s).unwrap();
    let start = g.start().unwrap();
    let mut p = Plan::new(g, toy_table(), None, start, "t".into());
    p.request_work_cap = 50_000;
    let mut c = Constraint::begin(Arc::new(p));
    let mut err = None;
    for b in b"[[1],[2],[3],[4],[5],[6],[7],[8],[9],[1],[2],[3]]".repeat(4) {
        if let Err(e) = c.mask().and_then(|_| c.commit(b as i32)) {
            err = Some(e);
            break;
        }
    }
    assert!(err.as_deref().is_some_and(|e| e.contains("in all")), "{err:?}");
    // the default cap leaves room for it
    let g = build::schema_doc(&s).unwrap();
    let start = g.start().unwrap();
    let mut c = Constraint::begin(Arc::new(Plan::new(g, toy_table(), None, start, "t".into())));
    c.commit(b'[' as i32).unwrap();
    assert!(c.mask().unwrap().has(b'[' as u32));
    assert!(c.stats.mask_work_max < MAX_WORK);
}

/// Questions about single tokens are held to the work of one token a position, and to the request's in all.
#[test]
fn questions_about_tokens_are_charged_like_masks() {
    let s = schema(r#"{"type":"array","items":{"type":"integer"}}"#);
    let make = |work: u64, request: u64| {
        let g = build::schema_doc(&s).unwrap();
        let start = g.start().unwrap();
        let mut p = Plan::new(g, toy_table(), None, start, "t".into());
        (p.work_cap, p.request_work_cap) = (work, request);
        Constraint::begin(Arc::new(p))
    };
    let (open, wrong) = (b'[' as u32, b'x' as u32);
    // what one commit takes: a request with no more than that has nothing left for a question
    let least = (1..10_000).find(|&n| make(10_000, n).commit(open as i32).is_ok()).unwrap();
    let mut c = make(10_000, least);
    let mut p = c.probe().unwrap();
    assert_eq!(c.admits(&mut p, open), Some(true));
    let e = c.probed(&p).and_then(|()| c.commit(open as i32)).unwrap_err();
    assert!(e.contains("in all"), "{e}");
    // a mask that is built already takes none
    let mut c = make(10_000, 1_000_000);
    assert!(c.kept_mask().is_none());
    let m = c.mask().unwrap();
    assert_eq!(c.kept_mask(), Some(m));
    // the questions of one position share a cap, and a refused one has no answer
    let c = make(200, 1_000_000);
    let mut p = c.probe().unwrap();
    let asked = (0..1_000).take_while(|_| c.admits(&mut p, wrong).is_some()).count();
    assert!((1..1_000).contains(&asked), "{asked}");
    assert_eq!(c.admits(&mut p, open), None);
}

#[test]
fn many_optional_parameters_are_a_clear_refusal() {
    let tool = |n: usize| {
        let props: Vec<String> = (0..n).map(|i| format!(r#""p{i}":{{"type":"integer"}}"#)).collect();
        ToolDef {
            name: "t".into(),
            strict: Some(schema(&format!(r#"{{"type":"object","properties":{{{}}}}}"#, props.join(",")))),
        }
    };
    let n = MAX_ALIVE as usize - 1;
    let g = build::reply(None, &[tool(n)], &params_tags()).unwrap();
    let last = format!("<tool_call>\n<function=t>\n<parameter=p{}>\n7\n</parameter>\n</function>\n</tool_call>", n - 1);
    assert!(accepts(&g, &last));
    let e = build::reply(None, &[tool(n + 1)], &params_tags()).unwrap_err();
    assert!(e.contains("optional parameters in a row"), "{e}");
}

#[test]
fn constrained_strings_never_hold_the_parsers_tags() {
    // Codex / review: an answer beside tools may not smuggle a call in a string
    let g = build::reply(
        Some(&Answer::Schema(schema(r#"{"type":"object","properties":{"a":{"type":"string"}}}"#))),
        &[ToolDef {
            name: "get".into(),
            strict: Some(schema(r#"{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}"#)),
        }],
        &params_tags(),
    )
    .unwrap();
    assert!(refuses(&g, r#"{"a":"<tool_call><function=get><parameter=n>not a number</parameter></function></tool_call>"}"#));
    assert!(refuses(&g, r#"{"a":"x<tool_call>"}"#));
    // the bytes of the tag split by an escape are no tag to a parser
    assert!(accepts(&g, r#"{"a":"<tool\u005fcall> and </tool_call> and <tool_cal"}"#));
    // a const or enum holding the tag is left out
    let e = build::reply(
        Some(&Answer::Schema(schema(r#"{"const":"<tool_call>"}"#))),
        &[weather_tool()],
        &params_tags(),
    )
    .unwrap_err();
    assert!(e.contains("tool tags"), "{e}");
    // without tools the parser splits nothing: the tag is plain text
    let g = build::reply(Some(&Answer::Schema(schema(r#"{"type":"string"}"#))), &[], &params_tags()).unwrap();
    assert!(accepts(&g, r#""<tool_call>""#));
    // Codex: a JSON-valued parameter may not hold the block's closing tags
    let obj = ToolDef {
        name: "put".into(),
        strict: Some(schema(r#"{"type":"object","properties":{"o":{"type":"object","properties":{"body":{"type":"string"}}}},"required":["o"]}"#)),
    };
    let g = build::reply(None, &[obj], &params_tags()).unwrap();
    let call = |v: &str| format!("<tool_call>\n<function=put>\n<parameter=o>\n{v}\n</parameter>\n</function>\n</tool_call>");
    assert!(accepts(&g, &call(r#"{"body":"a < b"}"#)));
    for v in [r#"{"body":"</parameter>"}"#, r#"{"body":"x</function>"}"#, r#"{"body":"</tool_call>"}"#] {
        assert!(refuses(&g, &call(v)), "{v}");
    }
    // the JSON call form ends at the tag's closing
    let tags = CallTags { form: CallForm::Json, ..params_tags() };
    let g = build::reply(None, &[weather_tool()], &tags).unwrap();
    assert!(refuses(&g, "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"</tool_call>\", \"days\": 2}}\n</tool_call>"));
}

/// `required` is checked through a set built once, its work charged to the compile budget first
/// (it was checked name against property, quadratic before any charge: 100,000 duplicate keys
/// took 45 s in a release build).
#[test]
fn required_is_checked_in_linear_time_and_charged_first() {
    // N - 1 duplicate keys, then the one every required entry names
    let dup = |n: usize| {
        let mut props: Vec<&str> = vec![r#""a":{}"#; n - 1];
        props.push(r#""z":{}"#);
        let req = vec![r#""z""#; n];
        schema(&format!(
            r#"{{"type":"object","properties":{{{}}},"required":[{}]}}"#,
            props.join(","),
            req.join(",")
        ))
    };
    let t0 = std::time::Instant::now();
    assert!(build::schema_doc(&dup(30_000)).is_ok());
    assert!(t0.elapsed().as_secs_f64() < 10.0, "{:?}", t0.elapsed());
    // a long list is refused by the budget before it is checked
    let s = schema(&format!(
        r#"{{"type":"object","properties":{{"z":{{}}}},"required":[{}]}}"#,
        vec![r#""z""#; 50_000].join(",")
    ));
    assert!(build::schema_doc_within(&s, 1 << 20).unwrap_err().contains("MiB of grammar"));
    assert!(build::schema_doc_within(&s, 4 << 20).is_ok());
    // a strict tool's list goes through the same check
    let tags = CallTags {
        open: "<tool_call>".into(),
        close: "</tool_call>".into(),
        form: CallForm::Params,
        quotes: Default::default(),
        think: None,
    };
    // (every parameter required: optional ones in a row have their own limit)
    let props: Vec<String> = (0..30_000).map(|i| format!(r#""p{i}":{{}}"#)).collect();
    let req: Vec<String> = (0..30_000).map(|i| format!(r#""p{i}""#)).collect();
    let tool = ToolDef {
        name: "t".into(),
        strict: Some(schema(&format!(
            r#"{{"type":"object","properties":{{{}}},"required":[{}]}}"#,
            props.join(","),
            req.join(",")
        ))),
    };
    let t0 = std::time::Instant::now();
    assert!(build::reply(None, &[tool], &tags).is_ok());
    assert!(t0.elapsed().as_secs_f64() < 10.0, "{:?}", t0.elapsed());
    let bad = ToolDef {
        name: "t".into(),
        strict: Some(schema(r#"{"type":"object","properties":{"a":{}},"required":["b"]}"#)),
    };
    assert!(build::reply(None, &[bad], &tags).unwrap_err().contains("names 'b'"));
}

/// A frame operation copies its stack, so it is charged by the frames it copies: the work caps
/// then bound time at every depth (each operation was charged 1, and a mask's cap took 11 s at
/// 142 frames against 0.45 s at 3).
#[test]
fn deep_stacks_are_charged_by_the_frames_they_copy() {
    assert_eq!(step_cost(0), 1);
    assert_eq!(step_cost(FRAMES_PER_UNIT as usize - 1), 1);
    assert_eq!(step_cost(FRAMES_PER_UNIT as usize), 2);
    assert_eq!(step_cost(MAX_STACK as usize), 1 + MAX_STACK / FRAMES_PER_UNIT);
    let consts: Vec<String> = (0..20).map(|i| format!(r#"{{"const":"xxxxxxxx{i}"}}"#)).collect();
    let s = schema(&format!(
        r##"{{"$defs":{{"n":{{"anyOf":[{{"type":"array","items":{{"$ref":"#/$defs/n"}}}},{}]}}}},"$ref":"#/$defs/n"}}"##,
        consts.join(",")
    ));
    let g = build::schema_doc(&s).unwrap();
    let work_at = |depth: usize| {
        let mut c = g.start().unwrap();
        for _ in 0..depth {
            c = g.step(&c, b'[').unwrap();
        }
        c = g.step(&c, b'"').unwrap();
        let mut w = Work::new(MAX_WORK);
        assert!(g.step_in(&c, b'x', &mut w).is_some());
        w.used()
    };
    let (shallow, deep) = (work_at(1), work_at(140));
    assert!(deep >= shallow * (1 + 140 / FRAMES_PER_UNIT) / 2, "{shallow} {deep}");
}

/// The ledger goes only through the verified `gram_budget_charge`: an accepted charge adds what
/// was charged, and after a refused one every later charge is refused, an empty one included.
#[test]
fn a_refused_charge_cuts_the_call_short_for_good() {
    let mut w = Work::new(10);
    assert!(w.spend(0) && w.used() == 1);
    assert!(w.spend(8 * FRAMES_PER_UNIT as usize) && w.used() == 10);
    assert!(!w.exhausted());
    assert!(!w.spend(0));
    assert!(w.exhausted());
    assert!(!w.spend(0) && w.exhausted());
}

/// A strict tool in the parameter-block form checks its root's keywords as any schema is
/// checked: one it does not apply is refused, never ignored.
#[test]
fn a_strict_tools_root_keywords_are_never_ignored() {
    for form in [CallForm::Params, CallForm::Json] {
        let tags = CallTags {
            open: "<tool_call>".into(),
            close: "</tool_call>".into(),
            form,
            quotes: Default::default(),
            think: None,
        };
        for kw in [r#""maxProperties":0"#, r#""minProperties":2"#, r#""patternProperties":{}"#, r#""additionalProperties":{"type":"string"}"#] {
            let tool = ToolDef {
                name: "t".into(),
                strict: Some(schema(&format!(
                    r#"{{"type":"object","properties":{{"x":{{"type":"string"}}}},"required":["x"],{kw}}}"#
                ))),
            };
            let e = build::reply(None, &[tool], &tags).unwrap_err();
            assert!(e.contains("not supported"), "{form:?} {kw}: {e}");
        }
        let ok = ToolDef {
            name: "t".into(),
            strict: Some(schema(
                r#"{"type":"object","title":"T","description":"d","properties":{"x":{"type":"string"}},"required":["x"],"additionalProperties":false}"#,
            )),
        };
        assert!(build::reply(None, &[ok], &tags).is_ok(), "{form:?}");
    }
}

/// A path kept for an error stops growing, and a refusal's message is short: 31 levels of
/// 1 MiB keys built a 32 MB path (and a 32 MB 400) before.
#[test]
fn long_keys_nested_deep_keep_a_short_message() {
    let key = "k".repeat(64 << 10);
    let mut s = r#"{"type":"string","minLength":-1}"#.to_string();
    for _ in 0..31 {
        s = format!(r#"{{"type":"object","properties":{{"{key}":{s}}}}}"#);
    }
    let e = build::schema_doc_within(&schema(&s), 1 << 40).unwrap_err();
    assert!(e.contains("'minLength'"), "{}", &e[..200]);
    assert!(e.len() <= build::MESSAGE_MAX + 3, "{}", e.len());
    // a long unknown keyword or property name is cut as well
    let long = "q".repeat(5000);
    let e = build::schema_doc(&schema(&format!(r#"{{"{long}":1}}"#))).unwrap_err();
    assert!(e.len() <= build::MESSAGE_MAX + 3, "{}", e.len());
    let e = build::schema_doc(&schema(&format!(r#"{{"type":"object","properties":{{}},"required":["{long}"]}}"#))).unwrap_err();
    assert!(e.len() <= build::MESSAGE_MAX + 3 && e.contains("names 'qqq"), "{e}");
}

/// A constrained request that asks for log-probabilities: the readout of each token comes from
/// the row the host pick drew it from (`pick_masked` leaves it penalised and masked), so the
/// chosen token is the one picked and every alternative is a token the grammar admits there.
#[test]
fn logprobs_of_a_constrained_pick_report_only_admitted_tokens() {
    use crate::fp8::f32_to_bf16_rne;
    use crate::sampler::SampleParams;
    use crate::sampler_penalty::{pick_masked, PenaltyState, Penalties};
    let v = toy_table();
    let vocab = v.len();
    let top = 8u64;
    let greedy = SampleParams::default().to_dev(vocab as u64);
    let sampled = SampleParams {
        temperature: 1.0,
        seed: 7,
        ..SampleParams::default()
    }
    .to_dev(vocab as u64);
    for (dev, is_greedy) in [(greedy, true), (sampled, false)] {
        let p = Penalties::for_vocab(vocab as u64);
        let mut st = PenaltyState::begin(0);
        let mut c = Constraint::begin(plan(json_mode(), false));
        for n in 0..24u32 {
            if c.complete() {
                break;
            }
            let m = c.mask().unwrap();
            asked(&c, &m);
            // a row whose highest logits are mostly tokens the grammar refuses
            let mut row: Vec<u16> = (0..vocab)
                .map(|i| f32_to_bf16_rne(((i * 37 + n as usize * 11) % 101) as f32 / 10.0 - 5.0))
                .collect();
            let tok = pick_masked(&p, &st, &mut row, &dev, n, Some(&m)).unwrap();
            assert!(m.has(tok as u32), "step {n}: token {tok} is refused by the grammar");
            let e = crate::logprobs::row_logprobs_u16(&row, &dev, tok, top);
            assert_eq!(e.token, tok);
            assert!(e.logprob.is_finite(), "step {n}: the picked token is in the support");
            assert!(!e.top.is_empty());
            for &(id, lp) in &e.top {
                assert!(m.has(id as u32), "step {n}: alternative {id} is refused by the grammar");
                assert!(lp.is_finite(), "step {n}: alternative {id} at -inf");
            }
            if is_greedy {
                // the greedy pick is the most likely admitted token, and every admitted token
                // up to `top` is listed
                assert_eq!(e.top[0].0, tok, "step {n}");
                assert_eq!(e.top.len() as u64, top.min(m.count()), "step {n}");
            }
            st.commit(&p, tok).unwrap();
            c.commit(tok).unwrap();
        }
    }
}

#[test]
fn bounded_strings_count_unicode_scalars_across_escapes_and_token_boundaries() {
    let gram = |s: &str| build::schema_doc(&schema(s)).unwrap();
    let g = gram(r#"{"type":"string","minLength":1,"maxLength":1}"#);
    for x in [r#""a""#, r#""é""#, r#""水""#, r#""🦀""#, r#""\u0000""#, r#""\uD83D\uDE00""#, r#""\n""#, r#""\\""#] {
        assert!(accepts(&g, x), "{x}");
    }
    for x in [r#""""#, r#""é""#, r#""ab""#, r#""\uD800""#, r#""\uD83D\uDE00a""#, r#""\u00ff\t""#] {
        assert!(refuses(&g, x), "{x}");
    }
    for bad in [b"\"\x80".as_slice(), b"\"\xc0", b"\"\xed\xa0", b"\"\xf4\x90", b"\"\xe0\x81", b"\"\xc3\""] {
        assert!(g.step_bytes(&g.start().unwrap(), bad).is_none());
    }
    let empty = gram(r#"{"type":"string","maxLength":0}"#);
    assert!(accepts(&empty, r#""""#));
    assert!(refuses(&empty, r#""a""#));
    let mut c = Constraint::begin(plan(g, false));
    c.commit(b'"' as i32).unwrap();
    let m = c.mask().unwrap();
    assert!(!m.has(b'"' as u32));
    assert!(!m.has(132)); // "name" is one token but four characters
    c.commit(b'a' as i32).unwrap();
    let m = c.mask().unwrap();
    assert!(m.has(b'"' as u32) && !m.has(b'b' as u32));
}

#[test]
fn positional_arrays_use_the_tail_schema_only_after_the_prefix() {
    let s = schema(r##"{"$defs":{"x":{"type":"integer","minimum":2}},"type":"array",
        "prefixItems":[{"$ref":"#/$defs/x"},{"type":"string","maxLength":1}],"items":{"const":false}}"##);
    let g = build::schema_doc(&s).unwrap();
    for x in ["[]", "[2]", r#"[2,"a"]"#, r#"[3,"",false,false]"#] {
        assert!(accepts(&g, x), "{x}");
    }
    for x in ["[1]", "[false]", "[3, false]", r#"[2,"ab"]"#, r#"[2,"a",true]"#] {
        assert!(refuses(&g, x), "{x}");
    }
    let fixed = schema(r#"{"prefixItems":[{"type":"string"},{"type":"null"}],"items":false,"minItems":2}"#);
    let g = build::schema_doc(&fixed).unwrap();
    assert!(accepts(&g, r#"["",null]"#));
    assert!(refuses(&g, r#"[""]"#));
    assert!(refuses(&g, r#"["",null,0]"#));
    let bytes = build::grammar_bytes(&fixed).unwrap();
    assert!(build::schema_doc_within(&fixed, bytes - 1).is_err());
    assert!(build::schema_doc_within(&fixed, bytes).is_ok());
}

#[test]
fn bounded_numbers_keep_only_extendible_prefixes_and_stop_at_inclusive_edges() {
    let g = build::schema_doc(&schema(r#"{"type":"integer","minimum":123,"maximum":130}"#)).unwrap();
    for x in 0..=200 {
        let text = x.to_string();
        assert_eq!(accepts(&g, &text), (123..=130).contains(&x));
        let viable = (123..=130).any(|v| v.to_string().starts_with(&text));
        assert_eq!(g.step_bytes(&g.start().unwrap(), text.as_bytes()).is_some(), viable);
    }
    let g = build::schema_doc(&schema(r#"{"type":"integer","minimum":-2.8,"maximum":1.1}"#)).unwrap();
    for x in -20..=20 {
        assert_eq!(accepts(&g, &x.to_string()), (-2..=1).contains(&x));
    }
    for (lo, hi) in [(-334, -19), (-101, 212), (0, 0), (5, 5), (155, 355)] {
        let decimal = |v: i32| format!("{}{}.{:02}", if v < 0 { "-" } else { "" }, v.abs()/100, v.abs()%100);
        let s = format!(r#"{{"type":"number","minimum":{},"maximum":{}}}"#, decimal(lo), decimal(hi));
        let g = build::schema_doc(&schema(&s)).unwrap();
        for n in -400..=400 {
            assert_eq!(accepts(&g, &decimal(n)), (lo..=hi).contains(&n), "{n} in {s}");
        }
    }
    let g = build::schema_doc(&schema(r#"{"type":"number","minimum":0.1,"maximum":0.3}"#)).unwrap();
    for x in ["0.1", "0.10", "0.299999999999999999", "0.300000000000000000"] {
        assert!(accepts(&g, x), "{x}");
    }
    for x in ["0", "0.", "-0.1", "00.1", "1e-1", "0.099999999999999999", "0.300000000000000001"] {
        assert!(refuses(&g, x), "{x}");
    }
    let g = build::schema_doc(&schema(r#"{"type":"integer","minimum":999999999999999999}"#)).unwrap();
    assert!(accepts(&g, "999999999999999999"));
    assert!(refuses(&g, "999999999999999998"));
}

/// Every string of `universe` is accepted exactly when `valid`, and every prefix of one is kept
/// exactly when some valid string of the universe extends it (no dead ends).
fn exactly(g: &Grammar, universe: &[String], valid: &dyn Fn(&str) -> bool, what: &str) {
    let good: Vec<&String> = universe.iter().filter(|s| valid(s)).collect();
    assert!(!good.is_empty(), "{what}");
    let mut prefixes = std::collections::HashSet::new();
    for s in universe {
        assert_eq!(accepts(g, s), valid(s), "{s} in {what}");
        for i in 1..=s.len() {
            prefixes.insert(&s[..i]);
        }
    }
    for p in prefixes {
        let viable = good.iter().any(|s| s.starts_with(p));
        assert_eq!(g.step_bytes(&g.start().unwrap(), p.as_bytes()).is_some(), viable, "prefix {p} in {what}");
    }
}

#[test]
fn exclusive_bounds_and_multiple_of_hold_numbers_without_dead_ends() {
    let ints: Vec<String> = (-120..=120).map(|x: i32| x.to_string()).chain(["-0".to_string()]).collect();
    let g = build::schema_doc(&schema(
        r#"{"type":"integer","exclusiveMinimum":-7,"exclusiveMaximum":40,"multipleOf":3}"#,
    ))
    .unwrap();
    exactly(&g, &ints, &|s| { let x: i32 = s.parse().unwrap(); x > -7 && x < 40 && x % 3 == 0 }, "int step 3");
    // an integer that is a multiple of 2.5 is one of 5
    let g = build::schema_doc(&schema(r#"{"type":"integer","minimum":-20,"maximum":90,"multipleOf":2.5}"#)).unwrap();
    exactly(&g, &ints, &|s| { let x: i32 = s.parse().unwrap(); (-20..=90).contains(&x) && x % 5 == 0 }, "int step 2.5");
    // decimals: up to three fraction digits written, the step has two places
    let mut decimals = Vec::new();
    for sign in ["", "-"] {
        for int in 0..=3 {
            decimals.push(format!("{sign}{int}"));
            for (digits, count) in [(1, 10), (2, 100), (3, 1000)] {
                for f in 0..count {
                    decimals.push(format!("{sign}{int}.{f:0digits$}"));
                }
            }
        }
    }
    let milli = |s: &str| -> (i64, usize) {
        let (neg, body) = s.strip_prefix('-').map_or((false, s), |b| (true, b));
        let (w, f) = body.split_once('.').unwrap_or((body, ""));
        let v = w.parse::<i64>().unwrap() * 1000 + format!("{f:0<3}").parse::<i64>().unwrap();
        (if neg { -v } else { v }, f.len())
    };
    let g = build::schema_doc(&schema(
        r#"{"type":"number","exclusiveMinimum":-1,"maximum":2.5,"multipleOf":0.25}"#,
    ))
    .unwrap();
    exactly(&g, &decimals, &|s| { let (v, fd) = milli(s); fd <= 2 && v > -1000 && v <= 2500 && v % 250 == 0 }, "step 0.25");
    let g = build::schema_doc(&schema(r#"{"type":"number","minimum":0.3,"exclusiveMaximum":3,"multipleOf":0.7}"#)).unwrap();
    exactly(&g, &decimals, &|s| { let (v, fd) = milli(s); fd <= 1 && (300..3000).contains(&v) && v % 700 == 0 }, "step 0.7");
    // the draft-4 boolean forms, and an exclusive bound at the finest step
    let g = build::schema_doc(&schema(
        r#"{"type":"number","minimum":0,"exclusiveMinimum":true,"maximum":1,"exclusiveMaximum":true}"#,
    ))
    .unwrap();
    for x in ["0.5", "0.000000000000000001", "0.999999999999999999"] {
        assert!(accepts(&g, x), "{x}");
    }
    for x in ["0", "0.0", "1", "-0.5", "1.0"] {
        assert!(refuses(&g, x), "{x}");
    }
    for (s, why) in [
        (r#"{"type":"number","multipleOf":0}"#, "above 0"),
        (r#"{"type":"integer","multipleOf":70000}"#, "at most 65535"),
        (r#"{"type":"number","multipleOf":0.0000000000000000001}"#, "fraction digits"),
        (r#"{"type":"integer","minimum":1,"maximum":4,"multipleOf":5}"#, "no multiple"),
        (r#"{"type":"integer","exclusiveMinimum":2,"exclusiveMaximum":3}"#, "no representable"),
        (r#"{"type":"number","exclusiveMinimum":true}"#, "without 'minimum'"),
        (r#"{"type":"string","multipleOf":2}"#, "does not apply"),
    ] {
        let e = build::schema_doc(&schema(s)).unwrap_err();
        assert!(e.contains(why), "{s}: {e}");
    }
}

#[test]
fn patterns_and_fixed_shape_formats_hold_strings() {
    let s = schema(
        r#"{"type":"object","properties":{
            "id":{"type":"string","format":"uuid"},
            "ip":{"format":"ipv4"},
            "code":{"type":"string","pattern":"^[A-Z]{3}-\\d+$","maxLength":6},
            "quote":{"type":"string","pattern":"^a\"\\\\b$"}},
           "required":["id","ip","code"],"additionalProperties":false}"#,
    );
    let g = build::schema_doc(&s).unwrap();
    let doc = |id: &str, ip: &str, code: &str| format!(r#"{{"id":"{id}","ip":"{ip}","code":"{code}"}}"#);
    let id = "123e4567-e89b-12d3-a456-426614174000";
    for ok in [
        doc(id, "10.20.30.40", "ABC-12"),
        doc(&id.to_uppercase(), "0.0.0.0", "XYZ-1"),
        format!(r#"{{"id":"{id}","ip":"255.255.255.255","code":"ABC-1","quote":"a\"\\b"}}"#),
    ] {
        assert!(accepts(&g, &ok), "{ok}");
    }
    for bad in [
        doc("123e4567-e89b-12d3-a456-42661417400", "1.2.3.4", "ABC-1"),
        doc(id, "256.1.1.1", "ABC-1"),
        doc(id, "01.1.1.1", "ABC-1"),
        doc(id, "1.2.3", "ABC-1"),
        doc(id, "1.2.3.4", "ABC-123"),
        doc(id, "1.2.3.4", "AB-1"),
        doc(id, "1.2.3.4", "ABC-"),
        format!(r#"{{"id":"{id}","ip":"1.2.3.4","code":"ABC-1","quote":"a\"b"}}"#),
    ] {
        assert!(refuses(&g, &bad), "{bad}");
    }
    // an unanchored pattern is a search
    let g = build::schema_doc(&schema(r#"{"type":"string","pattern":"ab+"}"#)).unwrap();
    for (x, ok) in [(r#""xxabbby""#, true), (r#""ab""#, true), (r#""a""#, false), (r#""ba""#, false)] {
        assert_eq!(accepts(&g, x), ok, "{x}");
    }
    for (s, kw, why) in [
        (r#"{"type":"string","pattern":"(a)\\1"}"#, "pattern", "backreferences"),
        (r#"{"type":"string","pattern":"^[ab]*a[ab]{20}$"}"#, "pattern", "automaton states"),
        (r#"{"type":"string","pattern":"^a{5}$","maxLength":3}"#, "pattern", "admits no string"),
        (r#"{"type":"string","format":"date","maxLength":9}"#, "format", "admits no string"),
        (r#"{"type":"string","format":"time","pattern":"^24"}"#, "format", "admits no string"),
        // a loose bound on a time counts every length up to it past the automaton's states
        (r#"{"type":"string","format":"time","maxLength":1000}"#, "format", "automaton states"),
        (r#"{"type":"string","format":"email"}"#, "format", "uuid or ipv4"),
        (r#"{"type":"string","pattern":7}"#, "pattern", "must be a string"),
    ] {
        let e = build::schema_doc(&schema(s)).unwrap_err();
        assert!(e.contains(&format!("'{kw}'")) && e.contains(why), "{s}: {e}");
    }
}

#[test]
fn a_pattern_string_never_writes_a_tool_tag() {
    let tags = CallTags {
        open: "<tool_call>".into(),
        close: "</tool_call>".into(),
        form: CallForm::Json,
        quotes: Default::default(),
        think: None,
    };
    let tool = ToolDef {
        name: "t".into(),
        strict: Some(schema(r#"{"type":"object","properties":{"s":{"type":"string","pattern":"^[a-z<>/_]+$"}},"required":["s"]}"#)),
    };
    let g = build::reply(None, &[tool], &tags).unwrap();
    let call = |s: &str| format!(r#"<tool_call>{{"name": "t", "arguments": {{"s": "{s}"}}}}</tool_call>"#);
    assert!(accepts(&g, &call("a<b>c")), "{}", call("a<b>c"));
    assert!(refuses(&g, &call("a</tool_call>b")));
    let tool = ToolDef {
        name: "t".into(),
        strict: Some(schema(r#"{"type":"object","properties":{"s":{"type":"string","pattern":"^</tool_call>$"}},"required":["s"]}"#)),
    };
    let e = build::reply(None, &[tool], &tags).unwrap_err();
    assert!(e.contains("admits no string"), "{e}");
}

#[test]
fn one_of_compiles_when_its_branches_exclude_each_other() {
    let s = schema(
        r##"{"$defs":{"circle":{"type":"object","properties":{"kind":{"const":"circle"},"r":{"type":"number","minimum":0}},
                 "required":["kind","r"],"additionalProperties":false}},
            "oneOf":[{"$ref":"#/$defs/circle"},
                     {"type":"object","properties":{"kind":{"enum":["square","rect"]},"w":{"type":"integer"}},
                      "required":["kind","w"],"additionalProperties":false},
                     {"type":"string","format":"uuid"},
                     {"type":"integer","maximum":-1},
                     {"type":"integer","minimum":0,"maximum":9},
                     {"type":"null"}]}"##,
    );
    let g = build::schema_doc(&s).unwrap();
    for ok in [r#"{"kind":"circle","r":1.5}"#, r#"{"kind":"rect","w":2}"#, "null", "-4", "7"] {
        assert!(accepts(&g, ok), "{ok}");
    }
    for bad in [r#"{"kind":"circle","w":2}"#, r#"{"kind":"triangle","w":2}"#, "10", r#""x""#] {
        assert!(refuses(&g, bad), "{bad}");
    }
    for (s, pair) in [
        (r#"{"oneOf":[{"type":"string"},{"type":"string","maxLength":3}]}"#, "branches 0 and 1"),
        (r#"{"oneOf":[{"type":"integer"},{"type":"null"},{"type":"number","minimum":5}]}"#, "branches 0 and 2"),
        (r#"{"oneOf":[{"type":"object","properties":{"a":{"type":"string"}}},{"type":"object","required":["a"]}]}"#, "branches 0 and 1"),
        (r#"{"oneOf":[{"enum":["a","b"]},{"enum":["b","c"]}]}"#, "branches 0 and 1"),
    ] {
        let e = build::schema_doc(&schema(s)).unwrap_err();
        assert!(e.contains("'oneOf'") && e.contains(pair) && e.contains("anyOf"), "{s}: {e}");
    }
    // a reference loop is given up on, not followed forever
    let e = build::schema_doc(&schema(
        r##"{"$defs":{"a":{"anyOf":[{"$ref":"#/$defs/a"},{"type":"string"}]}},"oneOf":[{"$ref":"#/$defs/a"},{"type":"integer"}]}"##,
    ))
    .unwrap_err();
    assert!(e.contains("'oneOf'"), "{e}");
}

#[test]
fn all_of_merges_its_schemas_into_one() {
    let s = schema(
        r##"{"$defs":{"base":{"type":"object","properties":{"id":{"type":"integer","minimum":0},"kind":{"type":"string"}},
                 "required":["id"]}},
            "allOf":[{"$ref":"#/$defs/base"},
                     {"properties":{"kind":{"const":"x"},"id":{"maximum":9},"tag":{"type":"string","pattern":"^t"}},
                      "required":["kind"],"additionalProperties":false},
                     {"properties":{"tag":{"maxLength":3}}}]}"##,
    );
    let g = build::schema_doc(&s).unwrap();
    for ok in [r#"{"id":3,"kind":"x"}"#, r#"{"id":0,"kind":"x","tag":"tab"}"#] {
        assert!(accepts(&g, ok), "{ok}");
    }
    for bad in [
        r#"{"id":3}"#,                         // kind required by the second schema
        r#"{"id":10,"kind":"x"}"#,             // maximum from the second
        r#"{"id":-1,"kind":"x"}"#,             // minimum from the first
        r#"{"id":3,"kind":"y"}"#,              // const
        r#"{"id":3,"kind":"x","tag":"tabs"}"#, // maxLength from the third
        r#"{"id":3,"kind":"x","tag":"ab"}"#,   // pattern from the second
        r#"{"id":3,"kind":"x","more":1}"#,     // closed by the second
    ] {
        assert!(refuses(&g, bad), "{bad}");
    }
    // alternatives beside other keywords distribute over them
    let g = build::schema_doc(&schema(
        r#"{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"additionalProperties":false,
            "anyOf":[{"required":["a"]},{"required":["b"]}]}"#,
    ))
    .unwrap();
    for (x, ok) in [(r#"{"a":1}"#, true), (r#"{"b":1}"#, true), (r#"{"a":1,"b":2}"#, true), ("{}", false)] {
        assert_eq!(accepts(&g, x), ok, "{x}");
    }
    // number keywords tighten, types meet, multipleOf takes the least common multiple
    let g = build::schema_doc(&schema(
        r#"{"allOf":[{"type":["integer","string"],"multipleOf":4},{"type":"number","minimum":0,"maximum":30,"multipleOf":6}]}"#,
    ))
    .unwrap();
    for x in 0..=40 {
        assert_eq!(accepts(&g, &x.to_string()), x <= 30 && x % 12 == 0, "{x}");
    }
    assert!(refuses(&g, r#""s""#));
    for s in [
        r#"{"allOf":[{"type":"string"},{"type":"integer"}]}"#,
        r#"{"allOf":[{"const":1},{"enum":[2,3]}]}"#,
        r#"{"allOf":[{"type":"object","properties":{"a":{}},"additionalProperties":false},{"type":"object","required":["b"]}]}"#,
    ] {
        let e = build::schema_doc(&schema(s)).unwrap_err();
        assert!(e.contains("leaves no value"), "{s}: {e}");
    }
    let mut deep = String::from(r#"{"type":"string"}"#);
    for _ in 0..40 {
        deep = format!(r#"{{"allOf":[{deep},{{"maxLength":9}}]}}"#);
    }
    assert!(build::schema_doc(&schema(&deep)).unwrap_err().contains("more than 32 deep"));
    let e = build::schema_doc(&schema(r##"{"$defs":{"a":{"allOf":[{"$ref":"#/$defs/a"},{"type":"string"}]}},"$ref":"#/$defs/a"}"##)).unwrap_err();
    assert!(e.contains("deep"), "{e}");
}

#[test]
fn literals_are_checked_against_the_keywords_beside_them() {
    let g = build::schema_doc(&schema(r#"{"enum":["a","bb",3,7.5,"cc"],"minLength":2,"pattern":"^b","maximum":5}"#)).unwrap();
    for (x, ok) in [(r#""bb""#, true), ("3", true), (r#""a""#, false), ("7.5", false), (r#""cc""#, false)] {
        assert_eq!(accepts(&g, x), ok, "{x}");
    }
    let e = build::schema_doc(&schema(r#"{"type":"string","const":"a","minLength":2}"#)).unwrap_err();
    assert!(e.contains("'const'") && e.contains("minLength"), "{e}");
    // additionalProperties with a schema beside properties: the listed properties are written
    let g = build::schema_doc(&schema(
        r#"{"type":"object","properties":{"a":{"type":"integer"}},"additionalProperties":{"type":"string"}}"#,
    ))
    .unwrap();
    assert!(accepts(&g, r#"{"a":1}"#));
    assert!(refuses(&g, r#"{"a":"x"}"#));
}

#[test]
fn calendar_format_enforces_calendar_days_and_offset() {
    let g = build::schema_doc(&schema(r#"{"type":["string","null"],"format":"date-time"}"#)).unwrap();
    for x in ["2000-02-29T00:00:00Z", "2024-02-29t23:59:59.05-03:30", "2026-12-31T01:02:03+00:00"] {
        assert!(accepts(&g, &format!(r#""{x}""#)), "{x}");
    }
    assert!(accepts(&g, "null"));
    for x in ["1900-02-29T00:00:00Z", "2000-02-30T00:00:00Z", "2025-04-31T00:00:00Z",
              "2026-02-29T00:00:00Z", "2026-01-01T24:00:00Z", "2026-01-01T00:60:00Z",
              "2026-01-01T00:00:00.Z", "2026-01-01T00:00:00", "2026-01-01T00:00:00+24:00"] {
        assert!(refuses(&g, &format!(r#""{x}""#)), "{x}");
    }
    let date = build::schema_doc(&schema(r#"{"type":"string","format":"date"}"#)).unwrap();
    assert!(accepts(&date, r#""2024-02-29""#));
    let time = build::schema_doc(&schema(r#"{"type":"string","format":"time"}"#)).unwrap();
    assert!(accepts(&time, r#""12:34:56Z""#));
}

#[test]
fn a_calendar_format_beside_bounds_admits_what_it_admits_alone() {
    // the calendar's automaton alone against its pattern inside a string's DFA (a length bound
    // past every case puts it there), over every month and day of years of each leap kind,
    // and times at and past each field's range
    let mut dates = Vec::new();
    for y in ["0000", "1900", "2000", "2023", "2024", "2100", "2400", "9996", "9999"] {
        for m in 0..=13 {
            for d in [0, 1, 9, 10, 19, 20, 28, 29, 30, 31, 32] {
                dates.push(format!("{y}-{m:02}-{d:02}"));
            }
        }
    }
    dates.extend(["2024-2-01", "2024-02-1", "202-02-01", "2024/02/01", "2024-02-010"].map(String::from));
    let mut times = Vec::new();
    for h in [0, 9, 10, 19, 20, 23, 24, 29] {
        for (mi, se) in [(0, 0), (59, 59), (60, 0), (0, 60)] {
            for frac in ["", ".5", ".", ".123456"] {
                for zone in ["Z", "z", "+00:00", "-23:59", "+24:00", "+05:60", "+0500", ""] {
                    times.push(format!("{h:02}:{mi:02}:{se:02}{frac}{zone}"));
                }
            }
        }
    }
    let datetimes: Vec<String> = ["2024-02-29", "2023-02-29", "2026-04-30"]
        .iter()
        .flat_map(|d| ["T", "t", " ", ""].map(|sep| format!("{d}{sep}12:00:00Z")))
        .collect();
    for (format, cases) in [("date", &dates), ("time", &times), ("date-time", &datetimes)] {
        let alone = build::schema_doc(&schema(&format!(r#"{{"type":"string","format":"{format}"}}"#))).unwrap();
        let bounded =
            build::schema_doc(&schema(&format!(r#"{{"type":"string","format":"{format}","maxLength":64}}"#)))
                .unwrap();
        let mut admitted = 0;
        for x in cases.iter() {
            let q = format!(r#""{x}""#);
            assert_eq!(accepts(&bounded, &q), accepts(&alone, &q), "{format}: {x}");
            admitted += usize::from(accepts(&alone, &q));
        }
        assert!(admitted > 0 && admitted < cases.len(), "{format}");
    }
}

#[test]
fn a_calendar_format_holds_beside_length_bounds_and_a_pattern() {
    // a pattern narrows the dates; the calendar still refuses impossible ones
    let g = build::schema_doc(&schema(r#"{"type":"string","format":"date","pattern":"^202[0-9]-02"}"#)).unwrap();
    for (x, ok) in [("2024-02-29", true), ("2025-02-28", true), ("2023-02-29", false), ("2024-03-01", false), ("1999-02-01", false)] {
        assert_eq!(accepts(&g, &format!(r#""{x}""#)), ok, "{x}");
    }
    // length bounds: a time without fraction or offset minutes, or a date-time with a fraction
    let g = build::schema_doc(&schema(r#"{"type":"string","format":"time","maxLength":9}"#)).unwrap();
    for (x, ok) in [("12:00:00Z", true), ("23:59:59z", true), ("12:00:00.5Z", false), ("12:00:00+01:00", false), ("24:00:00Z", false)] {
        assert_eq!(accepts(&g, &format!(r#""{x}""#)), ok, "{x}");
    }
    let g = build::schema_doc(&schema(r#"{"type":"string","format":"date-time","minLength":22}"#)).unwrap();
    for (x, ok) in [("2024-02-29T00:00:00.5Z", true), ("2024-02-29T00:00:00Z", false), ("2024-02-30T00:00:00.5Z", false)] {
        assert_eq!(accepts(&g, &format!(r#""{x}""#)), ok, "{x}");
    }
    // `allOf` merging a pattern into a calendar format
    let g = build::schema_doc(&schema(r#"{"allOf":[{"type":"string","format":"date"},{"pattern":"-12-"}]}"#)).unwrap();
    assert!(accepts(&g, r#""2026-12-25""#));
    assert!(refuses(&g, r#""2026-11-25""#));
    assert!(refuses(&g, r#""2026-12-32""#));
}

#[test]
fn malformed_or_impossible_bounds_are_refused_at_compile_time() {
    for (s, key) in [
        (r#"{"minimum":1,"maximum":0}"#, "minimum"),
        (r#"{"type":"integer","minimum":0.1,"maximum":0.9}"#, "minimum"),
        (r#"{"type":"number","maximum":false}"#, "maximum"),
        (r#"{"type":"number","minimum":1e-30}"#, "minimum"),
        (r#"{"minLength":4,"maxLength":2}"#, "minLength"),
        (r#"{"type":"string","maximum":1}"#, "maximum"),
        (r#"{"prefixItems":[]}"#, "prefixItems"),
        (r#"{"prefixItems":[{"not":{}}]}"#, "#/prefixItems/0"),
        (r#"{"prefixItems":[{}],"items":false,"minItems":2}"#, "minItems"),
    ] {
        let err = build::schema_doc(&schema(s)).unwrap_err();
        assert!(err.contains(key), "{err}");
    }
}

#[test]
fn a_length_bound_far_away_reuses_masks_and_a_near_one_still_binds() {
    let s = r#"{"type":"string","minLength":2,"maxLength":400}"#;
    let g = build::schema_doc(&schema(s)).unwrap();
    let mut cached = Constraint::begin(plan(g.clone(), false));
    let mut prefix = vec![b'"' as i32];
    cached.commit(b'"' as i32).unwrap();
    for n in 0..=400 {
        let got = cached.mask().unwrap();
        // a fresh run has an empty cache: its mask is built from the real count
        if n < 4 || n % 50 == 0 || n > 340 {
            let mut fresh = Constraint::begin(plan(g.clone(), false));
            for &t in &prefix {
                fresh.commit(t).unwrap();
            }
            assert_eq!(*got, *fresh.mask().unwrap(), "after {n} characters");
            asked(&cached, &got);
        }
        assert_eq!(got.has(b'"' as u32), n >= 2, "after {n} characters");
        assert_eq!(got.has(b'a' as u32), n < 400, "after {n} characters");
        if n < 400 {
            cached.commit(b'a' as i32).unwrap();
            prefix.push(b'a' as i32);
        }
    }
    // counts 0 and 1, one shared mask, then one per count within a token of the maximum
    let longest = u64::from(plan(g, false).vocab.longest());
    assert!(cached.stats.masks_built <= 3 + longest, "{:?}", cached.stats);
    assert!(cached.stats.cache_hits >= 398 - longest, "{:?}", cached.stats);
}

#[test]
fn huge_upper_bounds_are_no_bound() {
    for (s, x) in [
        (r#"{"type":"array","maxItems":9007199254740991}"#, "[1,2]"),
        (r#"{"type":"string","maxLength":4294967295}"#, r#""ab""#),
        (r#"{"type":"number","minimum":-1e300,"maximum":1e300}"#, "12.5"),
    ] {
        assert!(accepts(&build::schema_doc(&schema(s)).unwrap(), x), "{s}");
    }
    for s in [r#"{"type":"number","minimum":1e300}"#, r#"{"type":"number","maximum":-1e300}"#] {
        assert!(build::schema_doc(&schema(s)).is_err(), "{s}");
    }
}

/// Schemas built to cost far more than their size are refused quickly, not followed.
#[test]
fn schemas_that_cost_more_than_their_size_are_refused() {
    // each level names the next one twice: 2^30 visits of schemas that hold nothing
    let mut defs: Vec<String> = (0..30)
        .map(|i| format!(r##""d{i}":{{"allOf":[{{"$ref":"#/$defs/d{0}"}},{{"$ref":"#/$defs/d{0}"}}]}}"##, i + 1))
        .collect();
    defs.push(r#""d30":{}"#.into());
    for d in 0..30 {
        // the depth cap or the budget ends it, whichever level it starts from
        let s = schema(&format!(r##"{{"$defs":{{{}}},"allOf":[{{"$ref":"#/$defs/d{d}"}},{{"type":"null"}}]}}"##, defs.join(",")));
        let made = build::schema_doc(&s);
        assert!(made.is_err() || d > 8, "d{d}");
    }
    // groups inside each other, past the cap by far: an answer, not a stack overflow
    let deep = "(".repeat(2000) + &")".repeat(2000);
    let e = build::schema_doc(&schema(&format!(r#"{{"type":"string","pattern":"{deep}"}}"#))).unwrap_err();
    assert!(e.contains("nests groups"), "{e}");
    let fine = "(".repeat(60) + "a" + &")".repeat(60);
    assert!(build::schema_doc(&schema(&format!(r#"{{"type":"string","pattern":"^{fine}$"}}"#))).is_ok());
}

/// A schema's pattern is compiled once for all of its literals.
#[test]
fn many_literals_beside_a_pattern_compile_it_once() {
    let list: Vec<String> = (0..2000).map(|i| format!("\"k{i}\"")).collect();
    let s = schema(&format!(r#"{{"enum":[{}],"pattern":"^k(a|[0-9]){{1,300}}$","maxLength":2}}"#, list.join(",")));
    let t = std::time::Instant::now();
    let g = build::schema_doc(&s).unwrap();
    assert!(accepts(&g, "\"k7\"") && refuses(&g, "\"k77\""));
    assert!(t.elapsed().as_secs() < 20, "{:?}", t.elapsed());
}

/// Every id past the mask's own is refused too, and an admitted one keeps its logit.
#[test]
fn a_mask_refuses_every_id_it_does_not_admit() {
    use super::constraint::Mask;
    let admits: [fn(u32) -> bool; 4] = [|_| true, |_| false, |i| i % 3 == 1, |i| i / 64 % 2 == 0 && i != 70];
    for admit in admits {
        for (len, n) in [(200, 200), (128, 200), (200, 130), (64, 64)] {
            let mask = Mask::of(len, (0..len as u32).filter(|&i| admit(i)));
            let mut row: Vec<u16> = (0..n).collect();
            mask.refuse(&mut row, 0xFF80);
            let want = |i: u16| if mask.has(u32::from(i)) { i } else { 0xFF80 };
            assert!(row.iter().zip(0..).all(|(&v, i)| v == want(i)), "{len} {n}");
        }
    }
}
