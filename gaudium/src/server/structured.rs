//! Request fields of structured output, parsed into the reply grammar (`crate::grammar`):
//!
//! - chat `response_format`: `{"type": "text"}` (nothing to hold), `{"type": "json_object"}`
//!   (any JSON object), `{"type": "json_schema", "json_schema": {"name", "schema", "strict"}}`;
//! - a function tool with `"strict": true`: the arguments of a call to it follow its
//!   `parameters` (Messages `strict` tools arrive here through `anthropic::translate`, and
//!   `output_config.format` as a `json_schema` response format).
//!
//! A schema outside the supported subset is refused with the keyword's name (the caller answers
//! 400). Whether the model's engine may take a constrained request is the verified
//! `pen_path_allowed` of `gram_host_pick`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use super::chat::ChatPrompt;
use super::outparse::{CallStyle, OutputFormat};
use crate::grammar::build::{self, Answer, CallForm, CallTags, ToolDef};
use crate::grammar::constraint::Plan;
use crate::grammar::vocab::TokenTable;
use crate::grammar::{Pat, Work, MAX_WORK};
use crate::json::JsonValue;
use crate::tokenizer::Tokenizer;

/// What a request asks its reply to hold to.
#[derive(Debug, Clone)]
pub struct Request {
    pub answer: Option<Answer>,
    /// The tools the reply may call (strict ones with their schema).
    pub tools: Vec<ToolDef>,
    pub label: String,
}

/// Reads `response_format` and the strict tools of a rendered request; `None`: the reply is
/// not constrained.
pub fn request(val: &JsonValue, prompt: &ChatPrompt) -> Result<Option<Request>, String> {
    let mut label = Vec::new();
    let answer = match val.get("response_format") {
        None | Some(JsonValue::Null) => None,
        Some(rf @ JsonValue::Object(_)) => match rf.get("type").and_then(JsonValue::as_str) {
            Some("text") => None,
            Some("json_object") => {
                label.push("response_format json_object".to_string());
                Some(Answer::JsonObject)
            }
            Some("json_schema") => {
                let Some(js) = rf.get("json_schema").filter(|j| j.as_object().is_some()) else {
                    return Err("response_format: 'json_schema' must be an object {\"name\", \"schema\", \"strict\"}".into());
                };
                let schema = match js.get("schema") {
                    Some(s @ (JsonValue::Object(_) | JsonValue::Bool(true))) => s.clone(),
                    None => JsonValue::Bool(true),
                    Some(_) => {
                        return Err("response_format.json_schema.schema must be a JSON schema object".into())
                    }
                };
                let name = js.get("name").and_then(JsonValue::as_str).unwrap_or("");
                label.push(if name.is_empty() {
                    "response_format json_schema".to_string()
                } else {
                    format!("response_format json_schema '{name}'")
                });
                Some(Answer::Schema(schema))
            }
            Some(other) => {
                return Err(format!(
                    "response_format.type '{other}' is not supported (text, json_object or json_schema)"
                ))
            }
            None => return Err("response_format: 'type' is required".into()),
        },
        Some(_) => return Err("response_format must be an object".into()),
    };
    let (tools, strict) = tools_of(prompt);
    if strict > 0 {
        label.push(format!("strict tools ({strict})"));
    }
    if answer.is_none() && strict == 0 {
        return Ok(None);
    }
    if prompt.continue_final {
        return Err(
            "structured output (response_format or strict tools) can not continue a prefilled assistant message"
                .into(),
        );
    }
    Ok(Some(Request {
        answer,
        tools,
        label: label.join(", "),
    }))
}

/// [`request`], and where the prompt ends in the bare opening of a call that any offered function may
/// follow (`tool_choice: "required"`) in a form that writes the name as plain text: a model that always
/// reasons would write its thoughts there, so the reply is held to one of the names.
// TODO(rusty-bends-overhaul): a call opened without a name continues with the name of an offered tool.
pub fn request_for(val: &JsonValue, prompt: &ChatPrompt, format: &OutputFormat) -> Result<Option<Request>, String> {
    let asked = request(val, prompt)?;
    let unnamed = format.style == CallStyle::MistralArgs && !prompt.forced_prefix.is_empty() && prompt.forced_prefix == format.tool_open;
    if asked.is_some() || !unnamed {
        return Ok(asked);
    }
    let (tools, _) = tools_of(prompt);
    Ok((!tools.is_empty()).then(|| Request { answer: None, tools, label: "tool_choice required".into() }))
}

/// The functions a rendered request offers, each name once, and how many of them are strict.
fn tools_of(prompt: &ChatPrompt) -> (Vec<ToolDef>, usize) {
    let mut tools = Vec::new();
    let mut strict = 0;
    for t in prompt
        .tools
        .as_ref()
        .and_then(JsonValue::as_array)
        .unwrap_or(&[])
    {
        let f = t.get("function").unwrap_or(t);
        let Some(name) = f.get("name").and_then(JsonValue::as_str) else {
            continue;
        };
        let is_strict = f.get("strict").and_then(JsonValue::as_bool) == Some(true);
        let schema = is_strict.then(|| {
            f.get("parameters").cloned().unwrap_or_else(|| {
                JsonValue::Object(vec![("type".into(), JsonValue::Str("object".into()))])
            })
        });
        strict += usize::from(is_strict);
        if !tools.iter().any(|x: &ToolDef| x.name == name) {
            tools.push(ToolDef {
                name: name.to_string(),
                strict: schema,
            });
        }
    }
    (tools, strict)
}

/// The grammar of `req` for a model whose replies have the form `format`, started where the
/// rendered prompt leaves the reply (in the reasoning, or after a forced call's opening).
///
/// `reasoning_in_content`: the reply parser does not split the reasoning off
/// (`reasoning_format: "none"`), so any reasoning would stay in the content, ahead of the
/// answer the format holds. The reply is then not offered a reasoning block, and a prompt that
/// starts the reply inside one is refused.
pub fn plan(
    req: &Request,
    prompt: &ChatPrompt,
    format: &OutputFormat,
    vocab: Arc<TokenTable>,
    reasoning_in_content: bool,
) -> Result<Arc<Plan>, String> {
    if reasoning_in_content && prompt.reasoning_open {
        return Err(format!(
            "{}: reasoning_format 'none' keeps the model's reasoning in the content, where it would not follow the reply's format; send reasoning_format 'auto', or turn reasoning off",
            req.label
        ));
    }
    let form = match format.style {
        CallStyle::Params => CallForm::Params,
        CallStyle::Json => CallForm::Json,
        CallStyle::MuseGlimmer => CallForm::Atem,
        CallStyle::Call => CallForm::Bare,
        CallStyle::Blocks => CallForm::JsonArgs,
        CallStyle::MistralArgs => CallForm::Args,
    };
    if matches!(form, CallForm::Atem | CallForm::JsonArgs) && req.answer.is_some() && !req.tools.is_empty() {
        // the answer is held from the reply's first byte, where a call would need its message
        // header, or the tool's name, first (`OutputParser::begin_answer`)
        return Err(format!(
            "{}: this model's reply can be held to a JSON answer or to its tool calls, not to both in one request (send the tools without response_format, or response_format without tools)",
            req.label
        ));
    }
    let tags = CallTags {
        // an ATEM call opens at each invoke: the parser reads one wherever a tool message holds
        // it, with or without the `<atem:function_calls>` wrapper
        open: match form {
            CallForm::Atem => build::ATEM_INVOKE.to_string(),
            CallForm::Params
            | CallForm::Json
            | CallForm::JsonArgs
            | CallForm::Bare
            | CallForm::Args => format.tool_open.clone(),
        },
        close: format.tool_close.clone(),
        form,
        quotes: (format.str_open.clone(), format.str_close.clone()),
        think: (!reasoning_in_content && offers_reasoning(prompt, format))
            .then(|| (format.think_open.clone(), format.think_close.clone())),
    };
    let grammar = build::reply(req.answer.as_ref(), &req.tools, &tags)?;
    let mut w = Work::new(MAX_WORK);
    let start = grammar
        .start_in(&mut w)
        .and_then(|c| grammar.step_bytes_in(&c, prompt.forced_prefix.as_bytes(), &mut w));
    if w.exhausted() {
        return Err(format!("{}: the reply's format takes too many automaton steps to start", req.label));
    }
    let start = start.ok_or_else(|| {
        format!(
            "{}: the forced tool call's opening does not fit the reply's format",
            req.label
        )
    })?;
    Ok(Arc::new(Plan::new(
        grammar,
        vocab,
        prompt
            .reasoning_open
            .then(|| Pat::new(format.think_close.as_bytes())),
        start,
        req.label.clone(),
    )))
}

/// The reply may open the model's reasoning itself: reasoning is on, the prompt neither opened
/// it (the reply then starts inside it) nor closed it (some templates render an empty block when
/// it is off), and no forced call's opening starts the reply.
// TODO(rusty-bends-overhaul): a held reply with reasoning off starts with the answer's grammar.
fn offers_reasoning(prompt: &ChatPrompt, format: &OutputFormat) -> bool {
    let close = format.think_close.trim();
    // Glimmer's channel headers are outside the JSON answer grammar.
    format.style != CallStyle::MuseGlimmer
        && !prompt.reasoning_open
        && !prompt.reasoning_off
        && prompt.forced_prefix.is_empty()
        && !close.is_empty()
        && !prompt.text.trim_end().ends_with(close)
}

/// The grammar's view of a model's vocabulary, built once per model (and end-token set).
pub fn table(
    model: &str,
    tok: &Tokenizer,
    vocab: u64,
    end_ids: &[i32],
    format: &OutputFormat,
) -> Arc<TokenTable> {
    type Tables = Mutex<HashMap<(String, u64, Vec<i32>), Arc<TokenTable>>>;
    static TABLES: OnceLock<Tables> = OnceLock::new();
    let key = (model.to_string(), vocab, end_ids.to_vec());
    let tables = TABLES.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(t) = tables.lock().unwrap().get(&key) {
        return Arc::clone(t);
    }
    let t = Arc::new(TokenTable::from_tokenizer(tok, vocab, end_ids, |s| {
        format.is_marker_piece(s)
    }));
    tables.lock().unwrap().insert(key, Arc::clone(&t));
    t
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse_json;

    fn prompt(tools: Option<&str>) -> ChatPrompt {
        ChatPrompt {
            text: String::new(),
            reasoning_open: false,
            reasoning_off: false,
            tools: tools.map(|t| parse_json(t).unwrap()),
            forced_prefix: String::new(),
            single_call: false,
            continue_final: false,
            ignored: Vec::new(),
            media: Vec::new(),
            segments: None,
            typed: None,
        }
    }

    fn req(body: &str, tools: Option<&str>) -> Result<Option<Request>, String> {
        request(&parse_json(body).unwrap(), &prompt(tools))
    }

    #[test]
    fn response_formats_are_read() {
        assert!(req(r#"{}"#, None).unwrap().is_none());
        assert!(req(r#"{"response_format":{"type":"text"}}"#, None).unwrap().is_none());
        let r = req(r#"{"response_format":{"type":"json_object"}}"#, None).unwrap().unwrap();
        assert!(matches!(r.answer, Some(Answer::JsonObject)));
        let r = req(
            r#"{"response_format":{"type":"json_schema","json_schema":{"name":"x","strict":true,"schema":{"type":"object"}}}}"#,
            None,
        )
        .unwrap()
        .unwrap();
        assert!(matches!(r.answer, Some(Answer::Schema(_))));
        assert_eq!(r.label, "response_format json_schema 'x'");
        for bad in [
            r#"{"response_format":"json"}"#,
            r#"{"response_format":{"type":"grammar"}}"#,
            r#"{"response_format":{"type":"json_schema"}}"#,
            r#"{"response_format":{"type":"json_schema","json_schema":{"schema":3}}}"#,
        ] {
            assert!(req(bad, None).is_err(), "{bad}");
        }
    }

    #[test]
    fn strict_tools_are_read_and_plain_tools_join_them() {
        let tools = r#"[{"type":"function","function":{"name":"a","strict":true,"parameters":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}}},
                        {"type":"function","function":{"name":"b","parameters":{"type":"object"}}}]"#;
        let r = req("{}", Some(tools)).unwrap().unwrap();
        assert!(r.answer.is_none());
        assert_eq!(r.tools.len(), 2);
        assert!(r.tools[0].strict.is_some() && r.tools[1].strict.is_none());
        assert_eq!(r.label, "strict tools (1)");
        // no strict tool and no format: nothing to hold
        let plain = r#"[{"type":"function","function":{"name":"b"}}]"#;
        assert!(req("{}", Some(plain)).unwrap().is_none());
    }

    #[test]
    fn a_prefilled_reply_is_refused() {
        let mut p = prompt(None);
        p.continue_final = true;
        let body = parse_json(r#"{"response_format":{"type":"json_object"}}"#).unwrap();
        assert!(request(&body, &p).is_err());
    }

    #[test]
    fn a_forced_call_starts_the_grammar_inside_it() {
        use crate::grammar::constraint::Constraint;
        use crate::grammar::vocab::Kind;
        let tools = r#"[{"type":"function","function":{"name":"get","strict":true,"parameters":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}}}]"#;
        let mut p = prompt(Some(tools));
        let f = OutputFormat::default();
        p.forced_prefix = f.forced_prefix("get");
        let r = request(&parse_json("{}").unwrap(), &p).unwrap().unwrap();
        let bytes: Vec<Vec<u8>> = (0u8..128).map(|b| vec![b]).collect();
        let kinds = vec![Kind::Text; 128];
        let plan = plan(&r, &p, &f, Arc::new(TokenTable::new(bytes, kinds)), false).unwrap();
        let mut c = Constraint::begin(plan);
        for b in "<parameter=n>\n7\n</parameter>\n</function>\n</tool_call>".bytes() {
            assert!(c.mask().unwrap().has(b as u32), "{}", b as char);
            c.commit(b as i32).unwrap();
        }
        assert!(c.complete());
        // the call's name is already written: no other parameter opens
        let mut c = Constraint::begin(Arc::clone(&c_plan(&r, &p, &f)));
        for b in "<parameter=m".bytes() {
            if c.commit(b as i32).is_err() {
                return;
            }
        }
        panic!("an unknown parameter was admitted");
    }

    fn c_plan(r: &Request, p: &ChatPrompt, f: &OutputFormat) -> Arc<Plan> {
        use crate::grammar::vocab::Kind;
        let bytes: Vec<Vec<u8>> = (0u8..128).map(|b| vec![b]).collect();
        plan(r, p, f, Arc::new(TokenTable::new(bytes, vec![Kind::Text; 128])), false).unwrap()
    }

    #[test]
    fn reasoning_is_offered_only_where_the_prompt_left_it_open() {
        let f = OutputFormat::default();
        let mut p = prompt(None);
        p.text = "<|im_start|>assistant\n".into();
        assert!(offers_reasoning(&p, &f));
        // reasoning turned off: the template closed an empty block
        p.text = "<|im_start|>assistant\n<think>\n\n</think>\n\n".into();
        assert!(!offers_reasoning(&p, &f));
        // the prompt opened it: the reply starts inside it (the verified reasoning phase)
        p.text = "<|im_start|>assistant\n<think>\n".into();
        p.reasoning_open = true;
        assert!(!offers_reasoning(&p, &f));
        // reasoning is off, and the template says so without an empty block
        p.text = "<|im_start|>assistant\n".into();
        p.reasoning_open = false;
        p.reasoning_off = true;
        assert!(!offers_reasoning(&p, &f));
    }

    /// `reasoning_format: "none"` leaves the reasoning in the content, where it would stand
    /// before the answer: the reply is then not offered a reasoning block, and a prompt that
    /// starts the reply inside one is refused.
    #[test]
    fn reasoning_kept_in_the_content_is_never_offered_or_started_in() {
        use crate::grammar::vocab::Kind;
        let f = OutputFormat::default();
        let body = parse_json(r#"{"response_format":{"type":"json_object"}}"#).unwrap();
        let mut p = prompt(None);
        p.text = "<|im_start|>assistant\n".into();
        let r = request(&body, &p).unwrap().unwrap();
        let t = || Arc::new(TokenTable::new((0u8..128).map(|b| vec![b]).collect(), vec![Kind::Text; 128]));
        let opens = |plan: &Plan| {
            let g = &plan.grammar;
            g.start().and_then(|c| g.step_bytes(&c, f.think_open.as_bytes())).is_some()
        };
        assert!(opens(&plan(&r, &p, &f, t(), false).unwrap()));
        assert!(!opens(&plan(&r, &p, &f, t(), true).unwrap()));
        p.text.push_str("<think>\n");
        p.reasoning_open = true;
        assert!(plan(&r, &p, &f, t(), false).is_ok());
        let e = plan(&r, &p, &f, t(), true).unwrap_err();
        assert!(e.contains("reasoning_format 'none'"), "{e}");
    }

    /// For replies the grammar accepts (random walks over adversarial pieces: tags inside
    /// strings, escapes, numbers at the exponent limit), what the reply parser extracts is valid:
    /// every call's arguments against its tool's schema, and an answer without calls against the
    /// answer's schema. Text is fed in random splits, as a stream would be.
    #[test]
    fn what_the_parser_extracts_from_an_accepted_reply_is_valid() {
        use super::super::outparse::OutputParser;
        use crate::grammar::tests::validates;
        let answer = r#"{"type":"object","properties":{"a":{"type":"string"},"k":{"type":"array","items":{"type":"number"},"maxItems":3},
            "m":{"type":"object","additionalProperties":{"type":"string"}}},"required":["a"],"additionalProperties":false}"#;
        let get = r#"{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"],"additionalProperties":false}"#;
        let put = r#"{"type":"object","properties":{"o":{"type":"object","properties":{"body":{"type":"string"}},"additionalProperties":false},
            "s":{"type":"string"},"x":{"type":"number"}},"required":["o"],"additionalProperties":false}"#;
        let tools = format!(
            r#"[{{"type":"function","function":{{"name":"get","strict":true,"parameters":{get}}}}},
                {{"type":"function","function":{{"name":"put","strict":true,"parameters":{put}}}}}]"#
        );
        let p = prompt(Some(&tools));
        let body = parse_json(&format!(
            r#"{{"response_format":{{"type":"json_schema","json_schema":{{"name":"r","schema":{answer}}}}}}}"#
        ))
        .unwrap();
        let r = request(&body, &p).unwrap().unwrap();
        let f = OutputFormat::default();
        let plan = c_plan(&r, &p, &f);
        let g = &plan.grammar;
        let answer = parse_json(answer).unwrap();
        let schemas = [("get", parse_json(get).unwrap()), ("put", parse_json(put).unwrap())];
        let pieces: &[&str] = &[
            "{", "}", "[", "]", "\"", ",", ":", " ", "\n", "\\", "\\n", "\\u003c", "a", "b", "k", "m",
            "o", "n", "s", "x", "body", "0", "1", "7", "-", ".", "e", "9", "<", ">", "/", "_",
            "<tool_call>", "</tool_call>", "<tool_call>\n<function=get>\n", "<tool_call>\n<function=put>\n",
            "<function=get>", "<parameter=n>\n", "<parameter=o>\n", "<parameter=s>\n", "<parameter=x>\n",
            "\n</parameter>\n", "</parameter>", "</function>", "</function>\n</tool_call>", "<think>\n",
            "</think>\n\n", "tool_call", "parameter", "function", "\"a\"", "\"k\"", "\"m\"", "\"body\"",
            "true", "null", "1e99", "99",
        ];
        let closing: &[&str] = &[
            "\"", "}", "]", "\n</parameter>\n", "</function>\n</tool_call>", "</think>\n\n", "0", "\n",
        ];
        let mut seed = 0x2545f4914f6cdd1du64;
        let mut rnd = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let (mut docs, mut with_calls) = (0, 0);
        for _ in 0..1500 {
            let mut cur = g.start().unwrap();
            let mut text = String::new();
            let done = loop {
                let late = text.len() > 60 + rnd(200) as usize;
                let pool = if late { closing } else { pieces };
                let ok: Vec<&str> = pool
                    .iter()
                    .copied()
                    .filter(|x| g.step_bytes(&cur, x.as_bytes()).is_some())
                    .collect();
                if g.complete(&cur) && (ok.is_empty() || rnd(6) == 0) {
                    break true;
                }
                if text.len() > 600 {
                    break false;
                }
                let pick = if ok.is_empty() {
                    // past the closing set: any admitted piece
                    match pieces.iter().find(|x| g.step_bytes(&cur, x.as_bytes()).is_some()) {
                        Some(x) => *x,
                        None => break false,
                    }
                } else {
                    ok[rnd(ok.len() as u64) as usize]
                };
                cur = g.step_bytes(&cur, pick.as_bytes()).unwrap();
                text.push_str(pick);
            };
            if !done {
                continue;
            }
            let mut parser = OutputParser::new(false, true, p.tools.clone(), Vec::new(), f.clone());
            let mut at = 0;
            while at < text.len() {
                let mut end = (at + 1 + rnd(12) as usize).min(text.len());
                while !text.is_char_boundary(end) {
                    end += 1;
                }
                parser.feed(&text[at..end]);
                at = end;
            }
            parser.finish();
            let calls = parser.tool_calls();
            if calls.is_empty() {
                let v = parse_json(parser.content().trim())
                    .unwrap_or_else(|e| panic!("accepted answer does not parse ({e}): {text:?}"));
                assert!(validates(&answer, &v, &answer), "answer off its schema: {text:?}");
                docs += 1;
            } else {
                assert!(parser.content().trim().is_empty(), "content beside calls: {text:?}");
                for c in calls {
                    let (_, s) = schemas
                        .iter()
                        .find(|(n, _)| *n == c.name)
                        .unwrap_or_else(|| panic!("call to '{}' extracted from {text:?}", c.name));
                    let args = parse_json(&c.arguments)
                        .unwrap_or_else(|e| panic!("arguments {:?} do not parse ({e}): {text:?}", c.arguments));
                    assert!(validates(s, &args, s), "arguments {} off the schema of '{}': {text:?}", c.arguments, c.name);
                }
                with_calls += 1;
            }
        }
        assert!(docs >= 30 && with_calls >= 30, "walks reached {docs} answers and {with_calls} call replies");
        // the review's reply, accepted before the fix
        let smuggled = r#"{"a":"<tool_call><function=get><parameter=n>not a number</parameter></function></tool_call>"}"#;
        assert!(g.start().and_then(|c| g.step_bytes(&c, smuggled.as_bytes())).is_none());
    }

    // ---- Muse Glimmer: the ATEM call form ----

    /// The Muse Glimmer reply form, as the template detection gives it.
    fn glimmer() -> OutputFormat {
        let (f, warn) = OutputFormat::detect(None, "<|start|>assistant to=self<|message|><atem:function_calls>");
        assert!(warn.is_none() && f.style == CallStyle::MuseGlimmer);
        f
    }

    const MG_TOOLS: &str = r#"[{"type":"function","function":{"name":"get_weather","strict":true,"parameters":{"type":"object",
        "properties":{"city":{"type":"string"},"days":{"type":"integer","minimum":1},"units":{"type":"string","enum":["c","f"]},
            "opts":{"type":"object","properties":{"hourly":{"type":"boolean"}},"required":["hourly"],"additionalProperties":false},
            "tags":{"type":"array","items":{"type":"string"}},"note":{"type":["string","null"]}},
        "required":["city","days"],"additionalProperties":false}}},
        {"type":"function","function":{"name":"a&b","parameters":{"type":"object"}}}]"#;

    /// Steps `text` through `c` byte by byte; `Err(i)`: the byte at `i` was refused.
    fn mg_feed(c: &mut crate::grammar::constraint::Constraint, text: &str) -> Result<(), usize> {
        for (i, b) in text.bytes().enumerate() {
            if !c.mask().unwrap().has(u32::from(b)) || c.commit(i32::from(b)).is_err() {
                return Err(i);
            }
        }
        Ok(())
    }

    fn mg_parse(p: &ChatPrompt, f: &OutputFormat, text: &str) -> super::super::outparse::OutputParser {
        let mut parser = super::super::outparse::OutputParser::new(false, true, p.tools.clone(), Vec::new(), f.clone());
        for chunk in text.as_bytes().chunks(5) {
            parser.feed(std::str::from_utf8(chunk).unwrap());
        }
        parser.finish();
        parser
    }

    /// A strict tool on Muse Glimmer: the reply's reasoning, commentary and headers are free; every
    /// `<atem:invoke` is a call held to its tool's schema, which the model's parser reads back.
    #[test]
    fn glimmer_strict_tools_hold_their_atem_calls() {
        use crate::grammar::constraint::Constraint;
        let f = glimmer();
        let p = prompt(Some(MG_TOOLS));
        let r = request(&parse_json("{}").unwrap(), &p).unwrap().unwrap();
        let plan = c_plan(&r, &p, &f);
        let call = "<atem:invoke name=\"get_weather\">\n\
<atem:parameter name=\"city\">  New York \n</atem:parameter>\n\
<atem:parameter name=\"days\">3</atem:parameter>\n\
<atem:parameter name=\"units\">f</atem:parameter>\n\
<atem:parameter name=\"opts\">{\"hourly\": true}</atem:parameter>\n\
<atem:parameter name=\"tags\">[\"a\", \"b<c\"]</atem:parameter>\n\
<atem:parameter name=\"note\">null</atem:parameter>\n\
</atem:invoke>";
        let reply = format!(
            " to=self<|message|>Look it up.<|eom|><|start|>assistant to=commentary<|message|>Checking.<|eom|>\
<|start|>assistant to=get_weather<|message|><atem:function_calls>\n{call}\n</atem:function_calls><|eom|>\
<|start|>assistant to=a&b<|message|><atem:function_calls>\n<atem:invoke name=\"a&amp;b\">\n\
<atem:parameter name=\"x\">anything</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>"
        );
        let mut c = Constraint::begin(Arc::clone(&plan));
        assert_eq!(mg_feed(&mut c, &reply), Ok(()));
        assert!(c.complete());
        let parser = mg_parse(&p, &f, &reply);
        let calls = parser.tool_calls();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_weather");
        // the parser reads a string-or-null parameter verbatim, so `null` there is a string
        assert_eq!(
            calls[0].arguments,
            r#"{"city":"  New York \n","days":3,"units":"f","opts":{"hourly":true},"tags":["a","b<c"],"note":"null"}"#
        );
        assert_eq!((calls[1].name.as_str(), calls[1].arguments.as_str()), ("a&b", r#"{"x":"anything"}"#));
        assert_eq!((parser.reasoning(), parser.content()), ("Look it up.", "Checking."));

        // calls off the schema stop at the byte that leaves it
        let head = "<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">x</atem:parameter>\n";
        for (bad, at) in [
            ("<atem:parameter name=\"days\">\"3\"", "\""),
            ("<atem:parameter name=\"days\">0", "0"),
            ("<atem:parameter name=\"days\">2</atem:parameter>\n<atem:parameter name=\"units\">k", "k"),
            ("<atem:parameter name=\"zone\">", "z"),
            ("</atem:invoke>", "/"),
            ("<atem:parameter name=\"days\">2</atem:parameter>\n<atem:parameter name=\"opts\">{}", "}"),
        ] {
            let mut c = Constraint::begin(Arc::clone(&plan));
            let text = format!("{head}{bad}");
            let i = mg_feed(&mut c, &text).expect_err(&text);
            assert_eq!(&text[i..i + 1], at, "{text}");
        }
        // an unknown tool, a name written unescaped, and a channel marker or the call's end
        // inside a string value
        for bad in [
            "<atem:invoke name=\"set_weather\"",
            "<atem:invoke name=\"a&b\"",
            "<atem:invoke  name=\"get_weather\"",
            "<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">x<|eom|>",
            "<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">x</atem:invoke>",
        ] {
            let mut c = Constraint::begin(Arc::clone(&plan));
            assert!(mg_feed(&mut c, bad).is_err(), "{bad}");
        }
        // a call left open does not end the reply
        let mut c = Constraint::begin(Arc::clone(&plan));
        assert_eq!(mg_feed(&mut c, head), Ok(()));
        assert!(!c.complete());
    }

    #[test]
    fn a_forced_glimmer_call_starts_inside_its_invoke_and_answer_beside_tools_is_refused() {
        use crate::grammar::constraint::Constraint;
        let f = glimmer();
        let mut p = prompt(Some(MG_TOOLS));
        p.forced_prefix = f.forced_prefix("get_weather");
        let r = request(&parse_json("{}").unwrap(), &p).unwrap().unwrap();
        let mut c = Constraint::begin(c_plan(&r, &p, &f));
        let rest = "<atem:parameter name=\"city\">Oslo</atem:parameter>\n<atem:parameter name=\"days\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
        assert_eq!(mg_feed(&mut c, rest), Ok(()));
        assert!(c.complete());
        let parser = mg_parse(&p, &f, &format!("{}{rest}", p.forced_prefix));
        assert_eq!(parser.tool_calls()[0].arguments, r#"{"city":"Oslo","days":2}"#);

        let p = prompt(Some(MG_TOOLS));
        let body = parse_json(r#"{"response_format":{"type":"json_object"}}"#).unwrap();
        let r = request(&body, &p).unwrap().unwrap();
        let t = Arc::new(TokenTable::new(vec![b"a".to_vec()], vec![crate::grammar::vocab::Kind::Text]));
        let e = plan(&r, &p, &f, t, false).unwrap_err();
        assert!(e.contains("not to both"), "{e}");
        // the answer alone is held as before
        let r = request(&body, &prompt(None)).unwrap().unwrap();
        assert!(plan(&r, &prompt(None), &f, Arc::new(TokenTable::new(vec![b"a".to_vec()], vec![crate::grammar::vocab::Kind::Text])), false).is_ok());
    }

    /// `tool_choice: "required"` without a name leaves the prompt at the call's opening tag: a model that
    /// always reasons is held to an offered name there, and nothing else about the request changes.
    #[test]
    fn a_required_call_of_a_reasoning_model_starts_with_an_offered_name() {
        use crate::grammar::constraint::Constraint;
        let tools = r#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}},
            {"type":"function","function":{"name":"get_time"}}]"#;
        let f = OutputFormat::mistral_v15();
        let body = parse_json("{}").unwrap();
        let mut p = prompt(Some(tools));
        // free to answer, or forced to a function by its name: not held
        assert!(request_for(&body, &p, &f).unwrap().is_none());
        p.forced_prefix = f.forced_prefix("get_time");
        assert!(request_for(&body, &p, &f).unwrap().is_none());

        p.forced_prefix = f.forced_prefix("");
        let r = request_for(&body, &p, &f).unwrap().unwrap();
        assert_eq!(r.label, "tool_choice required");
        let held = c_plan(&r, &p, &f);
        for bad in ["I should", "[THINK]", "get_x", " ", "get_time{"] {
            assert!(mg_feed(&mut Constraint::begin(Arc::clone(&held)), bad).is_err(), "{bad}");
        }
        let mut c = Constraint::begin(Arc::clone(&held));
        assert!(!c.complete());
        let rest = r#"get_weather[ARGS]{"city":"Paris"}"#;
        assert_eq!(mg_feed(&mut c, rest), Ok(()));
        assert!(c.complete());
        let read = mg_parse(&p, &f, &format!("{}{rest}", p.forced_prefix));
        assert_eq!(read.tool_calls()[0].name, "get_weather");
        // a form whose forced opening leads into the name by itself stays as it is
        let json = OutputFormat::default();
        p.forced_prefix = json.forced_prefix("");
        assert!(request_for(&body, &p, &json).unwrap().is_none());
    }

    /// Strict tools on the forms with a call of their own: Gemma 4 (bare keys, tagged strings) and
    /// Inkling 2 (JSON in a typed block). The parser reads back what the grammar admits, a call off
    /// its schema stops at the byte that leaves it, and a forced call goes on from its opening.
    #[test]
    fn gemma_and_inkling_strict_tools_hold_their_calls() {
        use crate::grammar::constraint::Constraint;
        let tools = r#"[{"type":"function","function":{"name":"get_weather","strict":true,"parameters":{"type":"object",
            "properties":{"city":{"type":"string"},"days":{"type":"integer","minimum":1},
                "opts":{"type":"object","properties":{"at":{"type":"array","items":{"type":"string"}},"hourly":{"type":"boolean"}},"required":["hourly"],"additionalProperties":false},
                "units":{"type":"string","enum":["c","f"]}},
            "required":["city","days"],"additionalProperties":false}}},
            {"type":"function","function":{"name":"free","parameters":{"type":"object"}}}]"#;
        let cfg = r#"{"response_template":{"fields":{"tool_calls":{"open_pattern":"<\\|tool_call>call:(?P<name>\\w+)","close":"<tool_call|>",
            "content":"json","content_args":{"string_delims":[["<|\"|>","<|\"|>"]],"unquoted_keys":true}}}}}"#;
        let (gemma, _) = OutputFormat::detect(Some(&parse_json(cfg).unwrap()), "");
        assert_eq!((gemma.style, gemma.tool_open.as_str(), gemma.str_open.as_str()), (CallStyle::Call, "<|tool_call>call:", "<|\"|>"));
        let (blocks, _) = OutputFormat::detect(None, "<|message_model|><|content_text|><|end_message|><|content_invoke_tool_json|>");
        assert_eq!(blocks.style, CallStyle::Blocks);
        let args = r#"{"city":"New \"York\"","days":3,"opts":{"at":["a","b"],"hourly":true},"units":"f"}"#;
        // (what a call is written as, then what may not follow `head`, and the byte refused)
        let cases = [
            (
                &gemma,
                "<|tool_call>call:get_weather{",
                "city:<|\"|>New \"York\"<|\"|>,days:3,opts:{at:[<|\"|>a<|\"|>,<|\"|>b<|\"|>],hourly:true},units:<|\"|>f<|\"|>}<tool_call|>",
                "<|tool_call>call:free{x:<|\"|>y<|\"|>}<tool_call|>",
                vec![("city:x", "x"), ("days:3", "d"), ("city:<|\"|>x<|\"|>,days:0", "0"), ("city:<|\"|>x<|\"|>}", "}"), ("zone:", "z"),
                    ("city:<|\"|>x<|\"|>,days:3,units:<|\"|>k", "k")],
            ),
            (
                &blocks,
                "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":",
                r#"{"city":"New \"York\"","days":3,"opts":{"at":["a","b"],"hourly":true},"units":"f"}}<|end_message|>"#,
                "<|message_model|>free<|content_invoke_tool_json|>{\"name\":\"free\",\"args\":{\"x\":\"y\"}}<|end_message|>",
                vec![("{\"city\":x", "x"), ("{\"city\":\"x\",\"days\":0", "0"), ("{\"city\":\"x\"}", "}"), ("{\"zone", "z")],
            ),
        ];
        for (f, head, rest, free, bad) in cases {
            let p = prompt(Some(tools));
            let r = request(&parse_json("{}").unwrap(), &p).unwrap().unwrap();
            let held = c_plan(&r, &p, f);
            let reply = format!("{head}{rest}{free}");
            let mut c = Constraint::begin(Arc::clone(&held));
            assert_eq!(mg_feed(&mut c, &reply).map_err(|i| &reply[..=i]), Ok(()));
            assert!(c.complete());
            let read = mg_parse(&p, f, &reply);
            let calls: Vec<_> = read.tool_calls().iter().map(|c| (c.name.as_str(), parse_json(&c.arguments).unwrap())).collect();
            assert_eq!(calls, [("get_weather", parse_json(args).unwrap()), ("free", parse_json(r#"{"x":"y"}"#).unwrap())]);
            assert_eq!(read.content(), "");
            for (text, at) in bad {
                let mut c = Constraint::begin(Arc::clone(&held));
                let text = format!("{head}{text}");
                let i = mg_feed(&mut c, &text).expect_err(&text);
                assert_eq!(&text[i..=i], at, "{text}");
            }
            // a forced call goes on from its opening
            let mut p = prompt(Some(tools));
            p.forced_prefix = f.forced_prefix("get_weather");
            let mut c = Constraint::begin(c_plan(&r, &p, f));
            assert_eq!(mg_feed(&mut c, rest).map_err(|i| &rest[..=i]), Ok(()));
            assert!(c.complete());
            assert_eq!(parse_json(&mg_parse(&p, f, &format!("{}{rest}", p.forced_prefix)).tool_calls()[0].arguments), parse_json(args));
        }
        // an answer format beside tools: the block form writes a tool's name ahead of its call
        let body = parse_json(r#"{"response_format":{"type":"json_object"}}"#).unwrap();
        let p = prompt(Some(tools));
        let r = request(&body, &p).unwrap().unwrap();
        let t = || Arc::new(TokenTable::new(vec![b"a".to_vec()], vec![crate::grammar::vocab::Kind::Text]));
        assert!(plan(&r, &p, &blocks, t(), false).unwrap_err().contains("not to both"));
        assert!(plan(&r, &p, &gemma, t(), false).is_ok());
    }

    /// The channel markers a call may not hold are the parser's.
    #[test]
    fn the_atem_markers_are_the_parsers() {
        for m in crate::grammar::build::ATEM_MARKERS {
            assert!(m.starts_with(crate::grammar::build::ATEM_CHANNEL), "{m}");
            assert!(super::super::outparse::OutputFormat::detect(None, "<|start|>assistant to=self<|message|><atem:function_calls>")
                .0
                .is_marker_piece(m), "{m}");
        }
    }

    /// For Glimmer replies the grammar accepts (random walks over pieces of headers, markers,
    /// tags inside values and JSON), every call the model's parser extracts holds to its tool's
    /// schema.
    #[test]
    fn what_the_glimmer_parser_extracts_from_an_accepted_reply_is_valid() {
        use crate::grammar::tests::validates;
        let get = r#"{"type":"object","properties":{"n":{"type":"integer"},"s":{"type":"string"}},"required":["n"],"additionalProperties":false}"#;
        let put = r#"{"type":"object","properties":{"o":{"type":"object","properties":{"b":{"type":"string"}},"additionalProperties":false},
            "x":{"type":"number"}},"required":["o"],"additionalProperties":false}"#;
        let tools = format!(
            r#"[{{"type":"function","function":{{"name":"get","strict":true,"parameters":{get}}}}},
                {{"type":"function","function":{{"name":"put","strict":true,"parameters":{put}}}}}]"#
        );
        let p = prompt(Some(&tools));
        let r = request(&parse_json("{}").unwrap(), &p).unwrap().unwrap();
        let f = glimmer();
        let plan = c_plan(&r, &p, &f);
        let g = &plan.grammar;
        let schemas = [("get", parse_json(get).unwrap()), ("put", parse_json(put).unwrap())];
        let pieces: &[&str] = &[
            " to=self<|message|>", " to=get<|message|>", " to=put<|message|>", " to=user<|message|>", "<|start|>assistant",
            "<|eom|>", "<|eot|>", "<|start|>", "<|message|>", "<atem:function_calls>\n", "\n</atem:function_calls>",
            "<atem:invoke", " name=\"get\">\n", " name=\"put\">\n", "<atem:invoke name=\"get\">\n", "<atem:invoke name=\"put\">\n",
            "<atem:parameter name=\"n\">", "<atem:parameter name=\"s\">", "<atem:parameter name=\"o\">", "<atem:parameter name=\"x\">",
            "<atem:parameter name=\"b\">", "</atem:parameter>\n", "</atem:parameter>", "</atem:invoke>", "<atem:invoke>",
            "{", "}", "[", "]", "\"", ",", ":", " ", "\n", "\\", "\"b\"", "a", "<", ">", "/", "0", "7", "-", ".", "e", "1e9", "true", "null",
        ];
        let closing: &[&str] = &["\"", "}", "0", "</atem:parameter>\n", "</atem:invoke>", "<|eot|>"];
        // the pieces that open and fill a call, drawn more often so most walks reach one
        let calling: &[&str] = &[
            "<atem:invoke name=\"get\">\n", "<atem:invoke name=\"put\">\n", "<atem:parameter name=\"n\">",
            "<atem:parameter name=\"s\">", "<atem:parameter name=\"o\">", "<atem:parameter name=\"x\">", "\"b\"", "7",
            "</atem:parameter>\n", "</atem:invoke>",
        ];
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut rnd = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let mut with_calls = 0;
        for _ in 0..1500 {
            let mut cur = g.start().unwrap();
            let head = pieces[rnd(4) as usize];
            cur = g.step_bytes(&cur, head.as_bytes()).unwrap();
            let mut text = head.to_string();
            let done = loop {
                let late = text.len() > 80 + rnd(240) as usize;
                let pool = if late {
                    closing
                } else if rnd(3) == 0 {
                    calling
                } else {
                    pieces
                };
                let ok: Vec<&str> = pool.iter().copied().filter(|x| g.step_bytes(&cur, x.as_bytes()).is_some()).collect();
                if g.complete(&cur) && (late || rnd(40) == 0) {
                    break true;
                }
                if text.len() > 700 {
                    break false;
                }
                let pick = if ok.is_empty() {
                    match pieces.iter().find(|x| g.step_bytes(&cur, x.as_bytes()).is_some()) {
                        Some(x) => *x,
                        None => break false,
                    }
                } else {
                    ok[rnd(ok.len() as u64) as usize]
                };
                cur = g.step_bytes(&cur, pick.as_bytes()).unwrap();
                text.push_str(pick);
            };
            if !done {
                continue;
            }
            let parser = mg_parse(&p, &f, &text);
            for c in parser.tool_calls() {
                let (_, s) = schemas
                    .iter()
                    .find(|(n, _)| *n == c.name)
                    .unwrap_or_else(|| panic!("call to '{}' extracted from {text:?}", c.name));
                let args = parse_json(&c.arguments)
                    .unwrap_or_else(|e| panic!("arguments {:?} do not parse ({e}): {text:?}", c.arguments));
                assert!(validates(s, &args, s), "arguments {} off the schema of '{}': {text:?}", c.arguments, c.name);
            }
            with_calls += usize::from(!parser.tool_calls().is_empty());
        }
        assert!(with_calls >= 30, "walks reached {with_calls} replies with calls");
    }

    /// The real template's rendering of calls is a reply the grammar takes, and the model's parser
    /// reads back the arguments the conversation held. Set `GAUDIUM_GLIMMER_DIR` to a Muse Glimmer
    /// checkpoint directory (its `chat_template.jinja` and `tokenizer_config.json`).
    #[test]
    #[ignore = "needs GAUDIUM_GLIMMER_DIR with the model's chat_template.jinja"]
    fn glimmer_template_calls_are_replies_the_grammar_and_parser_take() {
        use crate::grammar::constraint::Constraint;
        use std::path::Path;
        let dir = std::env::var("GAUDIUM_GLIMMER_DIR").expect("GAUDIUM_GLIMMER_DIR");
        let source = std::fs::read_to_string(Path::new(&dir).join("chat_template.jinja")).unwrap();
        let cfg = std::fs::read_to_string(Path::new(&dir).join("tokenizer_config.json"))
            .ok()
            .and_then(|c| parse_json(&c).ok());
        let (t, _) = super::super::chat::ChatTemplate::from_parts(&source, cfg.as_ref()).unwrap();
        assert_eq!(t.format.style, CallStyle::MuseGlimmer);
        let args = [
            r#"{"city":"  New York \n","days":3,"units":"f","opts":{"hourly":true},"tags":["a","b<c"],"note":null}"#,
            r#"{"city":"Oslo","days":12}"#,
            r#"{"city":"line one\n\"two\" & <three>","days":1,"note":"x"}"#,
        ];
        let calls: Vec<String> = args
            .iter()
            .enumerate()
            .map(|(i, a)| {
                format!(
                    r#"{{"id":"c{i}","type":"function","function":{{"name":"get_weather","arguments":{}}}}}"#,
                    crate::json::quote_json(a)
                )
            })
            .collect();
        let body = parse_json(&format!(
            r#"{{"messages":[{{"role":"user","content":"weather?"}},
                {{"role":"assistant","content":"Checking.","reasoning_content":"Look it up.","tool_calls":[{}]}},
                {{"role":"user","content":"thanks"}}],"tools":{MG_TOOLS}}}"#,
            calls.join(",")
        ))
        .unwrap();
        let rendered = super::super::chat::render_chat(&t, &body).unwrap();
        // the assistant turn, as the model writes it after the generation prompt `<|start|>assistant`
        let start = rendered.text.find("<|start|>assistant to=self").expect("the assistant turn");
        let end = start + rendered.text[start..].find("<|start|>user").expect("the next turn");
        let reply = &rendered.text[start + "<|start|>assistant".len()..end];
        let p = prompt(Some(MG_TOOLS));
        let r = request(&parse_json("{}").unwrap(), &p).unwrap().unwrap();
        let mut c = Constraint::begin(c_plan(&r, &p, &t.format));
        assert_eq!(mg_feed(&mut c, reply), Ok(()), "{reply}");
        assert!(c.complete(), "{reply}");
        let parser = mg_parse(&p, &t.format, reply);
        let got: Vec<JsonValue> = parser.tool_calls().iter().map(|c| parse_json(&c.arguments).unwrap()).collect();
        // the template writes `null` and the string "null" alike, and the parser reads a
        // string-or-null parameter as a string
        let want: Vec<JsonValue> = args.iter().map(|a| parse_json(&a.replace("\"note\":null", "\"note\":\"null\"")).unwrap()).collect();
        assert_eq!(got, want, "{reply}");
        assert_eq!((parser.reasoning(), parser.content()), ("Look it up.", "Checking."));
    }

}
