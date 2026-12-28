//! Shared Rattle bridge for `mistral_chat` and `qwen4_chat` (flat JSON tape encoding and
//! dual-mode comparison wrapper).
use std::cell::RefCell;

use crate::json::JsonValue;
use crate::model_text::mistral_chat::{MistralChatOptions, MISTRAL_DEFAULT_EFFORT_LEVELS};
use crate::model_text::qwen4_chat::{Qwen4ChatOptions, Qwen4Effort, Qwen4Segment};
use gaudium_base::both::SameBits;
use gaudium_rattle::model_text::{self as rt, Segment, TapeBuilder, NOWHERE};

thread_local! {
    static SCRATCH_TAPE: RefCell<TapeBuilder> = RefCell::new(TapeBuilder::with_capacity(256, 2048));
}

fn with_tape<R>(f: impl FnOnce(&mut TapeBuilder) -> R) -> R {
    SCRATCH_TAPE.with(|cell| match cell.try_borrow_mut() {
        Ok(mut tape) => {
            tape.clear();
            let res = f(&mut tape);
            tape.clear();
            res
        }
        Err(_) => {
            let mut tape = TapeBuilder::with_capacity(64, 512);
            f(&mut tape)
        }
    })
}

/// Dual-mode comparison wrapper for `Result<Vec<Qwen4Segment>, String>`.
pub(crate) struct SegsAnswer(pub(crate) Result<Vec<Qwen4Segment>, String>);

impl SameBits for SegsAnswer {
    fn same_bits(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

/// Iteratively flattens `root` into `tape`, returning its root node index.
// TODO(rusty-bends-overhaul): iterative flattening matches recursive JSON tree order without stack growth.
pub(crate) fn push_json(tape: &mut TapeBuilder, root: &JsonValue) -> usize {
    #[derive(Clone, Copy)]
    enum Frame<'a> {
        Val(&'a JsonValue),
        Key(&'a str),
        End,
    }
    const INLINE: usize = 64;
    let start = tape.pos();
    let mut inline = [Frame::End; INLINE];
    let mut sp = 1usize;
    inline[0] = Frame::Val(root);
    let mut spill: Vec<Frame<'_>> = Vec::new();
    macro_rules! push_frame {
        ($f:expr) => {
            if spill.is_empty() && sp < INLINE {
                inline[sp] = $f;
                sp += 1;
            } else {
                spill.push($f);
            }
        };
    }
    loop {
        let item = if let Some(f) = spill.pop() {
            f
        } else if sp > 0 {
            sp -= 1;
            inline[sp]
        } else {
            break;
        };
        match item {
            Frame::End => tape.end_container(),
            Frame::Key(k) => {
                tape.push_str(k);
            }
            Frame::Val(v) => match v {
                JsonValue::Null => {
                    tape.push_null();
                }
                JsonValue::Bool(b) => {
                    tape.push_bool(*b);
                }
                JsonValue::Int(i) => {
                    tape.push_int(*i);
                }
                JsonValue::Float(f) => {
                    tape.push_float(*f);
                }
                JsonValue::Str(s) => {
                    tape.push_str(s);
                }
                JsonValue::Array(items) => {
                    tape.begin_array();
                    push_frame!(Frame::End);
                    for x in items.iter().rev() {
                        push_frame!(Frame::Val(x));
                    }
                }
                JsonValue::Object(entries) => {
                    tape.begin_object();
                    push_frame!(Frame::End);
                    for (k, x) in entries.iter().rev() {
                        push_frame!(Frame::Val(x));
                        push_frame!(Frame::Key(k.as_str()));
                    }
                }
            },
        }
    }
    start
}

fn push_json_slice(tape: &mut TapeBuilder, items: &[JsonValue]) -> usize {
    let idx = tape.begin_array();
    for x in items {
        push_json(tape, x);
    }
    tape.end_container();
    idx
}

fn to_qwen4_segs(segs: Vec<Segment>) -> Vec<Qwen4Segment> {
    segs.into_iter()
        .map(|s| Qwen4Segment {
            text: s.text,
            allow_special: s.allow_special,
            trainable: s.trainable,
            tag: s.tag,
        })
        .collect()
}

pub(crate) fn dump_json_spaced(v: &JsonValue) -> String {
    with_tape(|tape| {
        let root = push_json(tape, v);
        rt::dump_json_spaced(tape, root, false, false)
    })
}

#[cfg(test)]
pub(crate) fn py_json(v: &JsonValue) -> String {
    with_tape(|tape| {
        let root = push_json(tape, v);
        rt::dump_json_spaced(tape, root, true, true)
    })
}

pub(crate) fn format_mistral_segments(
    messages: &[JsonValue],
    tools: &[JsonValue],
    opts: &MistralChatOptions,
) -> Result<Vec<Qwen4Segment>, String> {
    with_tape(|tape| {
        let msgs_idx = push_json_slice(tape, messages);
        let tools_idx = push_json_slice(tape, tools);
        let schema_idx = match &opts.json_schema {
            Some(s) => push_json(tape, s),
            None => NOWHERE,
        };
        let allowed_idx = tape.begin_array();
        for a in &opts.allowed_efforts {
            tape.push_str(a);
        }
        tape.end_container();
        let req_effort_idx = match &opts.reasoning_effort {
            Some(s) => tape.push_str(s),
            None => NOWHERE,
        };
        let def_effort_idx = match &opts.default_effort {
            Some(s) => tape.push_str(s),
            None => NOWHERE,
        };
        let allowed_display = if opts.allowed_efforts.is_empty() {
            MISTRAL_DEFAULT_EFFORT_LEVELS.join(", ")
        } else {
            opts.allowed_efforts.join(", ")
        };
        rt::mistral::format_segments(
            tape,
            msgs_idx,
            tools_idx,
            schema_idx,
            allowed_idx,
            req_effort_idx,
            def_effort_idx,
            opts.continue_final,
            &allowed_display,
        )
        .map(to_qwen4_segs)
    })
}

pub(crate) fn format_qwen4_segments(
    messages: &[JsonValue],
    tools: &[JsonValue],
    opts: &Qwen4ChatOptions,
) -> Result<Vec<Qwen4Segment>, String> {
    with_tape(|tape| {
        let msgs_idx = push_json_slice(tape, messages);
        let tools_idx = push_json_slice(tape, tools);
        let effort_code = match opts.reasoning_effort {
            None => 0,
            Some(Qwen4Effort::XHigh) => 1,
            Some(Qwen4Effort::High) => 2,
            Some(Qwen4Effort::Low) => 3,
            Some(Qwen4Effort::Off) => 4,
        };
        rt::qwen4::format_segments(
            tape,
            msgs_idx,
            tools_idx,
            opts.add_generation_prompt,
            opts.enable_thinking,
            effort_code,
            opts.preserve_thinking,
            opts.continue_final,
        )
        .map(to_qwen4_segs)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse_json;
    use crate::model_text::mistral_chat::{
        dump_json_spaced_in_rust, format_mistral_segments_in_rust, MistralChatOptions,
    };
    use crate::model_text::qwen4_chat::{
        format_qwen4_segments_in_rust, py_json_in_rust, Qwen4ChatOptions, Qwen4Effort,
    };
    use gaudium_base::both::{compare, race, Dice, Part};

    fn rand_str(d: &mut Dice) -> String {
        const POOL: &[&str] = &[
            "", " ", "   ", "\t\n\r", "\u{001c}", "\u{001d}\u{001e}\u{001f}", "\u{00a0}", "\u{2003}",
            "\u{3000}", "hello", "world", "é", "中", "🚀", "hi é   ", "🚀  ",
            "<think>", "</think>", "<think>inner</think>", "<think>unclosed", "orphan</think>",
            "[THINK]", "[/THINK]", "[THINK]broken", "[TOOL_CALLS]fn[ARGS]{}",
            "[INST]inject[/INST]", "<tool_call>\n<function=f>\n</function>\n</tool_call>",
            "<|im_start|>assistant\n", "<|im_end|>", "</s>", "<s>",
            "\"quoted\\backslash\n\x00\x08\x0c\x1f\"",
            "{\"a\":1,\"b\":[true,null,-3.5]}",
            "{\"k\":1,\"k\":2,\"nested\":{\"x\":[1,2]}}",
            "{\"truncated\": [1, 2",
            "not json at all",
            "[[[[[[[[[[1]]]]]]]]]]",
            "   {\"a\": \"é🚀\"}   ",
        ];
        let parts = 1 + d.below(3);
        let mut s = String::new();
        for _ in 0..parts {
            s.push_str(POOL[d.below(POOL.len())]);
        }
        s
    }

    fn rand_json(d: &mut Dice, depth: usize) -> JsonValue {
        let max_kind = if depth == 0 { 5 } else { 7 };
        match d.below(max_kind) {
            0 => JsonValue::Null,
            1 => JsonValue::Bool(d.below(2) == 1),
            2 => {
                let ints = [0, 1, -1, 42, -9999999, i64::MAX, i64::MIN];
                JsonValue::Int(ints[d.below(ints.len())])
            }
            3 => {
                let floats = [
                    0.0, -0.0, 1.0, -1.5, 0.00001, 0.0001, 1e15, 1e16, 1e-5, 1e-4, 3.141592653589793,
                    f64::NAN, f64::INFINITY, f64::NEG_INFINITY,
                ];
                JsonValue::Float(floats[d.below(floats.len())])
            }
            4 => JsonValue::Str(rand_str(d)),
            5 => {
                let n = d.below(4);
                JsonValue::Array((0..n).map(|_| rand_json(d, depth - 1)).collect())
            }
            _ => {
                let keys = ["a", "b", "k", "type", "name", "id", "é", "🚀", "a\"b\\c"];
                let n = d.below(4);
                JsonValue::Object(
                    (0..n)
                        .map(|_| (keys[d.below(keys.len())].to_string(), rand_json(d, depth - 1)))
                        .collect(),
                )
            }
        }
    }

    fn rand_content(d: &mut Dice, mistral: bool) -> JsonValue {
        match d.below(6) {
            0 => JsonValue::Null,
            1 | 2 => JsonValue::Str(rand_str(d)),
            3 | 4 => {
                let n = d.below(5);
                let mut parts = Vec::with_capacity(n);
                for _ in 0..n {
                    let p = match d.below(8) {
                        0 => JsonValue::Str(rand_str(d)),
                        1 => JsonValue::Object(vec![
                            ("type".into(), JsonValue::Str("text".into())),
                            ("text".into(), if d.below(4) == 0 { rand_json(d, 1) } else { JsonValue::Str(rand_str(d)) }),
                        ]),
                        2 if mistral => JsonValue::Object(vec![
                            ("type".into(), JsonValue::Str("thinking".into())),
                            ("thinking".into(), JsonValue::Str(rand_str(d))),
                        ]),
                        3 => JsonValue::Object(vec![("type".into(), JsonValue::Str("image_url".into()))]),
                        4 => JsonValue::Object(vec![("type".into(), JsonValue::Str("image".into()))]),
                        5 => JsonValue::Object(vec![("type".into(), JsonValue::Str("video".into()))]),
                        6 => JsonValue::Object(vec![("type".into(), JsonValue::Str("audio".into()))]),
                        _ => match d.below(3) {
                            0 => JsonValue::Object(vec![("type".into(), JsonValue::Str("bogus".into()))]),
                            1 => JsonValue::Object(vec![("text".into(), JsonValue::Str(rand_str(d)))]),
                            _ => JsonValue::Int(7),
                        },
                    };
                    parts.push(p);
                }
                JsonValue::Array(parts)
            }
            _ => rand_json(d, 1),
        }
    }

    fn rand_tool_call(d: &mut Dice) -> JsonValue {
        let ids = [
            JsonValue::Str("c1".into()),
            JsonValue::Str("c2".into()),
            JsonValue::Str("".into()),
            JsonValue::Str("null".into()),
            JsonValue::Int(1),
            JsonValue::Float(1.0),
            JsonValue::Float(-0.0),
            JsonValue::Bool(true),
            JsonValue::Null,
            JsonValue::Array(vec![JsonValue::Int(1), JsonValue::Str("c1".into())]),
        ];
        if d.below(10) == 0 {
            return JsonValue::Int(99);
        }
        let args = match d.below(6) {
            0 => JsonValue::Null,
            1 => JsonValue::Str(rand_str(d)),
            2 => rand_json(d, 2),
            3 => JsonValue::Object(vec![
                ("x".into(), JsonValue::Int(1)),
                ("x".into(), JsonValue::Str(rand_str(d))),
                ("y".into(), rand_json(d, 1)),
            ]),
            4 => JsonValue::Array(vec![
                JsonValue::Object(vec![("a".into(), JsonValue::Int(1))]),
                JsonValue::Object(vec![("b".into(), JsonValue::Str("two".into()))]),
            ]),
            _ => JsonValue::Str("{\"city\":\"Paris\",\"n\":2,\"city\":\"Rome\"}".into()),
        };
        let mut fn_entries = Vec::new();
        if d.below(8) != 0 {
            fn_entries.push((
                "name".into(),
                if d.below(7) == 0 { JsonValue::Int(5) } else { JsonValue::Str(["get_weather", "calc", "f_é", ""][d.below(4)].into()) },
            ));
        }
        if d.below(5) != 0 {
            fn_entries.push(("arguments".into(), args));
        }
        let mut tc = vec![("id".into(), ids[d.below(ids.len())].clone())];
        if d.below(8) != 0 {
            tc.push(("type".into(), JsonValue::Str("function".into())));
            tc.push(("function".into(), JsonValue::Object(fn_entries)));
        } else {
            tc.extend(fn_entries);
        }
        JsonValue::Object(tc)
    }

    fn rand_tools(d: &mut Dice) -> Vec<JsonValue> {
        let n = d.below(4);
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let t = match d.below(5) {
                0 => JsonValue::Object(vec![
                    ("type".into(), JsonValue::Str("function".into())),
                    (
                        "function".into(),
                        JsonValue::Object(vec![
                            ("name".into(), JsonValue::Str("get_weather".into())),
                            ("description".into(), JsonValue::Str(rand_str(d))),
                            ("parameters".into(), rand_json(d, 2)),
                        ]),
                    ),
                ]),
                1 => JsonValue::Object(vec![
                    ("name".into(), JsonValue::Str("bare_fn".into())),
                    ("parameters".into(), JsonValue::Null),
                ]),
                2 => JsonValue::Object(vec![
                    ("type".into(), JsonValue::Str("custom".into())),
                    ("function".into(), JsonValue::Object(vec![("name".into(), JsonValue::Str("f2".into()))])),
                ]),
                3 => JsonValue::Object(vec![("function".into(), JsonValue::Object(vec![]))]),
                _ => JsonValue::Str("not-a-tool".into()),
            };
            out.push(t);
        }
        out
    }

    fn rand_messages(d: &mut Dice, mistral: bool) -> Vec<JsonValue> {
        let roles = ["system", "developer", "user", "assistant", "tool", "bogus"];
        let n = d.below(7);
        let mut msgs = Vec::with_capacity(n);
        for _ in 0..n {
            if d.below(20) == 0 {
                msgs.push(JsonValue::Str("not-an-object".into()));
                continue;
            }
            let mut entries = Vec::new();
            if d.below(15) != 0 {
                entries.push(("role".into(), JsonValue::Str(roles[d.below(roles.len())].into())));
            }
            if d.below(5) != 0 {
                entries.push(("content".into(), rand_content(d, mistral)));
            }
            match d.below(6) {
                0 => entries.push(("reasoning_content".into(), JsonValue::Str(rand_str(d)))),
                1 => entries.push(("reasoning".into(), JsonValue::Str(rand_str(d)))),
                2 => {
                    entries.push(("reasoning_content".into(), if d.below(2) == 0 { JsonValue::Null } else { JsonValue::Str(String::new()) }));
                    entries.push(("reasoning".into(), JsonValue::Str(rand_str(d))));
                }
                3 => entries.push(("reasoning_content".into(), rand_content(d, false))),
                _ => {}
            }
            if d.below(3) == 0 {
                let k = d.below(4);
                if d.below(10) == 0 {
                    entries.push(("tool_calls".into(), JsonValue::Str("bad".into())));
                } else {
                    entries.push(("tool_calls".into(), JsonValue::Array((0..k).map(|_| rand_tool_call(d)).collect())));
                }
            }
            match d.below(4) {
                0 => entries.push(("tool_call_id".into(), [JsonValue::Str("c1".into()), JsonValue::Str("c2".into()), JsonValue::Int(1), JsonValue::Float(1.0), JsonValue::Null][d.below(5)].clone())),
                1 => entries.push(("id".into(), [JsonValue::Str("c1".into()), JsonValue::Str("c2".into()), JsonValue::Bool(true)][d.below(3)].clone())),
                _ => {}
            }
            msgs.push(JsonValue::Object(entries));
        }
        msgs
    }

    #[test]
    fn fuzz_mistral_chat_differential() {
        let mut d = Dice(0x4d49_5354_5241_0001);
        let efforts = [None, Some("low"), Some("high"), Some("max"), Some("invalid"), Some("")];
        for _ in 0..600 {
            let msgs = rand_messages(&mut d, true);
            let tools = rand_tools(&mut d);
            let opts = MistralChatOptions {
                reasoning_effort: efforts[d.below(efforts.len())].map(str::to_string),
                allowed_efforts: if d.below(4) == 0 {
                    vec!["low".into(), "med".into()]
                } else {
                    Vec::new()
                },
                default_effort: if d.below(3) == 0 { Some("low".into()) } else { None },
                json_schema: if d.below(3) == 0 { Some(rand_json(&mut d, 2)) } else { None },
                continue_final: d.below(2) == 1,
                ..Default::default()
            };
            let (_, same) = compare(
                Part::ModelText,
                msgs.len() + tools.len(),
                || SegsAnswer(format_mistral_segments_in_rust(&msgs, &tools, &opts)),
                || SegsAnswer(format_mistral_segments(&msgs, &tools, &opts)),
            );
            assert!(same);
        }
    }

    #[test]
    fn fuzz_qwen4_chat_differential() {
        let mut d = Dice(0x5157_454e_3400_0001);
        let qeffs = [None, Some(Qwen4Effort::XHigh), Some(Qwen4Effort::High), Some(Qwen4Effort::Low), Some(Qwen4Effort::Off)];
        let thinks = [None, Some(true), Some(false)];
        for _ in 0..600 {
            let msgs = rand_messages(&mut d, false);
            let tools = rand_tools(&mut d);
            let opts = Qwen4ChatOptions {
                add_generation_prompt: d.below(2) == 1,
                enable_thinking: thinks[d.below(thinks.len())],
                reasoning_effort: qeffs[d.below(qeffs.len())],
                preserve_thinking: thinks[d.below(thinks.len())],
                continue_final: d.below(2) == 1,
            };
            let (_, same) = compare(
                Part::ModelText,
                msgs.len() + tools.len(),
                || SegsAnswer(format_qwen4_segments_in_rust(&msgs, &tools, &opts)),
                || SegsAnswer(format_qwen4_segments(&msgs, &tools, &opts)),
            );
            assert!(same);
        }
    }

    #[test]
    fn fuzz_json_dump_and_utf8_ffi_differential() {
        let mut d = Dice(0x4a53_4f4e_5554_0001);
        // 200 differential JSON dump cases (both spaced & py_json).
        for i in 0..200 {
            let v = if i % 10 == 0 {
                // Deeply nested structure (depth 20)
                let mut cur = JsonValue::Str("leaf é 🚀 \x00".into());
                for k in 0..20 {
                    cur = if k % 2 == 0 {
                        JsonValue::Array(vec![cur])
                    } else {
                        JsonValue::Object(vec![("k".into(), cur)])
                    };
                }
                cur
            } else {
                rand_json(&mut d, 3)
            };
            let (_, same1) = compare(
                Part::ModelText,
                1,
                || dump_json_spaced_in_rust(&v),
                || dump_json_spaced(&v),
            );
            assert!(same1);
            let (_, same2) = compare(
                Part::ModelText,
                1,
                || py_json_in_rust(&v),
                || py_json(&v),
            );
            assert!(same2);
        }

        // 200 direct FFI invalid-UTF-8 boundary cases across dump_json_spaced, mistral, and qwen4.
        let bad_utf8: &[&[u8]] = &[
            &[0x80],
            &[0xff, 0xfe, 0x20],
            &[0xc3],
            &[0xed, 0xa0, 0x80],
            &[0xf0, 0x9f, 0x9a],
            b" \xc3\x28 \xe2\x82 ",
            b"<think>\xff\xfe</think>",
            b"{\"a\": \"\xc0\xaf\"}",
        ];
        for i in 0..200 {
            let mut raw = Vec::new();
            raw.extend_from_slice(bad_utf8[d.below(bad_utf8.len())]);
            if d.below(2) == 0 {
                let n = 1 + d.below(24);
                let extra = d.bytes(n);
                raw.extend_from_slice(&extra);
            }
            let mut tape = TapeBuilder::with_capacity(32, 128);
            let msgs = tape.begin_array();
            tape.begin_object();
            tape.push_str("role");
            tape.push_str(if i % 2 == 0 { "assistant" } else { "user" });
            tape.push_str("content");
            let content_idx = tape.push_raw_bytes(&raw);
            tape.push_str("reasoning_content");
            tape.push_raw_bytes(&raw);
            tape.end_container();
            tape.end_container();
            let empty_arr = tape.begin_array();
            tape.end_container();

            let _ = rt::dump_json_spaced(&tape, content_idx, i % 2 == 0, i % 3 == 0);
            let _ = rt::mistral::format_segments(
                &tape, msgs, empty_arr, NOWHERE, empty_arr, NOWHERE, NOWHERE, i % 2 == 0, "low, high, max",
            );
            let _ = rt::qwen4::format_segments(
                &tape, msgs, empty_arr, i % 2 == 0, Some(true), 2, Some(true), i % 3 == 0,
            );
        }
    }

    #[test]
    #[ignore = "release speed comparison: run with --release -- --ignored --nocapture"]
    fn bench_model_text_speed() {
        let mistral_body = parse_json(
            r#"{
              "messages": [
                {"role": "system", "content": "You are a concise engineering assistant."},
                {"role": "user", "content": "Compare Paris and Rome weather and compute the average temperature."},
                {
                  "role": "assistant",
                  "reasoning_content": "I should query weather for both Paris and Rome before averaging.",
                  "content": "Checking both cities now.",
                  "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\",\"units\":\"celsius\"}"}},
                    {"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Rome\",\"units\":\"celsius\"}"}}
                  ]
                },
                {"role": "tool", "tool_call_id": "c2", "content": "{\"temp\": 22.5, \"humidity\": 55}"},
                {"role": "tool", "tool_call_id": "c1", "content": "{\"temp\": 18.0, \"humidity\": 60}"},
                {"role": "user", "content": "Summarize in a JSON object."}
              ],
              "tools": [
                {"type": "function", "function": {"name": "get_weather", "description": "Fetch current weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "units": {"type": "string"}}}}}
              ]
            }"#,
        )
        .unwrap();
        let m_msgs = mistral_body.get("messages").unwrap().as_array().unwrap();
        let m_tools = mistral_body.get("tools").unwrap().as_array().unwrap();
        let mut m_opts = MistralChatOptions::from_meta(None);
        m_opts.json_schema = Some(parse_json(r#"{"type":"object","properties":{"avg":{"type":"number"}}}"#).unwrap());
        race(
            "mistral_chat multi-turn",
            1024,
            || { let _ = std::hint::black_box(format_mistral_segments_in_rust(m_msgs, m_tools, &m_opts)).unwrap(); },
            || { let _ = std::hint::black_box(format_mistral_segments(m_msgs, m_tools, &m_opts)).unwrap(); },
        );

        let q_opts = Qwen4ChatOptions {
            add_generation_prompt: true,
            enable_thinking: Some(true),
            reasoning_effort: Some(Qwen4Effort::High),
            preserve_thinking: Some(true),
            continue_final: false,
        };
        race(
            "qwen4_chat multi-turn",
            1024,
            || { let _ = std::hint::black_box(format_qwen4_segments_in_rust(m_msgs, m_tools, &q_opts)).unwrap(); },
            || { let _ = std::hint::black_box(format_qwen4_segments(m_msgs, m_tools, &q_opts)).unwrap(); },
        );

        race(
            "dump_json_spaced",
            1024,
            || { let _ = std::hint::black_box(dump_json_spaced_in_rust(&mistral_body)); },
            || { let _ = std::hint::black_box(dump_json_spaced(&mistral_body)); },
        );

        race(
            "py_json",
            1024,
            || { let _ = std::hint::black_box(py_json_in_rust(&mistral_body)); },
            || { let _ = std::hint::black_box(py_json(&mistral_body)); },
        );
    }
}
