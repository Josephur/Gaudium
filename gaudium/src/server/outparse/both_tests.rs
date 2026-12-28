//! The reader of a reply in both languages beside each other.
use super::muse_glimmer::parse_atem_invokes_in_rust;
use super::steps::{args_in_rust, call_in_rust, params_in_rust};
use super::*;
use gaudium_base::both::{self, race, Dice};
use std::fmt::Debug;
use std::hint::black_box;

fn same<T: PartialEq + Debug>(rust: impl Fn() -> T, rattle: impl Fn() -> T, input: impl Debug) -> T {
    let answer = rust();
    assert_eq!(answer, rattle(), "{input:?}");
    answer
}

const TAGS: [&str; 35] = [
    "<think>", "</think>", "<tool_call>", "</tool_call>", "<function=", "</function>", "<parameter=", "</parameter>", "get_weather", "city", ">", "\n", " ", "é", "<",
    "{", "}", "[", "]", ",", ":", "\"", "\\", "<|\"|>", "[TOOL_CALLS]", "[ARGS]", "<tool_call|>", "<atem:invoke", "</atem:invoke>", "<atem:parameter",
    "</atem:parameter>", " name=\"a&lt;\"", " name='", "\u{2003}",
    // longer than the blocks that are looked at together
    "a long run of words that has none of the marks, and then",
];

/// Pieces of tags and of what stands between them.
fn text(dice: &mut Dice, most: usize) -> String {
    let mut s = String::new();
    for _ in 0..dice.below(most + 1) {
        let t = TAGS[dice.below(TAGS.len())];
        let cut = if dice.below(4) == 0 { dice.below(t.len() + 1) } else { t.len() };
        s += t.get(..cut).unwrap_or(t);
    }
    s
}

#[test]
fn words_are_found_alike_in_both_languages() {
    let mut dice = Dice(1);
    let mut seen = [0; 3];
    for _ in 0..60_000 {
        let list: Vec<String> = (0..dice.below(5))
            .map(|_| if dice.below(2) == 0 { TAGS[dice.below(TAGS.len())].into() } else { (0..dice.below(5)).map(|_| ['a', 'b', 'é', 'ê'][dice.below(4)]).collect() })
            .collect();
        let words = Words::new(list.clone());
        let mut s = if dice.below(2) == 0 { text(&mut dice, 5) } else { (0..dice.below(12)).map(|_| ['a', 'b', 'é', 'ê'][dice.below(4)]).collect() };
        if let Some(w) = list.first().filter(|_| dice.below(2) == 0) {
            let end = w.char_indices().map(|c| c.0).nth(dice.below(4)).unwrap_or(w.len());
            s += &w[..end];
        }
        let f = same(|| words.scan_in_rust(&s), || rattle::scan(&s, &words), (&s, &list));
        assert!(s.is_char_boundary(f.at));
        seen[if f.which.is_some() { 0 } else { 1 + usize::from(f.at < s.len()) }] += 1;
    }
    assert!(seen.iter().all(|&n| n > 5_000), "{seen:?}");
}

#[test]
fn every_step_is_the_same_in_both_languages() {
    let mut dice = Dice(2);
    let mut seen = [0usize; 19];
    for _ in 0..80_000 {
        let tb = text(&mut dice, 7);
        let (last, in_array) = (dice.below(3) == 0, dice.below(2) == 0);
        let ts = [Ts::Open, Ts::Name, Ts::Body, Ts::PName, Ts::Value, Ts::After, Ts::Json][dice.below(7)];
        let cs = [Cs::Name, Cs::Key, Cs::Value, Cs::Str, Cs::Scalar, Cs::Next, Cs::Close][dice.below(7)];
        let strings = [("<|\"|>", "<|\"|>"), ("\"", "\""), ("é<", "é>")][dice.below(3)];
        let close = ["</tool_call>", "<tool_call|>", "é"][dice.below(3)];
        let balance = Balance { depth: dice.below(3), in_str: dice.below(2) == 0, esc: dice.below(3) == 0 };
        let json = dice.below(2) == 0;
        let steps = [
            same(|| params_in_rust(&tb, ts, last, close), || rattle::params(&tb, ts, last, close), (&tb, ts, last, close)),
            same(|| call_in_rust(&tb, cs, in_array, last, strings, close), || rattle::call(&tb, cs, in_array, last, strings, close), (&tb, cs, in_array, last, strings, close)),
            same(|| args_in_rust(&tb, json, last, "[ARGS]", balance), || rattle::args(&tb, json, last, "[ARGS]", balance), (&tb, json, last, balance)).0,
        ];
        for s in steps {
            assert!(tb.is_char_boundary(s.at) && tb.is_char_boundary(s.at + s.n) && tb.is_char_boundary(s.cut), "{tb:?} {s:?}");
            seen[s.act as usize] += 1;
        }
    }
    // a name can be too long
    for n in [255, 256, 257, 300] {
        let s = "a".repeat(n);
        same(|| call_in_rust(&s, Cs::Name, false, false, ("\"", "\""), "x"), || rattle::call(&s, Cs::Name, false, false, ("\"", "\""), "x"), n);
        same(|| args_in_rust(&s, false, false, "[ARGS]", Balance::default()), || rattle::args(&s, false, false, "[ARGS]", Balance::default()), n);
    }
    assert!(seen.iter().all(|&n| n > 30), "{seen:?}");
}

#[test]
fn messages_to_a_tool_are_the_same_in_both_languages() {
    let mut dice = Dice(3);
    let (mut calls, mut params) = (0, 0);
    for _ in 0..30_000 {
        let mut raw = String::new();
        for _ in 0..dice.below(8) {
            raw += ["<atem:invoke name=\"f\">", "<atem:invoke name='g&amp;'>", "<atem:invoke>", "</atem:invoke>", "<atem:parameter name=\"p\">", "<atem:parameter name=\"\">", "</atem:parameter>", "1 ", "é"][dice.below(9)];
            if dice.below(4) == 0 {
                raw += &text(&mut dice, 2);
            }
        }
        let all = same(|| parse_atem_invokes_in_rust(&raw), || rattle::invokes(&raw), &raw);
        calls += all.len();
        params += all.iter().map(|c| c.1.len()).sum::<usize>();
    }
    assert!(calls > 10_000 && params > 1_000, "{calls} {params}");
}

fn formats() -> [OutputFormat; 6] {
    let json = OutputFormat { style: CallStyle::Json, ..OutputFormat::default() };
    [OutputFormat::default(), json, OutputFormat::gemma4(), OutputFormat::mistral_v15(), blocks::block_format(), muse_glimmer::muse_glimmer_format()]
}

fn tools() -> JsonValue {
    let types = ["string", "integer", "number", "boolean", "object", "array", "null"].map(|t| format!(r#""{t}":{{"type":"{t}"}}"#)).join(",");
    parse_json(&format!(r#"[{{"type":"function","function":{{"name":"f","parameters":{{"type":"object","properties":{{{types}}}}}}}}}]"#)).unwrap()
}

/// Replies as a model writes them in each form, and what goes wrong in them.
fn reply(dice: &mut Dice, style: usize) -> String {
    let forms: &[&str] = match style {
        0 => &["<think>", "</think>", "<tool_call>\n<function=f>\n", "<function=", "f>", "<parameter=string>\n", "<parameter=object>", "<parameter=integer>7", "\n</parameter>\n", "</function>\n", "</tool_call>", "{\"a\":[1]}"],
        1 => &["</think>", "<tool_call>\n", "{\"name\": \"f\", \"arguments\": {\"a\": 1}}", "{\"name\": \"f\", \"arguments\": \"{}\"}", "{\"name\":", "\n</tool_call>", "{\"name\":\"\"}", "<tool_call>{"],
        2 => &["<|channel>thought\n", "<channel|>", "<|tool_call>call:f{", "<|tool_call>call:", "string:<|\"|>", "integer:<|\"|>4<|\"|>", "<|\"|>", "a:", "[", "]", "{", "}", ",", "12", "true", "}<tool_call|>", "<tool_call|>", "boolean:"],
        3 => &["[THINK]", "[/THINK]", "[TOOL_CALLS]", "f[ARGS]{", "f[ARGS]", "{\"a\": \"}\\\"\"", "}", "{", "\"", "\\"],
        4 => &["<|message_model|>", "f<|content_invoke_tool_json|>", "{\"name\":\"f\",\"args\":{}}", "<|end_message|>", "<|content_thinking|>", "<|content_text|>", "<|content_model_end_sampling|>", "<|message_user|>"],
        _ => &[" to=self<|message|>", "<|eom|>", "<|start|>assistant to=user<|message|>", "<|start|>assistant to=f<|message|>", "<atem:invoke name=\"f\">", "<atem:parameter name=\"string\">", "<atem:parameter name=\"object\">{}", "</atem:parameter>", "</atem:invoke>", "<|eot|>", "<|start|>user<|message|>"],
    };
    // half of them begin with a call that is in order so far
    let mut s = String::new();
    if dice.below(2) == 0 {
        s += [
            "</think><tool_call>\n<function=f>\n<parameter=string>\n",
            "</think><tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": 1}}</tool_call>",
            "<channel|><|tool_call>call:f{string:<|\"|>",
            "[/THINK][TOOL_CALLS]f[ARGS]{",
            "<|message_model|>f<|content_invoke_tool_json|>{\"args\":{}}<|end_message|>",
            " to=f<|message|><atem:invoke name=\"f\">",
        ][style];
    }
    for _ in 0..1 + dice.below(12) {
        match dice.below(6) {
            0 => s += ["Hello", " \n", "é", "STOP", "ST", "\n\n", "<", "[", "1"][dice.below(9)],
            1 => s += &text(dice, 2),
            _ => s += forms[dice.below(forms.len())],
        }
    }
    s
}

/// A call's id is random.
fn without_ids(s: String) -> String {
    let mut parts = s.split("call_");
    let first = parts.next().unwrap_or("").to_string();
    parts.fold(first, |all, p| all + p.get(24..).unwrap_or(p))
}

/// How a reply comes: its pieces, the form, whether it begins in reasoning, splits it, has tools and may make only one
/// call, and its stop strings.
struct Stream {
    pieces: Vec<String>,
    style: usize,
    options: [bool; 4],
    stops: Vec<String>,
}

fn stream(dice: &mut Dice) -> Stream {
    let style = dice.below(6);
    let chars: Vec<char> = reply(dice, style).chars().collect();
    let (mut pieces, mut at) = (Vec::new(), 0);
    while at < chars.len() {
        let most = [1, 4, 30, 400][dice.below(4)];
        let end = chars.len().min(at + 1 + dice.below(most));
        pieces.push(chars[at..end].iter().collect());
        at = end;
    }
    let options = [0; 4].map(|_| dice.below(2) == 0);
    let stops = [vec![], vec!["STOP"], vec!["\n\n", "STOP", "</t"]][dice.below(3)].iter().map(|s| s.to_string()).collect();
    Stream { pieces, style, options, stops }
}

/// Everything that a reader says about a reply.
macro_rules! told {
    ($parser:ty, $format:expr, $stream:expr) => {{
        let [open, split, tools_on, single] = $stream.options;
        let mut p = <$parser>::new(open, split, tools_on.then(tools), $stream.stops.clone(), $format);
        if single {
            p.set_max_calls(1);
        }
        let mut told: Vec<String> = $stream.pieces.iter().map(|s| without_ids(format!("{:?}", p.feed(s)))).collect();
        told.push(without_ids(format!("{:?}", p.finish())));
        told.push(without_ids(format!("{:?} {:?} {:?}", p.reasoning(), p.content(), p.tool_calls())));
        told.push(format!("{} {} {:?} {}", p.stopped(), p.repaired(), p.matched_stop(), p.in_reasoning()));
        told
    }};
}

/// With `GAUDIUM_RATTLE=both` every step of each reply is compared, and a difference ends the test.
#[test]
fn random_replies_are_read_in_every_mode() {
    let mut dice = Dice(4);
    let mut calls = [0; 6];
    for _ in 0..12_000 {
        let s = stream(&mut dice);
        let told = told!(OutputParser, formats()[s.style].clone(), s);
        calls[s.style] += usize::from(told.iter().any(|t| t.contains("header: true")));
    }
    println!("{}", both::report());
    assert!(calls.iter().all(|&n| n > 200), "{calls:?}");
}

/// `GAUDIUM_RATTLE=rust` and `=rattle` give the two times of a whole reply, any of them those of the steps.
#[test]
#[ignore = "prints times: run it alone in a release build"]
fn times_of_both_languages() {
    println!("| step | bytes | Rust | Rattle | ratio |\n|---|---|---|---|---|");
    let long = "The quick brown fox jumps over the lazy dog. ".repeat(100);
    let words = |list: &[&str]| Words::new(list.iter().map(|s| s.to_string()).collect());
    for (name, list, text) in [
        ("stop strings, a word", &["\n\nUser:", "<|im_end|>", "###"][..], " word"),
        ("one tag, a word", &["<tool_call>"], " word"),
        ("one tag, its beginning", &["<tool_call>"], "a <tool_"),
        ("one tag, a long text", &["<tool_call>"], &long),
        ("stop strings, a long text", &["\n\nUser:", "<|im_end|>", "###"], &long),
        ("13 marks, a word", &["<|message_model|>", "<|content_thinking|>", "<|content_text|>", "<|content_tool_error|>", "<|content_invoke_tool_text|>", "<|content_xml|>", "<|content_image|>", "<|content_invoke_tool_json|>", "<|end_message|>", "<|content_model_end_sampling|>", "<|message_user|>", "<|message_system|>", "<|message_tool|>"], " word"),
    ] {
        let w = words(list);
        race(name, text.len(), || _ = black_box(w.scan_in_rust(black_box(text))), || _ = black_box(rattle::scan(black_box(text), &w)));
    }
    let marks = ("<|\"|>", "<|\"|>");
    race("step: value of a parameter", 5, || _ = black_box(params_in_rust(black_box(" word"), Ts::Value, false, "</tool_call>")), || _ = black_box(rattle::params(black_box(" word"), Ts::Value, false, "</tool_call>")));
    race("step: key", 9, || _ = black_box(call_in_rust(black_box("city:<|\"|"), Cs::Key, false, false, marks, "<tool_call|>")), || _ = black_box(rattle::call(black_box("city:<|\"|"), Cs::Key, false, false, marks, "<tool_call|>")));
    race("step: arguments", 6, || _ = black_box(args_in_rust(black_box("\"a\": 1"), true, false, "[ARGS]", Balance { depth: 1, ..Balance::default() })), || _ = black_box(rattle::args(black_box("\"a\": 1"), true, false, "[ARGS]", Balance { depth: 1, ..Balance::default() })));
    let message = "<atem:invoke name=\"f\">\n<atem:parameter name=\"path\">src/main.rs</atem:parameter>\n<atem:parameter name=\"text\">".to_string() + &long[..900] + "</atem:parameter>\n</atem:invoke>";
    race("message to a tool", message.len(), || drop(black_box(parse_atem_invokes_in_rust(black_box(&message)))), || drop(black_box(rattle::invokes(black_box(&message)))));
    // whole replies, a word at a time. The same on both sides: the column to read is this process's language
    let prose = &long[..1800];
    let replies = [
        ("prose, stop strings", 0, format!("{prose}</think>{prose}"), vec!["\n\nUser:", "###"]),
        ("prose", 0, format!("{prose}</think>{prose}"), vec![]),
        ("parameter block", 0, format!("</think><tool_call>\n<function=f>\n<parameter=string>\n{prose}\n</parameter>\n<parameter=integer>\n7\n</parameter>\n</function>\n</tool_call>"), vec![]),
        ("call form", 2, format!("<channel|><|tool_call>call:f{{string:<|\"|>{prose}<|\"|>,integer:7,array:[1,2,3]}}<tool_call|>"), vec![]),
        ("name and arguments", 3, format!("[/THINK][TOOL_CALLS]f[ARGS]{{\"string\": \"{prose}\"}}"), vec![]),
        ("message blocks", 4, format!("{prose}<|end_message|><|message_model|>f<|content_invoke_tool_json|>{{\"name\":\"f\",\"args\":{{\"string\":\"{prose}\"}}}}<|end_message|>"), vec![]),
        ("channels", 5, format!(" to=self<|message|>{prose}<|eom|><|start|>assistant to=f<|message|>{message}<|eom|>"), vec![]),
    ];
    for (name, style, text, stops) in replies {
        let pieces: Vec<&str> = text.split_inclusive(' ').collect();
        let run = || {
            let mut p = OutputParser::new(true, true, Some(tools()), stops.iter().map(|s| s.to_string()).collect(), formats()[style].clone());
            pieces.iter().for_each(|s| drop(black_box(p.feed(s))));
            drop(black_box(p.finish()));
        };
        race(&format!("reply: {name}, {:?} alone", both::side()), text.len(), run, run);
    }
}
