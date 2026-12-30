//! Tests of the labels and of how a reply is split.

use super::super::config::Source;
use super::*;
use crate::tokenizer::Tokenizer;
fn framed_tokenizer() -> Tokenizer {
    crate::tokenizer::test_tokenizer(&[
        ("<|start|>", true),
        ("<|message|>", true),
        ("<|eom|>", true),
        ("<|eot|>", true),
    ])
}
#[test]
fn recipient_boundaries_isolate_output_and_language_discovery() {
    let tok = framed_tokenizer();
    let mut s = Segments::default();
    let push = |s: &mut Segments, text: &str| {
        for id in tok.encode(text, true) {
            s.feed_token(&tok, id);
        }
        s.current()
    };
    assert_eq!(
        push(&mut s, " to=self<|message|>```python\nprint(1)"),
        ("reasoning", None)
    );
    assert_eq!(s.languages, 0);
    assert_eq!(
        push(&mut s, "<|eom|><|start|>assistant to=commentary").0,
        "other"
    );
    assert_eq!(push(&mut s, "<|message|>Checking the details.").0, "prose");
    let name = "x".repeat(512);
    push(&mut s, &format!("<|eom|><|start|>assistant to={name}"));
    assert!(s.tail.len() <= SEGMENT_SUFFIX);
    assert_eq!(push(&mut s, "<|message|>{\"args\":\"```cpp\n").0, "tool");
    assert_eq!(
        push(
            &mut s,
            "<|eom|><|start|>assistant to=user<|message|>\n {\"id\":1"
        )
        .0,
        "json"
    );
    assert_eq!(push(&mut s, "<|eot|>").0, "other");
    assert_eq!(push(&mut s, " to=user<|message|>\n fn main() {}").0, "code");
    assert_eq!(push(&mut s, "\n```rust\nfn f() {}"), ("code", Some(0)));
    for id in tok.encode("<|eom|> to=self<|message|>", false) {
        s.feed_token(&tok, id);
    }
    assert_eq!(s.current(), ("code", Some(0)));
    push(&mut s, "<|eot|>");
    assert_eq!(s.languages, 1);
}
#[test]
fn reasoning_and_tools_do_not_inherit_a_requested_output_format() {
    let mut args = super::super::config::Arguments::default();
    args.set("--dfusion-file", "labels.dfusion".into()).unwrap();
    args.set(
        "--dfusion-threshold",
        "code=80%,prose=35%,coding=50%".into(),
    )
    .unwrap();
    let c = Curriculum::new(&args.finish().unwrap().unwrap()).unwrap();
    let tok = framed_tokenizer();
    let prompt = tok.encode("Write a function in Rust", false);
    for recipient in ["self", "ns.lookup"] {
        let reply = tok.encode(
            &format!(" to={recipient}<|message|>A long piece of text inside a separate channel.<|eom|>"),
            true,
        );
        assert_eq!(
            c.automatic_labels(&tok, &prompt, &reply, Source::Assistant),
            0
        );
        assert_eq!(
            c.automatic_labels(&tok, &prompt, &reply, Source::Both),
            1 << c.group("coding")
        );
    }
    let reply = tok.encode(" to=user<|message|>\n fn greet(who: &str) -> String { format!(\"hello {who}\") }<|eot|>", true);
    assert_eq!(
        c.automatic_labels(&tok, &[], &reply, Source::Assistant),
        1 << c.group("code")
    );
    let mut s = Segments::default();
    assert_eq!(s.feed(b"<think>```rust\nfn f() {}").0, "reasoning");
    assert_eq!(s.feed(b"</think>\n{\"v\":").0, "json");
    assert_eq!(s.languages, 0);
    assert_eq!(
        Segments::default().feed(b"</think>\n def start():").0,
        "code"
    );
}
#[test]
fn a_long_unselected_channel_cannot_outvote_the_visible_reply() {
    let mut args = super::super::config::Arguments::default();
    args.set("--dfusion-file", "labels.dfusion".into()).unwrap();
    args.set("--dfusion-threshold", "code=80,json=45".into())
        .unwrap();
    let c = Curriculum::new(&args.finish().unwrap().unwrap()).unwrap();
    let tok = framed_tokenizer();
    let hidden = format!(" to=self<|message|>{}", "planning ".repeat(20));
    let visible = format!("{hidden}<|eom|><|start|>assistant to=user<|message|>");
    let prompt = tok.encode("Write a function in Rust", false);
    assert_eq!(
        c.automatic_labels(&tok, &prompt, &tok.encode(&hidden, true), Source::Both),
        0
    );
    let vote = |text: &str| {
        c.automatic_labels(
            &tok,
            &[],
            &tok.encode(&format!("{visible}{text}"), true),
            Source::Synthetic,
        )
    };
    assert_eq!(vote(""), 0);
    assert_eq!(vote("A plain sentence about trees."), 0);
    assert_eq!(vote(r#"[{"id":1,"name":"test"#), 1 << c.group("json"));
    assert_eq!(vote("fn sum() -> i32 { 42 }"), 1 << c.group("code"));
    // Unmarked prose still counts against the code majority.
    assert_eq!(
        vote("An explanation without any source code, then one line.\n```rust\nfn f() {}"),
        0
    );
}
#[test]
fn selected_reasoning_and_tool_channels_are_scored_on_their_own_content() {
    let mut args = super::super::config::Arguments::default();
    args.set("--dfusion-file", "labels.dfusion".into()).unwrap();
    args.set("--dfusion-threshold", "code=80,reasoning=35,tool=60".into())
        .unwrap();
    let c = Curriculum::new(&args.finish().unwrap().unwrap()).unwrap();
    let tok = framed_tokenizer();
    for (recipient, label) in [("self", "reasoning"), ("my_long_function", "tool")] {
        let reply = format!(" to={recipient}<|message|>a<|eom|>");
        let ids = tok.encode(&reply, true);
        assert_eq!(
            c.automatic_labels(&tok, &[], &ids, Source::Assistant),
            1 << c.group(label)
        );
        let empty = reply.replace(">a<", "><");
        assert_eq!(
            c.automatic_labels(&tok, &[], &tok.encode(&empty, true), Source::Assistant),
            0
        );
        let longer =
            format!("{reply}<|start|>assistant to=user<|message|>fn sum() -> i32 {{ 42 }}");
        assert_eq!(
            c.automatic_labels(&tok, &[], &tok.encode(&longer, true), Source::Assistant),
            1 << c.group("code")
        );
    }
}
#[test]
fn held_out_checks_cannot_supply_the_label_to_the_detector() {
    let mut args = super::super::config::Arguments::default();
    args.set("--dfusion-file", "labels.dfusion".into()).unwrap();
    args.set(
        "--dfusion-threshold",
        "code=80%,prose=35%,coding=45%".into(),
    )
    .unwrap();
    let c = Curriculum::new(&args.finish().unwrap().unwrap()).unwrap();
    let tok = crate::tokenizer::test_tokenizer(&[]);
    let prompt = tok.encode("Write a function in Rust", false);
    let reply = tok.encode("A short paragraph without the requested code.", false);
    let code = c.group("code");
    let prose = c.group("prose");
    let coding = c.group("coding");
    let mut check = LabelCheck::default();
    for answer in [
        "```rust\nfn longest(list: &[i32]) -> usize { 3 }\n```",
        "A long paragraph without any code.",
        "no",
    ] {
        let labels =
            c.automatic_labels(&tok, &prompt, &tok.encode(answer, false), Source::Assistant);
        check.record(Source::Assistant, labels, code);
    }
    assert_eq!((check.matched, check.other, check.unassigned), (1, 1, 1));
    // Without prompt consent neither a coding intent nor a prompt fallback
    // contributes to the held-out label check.
    assert_eq!(
        c.automatic_labels(&tok, &prompt, &reply, Source::Assistant),
        1 << prose
    );
    assert_eq!(
        c.automatic_labels(&tok, &prompt, &reply, Source::Synthetic),
        1 << prose
    );
    assert_eq!(
        c.automatic_labels(&tok, &prompt, &reply, Source::Prompts),
        (1 << coding) | (1 << code)
    );
    assert_eq!(
        c.automatic_labels(&tok, &prompt, &reply, Source::Both),
        (1 << coding) | (1 << prose)
    );
}
#[test]
fn generated_variants_cannot_reuse_a_held_out_case() {
    let mut args = super::super::config::Arguments::default();
    args.set("--dfusion-file", "labels.dfusion".into()).unwrap();
    let mut c = Curriculum::new(&args.finish().unwrap().unwrap()).unwrap();
    let first = c.lesson(3, &[1.], Some(1)).unwrap();
    c.exams.push(first.clone());
    let replacement = c.lesson(3, &[1.], Some(1)).unwrap();
    assert_ne!(first.text, replacement.text);
    assert_eq!(first.group, replacement.group);
    assert!(replacement.text.contains("python"));
    assert!(c.exams.iter().all(|exam| exam.text != replacement.text));
}
#[test]
fn distinguish_task_intent_and_output_kind() {
    let mut a = super::super::config::Arguments::default();
    a.set("--dfusion-file", "labels.dfusion".into()).unwrap();
    a.set(
        "--dfusion-threshold",
        "code=80%,code.cpp=60%,coding=55%,analysis=40%,prose=30%".into(),
    )
    .unwrap();
    let c = Curriculum::new(&a.finish().unwrap().unwrap()).unwrap();
    let (primary, tasks) = c.intent("implement a c++ sort and compare it to radix sort");
    assert_eq!(primary, c.group("code.cpp"));
    assert_eq!(tasks, (1 << c.group("coding")) | (1 << c.group("analysis")));
    assert_eq!(c.intent("not enough information"), (UNCLASSIFIED, 0));
    assert_eq!(
        c.intent("write a compact rust function to merge two arrays")
            .0,
        c.group("code")
    );
    assert_eq!(
        c.intent("write four vivid paragraphs about a sleeping city")
            .0,
        c.group("prose")
    );
    assert_eq!(
        c.intent("write an essay about code review without examples")
            .0,
        c.group("prose")
    );
    assert_eq!(
        c.intent("write an essay about rust code").0,
        c.group("prose")
    );
    assert_eq!(c.intent("do not write code").0, UNCLASSIFIED);
    assert_eq!(
        c.intent("this story contains a python script").0,
        UNCLASSIFIED
    );
    let mut s = Segments::default();
    assert_eq!(s.feed(b"```json\n[1,2,").0, "json");
    assert_eq!(s.feed(b"3]\n```\n").0, "other");
    assert_eq!(s.feed(b"\\(x+y").0, "math_expression");
    assert_eq!(s.feed(b"\\) ```tpc-c\n").1, Some(10));
    assert_eq!(s.languages, 1 << 10);
    assert_eq!(Segments::default().feed(b"fn main() { return; }").0, "code");
    assert_eq!(Segments::default().feed(b"<table>").0, "markup");
    assert_eq!(Segments::default().feed(b"tiny").0, "other");
    let mut s = Segments::default();
    assert_eq!(s.feed(br#"{"a":["}","#).0, "json");
    assert_ne!(s.feed(br#""b"]}"#).0, "json");
}
#[test]
fn specialization_only_replaces_an_unqualified_code_language() {
    let mut args = super::super::config::Arguments::default();
    args.set("--dfusion-file", "labels.dfusion".into()).unwrap();
    let c = Curriculum::new(&args.finish().unwrap().unwrap()).unwrap();
    let cases = |i| c.lesson(i, &[1.], Some(1)).unwrap().text;
    assert!(cases(0).contains("Rust"));
    assert!(cases(3).contains("python"));
    assert!(!cases(3).contains("Rust"));
    assert!(cases(4).contains("paragraph") && !cases(4).contains("python"));
    assert!(cases(5).contains("JSON") && !cases(5).contains("python"));
    assert!(cases(6).contains("solar farm"));
}
#[test]
fn case_and_chunk_boundaries_preserve_categories_and_discovery() {
    let cases: &[(&[u8], &str, Option<usize>)] = &[
        (b"Hello", "other", None),
        (b"Please read the explanation.", "prose", None),
        (b"```JSON\n[{\"answer\":", "json", None),
        (b"```C++\nclass Foo", "code", Some(2)),
        (b"```PY title=example\nprint(", "code", Some(1)),
        (b"```Rust\nfn main()", "code", Some(0)),
        (b"```shell\necho a", "code", Some(9)),
        (b"```HTML\n<section>", "markup", None),
        (b"```LaTeX\nE=", "math_expression", None),
        (b"```new-lang\nlet x =", "code", None),
        (br#"{"message":"} ] \" still text", "age":"#, "json", None),
        (b"compute \\(x^2", "math_expression", None),
        (b"<think>compare two choices", "reasoning", None),
        (b"<tool_call>{\"name\":", "tool", None),
    ];
    for &(bytes, category, lang) in cases {
        for split in 0..=bytes.len() {
            let mut seg = Segments::default();
            seg.feed(&bytes[..split]);
            assert_eq!(
                seg.feed(&bytes[split..]),
                (category, lang),
                "{bytes:?} at split {split}"
            );
            assert_eq!(seg.languages, lang.map_or(0, |n| 1 << n));
        }
    }
}
#[test]
fn mixed_output_and_split_delimiters() {
    let mut s = Segments::default();
    assert_eq!(s.feed(b"Before the example. ").0, "prose");
    assert_eq!(s.feed(b"\n``").0, "prose");
    assert_eq!(s.feed(b"`rust\nfn main() {").1, Some(0));
    assert_eq!(s.feed(b"}\n```\n").0, "prose");
    assert_eq!(s.feed(b"<think>why").0, "reasoning");
    assert_eq!(s.feed(b"</think><tool_call>foo").0, "tool");
    assert_eq!(s.languages, 1);
}
