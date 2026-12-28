//! Unit tests for launch-aligned streaming, ghost drafts, prefill progress, and tool fragments.

use super::writer::take_whole_chars;
use super::*;

#[test]
fn a_character_spread_over_tokens_is_the_text_of_the_token_that_ends_it() {
    let mut pending = Vec::new();
    let mut text = |bytes: &[u8]| {
        pending.extend_from_slice(bytes);
        take_whole_chars(&mut pending)
    };
    // "é" then a four-byte emoji cut 1 + 3, then a CJK character cut 2 + 1 after an ASCII letter
    let emoji = "😀".as_bytes();
    let han = "我".as_bytes();
    assert_eq!(text("é".as_bytes()), "é");
    assert_eq!(text(&emoji[..1]), "");
    assert_eq!(text(&emoji[1..]), "😀");
    assert_eq!(text(&[b"a".as_slice(), &han[..2]].concat()), "a");
    assert_eq!(text(&han[2..]), "我");
    // bytes that can never be a character do not hold the rest back
    assert_eq!(text(&[0xff, b'b']), "\u{FFFD}b");
    assert_eq!(text(&[0xe6, 0x88, b'c']), "\u{FFFD}c");
    assert!(pending.is_empty());
}
use crate::json::{self, JsonValue};
use std::io::Read;
use std::net::{TcpListener, TcpStream};

pub(super) fn pair() -> (TcpStream, TcpStream) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let a = TcpStream::connect(l.local_addr().unwrap()).unwrap();
    let (b, _) = l.accept().unwrap();
    (a, b)
}

/// Reads everything the writer sent and returns the JSON payload of every `data:` line.
pub(super) fn payloads(mut rx: TcpStream) -> Vec<JsonValue> {
    let mut raw = String::new();
    rx.read_to_string(&mut raw).unwrap();
    raw.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .map(|d| json::parse_json(d).expect("valid chunk JSON"))
        .collect()
}

pub(super) fn ev(
    kind: LaunchKind,
    gen_tokens: u64,
    launches: u64,
    drafted: u64,
    accepted: u64,
    ms: f64,
) -> LaunchEvent {
    LaunchEvent {
        kind,
        gen_tokens,
        launches,
        drafted,
        accepted,
        launch_emitted: 0,
        launch_drafted: 0,
        launch_accepted: 0,
        decode_ms: ms,
        ttft_ms: 80.0,
        prefill_pos: 50,
        prompt_cached: 0,
        request_ms: 0.0,
    }
}

pub(super) fn writer(tx: TcpStream, feed: bool, progress: bool) -> StreamOut {
    StreamOut::new(
        Some(SseSink::new(tx.into())),
        "chatcmpl-1",
        "m",
        7,
        true,
        progress,
        50,
        feed,
        Arc::new(AtomicBool::new(false)),
        ChunkForm::Chat,
    )
}

/// A writer's text chunks carry its choice's index, in the chat and the text-completion
/// shapes alike (the native shape has no choices).
#[test]
fn text_chunks_carry_the_writers_choice_index() {
    for (form, key) in [(ChunkForm::Chat, "delta"), (ChunkForm::Text, "text")] {
        let w = StreamOut::new(None, "x", "m", 7, false, false, 5, false, Arc::new(AtomicBool::new(false)), form)
            .with_index(2);
        let chunk = w.text_chunk(Some(&text("", "hi")), "");
        let body = chunk.strip_prefix("data: ").unwrap().trim_end();
        let j = json::parse_json(body).unwrap();
        let c = &j.get("choices").and_then(JsonValue::as_array).unwrap()[0];
        assert_eq!(c.get("index").and_then(JsonValue::as_u64), Some(2), "{chunk}");
        assert!(c.get(key).is_some(), "{chunk}");
    }
}

pub(super) fn text(reasoning: &str, content: &str) -> Delta {
    Delta {
        reasoning: reasoning.into(),
        content: content.into(),
        ..Delta::default()
    }
}

pub(super) fn timing(v: &JsonValue, k: &str) -> Option<u64> {
    v.get("timings")
        .and_then(|t| t.get(k))
        .and_then(JsonValue::as_u64)
}

pub(super) fn content(v: &JsonValue) -> String {
    v.get("choices")
        .and_then(JsonValue::as_array)
        .and_then(|c| c[0].get("delta"))
        .and_then(|d| d.get("content"))
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string()
}

#[test]
fn speculative_launches_go_out_as_one_chunk_each() {
    let (tx, rx) = pair();
    let mut w = writer(tx, true, false);
    // the first token: reported, then handed over
    w.on_event(&ev(LaunchKind::First, 1, 0, 0, 0, 0.0));
    w.push_token(text("", "A"));
    // launch 1 commits three tokens, then reports itself
    for t in ["b", "c", "d"] {
        w.push_token(text("", t));
    }
    w.on_event(&ev(LaunchKind::Step, 4, 1, 7, 2, 30.0));
    // launch 2: one token whose bytes the decoder held back
    w.push_token(text("", ""));
    w.on_event(&ev(LaunchKind::Step, 5, 2, 14, 2, 60.0));
    // launch 3: two tokens
    w.push_token(text("", "e"));
    w.push_token(text("", "f"));
    w.on_event(&ev(LaunchKind::Step, 7, 3, 21, 3, 90.0));
    assert_eq!(w.chunks, 4);
    assert!(w.take_pending().is_empty());
    drop(w);

    let c = payloads(rx);
    assert_eq!(c.len(), 4);
    assert_eq!(
        c.iter().map(content).collect::<Vec<_>>(),
        vec!["A", "bcd", "", "ef"]
    );
    let seq: Vec<(u64, u64)> = c
        .iter()
        .map(|v| {
            (
                timing(v, "predicted_n").unwrap(),
                timing(v, "launches").unwrap(),
            )
        })
        .collect();
    assert_eq!(seq, vec![(1, 0), (4, 1), (5, 2), (7, 3)]);
    assert_eq!(timing(&c[3], "draft_n"), Some(21));
    assert_eq!(timing(&c[3], "draft_n_accepted"), Some(3));
    assert_eq!(timing(&c[0], "prompt_n"), Some(50));
    // every chunk shows whole launches: tokens per launch = the differences
    let bars: Vec<u64> = seq.windows(2).map(|w| w[1].0 - w[0].0).collect();
    assert_eq!(bars, vec![3, 1, 2]);
}

#[test]
fn one_token_steps_report_the_launch_before_the_token() {
    let (tx, rx) = pair();
    let mut w = writer(tx, true, false);
    w.on_event(&ev(LaunchKind::First, 1, 0, 0, 0, 0.0));
    w.push_token(text("think", ""));
    for (i, t) in ["x", "y"].iter().enumerate() {
        w.on_event(&ev(
            LaunchKind::Step,
            2 + i as u64,
            1 + i as u64,
            0,
            0,
            25.0 * (i + 1) as f64,
        ));
        w.push_token(text("", t));
    }
    drop(w);
    let c = payloads(rx);
    let seq: Vec<(u64, u64)> = c
        .iter()
        .map(|v| {
            (
                timing(v, "predicted_n").unwrap(),
                timing(v, "launches").unwrap(),
            )
        })
        .collect();
    assert_eq!(seq, vec![(1, 0), (2, 1), (3, 2)]);
    let d0 = c[0].get("choices").and_then(JsonValue::as_array).unwrap()[0]
        .get("delta")
        .unwrap();
    assert_eq!(
        d0.get("reasoning_content").and_then(JsonValue::as_str),
        Some("think")
    );
    assert_eq!(content(&c[1]), "x");
}

#[test]
fn without_a_launch_feed_every_token_is_a_chunk_and_no_launch_count_is_claimed() {
    let (tx, rx) = pair();
    let mut w = writer(tx, false, false);
    w.push_token(text("", "a"));
    w.push_token(text("", "b"));
    drop(w);
    let c = payloads(rx);
    assert_eq!(c.len(), 2);
    assert_eq!(timing(&c[1], "predicted_n"), Some(2));
    assert!(c[1].get("timings").unwrap().get("launches").is_none());
    assert!(c[1].get("timings").unwrap().get("draft_n").is_none());
}

/// The launches of a short speculative reply: the first token, then two steps of two
/// tokens (one accepted draft each). `ghosts`: hand the writer the drafts the engine would.
pub(super) fn ghost_run(w: &mut StreamOut, ghosts: bool) {
    let step = |gen: u64, n: u64| LaunchEvent {
        launch_emitted: 2,
        launch_drafted: 3,
        launch_accepted: 1,
        ..ev(LaunchKind::Step, gen, n, 3 * n, n, 5.0)
    };
    let s = |x: &[&str]| x.iter().map(|v| v.to_string()).collect::<Vec<_>>();
    w.push_token(text("", "A"));
    w.on_event(&ev(LaunchKind::First, 1, 0, 0, 0, 0.0));
    if ghosts {
        // step 1 launched with nothing in flight: its drafts go at once
        w.on_ghost(&s(&["b", "x", "y"]), 3, false);
    }
    w.push_token(text("", "b"));
    w.push_token(text("", "c"));
    if ghosts {
        // step 2 was in flight when step 1 landed: its drafts go with step 1's report
        w.on_ghost(&s(&["d", "z"]), 3, true);
    }
    w.on_event(&step(3, 1));
    w.push_token(text("", "d"));
    w.push_token(text("", "e"));
    w.on_event(&step(5, 2));
}

pub(super) fn raw(mut rx: TcpStream) -> String {
    let mut s = String::new();
    rx.read_to_string(&mut s).unwrap();
    s
}

#[test]
fn ghost_drafts_go_before_their_step_and_settle_with_it() {
    let (tx, rx) = pair();
    let mut w = writer(tx, true, false).with_ghost(true);
    ghost_run(&mut w, true);
    drop(w);
    let c = payloads(rx);
    assert_eq!(c.len(), 4, "first token, a ghost of its own, two steps");
    let g = |i: usize| c[i].get("gaudium_ghost");
    assert!(g(0).is_none());
    // the ghost of step 1 has no text and no choice
    assert_eq!(c[1].get("choices").and_then(JsonValue::as_array).map(|a| a.len()), Some(0));
    let d = g(1).unwrap().get("draft").unwrap();
    assert_eq!(d.get("width").and_then(JsonValue::as_u64), Some(3));
    assert_eq!(d.get("tokens").and_then(JsonValue::as_array).map(|a| a.len()), Some(3));
    assert!(g(1).unwrap().get("settle").is_none());
    // step 1's chunk: its text, its settling (one of three became text), step 2's drafts
    let content = c[2]
        .get("choices")
        .and_then(JsonValue::as_array)
        .and_then(|a| a.first())
        .and_then(|x| x.get("delta"))
        .and_then(|d| d.get("content"))
        .and_then(JsonValue::as_str);
    assert_eq!(content, Some("bc"));
    let st = g(2).unwrap().get("settle").unwrap();
    assert_eq!(st.get("solid").and_then(JsonValue::as_u64), Some(1));
    assert_eq!(st.get("faded").and_then(JsonValue::as_u64), Some(2));
    assert!(g(2).unwrap().get("draft").is_some());
    // step 2's chunk settles step 2's drafts and shows nothing new
    let st = g(3).unwrap().get("settle").unwrap();
    assert_eq!(st.get("solid").and_then(JsonValue::as_u64), Some(1));
    assert_eq!(st.get("faded").and_then(JsonValue::as_u64), Some(1));
    assert!(g(3).unwrap().get("draft").is_none());
}

/// A writer that did not ask writes the same bytes as before the feature, also when the
/// engine hands it drafts; one that asked but got none writes them too.
#[test]
fn without_ghost_drafts_the_stream_is_byte_identical() {
    let run = |ghost: Option<bool>, drafts: bool| {
        let (tx, rx) = pair();
        let w = writer(tx, true, false);
        let mut w = match ghost {
            Some(on) => w.with_ghost(on),
            None => w,
        };
        ghost_run(&mut w, drafts);
        drop(w);
        raw(rx)
    };
    let before = run(None, false);
    assert!(!before.contains("gaudium_ghost"));
    assert_eq!(run(Some(false), true), before);
    assert_eq!(run(None, true), before);
    assert_eq!(run(Some(true), false), before);
    assert_ne!(run(Some(true), true), before);
}

#[test]
fn prefill_progress_is_sent_only_when_asked_for() {
    let (tx, rx) = pair();
    let mut w = writer(tx, true, true);
    let mut p = ev(LaunchKind::Prefill, 0, 0, 0, 0, 0.0);
    p.prefill_pos = 25;
    p.request_ms = 12.0;
    w.on_event(&p);
    p.prefill_pos = 50; // the last tile is always reported
    w.on_event(&p);
    assert_eq!(w.timings().predicted_n, 0, "progress is not a launch");
    drop(w);
    let c = payloads(rx);
    assert_eq!(c.len(), 2);
    let pr = c[1].get("prompt_progress").unwrap();
    assert_eq!(pr.get("total").and_then(JsonValue::as_u64), Some(50));
    assert_eq!(pr.get("processed").and_then(JsonValue::as_u64), Some(50));

    let (tx, rx) = pair();
    let mut w = writer(tx, true, false);
    w.on_event(&p);
    drop(w);
    assert!(payloads(rx).is_empty());
}

#[test]
fn tool_call_fragments_go_out_with_their_launch() {
    use crate::server::outparse::ToolDelta;
    let (tx, rx) = pair();
    let mut w = writer(tx, true, false);
    // a forced call's opening belongs to no token: it goes out with the first launch
    w.add(Delta {
        tool_deltas: vec![ToolDelta {
            index: 0,
            header: true,
            id: "call_x".into(),
            name: "f".into(),
            arguments: String::new(),
        }],
        ..Delta::default()
    });
    w.on_event(&ev(LaunchKind::First, 1, 0, 0, 0, 0.0));
    let mut d = text("", "");
    d.push_tool_delta(ToolDelta {
        index: 0,
        arguments: "{\"a\":".into(),
        ..ToolDelta::default()
    });
    d.push_tool_delta(ToolDelta {
        index: 0,
        arguments: "1}".into(),
        ..ToolDelta::default()
    });
    w.push_token(d);
    assert!(w.take_pending().is_empty());
    drop(w);
    let c = payloads(rx);
    assert_eq!(c.len(), 1);
    let calls = c[0].get("choices").and_then(JsonValue::as_array).unwrap()[0]
        .get("delta")
        .and_then(|d| d.get("tool_calls"))
        .and_then(JsonValue::as_array)
        .unwrap()
        .to_vec();
    // fragments of one call join: the header carries the arguments that came with it
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].get("index").and_then(JsonValue::as_u64), Some(0));
    assert_eq!(
        calls[0].get("id").and_then(JsonValue::as_str),
        Some("call_x")
    );
    assert_eq!(
        calls[0].get("type").and_then(JsonValue::as_str),
        Some("function")
    );
    let f0 = calls[0].get("function").unwrap();
    assert_eq!(f0.get("name").and_then(JsonValue::as_str), Some("f"));
    assert_eq!(
        f0.get("arguments").and_then(JsonValue::as_str),
        Some("{\"a\":1}")
    );
    // a later fragment of the same call carries only its index and text
    let later = Delta {
        tool_deltas: vec![ToolDelta {
            index: 0,
            arguments: ",".into(),
            ..ToolDelta::default()
        }],
        ..Delta::default()
    };
    let j = json::parse_json(&delta_json(&later)).unwrap();
    let t = &j.get("tool_calls").and_then(JsonValue::as_array).unwrap()[0];
    assert!(t.get("id").is_none() && t.get("type").is_none());
    assert_eq!(
        t.get("function")
            .and_then(|f| f.get("arguments"))
            .and_then(JsonValue::as_str),
        Some(",")
    );
}

