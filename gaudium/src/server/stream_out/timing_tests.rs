//! Unit tests for client disconnect detection, keep-alive cancellation, cached timings, and thinking resume.

use std::io::Read;
use crate::json::{self, JsonValue};
use super::tests::{ev, pair, payloads, text, timing, writer};
use super::*;

#[test]
fn a_client_that_leaves_is_found_long_before_the_heartbeat() {
    let (tx, rx) = pair();
    let sink = SseSink::new(tx.into());
    let cancel = Arc::new(AtomicBool::new(false));
    let _guard = sink.keep_alive(": ka\n\n".into(), Duration::from_secs(600), cancel.clone()).unwrap();
    thread::sleep(CLIENT_CHECK * 2);
    assert!(!cancel.load(Ordering::Relaxed) && !sink.failed());
    assert_eq!(sink.state().log.len(), 1, "a client that stays gets no early line");
    drop(rx);
    let left = Instant::now();
    while !cancel.load(Ordering::Relaxed) {
        assert!(left.elapsed() < Duration::from_secs(20), "the client that left was not found");
        thread::sleep(Duration::from_millis(5));
    }
    assert!(sink.failed());
}

#[test]
fn a_client_that_closed_only_its_sending_side_keeps_its_stream() {
    let (tx, mut rx) = pair();
    rx.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let sink = SseSink::new(tx.into());
    let cancel = Arc::new(AtomicBool::new(false));
    let guard = sink.keep_alive(": ka\n\n".into(), Duration::from_secs(600), cancel.clone()).unwrap();
    rx.shutdown(std::net::Shutdown::Write).unwrap();
    thread::sleep(CLIENT_CHECK * 4);
    sink.write(b"data: here\n\n").unwrap();
    sink.end();
    // (the last handle closes the connection, which ends the read)
    drop(guard);
    drop(sink);
    let mut raw = String::new();
    rx.read_to_string(&mut raw).unwrap();
    assert!(raw.contains("data: here") && raw.matches(": ka").count() <= 1, "{raw:?}");
    assert!(!cancel.load(Ordering::Relaxed));
}

#[test]
fn keep_alive_goes_out_only_when_the_stream_is_quiet_and_never_after_its_end() {
    let (tx, mut rx) = pair();
    rx.set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .unwrap();
    let sink = SseSink::new(tx.into());
    let cancel = Arc::new(AtomicBool::new(false));
    let every = Duration::from_millis(60);
    let guard = sink
        .keep_alive(": ka\n\n".into(), every, cancel.clone())
        .expect("the keep-alive thread starts");
    // writes closer together than the heartbeat: no keep-alive between them
    for i in 0..10 {
        sink.write(format!("data: {i}\n\n").as_bytes()).unwrap();
        thread::sleep(Duration::from_millis(15));
    }
    // a quiet stream gets keep-alives: wait for two (a fixed sleep is not enough on a
    // loaded machine, where the keep-alive thread may not run for a while)
    let kas = |sink: &SseSink| sink.state().log.iter().filter(|(_, ka)| *ka).count();
    let waited = Instant::now();
    while kas(&sink) < 2 {
        assert!(waited.elapsed() < Duration::from_secs(10), "no keep-alives");
        thread::sleep(Duration::from_millis(5));
    }
    sink.end();
    // nothing is written after the end, by the keep-alive or by the writer
    thread::sleep(every * 2);
    assert!(sink.write(b"data: late\n\n").is_err());
    drop(guard);
    let log = sink.state().log.clone();
    drop(sink);
    let mut raw = String::new();
    rx.read_to_string(&mut raw).unwrap();
    // a keep-alive goes out only after `every` without a write (of data or a keep-alive),
    // measured where the sink wrote, so the machine's load cannot make this fail: when the
    // data writes come closer together than `every`, none falls between them
    for w in log.windows(2) {
        if w[1].1 {
            let quiet = w[1].0 - w[0].0;
            assert!(quiet >= every, "a keep-alive after {quiet:?} of quiet: {log:?}");
        }
    }
    let n = raw.matches(": ka").count();
    assert_eq!(n, log.iter().filter(|(_, ka)| *ka).count(), "{raw:?}");
    assert!(n >= 2, "{n} keep-alives: {raw:?}");
    let data: Vec<_> = raw.match_indices("data: ").map(|(i, _)| &raw[i..i + 7]).collect();
    assert_eq!(data, (0..10).map(|i| format!("data: {i}")).collect::<Vec<_>>());
    assert!(raw.ends_with("0\r\n\r\n"), "{raw:?}");
    assert!(!raw.contains("late"));
    assert!(!cancel.load(Ordering::Relaxed));
}

#[test]
fn a_keep_alive_to_a_client_that_left_cancels_the_request() {
    let (tx, rx) = pair();
    drop(rx);
    let sink = SseSink::new(tx.into());
    let cancel = Arc::new(AtomicBool::new(false));
    let _guard = sink.keep_alive(
        ": ka\n\n".into(),
        Duration::from_millis(10),
        cancel.clone(),
    );
    let t = Instant::now();
    while !cancel.load(Ordering::Relaxed) && t.elapsed() < Duration::from_secs(5) {
        thread::sleep(Duration::from_millis(10));
    }
    assert!(
        cancel.load(Ordering::Relaxed),
        "the failed write cancels the request"
    );
    // and the writer's next write fails at once
    assert!(sink.write(b"data: x\n\n").is_err());
}

/// Block events of one launch keep the order of its tokens: a call that ends and the text
/// after it in the same launch stay two blocks, the call with all of its arguments (#139).
#[test]
fn a_launch_that_ends_a_call_and_starts_text_keeps_both_in_order() {
    use crate::server::outparse::ToolDelta;
    let call = |index: usize, header: bool, arguments: &str| Delta {
        tool_deltas: vec![ToolDelta {
            index,
            header,
            id: format!("call_{index}"),
            name: if header { "f".into() } else { String::new() },
            arguments: arguments.into(),
        }],
        ..Delta::default()
    };
    let tokens = [
        text("", "A."),
        call(0, true, "{\"x\":"),
        call(0, false, "1}"),
        text("", "B."),
        call(1, true, "{\"x\":2}"),
    ];
    // streamed: the first token, then one speculative launch of the other four
    let (tx, rx) = pair();
    let mut w = writer(tx, true, false);
    w.anth = Some(Builder::new(true));
    w.on_event(&ev(LaunchKind::First, 1, 0, 0, 0, 0.0));
    for d in tokens.clone() {
        w.push_token(d);
    }
    w.on_event(&ev(LaunchKind::Step, 5, 1, 4, 4, 30.0));
    assert_eq!(w.chunks, 2);
    let mut b = w.anth.take().unwrap();
    let tail = w.take_held() + &b.close();
    w.write(&tail);
    drop(w);
    let events = payloads(rx);
    let starts: Vec<String> = events
        .iter()
        .filter_map(|e| e.get("content_block"))
        .map(|c| {
            c.get("type")
                .and_then(JsonValue::as_str)
                .unwrap()
                .to_string()
        })
        .collect();
    assert_eq!(starts, ["text", "tool_use", "text", "tool_use"]);
    let args: String = events
        .iter()
        .filter(|e| e.get("index").and_then(JsonValue::as_u64) == Some(1))
        .filter_map(|e| e.get("delta").and_then(|d| d.get("partial_json")))
        .map(|j| j.as_str().unwrap().to_string())
        .collect();
    assert_eq!(args, "{\"x\":1}");
    // not streamed: the same blocks, whole
    let mut w = StreamOut::new(
        None,
        "msg-1",
        "m",
        7,
        false,
        false,
        50,
        true,
        Arc::new(AtomicBool::new(false)),
        ChunkForm::Chat,
    );
    w.anth = Some(Builder::new(true));
    for d in tokens {
        w.push_token(d);
    }
    w.on_event(&ev(LaunchKind::Step, 5, 1, 4, 4, 30.0));
    assert!(w.take_held().is_empty() && w.take_pending().is_empty());
    let mut b = w.anth.take().unwrap();
    b.close();
    let msg = json::parse_json(&b.message("msg-1", "m", "tool_use", "", "{}", "")).unwrap();
    let blocks: Vec<String> = msg
        .get("content")
        .and_then(JsonValue::as_array)
        .unwrap()
        .iter()
        .map(
            |c| match c.get("type").and_then(JsonValue::as_str).unwrap() {
                "text" => c
                    .get("text")
                    .and_then(JsonValue::as_str)
                    .unwrap()
                    .to_string(),
                _ => c.get("input").unwrap().dump(),
            },
        )
        .collect();
    assert_eq!(blocks, ["A.", "{\"x\":1}", "B.", "{\"x\":2}"]);
}

fn timing_f64(v: &JsonValue, k: &str) -> Option<f64> {
    v.get("timings")
        .and_then(|t| t.get(k))
        .and_then(JsonValue::as_f64)
}

#[test]
fn cached_prompt_timings_match_final_completion_across_all_intermediate_chunks() {
    let total_prompt = 28_296u64;
    let reused = 28_160u64;
    let uncached = total_prompt - reused;
    let ttft_ms = 67.07f64;

    let (tx, rx) = pair();
    let mut w = StreamOut::new(
        Some(SseSink::new(tx.into())),
        "chatcmpl-cache",
        "m",
        7,
        true,
        false,
        total_prompt,
        true,
        Arc::new(AtomicBool::new(false)),
        ChunkForm::Chat,
    );
    let with_cache = |kind: LaunchKind, gen: u64, launches: u64, ms: f64| LaunchEvent {
        ttft_ms,
        prefill_pos: total_prompt,
        prompt_cached: reused,
        ..ev(kind, gen, launches, 0, 0, ms)
    };
    w.on_event(&with_cache(LaunchKind::Prefill, 0, 0, 0.0));
    assert_eq!(w.timings().cache_n, reused);
    assert_eq!(w.timings().prompt_n, uncached);

    w.on_event(&with_cache(LaunchKind::First, 1, 0, 0.0));
    w.push_token(text("", "Hello"));
    for (i, piece) in [" world", "!"].iter().enumerate() {
        w.push_token(text("", piece));
        w.on_event(&with_cache(
            LaunchKind::Step,
            2 + i as u64,
            1 + i as u64,
            10.0 * (i + 1) as f64,
        ));
    }
    drop(w);

    let final_timings = Timings {
        prompt_ms: ttft_ms,
        predicted_n: 3,
        predicted_ms: 20.0,
        launches: Some(2),
        ..Timings::of_prompt(total_prompt, reused)
    };
    let fin = json::parse_json(&format!("{{\"timings\":{}}}", final_timings.json())).unwrap();
    let fin_pps = timing_f64(&fin, "prompt_per_second").unwrap();
    let expected_pps = 1e3 * uncached as f64 / ttft_ms;
    let inflated_pps = 1e3 * total_prompt as f64 / ttft_ms;
    assert!((fin_pps - expected_pps).abs() < 0.02, "{fin_pps} vs {expected_pps}");
    assert!(fin_pps < inflated_pps / 100.0);

    let chunks = payloads(rx);
    assert_eq!(chunks.len(), 3);
    for (i, c) in chunks.iter().enumerate() {
        assert_eq!(timing(c, "cache_n"), Some(reused), "chunk {i}: {}", c.dump());
        assert_eq!(timing(c, "prompt_n"), Some(uncached), "chunk {i}: {}", c.dump());
        assert_eq!(
            timing_f64(c, "prompt_per_second"),
            Some(fin_pps),
            "chunk {i} must match final prompt_per_second with zero jump: {}",
            c.dump()
        );
    }
}

#[test]
fn prompt_cached_is_preserved_when_subsequent_decode_events_omit_it() {
    let total_prompt = 28_296u64;
    let reused = 28_160u64;
    let uncached = total_prompt - reused;
    let ttft_ms = 67.07f64;

    // Case 1: Prefill sets prompt_cached; First and Step carry 0.
    let (tx, rx) = pair();
    let mut w = StreamOut::new(
        Some(SseSink::new(tx.into())),
        "chatcmpl-1",
        "m",
        7,
        true,
        true,
        total_prompt,
        true,
        Arc::new(AtomicBool::new(false)),
        ChunkForm::Chat,
    );
    w.on_event(&LaunchEvent {
        prefill_pos: reused,
        prompt_cached: reused,
        request_ms: 1.0,
        ..ev(LaunchKind::Prefill, 0, 0, 0, 0, 0.0)
    });
    assert_eq!(w.timings().cache_n, reused);
    assert_eq!(w.timings().prompt_n, uncached);
    w.on_event(&LaunchEvent {
        ttft_ms,
        prompt_cached: 0,
        ..ev(LaunchKind::First, 1, 0, 0, 0, 0.0)
    });
    w.push_token(text("", "A"));
    w.push_token(text("", "B"));
    w.on_event(&LaunchEvent {
        ttft_ms,
        prompt_cached: 0,
        ..ev(LaunchKind::Step, 2, 1, 0, 0, 12.0)
    });
    drop(w);
    let chunks = payloads(rx);
    assert_eq!(chunks.len(), 3, "progress + 2 text chunks");
    assert_eq!(
        chunks[0]
            .get("prompt_progress")
            .and_then(|p| p.get("cache"))
            .and_then(JsonValue::as_u64),
        Some(reused)
    );
    let expected_pps = (1e3 * uncached as f64 / ttft_ms * 100.0).round() / 100.0;
    for c in &chunks[1..] {
        assert_eq!(timing(c, "cache_n"), Some(reused), "{}", c.dump());
        assert_eq!(timing(c, "prompt_n"), Some(uncached), "{}", c.dump());
        assert!(
            (timing_f64(c, "prompt_per_second").unwrap() - expected_pps).abs() < 0.02,
            "{}",
            c.dump()
        );
    }

    // Case 2: First sets prompt_cached; Step carries 0.
    let (tx, rx) = pair();
    let mut w = StreamOut::new(
        Some(SseSink::new(tx.into())),
        "chatcmpl-2",
        "m",
        7,
        true,
        false,
        total_prompt,
        true,
        Arc::new(AtomicBool::new(false)),
        ChunkForm::Chat,
    );
    w.on_event(&LaunchEvent {
        ttft_ms,
        prompt_cached: reused,
        ..ev(LaunchKind::First, 1, 0, 0, 0, 0.0)
    });
    w.push_token(text("", "A"));
    w.push_token(text("", "B"));
    w.on_event(&LaunchEvent {
        ttft_ms,
        prompt_cached: 0,
        ..ev(LaunchKind::Step, 2, 1, 0, 0, 12.0)
    });
    drop(w);
    for c in payloads(rx) {
        assert_eq!(timing(&c, "cache_n"), Some(reused), "{}", c.dump());
        assert_eq!(timing(&c, "prompt_n"), Some(uncached), "{}", c.dump());
    }

    // Case 3: No decode launch feed (feed == false), Prefill carried prompt_cached.
    let (tx, rx) = pair();
    let mut w = StreamOut::new(
        Some(SseSink::new(tx.into())),
        "chatcmpl-3",
        "m",
        7,
        true,
        false,
        total_prompt,
        false,
        Arc::new(AtomicBool::new(false)),
        ChunkForm::Chat,
    );
    w.on_event(&LaunchEvent {
        prefill_pos: reused,
        prompt_cached: reused,
        ..ev(LaunchKind::Prefill, 0, 0, 0, 0, 0.0)
    });
    w.push_token(text("", "A"));
    drop(w);
    let chunks = payloads(rx);
    assert_eq!(chunks.len(), 1);
    assert_eq!(timing(&chunks[0], "cache_n"), Some(reused));
    assert_eq!(timing(&chunks[0], "prompt_n"), Some(uncached));
}

#[test]
fn thinking_cut_trims_speculative_previews_and_resume_keeps_launch_totals() {
    let (tx, rx) = pair();
    let mut w = writer(tx, true, true).with_ghost(true);
    w.push_token(text("a", ""));
    w.on_event(&ev(LaunchKind::First, 1, 0, 0, 0, 0.0));
    w.on_ghost(&["b".into(), "c".into(), "d".into()], 3, false);
    w.push_token(text("b", ""));
    w.cut_thinking(1);
    w.push_token(text("", ""));
    w.on_ghost(&["dropped".into()], 1, true);
    w.on_event(&LaunchEvent {
        launch_emitted: 4,
        launch_drafted: 3,
        launch_accepted: 3,
        ..ev(LaunchKind::Step, 5, 1, 3, 3, 10.0)
    });
    w.resume_thinking(true);
    w.on_event(&ev(LaunchKind::Prefill, 0, 0, 0, 0, 0.0));
    w.on_event(&LaunchEvent {
        request_ms: 25.0,
        ttft_ms: 25.0,
        ..ev(LaunchKind::First, 1, 0, 0, 0, 0.0)
    });
    w.push_token(text("", "answer"));
    w.push_token(text("", "!"));
    w.on_event(&LaunchEvent {
        request_ms: 28.0,
        ..ev(LaunchKind::Step, 2, 1, 1, 0, 3.0)
    });
    let t = w.timings();
    assert_eq!((t.predicted_n, t.launches), (5, Some(2)));
    assert_eq!((t.draft_n, t.draft_n_accepted), (4, 3));
    assert_eq!((t.prompt_ms, t.predicted_ms), (80.0, 38.0));
    drop(w);
    let c = payloads(rx);
    assert_eq!(c.len(), 5);
    assert_eq!(timing(&c[2], "predicted_n"), Some(3));
    assert_eq!(timing(&c[3], "predicted_n"), Some(4));
    assert_eq!(timing(&c[3], "launches"), Some(1));
    let g = c[2].get("gaudium_ghost").unwrap();
    assert!(g.get("draft").is_none());
    let settle = g.get("settle").unwrap();
    assert_eq!(settle.get("solid").and_then(JsonValue::as_u64), Some(1));
    assert_eq!(settle.get("faded").and_then(JsonValue::as_u64), Some(2));
}

#[test]
fn thinking_close_replaces_an_already_reported_token_and_keeps_lane_offsets() {
    let (tx, rx) = pair();
    let mut w = writer(tx, true, false);
    w.on_event(&ev(LaunchKind::First, 1, 0, 0, 0, 0.0));
    w.push_token(text("hi", ""));
    w.on_event(&ev(LaunchKind::Step, 2, 1, 0, 0, 5.0));
    w.cut_thinking(2);
    w.push_token(text("", ""));
    w.push_token(text("", ""));
    w.resume_thinking(false);
    w.on_event(&ev(LaunchKind::First, 4, 1, 0, 0, 16.0));
    w.push_token(text("", "answer"));
    drop(w);
    let c = payloads(rx);
    assert_eq!(c.len(), 3);
    assert_eq!(timing(&c[1], "predicted_n"), Some(3));
    assert_eq!(timing(&c[2], "predicted_n"), Some(4));
    assert_eq!(timing(&c[2], "launches"), Some(1));
}

#[test]
fn resumed_run_after_first_token_does_not_overwrite_prompt_cached() {
    for run1_cached in [0u64, 24u64] {
        let (tx, rx) = pair();
        let mut w = writer(tx, true, false);
        w.on_event(&LaunchEvent {
            prompt_cached: run1_cached,
            ..ev(LaunchKind::First, 1, 0, 0, 0, 0.0)
        });
        w.push_token(text("think", ""));
        // a resumed run (thinking budget) reuses more tokens than the original prompt
        w.on_event(&LaunchEvent {
            prompt_cached: 48,
            ..ev(LaunchKind::Prefill, 0, 0, 0, 0, 0.0)
        });
        w.on_event(&LaunchEvent {
            prompt_cached: 48,
            ..ev(LaunchKind::First, 2, 0, 0, 0, 10.0)
        });
        w.push_token(text("", "answer"));
        drop(w);
        let chunks = payloads(rx);
        assert_eq!(chunks.len(), 2);
        for c in chunks {
            assert_eq!(timing(&c, "cache_n"), Some(run1_cached));
            assert_eq!(timing(&c, "prompt_n"), Some(50 - run1_cached));
        }
    }
}
