//! The repetition guard through the server (`loop_guard.rs`): a reply that repeats a passage
//! over and over is cut, and the cut is the same reply whatever serves the request (the engine
//! alone, a lane of an engine that serves its lanes one at a time, a lane of an engine with
//! batched steps), whether its launches commit one token (`K = 0`) or several (speculative), and
//! whether it stops at the flag or runs its launch to the end. A reply that does not loop is the
//! reply the engine wrote.

use super::launch_feed_tests::{step_harness, Mode};
use super::*;

/// What comes before the loop: the reasoning, its marker and the start of the answer.
const LEAD: &str = "hm</think>\n\nIntro text. ";
/// The repeated passage: five tokens of the test tokenizer (one per byte).
const UNIT: &str = "abc;\n";
/// A request's own thresholds: a passage at least four times, and at least 32 repeated tokens.
const LOW: &str = r#""gaudium_loop_guard":{"repeats":4,"tokens":32}"#;

/// A reply that falls into a loop of [`UNIT`].
fn looping_reply() -> String {
    format!("{LEAD}{}", UNIT.repeat(200))
}

/// The answer the guard leaves of [`looping_reply`] under [`LOW`]: the first copy, then 32
/// tokens that repeat it (the run of period 5 reaches 32 on the 37th token of the loop).
fn cut_answer() -> String {
    format!("Intro text. {}ab", UNIT.repeat(7))
}

/// The tokens the guard leaves of [`looping_reply`] under [`LOW`].
fn cut_tokens(tok: &Tokenizer) -> Vec<i32> {
    let n = tok.encode(LEAD, true).len() + 37;
    tok.encode(&looping_reply(), true)[..n].to_vec()
}

#[test]
fn a_looping_reply_is_cut_and_ends_as_a_length_stop() {
    let h = harness();
    let tok = Arc::clone(&h.state.models[0].tokenizer);
    let want = cut_tokens(&tok);
    h.script(&looping_reply());
    let (status, r) = h.chat(&format!(r#","max_tokens":4000,"gaudium_return_tokens":true,{LOW}"#));
    assert_eq!(status, 200, "{}", r.dump());
    assert_eq!(s(&r, &["choices", "0", "message", "content"]), cut_answer());
    assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "length");
    assert_eq!(at(&r, &["gaudium", "tokens"]).dump(), ids_json(&want));
    assert_eq!(
        at(&r, &["usage", "completion_tokens"]).as_u64(),
        Some(want.len() as u64)
    );
    // the details say that the guard cut the reply, and where
    let g = at(&r, &["gaudium", "loop_guard"]);
    assert_eq!(at(g, &["cut"]), &JsonValue::Bool(true));
    assert_eq!(at(g, &["period"]).as_u64(), Some(5));
    assert_eq!(at(g, &["repeated_tokens"]).as_u64(), Some(32));
    assert_eq!(at(g, &["at_token"]).as_u64(), Some(want.len() as u64));
}

/// The cut does not depend on what serves the request or on how many tokens a launch commits:
/// the step engine here runs every launch to its end (it never reads the stop flag), so the
/// tokens of the cut launch after the cut are dropped by the server.
#[test]
fn the_cut_is_the_same_for_every_serving_mode_and_launch_size() {
    for mode in [Mode::Single, Mode::LanesSerial, Mode::LanesBatched] {
        for k in [1, 4, 16] {
            let label = format!("{mode:?} k={k}");
            let h = step_harness(ModelFamily::Qwen35Dense, mode, k);
            let tok = Arc::clone(&h.state.models[0].tokenizer);
            let want = cut_tokens(&tok);
            h.script(&looping_reply());
            let (status, r) =
                h.chat(&format!(r#","max_tokens":4000,"gaudium_return_tokens":true,{LOW}"#));
            assert_eq!(status, 200, "{label}: {}", r.dump());
            assert_eq!(s(&r, &["choices", "0", "message", "content"]), cut_answer(), "{label}");
            assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "length", "{label}");
            assert_eq!(at(&r, &["gaudium", "tokens"]).dump(), ids_json(&want), "{label}");
            assert_eq!(
                at(&r, &["usage", "completion_tokens"]).as_u64(),
                Some(want.len() as u64),
                "{label}"
            );
            assert_eq!(
                at(&r, &["gaudium", "loop_guard", "at_token"]).as_u64(),
                Some(want.len() as u64),
                "{label}"
            );
            // streamed: the same text, the same ending, the details on the last chunk
            h.script(&looping_reply());
            let (status, body) = h.post(
                "/v1/chat/completions",
                &format!(
                    r#"{{"stream":true,"max_tokens":4000,{LOW},"messages":[{{"role":"user","content":"Hi"}}]}}"#
                ),
            );
            assert_eq!(status, 200, "{label}: {body}");
            let st = collect_chat_stream(&body);
            assert_eq!(st.content, cut_answer(), "{label}");
            assert_eq!(st.finish, "length", "{label}");
            assert!(st.done, "{label}");
            let details = body
                .lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .filter(|l| *l != "[DONE]")
                .filter_map(|l| json::parse_json(l).ok())
                .find_map(|e| e.get("gaudium").cloned())
                .unwrap_or_else(|| panic!("{label}: no details in {body}"));
            assert_eq!(at(&details, &["loop_guard", "period"]).as_u64(), Some(5), "{label}");
        }
    }
}

/// The guard is on without a flag and without a request field, at the documented defaults.
#[test]
fn the_guard_is_on_by_default() {
    let h = harness();
    let (status, text) = h.get("/props");
    assert_eq!(status, 200, "{text}");
    let props = json::parse_json(&text).unwrap();
    let p = at(&props, &["loop_guard"]);
    assert_eq!(at(p, &["enabled"]), &JsonValue::Bool(true));
    let (repeats, tokens) = (
        at(p, &["repeats"]).as_u64().unwrap(),
        at(p, &["tokens"]).as_u64().unwrap(),
    );
    assert_eq!(
        (repeats, tokens),
        (loop_guard::DEFAULT_REPEATS, loop_guard::DEFAULT_TOKENS)
    );
    // a seven-token passage, far more often than the default allows
    let lead = "hm</think>\n\nSure: ";
    let unit = "x = 1;\n";
    h.script(&format!("{lead}{}", unit.repeat(1000)));
    let tok = Arc::clone(&h.state.models[0].tokenizer);
    let (status, r) = h.chat(r#","max_tokens":12000"#);
    assert_eq!(status, 200, "{}", r.dump());
    assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "length");
    let g = at(&r, &["gaudium", "loop_guard"]);
    assert_eq!(at(g, &["period"]).as_u64(), Some(7));
    assert_eq!(at(g, &["repeated_tokens"]).as_u64(), Some(tokens));
    // the first copy, then `tokens` tokens that repeat it
    let want = tok.encode(lead, true).len() as u64 + 7 + tokens;
    assert_eq!(at(g, &["at_token"]).as_u64(), Some(want));
    assert_eq!(at(&r, &["usage", "completion_tokens"]).as_u64(), Some(want));
}

/// A reply that repeats itself less than the thresholds ask is the reply the engine wrote, with
/// the guard on or off.
#[test]
fn a_reply_below_the_thresholds_is_left_whole() {
    // six copies of the passage: 25 repeated tokens, under the 32 that `LOW` asks for
    let reply = format!("{LEAD}{}Done.", UNIT.repeat(6));
    let mut got = Vec::new();
    for field in [LOW, r#""gaudium_loop_guard":false"#, r#""gaudium_loop_guard":true"#] {
        let h = harness();
        h.script(&reply);
        let (status, r) = h.chat(&format!(r#","max_tokens":4000,"gaudium_return_tokens":true,{field}"#));
        assert_eq!(status, 200, "{}", r.dump());
        assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "stop", "{field}");
        assert!(at(&r, &["gaudium"]).get("loop_guard").is_none(), "{field}");
        got.push((
            s(&r, &["choices", "0", "message", "content"]).to_string(),
            at(&r, &["gaudium", "tokens"]).dump(),
        ));
    }
    assert_eq!(got[0].0, format!("Intro text. {}Done.", UNIT.repeat(6)));
    assert_eq!(got[0], got[1]);
    assert_eq!(got[0], got[2]);
}

/// A request may turn the guard off for itself: the looping reply then runs to its own end.
#[test]
fn a_request_may_turn_the_guard_off() {
    let h = harness();
    h.script(&looping_reply());
    let (status, r) = h.chat(r#","max_tokens":4000,"gaudium_loop_guard":false"#);
    assert_eq!(status, 200, "{}", r.dump());
    assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "stop");
    assert_eq!(
        s(&r, &["choices", "0", "message", "content"]),
        format!("Intro text. {}", UNIT.repeat(200))
    );
    assert!(at(&r, &["gaudium"]).get("loop_guard").is_none());
}

/// Of two choices, only the one that loops is cut.
#[test]
fn only_the_looping_choice_is_cut() {
    for h in [harness(), lane_harness(2)] {
        h.script(&looping_reply());
        h.script("b</think>\n\nTwo and more.");
        let (status, r) = h.chat(&format!(r#","n":2,"temperature":0.5,"seed":1,"max_tokens":4000,{LOW}"#));
        assert_eq!(status, 200, "{}", r.dump());
        assert_eq!(s(&r, &["choices", "0", "message", "content"]), cut_answer());
        assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "length");
        assert_eq!(s(&r, &["choices", "1", "message", "content"]), "Two and more.");
        assert_eq!(s(&r, &["choices", "1", "finish_reason"]), "stop");
        let per = at(&r, &["gaudium", "choices"]);
        assert_eq!(at(per, &["0", "loop_guard", "period"]).as_u64(), Some(5));
        assert!(at(per, &["1"]).get("loop_guard").is_none());
    }
}

/// The other APIs report the cut as their own token-limit ending.
#[test]
fn messages_and_responses_report_the_cut_as_their_token_limit() {
    let h = harness();
    h.script(&looping_reply());
    let (status, text) = h.post(
        "/v1/messages",
        &format!(r#"{{"max_tokens":4000,{LOW},"messages":[{{"role":"user","content":"Hi"}}]}}"#),
    );
    assert_eq!(status, 200, "{text}");
    let r = json::parse_json(&text).unwrap();
    assert_eq!(s(&r, &["stop_reason"]), "max_tokens");
    let said: String = at(&r, &["content"])
        .as_array()
        .unwrap()
        .iter()
        .filter(|b| b.get("type").and_then(JsonValue::as_str) == Some("text"))
        .map(|b| s(b, &["text"]))
        .collect();
    assert_eq!(said, cut_answer());

    h.script(&looping_reply());
    let (status, text) = h.post(
        "/v1/responses",
        &format!(r#"{{"input":"Hi","max_output_tokens":4000,{LOW}}}"#),
    );
    assert_eq!(status, 200, "{text}");
    let r = json::parse_json(&text).unwrap();
    assert_eq!(s(&r, &["status"]), "incomplete");
    assert_eq!(s(&r, &["incomplete_details", "reason"]), "max_output_tokens");
}

#[test]
fn a_malformed_guard_field_is_refused() {
    let h = harness();
    for bad in [
        r#""gaudium_loop_guard":3"#,
        r#""gaudium_loop_guard":{"repeats":0}"#,
        r#""gaudium_loop_guard":{"tokens":-1}"#,
        r#""gaudium_loop_guard":{"window":8}"#,
    ] {
        let (status, r) = h.chat(&format!(",{bad}"));
        assert_eq!(status, 400, "{bad}: {}", r.dump());
        assert!(r.dump().contains("gaudium_loop_guard"), "{bad}: {}", r.dump());
    }
}

/// A text completion is watched like a chat reply: the same cut, reported as its token limit.
#[test]
fn a_looping_text_completion_is_cut() {
    let h = harness();
    let reply = format!("Intro text. {}", UNIT.repeat(200));
    h.script(&reply);
    let (status, text) = h.post(
        "/v1/completions",
        &format!(r#"{{"prompt":"Go","max_tokens":4000,{LOW}}}"#),
    );
    assert_eq!(status, 200, "{text}");
    let r = json::parse_json(&text).unwrap();
    assert_eq!(s(&r, &["choices", "0", "text"]), cut_answer());
    assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "length");
    // the native route names it a limit stop
    h.script(&reply);
    let (status, text) = h.post("/completion", &format!(r#"{{"prompt":"Go","n_predict":4000,{LOW}}}"#));
    assert_eq!(status, 200, "{text}");
    let r = json::parse_json(&text).unwrap();
    assert_eq!(s(&r, &["content"]), cut_answer());
    assert_eq!(s(&r, &["stop_type"]), "limit");
}

/// A launch of several tokens still delivers its rest after the reply ended at a stop string or
/// at the call limit; a launch of one token never does. Those tokens never trip the guard: the
/// reply ends as it does without the guard, whatever the launch size.
#[test]
fn tokens_a_launch_delivers_after_the_reply_ended_never_trip_the_guard() {
    // any passage of four tokens that repeats once would be cut
    let tight = r#""gaudium_loop_guard":{"repeats":1,"tokens":4}"#;
    for mode in [Mode::Single, Mode::LanesSerial, Mode::LanesBatched] {
        for k in [1, 16] {
            for guard in [tight, r#""gaudium_loop_guard":false"#] {
                let label = format!("{mode:?} k={k} {guard}");
                let h = step_harness(ModelFamily::Qwen35Dense, mode, k);
                // a stop string, then the same token twelve times in the same launch
                h.script("hm</think>\n\nab!!!!!!!!!!!!");
                let (status, r) = h.chat(&format!(r#","stop":["!"],{guard}"#));
                assert_eq!(status, 200, "{label}: {}", r.dump());
                assert_eq!(s(&r, &["choices", "0", "message", "content"]), "ab", "{label}");
                assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "stop", "{label}");
                assert!(at(&r, &["gaudium"]).get("loop_guard").is_none(), "{label}");
                // the call limit, then the same
                h.script("</think>\n\n<tool_call>\n<function=now>\n</function>\n</tool_call>!!!!!!!!!!!!");
                let (status, r) = h.chat(&format!(r#",{TOOLS},"parallel_tool_calls":false,{guard}"#));
                assert_eq!(status, 200, "{label}: {}", r.dump());
                assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "tool_calls", "{label}");
                let calls = at(&r, &["choices", "0", "message", "tool_calls"]).as_array().unwrap();
                assert_eq!(calls.len(), 1, "{label}");
                assert!(at(&r, &["gaudium"]).get("loop_guard").is_none(), "{label}");
            }
        }
    }
    // the same run of tokens inside a reply that has not ended is cut
    let h = step_harness(ModelFamily::Qwen35Dense, Mode::Single, 16);
    h.script("hm</think>\n\nab!!!!!!!!!!!!");
    let (status, r) = h.chat(&format!(",{tight}"));
    assert_eq!(status, 200, "{}", r.dump());
    assert_eq!(s(&r, &["choices", "0", "message", "content"]), "ab!!!!!");
    assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "length");
    assert_eq!(at(&r, &["gaudium", "loop_guard", "period"]).as_u64(), Some(1));
}

/// Stop strings and completed tool calls can cut a speculative launch in the middle.
/// Every serving mode should report the same IDs and usage as one token per launch.
#[test]
fn parser_stop_keeps_exactly_the_tokens_through_the_match() {
    for (script, options, finish) in [
        ("hm</think>\n\nab!xy!!!!!!!!!!!", r#""stop":["!xy"]"#.to_owned(), "stop"),
        (
            "</think>\n\n<tool_call>\n<function=now>\n</function>\n</tool_call>!!!!!!!!!!!!",
            format!(r#"{TOOLS},"parallel_tool_calls":false"#),
            "tool_calls",
        ),
    ] {
        let mut reference = None;
        for mode in [Mode::Single, Mode::LanesSerial, Mode::LanesBatched] {
            for k in [1, 4, 16] {
                let h = step_harness(ModelFamily::Qwen35Dense, mode, k);
                h.script(script);
                let (status, r) = h.chat(&format!(
                    r#",{options},"gaudium_return_tokens":true,"gaudium_loop_guard":false"#
                ));
                assert_eq!(status, 200, "{}", r.dump());
                assert_eq!(s(&r, &["choices", "0", "finish_reason"]), finish);
                let ids = at(&r, &["gaudium", "tokens"]);
                let n = ids.as_array().unwrap().len();
                assert!(n > 0 && n < h.state.models[0].tokenizer.encode(script, true).len());
                assert_eq!(at(&r, &["usage", "completion_tokens"]).as_u64(), Some(n as u64));
                let expected = reference.get_or_insert_with(|| ids.dump());
                assert_eq!(&ids.dump(), expected, "{mode:?} k={k} {finish}");
            }
        }
    }
}

/// A reply that loops on the same tool call is cut like any other. As with every reply that ran
/// out of tokens, the calls it already holds are reported, and the details say that the guard
/// ended it.
#[test]
fn a_reply_that_repeats_a_tool_call_is_cut_and_reports_its_calls() {
    let h = harness();
    let call = "<tool_call>\n<function=now>\n</function>\n</tool_call>\n";
    h.script(&format!("</think>\n\n{}", call.repeat(40)));
    let (status, r) = h.chat(&format!(r#",{TOOLS},"max_tokens":4000,{LOW}"#));
    assert_eq!(status, 200, "{}", r.dump());
    assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "tool_calls");
    let calls = at(&r, &["choices", "0", "message", "tool_calls"]).as_array().unwrap();
    assert!((4..40).contains(&calls.len()), "{} calls", calls.len());
    let g = at(&r, &["gaudium", "loop_guard"]);
    assert_eq!(at(g, &["cut"]), &JsonValue::Bool(true));
    assert_eq!(
        at(&r, &["usage", "completion_tokens"]).as_u64(),
        at(g, &["at_token"]).as_u64()
    );
}

/// A reply that ends at a stop string inside a launch reports the same usage, streamed or not,
/// whatever serves it and however many tokens a launch commits, and its details count the steps
/// up to its last kept token: the step engine here runs on past the stop flag, as a card engine's
/// launch runs to its end (#351).
#[test]
fn a_stop_inside_a_launch_counts_tokens_and_steps_up_to_the_match() {
    let script = "hm</think>\n\nab!xy!!!!!!!!!!!";
    let mut reference = None;
    for mode in [Mode::Single, Mode::LanesSerial, Mode::LanesBatched] {
        for k in [1, 4, 16] {
            for stream in [false, true] {
                let label = format!("{mode:?} k={k} stream={stream}");
                let h = step_harness(ModelFamily::Qwen35Dense, mode, k);
                h.script(script);
                let (status, body) = h.post(
                    "/v1/chat/completions",
                    &format!(
                        r#"{{"stream":{stream},"stream_options":{{"include_usage":true}},"stop":["!xy"],"gaudium_loop_guard":false,"messages":[{{"role":"user","content":"Hi"}}]}}"#
                    ),
                );
                assert_eq!(status, 200, "{label}: {body}");
                let evs: Vec<JsonValue> = if stream {
                    body.lines()
                        .filter_map(|l| l.strip_prefix("data: "))
                        .filter(|l| *l != "[DONE]")
                        .map(|l| json::parse_json(l).unwrap())
                        .collect()
                } else {
                    vec![json::parse_json(&body).unwrap()]
                };
                let usage = evs
                    .iter()
                    .find_map(|e| e.get("usage").filter(|u| !matches!(u, JsonValue::Null)))
                    .unwrap_or_else(|| panic!("{label}: no usage in {body}"));
                let fin = evs.iter().find(|e| e.get("gaudium").is_some()).unwrap();
                let n = at(usage, &["completion_tokens"]).as_u64().unwrap();
                assert_eq!(n, *reference.get_or_insert(n), "{label}");
                assert_eq!(at(fin, &["timings", "predicted_n"]).as_u64(), Some(n), "{label}");
                let g = at(fin, &["gaudium"]);
                let aseq = s(g, &["aseq"]);
                let steps = at(g, &["steps"]).as_u64().unwrap();
                assert_eq!(aseq.len() as u64, steps, "{label}: {}", g.dump());
                let sum: u64 = aseq.chars().map(|c| u64::from(c.to_digit(32).unwrap()) + 1).sum();
                assert_eq!(sum, n - 1, "{label}: aseq {aseq}");
                assert_eq!(at(fin, &["timings", "launches"]).as_u64(), Some(steps), "{label}");
                if k == 1 {
                    assert_eq!(steps, n - 1, "{label}");
                }
            }
        }
    }
}

/// A client cancel ends the reply as a cancel, also when the tail of the launch that was running
/// repeats itself enough to trip the guard: the guard does not read the tokens a launch delivers
/// after the cancel (#351).
#[test]
fn a_cancel_is_not_turned_into_a_guard_cut_by_the_launch_tail() {
    let h = harness();
    let lead = h.state.models[0].tokenizer.encode(LEAD, true).len();
    // the guard under LOW would trip 37 tokens into the loop, inside this launch
    h.tier.lock().unwrap().launch = 128;
    assert!(lead + 37 < 128);
    h.script(&looping_reply());
    h.hold_after(lead + 2);
    thread::scope(|sc| {
        let run = sc.spawn(|| h.chat(&format!(r#","max_tokens":4000,{LOW}"#)));
        let id = h.held_request();
        let (status, ok) = h.post(
            "/v1/chat/completions/control",
            &format!(r#"{{"id":{}}}"#, jq(&id)),
        );
        assert_eq!(status, 200, "{ok}");
        h.release();
        let (status, r) = run.join().unwrap();
        assert_eq!(status, 200, "{}", r.dump());
        assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "cancelled", "{}", r.dump());
        assert!(at(&r, &["gaudium"]).get("loop_guard").is_none(), "{}", r.dump());
        // the launch that was running delivered its tokens; the engine saw the cancel after it
        assert_eq!(at(&r, &["usage", "completion_tokens"]).as_u64(), Some(128));
    });
}
