//! Tests of `ignore_eos` on every route.
//!
//! The request crosses the real HTTP and lane paths. Only the token source is scripted.
use super::*;

fn with_ends(family: ModelFamily, mode: Mode, k: u64) -> Harness {
    let mut h = lane_harness_family(if mode == Mode::Single { 1 } else { 2 }, family);
    let m = &mut Arc::get_mut(&mut h.state).unwrap().models[0];
    m.spec.eos_token_ids = vec![m.tokenizer.token_id("<|im_end|>").unwrap()];
    m.extra_eos_ids = vec![m.tokenizer.token_id("<bos>").unwrap()];
    install_step_engine(h, mode, k, None)
}

const TEXT: &str = "a<|im_end|>b<bos>cdef";
const CHAT: &str = r#""messages":[{"role":"user","content":"Hello"}],"max_tokens":7"#;

#[test]
fn ignore_eos_keeps_both_kinds_of_end_token_in_every_family_and_launch_mode() {
    for family in families() {
        for mode in [Mode::Single, Mode::LanesSerial, Mode::LanesBatched] {
            for k in [1, 4] {
                let h = with_ends(family, mode, k);
                let label = format!("{family:?} {mode:?} width {k}");
                let ids = h.state.models[0].tokenizer.encode(TEXT, true);
                assert_eq!(ids.len(), 8);
                for (field, n, finish) in [("", 2, "stop"), (r#","ignore_eos":true"#, 7, "length"),
                                            (r#","ignore_eos":false"#, 2, "stop")] {
                    h.script(TEXT);
                    let (status, r) = h.chat(&format!(r#","max_tokens":7,"gaudium_return_tokens":true{field}"#));
                    assert_eq!(status, 200, "{label}: {}", r.dump());
                    assert_eq!(s(&r, &["choices", "0", "finish_reason"]), finish, "{label}");
                    assert_eq!(at(&r, &["gaudium", "tokens"]).dump(), ids_json(&ids[..n]), "{label}");
                    assert_eq!(at(&r, &["usage", "completion_tokens"]).as_u64(), Some(n as u64), "{label}");
                    assert!(!r.get("gaudium").unwrap().get("ignored").is_some_and(|x| x.dump().contains("ignore_eos")));
                }
                h.script(TEXT);
                let (status, body) = h.post("/v1/chat/completions", &format!(
                    r#"{{{CHAT},"stream":true,"stream_options":{{"include_usage":true}},"ignore_eos":true,"gaudium_return_tokens":true}}"#));
                assert_eq!(status, 200, "{label}: {body}");
                let st = collect_chat_stream(&body);
                assert!(st.done && st.finish == "length", "{label}: {body}");
                assert_eq!(st.reasoning + &st.content, "abcde", "{label}");
                let chunks = events(&body);
                let last = chunks.last().unwrap();
                assert_eq!(at(last, &["usage", "completion_tokens"]).as_u64(), Some(7), "{label}");
                assert_eq!(at(last, &["gaudium", "tokens"]).dump(), ids_json(&ids[..7]), "{label}");
            }
        }
    }
}

#[test]
fn ignore_eos_is_a_boolean_on_every_generation_route() {
    let h = with_ends(ModelFamily::Qwen35Dense, Mode::LanesBatched, 4);
    for (path, fields, property, expected) in [
        ("/v1/chat/completions", CHAT, &["choices", "0", "finish_reason"][..], "length"),
        ("/v1/messages", CHAT, &["stop_reason"], "max_tokens"),
        ("/v1/responses", r#""input":"Hello","max_output_tokens":7"#, &["status"], "incomplete"),
        ("/v1/completions", r#""prompt":"Hello","max_tokens":7"#, &["choices", "0", "finish_reason"], "length"),
        ("/completions", r#""prompt":"Hello","max_tokens":7"#, &["choices", "0", "finish_reason"], "length"),
        ("/completion", r#""prompt":"Hello","n_predict":7"#, &["stop_type"], "limit"),
    ] {
        for bad in [r#""true""#, "1", "[]", "{}"] {
            let (status, error) = h.post(path, &format!(r#"{{{fields},"ignore_eos":{bad}}}"#));
            assert!(status == 400 && error.contains("ignore_eos") && error.contains("boolean"), "{path} {bad}: {status} {error}");
        }
        let normal = match path {
            "/completion" => "eos",
            "/v1/messages" => "end_turn",
            "/v1/responses" => "completed",
            _ => "stop",
        };
        for (value, reason) in [("true", expected), ("null", normal), ("false", normal)] {
            h.script(TEXT);
            let (status, text) = h.post(path, &format!(r#"{{{fields},"ignore_eos":{value}}}"#));
            assert_eq!(status, 200, "{path} {value}: {text}");
            let r = json::parse_json(&text).unwrap();
            assert_eq!(s(&r, property), reason, "{path} {value}: {text}");
        }
    }
}

#[test]
fn ignore_eos_refuses_grammars_and_enabled_tools_before_a_run() {
    let h = with_ends(ModelFamily::Qwen35Dense, Mode::Single, 1);
    for extra in [r#""response_format":{"type":"json_object"}"#,
                  r#""response_format":{"type":"json_schema","json_schema":{"name":"a","schema":{"type":"object"}}}"#,
                  TOOLS, STRICT_TOOLS] {
        let (status, r) = h.chat(&format!(r#","ignore_eos":true,{extra}"#));
        assert!(status == 400 && r.dump().contains("ignore_eos"), "{}", r.dump());
    }
    h.script(TEXT);
    let (status, r) = h.chat(&format!(r#","ignore_eos":true,"tool_choice":"none",{TOOLS},"max_tokens":7"#));
    assert_eq!(status, 200, "{}", r.dump());
    assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "length");
}

#[test]
fn ignore_eos_still_stops_inside_a_drafted_step() {
    for mode in [Mode::Single, Mode::LanesBatched] {
        for k in [1, 4] {
            let h = with_ends(ModelFamily::Qwen35Dense, mode, k);
            h.script(TEXT);
            let (status, r) = h.chat(r#","ignore_eos":true,"reasoning_format":"none","stop":"bc","gaudium_return_tokens":true"#);
            assert_eq!(status, 200, "{}", r.dump());
            assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "stop");
            assert_eq!(s(&r, &["choices", "0", "message", "content"]), "a");
            assert_eq!(at(&r, &["usage", "completion_tokens"]).as_u64(), Some(5));
        }
    }
}

#[test]
fn ignore_eos_is_carried_to_the_answer_after_a_thinking_cut() {
    for mode in [Mode::Single, Mode::LanesBatched] {
        let h = with_ends(ModelFamily::Qwen35Dense, mode, 4);
        let tok = &h.state.models[0].tokenizer;
        let mut want = tok.encode("abcd</think>", true);
        want.extend(&tok.encode(TEXT, true)[..7]);
        h.script("abcde and more thinking than the budget allows");
        h.script(TEXT);
        let (status, r) = h.chat(&format!(
            r#","max_tokens":{},"thinking_budget_tokens":4,"ignore_eos":true,"gaudium_return_tokens":true"#, want.len()));
        assert_eq!(status, 200, "{}", r.dump());
        assert_eq!(at(&r, &["gaudium", "tokens"]).dump(), ids_json(&want));
        assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "length");
        assert_eq!(at(&r, &["usage", "completion_tokens"]).as_u64(), Some(want.len() as u64));
    }
}

#[test]
fn ignore_eos_keeps_context_and_cancellation_limits() {
    let h = with_ends(ModelFamily::Qwen35Dense, Mode::Single, 4);
    let served = crate::core::budget::advertised_served_ctx(h.state.models[0].max_ctx);
    let prompt = vec![10; (served - 4) as usize];
    h.script(TEXT);
    let (status, text) = h.post("/v1/completions", &format!(
        r#"{{"prompt":{},"ignore_eos":true,"max_tokens":64}}"#, ids_json(&prompt)));
    assert_eq!(status, 200, "{text}");
    let r = json::parse_json(&text).unwrap();
    assert_eq!(at(&r, &["usage", "completion_tokens"]).as_u64(), Some(4));
    assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "length");

    let h = harness();
    h.script("a long answer interrupted before the end");
    h.hold_after(3);
    thread::scope(|sc| {
        let run = sc.spawn(|| h.chat(r#","ignore_eos":true,"max_tokens":128"#));
        let id = h.held_request();
        let (status, reply) = h.post("/v1/chat/completions/control", &format!(r#"{{"id":{}}}"#, jq(&id)));
        h.release();
        assert_eq!(status, 200, "{reply}");
        let (status, r) = run.join().unwrap();
        assert_eq!(status, 200, "{}", r.dump());
        assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "cancelled");
    });
}

#[test]
fn ignore_eos_is_refused_for_a_fixed_mock_reply() {
    let mut h = harness();
    Arc::get_mut(&mut h.state).unwrap().cfg.mock_engine = Some(10.);
    let (status, r) = h.chat(r#","ignore_eos":true"#);
    assert_eq!(status, 400, "{}", r.dump());
    assert!(r.dump().contains("ignore_eos") && r.dump().contains("mock"));
}
