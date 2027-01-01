//! N-choices, penalties, structured JSON schema, thinking budget, and API-key/model-list HTTP tests.

#[cfg(test)]
pub(super) mod cases {
    use super::super::*;

    /// `n` sampled choices: one generation each, choice `i` with seed + i, the prompt counted once.
    #[test]
    fn sampled_n_choices_run_one_generation_each_with_their_seeds() {
        let h = harness();
        for _ in 0..3 {
            h.script("hm</think>\n\nPick {seed}.");
        }
        let before = h.prompts.lock().unwrap().len();
        let (status, r) = h.chat(r#","n":3,"temperature":0.7,"seed":100,"gaudium_return_tokens":true"#);
        assert_eq!(status, 200, "{}", r.dump());
        assert_eq!(h.prompts.lock().unwrap().len(), before + 3, "three generations");
        let choices = at(&r, &["choices"]).as_array().unwrap();
        assert_eq!(choices.len(), 3);
        for (i, c) in choices.iter().enumerate() {
            assert_eq!(at(c, &["index"]).as_u64(), Some(i as u64));
            assert_eq!(s(c, &["message", "content"]), format!("Pick {}.", 100 + i));
            assert_eq!(s(c, &["finish_reason"]), "stop");
            let d = at(&r, &["gaudium", "choices", &i.to_string()]);
            assert_eq!(at(d, &["seed"]).as_u64(), Some(100 + i as u64));
            assert_eq!(at(d, &["index"]).as_u64(), Some(i as u64));
        }
        let completions: Vec<u64> = (0..3)
            .map(|i| at(&r, &["gaudium", "choices", &i.to_string(), "completion_tokens"]).as_u64().unwrap())
            .collect();
        let prompt = at(&r, &["usage", "prompt_tokens"]).as_u64().unwrap();
        let completion = at(&r, &["usage", "completion_tokens"]).as_u64().unwrap();
        assert_eq!(completion, completions.iter().sum::<u64>());
        assert_eq!(at(&r, &["usage", "total_tokens"]).as_u64(), Some(prompt + completion), "the prompt once");
        assert_eq!(at(&r, &["gaudium", "generations"]).as_u64(), Some(3));
    }

    /// `n` greedy choices: one generation, returned as every choice.
    #[test]
    fn greedy_n_choices_run_once_and_copy_the_stream() {
        let h = harness();
        h.script("hm</think>\n\nSame.");
        let before = h.prompts.lock().unwrap().len();
        let (status, r) = h.chat(r#","n":3,"temperature":0"#);
        assert_eq!(status, 200, "{}", r.dump());
        assert_eq!(h.prompts.lock().unwrap().len(), before + 1, "one generation");
        let choices = at(&r, &["choices"]).as_array().unwrap();
        assert_eq!(choices.len(), 3);
        for (i, c) in choices.iter().enumerate() {
            assert_eq!(at(c, &["index"]).as_u64(), Some(i as u64));
            assert_eq!(s(c, &["message", "content"]), "Same.");
        }
        let per = at(&r, &["gaudium", "choices", "0", "completion_tokens"]).as_u64().unwrap();
        assert_eq!(at(&r, &["usage", "completion_tokens"]).as_u64(), Some(3 * per));
        assert_eq!(at(&r, &["gaudium", "generations"]).as_u64(), Some(1));
        assert!(matches!(at(&r, &["gaudium", "choices", "1", "seed"]), JsonValue::Null), "greedy has no seed");
    }

    /// Each choice returns the one generation it reads, whatever number of generations the verified
    /// `ch_runs` gives the request (one, one per choice, or any count between), and usage counts what
    /// every choice returns. The expected answer is taken from `ch_runs` and `ch_run_of`, so the test
    /// holds for a body of `ch_runs` that runs a greedy request more than once.
    #[test]
    fn every_choice_returns_the_generation_it_reads() {
        let h = harness();
        let n = 5usize;
        let runs = crate::decisions::ch_runs(n as u64, true) as usize;
        for _ in 0..runs {
            h.script("hm</think>\n\nRun {seed}.");
        }
        let before = h.prompts.lock().unwrap().len();
        let (status, r) = h.chat(r#","n":5,"temperature":0,"seed":30"#);
        assert_eq!(status, 200, "{}", r.dump());
        assert_eq!(h.prompts.lock().unwrap().len(), before + runs);
        assert_eq!(at(&r, &["gaudium", "generations"]).as_u64(), Some(runs as u64));
        let mut completion = 0;
        for c in 0..n {
            let g = crate::server::choices::run_of(c, runs);
            assert_eq!(
                s(&r, &["choices", &c.to_string(), "message", "content"]),
                format!("Run {}.", 30 + g),
                "choice {c} reads generation {g} of {runs}, and only it"
            );
            completion += at(&r, &["gaudium", "choices", &c.to_string(), "completion_tokens"])
                .as_u64()
                .unwrap();
        }
        assert_eq!(at(&r, &["usage", "completion_tokens"]).as_u64(), Some(completion));
    }

    /// `n` outside 1..=--max-choices is a 400 with the numbers; one choice keeps the old shape.
    #[test]
    fn n_outside_the_bound_is_refused_and_one_choice_is_unchanged() {
        let h = configured_harness(|c| c.max_choices = 2);
        let (status, r) = h.chat(r#","n":3"#);
        assert_eq!(status, 400, "{}", r.dump());
        let msg = s(&r, &["error", "message"]);
        assert!(msg.contains("'n' = 3") && msg.contains("1 to 2"), "{msg}");
        let (status, _) = h.chat(r#","n":0"#);
        assert_eq!(status, 400);
        let (status, _) = h.chat(r#","n":"two""#);
        assert_eq!(status, 400);
        h.script("hm</think>\n\nOne.");
        let (status, r) = h.chat(r#","n":1"#);
        assert_eq!(status, 200, "{}", r.dump());
        assert_eq!(at(&r, &["choices"]).as_array().map(|a| a.len()), Some(1));
        assert!(r.get("gaudium").and_then(|g| g.get("choices")).is_none());
    }

    /// `/props` names the bound a request's `n` is held to, the default and a configured one.
    #[test]
    fn props_name_the_most_choices_of_a_request() {
        for (h, most) in [(harness(), crate::server::choices::DEFAULT_MAX_CHOICES), (configured_harness(|c| c.max_choices = 2), 2)] {
            let (status, text) = h.get("/props");
            assert_eq!(status, 200, "{text}");
            assert_eq!(at(&json::parse_json(&text).unwrap(), &["max_choices"]).as_u64(), Some(most));
            let (status, r) = h.chat(&format!(r#","n":{}"#, most + 1));
            assert_eq!(status, 400, "{}", r.dump());
        }
    }

    /// A streamed request with `n` choices: every chunk names its choice, each choice ends with its
    /// own finish reason, and the last chunk carries the usage of all of them.
    #[test]
    fn streamed_n_choices_are_tagged_by_index() {
        let h = harness();
        h.script("a</think>\n\nFirst {seed}.");
        h.script("b</think>\n\nSecond {seed}.");
        let (status, body) = h.post(
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"Hi"}],"stream":true,"n":2,"temperature":0.5,"seed":7}"#,
        );
        assert_eq!(status, 200);
        let mut content = [String::new(), String::new()];
        let mut finish = [String::new(), String::new()];
        let mut usage_at = Vec::new();
        let chunks: Vec<&str> = body
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter(|l| *l != "[DONE]")
            .collect();
        for (k, line) in chunks.iter().enumerate() {
            let chunk = json::parse_json(line).unwrap();
            let choices = at(&chunk, &["choices"]).as_array().unwrap();
            assert_eq!(choices.len(), 1, "one choice per chunk");
            let i = at(&choices[0], &["index"]).as_u64().unwrap() as usize;
            if let Some(t) = choices[0].get("delta").and_then(|d| d.get("content")).and_then(JsonValue::as_str) {
                content[i].push_str(t);
            }
            if let Some(f) = choices[0].get("finish_reason").and_then(JsonValue::as_str) {
                finish[i] = f.to_string();
            }
            if chunk.get("usage").is_some() {
                usage_at.push(k);
            }
        }
        assert_eq!(content, ["First 7.".to_string(), "Second 8.".to_string()]);
        assert_eq!(finish, ["stop".to_string(), "stop".to_string()]);
        assert_eq!(usage_at, vec![chunks.len() - 1], "usage once, in the last chunk");
        assert!(body.contains("data: [DONE]"));
    }

    /// A stop string ends the choice that wrote it, not the others.
    #[test]
    fn a_stop_string_ends_only_its_own_choice() {
        let h = harness();
        h.script("a</think>\n\nOne END and more.");
        h.script("b</think>\n\nTwo and more.");
        let (status, r) = h.chat(r#","n":2,"temperature":0.5,"seed":1,"stop":["END"]"#);
        assert_eq!(status, 200, "{}", r.dump());
        assert_eq!(s(&r, &["choices", "0", "message", "content"]), "One ");
        assert_eq!(s(&r, &["choices", "1", "message", "content"]), "Two and more.");
    }

    /// A model served with lanes takes the choices through its lane session, in their order.
    #[test]
    fn n_choices_run_through_the_lane_session() {
        let h = lane_harness(3);
        for _ in 0..3 {
            h.script("{seed}");
        }
        let (status, r) = h.chat(r#","n":3,"temperature":0.8,"seed":40"#);
        assert_eq!(status, 200, "{}", r.dump());
        let got: Vec<String> = (0..3)
            .map(|i| s(&r, &["choices", &i.to_string(), "message", "reasoning_content"]).to_string())
            .collect();
        assert_eq!(got, ["40", "41", "42"]);
    }

    /// The bytes of a list of `logprobs.content` entries, joined.
    fn logprob_bytes(entries: &[JsonValue]) -> Vec<u8> {
        entries
            .iter()
            .flat_map(|e| {
                at(e, &["bytes"])
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_u64().unwrap() as u8)
                    .collect::<Vec<u8>>()
            })
            .collect()
    }

    /// Sampled `n` choices that ask for logprobs: each choice carries the entries of its own
    /// generation (its own tap), one per token it returns, in order, and none of another choice's.
    #[test]
    fn every_sampled_choice_reports_the_logprobs_of_its_own_tokens() {
        let h = harness();
        let tok = Arc::clone(&h.state.models[0].tokenizer);
        h.script("a</think>\n\nFirst {seed}.");
        h.script("bb</think>\n\nThe second one, {seed}.");
        let (status, r) = h.chat(r#","n":2,"temperature":0.5,"seed":7,"logprobs":true,"top_logprobs":2"#);
        assert_eq!(status, 200, "{}", r.dump());
        for (i, reply) in ["a</think>\n\nFirst 7.", "bb</think>\n\nThe second one, 8."]
            .iter()
            .enumerate()
        {
            let ids = tok.encode(reply, true);
            let entries = logprob_entries(&[at(&r, &["choices", &i.to_string()])]);
            assert_eq!(entries.len(), ids.len(), "choice {i}: {}", r.dump());
            assert_eq!(String::from_utf8(logprob_bytes(&entries)).unwrap(), *reply, "choice {i}");
            for (k, e) in entries.iter().enumerate() {
                // the scripted readout counts each generation's tokens from one
                let lp = at(e, &["logprob"]).as_f64().unwrap();
                assert!((lp + 0.5 * (k as f64 + 1.0)).abs() < 1e-12, "choice {i} entry {k}");
                assert_eq!(at(e, &["top_logprobs"]).as_array().unwrap().len(), 2);
            }
        }
    }

    /// Greedy `n` choices are copies of one generation: each carries that generation's entries.
    #[test]
    fn greedy_choices_carry_the_one_generations_logprobs() {
        let h = harness();
        let tok = Arc::clone(&h.state.models[0].tokenizer);
        let reply = "hm</think>\n\nSame.";
        h.script(reply);
        let (status, r) = h.chat(r#","n":3,"temperature":0,"logprobs":true"#);
        assert_eq!(status, 200, "{}", r.dump());
        let ids = tok.encode(reply, true);
        for i in 0..3 {
            let entries = logprob_entries(&[at(&r, &["choices", &i.to_string()])]);
            assert_eq!(entries.len(), ids.len(), "choice {i}");
            assert_eq!(String::from_utf8(logprob_bytes(&entries)).unwrap(), reply);
        }
    }

    /// A streamed request with `n` choices and logprobs: every entry goes out in a chunk of its own
    /// choice's index, and each choice's entries spell its own reply.
    #[test]
    fn streamed_choices_carry_their_own_logprobs() {
        let h = harness();
        h.script("a</think>\n\nFirst {seed}.");
        h.script("b</think>\n\nSecond {seed}.");
        let (status, body) = h.post(
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"Hi"}],"stream":true,"n":2,"temperature":0.5,"seed":7,"logprobs":true}"#,
        );
        assert_eq!(status, 200, "{body}");
        let chunks: Vec<JsonValue> = body
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter(|l| *l != "[DONE]")
            .map(|l| json::parse_json(l).unwrap())
            .collect();
        for (i, reply) in ["a</think>\n\nFirst 7.", "b</think>\n\nSecond 8."].iter().enumerate() {
            let mine: Vec<&JsonValue> = chunks
                .iter()
                .map(|c| at(c, &["choices", "0"]))
                .filter(|c| at(c, &["index"]).as_u64() == Some(i as u64))
                .collect();
            let entries = logprob_entries(&mine);
            assert_eq!(String::from_utf8(logprob_bytes(&entries)).unwrap(), *reply, "choice {i}");
        }
    }

    /// A lane model without lane logprob readout (a drafter's family) still refuses `logprobs` with one
    /// choice and with several alike, before any generation runs.
    #[test]
    fn logprobs_on_an_unbacked_lane_model_are_refused_whatever_n() {
        let h = lane_harness_family(3, ModelFamily::Gemma4Assistant);
        let before = h.prompts.lock().unwrap().len();
        for extra in [
            r#","logprobs":true"#,
            r#","n":3,"temperature":0.8,"seed":4,"logprobs":true"#,
        ] {
            let (status, r) = h.chat(extra);
            assert_eq!(status, 400, "{extra}: {}", r.dump());
            assert!(s(&r, &["error", "message"]).contains("logprobs"), "{}", r.dump());
        }
        assert_eq!(h.prompts.lock().unwrap().len(), before, "no generation ran");
    }

    #[test]
    fn logprobs_on_a_qwen_lane_model_work_for_single_and_n_choices() {
        for family in [ModelFamily::Qwen35Dense, ModelFamily::Qwen4Moe, ModelFamily::Gemma4, ModelFamily::Inkling2] {
            check_lane_logprobs(lane_harness_family(3, family));
        }
    }

    pub(in crate::server::http_tests) fn check_lane_logprobs(h: Harness) {
        let tok = Arc::clone(&h.state.models[0].tokenizer);
        let reply = "a</think>\n\nGreedy lane.";
        h.script(reply);
        let (status, r) = h.chat(r#","logprobs":true,"top_logprobs":2"#);
        assert_eq!(status, 200, "{}", r.dump());
        let entries = logprob_entries(&[at(&r, &["choices", "0"])]);
        assert_eq!(entries.len(), tok.encode(reply, true).len());
        assert_eq!(String::from_utf8(logprob_bytes(&entries)).unwrap(), reply);

        for _ in 0..3 {
            h.script("a</think>\n\nChoice {seed}.");
        }
        let (status, r) = h.chat(r#","n":3,"temperature":0.8,"seed":4,"logprobs":true,"top_logprobs":2"#);
        assert_eq!(status, 200, "{}", r.dump());
        for (i, want) in [
            "a</think>\n\nChoice 4.",
            "a</think>\n\nChoice 5.",
            "a</think>\n\nChoice 6.",
        ]
        .iter()
        .enumerate()
        {
            let entries = logprob_entries(&[at(&r, &["choices", &i.to_string()])]);
            assert_eq!(String::from_utf8(logprob_bytes(&entries)).unwrap(), *want, "choice {i}");
            assert_eq!(at(&entries[0], &["top_logprobs"]).as_array().unwrap().len(), 2);
        }
    }

    #[test]
    fn penalties_logit_bias_and_structured_output_run_through_a_lane_session() {
        for family in [ModelFamily::Qwen35Dense, ModelFamily::Qwen4Moe, ModelFamily::Gemma4, ModelFamily::Inkling2] {
            check_lane_sampling(lane_harness_family(3, family));
        }
    }

    pub(in crate::server::http_tests) fn check_lane_sampling(h: Harness) {
        h.script("p={presence}</think>\n\nDone.");
        let (status, r) = h.chat(r#","temperature":0.8,"seed":4,"presence_penalty":0.5,"logit_bias":{"7":5}"#);
        assert_eq!(status, 200, "{}", r.dump());
        assert_eq!(s(&r, &["choices", "0", "message", "reasoning_content"]), "p=0.5");

        h.script("</think>\n\n{\"name\": \"Ada\", \"age\": 36}");
        let (status, r) = h.chat(&format!(",{PERSON}"));
        assert_eq!(status, 200, "{}", r.dump());
        let content = json::parse_json(s(&r, &["choices", "0", "message", "content"])).unwrap();
        assert_eq!(content.dump(), "{\"name\":\"Ada\",\"age\":36}");

        // Bad schema output is still rejected in a lane session
        h.script("</think>\n\n{\"name\": \"Ada\"}");
        let (status, r) = h.chat(&format!(",{PERSON}"));
        assert_ne!(status, 200, "{}", r.dump());
    }

    #[test]
    fn penalties_and_structured_output_reach_gemma4_and_inkling2_on_one_lane() {
        for family in [ModelFamily::Gemma4, ModelFamily::Inkling2] {
            check_lane_sampling(lane_harness_family(1, family));
        }
    }

    // ------------------------------------------------------------------------------------------------
    // Plain HTTP beside HTTPS: the redirect and Strict-Transport-Security
    // ------------------------------------------------------------------------------------------------


    #[test]
    fn chat_reports_the_request_fields_it_does_not_apply() {
        let h = harness();
        // accepted but not applied: the reply names each one, in body order, with a reason
        h.script("</think>\n\nHi.");
        let (status, r) = h.chat(
            ",\"service_tier\":\"auto\",\"metadata\":{\"k\":\"v\"},\
             \"user\":\"someone\",\"stream_options\":{\"include_usage\":false}",
        );
        assert_eq!(status, 200, "{}", r.dump());
        assert_eq!(s(&r, &["choices", "0", "message", "content"]), "Hi.");
        let ignored = ignored_of(&r);
        let names: Vec<&str> = ignored
            .iter()
            .map(|i| i.split(' ').next().unwrap())
            .collect();
        assert_eq!(
            names,
            ["service_tier", "metadata", "user", "stream_options"],
            "{ignored:?}"
        );
        assert!(
            ignored.iter().all(|i| i.contains("(not applied")),
            "{ignored:?}"
        );

        // a field this server does not know is reported, never refused
        h.script("</think>\n\nHi.");
        let (status, r) = h.chat(",\"a_field_from_a_newer_api\":{\"x\":1}");
        assert_eq!(status, 200, "{}", r.dump());
        assert_eq!(ignored_of(&r), ["a_field_from_a_newer_api (unknown field)"]);

        // so are drafts a load does not show, when asked for
        h.script("</think>\n\nHi.");
        let (_, r) = h.chat(",\"gaudium_ghost\":true");
        assert_eq!(ignored_of(&r), [crate::server::ghost::not_shown(false)]);
        h.script("</think>\n\nHi.");
        let (_, r) = h.chat(",\"gaudium_ghost\":false");
        assert!(ignored_of(&r).is_empty());

        // the stream reports them in its last chunk
        h.script("</think>\n\nHi.");
        let (status, body) = h.post(
            "/v1/chat/completions",
            "{\"stream\":true,\"user\":\"x\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}",
        );
        assert_eq!(status, 200, "{body}");
        let last = body
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter(|l| *l != "[DONE]")
            .last()
            .map(|l| json::parse_json(l).unwrap())
            .unwrap();
        let ignored = ignored_of(&last);
        assert_eq!(ignored.len(), 1, "{ignored:?}");
        assert!(ignored[0].starts_with("user ("), "{ignored:?}");
    }

    #[test]
    fn chat_values_that_change_nothing_pass_silently() {
        let h = harness();
        h.script("</think>\n\nHi.");
        let (status, r) = h.chat(
            ",\"n\":1,\"logprobs\":false,\"top_logprobs\":0,\"response_format\":{\"type\":\"text\"},\
             \"presence_penalty\":0,\"frequency_penalty\":0,\"logit_bias\":{},\"store\":false,\
             \"stream_options\":{\"include_usage\":true},\"modalities\":[\"text\"],\"user\":null,\
             \"temperature\":0,\"top_k\":1,\"seed\":5,\"max_tokens\":50",
        );
        assert_eq!(status, 200, "{}", r.dump());
        assert_eq!(s(&r, &["choices", "0", "message", "content"]), "Hi.");
        assert!(ignored_of(&r).is_empty(), "{}", r.dump());
    }

    // (No chat field is refused any more: `n` and `logprobs` / `top_logprobs` are applied. The
    // refused class is exercised by `chat_fields.rs`'s own tests.)

    #[test]
    fn messages_requests_keep_their_own_field_report() {
        // the chat table is for chat-completions bodies; a Messages request is translated first
        // and reports what its own translation dropped
        let h = harness();
        h.script("</think>\n\nHi.");
        let (status, text) = h.post(
            "/v1/messages",
            "{\"model\":\"m\",\"max_tokens\":64,\"service_tier\":\"auto\",\
             \"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}",
        );
        assert_eq!(status, 200, "{text}");
        let r = json::parse_json(&text).unwrap();
        let ignored: Vec<&str> = at(&r, &["gaudium", "ignored"])
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_str().unwrap())
            .collect();
        assert_eq!(ignored, ["service_tier (ignored)"]);
    }

    /// With an API key configured, the Web UI's files and `/health` are served without it; every
    /// listed API route, every unlisted path the API owns and every unlisted write is refused without
    /// it and passes the key gate with it.
    #[test]
    fn the_api_key_gate_is_closed_by_default_and_leaves_the_web_ui_open() {
        let dir = std::env::temp_dir().join(format!("gaudium-key-gate-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("js")).unwrap();
        std::fs::write(dir.join("index.html"), "<!doctype html><title>ui</title>").unwrap();
        std::fs::write(dir.join("js").join("app.js"), "export {};").unwrap();
        let ui = dir.clone();
        let h = configured_harness(move |cfg| {
            cfg.api_key = Some("server-key".into());
            cfg.ui_dir = Some(ui);
        });
        let ask = |head: &str, key: Option<&str>| {
            let auth = key.map_or(String::new(), |k| format!("\r\nAuthorization: Bearer {k}"));
            plain_exchange(
                &h.state,
                &format!("{head} HTTP/1.1\r\nHost: localhost{auth}"),
                "",
            )
        };

        for head in [
            "GET /",
            "GET /index.html",
            "GET /ui/",
            "GET /js/app.js",
            "HEAD /",
        ] {
            let (status, _, _) = ask(head, None);
            assert_eq!(status, 200, "{head}");
        }
        let (status, _, body) = ask("GET /health", None);
        assert_eq!((status, body.as_str()), (200, "{\"status\":\"ok\"}"));
        // a Web UI file that is not there is a 404, not a 401
        assert_eq!(ask("GET /missing.css", None).0, 404);

        for head in [
            "POST /v1/images/generations",
            "POST /v1/images/edits",
            "POST /v1/chat/completions",
            "POST /chat/completions",
            "POST /v1/messages",
            "POST /tokenize",
            "POST /apply-template",
            "POST /models/load",
            "POST /gaudium/engine",
            "GET /gaudium/live",
            "GET /props",
            "GET /v1/health",
            "GET /v1/models",
            "GET /v1/models/some-model",
            "GET /slots",
            // unlisted, on a path the API owns or not a read
            "GET /v1/not-a-route",
            "GET /gaudium/not-a-route",
            "GET /tokenize",
            "POST /not-a-route",
            "PUT /index.html",
        ] {
            let (status, _, body) = ask(head, None);
            assert_eq!(status, 401, "{head} answered without the key: {body}");
            assert!(body.contains("authentication_error"), "{head}: {body}");
            let (status, _, _) = ask(head, Some("wrong"));
            assert_eq!(status, 401, "{head} answered with a wrong key");
            let (status, _, body) = ask(head, Some("server-key"));
            assert_ne!(status, 401, "{head} refused with the key: {body}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Without an API key configured, nothing is refused for want of one.
    #[test]
    fn without_an_api_key_no_route_needs_one() {
        let h = configured_harness(|cfg| cfg.api_key = None);
        for head in [
            "GET /props",
            "GET /v1/models",
            "GET /gaudium/live",
            "GET /v1/not-a-route",
            "POST /not-a-route",
            "GET /health",
        ] {
            let (status, _, body) =
                plain_exchange(&h.state, &format!("{head} HTTP/1.1\r\nHost: localhost"), "");
            assert_ne!(status, 401, "{head}: {body}");
        }
    }


    #[test]
    fn models_list_carries_both_api_shapes() {
        let h = two_model_harness();
        for path in ["/v1/models", "/models"] {
            let (status, body) = h.get(path);
            assert_eq!(status, 200, "{path}: {body}");
            let v = json::parse_json(&body).unwrap();
            // the OpenAI list
            assert_eq!(s(&v, &["object"]), "list");
            // the Messages list
            assert_eq!(
                model_page(&body),
                (
                    vec!["tags".to_string(), "other".to_string()],
                    false,
                    Some("tags".into()),
                    Some("other".into())
                )
            );
            let entry = at(&v, &["data", "0"]);
            assert_eq!(s(entry, &["object"]), "model");
            assert_eq!(s(entry, &["owned_by"]), "gaudium");
            assert_eq!(at(entry, &["created"]).as_u64(), Some(MODEL_CREATED));
            assert_eq!(s(entry, &["type"]), "model");
            assert_eq!(s(entry, &["display_name"]), "tags");
            assert_eq!(s(entry, &["created_at"]), MODEL_CREATED_AT);
            // the Gaudium extension fields stay
            assert!(at(entry, &["context_length"]).as_u64().is_some(), "{body}");
            assert_eq!(s(entry, &["status", "value"]), "loaded");
        }
        // the same entry by id, in either shape
        let (_, list) = h.get("/v1/models");
        let listed = json::parse_json(&list).unwrap();
        for headers in ["", MESSAGES_HEADERS] {
            let (status, body) = h.exchange_with("GET", "/v1/models/other", headers, "");
            assert_eq!(status, 200, "{body}");
            assert_eq!(json::parse_json(&body).unwrap(), *at(&listed, &["data", "1"]));
        }
    }

    #[test]
    fn lbf16_precision_is_reported_for_cold_and_loaded_aliases() {
        let h = two_model_harness();
        let Harness { state, replies, prompts, images, tier } = h;
        let mut st = Arc::try_unwrap(state).ok().expect("unique state");
        st.models[1].spec.family = crate::model_spec::ModelFamily::MuseGlimmer;
        st.cfg.per_model.push((
            "other".into(),
            ModelRunOptions {
                precision: Some(crate::engine::fp8_graph::WeightPrecision::Lbf16),
                ..Default::default()
            },
        ));
        let h = Harness { state: Arc::new(st), replies, prompts, images, tier };

        // Cold alias: planned RunFacts, /v1/models, and /v1/models/other all report lbf16.
        let cold = h.state.run_facts(1);
        assert!(!cold.from_engine && cold.lbf16_weights && !cold.fp8_weights && !cold.fp8_moe_experts);
        let (status, body) = h.get("/v1/models/other");
        assert_eq!(status, 200, "{body}");
        let v = json::parse_json(&body).unwrap();
        assert_eq!(s(&v, &["meta", "precision"]), "lbf16");
        let (_, list) = h.get("/v1/models");
        let listed = json::parse_json(&list).unwrap();
        assert_eq!(s(&listed, &["data", "1", "meta", "precision"]), "lbf16");
        let desc = json::parse_json(&h.state.model_desc_with(1, &cold)).unwrap();
        assert_eq!(s(&desc, &["precision", "weights"]), "LBF16");

        // Loaded alias: engine RunFacts, /v1/models/other, /props, and readout report lbf16.
        let loaded = RunFacts { from_engine: true, ..cold };
        {
            let mut slot = h.state.slot.lock().unwrap();
            slot.lifecycle = Lifecycle::Ready(1);
            slot.resident_idx = Some(1);
            slot.facts = Some(loaded);
        }
        let (status, body) = h.get("/v1/models/other");
        assert_eq!(status, 200, "{body}");
        let v = json::parse_json(&body).unwrap();
        assert_eq!(s(&v, &["status", "value"]), "loaded");
        assert_eq!(s(&v, &["meta", "precision"]), "lbf16");
        let (status, props) = h.get("/props");
        assert_eq!(status, 200, "{props}");
        let pv = json::parse_json(&props).unwrap();
        assert_eq!(s(&pv, &["model_desc", "precision", "weights"]), "LBF16");
        let (status, slots) = h.get("/slots");
        assert_eq!(status, 200, "{slots}");
        let sv = json::parse_json(&slots).unwrap();
        assert_eq!(s(&sv, &["0", "precision"]), "lbf16");
        let hello = json::parse_json(&h.state.hello_json()).unwrap();
        assert_eq!(s(&hello, &["precision"]), "lbf16");
    }

    /// `/gaudium/ui` names only the Web UI this server serves: there is no second, legacy Web UI.
    #[test]
    fn ui_info_names_no_second_ui() {
        let h = harness();
        let (status, body) = h.get("/gaudium/ui");
        assert_eq!(status, 200, "{body}");
        let v = json::parse_json(&body).unwrap();
        assert_eq!(s(&v, &["root"]), "gaudium");
        assert_eq!(s(&v, &["gaudium"]), "/");
        assert!(matches!(at(&v, &["llama"]), JsonValue::Null), "{body}");
        // the hello of the live event stream says the same
        let hello = json::parse_json(&h.state.hello_json()).unwrap();
        assert_eq!(s(&hello, &["ui", "gaudium"]), "/");
        assert!(matches!(at(&hello, &["ui", "llama"]), JsonValue::Null));
        assert!(matches!(at(&hello, &["ui", "page"]), JsonValue::Null), "no Web UI, no page");
    }

    /// The page carries the identity the hello names, so that one left open over an update sees that it is old.
    #[test]
    fn the_page_and_the_hello_name_the_same_identity() {
        let dir = std::env::temp_dir().join(format!("gaudium-page-identity-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("js")).unwrap();
        std::fs::write(dir.join("index.html"), "<head><meta name=\"gaudium-page\" content=\"\"></head>").unwrap();
        std::fs::write(dir.join("js").join("app.js"), "export {};").unwrap();
        let ui = dir.clone();
        let h = configured_harness(move |cfg| cfg.ui_dir = Some(ui));
        let hello = json::parse_json(&h.state.hello_json()).unwrap();
        let id = s(&hello, &["ui", "page"]).to_string();
        assert_eq!(id.len(), 16);
        for path in ["/", "/index.html", "/ui/"] {
            let (status, _, body) =
                plain_exchange(&h.state, &format!("GET {path} HTTP/1.1\r\nHost: localhost"), "");
            assert_eq!(status, 200, "{path}");
            assert!(body.contains(&format!("content=\"{id}\"")), "{path}: {body}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn model_created_at_is_created_in_rfc_3339() {
        // `created` (Unix seconds) and `created_at` name the same instant
        assert_eq!(MODEL_CREATED, 0);
        assert_eq!(MODEL_CREATED_AT, "1970-01-01T00:00:00Z");
    }

    #[test]
    fn unknown_model_id_is_not_found_in_the_callers_error_shape() {
        let h = two_model_harness();
        // a differently cased id is the same model
        let (status, body) = h.get("/v1/models/OTHER");
        assert_eq!(status, 200, "{body}");
        assert_eq!(s(&json::parse_json(&body).unwrap(), &["id"]), "other");

        // the OpenAI shape
        let (status, body) = h.get("/v1/models/no-such-model");
        assert_eq!(status, 404, "{body}");
        let v = json::parse_json(&body).unwrap();
        assert_eq!(s(&v, &["error", "type"]), "not_found_error");
        assert!(s(&v, &["error", "message"]).contains("no-such-model"), "{body}");

        // the Messages shape
        let (status, body) = h.exchange_with("GET", "/v1/models/no-such-model", MESSAGES_HEADERS, "");
        assert_eq!(status, 404, "{body}");
        let v = json::parse_json(&body).unwrap();
        assert_eq!(s(&v, &["type"]), "error");
        assert_eq!(s(&v, &["error", "type"]), "not_found_error");

        // a chat request that names an unknown model still falls back to a served one
        assert_eq!(h.state.find_model(Some("no-such-model")), 0);
    }

    #[test]
    fn models_list_pages_by_limit_and_cursors() {
        let h = three_model_harness();
        let page = |q: &str| {
            let (status, body) = h.exchange_with("GET", &format!("/v1/models?{q}"), MESSAGES_HEADERS, "");
            assert_eq!(status, 200, "{q}: {body}");
            model_page(&body)
        };
        let ids = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let id = |s: &str| Some(s.to_string());

        // forward from the start, then on from the last id
        assert_eq!(page("limit=2"), (ids(&["tags", "other"]), true, id("tags"), id("other")));
        assert_eq!(page("limit=2&after_id=other"), (ids(&["third"]), false, id("third"), id("third")));
        assert_eq!(page("after_id=tags"), (ids(&["other", "third"]), false, id("other"), id("third")));
        // past the end: an empty page that says no more follow
        assert_eq!(page("after_id=third"), (ids(&[]), false, None, None));
        // a limit larger than the list
        assert_eq!(page("limit=1000"), (ids(&["tags", "other", "third"]), false, id("tags"), id("third")));

        // backward: the entries just before the cursor, then on back from the first id
        assert_eq!(page("before_id=third&limit=1"), (ids(&["other"]), true, id("other"), id("other")));
        assert_eq!(page("before_id=other&limit=1"), (ids(&["tags"]), false, id("tags"), id("tags")));
        assert_eq!(page("before_id=tags"), (ids(&[]), false, None, None));

        // both cursors: the entries between them, read forward
        assert_eq!(page("after_id=tags&before_id=third"), (ids(&["other"]), false, id("other"), id("other")));
        assert_eq!(page("after_id=third&before_id=tags"), (ids(&[]), false, None, None));
    }

    #[test]
    fn models_list_refuses_a_bad_page_query() {
        let h = two_model_harness();
        for q in ["limit=0", "limit=-1", "limit=two", "after_id=nope", "before_id=nope"] {
            let path = format!("/v1/models?{q}");
            let (status, body) = h.get(&path);
            assert_eq!(status, 400, "{q}: {body}");
            let v = json::parse_json(&body).unwrap();
            assert_eq!(s(&v, &["error", "type"]), "invalid_request_error", "{body}");
            let (status, body) = h.exchange_with("GET", &path, MESSAGES_HEADERS, "");
            assert_eq!(status, 400, "{q}: {body}");
            let v = json::parse_json(&body).unwrap();
            assert_eq!(s(&v, &["type"]), "error", "{body}");
            assert_eq!(s(&v, &["error", "type"]), "invalid_request_error", "{body}");
        }
    }

    #[test]
    fn every_completion_route_is_behind_the_api_key() {
        let h = configured_harness(|cfg| cfg.api_key = Some("server-key".into()));
        for path in ["/v1/completions", "/completions", "/completion"] {
            for auth in ["", "\r\nAuthorization: Bearer wrong"] {
                let (status, _, body) = plain_exchange(
                    &h.state,
                    &format!("POST {path} HTTP/1.1\r\nHost: localhost{auth}"),
                    "{\"prompt\":\"hi\",\"max_tokens\":1}",
                );
                assert_eq!(status, 401, "{path} {auth:?}");
                assert!(body.contains("authentication_error"), "{body}");
            }
        }
    }

    #[test]
    fn chat_penalties_are_applied_not_reported_as_ignored() {
        let h = harness();
        h.script("</think>\n\nHi.");
        let (status, r) = h.chat(",\"presence_penalty\":0.5,\"logit_bias\":{\"7\":5}");
        assert_eq!(status, 200, "{}", r.dump());
        let ignored = ignored_of(&r);
        assert!(
            !ignored
                .iter()
                .any(|i| i.starts_with("presence_penalty") || i.starts_with("logit_bias")),
            "{}",
            r.dump()
        );
    }

    // ---- structured output (#107) ----


    const PERSON: &str = r#""response_format":{"type":"json_schema","json_schema":{"name":"person","strict":true,"schema":{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"],"additionalProperties":false}}}"#;

    #[test]
    fn a_json_schema_reply_is_held_to_its_schema() {
        let h = harness();
        h.script("Thinking about it.\n</think>\n\n{\"name\": \"Ada\", \"age\": 36}");
        let (status, r) = h.chat(&format!(",{PERSON}"));
        assert_eq!(status, 200, "{}", r.dump());
        let msg = at(&r, &["choices", "0", "message"]);
        assert_eq!(s(msg, &["reasoning_content"]), "Thinking about it.");
        let content = json::parse_json(s(msg, &["content"])).unwrap();
        assert_eq!(content.dump(), "{\"name\":\"Ada\",\"age\":36}");
        // a reply that leaves the schema is not one the engine may emit
        for bad in [
            "</think>\n\n{\"name\": \"Ada\"}",
            "</think>\n\n{\"age\": 36, \"name\": \"Ada\"}",
            "</think>\n\nSure! {\"name\": \"Ada\", \"age\": 36}",
        ] {
            h.script(bad);
            let (status, r) = h.chat(&format!(",{PERSON}"));
            assert_ne!(status, 200, "{bad}: {}", r.dump());
        }
        // the reasoning itself is free
        h.script("{[not json]} </think>\n{\"name\": \"x\", \"age\": 1}");
        let (status, r) = h.chat(&format!(",{PERSON}"));
        assert_eq!(status, 200, "{}", r.dump());
    }

    #[test]
    fn schema_bounds_reach_the_chat_sampler() {
        let h = harness();
        let format = r#","response_format":{"type":"json_schema","json_schema":{"name":"check","strict":true,
            "schema":{"type":"object","properties":{"result":{"type":"array","prefixItems":[
                {"type":"number","minimum":0.1,"maximum":0.9},
                {"type":"string","minLength":2,"maxLength":3},
                {"type":"string","format":"date-time"}
            ],"items":false,"minItems":3}},"required":["result"],"additionalProperties":false}}}"#;
        for (row, valid) in [
            (r#"[0.1,"ok","2024-02-29T00:00:00Z"]"#, true),
            (r#"[1,"ok","2024-02-29T00:00:00Z"]"#, false),
            (r#"[0.5,"x","2024-02-29T00:00:00Z"]"#, false),
            (r#"[0.9,"ok","2023-02-29T00:00:00Z"]"#, false),
        ] {
            let text = format!("</think>\n\n{{\"result\":{row}}}");
            h.script(&text);
            let (status, response) = h.chat(format);
            assert_eq!(status == 200, valid, "{row}: {}", response.dump());
        }
    }

    #[test]
    fn json_mode_and_unsupported_schemas() {
        let h = harness();
        h.script("</think>\n\n{\"any\": [1, {\"thing\": null}]}");
        let (status, r) = h.chat(r#","response_format":{"type":"json_object"}"#);
        assert_eq!(status, 200, "{}", r.dump());
        assert!(json::parse_json(s(&r, &["choices", "0", "message", "content"])).is_ok());
        // text is no constraint
        h.script("</think>\n\nplain words");
        let (status, _) = h.chat(r#","response_format":{"type":"text"}"#);
        assert_eq!(status, 200);
        // a keyword outside the subset is refused by name
        let (status, r) = h.chat(
            r#","response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"string","not":{"const":"a"}}}}"#,
        );
        assert_eq!(status, 400);
        assert!(r.dump().contains("'not'"), "{}", r.dump());
        let (status, _) = h.chat(r#","response_format":{"type":"regex"}"#);
        assert_eq!(status, 400);
    }

    #[test]
    fn strict_tool_arguments_follow_their_schema() {
        let h = harness();
        h.script(CALL_REPLY);
        let (status, r) = h.chat(&format!(",{STRICT_TOOLS}"));
        assert_eq!(status, 200, "{}", r.dump());
        assert_eq!(
            s(&r, &["choices", "0", "message", "tool_calls", "0", "function", "arguments"]),
            "{\"city\":\"Oslo \\\"S\\\"\",\"days\":2}"
        );
        // days is an integer; a call without it is refused too
        for bad in [
            "</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n<parameter=days>\ntwo\n</parameter>\n</function>\n</tool_call>",
            "</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>",
            "</think>\n\n<tool_call>\n<function=other>\n</function>\n</tool_call>",
        ] {
            h.script(bad);
            let (status, r) = h.chat(&format!(",{STRICT_TOOLS}"));
            assert_ne!(status, 200, "{bad}: {}", r.dump());
        }
        // text without a call is free
        h.script("</think>\n\nNo call needed.");
        let (status, _) = h.chat(&format!(",{STRICT_TOOLS}"));
        assert_eq!(status, 200);
    }

    #[test]
    fn messages_output_format_and_strict_tools_are_applied() {
        let h = harness();
        h.script("</think>\n\n{\"name\": \"Ada\", \"age\": 36}");
        let (status, text) = h.post(
            "/v1/messages",
            r#"{"model":"any","max_tokens":256,"output_config":{"format":{"type":"json_schema","schema":{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"],"additionalProperties":false}}},"messages":[{"role":"user","content":"Who?"}]}"#,
        );
        assert_eq!(status, 200, "{text}");
        let r = json::parse_json(&text).unwrap();
        assert!(!r.dump().contains("output_config.format"), "{text}");
        let blocks = at(&r, &["content"]).as_array().unwrap();
        let t = blocks.iter().find(|b| s(b, &["type"]) == "text").unwrap();
        assert!(json::parse_json(s(t, &["text"])).is_ok());
        // a strict tool: its input follows input_schema
        h.script("</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>");
        let (status, text) = h.post(
            "/v1/messages",
            r#"{"model":"any","max_tokens":256,"tools":[{"name":"get_weather","strict":true,"input_schema":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city","days"],"additionalProperties":false}}],"messages":[{"role":"user","content":"Weather?"}]}"#,
        );
        assert_ne!(status, 200, "{text}");
        let (status, _) = h.post(
            "/v1/messages",
            r#"{"model":"any","max_tokens":256,"output_config":{"format":{"type":"xml"}},"messages":[{"role":"user","content":"Who?"}]}"#,
        );
        assert_eq!(status, 400);
    }

    /// `thinking_budget_tokens`: a reply whose reasoning reaches the budget gets the family's
    /// end-of-thinking marker in place of its next token, and goes on with its answer from the prompt,
    /// the kept reasoning and the marker, with what is left of `max_tokens`.
    #[test]
    fn a_thinking_budget_closes_the_reasoning_and_the_answer_follows() {
        let h = harness();
        let tok = Arc::clone(&h.state.models[0].tokenizer);
        let thought = "one two three four five six seven eight nine ten";
        h.script(&format!("{thought}\n</think>\n\nnever shown"));
        h.script("\n\nThe answer.");
        let (status, r) = h.chat(r#","max_tokens":64,"thinking_budget_tokens":4,"gaudium_return_tokens":true"#);
        assert_eq!(status, 200, "{}", r.dump());
        let kept: Vec<i32> = tok.encode(thought, true)[..4].to_vec();
        let close = tok.encode("</think>", true);
        let answer = tok.encode("\n\nThe answer.", true);
        let msg = at(&r, &["choices", "0", "message"]);
        assert_eq!(s(msg, &["reasoning_content"]), tok.decode(&kept, false).trim());
        assert_eq!(s(msg, &["content"]), "The answer.");
        assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "stop");
        // the reply's tokens: the kept reasoning, the marker, the answer
        let want: Vec<i32> = kept.iter().chain(&close).chain(&answer).copied().collect();
        assert_eq!(
            at(&r, &["usage", "completion_tokens"]).as_u64(),
            Some(want.len() as u64)
        );
        assert_eq!(at(&r, &["gaudium", "tokens"]).dump(), ids_json(&want));
        assert_eq!(at(&r, &["gaudium", "thinking", "reasoning_tokens"]).as_u64(), Some(4));
        assert_eq!(
            at(&r, &["gaudium", "thinking", "forced_close"]),
            &JsonValue::Bool(true)
        );
        // the answer was prompted with the first prompt, the kept reasoning and the marker
        let prompts = h.prompts.lock().unwrap().clone();
        assert_eq!(prompts.len(), 2);
        assert_eq!(
            prompts[1],
            format!("{}{}</think>", prompts[0], tok.decode(&kept, false))
        );

        // a reply that closes its reasoning inside the budget runs once, as without a budget
        h.script("short\n</think>\n\nDone.");
        let (status, r) = h.chat(r#","max_tokens":64,"thinking_budget_tokens":40"#);
        assert_eq!(status, 200, "{}", r.dump());
        let msg = at(&r, &["choices", "0", "message"]);
        assert_eq!(
            (s(msg, &["reasoning_content"]), s(msg, &["content"])),
            ("short", "Done.")
        );
        assert_eq!(h.prompts.lock().unwrap().len(), 3);
        assert_eq!(
            at(&r, &["gaudium", "thinking", "forced_close"]),
            &JsonValue::Bool(false)
        );

        // the marker no longer fits after the reasoning: the reply ends at its length
        h.script(&format!("{thought}\n</think>\n\nnever shown"));
        let (status, r) = h.chat(r#","max_tokens":5,"thinking_budget_tokens":100"#);
        assert_eq!(status, 200, "{}", r.dump());
        assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "length");
        assert_eq!(h.prompts.lock().unwrap().len(), 4);

        // with `reasoning_format: "none"` the reasoning stays in the content, and the budget still
        // closes it at the cap: the same tokens and the same second prompt as with the split form
        h.script(&format!("{thought}\n</think>\n\nnever shown"));
        h.script("\n\nThe answer.");
        let (status, r) = h.chat(
            r#","max_tokens":64,"thinking_budget_tokens":4,"reasoning_format":"none","gaudium_return_tokens":true"#,
        );
        assert_eq!(status, 200, "{}", r.dump());
        let ignored = r.get("gaudium").and_then(|g| g.get("ignored")).map(JsonValue::dump);
        assert!(ignored.is_none(), "{ignored:?}");
        let msg = at(&r, &["choices", "0", "message"]);
        assert!(msg.get("reasoning_content").is_none(), "{}", r.dump());
        assert_eq!(
            s(msg, &["content"]),
            format!("{}</think>\n\nThe answer.", tok.decode(&kept, false))
        );
        assert_eq!(at(&r, &["gaudium", "tokens"]).dump(), ids_json(&want));
        assert_eq!(at(&r, &["gaudium", "thinking", "reasoning_tokens"]).as_u64(), Some(4));
        assert_eq!(
            at(&r, &["gaudium", "thinking", "forced_close"]),
            &JsonValue::Bool(true)
        );
        let prompts = h.prompts.lock().unwrap().clone();
        assert_eq!(prompts.len(), 6);
        assert_eq!(prompts[5], prompts[1]);
        // a reply that closes its reasoning inside the budget runs once, its text as generated
        h.script("short\n</think>\n\nDone.");
        let (status, r) = h.chat(
            r#","max_tokens":64,"thinking_budget_tokens":40,"reasoning_format":"none""#,
        );
        assert_eq!(status, 200, "{}", r.dump());
        assert_eq!(s(&r, &["choices", "0", "message", "content"]), "short\n</think>\n\nDone.");
        assert_eq!(h.prompts.lock().unwrap().len(), 7);

        // a completion has no reasoning span: the budget is not applied (one generation, the text
        // as generated) and the field is reported as unknown
        h.script(&format!("{thought}\n</think>\n\nall of it"));
        let (status, text) = h.post(
            "/v1/completions",
            r#"{"model":"any","prompt":"Go.","max_tokens":256,"thinking_budget_tokens":4}"#,
        );
        assert_eq!(status, 200, "{text}");
        let r = json::parse_json(&text).unwrap();
        assert_eq!(
            s(&r, &["choices", "0", "text"]),
            format!("{thought}\n</think>\n\nall of it"),
            "{text}"
        );
        assert!(
            at(&r, &["gaudium", "ignored"])
                .dump()
                .contains("thinking_budget_tokens"),
            "{text}"
        );
        assert!(r.get("gaudium").and_then(|g| g.get("thinking")).is_none(), "{text}");
        assert_eq!(h.prompts.lock().unwrap().len(), 8);
    }

    /// A report whose tokens the server replaced (a thinking-budget cut) or joined gives its rates
    /// from its own token list, not from the engine's count.
    #[test]
    fn replaced_tokens_set_the_reported_rates() {
        let mut rep = GenReport {
            generated_tokens: vec![1; 11],
            decode_ms: 100.0,
            launches: 2,
            decode_tok_s: 999.0,
            tokens_per_launch: 9.0,
            ..GenReport::default()
        };
        crate::server::set_token_rates(&mut rep);
        assert_eq!((rep.decode_tok_s, rep.tokens_per_launch), (100.0, 5.0));
    }

    /// `/v1/messages`: `thinking.budget_tokens` closes the thinking block at the budget; the text
    /// block follows.
    #[test]
    fn messages_thinking_budget_is_enforced() {
        let h = harness();
        let tok = Arc::clone(&h.state.models[0].tokenizer);
        let thought = "step ".repeat(1500);
        assert!(tok.encode(&thought, true).len() > 1024);
        h.script(&format!("{thought}\n</think>\n\nnever shown"));
        h.script("\n\nThe answer.");
        let (status, text) = h.post(
            "/v1/messages",
            r#"{"model":"any","max_tokens":4096,"thinking":{"type":"enabled","budget_tokens":1024},
                "messages":[{"role":"user","content":"Think."}]}"#,
        );
        assert_eq!(status, 200, "{text}");
        let r = json::parse_json(&text).unwrap();
        let blocks = at(&r, &["content"]).as_array().unwrap();
        let kinds: Vec<&str> = blocks.iter().map(|b| s(b, &["type"])).collect();
        assert_eq!(kinds, ["thinking", "text"]);
        assert_eq!(s(&blocks[1], &["text"]), "The answer.");
        assert_eq!(s(&r, &["stop_reason"]), "end_turn");
        assert!(h.last_prompt().ends_with("</think>"));
        let kept = tok.encode(&thought, true)[..1024].to_vec();
        assert_eq!(s(&blocks[0], &["thinking"]), tok.decode(&kept, false).trim());

        // a budget at max_tokens is refused in this API's shape
        let (status, text) = h.post(
            "/v1/messages",
            r#"{"model":"any","max_tokens":1024,"thinking":{"type":"enabled","budget_tokens":1024},
                "messages":[{"role":"user","content":"Think."}]}"#,
        );
        assert_eq!(status, 400, "{text}");
        assert!(text.contains("less than max_tokens"), "{text}");
    }

    /// A thinking budget runs with sampling penalties and a logit bias: the answer after a forced
    /// close is a second generation, and its penalties count the kept reasoning and the marker as
    /// its own tokens (`pen_carried`). A bias that bans a token of the marker is refused with the
    /// budget, before the engine; structured output with a budget is still refused.
    #[test]
    fn a_thinking_budget_with_penalties_carries_the_counts_over() {
        let h = harness();
        let tok = Arc::clone(&h.state.models[0].tokenizer);
        let thought = "one two three four five six seven eight nine ten";
        let kept: Vec<i32> = tok.encode(thought, true)[..4].to_vec();
        let close = tok.encode("</think>", true);
        let carried: Vec<i32> = kept.iter().chain(&close).copied().collect();
        for extra in [
            r#","presence_penalty":0.5"#,
            r#","logit_bias":{"7":-100}"#,
            r#","repetition_penalty":1.1"#,
        ] {
            h.script(&format!("{thought}\n</think>\n\nnever shown"));
            h.script("\n\nP {presence} {carried}.");
            let before = h.prompts.lock().unwrap().len();
            let (status, r) = h.chat(&format!(
                r#","max_tokens":160,"thinking_budget_tokens":4,"gaudium_return_tokens":true{extra}"#
            ));
            assert_eq!(status, 200, "{extra}: {}", r.dump());
            let msg = at(&r, &["choices", "0", "message"]);
            assert_eq!(s(msg, &["reasoning_content"]), tok.decode(&kept, false).trim());
            // the first generation started its counts from none; the answer's carried the kept
            // reasoning and the marker
            assert_eq!(
                s(msg, &["content"]),
                format!(
                    "P {} {:?}.",
                    if extra.contains("presence") { "0.5" } else { "0" },
                    carried
                ),
                "{extra}"
            );
            assert_eq!(
                at(&r, &["gaudium", "thinking", "forced_close"]),
                &JsonValue::Bool(true)
            );
            assert_eq!(h.prompts.lock().unwrap().len(), before + 2, "{extra}");
        }
        // a bias that bans a token of the marker is refused before the engine runs
        for id in &close {
            let before = h.prompts.lock().unwrap().len();
            let (status, r) = h.chat(&format!(
                r#","max_tokens":64,"thinking_budget_tokens":4,"logit_bias":{{"{id}":-100}}"#
            ));
            assert_eq!(status, 400, "{}", r.dump());
            assert!(r.dump().contains("end-of-thinking marker"), "{}", r.dump());
            assert_eq!(h.prompts.lock().unwrap().len(), before);
            // without the budget the ban applies as usual
            h.script("</think>\n\nHi.");
            let (status, r) = h.chat(&format!(r#","logit_bias":{{"{id}":-100}}"#));
            assert_eq!(status, 200, "{}", r.dump());
        }
        // a constrained reply with a budget is still refused
        let (status, r) = h.chat(&format!(
            r#","max_tokens":64,"thinking_budget_tokens":4,{PERSON}"#
        ));
        assert_eq!(status, 400, "{}", r.dump());
        assert!(r.dump().contains("thinking_budget_tokens"), "{}", r.dump());
    }

    /// A thinking budget with more than one choice is refused (`ch_think_ok`): the reply resumed
    /// after a forced close is one second generation, so the choices would share one think gate.
    /// One choice with a budget, and `n` choices without one, still run.
    #[test]
    fn a_thinking_budget_with_n_choices_is_refused() {
        let h = harness();
        for n in [2, 3] {
            let before = h.prompts.lock().unwrap().len();
            let (status, r) = h.chat(&format!(
                r#","max_tokens":64,"thinking_budget_tokens":4,"n":{n},"temperature":0.5"#
            ));
            assert_eq!(status, 400, "n = {n}: {}", r.dump());
            assert!(
                r.dump().contains("thinking_budget_tokens") && r.dump().contains("n > 1"),
                "{}",
                r.dump()
            );
            assert_eq!(h.prompts.lock().unwrap().len(), before, "refused before the engine");
        }
        // greedy too: its choices are one generation, but each would still be cut at the budget
        let (status, r) = h.chat(r#","thinking_budget_tokens":4,"n":2,"temperature":0"#);
        assert_eq!(status, 400, "{}", r.dump());
        h.script("a\n</think>\n\nHi.");
        let (status, r) = h.chat(r#","max_tokens":64,"thinking_budget_tokens":32,"n":1"#);
        assert_eq!(status, 200, "{}", r.dump());
        h.script("a</think>\n\nOne.");
        h.script("b</think>\n\nTwo.");
        let (status, r) = h.chat(r#","n":2,"temperature":0.5"#);
        assert_eq!(status, 200, "{}", r.dump());
    }

    /// Every sampled choice of a penalised request runs with the request's penalties and its own
    /// seed, as a generation of its own (the engine starts each generation's penalty counts from
    /// none, so no choice is penalised for another choice's tokens).
    #[test]
    fn penalised_n_choices_each_run_with_the_penalties_and_their_seed() {
        let h = harness();
        for _ in 0..3 {
            h.script("hm</think>\n\nP {presence} {seed}.");
        }
        let before = h.prompts.lock().unwrap().len();
        let (status, r) = h.chat(r#","n":3,"temperature":0.7,"seed":40,"presence_penalty":0.5"#);
        assert_eq!(status, 200, "{}", r.dump());
        assert_eq!(h.prompts.lock().unwrap().len(), before + 3, "three generations");
        for i in 0..3 {
            assert_eq!(
                s(&r, &["choices", &i.to_string(), "message", "content"]),
                format!("P 0.5 {}.", 40 + i)
            );
        }
    }

    /// A cancel of a request with `n` choices stops every one of its generations, the one that runs
    /// and the ones that have not started, and the request still answers once each ended.
    #[test]
    fn a_cancel_stops_every_choice() {
        check_cancel_and_recovery(harness());
    }

    pub(in crate::server::http_tests) fn check_cancel_and_recovery(h: Harness) {
        h.script("</think>\n\nabcdefghijklmnopqrstuvwxyz");
        h.script("</think>\n\nzyxwvutsrqponmlkjihgfedcba");
        h.hold_after(3);
        thread::scope(|sc| {
            let run = sc.spawn(|| h.chat(r#","n":2,"temperature":0.5,"seed":3"#));
            let id = h.held_request();
            let (status, ok) = h.post(
                "/v1/chat/completions/control",
                &format!(r#"{{"id":{}}}"#, jq(&id)),
            );
            assert_eq!(status, 200, "{ok}");
            assert!(ok.contains("true"), "{ok}");
            h.release();
            let (status, r) = run.join().unwrap();
            assert_eq!(status, 200, "{}", r.dump());
            for i in 0..2 {
                assert_eq!(
                    s(&r, &["choices", &i.to_string(), "finish_reason"]),
                    "cancelled",
                    "{}",
                    r.dump()
                );
            }
            assert_eq!(s(&r, &["choices", "1", "message", "content"]), "", "the second never ran a token");
            assert_eq!(s(&r, &["gaudium", "cut"]), "cancel", "{}", r.dump());
        });
        h.script("</think>\n\nwhole");
        assert!(at(&h.chat("").1, &["gaudium"]).get("cut").is_none(), "a whole reply is not cut");
    }

    /// The Messages API has no word for a cut reply: one that a stop of the server cut is unfinished, one that was
    /// cancelled by hand is over, unless it holds calls, which nobody shall run then. On one lane and two.
    #[test]
    fn a_cut_messages_reply_says_what_its_client_should_do() {
        let call = "</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>";
        for (stop, calls, says) in [(true, false, "max_tokens"), (true, true, "max_tokens"), (false, true, "max_tokens"), (false, false, "end_turn")] {
            for lanes in [1, 2] {
                let what = format!("by a stop {stop}, with calls {calls}, lanes {lanes}");
                let mut h = harness();
                Arc::get_mut(&mut h.state).unwrap().models[0].lanes = lanes;
                let begins = if calls { call } else { "</think>\n\nabc" };
                h.script(&format!("{begins}\ndefghijklmnopqrstuvwxyz"));
                h.hold_after(h.state.models[0].tokenizer.encode(begins, true).len() + 3);
                let body = format!(r#"{{"max_tokens":256,{MESSAGES_TOOLS},"messages":[{{"role":"user","content":"Hi"}}]}}"#);
                let (status, text) = thread::scope(|sc| {
                    let run = sc.spawn(|| h.post("/v1/messages", &body));
                    let id = h.held_request();
                    // (with lanes the engine may write before the request has noted that it runs: a stop refuses it then)
                    wait_until("the reply runs", || h.state.cancels.lock().unwrap().values().any(|e| e.runs.load(Ordering::SeqCst)));
                    if stop {
                        stops_replies(&h, 16, || {
                            wait_until(&what, || h.state.cancels.lock().unwrap().values().any(|e| stop_finished(e)));
                            h.release();
                            run.join().unwrap()
                        })
                    } else {
                        let (_, ok) = h.post("/v1/chat/completions/control", &format!(r#"{{"id":{}}}"#, jq(&id)));
                        assert!(ok.contains("true"), "{what}: {ok}");
                        h.release();
                        run.join().unwrap()
                    }
                });
                assert_eq!(status, 200, "{what}: {text}");
                let r = json::parse_json(&text).unwrap();
                assert_eq!(text.contains(r#""tool_use""#), calls, "{what}: {text}");
                assert_eq!(s(&r, &["stop_reason"]), says, "{what}: {text}");
                assert_eq!(s(&r, &["gaudium", "cut"]), if stop { "stop" } else { "cancel" }, "{what}: {text}");
            }
        }
    }

    /// Planned drafting labels for an unloaded Direct model must match the labels announced by
    /// its loaded engine for every Direct family, on one lane and on two (#1047).
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn planned_direct_drafting_labels_match_loaded_engine_for_every_family_one_and_two_lanes() {
        use crate::engine::direct_target::{DirectTarget, FAMILIES};
        use crate::engine::gemma4::spec::{G4Assist, G4Drafter, G4SpecCfg};
        use crate::engine::nemochonk::runtime::drafter::{DrafterKind, DEFAULT_MTP_DEPTH};
        use crate::engine::shared::spec::{SpecConfig, SpecMethod};
        use crate::engine::EngineConfig;
        use crate::model_spec::ModelFamily as F;

        // `DFlash2Cfg::names_itself` inspects `config.json` to distinguish a Qwen3 Direct
        // DFlash2 drafter from DSpine.
        let dflash_dir = std::env::temp_dir().join(format!(
            "gaudium-1047-dflash-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dflash_dir).unwrap();
        std::fs::write(
            dflash_dir.join("config.json"),
            r#"{"dflash_config":{"conv_group_size":4}}"#,
        )
        .unwrap();

        let assist_json = r#"{
            "model_type": "gemma4_assistant", "backbone_hidden_size": 3840, "use_ordered_embeddings": false,
            "text_config": {
                "hidden_size": 1024, "intermediate_size": 8192, "num_attention_heads": 16, "vocab_size": 262144,
                "num_hidden_layers": 4, "num_kv_shared_layers": 4, "hidden_size_per_layer_input": 0,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                "num_key_value_heads": 8, "head_dim": 256, "num_global_key_value_heads": 2, "global_head_dim": 512,
                "sliding_window": 1024, "hidden_activation": "gelu_pytorch_tanh", "final_logit_softcapping": null
            }
        }"#;
        let g4_assist = || G4Assist::from_config_json(std::path::Path::new("/assist"), assist_json).unwrap();

        // Every Direct family (all 9 text ModelFamily variants across all 6 DirectTarget owners),
        // comparing unloaded pre-load planning against the SpecInfo produced by each family's
        // loaded engine code on 1 lane and on 2 lanes.
        struct Case {
            family: F,
            draft_model: Option<PathBuf>,
            own_mtp: bool,
        }
        let cases = [
            Case { family: F::Qwen3, draft_model: Some(PathBuf::from("test-dspine")), own_mtp: false },
            Case { family: F::Qwen3Moe, draft_model: Some(PathBuf::from("test-dspine")), own_mtp: false },
            Case { family: F::Qwen35Dense, draft_model: Some(PathBuf::from("test-dspine")), own_mtp: false },
            Case { family: F::Qwen35Moe, draft_model: Some(dflash_dir.clone()), own_mtp: false },
            Case { family: F::Qwen4Moe, draft_model: Some(PathBuf::from("test-dflash2")), own_mtp: false },
            Case { family: F::MuseGlimmer, draft_model: Some(PathBuf::from("test-dflash2")), own_mtp: false },
            Case { family: F::Gemma4, draft_model: Some(PathBuf::from("test-assistant")), own_mtp: false },
            Case { family: F::Inkling2, draft_model: None, own_mtp: true },
            Case { family: F::NemoChonk, draft_model: None, own_mtp: true },
        ];

        // Cover every DirectTarget owner so a new Direct family cannot skip this check.
        for target in FAMILIES {
            assert!(
                cases.iter().any(|c| DirectTarget::for_model(c.family).unwrap().family == target.family),
                "missing Direct family owner {:?}",
                target.family
            );
        }

        for case in &cases {
            let owner = DirectTarget::for_model(case.family).unwrap().family;
            for lanes in [1usize, 2usize] {
                let mut h = harness();
                let state = Arc::get_mut(&mut h.state).unwrap();
                state.models[0].spec.family = case.family;
                state.models[0].lanes = lanes;
                let id = state.models[0].id.clone();
                state.cfg.per_model = vec![(
                    id.clone(),
                    ModelRunOptions {
                        direct_family: Some(owner),
                        parallel: Some(lanes as u64),
                        draft_model: case.draft_model.clone(),
                        own_mtp: case.own_mtp,
                        ..Default::default()
                    },
                )];
                let worker = direct::Route::Glimmer {
                    h6: "unused".into(),
                    profile: None,
                    bytes: 1,
                    beside: None,
                };
                state.comparison = Some(direct::Comparison::Aliases([(id, worker)].into()));

                let planned = state.run_facts(0);
                assert!(!planned.from_engine, "{:?} lanes={lanes}", case.family);
                let planned_set = readout::method_set(planned.drafter.as_ref());

                // Build the loaded engine's SpecInfo through each family's own engine code.
                let loaded_info = match case.family {
                    F::Qwen3 | F::Qwen3Moe | F::Qwen35Dense | F::Qwen35Moe => {
                        let draft = case.draft_model.clone().unwrap();
                        let (method, mut draft_k) = if case.family == F::Qwen35Moe {
                            (SpecMethod::DFlash2 { draft_model: draft }, vec![7])
                        } else {
                            (SpecMethod::DSpine { draft_model: draft }, vec![15, 7])
                        };
                        if lanes > 1 {
                            direct::lanes_widths(&mut draft_k);
                        }
                        let mut cfg = EngineConfig::new(PathBuf::from("model"), PathBuf::from("kernels"));
                        cfg.max_ctx = 8192;
                        cfg.lanes = lanes as u64;
                        cfg.spec = Some(SpecConfig { method, draft_k });
                        crate::engine::qwen3::direct::loaded_spec_info_for_test(&cfg)
                            .unwrap()
                            .unwrap()
                    }
                    F::Qwen4Moe => {
                        let draft = case.draft_model.clone().unwrap();
                        let mut spec = SpecConfig {
                            method: SpecMethod::DFlash2 { draft_model: draft.clone() },
                            draft_k: vec![],
                        };
                        if lanes == 1 {
                            let mut cfg = EngineConfig::new(PathBuf::from("model"), PathBuf::from("kernels"));
                            cfg.spec = Some(spec);
                            crate::engine::direct_worker::qwen4_spec_info_for_test(
                                &cfg,
                                &state.models[0].spec,
                                Some(draft),
                            )
                            .unwrap()
                            .unwrap()
                        } else {
                            crate::engine::qwen4::direct::batch_worker::drafter_spec_info(&mut spec)
                        }
                    }
                    F::MuseGlimmer => crate::engine::muse_glimmer::direct::assistant_spec_info_for_test().unwrap(),
                    F::Gemma4 => {
                        let (_, _, draft_k) =
                            crate::server::admission::planned_drafter_of(&state.cfg, &state.models[0].id).unwrap();
                        G4SpecCfg::new(G4Drafter::Assist(g4_assist()), &draft_k)
                            .unwrap()
                            .info()
                    }
                    F::Inkling2 => crate::engine::inkling2::direct::default_spec_info_for_test().unwrap(),
                    F::NemoChonk => crate::engine::nemochonk::runtime::engine::build_spec_info(
                        DrafterKind::BuiltInMtp { depth: DEFAULT_MTP_DEPTH },
                        DEFAULT_MTP_DEPTH,
                    )
                    .unwrap(),
                    F::Gemma4Assistant => unreachable!(),
                };
                let loaded_drafter = DrafterFacts::from_engine(&loaded_info, None);
                let loaded_set = readout::method_set(Some(&loaded_drafter));

                assert_eq!(
                    planned_set, loaded_set,
                    "unloaded Direct {:?} ({lanes} lane(s)) planned != loaded",
                    case.family
                );

                let entry = json::parse_json(&state.model_entry_json(0)).unwrap();
                assert_eq!(
                    s(&entry, &["meta", "greedy"]),
                    loaded_set.0,
                    "{:?} lanes={lanes} /v1/models greedy",
                    case.family
                );
                assert_eq!(
                    s(&entry, &["meta", "sampled"]),
                    loaded_set.1,
                    "{:?} lanes={lanes} /v1/models sampled",
                    case.family
                );
            }
        }
        let _ = std::fs::remove_dir_all(&dflash_dir);
    }

    /// An unloaded Direct Gemma 4 model with two drafters (`--draft-model` + `--draft-beside`)
    /// must join the widths of both drafters the same way `G4SpecCfg::info_of` does (#1094),
    /// while keeping the first drafter's own width for `G4SpecCfg::open`.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn unloaded_gemma4_with_second_drafter_matches_loaded_info_of() {
        use crate::engine::gemma4::spec::G4SpecCfg;
        use crate::engine::shared::spec::{SpecConfig, SpecMethod};
        use crate::model_spec::ModelFamily as F;

        let root = std::env::temp_dir().join(format!(
            "gaudium-1094-beside-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let assist_dir = root.join("gemma4-assistant");
        let block_dir = root.join("gemma4-dflash");
        std::fs::create_dir_all(&assist_dir).unwrap();
        std::fs::create_dir_all(&block_dir).unwrap();
        std::fs::write(
            assist_dir.join("config.json"),
            r#"{
                "model_type": "gemma4_assistant", "backbone_hidden_size": 5376, "use_ordered_embeddings": false,
                "text_config": {
                    "hidden_size": 1024, "intermediate_size": 8192, "num_attention_heads": 16, "vocab_size": 262144,
                    "num_hidden_layers": 4, "num_kv_shared_layers": 4, "hidden_size_per_layer_input": 0,
                    "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                    "num_key_value_heads": 8, "head_dim": 256, "num_global_key_value_heads": 2, "global_head_dim": 512,
                    "sliding_window": 1024, "hidden_activation": "gelu_pytorch_tanh", "final_logit_softcapping": null
                }
            }"#,
        )
        .unwrap();
        std::fs::write(
            block_dir.join("config.json"),
            r#"{
                "architectures": ["DFlashDraftModel"],
                "block_size": 16,
                "dflash_config": {"mask_token_id": 4, "target_layer_ids": [1, 10, 19, 27, 36, 45]},
                "head_dim": 128, "hidden_act": "silu", "hidden_size": 5376, "intermediate_size": 7680,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 8,
                "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
                "sliding_window": 2048, "vocab_size": 262144
            }"#,
        )
        .unwrap();

        for (first_dir, second_dir, first_want_k) in [
            (&assist_dir, &block_dir, vec![4u64]),
            (&block_dir, &assist_dir, vec![15u64, 7]),
        ] {
            let mut h = harness();
            let state = Arc::get_mut(&mut h.state).unwrap();
            state.models[0].spec.family = F::Gemma4;
            state.models[0].lanes = 1;
            let id = state.models[0].id.clone();
            state.cfg.per_model = vec![(
                id.clone(),
                ModelRunOptions {
                    direct_family: Some(F::Gemma4),
                    parallel: Some(1),
                    draft_model: Some(first_dir.clone()),
                    draft_beside: Some(second_dir.clone()),
                    ..Default::default()
                },
            )];
            let worker = direct::Route::Glimmer {
                h6: "unused".into(),
                profile: None,
                bytes: 1,
                beside: None,
            };
            state.comparison = Some(direct::Comparison::Aliases([(id.clone(), worker)].into()));

            // Primary drafter keeps its own widths for G4SpecCfg::open.
            let (_, _, primary_k) =
                crate::server::admission::planned_drafter_of(&state.cfg, &id).unwrap();
            assert_eq!(primary_k, first_want_k);

            // Loaded engine opens first with primary_k and second with G4SpecCfg::beside, then joins via info_of.
            let first = G4SpecCfg::open(&SpecConfig {
                method: SpecMethod::Assistant { draft_model: first_dir.clone() },
                draft_k: primary_k,
            })
            .unwrap();
            let second = G4SpecCfg::beside(second_dir).unwrap();
            let loaded_info = G4SpecCfg::info_of([&first, &second]).unwrap();
            let loaded_drafter = DrafterFacts::from_engine(&loaded_info, None);
            let loaded_set = readout::method_set(Some(&loaded_drafter));

            let planned = state.run_facts(0);
            assert!(!planned.from_engine);
            let planned_drafter = planned.drafter.as_ref().unwrap();
            assert_eq!(planned_drafter.draft_k, loaded_info.draft_k);
            assert_eq!(readout::method_set(Some(planned_drafter)), loaded_set);

            let entry = json::parse_json(&state.model_entry_json(0)).unwrap();
            assert_eq!(s(&entry, &["meta", "greedy"]), loaded_set.0);
            assert_eq!(s(&entry, &["meta", "sampled"]), loaded_set.1);
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    // ---------------------------------------------------------------------------------------------
    // The Responses API (`responses.rs`)
    // ---------------------------------------------------------------------------------------------


}
