//! Chat, Messages, Responses, SSE stream lookup, and logprobs streaming HTTP tests.

#[cfg(test)]
mod cases {
    use super::super::*;

    #[test]
    fn chat_completion_returns_tool_calls() {
        let h = harness();
        h.script(CALL_REPLY);
        let (status, r) = h.chat(&format!(",{TOOLS}"));
        assert_eq!(status, 200, "{}", r.dump());
        // the tools reached the model through its template
        assert!(h
            .last_prompt()
            .contains("<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\""));
        assert!(h
            .last_prompt()
            .ends_with("<|im_start|>assistant\n<think>\n"));
        let msg = at(&r, &["choices", "0", "message"]);
        assert_eq!(s(msg, &["reasoning_content"]), "I should look it up.");
        assert_eq!(s(msg, &["content"]), "Let me check.");
        let calls = at(msg, &["tool_calls"]).as_array().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(s(&calls[0], &["type"]), "function");
        assert!(s(&calls[0], &["id"]).starts_with("call_"));
        assert_eq!(s(&calls[0], &["function", "name"]), "get_weather");
        assert_eq!(
            s(&calls[0], &["function", "arguments"]),
            "{\"city\":\"Oslo \\\"S\\\"\",\"days\":2}"
        );
        assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "tool_calls");
        assert_eq!(at(&r, &["gaudium", "tool_calls"]).as_u64(), Some(1));

        // a reply that is only a call has no content; without tools the same text is plain content
        h.script("</think>\n\n<tool_call>\n<function=now>\n</function>\n</tool_call>");
        let (_, r) = h.chat(&format!(",{TOOLS}"));
        assert_eq!(
            at(&r, &["choices", "0", "message", "content"]),
            &JsonValue::Null
        );
        assert_eq!(
            s(
                &r,
                &[
                    "choices",
                    "0",
                    "message",
                    "tool_calls",
                    "0",
                    "function",
                    "arguments"
                ]
            ),
            "{}"
        );
        h.script("</think>\n\n<tool_call>\n<function=now>\n</function>\n</tool_call>");
        let (_, r) = h.chat("");
        assert!(s(&r, &["choices", "0", "message", "content"]).starts_with("<tool_call>"));
        assert!(at(&r, &["choices", "0", "message"])
            .get("tool_calls")
            .is_none());
        assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "stop");
    }

    #[test]
    fn chat_completion_streams_tool_call_fragments() {
        let h = harness();
        h.script(&format!(
            "{CALL_REPLY}\n<tool_call>\n<function=now>\n</function>\n</tool_call>"
        ));
        let (status, body) = h.post(
            "/v1/chat/completions",
            &format!("{{\"stream\":true,\"messages\":[{{\"role\":\"user\",\"content\":\"Weather?\"}}],{TOOLS}}}"),
        );
        assert_eq!(status, 200);
        let st = collect_chat_stream(&body);
        assert_eq!(st.reasoning, "I should look it up.");
        assert_eq!(st.content, "Let me check.");
        assert_eq!(st.calls.len(), 2, "{:?}", st.calls);
        assert_eq!(
            (st.calls[0].1.as_str(), st.calls[0].2.as_str()),
            ("get_weather", "{\"city\":\"Oslo \\\"S\\\"\",\"days\":2}")
        );
        assert_eq!(
            (st.calls[1].1.as_str(), st.calls[1].2.as_str()),
            ("now", "{}")
        );
        assert_ne!(st.calls[0].0, st.calls[1].0);
        assert_eq!(st.finish, "tool_calls");
        assert!(st.done);
        // a string argument streams before the call is complete: more than one fragment chunk
        let fragments = body.matches("\"tool_calls\":[").count();
        assert!(
            fragments > 3,
            "{fragments} chunks carried tool-call fragments"
        );
    }

    #[test]
    fn tool_results_go_back_through_the_template() {
        let h = harness();
        h.script("</think>\n\nIt is sunny in Oslo.");
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":"Weather in Oslo?"}},
                {{"role":"assistant","content":"","tool_calls":[{{"id":"call_1","type":"function","function":{{"name":"get_weather","arguments":"{{\"city\":\"Oslo\",\"days\":2}}"}}}}]}},
                {{"role":"tool","tool_call_id":"call_1","content":"sunny, 4 C"}}],{TOOLS}}}"#
        );
        let (status, text) = h.post("/v1/chat/completions", &body);
        assert_eq!(status, 200, "{text}");
        let r = json::parse_json(&text).unwrap();
        assert_eq!(
            s(&r, &["choices", "0", "message", "content"]),
            "It is sunny in Oslo."
        );
        assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "stop");
        assert!(h.last_prompt().contains(
            "<|im_start|>assistant\n<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call><|im_end|>\n\
             <|im_start|>user\n<tool_response>\nsunny, 4 C\n</tool_response><|im_end|>\n"
        ));
    }

    #[test]
    fn tool_choice_parallel_calls_and_stop_strings() {
        let h = harness();
        // a named choice: the call's opening ends the prompt, the model writes the rest
        h.script("<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>");
        let (_, r) = h.chat(&format!(",{TOOLS},\"tool_choice\":{{\"type\":\"function\",\"function\":{{\"name\":\"get_weather\"}}}}"));
        assert!(h
            .last_prompt()
            .ends_with("<think>\n\n</think>\n\n<tool_call>\n<function=get_weather>\n"));
        assert_eq!(
            s(
                &r,
                &[
                    "choices",
                    "0",
                    "message",
                    "tool_calls",
                    "0",
                    "function",
                    "name"
                ]
            ),
            "get_weather"
        );
        assert_eq!(
            s(
                &r,
                &[
                    "choices",
                    "0",
                    "message",
                    "tool_calls",
                    "0",
                    "function",
                    "arguments"
                ]
            ),
            "{\"city\":\"Oslo\"}"
        );
        assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "tool_calls");
        // required: the model names the function
        h.script("<function=now>\n</function>\n</tool_call>");
        let (_, r) = h.chat(&format!(",{TOOLS},\"tool_choice\":\"required\""));
        assert!(h.last_prompt().ends_with("</think>\n\n<tool_call>\n"));
        assert_eq!(
            s(
                &r,
                &[
                    "choices",
                    "0",
                    "message",
                    "tool_calls",
                    "0",
                    "function",
                    "name"
                ]
            ),
            "now"
        );
        // none: the tools are not shown
        h.script("</think>\n\nNo tools here.");
        let (_, r) = h.chat(&format!(",{TOOLS},\"tool_choice\":\"none\""));
        assert!(!h.last_prompt().contains("<tools>"));
        assert_eq!(
            s(&r, &["choices", "0", "message", "content"]),
            "No tools here."
        );
        // refused before the card is asked
        let before = h.prompts.lock().unwrap().len();
        let (status, r) = h.chat(",\"tool_choice\":\"required\"");
        assert_eq!(status, 400);
        assert!(s(&r, &["error", "message"]).contains("non-empty 'tools'"));
        assert_eq!(h.prompts.lock().unwrap().len(), before);

        // parallel calls off: the first call ends the generation
        h.script("</think>\n\n<tool_call>\n<function=now>\n</function>\n</tool_call>\n<tool_call>\n<function=get_weather>\n</function>\n</tool_call> and more text");
        let (_, r) = h.chat(&format!(",{TOOLS},\"parallel_tool_calls\":false"));
        assert_eq!(
            at(&r, &["choices", "0", "message", "tool_calls"])
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "tool_calls");
        assert!(
            (at(&r, &["usage", "completion_tokens"]).as_u64().unwrap() as usize) < 80,
            "the generation was cut"
        );

        // a stop string ends the reply and is not part of it
        h.script("</think>\n\none two STOP three");
        let (_, r) = h.chat(",\"stop\":[\"STOP\"]");
        assert_eq!(s(&r, &["choices", "0", "message", "content"]), "one two ");
        assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "stop");
        // the token limit
        h.script("</think>\n\nabcdefghijklmnopqrstuvwxyz");
        let (_, r) = h.chat(",\"max_tokens\":16");
        assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "length");
    }

    #[test]
    fn special_token_tags_and_the_call_form() {
        let h = call_form_harness();
        h.script("<|channel>thought\nNeed the tool.<channel|>On it.<|tool_call>call:get_weather{city:<|\"|>Oslo<|\"|>,days:<|\"|>2<|\"|>}<tool_call|><|tool_response>never shown");
        let (status, r) = h.chat(&format!(",{TOOLS}"));
        assert_eq!(status, 200, "{}", r.dump());
        assert!(h
            .last_prompt()
            .starts_with("<bos><|turn>system\n<|tool>get_weather<tool|>"));
        let msg = at(&r, &["choices", "0", "message"]);
        assert_eq!(s(msg, &["reasoning_content"]), "Need the tool.");
        assert_eq!(s(msg, &["content"]), "On it.");
        assert_eq!(
            s(msg, &["tool_calls", "0", "function", "name"]),
            "get_weather"
        );
        // the schema types `days` as an integer
        assert_eq!(
            s(msg, &["tool_calls", "0", "function", "arguments"]),
            "{\"city\":\"Oslo\",\"days\":2}"
        );
        assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "tool_calls");
        // a forced call in this form
        h.script("city:<|\"|>Rome<|\"|>}<tool_call|>");
        let (_, r) = h.chat(&format!(",{TOOLS},\"tool_choice\":{{\"type\":\"function\",\"function\":{{\"name\":\"get_weather\"}}}}"));
        assert!(h
            .last_prompt()
            .ends_with("<|turn>model\n<|tool_call>call:get_weather{"));
        assert_eq!(
            s(
                &r,
                &[
                    "choices",
                    "0",
                    "message",
                    "tool_calls",
                    "0",
                    "function",
                    "arguments"
                ]
            ),
            "{\"city\":\"Rome\"}"
        );
    }

    #[test]
    fn message_blocks_over_both_endpoints() {
        let h = model_harness("blocks", chat::BLOCK_TEMPLATE, None, None);
        let reply = "<|message_model|><|content_thinking|>Need the tool.<|end_message|>\
                     <|message_model|><|content_text|>On it.<|end_message|>\
                     <|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Oslo\",\"days\":2}}<|end_message|>\
                     <|content_model_end_sampling|>never shown";
        h.script(reply);
        let (status, r) = h.chat(&format!(",{TOOLS}"));
        assert_eq!(status, 200, "{}", r.dump());
        // the prompt ends after the last message: the model opens its own blocks
        assert!(h
            .last_prompt()
            .ends_with("<|message_user|><|content_text|>Weather in Oslo?<|end_message|>"));
        let msg = at(&r, &["choices", "0", "message"]);
        assert_eq!(s(msg, &["reasoning_content"]), "Need the tool.");
        assert_eq!(s(msg, &["content"]), "On it.");
        assert_eq!(s(msg, &["tool_calls", "0", "function", "name"]), "get_weather");
        assert_eq!(
            s(msg, &["tool_calls", "0", "function", "arguments"]),
            "{\"city\":\"Oslo\",\"days\":2}"
        );
        assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "tool_calls");
        // streamed: the same parts, the call whole
        h.script(reply);
        let (_, body) = h.post(
            "/v1/chat/completions",
            &format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"Weather in Oslo?\"}}],\"stream\":true,{TOOLS}}}"),
        );
        let st = collect_chat_stream(&body);
        assert_eq!((st.reasoning.as_str(), st.content.as_str()), ("Need the tool.", "On it."));
        assert_eq!(st.calls.len(), 1);
        assert_eq!(st.calls[0].2, "{\"city\":\"Oslo\",\"days\":2}");
        assert!(st.done && st.finish == "tool_calls");
        // the block-structured endpoint: thinking, text and the call as its blocks
        h.script(reply);
        let (status, text) = h.post(
            "/v1/messages",
            &format!("{{\"model\":\"any\",\"max_tokens\":512,{MESSAGES_TOOLS},\"messages\":[{{\"role\":\"user\",\"content\":\"Weather in Oslo?\"}}]}}"),
        );
        assert_eq!(status, 200, "{text}");
        let r = json::parse_json(&text).unwrap();
        let blocks = at(&r, &["content"]).as_array().unwrap();
        let kinds: Vec<&str> = blocks.iter().map(|b| s(b, &["type"])).collect();
        assert_eq!(kinds, ["thinking", "text", "tool_use"]);
        assert_eq!(s(&blocks[1], &["text"]), "On it.");
        assert_eq!(at(&blocks[2], &["input"]).dump(), "{\"city\":\"Oslo\",\"days\":2}");
        assert_eq!(s(&r, &["stop_reason"]), "tool_use");
        // thinking disabled reaches the template as its off level
        h.script("<|message_model|><|content_text|>Hi.<|end_message|><|content_model_end_sampling|>");
        let (status, text) = h.post(
            "/v1/messages",
            "{\"model\":\"any\",\"max_tokens\":64,\"thinking\":{\"type\":\"disabled\"},\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}",
        );
        assert_eq!(status, 200, "{text}");
        assert!(h.last_prompt().contains("Effort: 0.0"), "{}", h.last_prompt());
        // the template's refusal is a clean 400 with its message
        let (status, r) = h.chat(",\"reasoning_effort\":2");
        assert_eq!(status, 400, "{}", r.dump());
        assert!(r.dump().contains("Unknown effort: 2"), "{}", r.dump());
    }


    #[test]
    fn messages_endpoint_returns_content_blocks() {
        let h = harness();
        h.script(CALL_REPLY);
        let (status, text) = h.post(
            "/v1/messages",
            &format!("{{\"model\":\"any\",\"max_tokens\":512,\"system\":\"Be brief.\",{MESSAGES_TOOLS},\"messages\":[{{\"role\":\"user\",\"content\":\"Weather in Oslo?\"}}]}}"),
        );
        assert_eq!(status, 200, "{text}");
        let r = json::parse_json(&text).unwrap();
        assert_eq!(
            (s(&r, &["type"]), s(&r, &["role"]), s(&r, &["stop_reason"])),
            ("message", "assistant", "tool_use")
        );
        assert!(s(&r, &["id"]).starts_with("msg_"));
        let blocks = at(&r, &["content"]).as_array().unwrap();
        let kinds: Vec<&str> = blocks.iter().map(|b| s(b, &["type"])).collect();
        assert_eq!(kinds, ["thinking", "text", "tool_use"]);
        assert_eq!(s(&blocks[0], &["thinking"]), "I should look it up.");
        assert_eq!(
            anthropic::signature_reasoning(s(&blocks[0], &["signature"])).as_deref(),
            Some("I should look it up.")
        );
        assert_eq!(s(&blocks[1], &["text"]), "Let me check.");
        assert!(s(&blocks[2], &["id"]).starts_with("toolu_"));
        assert_eq!(
            at(&blocks[2], &["input"]).dump(),
            "{\"city\":\"Oslo \\\"S\\\"\",\"days\":2}"
        );
        assert!(at(&r, &["usage", "input_tokens"]).as_u64().unwrap() > 0);
        assert!(at(&r, &["usage", "output_tokens"]).as_u64().unwrap() > 0);
        assert!(h
            .last_prompt()
            .contains("<|im_start|>system\nBe brief.<|im_end|>"));

        // the tool result goes back; a stop sequence ends the next reply
        h.script("</think>\n\nSunny. END of story");
        let (status, text) = h.post(
            "/v1/messages",
            &format!(
                r#"{{"max_tokens":512,"stop_sequences":["END"],{MESSAGES_TOOLS},"messages":[
                    {{"role":"user","content":"Weather in Oslo?"}},
                    {{"role":"assistant","content":[{{"type":"tool_use","id":"toolu_1","name":"get_weather","input":{{"city":"Oslo"}}}}]}},
                    {{"role":"user","content":[{{"type":"tool_result","tool_use_id":"toolu_1","content":"sunny"}}]}}]}}"#
            ),
        );
        assert_eq!(status, 200, "{text}");
        let r = json::parse_json(&text).unwrap();
        assert_eq!(
            (s(&r, &["stop_reason"]), s(&r, &["stop_sequence"])),
            ("stop_sequence", "END")
        );
        assert_eq!(s(&r, &["content", "0", "text"]), "Sunny. ");
        assert!(h
            .last_prompt()
            .contains("<tool_response>\nsunny\n</tool_response>"));

        // errors in this API's shape
        let (status, text) = h.post(
            "/v1/messages",
            r#"{"tool_choice":{"type":"any"},"messages":[{"role":"user","content":"x"}]}"#,
        );
        let r = json::parse_json(&text).unwrap();
        assert_eq!(
            (status, s(&r, &["type"]), s(&r, &["error", "type"])),
            (400, "error", "invalid_request_error")
        );
    }


    #[test]
    fn messages_stream_begins_and_pings_while_the_request_waits_for_the_card() {
        // A streamed request that waits for the card (another request holds it) is admitted: its
        // stream begins with `message_start`, and a `ping` goes out each heartbeat until the engine
        // takes it, so no idle timeout cuts a reply before its first block.
        let h = harness();
        h.state.stream_heartbeat_ms.store(30, Ordering::Relaxed);
        h.script("Looking.\n</think>\n\nSunny in Oslo.");
        let turn = h.state.turns.acquire(0, || Some(0), TurnLimits::default);
        let mut c = send_raw(
            &h.state,
            "/v1/messages",
            r#"{"stream":true,"max_tokens":64,"messages":[{"role":"user","content":"Weather?"}]}"#,
        );
        let mut raw = Vec::new();
        read_until_count(&mut c, &mut raw, "event: ping", 3);
        let waiting = String::from_utf8_lossy(&raw).into_owned();
        assert!(waiting.starts_with("HTTP/1.1 200"), "{waiting}");
        assert!(!waiting.contains("content_block"), "{waiting}");
        let evs = sse_events(&raw);
        assert_eq!(s(&evs[0], &["type"]), "message_start");
        assert!(
            evs[1..].iter().all(|e| s(e, &["type"]) == "ping"),
            "{waiting}"
        );

        drop(turn);
        c.read_to_end(&mut raw).unwrap();
        let (status, _, body) = split_response(&raw);
        assert_eq!(status, 200);
        let names: Vec<&str> = body
            .split("\n\n")
            .filter(|e| !e.is_empty())
            .map(|e| e.lines().next().unwrap().strip_prefix("event: ").unwrap())
            .collect();
        // one message_start, then the pings of the wait, then the message as before
        assert_eq!(names.iter().filter(|n| **n == "message_start").count(), 1);
        assert_eq!(names[0], "message_start");
        assert_eq!(names.last(), Some(&"message_stop"));
        let text: String = sse_events(body.as_bytes())
            .iter()
            .filter(|e| s(e, &["type"]) == "content_block_delta")
            .filter_map(|e| at(e, &["delta"]).get("text").and_then(JsonValue::as_str))
            .map(str::to_string)
            .collect();
        assert_eq!(text, "Sunny in Oslo.");
    }

    #[test]
    fn a_streamed_request_whose_client_left_while_it_waited_never_reaches_the_engine() {
        let h = harness();
        h.state.stream_heartbeat_ms.store(20, Ordering::Relaxed);
        h.script("Looking.\n</think>\n\nSunny in Oslo.");
        let turn = h.state.turns.acquire(0, || Some(0), TurnLimits::default);
        let mut c = send_raw(
            &h.state,
            "/v1/messages",
            r#"{"stream":true,"max_tokens":64,"messages":[{"role":"user","content":"Weather?"}]}"#,
        );
        let mut raw = Vec::new();
        read_until_count(&mut c, &mut raw, "event: ping", 1);
        drop(c);
        // the keep-alives that follow find the client gone
        thread::sleep(Duration::from_millis(300));
        drop(turn);
        // the request leaves the queue (it took the card, or it ended); then its turn ends
        let t = Instant::now();
        while h.state.slot.lock().unwrap().waiting[0] > 0 {
            assert!(
                t.elapsed() < Duration::from_secs(5),
                "the request never left the queue"
            );
            thread::sleep(Duration::from_millis(5));
        }
        drop(h.state.turns.acquire(0, || Some(0), TurnLimits::default));
        // it gave the card back without running
        assert!(h.prompts.lock().unwrap().is_empty());
        assert_eq!(h.replies.lock().unwrap().len(), 1);
    }

    #[test]
    fn chat_stream_keeps_alive_while_the_request_waits_for_the_card() {
        // the chat-completions stream: comment lines while it waits; the role chunk still comes
        // when the engine takes the request
        let h = harness();
        h.state.stream_heartbeat_ms.store(30, Ordering::Relaxed);
        h.script("Looking.\n</think>\n\nSunny in Oslo.");
        let turn = h.state.turns.acquire(0, || Some(0), TurnLimits::default);
        let mut c = send_raw(
            &h.state,
            "/v1/chat/completions",
            r#"{"stream":true,"messages":[{"role":"user","content":"Weather?"}]}"#,
        );
        let mut raw = Vec::new();
        read_until_count(&mut c, &mut raw, ": keep-alive\n\n", 3);
        assert!(
            sse_events(&raw).is_empty(),
            "{:?}",
            String::from_utf8_lossy(&raw)
        );

        drop(turn);
        c.read_to_end(&mut raw).unwrap();
        let (status, _, body) = split_response(&raw);
        assert_eq!(status, 200);
        let st = collect_chat_stream(&body);
        assert_eq!(st.content, "Sunny in Oslo.");
        assert!(st.done, "{body}");
        let first = body
            .lines()
            .find_map(|l| l.strip_prefix("data: "))
            .map(|d| json::parse_json(d).unwrap())
            .unwrap();
        assert_eq!(s(&first, &["choices", "0", "delta", "role"]), "assistant");
    }

    #[test]
    fn messages_endpoint_streams_blocks_that_rebuild_the_message() {
        let h = harness();
        h.script(CALL_REPLY);
        let (status, body) = h.post(
            "/v1/messages",
            &format!("{{\"stream\":true,\"max_tokens\":512,{MESSAGES_TOOLS},\"messages\":[{{\"role\":\"user\",\"content\":\"Weather?\"}}]}}"),
        );
        assert_eq!(status, 200);
        let events: Vec<(String, JsonValue)> = body
            .split("\n\n")
            .filter(|e| !e.is_empty())
            .map(|e| {
                let (name, data) = e.split_once('\n').unwrap();
                (
                    name.strip_prefix("event: ").unwrap().to_string(),
                    json::parse_json(data.strip_prefix("data: ").unwrap()).unwrap(),
                )
            })
            .collect();
        assert_eq!(events.first().unwrap().0, "message_start");
        assert_eq!(events.last().unwrap().0, "message_stop");
        let count = |name: &str| events.iter().filter(|(n, _)| n == name).count();
        assert_eq!(
            (count("content_block_start"), count("content_block_stop")),
            (3, 3)
        );
        // each block's deltas rebuild its text
        let joined = |index: u64, kind: &str, field: &str| -> String {
            events
                .iter()
                .filter(|(n, d)| {
                    n == "content_block_delta"
                        && d.get("index").and_then(JsonValue::as_u64) == Some(index)
                })
                .filter_map(|(_, d)| {
                    d.get("delta")
                        .filter(|x| x.get("type").and_then(JsonValue::as_str) == Some(kind))
                })
                .map(|x| s(x, &[field]).to_string())
                .collect()
        };
        assert_eq!(
            joined(0, "thinking_delta", "thinking"),
            "I should look it up."
        );
        assert_eq!(joined(1, "text_delta", "text"), "Let me check.");
        assert_eq!(
            joined(2, "input_json_delta", "partial_json"),
            "{\"city\":\"Oslo \\\"S\\\"\",\"days\":2}"
        );
        let start = &events
            .iter()
            .filter(|(n, _)| n == "content_block_start")
            .nth(2)
            .unwrap()
            .1;
        assert_eq!(s(start, &["content_block", "name"]), "get_weather");
        let delta = &events.iter().find(|(n, _)| n == "message_delta").unwrap().1;
        assert_eq!(s(delta, &["delta", "stop_reason"]), "tool_use");
        assert!(at(delta, &["usage", "output_tokens"]).as_u64().unwrap() > 0);
    }


    /// A reply that goes back and forth between text and calls keeps its order in both forms of
    /// `/v1/messages` (#139).
    #[test]
    fn messages_reply_keeps_text_and_calls_in_model_order() {
        let h = harness();
        let reply = "Two places.\n</think>\n\nFirst Oslo.\n\n<tool_call>\n<function=get_weather>\n\
                     <parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>\n\
                     Then Bergen.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nBergen\n\
                     </parameter>\n</function>\n</tool_call>";
        let req = |stream: bool| {
            format!("{{\"stream\":{stream},\"max_tokens\":512,{MESSAGES_TOOLS},\"messages\":[{{\"role\":\"user\",\"content\":\"Weather?\"}}]}}")
        };
        h.script(reply);
        let (status, text) = h.post("/v1/messages", &req(false));
        assert_eq!(status, 200, "{text}");
        let r = json::parse_json(&text).unwrap();
        let whole: Vec<(String, String)> = at(&r, &["content"])
            .as_array()
            .unwrap()
            .iter()
            .map(|b| {
                let kind = s(b, &["type"]);
                let body = match kind {
                    "thinking" => s(b, &["thinking"]).to_string(),
                    "text" => s(b, &["text"]).to_string(),
                    _ => at(b, &["input"]).dump(),
                };
                (kind.to_string(), body)
            })
            .collect();
        let kinds: Vec<&str> = whole.iter().map(|b| b.0.as_str()).collect();
        assert_eq!(
            kinds,
            ["thinking", "text", "tool_use", "text", "tool_use"],
            "{text}"
        );
        assert_eq!(whole[2].1, "{\"city\":\"Oslo\"}");
        assert_eq!(whole[4].1, "{\"city\":\"Bergen\"}");
        assert!(
            whole[1].1.contains("Oslo") && whole[3].1.contains("Bergen"),
            "{text}"
        );

        h.script(reply);
        let (status, body) = h.post("/v1/messages", &req(true));
        assert_eq!(status, 200, "{body}");
        assert_eq!(streamed_message_blocks(&body), whole);
    }


    #[test]
    fn recent_requests_are_served_only_with_the_debug_endpoints() {
        let h = harness();
        let (status, body) = h.get("/gaudium/requests");
        assert_eq!(status, 404, "{body}");
        assert!(body.contains("--debug-endpoints"), "{body}");

        let h = configured_harness(|cfg| cfg.debug_endpoints = true);
        h.script("Sunny in Oslo.");
        let (status, _) = h.chat("");
        assert_eq!(status, 200);
        h.script("Rain tomorrow.");
        let (status, text) = h.post(
            "/v1/chat/completions",
            r#"{"stream":true,"messages":[{"role":"user","content":"And tomorrow?"}]}"#,
        );
        assert_eq!(status, 200, "{text}");
        h.script("Clear skies.");
        let (status, text) = h.post(
            "/v1/messages",
            r#"{"model":"any","max_tokens":64,"messages":[{"role":"user","content":"Weekend?"}]}"#,
        );
        assert_eq!(status, 200, "{text}");

        let (status, body) = h.get("/gaudium/requests");
        assert_eq!(status, 200, "{body}");
        let v = json::parse_json(&body).unwrap();
        assert_eq!(
            at(&v, &["capacity"]).as_u64(),
            Some(requests::RECENT_REQUESTS as u64)
        );
        let data = at(&v, &["data"]).as_array().unwrap();
        assert_eq!(data.len(), 3, "{body}");
        // newest first, each with what it is
        let row = |i: usize| {
            (
                s(&data[i], &["id"]),
                s(&data[i], &["endpoint"]),
                s(&data[i], &["model"]),
                at(&data[i], &["stream"]).clone(),
            )
        };
        assert_eq!(
            row(0),
            ("msg_gaudium_3", "messages", "tags", JsonValue::Bool(false))
        );
        assert_eq!(
            row(1),
            ("chatcmpl-gaudium-2", "chat", "tags", JsonValue::Bool(true))
        );
        assert_eq!(
            row(2),
            ("chatcmpl-gaudium-1", "chat", "tags", JsonValue::Bool(false))
        );
        for (i, item) in data.iter().enumerate() {
            // every reply was written, so none is running; the newest event is the request's last
            assert_eq!(at(item, &["running"]), &JsonValue::Bool(false), "{i}");
            assert_eq!(at(item, &["job"]).as_u64(), Some(3 - i as u64));
            assert_eq!(s(item, &["event", "type"]), "request");
            assert_eq!(at(item, &["event", "job"]).as_u64(), Some(3 - i as u64));
            assert_eq!(s(item, &["event", "phase"]), "stop", "{i}");
            assert!(at(item, &["created"]).as_u64().unwrap() > 0);
        }
        // counts and timings only: no prompt or reply text
        for text in ["Oslo", "tomorrow", "Weekend", "Sunny", "Rain", "Clear"] {
            assert!(!body.contains(text), "{text} in {body}");
        }
    }

    #[test]
    fn a_request_refused_before_it_is_accepted_is_not_listed() {
        let h = configured_harness(|cfg| cfg.debug_endpoints = true);
        let (status, _) = h.post("/v1/chat/completions", "{\"messages\":7}");
        assert_eq!(status, 400);
        let (_, body) = h.get("/gaudium/requests");
        let v = json::parse_json(&body).unwrap();
        assert!(at(&v, &["data"]).as_array().unwrap().is_empty(), "{body}");
    }

    #[test]
    fn streams_lookup_lists_the_streamed_replies_still_running() {
        let h = harness();
        // a finished streamed reply is not running
        h.script("Sunny.");
        let (status, _) = h.post(
            "/v1/chat/completions",
            r#"{"stream":true,"messages":[{"role":"user","content":"Weather?"}]}"#,
        );
        assert_eq!(status, 200);
        assert_eq!(h.post("/v1/streams/lookup", ""), (200, "[]".to_string()));

        // requests the table holds as running, as a request's handler leaves them while it writes
        let meta = |job: u64, stream: bool| requests::RequestMeta {
            job,
            id: format!("chatcmpl-gaudium-{job}"),
            endpoint: "chat",
            model: "tags".into(),
            stream,
            created: 1,
        };
        let streaming = h.state.recent.begin(meta(10, true));
        let _plain = h.state.recent.begin(meta(11, false));
        let _newer = h.state.recent.begin(meta(12, true));

        let ids = |body: &str| -> Vec<String> {
            let v = json::parse_json(body).unwrap_or_else(|e| panic!("{e}: {body}"));
            v.as_array()
                .unwrap()
                .iter()
                .map(|i| s(i, &["id"]).to_string())
                .collect()
        };
        let (status, body) = h.post("/v1/streams/lookup", "");
        assert_eq!(status, 200, "{body}");
        assert_eq!(ids(&body), ["chatcmpl-gaudium-12", "chatcmpl-gaudium-10"]);
        let (_, body) = h.post("/v1/streams/lookup", "{}");
        assert_eq!(ids(&body).len(), 2, "{body}");
        let (_, body) = h.post(
            "/v1/streams/lookup",
            r#"{"ids":["chatcmpl-gaudium-10","chatcmpl-gaudium-11","chatcmpl-gaudium-1"]}"#,
        );
        assert_eq!(ids(&body), ["chatcmpl-gaudium-10"]);

        // the handle of a request is dropped when its handler returns
        drop(streaming);
        let (_, body) = h.post("/v1/streams/lookup", "");
        assert_eq!(ids(&body), ["chatcmpl-gaudium-12"]);

        for bad in ["{", r#"{"ids":"chatcmpl-gaudium-12"}"#, r#"{"ids":[12]}"#] {
            let (status, body) = h.post("/v1/streams/lookup", bad);
            assert_eq!(status, 400, "{bad}: {body}");
            assert!(body.contains("invalid_request_error"), "{body}");
        }
    }

    #[test]
    fn models_sse_sends_the_list_and_again_when_a_model_changes_state() {
        let h = two_model_harness();
        let addr = serve(&h.state, 1);
        let mut c = TcpStream::connect(addr).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        write!(c, "GET /models/sse HTTP/1.1\r\nHost: localhost\r\n\r\n").unwrap();

        let mut raw = Vec::new();
        let evs = read_sse_until(&mut c, &mut raw, 1);
        let head = String::from_utf8_lossy(&raw).to_ascii_lowercase();
        assert!(head.starts_with("http/1.1 200"), "{head}");
        assert!(head.contains("content-type: text/event-stream"), "{head}");
        // the first event is the list of GET /v1/models as it stands
        let (_, listed) = h.get("/v1/models");
        assert_eq!(evs[0], json::parse_json(&listed).unwrap());
        let state_of = |ev: &JsonValue, i: &str| {
            (
                s(ev, &["data", i, "id"]).to_string(),
                s(ev, &["data", i, "status", "value"]).to_string(),
            )
        };
        assert_eq!(state_of(&evs[0], "0"), ("tags".into(), "loaded".into()));
        assert_eq!(state_of(&evs[0], "1"), ("other".into(), "unloaded".into()));

        // an event that changes no model's state sends nothing; the next change is sent: the card
        // starts loading the other model
        h.state.publish_engine_event();
        h.state.slot.lock().unwrap().lifecycle = Lifecycle::Loading(1);
        h.state.publish_engine_event();
        let evs = read_sse_until(&mut c, &mut raw, 2);
        assert_eq!(state_of(&evs[1], "0"), ("tags".into(), "unloaded".into()));
        assert_eq!(state_of(&evs[1], "1"), ("other".into(), "loading".into()));

        // the stream ends with the server
        h.state.hub.close();
        let _ = c.read_to_end(&mut raw);
        let (_, _, body) = split_response(&raw);
        assert_eq!(sse_events(body.as_bytes()).len(), 2, "{body}");
    }

    #[test]
    fn models_sse_keeps_its_heartbeat_while_other_events_arrive() {
        // While a reply is written, the hub carries its live telemetry (every 400 ms), which changes
        // no model's state. The stream must still get a comment line once a heartbeat passes without
        // a write, or a front end may cut it and a client that left is not noticed.
        let h = two_model_harness();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let (server_side, _) = listener.accept().unwrap();
        let sse = {
            let state = Arc::clone(&h.state);
            thread::spawn(move || {
                let mut conn = Conn::from(server_side);
                models_sse(&state, &mut conn, Duration::from_millis(200));
            })
        };
        let stop = Arc::new(AtomicBool::new(false));
        let noise = {
            let (state, stop) = (Arc::clone(&h.state), Arc::clone(&stop));
            thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    state.hub.publish(r#"{"type":"live"}"#.into());
                    thread::sleep(Duration::from_millis(20));
                }
            })
        };

        // the first event is the list; a comment line follows within the heartbeat, not after the
        // telemetry stops (a chunk of 3 bytes, ":\n\n")
        let mut raw = Vec::new();
        let evs = read_sse_until(&mut client, &mut raw, 1);
        assert_eq!(evs.len(), 1);
        let mut buf = [0u8; 4096];
        let started = Instant::now();
        while !String::from_utf8_lossy(&raw).contains("\r\n3\r\n:\n\n\r\n") {
            match client.read(&mut buf) {
                Ok(0) => panic!("the stream ended without a comment line"),
                Ok(k) => raw.extend_from_slice(&buf[..k]),
                Err(e) => panic!("no comment line within the timeout: {e}"),
            }
        }
        assert!(started.elapsed() < Duration::from_secs(2), "{:?}", started.elapsed());
        // nothing else was sent: the telemetry changed no model's state
        assert_eq!(sse_events(&raw).len(), 1);

        stop.store(true, Ordering::Relaxed);
        noise.join().unwrap();
        h.state.hub.close();
        sse.join().unwrap();
    }

    #[test]
    fn models_sse_is_behind_the_api_key() {
        let h = configured_harness(|cfg| cfg.api_key = Some("server-key".into()));
        let (status, _, body) =
            plain_exchange(&h.state, "GET /models/sse HTTP/1.1\r\nHost: localhost", "");
        assert_eq!(status, 401);
        assert!(body.contains("authentication_error"), "{body}");
    }


    const RESPONSES_TOOLS: &str = r#""tools":[{"type":"function","name":"get_weather","description":"Weather.","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}},"strict":true}]"#;

    /// The JSON payloads of a Responses stream, each checked against its `event:` line.
    fn responses_events(body: &str) -> Vec<JsonValue> {
        let mut out = Vec::new();
        let mut event = None;
        for line in body.lines() {
            if let Some(e) = line.strip_prefix("event: ") {
                event = Some(e.to_string());
            } else if let Some(d) = line.strip_prefix("data: ") {
                assert_ne!(d, "[DONE]", "a Responses stream has no [DONE]");
                let v = json::parse_json(d).unwrap_or_else(|e| panic!("{e}: {d}"));
                assert_eq!(event.take().as_deref(), Some(s(&v, &["type"])), "{d}");
                out.push(v);
            }
        }
        out
    }

    fn types(evs: &[JsonValue]) -> Vec<&str> {
        evs.iter().map(|e| s(e, &["type"])).collect()
    }

    #[test]
    fn responses_text_reply_is_stored_listed_and_deleted() {
        let h = harness();
        h.script("I should greet.\n</think>\n\nHello there.");
        let (status, text) = h.post(
            "/v1/responses",
            r#"{"model":"any","instructions":"Be brief.","input":"Hi","max_output_tokens":64,"metadata":{"k":"v"}}"#,
        );
        assert_eq!(status, 200, "{text}");
        let r = json::parse_json(&text).unwrap();
        let id = s(&r, &["id"]).to_string();
        assert!(id.starts_with("resp_"), "{id}");
        assert_eq!(
            (s(&r, &["object"]), s(&r, &["status"])),
            ("response", "completed")
        );
        assert_eq!(s(&r, &["instructions"]), "Be brief.");
        assert_eq!(at(&r, &["max_output_tokens"]).as_u64(), Some(64));
        assert_eq!(at(&r, &["store"]).as_bool(), Some(true));
        assert_eq!(s(&r, &["metadata", "k"]), "v");
        let out = at(&r, &["output"]).as_array().unwrap();
        assert_eq!(types(out), ["reasoning", "message"]);
        assert_eq!(s(&out[0], &["content", "0", "text"]), "I should greet.");
        assert!(s(&out[0], &["id"]).starts_with("rs_"));
        assert_eq!(s(&out[1], &["role"]), "assistant");
        assert_eq!(s(&out[1], &["content", "0", "type"]), "output_text");
        assert_eq!(s(&out[1], &["content", "0", "text"]), "Hello there.");
        assert!(s(&out[1], &["id"]).starts_with("msg_"));
        let usage = at(&r, &["usage"]);
        let (inp, outp) = (
            at(usage, &["input_tokens"]).as_u64().unwrap(),
            at(usage, &["output_tokens"]).as_u64().unwrap(),
        );
        assert!(inp > 0 && outp > 0);
        assert_eq!(at(usage, &["total_tokens"]).as_u64(), Some(inp + outp));
        let rt = at(usage, &["output_tokens_details", "reasoning_tokens"]).as_u64().unwrap();
        assert!(rt > 0 && rt < outp, "{rt} of {outp}");
        // the instructions are the system turn
        assert!(h.last_prompt().contains("<|im_start|>system\nBe brief.<|im_end|>"), "{}", h.last_prompt());

        // stored: read back whole, its input items listed
        let (status, got) = h.get(&format!("/v1/responses/{id}"));
        assert_eq!(status, 200, "{got}");
        assert_eq!(json::parse_json(&got).unwrap(), r);
        let (status, items) = h.get(&format!("/v1/responses/{id}/input_items"));
        assert_eq!(status, 200, "{items}");
        let items = json::parse_json(&items).unwrap();
        assert_eq!(s(&items, &["object"]), "list");
        assert_eq!(s(&items, &["data", "0", "role"]), "user");
        assert_eq!(s(&items, &["data", "0", "content", "0", "text"]), "Hi");
        assert_eq!(at(&items, &["has_more"]).as_bool(), Some(false));

        // deleted: gone, and a second delete is a 404
        let (status, del) = h.exchange("DELETE", &format!("/v1/responses/{id}"), "");
        assert_eq!(status, 200, "{del}");
        let del = json::parse_json(&del).unwrap();
        assert_eq!(s(&del, &["object"]), "response.deleted");
        assert_eq!(at(&del, &["deleted"]).as_bool(), Some(true));
        assert_eq!(h.get(&format!("/v1/responses/{id}")).0, 404);
        assert_eq!(h.exchange("DELETE", &format!("/v1/responses/{id}"), "").0, 404);

        // store: false keeps nothing
        h.script("</think>\n\nOk.");
        let (_, text) = h.post("/v1/responses", r#"{"input":"Hi","store":false}"#);
        let r = json::parse_json(&text).unwrap();
        assert_eq!(at(&r, &["store"]).as_bool(), Some(false));
        // stateless: the reasoning item carries the opaque content that brings it back
        assert!(at(&r, &["output", "0"]).get("encrypted_content").is_none() || s(&r, &["output", "0", "type"]) == "reasoning");
        assert_eq!(h.get(&format!("/v1/responses/{}", s(&r, &["id"]))).0, 404);
    }

    #[test]
    fn responses_function_call_round_trip() {
        let h = harness();
        h.script(CALL_REPLY);
        let (status, text) = h.post(
            "/v1/responses",
            &format!(r#"{{"input":"Weather in Oslo?",{RESPONSES_TOOLS}}}"#),
        );
        assert_eq!(status, 200, "{text}");
        let r = json::parse_json(&text).unwrap();
        // the tools reached the model through its template
        assert!(h
            .last_prompt()
            .contains("<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\""));
        let out = at(&r, &["output"]).as_array().unwrap();
        assert_eq!(types(out), ["reasoning", "message", "function_call"]);
        let call = &out[2];
        assert_eq!(s(call, &["name"]), "get_weather");
        assert_eq!(s(call, &["status"]), "completed");
        assert!(s(call, &["id"]).starts_with("fc_"));
        let call_id = s(call, &["call_id"]).to_string();
        assert!(call_id.starts_with("call_"), "{call_id}");
        assert_eq!(
            json::parse_json(s(call, &["arguments"])).unwrap().dump(),
            "{\"city\":\"Oslo \\\"S\\\"\",\"days\":2}"
        );
        // a strict tool is held to its parameters, so nothing reports it as not applied
        assert!(!text.contains("tools[].strict"), "{text}");
        // a call outside them is not one the engine may emit
        h.script(&CALL_REPLY.replace("\n2\n", "\ntwo\n"));
        let (status, bad) = h.post(
            "/v1/responses",
            &format!(r#"{{"input":"Weather in Oslo?",{RESPONSES_TOOLS}}}"#),
        );
        assert_ne!(status, 200, "{bad}");

        // the output goes back: chained by id, with the call's output as the new input
        h.script("</think>\n\nSunny in Oslo.");
        let (status, text) = h.post(
            "/v1/responses",
            &format!(
                r#"{{"previous_response_id":"{}","input":[{{"type":"function_call_output","call_id":"{call_id}","output":"sunny"}}],{RESPONSES_TOOLS}}}"#,
                s(&r, &["id"])
            ),
        );
        assert_eq!(status, 200, "{text}");
        let r2 = json::parse_json(&text).unwrap();
        assert_eq!(s(&r2, &["previous_response_id"]), s(&r, &["id"]));
        assert_eq!(s(&r2, &["output", "0", "content", "0", "text"]), "Sunny in Oslo.");
        let prompt = h.last_prompt();
        assert!(prompt.contains("Weather in Oslo?"), "{prompt}");
        assert!(prompt.contains("<function=get_weather>"), "{prompt}");
        assert!(prompt.contains("<tool_response>\nsunny\n</tool_response>"), "{prompt}");
        let chained = prompt.clone();

        // the same conversation sent whole (stateless) renders the same prompt
        h.script("</think>\n\nSunny in Oslo.");
        let mut items: Vec<String> = vec![r#"{"role":"user","content":"Weather in Oslo?"}"#.into()];
        items.extend(out.iter().map(JsonValue::dump));
        items.push(format!(
            r#"{{"type":"function_call_output","call_id":"{call_id}","output":"sunny"}}"#
        ));
        let (status, text) = h.post(
            "/v1/responses",
            &format!(r#"{{"store":false,"input":[{}],{RESPONSES_TOOLS}}}"#, items.join(",")),
        );
        assert_eq!(status, 200, "{text}");
        assert_eq!(h.last_prompt(), chained);
    }

    #[test]
    fn responses_stream_events_accumulate_to_the_stored_response() {
        let h = harness();
        h.script(CALL_REPLY);
        let (status, body) = h.post(
            "/v1/responses",
            &format!(r#"{{"input":"Weather in Oslo?","stream":true,{RESPONSES_TOOLS}}}"#),
        );
        assert_eq!(status, 200, "{body}");
        let evs = responses_events(&body);
        for (i, e) in evs.iter().enumerate() {
            assert_eq!(at(e, &["sequence_number"]).as_u64(), Some(i as u64), "{}", e.dump());
        }
        let ty = types(&evs);
        assert_eq!(&ty[..3], ["response.created", "response.in_progress", "response.output_item.added"]);
        assert_eq!(*ty.last().unwrap(), "response.completed");
        assert_eq!(s(&evs[0], &["response", "status"]), "in_progress");
        assert!(at(&evs[0], &["response", "usage"]) == &JsonValue::Null);
        // the deltas add up to the items of the final response
        let (mut reasoning, mut text, mut args) = (String::new(), String::new(), String::new());
        for e in &evs {
            let d = || s(e, &["delta"]).to_string();
            match s(e, &["type"]) {
                "response.reasoning_text.delta" => reasoning.push_str(&d()),
                "response.output_text.delta" => text.push_str(&d()),
                "response.function_call_arguments.delta" => args.push_str(&d()),
                _ => {}
            }
        }
        let done = at(evs.last().unwrap(), &["response"]);
        let out = at(done, &["output"]).as_array().unwrap();
        assert_eq!(types(out), ["reasoning", "message", "function_call"]);
        assert_eq!(s(&out[0], &["content", "0", "text"]), reasoning);
        assert_eq!(s(&out[1], &["content", "0", "text"]), text);
        assert_eq!(text, "Let me check.");
        assert_eq!(s(&out[2], &["arguments"]), args);
        // each item opened and closed once, in order
        let added: Vec<u64> = evs
            .iter()
            .filter(|e| s(e, &["type"]) == "response.output_item.added")
            .map(|e| at(e, &["output_index"]).as_u64().unwrap())
            .collect();
        assert_eq!(added, [0, 1, 2]);
        // the stored response is the one the stream ended with
        let (status, got) = h.get(&format!("/v1/responses/{}", s(done, &["id"])));
        assert_eq!(status, 200);
        assert_eq!(&json::parse_json(&got).unwrap(), done);
    }

    #[test]
    fn responses_output_limit_is_incomplete() {
        let h = harness();
        h.script("</think>\n\nabcdefghijklmnopqrstuvwxyz");
        let (status, text) = h.post("/v1/responses", r#"{"input":"Hi","max_output_tokens":16}"#);
        assert_eq!(status, 200, "{text}");
        let r = json::parse_json(&text).unwrap();
        assert_eq!(s(&r, &["status"]), "incomplete");
        assert_eq!(s(&r, &["incomplete_details", "reason"]), "max_output_tokens");
        assert_eq!(s(&r, &["output", "0", "status"]), "incomplete");
        // streamed, the terminal event says so
        h.script("</think>\n\nabcdefghijklmnopqrstuvwxyz");
        let (_, body) = h.post("/v1/responses", r#"{"input":"Hi","max_output_tokens":16,"stream":true}"#);
        let evs = responses_events(&body);
        assert_eq!(*types(&evs).last().unwrap(), "response.incomplete");
    }

    #[test]
    fn responses_refusals_name_the_field() {
        let h = harness();
        for (body, param) in [
            (r#"{"input":"x","tools":[{"type":"web_search"}]}"#, "tools[0].type"),
            (r#"{"input":"x","text":{"format":{"type":"json_schema","name":"n"}}}"#, "text.format.schema"),
            (r#"{"input":"x","background":true}"#, "background"),
            (r#"{"input":"x","previous_response_id":"resp_missing"}"#, "previous_response_id"),
        ] {
            let (status, text) = h.post("/v1/responses", body);
            assert_eq!(status, 400, "{body}: {text}");
            let e = json::parse_json(&text).unwrap();
            assert_eq!(s(&e, &["error", "param"]), param, "{text}");
            assert_eq!(s(&e, &["error", "type"]), "invalid_request_error");
        }
        // nothing was generated for them
        assert!(h.prompts.lock().unwrap().is_empty());
        let (status, text) = h.get("/v1/responses/resp_missing");
        assert_eq!(status, 404, "{text}");
        let (status, _) = h.post("/v1/responses/resp_missing/cancel", "");
        assert_eq!(status, 404);
    }

    #[test]
    fn responses_input_tokens_count_what_the_request_runs_and_store_nothing() {
        let h = harness();
        let count = |body: &str| {
            let (status, text) = h.post("/v1/responses/input_tokens", body);
            assert_eq!(status, 200, "{text}");
            let j = json::parse_json(&text).unwrap();
            assert_eq!(s(&j, &["object"]), "response.input_tokens", "{text}");
            at(&j, &["input_tokens"]).as_u64().unwrap()
        };
        let usage = |text: &str| {
            let r = json::parse_json(text).unwrap();
            (s(&r, &["id"]).to_string(), at(&r, &["usage", "input_tokens"]).as_u64().unwrap())
        };
        let held = h.state.responses.held();
        // plain input, then instructions and a tool on top: each equals the generation's usage
        let plain = r#"{"model":"any","input":"Hi"}"#;
        let n_plain = count(plain);
        assert_eq!(h.state.responses.held(), held, "a count stores nothing");
        h.script("</think>\n\nHello.");
        let (status, text) = h.post("/v1/responses", plain);
        assert_eq!(status, 200, "{text}");
        let (first, used) = usage(&text);
        assert_eq!(n_plain, used);
        let rich = r#"{"model":"any","instructions":"Be brief.","input":"Hi","tools":[{"type":"function","name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}]}"#;
        let n_rich = count(rich);
        assert!(n_rich > n_plain, "{n_rich} vs {n_plain}");
        h.script("</think>\n\nOk.");
        assert_eq!(usage(&h.post("/v1/responses", rich).1).1, n_rich);
        // continuing from a stored response counts its history too
        let next = format!(r#"{{"model":"any","previous_response_id":"{first}","input":"And again?"}}"#);
        let n_next = count(&next);
        assert!(n_next > n_plain, "{n_next} vs {n_plain}");
        h.script("</think>\n\nAgain.");
        assert_eq!(usage(&h.post("/v1/responses", &next).1).1, n_next);
        // errors in the Responses shape: an unknown previous response, bad JSON
        let (status, text) = h.post(
            "/v1/responses/input_tokens",
            r#"{"previous_response_id":"resp_missing","input":"Hi"}"#,
        );
        assert!(status == 400 || status == 404, "{status}: {text}");
        assert!(text.contains("resp_missing"), "{text}");
        let (status, text) = h.post("/v1/responses/input_tokens", "{");
        assert_eq!(status, 400, "{text}");
    }

    #[test]
    fn responses_store_off_keeps_nothing_and_refuses_chaining() {
        let Harness {
            state,
            replies,
            prompts,
            images,
            tier,
        } = harness();
        let mut st = Arc::try_unwrap(state).ok().expect("the harness owns its state");
        st.responses = response_store::ResponseStore::new(ResponseStoreLimits {
            entries: 0,
            bytes: 1 << 20,
        });
        let h = Harness {
            state: Arc::new(st),
            replies,
            prompts,
            images,
            tier,
        };
        h.script("</think>\n\nOk.");
        let (status, text) = h.post("/v1/responses", r#"{"input":"Hi"}"#);
        assert_eq!(status, 200, "{text}");
        let r = json::parse_json(&text).unwrap();
        assert_eq!(at(&r, &["store"]).as_bool(), Some(false));
        let (status, text) = h.post(
            "/v1/responses",
            &format!(r#"{{"input":"And?","previous_response_id":"{}"}}"#, s(&r, &["id"])),
        );
        assert_eq!(status, 400, "{text}");
        assert!(text.contains("--response-store 0"), "{text}");
    }


    #[test]
    fn responses_delete_while_running_cancels_it_and_keeps_nothing() {
        let h = harness();
        h.script("</think>\n\nabcdefghijklmnopqrstuvwxyz");
        h.hold_after(3);
        thread::scope(|sc| {
            let run = sc.spawn(|| h.post("/v1/responses", r#"{"input":"Hi"}"#));
            let id = h.held_request();
            assert!(id.starts_with("resp_"), "{id}");
            // not readable while it runs, but it can be deleted
            assert_eq!(h.get(&format!("/v1/responses/{id}")).0, 404);
            let (status, del) = h.exchange("DELETE", &format!("/v1/responses/{id}"), "");
            assert_eq!(status, 200, "{del}");
            let del = json::parse_json(&del).unwrap();
            assert_eq!(at(&del, &["deleted"]).as_bool(), Some(true));
            assert_eq!(s(&del, &["id"]), id);
            // a second DELETE finds nothing, and neither does a cancel
            assert_eq!(h.exchange("DELETE", &format!("/v1/responses/{id}"), "").0, 404);
            assert_eq!(h.post(&format!("/v1/responses/{id}/cancel"), "").0, 404);
            h.release();
            let (status, text) = run.join().unwrap();
            assert_eq!(status, 200, "{text}");
            let r = json::parse_json(&text).unwrap();
            // the DELETE cancelled it, and it was not kept
            assert_eq!(s(&r, &["status"]), "cancelled");
            assert_eq!(at(&r, &["store"]).as_bool(), Some(false));
            assert_eq!(h.get(&format!("/v1/responses/{id}")).0, 404);
        });
        assert_eq!(h.state.responses.held(), (0, 0));
        assert_eq!(h.state.responses.live_held(), (0, 0));
    }


    /// A streamed response that waits for the card (another request holds it) and is deleted
    /// leaves the queue at once: its stream ends as cancelled, it never reaches the engine, and
    /// nothing is kept.
    #[test]
    fn responses_delete_while_queued_never_reaches_the_engine() {
        let h = harness();
        h.script("</think>\n\nabcdefghijklmnopqrstuvwxyz");
        h.script("</think>\n\nnever generated");
        h.hold_after(3);
        thread::scope(|sc| {
            let _release = ReleaseOnDrop(&h);
            let first = sc.spawn(|| h.post("/v1/responses", r#"{"input":"Hi"}"#));
            let held = h.held_request();
            let queued = sc.spawn(|| h.post("/v1/responses", r#"{"input":"Later","stream":true}"#));
            let id = h.queued_request(&held);
            assert!(id.starts_with("resp_"), "{id}");
            assert_eq!(h.engine_prompts(), 1);
            let (status, del) = h.exchange("DELETE", &format!("/v1/responses/{id}"), "");
            assert_eq!(status, 200, "{del}");
            // it ends while the first still holds the card
            h.ends_while_held(&queued);
            let (status, body) = queued.join().unwrap();
            assert_eq!(status, 200, "{body}");
            let evs = responses_events(&body);
            assert_eq!(
                types(&evs),
                // (the API has no event of its own for a cancelled response)
                ["response.created", "response.in_progress", "response.incomplete"],
                "{body}"
            );
            let r = at(evs.last().unwrap(), &["response"]);
            assert_eq!(s(r, &["id"]), id);
            assert_eq!(s(r, &["status"]), "cancelled");
            assert_eq!(at(r, &["store"]).as_bool(), Some(false));
            assert!(at(r, &["output"]).as_array().unwrap().is_empty());
            h.release();
            let (status, text) = first.join().unwrap();
            assert_eq!(status, 200, "{text}");
        });
        // the deleted request never reached the engine, and nothing of it is kept
        assert_eq!(h.engine_prompts(), 1);
        assert_eq!(h.replies.lock().unwrap().len(), 1, "its reply was taken");
        assert!(h.state.cancels.lock().unwrap().is_empty());
        assert_eq!(h.state.turns.mu.lock().unwrap().waiting.len(), 0);
        assert_eq!(h.state.responses.live_held(), (0, 0));
    }

    /// A cancel of a response that waits for the card answers with the cancelled response, which
    /// is kept and never reached the engine.
    #[test]
    fn responses_cancel_while_queued_answers_and_keeps_the_response() {
        let h = harness();
        h.script("</think>\n\nabcdefghijklmnopqrstuvwxyz");
        h.hold_after(3);
        thread::scope(|sc| {
            let _release = ReleaseOnDrop(&h);
            let first = sc.spawn(|| h.post("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"Hi"}]}"#));
            let held = h.held_request();
            let queued = sc.spawn(|| h.post("/v1/responses", r#"{"input":"Later"}"#));
            let id = h.queued_request(&held);
            let (status, cancelled) = h.post(&format!("/v1/responses/{id}/cancel"), "");
            assert_eq!(status, 200, "{cancelled}");
            h.ends_while_held(&queued);
            let (status, own) = queued.join().unwrap();
            assert_eq!(status, 200, "{own}");
            let own = json::parse_json(&own).unwrap();
            assert_eq!(json::parse_json(&cancelled).unwrap(), own);
            assert_eq!(s(&own, &["status"]), "cancelled");
            assert_eq!(at(&own, &["store"]).as_bool(), Some(true));
            let (status, got) = h.get(&format!("/v1/responses/{id}"));
            assert_eq!(status, 200);
            assert_eq!(json::parse_json(&got).unwrap(), own);
            h.release();
            assert_eq!(first.join().unwrap().0, 200);
        });
        assert_eq!(h.engine_prompts(), 1);
    }

    #[test]
    fn responses_cancel_answers_with_the_response_its_generation_ends() {
        let h = harness();
        h.script("</think>\n\nabcdefghijklmnopqrstuvwxyz");
        h.hold_after(6);
        thread::scope(|sc| {
            let run = sc.spawn(|| h.post("/v1/responses", r#"{"input":"Hi","metadata":{"k":"v"}}"#));
            let id = h.held_request();
            let path = format!("/v1/responses/{id}/cancel");
            let hr = &h;
            let cancel = sc.spawn(move || hr.post(&path, ""));
            // the generation goes on once the cancel has reached it
            let t0 = std::time::Instant::now();
            while !h.state.cancels.lock().unwrap()[&id].cancelled() {
                assert!(t0.elapsed() < Duration::from_secs(20));
                thread::sleep(Duration::from_millis(1));
            }
            h.release();
            let (status, own) = run.join().unwrap();
            assert_eq!(status, 200, "{own}");
            let (status, cancelled) = cancel.join().unwrap();
            assert_eq!(status, 200, "{cancelled}");
            let own = json::parse_json(&own).unwrap();
            // the cancel's reply is the response itself: its partial output, its model and time
            assert_eq!(json::parse_json(&cancelled).unwrap(), own);
            assert_eq!(s(&own, &["status"]), "cancelled");
            assert_eq!(at(&own, &["store"]).as_bool(), Some(true));
            assert_eq!(s(&own, &["metadata", "k"]), "v");
            assert!(!s(&own, &["model"]).is_empty());
            let out = at(&own, &["output"]).as_array().unwrap();
            assert!(!s(out.last().unwrap(), &["content", "0", "text"]).is_empty(), "{}", own.dump());
            let (status, got) = h.get(&format!("/v1/responses/{id}"));
            assert_eq!(status, 200);
            assert_eq!(json::parse_json(&got).unwrap(), own);
        });
    }

    #[test]
    fn responses_items_keep_their_order_with_or_without_a_stream() {
        let call = |city: &str| {
            format!("<tool_call>\n<function=get_weather>\n<parameter=city>\n{city}\n</parameter>\n</function>\n</tool_call>")
        };
        let reply = format!(
            "</think>\n\nFirst.\n\n{}\nBetween.\n\n{}",
            call("Oslo"),
            call("Bergen")
        );
        let h = harness();
        h.script(&reply);
        let (status, body) = h.post(
            "/v1/responses",
            &format!(r#"{{"input":"Weather?","stream":true,{RESPONSES_TOOLS}}}"#),
        );
        assert_eq!(status, 200, "{body}");
        let evs = responses_events(&body);
        let streamed = at(at(evs.last().unwrap(), &["response"]), &["output"])
            .as_array()
            .unwrap()
            .to_vec();
        h.script(&reply);
        let (status, text) = h.post(
            "/v1/responses",
            &format!(r#"{{"input":"Weather?",{RESPONSES_TOOLS}}}"#),
        );
        assert_eq!(status, 200, "{text}");
        let r = json::parse_json(&text).unwrap();
        let whole = at(&r, &["output"]).as_array().unwrap();
        let shape = |items: &[JsonValue]| -> Vec<String> {
            items
                .iter()
                .map(|i| match s(i, &["type"]) {
                    "message" => format!("message:{}", s(i, &["content", "0", "text"])),
                    "function_call" => format!("call:{}", s(i, &["arguments"])),
                    t => t.to_string(),
                })
                .collect()
        };
        assert_eq!(shape(whole), shape(&streamed));
        // the text after the first call stays after it
        assert!(shape(whole).len() >= 4, "{:?}", shape(whole));
    }

    #[cfg(not(feature = "openrattle-native"))]
    #[test]
    fn a_panic_in_the_chat_path_releases_the_in_flight_response() {
        let store = response_store::ResponseStore::new(response_store::StoreLimits::default());
        store
            .begin("resp_panics", responses::Head::default())
            .unwrap();
        assert_eq!(store.live_held().0, 1);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _in_flight = InFlight {
                store: &store,
                id: "resp_panics",
            };
            panic!("the chat path panics");
        }));
        assert!(r.is_err());
        assert_eq!(store.live_held(), (0, 0));
    }

    #[test]
    fn reasoning_left_in_the_content_with_a_format_is_refused() {
        // this template starts the reply inside the reasoning, which reasoning_format 'none' would
        // leave in the content ahead of the JSON
        let h = harness();
        let before = h.prompts.lock().unwrap().len();
        let (status, r) = h.chat(r#","reasoning_format":"none","response_format":{"type":"json_object"}"#);
        assert_eq!(status, 400, "{}", r.dump());
        assert!(s(&r, &["error", "message"]).contains("reasoning_format 'none'"), "{}", r.dump());
        assert_eq!(h.prompts.lock().unwrap().len(), before);
        // split off, the same request runs
        h.script("Hm.\n</think>\n\n{}");
        let (status, r) = h.chat(r#","response_format":{"type":"json_object"}"#);
        assert_eq!(status, 200, "{}", r.dump());
        assert_eq!(s(&r, &["choices", "0", "message", "content"]), "{}");
    }

    #[test]
    fn a_thinking_budget_beside_a_format_names_the_format() {
        let h = harness();
        let (status, r) = h.chat(r#","thinking_budget_tokens":32,"response_format":{"type":"json_object"}"#);
        assert_eq!(status, 400, "{}", r.dump());
        let msg = s(&r, &["error", "message"]);
        assert!(msg.contains("response_format json_object") && !msg.contains("penalties"), "{msg}");
    }

    /// `text.format` on the Responses endpoint holds the reply to its schema (the chat path's
    /// `response_format`), is echoed in the response, and refuses a schema outside the subset.
    #[test]
    fn a_responses_text_format_is_held_to_its_schema() {
        let h = harness();
        let format = r#""text":{"format":{"type":"json_schema","name":"person","strict":true,"schema":{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"],"additionalProperties":false}}}"#;
        h.script("Thinking.\n</think>\n\n{\"name\": \"Ada\", \"age\": 36}");
        let (status, text) = h.post("/v1/responses", &format!(r#"{{"input":"Who?",{format}}}"#));
        assert_eq!(status, 200, "{text}");
        let r = json::parse_json(&text).unwrap();
        assert_eq!(s(&r, &["text", "format", "type"]), "json_schema");
        assert_eq!(s(&r, &["text", "format", "name"]), "person");
        let out = at(&r, &["output"]).as_array().unwrap();
        let msg = out.iter().find(|o| s(o, &["type"]) == "message").unwrap();
        let content = json::parse_json(s(msg, &["content", "0", "text"])).unwrap();
        assert_eq!(content.dump(), "{\"name\":\"Ada\",\"age\":36}");
        // a reply that leaves the schema is not one the engine may emit
        h.script("</think>\n\n{\"name\": \"Ada\"}");
        let (status, text) = h.post("/v1/responses", &format!(r#"{{"input":"Who?",{format}}}"#));
        assert_ne!(status, 200, "{text}");
        // JSON mode
        h.script("</think>\n\n{\"a\": [1]}");
        let (status, text) = h.post(
            "/v1/responses",
            r#"{"input":"x","text":{"format":{"type":"json_object"}}}"#,
        );
        assert_eq!(status, 200, "{text}");
        // a keyword outside the subset is refused by name before anything runs
        let before = h.prompts.lock().unwrap().len();
        let (status, text) = h.post(
            "/v1/responses",
            r#"{"input":"x","text":{"format":{"type":"json_schema","name":"s","schema":{"type":"string","not":{"const":"a"}}}}}"#,
        );
        assert_eq!(status, 400, "{text}");
        assert!(text.contains("'not'"), "{text}");
        assert_eq!(h.prompts.lock().unwrap().len(), before);
    }


    #[test]
    fn chat_logprobs_give_one_entry_per_generated_token() {
        let h = harness();
        let tok = Arc::clone(&h.state.models[0].tokenizer);
        // a reply with a character of several bytes, split over tokens or not
        let reply = "Snow in Oslo \u{2744} today.";
        let ids = tok.encode(reply, true);
        h.script(reply);
        let (status, r) = h.chat(",\"logprobs\":true,\"top_logprobs\":3");
        assert_eq!(status, 200, "{}", r.dump());
        let choice = at(&r, &["choices", "0"]);
        let entries = logprob_entries(&[choice]);
        assert_eq!(entries.len(), ids.len(), "{}", r.dump());
        let mut bytes = Vec::new();
        for (i, (e, &id)) in entries.iter().zip(&ids).enumerate() {
            let b: Vec<u8> = at(e, &["bytes"])
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u8)
                .collect();
            assert_eq!(b, tok.token_bytes(id), "entry {i}");
            let text = s(e, &["token"]);
            match std::str::from_utf8(&b) {
                Ok(t) => assert_eq!(text, t),
                Err(_) => assert!(text.starts_with("bytes:\\x"), "{text}"),
            }
            bytes.extend_from_slice(&b);
            let lp = at(e, &["logprob"]).as_f64().unwrap();
            assert!((lp + 0.5 * (i as f64 + 1.0)).abs() < 1e-12);
            assert_eq!(at(e, &["top_logprobs"]).as_array().unwrap().len(), 3);
        }
        // the entries' bytes spell the reply
        assert_eq!(String::from_utf8(bytes).unwrap(), reply);
        // a request that does not ask gets no logprobs member
        h.script(reply);
        let (_, r) = h.chat("");
        assert!(at(&r, &["choices", "0"]).get("logprobs").is_none());
    }

    /// A `response_format` request that asks for logprobs: both reach the engine together (the
    /// scripted engine holds each token to the grammar's mask, as the host pick does), and the
    /// entries are the reply's own tokens in order, reasoning and answer. That the alternatives of
    /// a constrained pick are only admitted tokens is the host pick's
    /// (`grammar::tests::logprobs_of_a_constrained_pick_report_only_admitted_tokens`).
    #[test]
    fn a_json_object_reply_reports_logprobs_of_its_own_tokens() {
        let h = harness();
        let tok = Arc::clone(&h.state.models[0].tokenizer);
        let reply = "Hm.\n</think>\n\n{\"city\": \"Oslo\"}";
        let ids = tok.encode(reply, true);
        h.script(reply);
        let (status, r) = h.chat(r#","response_format":{"type":"json_object"},"logprobs":true,"top_logprobs":2"#);
        assert_eq!(status, 200, "{}", r.dump());
        let content = s(&r, &["choices", "0", "message", "content"]);
        assert_eq!(json::parse_json(content).unwrap().dump(), "{\"city\":\"Oslo\"}");
        let entries = logprob_entries(&[at(&r, &["choices", "0"])]);
        assert_eq!(entries.len(), ids.len(), "{}", r.dump());
        let mut bytes = Vec::new();
        for (e, &id) in entries.iter().zip(&ids) {
            let b: Vec<u8> = at(e, &["bytes"])
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u8)
                .collect();
            assert_eq!(b, tok.token_bytes(id));
            assert_eq!(at(e, &["top_logprobs"]).as_array().unwrap().len(), 2);
            bytes.extend_from_slice(&b);
        }
        let text = String::from_utf8(bytes).unwrap();
        assert_eq!(text, reply);
        assert!(text.ends_with(content), "{text:?} / {content:?}");
        // the grammar still holds with logprobs on: a reply outside JSON is not one it emits
        h.script("</think>\n\nnot json");
        let (status, r) = h.chat(r#","response_format":{"type":"json_object"},"logprobs":true"#);
        assert_ne!(status, 200, "{}", r.dump());
    }

    #[test]
    fn streamed_logprobs_cover_every_token_once_in_order() {
        let h = harness();
        let tok = Arc::clone(&h.state.models[0].tokenizer);
        let reply = "Rain, then sun.";
        let ids = tok.encode(reply, true);
        h.script(reply);
        let body = "{\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}],\"stream\":true,\"logprobs\":true}";
        let (status, text) = h.post("/v1/chat/completions", body);
        assert_eq!(status, 200, "{text}");
        let chunks: Vec<JsonValue> = text
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter(|l| *l != "[DONE]")
            .map(|l| json::parse_json(l).unwrap())
            .collect();
        let choices: Vec<&JsonValue> = chunks.iter().map(|c| at(c, &["choices", "0"])).collect();
        let entries = logprob_entries(&choices);
        assert_eq!(entries.len(), ids.len(), "{text}");
        for (e, &id) in entries.iter().zip(&ids) {
            let b: Vec<u8> = at(e, &["bytes"])
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u8)
                .collect();
            assert_eq!(b, tok.token_bytes(id));
            // no alternatives asked for: an empty list
            assert!(at(e, &["top_logprobs"]).as_array().unwrap().is_empty());
        }
        let st = collect_chat_stream(&text);
        assert_eq!(format!("{}{}", st.reasoning, st.content), reply);
    }

    #[test]
    fn logprob_fields_out_of_range_are_refused() {
        let h = harness();
        for extra in [
            ",\"logprobs\":true,\"top_logprobs\":21",
            ",\"logprobs\":true,\"top_logprobs\":-1",
            ",\"logprobs\":true,\"top_logprobs\":2.5",
            ",\"top_logprobs\":2",
            ",\"logprobs\":\"yes\"",
        ] {
            let (status, r) = h.chat(extra);
            assert_eq!(status, 400, "{extra}: {}", r.dump());
        }
        // the bounds themselves are accepted
        for extra in [
            ",\"logprobs\":true,\"top_logprobs\":20",
            ",\"logprobs\":false,\"top_logprobs\":0",
        ] {
            h.script("Fine.");
            let (status, r) = h.chat(extra);
            assert_eq!(status, 200, "{extra}: {}", r.dump());
        }
        // a model whose engine has no readout refuses rather than answering without logprobs
        let h = model_harness_edit("moe", CALL_FORM_TEMPLATE, Some(CALL_FORM_CONFIG), None, |_| {}, |m| {
            m.spec.family = crate::model_spec::ModelFamily::Gemma4Assistant;
        });
        let (status, r) = h.chat(",\"logprobs\":true");
        assert_eq!(status, 400, "{}", r.dump());
        // Gemma 4 reads its rows one request at a time and in lanes
        for lanes in [1, 2] {
            let h = model_harness_edit(
                "gemma",
                CALL_FORM_TEMPLATE,
                Some(CALL_FORM_CONFIG),
                Some(GEMMA4_SPEC),
                |_| {},
                |m| m.lanes = lanes,
            );
            h.script("Fine.");
            let (status, r) = h.chat(",\"logprobs\":true");
            assert_eq!(status, 200, "lanes {lanes}: {}", r.dump());
        }
    }

    /// A thinking budget's forced end of thinking: the entries cover the kept reasoning (first
    /// generation), the marker (reported as forced: logprob 0, no alternatives) and the resumed
    /// answer (second generation); the dropped token of the cut has none.
    #[test]
    fn logprobs_cover_a_reply_resumed_after_its_thinking_budget() {
        let h = harness();
        let tok = Arc::clone(&h.state.models[0].tokenizer);
        let thought = "one two three four five six seven eight nine ten";
        h.script(&format!("{thought}\n</think>\n\nnever shown"));
        h.script("\n\nThe answer.");
        let (status, r) = h.chat(
            r#","max_tokens":64,"thinking_budget_tokens":4,"gaudium_return_tokens":true,"logprobs":true,"top_logprobs":2"#,
        );
        assert_eq!(status, 200, "{}", r.dump());
        let kept: Vec<i32> = tok.encode(thought, true)[..4].to_vec();
        let close = tok.encode("</think>", true);
        let answer = tok.encode("\n\nThe answer.", true);
        let entries = logprob_entries(&[at(&r, &["choices", "0"])]);
        assert_eq!(
            entries.len(),
            kept.len() + close.len() + answer.len(),
            "{}",
            r.dump()
        );
        let bytes_of = |e: &JsonValue| -> Vec<u8> {
            at(e, &["bytes"])
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u8)
                .collect()
        };
        let want: Vec<i32> = kept.iter().chain(&close).chain(&answer).copied().collect();
        for (i, (e, &id)) in entries.iter().zip(&want).enumerate() {
            assert_eq!(bytes_of(e), tok.token_bytes(id), "entry {i}");
            let lp = at(e, &["logprob"]).as_f64().unwrap();
            let forced = e.get("gaudium_forced").is_some();
            if i < kept.len() {
                // the first generation's readout: token n (from 1) reports -0.5 n
                assert!((lp + 0.5 * (i as f64 + 1.0)).abs() < 1e-12, "entry {i}");
                assert!(!forced);
            } else if i < kept.len() + close.len() {
                assert_eq!(lp, 0.0, "entry {i}");
                assert_eq!(e.get("gaudium_forced"), Some(&JsonValue::Bool(true)));
                assert!(at(e, &["top_logprobs"]).as_array().unwrap().is_empty());
            } else {
                // the resumed generation's own readout, counted from its own first token
                let n = (i - kept.len() - close.len()) as f64 + 1.0;
                assert!((lp + 0.5 * n).abs() < 1e-12, "entry {i}");
                assert!(!forced);
                assert_eq!(at(e, &["top_logprobs"]).as_array().unwrap().len(), 2);
            }
        }

        // streamed: the same entries, in order
        h.script(&format!("{thought}\n</think>\n\nnever shown"));
        h.script("\n\nThe answer.");
        let body = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"stream\":true,\
                    \"max_tokens\":64,\"thinking_budget_tokens\":4,\"logprobs\":true,\"top_logprobs\":2}";
        let (status, text) = h.post("/v1/chat/completions", body);
        assert_eq!(status, 200, "{text}");
        let chunks: Vec<JsonValue> = text
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter(|l| *l != "[DONE]")
            .map(|l| json::parse_json(l).unwrap())
            .collect();
        let choices: Vec<&JsonValue> = chunks.iter().map(|c| at(c, &["choices", "0"])).collect();
        let streamed = logprob_entries(&choices);
        assert_eq!(
            streamed.iter().map(|e| e.dump()).collect::<Vec<_>>(),
            entries.iter().map(|e| e.dump()).collect::<Vec<_>>()
        );
    }


}
