//! Unit tests for effort mapping, Inkling2 parity, Qwen4/Mistral protocols, and Tekken corpus.

use super::media::convert_messages;
use super::tests::{block_prompt, render, template};
use super::*;

#[test]
fn thinking_effort_continuation_and_errors() {
    let off = render(",\"chat_template_kwargs\":{\"enable_thinking\":false}").unwrap();
    assert!(off.text.ends_with("<think>\n\n</think>\n\n") && !off.reasoning_open);
    assert!(
        !render(",\"reasoning_effort\":\"none\"")
            .unwrap()
            .reasoning_open
    );
    assert!(
        render(",\"reasoning_effort\":\"high\"")
            .unwrap()
            .reasoning_open
    );

    let body = parse_json(
        r#"{"messages":[{"role":"user","content":"Count."},{"role":"assistant","content":" One, two, "}],
            "continue_final_message":true,"chat_template_kwargs":{"continue_final_message":true}}"#,
    )
    .unwrap();
    let p = render_chat(&template(), &body).unwrap();
    assert!(p.continue_final && p.text.ends_with("<|im_start|>assistant\n One, two, "));

    for (body, want) in [
        (r#"{"messages":[]}"#, "must not be empty"),
        (r#"{"messages":[{"content":"x"}]}"#, "string 'role'"),
        (
            r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{}}]}]}"#,
            "needs image_url.url",
        ),
        (
            r#"{"messages":[{"role":"user","content":[{"type":"video","video":{"frames":["data:x"],"fps":"fast"}}]}]}"#,
            "fps must be a number",
        ),
        (
            r#"{"messages":[{"role":"user","content":[{"type":"video","video":{"frames":[7]}}]}]}"#,
            "a frame must be a data: URL",
        ),
        (
            r#"{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":[{"type":"image","image":"data:x"}]}],"continue_final_message":true}"#,
            "final message must be text",
        ),
        (
            r#"{"messages":[{"role":"assistant","content":"","tool_calls":[{"function":{"name":"f","arguments":"{bad"}}]}]}"#,
            "not valid JSON",
        ),
        (
            r#"{"messages":[{"role":"user","content":"x"}],"continue_final_message":true,"add_generation_prompt":true}"#,
            "cannot both",
        ),
    ] {
        let err = render_chat(&template(), &parse_json(body).unwrap()).unwrap_err();
        assert!(err.contains(want), "{body}: {err}");
    }
    // media parts: collected in order, each part reduced to its type for the template
    let body = parse_json(
        r#"{"messages":[{"role":"user","content":[
            {"type":"text","text":"a"},
            {"type":"image_url","image_url":{"url":"data:1"}},
            {"type":"input_image","image_url":"data:2"},
            {"type":"image","source":{"type":"base64","media_type":"image/png","data":"QQ=="}},
            {"type":"video_url","video_url":{"url":"data:3"}},
            {"type":"input_video","input_video":["data:4",{"url":"data:5"},{"type":"image_url","image_url":{"url":"data:6"}}]},
            {"type":"video","video":{"frames":["data:7"],"timestamps":[0.5]}}]}]}"#,
    )
    .unwrap();
    let (msgs, media) = convert_messages(body.get("messages").unwrap(), false).unwrap();
    assert_eq!(
        msgs[0].get("content").unwrap().dump(),
        r#"[{"type":"text","text":"a"},{"type":"image"},{"type":"image"},{"type":"image"},{"type":"video"},{"type":"video"},{"type":"video"}]"#
    );
    assert!(media.iter().all(|p| p.current));
    assert_eq!(
        media.into_iter().map(|p| p.source.unwrap()).collect::<Vec<_>>(),
        vec![
            MediaRef::Image("data:1".into()),
            MediaRef::Image("data:2".into()),
            MediaRef::Image("data:image/png;base64,QQ==".into()),
            MediaRef::Animation("data:3".into()),
            MediaRef::Frames {
                frames: vec!["data:4".into(), "data:5".into(), "data:6".into()],
                fps: None,
                times: None
            },
            MediaRef::Frames {
                frames: vec!["data:7".into()],
                fps: None,
                times: Some(vec![0.5])
            },
        ]
    );
    // a part of a form this server does not read refuses the last user message only
    let bad = r#"{"role":"ROLE","content":[{"type":"image_url"},{"type":"video"},{"type":"input_audio","input_audio":{"data":"AA==","format":"mp3"}},{"type":"image_url","image_url":{"url":"data:1"}}]}"#;
    let user = bad.replace("ROLE", "user");
    let text = r#"{"role":"user","content":"b"}"#;
    assert!(convert_messages(&parse_json(&format!("[{text},{user}]")).unwrap(), false).is_err());
    assert!(convert_messages(&parse_json(&format!("[{user}]")).unwrap(), false).is_err());
    for msgs in [format!("[{user},{text}]"), format!("[{text},{}]", bad.replace("ROLE", "tool"))] {
        let (_, media) = convert_messages(&parse_json(&msgs).unwrap(), false).unwrap();
        use MediaKind::{Audio, Image, Video};
        assert_eq!(media.iter().map(|p| (p.kind, p.source.is_ok(), p.current)).collect::<Vec<_>>(), [(Image, false, false), (Video, false, false), (Audio, false, false), (Image, true, false)]);
    }
    // text parts alone stay one string, as before image input
    let body = parse_json(
        r#"{"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}]}"#,
    )
    .unwrap();
    let (msgs, media) = convert_messages(body.get("messages").unwrap(), false).unwrap();
    assert_eq!(msgs[0].get("content").unwrap().as_str(), Some("ab"));
    assert!(media.is_empty());

    let raising = ChatTemplate::from_parts("{{ raise_exception('No user query.') }}", None)
        .unwrap()
        .0;
    assert_eq!(
        render_chat(
            &raising,
            &parse_json(r#"{"messages":[{"role":"user","content":"x"}]}"#).unwrap()
        )
        .unwrap_err(),
        "chat template: No user query."
    );
}

#[test]
fn a_request_names_the_day_of_a_template_that_writes_one() {
    // (as templates do: a variable of their own, else the clock)
    let t = ChatTemplate::from_parts(
        "{%- set day = day | default(strftime_now('%d %B %Y')) -%}Today is {{ day }}. {{ messages[0].content }}",
        None,
    )
    .unwrap()
    .0;
    let said = |extra: &str| block_prompt(&t, extra).map(|p| p.text);
    for day in ["2026-12-24", "2026-12-25"] {
        let want = format!("Today is {} December 2026. w?", &day[8..]);
        assert_eq!(said(&format!(",\"gaudium_date\":\"{day}\"")).unwrap(), want);
    }
    // a variable the request sets itself wins, and without the field it is the clock's day
    assert_eq!(said(r#","gaudium_date":"2026-12-24","chat_template_kwargs":{"day":"Friday"}"#).unwrap(), "Today is Friday. w?");
    for extra in ["", ",\"gaudium_date\":null"] {
        let today = said(extra).unwrap();
        assert!(today.starts_with("Today is ") && today.ends_with(". w?") && today.len() > 20, "{today}");
    }
    // a template without a date is given none, and what is no day is refused for every model
    let plain = ChatTemplate::from_parts("{{ messages[0].content }}", None).unwrap().0;
    assert_eq!(block_prompt(&plain, ",\"gaudium_date\":\"2026-12-24\"").unwrap().text, "w?");
    for no in ["\"24.12.2026\"", "\"2026-02-30\"", "\"\"", "20261224", "true"] {
        let extra = format!(",\"gaudium_date\":{no}");
        let body = parse_json(&format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"w?\"}}]{extra}}}")).unwrap();
        for err in [said(&extra).unwrap_err(), render_qwen4_chat(&t.format, &body).unwrap_err()] {
            assert_eq!(err, "gaudium_date must be a day such as \"2026-12-24\"", "{no}");
        }
    }
}

#[test]
fn effort_levels_come_from_the_template_and_requests_map_onto_them() {
    let t = ChatTemplate::from_parts(EFFORT_TEMPLATE, None).unwrap().0;
    assert_eq!(t.effort.advertised(), ["low", "medium", "xhigh"]);
    let prompt = |extra: &str| {
        let body =
            format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"w?\"}}]{extra}}}");
        render_chat(&t, &parse_json(&body).unwrap())
    };
    // no effort: the template's own default, as before
    assert!(prompt("")
        .unwrap()
        .text
        .starts_with("<|im_start|>system\nThink at xhigh."));
    for (asked, system) in [
        ("low", Some("low")),
        ("minimal", Some("low")),
        ("medium", None),
        ("high", Some("xhigh")),
        ("max", Some("xhigh")),
    ] {
        let p = prompt(&format!(",\"reasoning_effort\":\"{asked}\"")).unwrap();
        match system {
            Some(l) => assert!(
                p.text
                    .starts_with(&format!("<|im_start|>system\nThink at {l}.")),
                "{asked}"
            ),
            None => assert!(p.text.starts_with("<|im_start|>user"), "{asked}"),
        }
        assert!(p.reasoning_open, "{asked}");
    }
    let off = prompt(",\"reasoning_effort\":\"none\"").unwrap();
    assert!(off.text.starts_with("<|im_start|>user") && !off.reasoning_open);
    // a name off the scale is refused with the model's levels
    assert_eq!(
        prompt(",\"reasoning_effort\":\"turbo\"").unwrap_err(),
        "reasoning_effort 'turbo' is not a level of this model (its levels: none, low, medium, xhigh)"
    );
    // a level set in the template's own arguments reaches it unchanged
    assert!(
        prompt(",\"chat_template_kwargs\":{\"reasoning_effort\":\"high\"}")
            .unwrap_err()
            .contains("No effort high here.")
    );

    // a template that reads no effort has none, and an effort only turns reasoning on
    assert_eq!(template().effort, EffortLevels::NONE);
    assert!(
        render(",\"reasoning_effort\":\"turbo\"")
            .unwrap()
            .reasoning_open
    );
    // a template that reads the effort but never tells two values apart has no levels either
    let blind = ChatTemplate::from_parts(
        "{{ reasoning_effort | default('x') | length > 0 }}{{ messages[0].content }}",
        None,
    )
    .unwrap()
    .0;
    assert!(!blind.effort.supported());
    // one that accepts any value: the levels it renders differently from an unknown one
    let open = ChatTemplate::from_parts(
        "{% if reasoning_effort == 'high' %}H{% elif reasoning_effort == 'low' %}L{% endif %}{{ messages[0].content }}",
        None,
    )
    .unwrap()
    .0;
    assert_eq!(open.effort.advertised(), ["low", "high"]);
    assert!(open.effort_renders("max"));
}

/// Set `GAUDIUM_INKLING2_DIR` to an Inkling 2 model directory (its `chat_template.jinja`).
#[test]
#[ignore = "needs GAUDIUM_INKLING2_DIR with the model's chat_template.jinja"]
fn inkling2_template_renders_like_jinja2() {
    let dir = std::env::var("GAUDIUM_INKLING2_DIR").expect("GAUDIUM_INKLING2_DIR");
    let source = std::fs::read_to_string(Path::new(&dir).join("chat_template.jinja")).unwrap();
    let fixture =
        parse_json(include_str!("../../../tests/data/chat/inkling2_renders.json")).unwrap();
    let bad = jinja::fixture_mismatches(&source, fixture.get("cases").unwrap());
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Set `GAUDIUM_INKLING2_GGUF` to an Inkling 2 GGUF file and `GAUDIUM_INKLING2_DIR` to the
/// publisher's checkpoint directory of the same model.
#[test]
#[ignore = "needs GAUDIUM_INKLING2_GGUF and GAUDIUM_INKLING2_DIR"]
fn inkling2_gguf_renders_like_the_checkpoint() {
    let gguf = std::env::var("GAUDIUM_INKLING2_GGUF").expect("GAUDIUM_INKLING2_GGUF");
    let dir = std::env::var("GAUDIUM_INKLING2_DIR").expect("GAUDIUM_INKLING2_DIR");
    let file = ModelText::open(Path::new(&gguf)).unwrap();
    let ckpt = ModelText::open(Path::new(&dir)).unwrap();
    assert!(file.gguf().is_some() && ckpt.gguf().is_none());
    // the file's own template renders the fixture contexts as Jinja2 does
    let source = file.chat_template_source().unwrap();
    let fixture =
        parse_json(include_str!("../../../tests/data/chat/inkling2_renders.json")).unwrap();
    let bad = jinja::fixture_mismatches(&source, fixture.get("cases").unwrap());
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    let (tf, nf) = ChatTemplate::load_model(&file).unwrap().unwrap();
    let (tc, nc) = ChatTemplate::load_model(&ckpt).unwrap().unwrap();
    assert_eq!((nf, nc), (None, None));
    assert_eq!(tf.format, tc.format);
    assert_eq!(tf.effort, tc.effort);
    assert_eq!(tf.effort_form, tc.effort_form);
    assert_eq!(tf.supports_tools, tc.supports_tools);
    for name in ["bos_token", "eos_token", "pad_token"] {
        assert_eq!(tf.token(name), tc.token(name), "{name}");
    }
    let (tok_f, tok_c) = (file.tokenizer().unwrap(), ckpt.tokenizer().unwrap());
    for body in [
        r#"{"messages":[{"role":"user","content":"What is the capital of France, and why is it famous?"}]}"#,
        r#"{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"}],"reasoning_effort":"none"}"#,
        r#"{"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello!","reasoning_content":"greet"},{"role":"user","content":"Und jetzt? 東京"}],"reasoning_effort":"low"}"#,
        r#"{"messages":[{"role":"user","content":"weather?"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"w","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}],"tool_choice":"required"}"#,
    ] {
        let b = parse_json(body).unwrap();
        let (pf, pc) = (render_chat(&tf, &b).unwrap(), render_chat(&tc, &b).unwrap());
        assert_eq!(pf, pc, "{body}");
        assert_eq!(tok_f.encode(&pf.text, true), tok_c.encode(&pc.text, true), "{body}");
    }
}

#[test]
fn template_tokens_and_the_output_form_come_from_the_tokenizer_config() {
    let cfg = parse_json(
        r#"{"bos_token": "<bos>", "eos_token": {"content": "<eos>"}, "model_max_length": 5, "add_bos_token": null,
            "response_template": {"fields": {"thinking": {"open": "<|channel>thought\n", "close": "<channel|>"}}}}"#,
    )
    .unwrap();
    let (t, note) = ChatTemplate::from_parts(
        "{{ bos_token }}{{ messages[0].content }}{{ eos_token }}",
        Some(&cfg),
    )
    .unwrap();
    assert!(note.is_none() && !t.supports_tools);
    assert_eq!(t.format.think_close, "<channel|>");
    let p = render_chat(
        &t,
        &parse_json(r#"{"messages":[{"role":"user","content":"hi"}]}"#).unwrap(),
    )
    .unwrap();
    assert_eq!(p.text, "<bos>hi<eos>");
    assert!(ChatTemplate::from_parts("{% if %}", None).is_err());
}

#[test]
fn mistral_v15_chat_efforts_forced_tools_and_errors() {
    let fmt = OutputFormat::mistral_v15();
    let meta = crate::tokenizer::tekken::TekkenMeta::from_json_str(
        &crate::tokenizer::tekken::tests::synthetic_tekken_json(
            40,
            &crate::tokenizer::tekken::tests::synthetic_nemo_specials(),
            &[],
        ),
    )
    .unwrap();

    for (eff, want) in [
        (None, r#""reasoning_effort": "high""#),
        (Some("low"), r#""reasoning_effort": "low""#),
        (Some("high"), r#""reasoning_effort": "high""#),
        (Some("max"), r#""reasoning_effort": "max""#),
    ] {
        let body = match eff {
            Some(e) => parse_json(&format!(
                r#"{{"messages":[{{"role":"user","content":"Hi"}}],"reasoning_effort":"{e}"}}"#
            ))
            .unwrap(),
            None => parse_json(r#"{"messages":[{"role":"user","content":"Hi"}]}"#).unwrap(),
        };
        let p = render_mistral_chat(&fmt, &body, Some(&meta)).unwrap();
        assert!(p.text.contains(want), "eff={eff:?}: {}", p.text);
    }

    // Unsupported effort and enable_thinking=false are rejected clearly.
    for bad in [
        r#"{"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"medium"}"#,
        r#"{"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"none"}"#,
        r#"{"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"enable_thinking":false}}"#,
    ] {
        assert!(
            render_mistral_chat(&fmt, &parse_json(bad).unwrap(), Some(&meta)).is_err(),
            "{bad}"
        );
    }

    // Named forced tool call appends scaffolding `[TOOL_CALLS]` + data `name` + scaffolding `[ARGS]`.
    let forced = parse_json(
        r#"{
          "messages":[{"role":"user","content":"weather?"}],
          "tools":[{"type":"function","function":{"name":"get_weather","description":"w","parameters":{"type":"object"}}}],
          "tool_choice":{"type":"function","function":{"name":"get_weather"}}
        }"#,
    )
    .unwrap();
    let p = render_mistral_chat(&fmt, &forced, Some(&meta)).unwrap();
    assert_eq!(p.forced_prefix, "[TOOL_CALLS]get_weather[ARGS]");
    assert!(p.text.ends_with("[TOOL_CALLS]get_weather[ARGS]"));
    let segs = p.segments.as_ref().unwrap();
    let tail: Vec<(&str, bool)> = segs[segs.len() - 3..]
        .iter()
        .map(|s| (s.text.as_str(), s.allow_special))
        .collect();
    assert_eq!(
        tail,
        vec![("[TOOL_CALLS]", true), ("get_weather", false), ("[ARGS]", true)]
    );
}

#[test]
#[ignore = "set GAUDIUM_TEKKEN_JSON and GAUDIUM_TEKKEN_CROSSCHECK_JSON to cross-check real tekken.json"]
fn real_tekken_matches_reference_corpus_token_for_token() {
    let tekken_path = std::env::var("GAUDIUM_TEKKEN_JSON")
        .expect("set GAUDIUM_TEKKEN_JSON to tekken.json");
    let corpus_path = std::env::var("GAUDIUM_TEKKEN_CROSSCHECK_JSON")
        .expect("set GAUDIUM_TEKKEN_CROSSCHECK_JSON to corpus json");

    let t0 = std::time::Instant::now();
    let meta = crate::tokenizer::tekken::TekkenMeta::from_file(std::path::Path::new(&tekken_path))
        .unwrap();
    let meta_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = std::time::Instant::now();
    let tok = crate::tokenizer::Tokenizer::from_tekken_file(std::path::Path::new(&tekken_path))
        .unwrap();
    let load_ms = t1.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "[tekken-crosscheck] meta={meta_ms:.1}ms load={load_ms:.1}ms vocab={} specials={}",
        tok.vocab_size(),
        meta.num_special_tokens
    );

    let corpus_text = std::fs::read_to_string(&corpus_path).unwrap();
    let corpus = parse_json(&corpus_text).unwrap();

    let plain_cases = corpus.get("plain").unwrap().as_array().unwrap();
    let mut n_plain = 0usize;
    for case in plain_cases {
        let name = case.get("name").unwrap().as_str().unwrap();
        let text = case.get("text").unwrap().as_str().unwrap();
        let expected: Vec<i32> = case
            .get("ids")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let got = tok.encode(text, false);
        assert_eq!(got, expected, "plain case '{name}' mismatch on text={text:?}");
        assert_eq!(tok.decode(&got, true), text, "decode round-trip '{name}'");
        n_plain += 1;
    }

    let chat_cases = corpus.get("chat").unwrap().as_array().unwrap();
    let fmt = OutputFormat::mistral_v15();
    let mut n_chat = 0usize;
    for case in chat_cases {
        let name = case.get("name").unwrap().as_str().unwrap();
        let body = case.get("body").unwrap();
        let expected: Vec<i32> = case
            .get("ids")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let prompt = render_mistral_chat(&fmt, body, Some(&meta))
            .unwrap_or_else(|e| panic!("chat case '{name}' render failed: {e}"));
        let segs = prompt.segments.as_ref().expect("segments");
        let got = crate::model_text::encode_mistral_segments(&tok, segs);
        assert_eq!(
            got, expected,
            "chat case '{name}' mismatch\n  rendered={:?}",
            prompt.text
        );
        n_chat += 1;
    }
    eprintln!(
        "[tekken-crosscheck] PASSED {n_plain} plain + {n_chat} chat cases 100% token-for-token!"
    );
}
