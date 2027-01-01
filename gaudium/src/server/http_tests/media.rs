//! Vision images, video frames, audio clips, and context-budget split HTTP tests.

#[cfg(test)]
mod cases {
    use super::super::*;

    /// An image in a chat request: decoded, prepared and handed to the engine; its pad run in the
    /// prompt has the image's token count, and the reply's details say what the tower did.
    #[test]
    fn chat_image_reaches_the_engine_with_its_pad_run() {
        let h = vision_harness(4096, 4096);
        h.script("A gradient.");
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"{}"}}}},{{"type":"text","text":"What is this?"}}]}}]}}"#,
            image_url(256, 256, 1)
        );
        let (status, text) = h.post("/v1/chat/completions", &body);
        assert_eq!(status, 200, "{text}");
        let v = json::parse_json(&text).unwrap();
        assert_eq!(
            s(&v, &["choices", "0", "message", "content"]),
            "A gradient."
        );
        // 256 x 256 pixels: 16 x 16 patches, 64 tokens
        let prompt = h.last_prompt();
        assert_eq!(prompt.matches("<|image_pad|>").count(), 64);
        assert!(prompt.contains("<|vision_start|><|image_pad|>"));
        assert!(
            prompt.ends_with("<|vision_end|>What is this?<|im_end|>\n<|im_start|>assistant\n"),
            "{prompt}"
        );
        assert_eq!(
            h.images.lock().unwrap().last().unwrap(),
            &vec![(16, 16, 256 * 1536)]
        );
        let vis = at(&v, &["gaudium", "vision"]);
        assert_eq!(at(vis, &["images"]).as_u64(), Some(1));
        assert_eq!(at(vis, &["patches"]).as_u64(), Some(256));
        assert_eq!(at(vis, &["tokens"]).as_u64(), Some(64));
        assert_eq!(at(vis, &["tower_ms"]).as_f64(), Some(20.0));
        assert!(at(&v, &["usage", "prompt_tokens"]).as_u64().unwrap() > 64);
        // a text-only request afterwards hands the engine no image
        h.script("Hello.");
        let (status, _) = h.chat("");
        assert_eq!(status, 200);
        assert!(h.images.lock().unwrap().last().unwrap().is_empty());
    }

    #[test]
    fn a_request_bans_the_tokens_its_model_suppresses() {
        let mut h = harness();
        let state = Arc::get_mut(&mut h.state).unwrap();
        state.models[0].suppressed = vec![7, 9];
        state.models[0].spec.family = ModelFamily::MuseGlimmer;
        let banned = |h: &mut Harness, extra: &str| {
            h.script("</think>\n\n{banned}.");
            let (status, r) = h.chat(extra);
            assert_eq!(status, 200, "{}", r.dump());
            s(&r, &["choices", "0", "message", "content"]).to_string()
        };
        assert_eq!(banned(&mut h, ""), "2.");
        // a request's own bias cannot bring one back, and keeps its other entries
        assert_eq!(banned(&mut h, r#","logit_bias":{"7":50,"8":-100}"#), "3.");
        // Gemma 4 masks them in the logits on the card
        Arc::get_mut(&mut h.state).unwrap().models[0].spec.family = ModelFamily::Gemma4;
        let state = &h.state;
        assert!(state.host_bans(0).is_empty());
    }

    #[test]
    fn planned_q4_dflash_method_follows_the_alias_and_request() {
        // The scripted engine has no cached RunFacts, so admission uses the
        // same plan as a lazy first request without loading a Direct worker.
        let mut h = harness();
        let state = Arc::get_mut(&mut h.state).unwrap();
        state.models[0].spec.family = ModelFamily::Qwen4Moe;
        let id = state.models[0].id.clone();
        let opts = ModelRunOptions {
            draft_model: Some("test-dflash2".into()),
            ..Default::default()
        };
        state.cfg.per_model = vec![(id.clone(), opts)];
        let route = |name| {
            let worker = direct::Route::Qwen4 {
                h6: "unused".into(),
                profile: Some("unused".into()),
                bytes: 1,
            };
            direct::Comparison::Aliases([(name, worker)].into())
        };
        state.comparison = Some(route(id));
        assert!(!state.run_facts(0).from_engine);
        let direct = json::parse_json(&state.model_entry_json(0)).unwrap();
        assert_eq!(s(&direct, &["meta", "sampled"]), "df-ap");

        for (extra, expected) in [
            (r#","temperature":0.7"#, "df-ap"),
            (r#","temperature":0.7,"gaudium_method":"df-ap""#, "df-ap"),
            (r#","temperature":0"#, "df-ap"),
            (r#","temperature":0.7,"gaudium_method":"0""#, "0"),
            // penalties and grammars keep the drafter: the parent picks each verified row
            (r#","temperature":0.7,"presence_penalty":0.5"#, "df-ap"),
            (
                r#","temperature":0.7,"response_format":{"type":"json_object"}"#,
                "df-ap",
            ),
            (r#","temperature":0,"response_format":{"type":"json_object"}"#, "df-ap"),
            (r#","temperature":0.7,"presence_penalty":0.5,"gaudium_method":"0""#, "0"),
            // so do log probabilities: each verified row is scored as it is picked
            (r#","temperature":0.7,"logprobs":true"#, "df-ap"),
            (r#","temperature":0.7,"logprobs":true,"gaudium_method":"df-ap""#, "df-ap"),
        ] {
            h.script("Hm.\n</think>\n\n{\"city\": \"Oslo\"}");
            let (status, reply) = h.chat(extra);
            assert_eq!(status, 200, "{extra}: {}", reply.dump());
            assert_eq!(s(&reply, &["gaudium", "method"]), expected, "{extra}");
            assert_eq!(s(&reply, &["gaudium", "engine_method"]), "scripted");
            let slot = h.state.slot.lock().unwrap();
            let request = json::parse_json(slot.last_request_json.as_deref().unwrap()).unwrap();
            let live = json::parse_json(slot.last_live_json.as_deref().unwrap()).unwrap();
            assert_eq!(s(&request, &["method"]), expected, "{extra}");
            assert_eq!(s(&live, &["record", "method"]), expected, "{extra}");
        }
    }

    /// `gaudium_method: "0"` runs a request of a model with a drafter without speculation: the server
    /// lists it among the selectable methods, accepts it, and hands the engine the opt-out; a method
    /// the engine does not run is still refused.
    #[test]
    fn method_off_runs_a_request_without_its_drafter() {
        let h = model_harness_with("tags", chat::TEST_TEMPLATE, None, None, |c| {
            let mut o = ModelRunOptions::default();
            o.draft_model = Some(PathBuf::from("/models/Target-DSpine-b16"));
            c.per_model = vec![("tags".into(), o)];
        });
        let hello = json::parse_json(&h.state.hello_json()).unwrap();
        let greedy = s(&hello, &["methods", "greedy"]).to_string();
        assert_ne!(greedy, "0", "a drafter is planned: {}", hello.dump());
        let list = |v: &JsonValue| -> Vec<String> {
            v.as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect()
        };
        let sel = list(at(&hello, &["methods", "selectable"]));
        assert_eq!(sel.first(), Some(&greedy));
        assert_eq!(sel.last().map(String::as_str), Some("0"));
        assert_eq!(list(at(&hello, &["engine_info", "selectable"])), sel);
        let eng = json::parse_json(&h.state.engine_status_json(false)).unwrap();
        assert_eq!(list(at(&eng, &["models", "0", "selectable"])), sel);

        h.script("t\n</think>\n\nplain={plain}");
        let (status, v) = h.chat(r#","temperature":0,"gaudium_method":"0""#);
        assert_eq!(status, 200, "{}", v.dump());
        assert_eq!(s(&v, &["choices", "0", "message", "content"]), "plain=true");
        h.script("t\n</think>\n\nplain={plain}");
        let (status, v) = h.chat(&format!(r#","temperature":0,"gaudium_method":"{greedy}""#));
        assert_eq!(status, 200, "{}", v.dump());
        assert_eq!(s(&v, &["choices", "0", "message", "content"]), "plain=false");
        let (status, v) = h.chat(r#","temperature":0,"gaudium_method":"df7p""#);
        assert_eq!(status, 400, "{}", v.dump());
    }

    /// Drafting Gemma 4 lanes take `gaudium_method: "0"`: each lane chooses for itself.
    #[test]
    fn gemma4_lanes_take_a_request_without_drafts() {
        let mut h = harness();
        let state = Arc::get_mut(&mut h.state).unwrap();
        state.models[0].spec.family = ModelFamily::Gemma4;
        state.models[0].lanes = 4;
        let id = state.models[0].id.clone();
        let opts = ModelRunOptions { draft_model: Some("test-dflash2".into()), ..Default::default() };
        state.cfg.per_model = vec![(id.clone(), opts)];
        let worker = direct::Route::Glimmer { h6: "unused".into(), profile: None, bytes: 1, beside: None };
        state.comparison = Some(direct::Comparison::Aliases([(id, worker)].into()));
        h.script("t\n</think>\n\nplain={plain}");
        let (status, v) = h.chat(r#","temperature":0,"gaudium_method":"0""#);
        assert_eq!(status, 200, "{}", v.dump());
        assert_eq!(s(&v, &["choices", "0", "message", "content"]), "plain=true");
    }

    /// Every generation of an image request with `n` choices runs with the request's tower inputs.
    #[test]
    fn every_choice_of_an_image_request_gets_its_images() {
        let h = vision_harness(4096, 4096);
        h.script("One {seed}.");
        h.script("Two {seed}.");
        let body = format!(
            r#"{{"n":2,"temperature":0.6,"seed":9,"messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"{}"}}}},{{"type":"text","text":"What is this?"}}]}}]}}"#,
            image_url(256, 256, 1)
        );
        let (status, text) = h.post("/v1/chat/completions", &body);
        assert_eq!(status, 200, "{text}");
        let v = json::parse_json(&text).unwrap();
        assert_eq!(s(&v, &["choices", "0", "message", "content"]), "One 9.");
        assert_eq!(s(&v, &["choices", "1", "message", "content"]), "Two 10.");
        let seen = h.images.lock().unwrap();
        let last_two = &seen[seen.len() - 2..];
        assert_eq!(last_two, &[vec![(16, 16, 256 * 1536)], vec![(16, 16, 256 * 1536)]]);
    }

    /// Two images and a video in one request, in the order of their parts; the video is written
    /// into the prompt as timed temporal patches.
    #[test]
    fn chat_video_frames_become_timed_patches_between_images() {
        let h = vision_harness(4096, 4096);
        h.script("ok");
        let frames: Vec<String> = (0..7)
            .map(|k| format!("\"{}\"", image_url(96, 64, k)))
            .collect();
        let body = format!(
            r#"{{"chat_template_kwargs":{{"add_vision_id":true}},"messages":[{{"role":"user","content":[
                {{"type":"image_url","image_url":{{"url":"{a}"}}}},
                {{"type":"video","video":{{"frames":[{f}],"fps":2}}}},
                {{"type":"text","text":"Compare."}},
                {{"type":"image","image":"{b}"}}]}}]}}"#,
            a = image_url(256, 256, 0),
            b = image_url(448, 320, 2),
            f = frames.join(","),
        );
        let (status, text) = h.post("/v1/chat/completions", &body.replace('\n', " "));
        assert_eq!(status, 200, "{text}");
        let prompt = h.last_prompt();
        let pads = "<|video_pad|>".repeat(6);
        let video: String = ["0.2", "1.2", "2.2", "3.0"]
            .iter()
            .map(|t| format!("<{t} seconds><|vision_start|>{pads}<|vision_end|>"))
            .collect();
        assert!(
            prompt.contains(&format!(
                "Video 1: {video}Compare.Picture 2: <|vision_start|>"
            )),
            "{prompt}"
        );
        assert!(prompt.contains("Picture 1: <|vision_start|><|image_pad|>"));
        assert_eq!(prompt.matches("<|image_pad|>").count(), 64 + 140);
        // the engine gets the inputs in prompt order: image, four temporal patches, image
        let got = h.images.lock().unwrap().last().unwrap().clone();
        let grids: Vec<(usize, usize)> = got.iter().map(|g| (g.0, g.1)).collect();
        assert_eq!(
            grids,
            vec![(16, 16), (4, 6), (4, 6), (4, 6), (4, 6), (20, 28)]
        );
        let v = json::parse_json(&text).unwrap();
        let vis = at(&v, &["gaudium", "vision"]);
        assert_eq!(
            ["images", "videos", "frames", "inputs", "tokens"].map(|k| at(vis, &[k]).as_u64().unwrap()),
            [2, 1, 7, 6, 64 + 24 + 140]
        );
    }

    /// The prompt size of a request with images comes from the files' headers, and is the size the
    /// request then runs with.
    #[test]
    fn count_tokens_counts_image_tokens_without_running() {
        let h = vision_harness(4096, 4096);
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"{}"}}}},{{"type":"text","text":"Hi"}}]}}]}}"#,
            image_url(448, 320, 1)
        );
        let (status, text) = h.post("/gaudium/count_tokens", &body);
        assert_eq!(status, 200, "{text}");
        let c = json::parse_json(&text).unwrap();
        assert_eq!(at(&c, &["image_tokens"]).as_u64(), Some(140));
        assert_eq!(at(&c, &["images"]).as_u64(), Some(1));
        let counted = at(&c, &["n_prompt_tokens"]).as_u64().unwrap();
        assert!(c.get("tokens").is_none());
        h.script("ok");
        let (status, text) = h.post("/v1/chat/completions", &body);
        assert_eq!(status, 200, "{text}");
        let v = json::parse_json(&text).unwrap();
        assert_eq!(at(&v, &["usage", "prompt_tokens"]).as_u64(), Some(counted));
        assert!(at(&v, &["gaudium"]).get("tokens").is_none());
        // on request: the prompt's ids from the count, the generated ids from the chat
        let with = body.replacen(
            '{',
            r#"{"return_tokens":true,"gaudium_return_tokens":true,"#,
            1,
        );
        let (_, text) = h.post("/gaudium/count_tokens", &with);
        let c = json::parse_json(&text).unwrap();
        let ids = at(&c, &["tokens"]).as_array().unwrap();
        assert_eq!(ids.len() as u64, counted);
        let pad = h.state.models[0]
            .tokenizer
            .token_id("<|image_pad|>")
            .unwrap() as i64;
        assert_eq!(ids.iter().filter(|t| t.as_i64() == Some(pad)).count(), 140);
        h.script("ok");
        let (_, text) = h.post("/v1/chat/completions", &with);
        let v = json::parse_json(&text).unwrap();
        assert_eq!(at(&v, &["gaudium", "tokens"]).as_array().unwrap().len(), 2);
    }

    /// What a request with media is refused for, before it takes the card.
    #[test]
    fn media_requests_are_refused_with_the_reason() {
        let h = vision_harness(4096, 100);
        let part = |p: &str| format!(r#"{{"messages":[{{"role":"user","content":[{p}]}}]}}"#);
        let broken_mp4 = r#"{"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAAIGZ0eXBpc29tAAAAAA=="}}"#;
        let cases = [
            (
                r#"{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}"#.to_string(),
                "image 1: only data: URLs are accepted",
            ),
            (
                r#"{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}"#.to_string(),
                "image 1: not an image this server decodes",
            ),
            (
                r#"{"type":"image_url","image_url":{}}"#.to_string(),
                "needs image_url.url",
            ),
            (
                r#"{"type":"video","video":{"frames":[]}}"#.to_string(),
                "at least one frame",
            ),
            (
                broken_mp4.to_string(),
                "video 1: MP4 truncated 'ftyp' box",
            ),
            (
                r#"{"type":"input_audio","input_audio":{"data":"AA==","format":"wav"}}"#.to_string(),
                "audio input is not supported",
            ),
        ];
        for (p, want) in &cases {
            let (status, text) = h.post("/v1/chat/completions", &part(p));
            assert_eq!(status, 400, "{p}: {text}");
            assert!(text.contains(want), "{p}: expected '{want}' in {text}");
        }
        // a decoder on the card changes nothing for a file that no decoder can open
        h.state.media.lock().unwrap().decoder_stands_in = true;
        let (status, text) = h.post("/v1/chat/completions", &part(broken_mp4));
        assert!(status == 400 && text.contains("video 1: MP4 truncated 'ftyp' box"), "{status} {text}");
        // nothing reached the engine
        assert!(h.prompts.lock().unwrap().is_empty());
        // a system message with an image is refused by the template itself
        let sys = format!(
            r#"{{"messages":[{{"role":"system","content":[{{"type":"image_url","image_url":{{"url":"{}"}}}}]}},{{"role":"user","content":"x"}}]}}"#,
            image_url(64, 64, 0)
        );
        let (status, text) = h.post("/v1/chat/completions", &sys);
        assert_eq!(status, 400);
        assert!(
            text.contains("System message cannot contain images"),
            "{text}"
        );
        // a model served without a tower says so
        let text_only = harness();
        let img = format!(
            r#"{{"type":"image_url","image_url":{{"url":"{}"}}}}"#,
            image_url(64, 64, 0)
        );
        let (status, text) = text_only.post("/v1/chat/completions", &part(&img));
        assert_eq!(status, 400);
        assert!(text.contains("takes no images or videos"), "{text}");
    }

    /// An H.264 file is decoded without a card, whatever `--vdec` says, and HEVC when the server allows
    /// it; a file that is damaged costs only its own request.
    #[test]
    fn a_video_file_is_decoded_without_a_card() {
        let h = vision_harness(1024, 512);
        let ask = |file: &[u8]| {
            let body = format!(
                r#"{{"messages":[{{"role":"user","content":[{{"type":"video_url","video_url":{{"url":"data:video/mp4;base64,{}"}}}},{{"type":"text","text":"What is it?"}}]}}]}}"#,
                crate::base64::encode(file)
            );
            h.post("/v1/chat/completions", &body)
        };
        let file = crate::media::soft::small_file([90, 60], false);
        h.script("grey");
        let (status, text) = ask(&file);
        assert!(status == 200 && text.contains("grey"), "{status} {text}");
        assert_eq!(h.images.lock().unwrap().last().unwrap().len(), 1);
        let mut bad = file.clone();
        let at = bad.len() - 800;
        bad[at..at + 400].fill(0xff);
        let (status, text) = ask(&bad);
        assert!(status == 400 && text.contains("video 1: "), "{status} {text}");
        h.script("still here");
        let (status, text) = ask(&file);
        assert!(status == 200 && text.contains("still here"), "{status} {text}");
        let hevc = crate::media::soft::small_file([90, 60], true);
        let (status, text) = ask(&hevc);
        assert!(status == 400 && text.contains("--vdec-cpu-hevc"), "{status} {text}");
        h.state.media.lock().unwrap().config.cpu_hevc = true;
        h.script("also grey");
        let (status, text) = ask(&hevc);
        assert!(status == 200 && text.contains("also grey"), "{status} {text}");
    }

    /// A chat may go on with a model that takes no images or no audio: what its earlier messages hold is
    /// replaced by a note, and only such a part in the last user message is refused.
    #[test]
    fn media_of_earlier_messages_does_not_block_a_model_that_takes_none() {
        let image = format!(r#"{{"type":"image_url","image_url":{{"url":"{}"}}}}"#, image_url(64, 64, 0));
        let video = r#"{"type":"video","video":{"frames":["data:4"]}}"#;
        let clip = r#"{"type":"input_audio","input_audio":{"data":"AA==","format":"wav"}}"#;
        let turn = |parts: &[&str]| format!(r#"{{"role":"user","content":[{},{{"type":"text","text":" look"}}]}}"#, parts.join(","));
        let body = |msgs: &[&str]| format!(r#"{{"messages":[{}]}}"#, msgs.join(","));
        let (answer, next) = (r#"{"role":"assistant","content":"ok"}"#, r#"{"role":"user","content":"And now?"}"#);
        let text_only = harness();
        for (part, why) in [(image.as_str(), "takes no images or videos"), (video, "takes no images or videos"), (clip, "audio input is not supported")] {
            let (status, text) = text_only.post("/v1/chat/completions", &body(&[&turn(&[&image]), answer, &turn(&[part])]));
            assert!(status == 400 && text.contains(why), "{status} {text}");
        }
        assert!(text_only.prompts.lock().unwrap().is_empty());
        text_only.script("ok");
        let history = body(&[&turn(&[&image, video, &image]), answer, &turn(&[clip]), answer, next]);
        let (status, text) = text_only.post("/v1/chat/completions", &history);
        assert_eq!(status, 200, "{text}");
        let prompt = text_only.last_prompt();
        for note in [
            "[Image 1 is not shown: this model takes no images.][Video 1 is not shown: this model takes no videos.][Image 2 is not shown: this model takes no images.] look",
            "[Audio clip 1 is not heard: this model takes no audio.] look",
        ] {
            assert!(prompt.contains(note), "{prompt}");
        }
        let ig = ignored_of(&json::parse_json(&text).unwrap());
        assert!(ig.len() == 4 && ig[0].starts_with("image 1 (left out: ") && ig[3].starts_with("audio clip 1 (left out: "), "{ig:?}");
        // a model with images but no audio keeps the image and loses the clip
        let sees = vision_harness(256, 100);
        sees.script("ok");
        let (status, text) = sees.post("/v1/chat/completions", &body(&[&turn(&[&image, clip]), answer, next]));
        assert_eq!(status, 200, "{text}");
        assert_eq!(sees.images.lock().unwrap().last().unwrap().len(), 1);
        let ig = ignored_of(&json::parse_json(&text).unwrap());
        assert!(ig.len() == 1 && ig[0].starts_with("audio clip 1 (left out: "), "{ig:?}");
    }

    /// An image too large for the server never blocks the conversation that holds it: it is resized,
    /// or left out with a note to the model and to the client, on this turn and on the next ones.
    #[test]
    fn an_oversized_image_does_not_block_the_conversation() {
        // a tower of 256 patches and 100 image tokens per request
        let h = vision_harness(256, 100);
        let turn = |url: &str| {
            format!(
                r#"{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"{url}"}}}},{{"type":"text","text":"look"}}]}}"#
            )
        };
        let answer = r#"{"role":"assistant","content":"ok"}"#;
        let ask = |msgs: &[String]| {
            h.script("ok");
            let (status, text) = h.post("/v1/chat/completions", &format!(r#"{{"messages":[{}]}}"#, msgs.join(",")));
            assert_eq!(status, 200, "{text}");
            text
        };
        // larger than the tower: resized, nothing left out
        let big = turn(&image_url(1288, 728, 0));
        let v = ask(std::slice::from_ref(&big));
        assert!(ignored_of(&json::parse_json(&v).unwrap()).is_empty(), "{v}");
        // the next image does not fit beside it: the older one is left out
        let two = [big.clone(), answer.to_string(), turn(&image_url(900, 900, 1))];
        let v = ask(&two);
        let ig = ignored_of(&json::parse_json(&v).unwrap());
        assert!(ig.len() == 1 && ig[0].starts_with("image 1 (left out: "), "{ig:?}");
        // a canvas beyond the decode limit, alone and then with a plain turn after it
        let mut huge = b"BM".to_vec();
        huge.resize(14, 0);
        huge[10] = 54;
        huge.extend(40u32.to_le_bytes());
        huge.extend(20_000i32.to_le_bytes());
        huge.extend(20_000i32.to_le_bytes());
        huge.extend(1u16.to_le_bytes());
        huge.extend(24u16.to_le_bytes());
        huge.resize(54, 0);
        let huge = turn(&format!("data:image/bmp;base64,{}", crate::vision::media::base64_encode(&huge)));
        let next = r#"{"role":"user","content":"continue"}"#.to_string();
        for msgs in [vec![huge.clone()], vec![huge, answer.to_string(), next]] {
            let v = ask(&msgs);
            let ig = ignored_of(&json::parse_json(&v).unwrap());
            assert!(ig.len() == 1 && ig[0].contains("larger than the limit"), "{ig:?}");
        }
    }

    /// `/v1/messages`: image blocks of a user turn and of a tool result reach the tower.
    #[test]
    fn messages_api_images_reach_the_engine() {
        let h = vision_harness(4096, 4096);
        h.script("Seen.");
        let data = image_url(256, 256, 3);
        let b64 = data.split_once(',').unwrap().1;
        let body = format!(
            r#"{{"model":"vl","max_tokens":64,"messages":[
                {{"role":"user","content":[{{"type":"text","text":"Look: "}},{{"type":"image","source":{{"type":"base64","media_type":"image/x-portable-pixmap","data":"{b64}"}}}}]}},
                {{"role":"assistant","content":[{{"type":"tool_use","id":"toolu_1","name":"shot","input":{{}}}}]}},
                {{"role":"user","content":[{{"type":"tool_result","tool_use_id":"toolu_1","content":[{{"type":"text","text":"screen:"}},{{"type":"image","source":{{"type":"base64","media_type":"image/x-portable-pixmap","data":"{b64}"}}}}]}}]}}]}}"#
        );
        let (status, text) = h.post("/v1/messages", &body.replace('\n', " "));
        assert_eq!(status, 200, "{text}");
        let prompt = h.last_prompt();
        assert_eq!(prompt.matches("<|image_pad|>").count(), 128);
        assert!(prompt.contains("Look: <|vision_start|>"), "{prompt}");
        assert!(
            prompt.contains("<tool_response>\nscreen:<|vision_start|>"),
            "{prompt}"
        );
        assert_eq!(h.images.lock().unwrap().last().unwrap().len(), 2);
        // a URL source is a remote image: refused
        let remote = r#"{"model":"vl","max_tokens":8,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"https://example.com/x.png"}}]}]}"#;
        let (status, text) = h.post("/v1/messages", remote);
        assert_eq!(status, 400);
        assert!(text.contains("only data: URLs are accepted"), "{text}");
        // the count endpoint sees the same prompt
        let (status, text) = h.post("/v1/messages/count_tokens", &body.replace('\n', " "));
        assert_eq!(status, 200, "{text}");
        assert!(
            at(&json::parse_json(&text).unwrap(), &["input_tokens"])
                .as_u64()
                .unwrap()
                > 128
        );
    }

    /// `/props` and the model list say what the model takes.
    #[test]
    fn props_report_the_modalities_truthfully() {
        let h = vision_harness(4096, 2048);
        let p = json::parse_json(&h.state.props_json(0, false)).unwrap();
        assert_eq!(at(&p, &["modalities", "vision"]).as_bool(), Some(true));
        assert_eq!(at(&p, &["modalities", "video"]).as_bool(), Some(true));
        assert_eq!(at(&p, &["vision", "max_patches"]).as_u64(), Some(4096));
        assert_eq!(at(&p, &["vision", "max_tokens"]).as_u64(), Some(2048));
        assert_eq!(at(&p, &["vision", "max_pixels"]).as_u64(), Some(1_048_576));
        assert_eq!(
            at(&p, &["vision", "video", "max_frames"]).as_u64(),
            Some(768)
        );
        assert!(h.state.hello_json().contains("\"vision\":true"));
        assert_eq!(
            listed_input_modalities(&h),
            ["text", "file", "image", "video"]
        );
        let text_only = harness();
        let p = json::parse_json(&text_only.state.props_json(0, false)).unwrap();
        assert_eq!(at(&p, &["modalities", "vision"]).as_bool(), Some(false));
        assert_eq!(at(&p, &["modalities", "video"]).as_bool(), Some(false));
        assert!(matches!(at(&p, &["vision"]), JsonValue::Null));
        assert!(text_only.state.hello_json().contains("\"vision\":false"));
        assert_eq!(listed_input_modalities(&text_only), ["text", "file"]);
    }

    /// The `architecture.input_modalities` of the first model in `GET /v1/models`.
    fn listed_input_modalities(h: &Harness) -> Vec<String> {
        let (status, body) = h.get("/v1/models");
        assert_eq!(status, 200, "{body}");
        let v = json::parse_json(&body).unwrap();
        match at(&v, &["data", "0", "architecture", "input_modalities"]) {
            JsonValue::Array(a) => a.iter().map(|m| m.as_str().unwrap().to_string()).collect(),
            other => panic!("input_modalities is not a list: {}", other.dump()),
        }
    }

    /// Several Direct lanes of a dense Qwen3 draft in one step of one width: they take it from the widths
    /// the server plans for one lane, also with a drafter of longer blocks. Without it in the user's own
    /// list the load refuses, and lookup rows are refused by name.
    #[test]
    fn several_direct_qwen3_lanes_draft_without_a_width_from_the_user() {
        let dir = std::env::temp_dir().join(format!("gaudium-lanes-width-{}", std::process::id()));
        let drafter = dir.join("T-DSpine-b16");
        std::fs::create_dir_all(&drafter).unwrap();
        std::fs::write(dir.join("config.json"), crate::vision::test_util::QWEN38_27B_CONFIG).unwrap();
        std::fs::write(drafter.join("config.json"), crate::engine::qwen3::spec::dspine_tests::DSPINE_27B).unwrap();
        crate::engine::shared::drafts::dspine::write_test_headers(&drafter, None, None);
        let plan = |lanes: u32, asked: &[u64]| {
            let mut cfg = harness().state.cfg.clone();
            let own = ModelRunOptions {
                draft_model: Some(drafter.clone()),
                direct_family: Some(ModelFamily::Qwen35Dense),
                parallel: Some(lanes.into()),
                ..ModelRunOptions::default()
            };
            (cfg.per_model, cfg.draft_k) = (vec![("a".into(), own)], asked.to_vec());
            let (mut q, _) = engine_config_of(&cfg, "a", &dir, 8192);
            assert_eq!(q.lanes, u64::from(lanes));
            let (h6, profile, bytes) = (PathBuf::new(), None, 0);
            if lanes > 1 { direct::Route::Q3Batch { h6, profile, bytes, beside: None } } else { direct::Route::DSpine { h6, profile, bytes, images: false } }.configure(&mut q);
            q
        };
        let widths = |q: &crate::engine::EngineConfig| q.spec.as_ref().unwrap().draft_k.clone();
        assert_eq!(widths(&plan(1, &[])), [7, 15]);
        for asked in [&[][..], &[7], &[7, 15]] {
            assert_eq!(widths(&plan(4, asked)), [7], "{asked:?}");
        }
        let other = plan(4, &[15]);
        assert_eq!(widths(&other), [15]);
        let why = crate::engine::qwen3::direct::serving_bytes(&other, false).unwrap_err();
        assert!(why.contains("proposes 7 tokens a step, not [15]"), "{why}");
        // the checks of a server start, one after another
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            use direct::DirectAliases;
            let h6 = dir.join("h6");
            std::fs::write(&h6, b"h6").unwrap();
            let ids = ["a".to_string()];
            let start = |lanes: u64, drafter: &Path, vision: bool| {
                let mut cfg = harness().state.cfg.clone();
                cfg.vision = vision;
                cfg.models = vec![ModelSpecEntry { id: "a".into(), dir: dir.clone() }];
                cfg.per_model = vec![("a".into(), ModelRunOptions { draft_model: Some(drafter.into()), parallel: Some(lanes), max_ctx: Some(lanes * 8192), ..Default::default() })];
                let one = || Some(DirectAliases { ids: &ids, h6: h6.clone(), profile: None });
                let owners = [one(), None, None, None, None, None];
                direct::prepare(&mut cfg, owners.each_ref().map(Option::as_ref))?;
                crate::server::check_draft_k_target(&cfg)?;
                direct::routes_of(&cfg, owners, None, None, false)?["a"].check_memory("a", Some(96 << 30))
            };
            let flash = dir.join("T-DFlash2");
            std::fs::create_dir_all(&flash).unwrap();
            std::fs::write(flash.join("config.json"), r#"{
              "architectures": ["DFlash2DraftModel"], "is_causal": true,
              "hidden_size": 5120, "vocab_size": 248320, "num_hidden_layers": 5, "intermediate_size": 17408,
              "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "rms_norm_eps": 1e-06,
              "rope_theta": 10000000, "sliding_window": 2048,
              "dflash_config": {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": 248070,
                "selector_rank": 256, "selector_top_k": 16, "target_layer_ids": [5, 19, 33, 47, 61]}
            }"#).unwrap();
            crate::engine::shared::drafts::dflash2::write_test_headers(&flash, None, None);
            for lanes in [1, 2, 4, 8] {
                for (name, own) in [("DSpine", &drafter), ("DFlash2", &flash)] {
                    assert_eq!(start(lanes, own, false), Ok(()), "{lanes} lanes with {name}");
                }
            }
            // images and a drafter together
            std::fs::write(dir.join("preprocessor_config.json"), crate::vision::test_util::QWEN38_27B_PREPROCESSOR).unwrap();
            assert_eq!(start(4, &drafter, true), Ok(()));
            let e = start(9, &drafter, false).unwrap_err();
            assert!(e.contains("up to 8 with a drafter"), "{e}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A Direct server never silently drops drafter steering or step options no Direct engine takes, across
    /// one or several aliases of one or two families and beside an image pipeline: it refuses them, the
    /// server's and an alias's own (`--draft-lookup <id=L>`), before anything is measured.
    #[test]
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn a_server_refuses_steering_no_direct_engine_takes_before_it_measures() {
        use crate::engine::fp8_graph::WeightPrecision;
        use crate::engine::step_opts::GdnVerify;
        use direct::DirectAliases;
        let dir = std::env::temp_dir().join(format!("gaudium-direct-srv-steer-{}", std::process::id()));
        let drafter = dir.join("T-DSpine-b16");
        let g4_dir = dir.join("g4");
        let img_dir = dir.join("img");
        let h6 = dir.join("h6");
        std::fs::create_dir_all(&drafter).unwrap();
        std::fs::create_dir_all(&g4_dir).unwrap();
        std::fs::create_dir_all(&img_dir).unwrap();
        std::fs::write(&h6, b"h6").unwrap();
        std::fs::write(dir.join("config.json"), crate::vision::test_util::QWEN38_27B_CONFIG).unwrap();
        std::fs::write(drafter.join("config.json"), crate::engine::qwen3::spec::dspine_tests::DSPINE_27B).unwrap();
        crate::engine::shared::drafts::dspine::write_test_headers(&drafter, None, None);
        let gemma = crate::engine::gemma4::tests::b31_config()
            .replacen(r#""vocab_size""#, r#""max_position_embeddings": 262144, "vocab_size""#, 1);
        std::fs::write(g4_dir.join("config.json"), gemma).unwrap();
        std::fs::write(img_dir.join("model_index.json"), r#"{"_class_name":"QwenImagePipeline"}"#).unwrap();

        let ids = ["a".to_string()];
        let two_ids = ["a".to_string(), "b".to_string()];
        let b_ids = ["b".to_string()];
        let make_cfg = |lanes: u64, precision: WeightPrecision| {
            let mut cfg = harness().state.cfg.clone();
            cfg.vision = false;
            cfg.parallel = lanes;
            cfg.models = vec![ModelSpecEntry { id: "a".into(), dir: dir.clone() }];
            cfg.per_model = vec![(
                "a".into(),
                ModelRunOptions {
                    draft_model: Some(drafter.clone()),
                    precision: Some(precision),
                    parallel: Some(lanes),
                    max_ctx: Some(lanes * 8192),
                    ..Default::default()
                },
            )];
            cfg
        };
        // (what a start does up to its routes: the scales of an FP8 alias are due, and never measured here)
        let start = |cfg: &mut ServerConfig, owners: [Option<DirectAliases<'_>>; 6]| {
            direct::prepare(cfg, owners.each_ref().map(Option::as_ref))?;
            direct::measure_first_unpreflighted(cfg, &owners, [None, None], &|_, _| Ok(None), &|_, _, _, _| panic!("measured"))?;
            direct::routes_of(cfg, owners, None, None, false).map(drop)
        };
        let check_q3 = |cfg: &mut ServerConfig| {
            start(cfg, [Some(DirectAliases { ids: &ids, h6: h6.clone(), profile: None }), None, None, None, None, None])
        };

        // 1. Single-model Direct Qwen3 DSpine with `--parallel 2 --draft-block 8 --draft-lookup 4`
        // (and 1-lane, and `--draft-lookup 4` alone, and `gdn_verify = Mme` without `asked`) is
        // refused ahead of calibration and route planning.
        for lanes in [1u64, 2] {
            for precision in [WeightPrecision::Bf16, WeightPrecision::Fp8] {
                for (label, flag, mutate) in [
                    (
                        "block+lookup",
                        "--draft-block",
                        (|c: &mut ServerConfig| {
                            c.draft_step.draft_block = Some(8);
                            c.draft_step.draft_lookup = Some(4);
                        }) as fn(&mut ServerConfig),
                    ),
                    (
                        "lookup only",
                        "--draft-lookup",
                        |c| c.draft_step.draft_lookup = Some(4),
                    ),
                    (
                        "gdn_verify enum without asked",
                        "--gdn-verify",
                        |c| {
                            c.draft_step.gdn_verify = GdnVerify::Mme;
                            assert!(!c.draft_step.gdn_verify_asked);
                        },
                    ),
                ] {
                    let mut cfg = make_cfg(lanes, precision);
                    mutate(&mut cfg);
                    let owners = [Some(DirectAliases { ids: &ids, h6: h6.clone(), profile: None }), None, None, None, None, None];
                    let e = start(&mut cfg, owners).unwrap_err();
                    assert!(e.contains(flag), "lanes={lanes} {precision:?} {label}: {e}");
                }
            }
        }

        // 2. Two actually bound Direct Qwen3 DSpine aliases (`models = ["a", "b"]`, both live) with `--parallel 2 --draft-block 8 --draft-lookup 4` (and `--draft-lookup 4`
        // alone) must refuse global steering before calibration and route planning because no owner
        // in the server can honour it.
        for precision in [WeightPrecision::Bf16, WeightPrecision::Fp8] {
            for (label, flag, block, lookup) in [
                ("two bound Q3 block+lookup", "--draft-block", Some(8), Some(4)),
                ("two bound Q3 lookup only", "--draft-lookup", None, Some(4)),
            ] {
                let mut cfg = make_cfg(2, precision);
                cfg.models.push(ModelSpecEntry { id: "b".into(), dir: dir.clone() });
                cfg.per_model.push((
                    "b".into(),
                    ModelRunOptions {
                        draft_model: Some(drafter.clone()),
                        precision: Some(precision),
                        parallel: Some(2),
                        max_ctx: Some(16_384),
                        ..Default::default()
                    },
                ));
                cfg.draft_step.draft_block = block;
                cfg.draft_step.draft_lookup = lookup;
                let owners = [Some(DirectAliases { ids: &two_ids, h6: h6.clone(), profile: None }), None, None, None, None, None];
                let e = start(&mut cfg, owners).unwrap_err();
                assert!(e.contains(flag), "{precision:?} {label}: {e}");
            }
        }
        // Two bound Direct Qwen3 aliases: opting out both aliases (`a=0`, `b=0`) passes; opting
        // out only `a=0` still refuses `b`.
        {
            let mut cfg = make_cfg(2, WeightPrecision::Bf16);
            cfg.models.push(ModelSpecEntry { id: "b".into(), dir: dir.clone() });
            cfg.per_model.push((
                "b".into(),
                ModelRunOptions {
                    draft_model: Some(drafter.clone()),
                    precision: Some(WeightPrecision::Bf16),
                    parallel: Some(2),
                    max_ctx: Some(16_384),
                    ..Default::default()
                },
            ));
            cfg.draft_step.draft_lookup = Some(4);
            cfg.per_model[0].1.draft_lookup = Some(0);
            let owners = [Some(DirectAliases { ids: &two_ids, h6: h6.clone(), profile: None }), None, None, None, None, None];
            let err = start(&mut cfg, owners.clone()).unwrap_err();
            assert!(err.contains("Direct alias b") && err.contains("--draft-lookup"), "{err}");

            cfg.per_model[1].1.draft_lookup = Some(0);
            start(&mut cfg, owners).unwrap();
        }

        // 3. Two bound Direct aliases of different families (Qwen3 + Gemma 4) and Direct + image
        // alias refuse global steering.
        {
            let mut cfg = make_cfg(2, WeightPrecision::Bf16);
            cfg.models.push(ModelSpecEntry { id: "b".into(), dir: g4_dir.clone() });
            cfg.per_model.push((
                "b".into(),
                ModelRunOptions {
                    precision: Some(WeightPrecision::Bf16),
                    parallel: Some(2),
                    max_ctx: Some(8192),
                    ..Default::default()
                },
            ));
            cfg.draft_step.draft_block = Some(8);
            cfg.draft_step.draft_lookup = Some(4);
            let owners = [
                Some(DirectAliases { ids: &ids, h6: h6.clone(), profile: None }),
                None,
                None,
                Some(DirectAliases { ids: &b_ids, h6: h6.clone(), profile: None }),
                None,
                None,
            ];
            let e = start(&mut cfg, owners).unwrap_err();
            assert!(e.contains("--draft-block"), "q3+g4: {e}");
        }
        {
            let mut cfg = make_cfg(2, WeightPrecision::Bf16);
            cfg.models.push(ModelSpecEntry { id: "img".into(), dir: img_dir.clone() });
            cfg.draft_step.draft_block = Some(8);
            cfg.draft_step.draft_lookup = Some(4);
            let owners = [Some(DirectAliases { ids: &ids, h6: h6.clone(), profile: None }), None, None, None, None, None];
            let e = start(&mut cfg, owners).unwrap_err();
            assert!(e.contains("--draft-block"), "q3+img: {e}");
        }

        // 4. Single-model `--parallel 2 --draft-lookup 4 --draft-lookup a=0` honours explicit opt-out.
        {
            let mut cfg = make_cfg(2, WeightPrecision::Bf16);
            cfg.draft_step.draft_lookup = Some(4);
            cfg.per_model[0].1.draft_lookup = Some(0);
            check_q3(&mut cfg).unwrap();
        }

        // 5. Single-model Direct Gemma 4 K=0 also refuses server-wide steering flags.
        {
            let mut cfg = harness().state.cfg.clone();
            cfg.vision = false;
            cfg.models = vec![ModelSpecEntry { id: "a".into(), dir: g4_dir.clone() }];
            cfg.per_model = vec![(
                "a".into(),
                ModelRunOptions {
                    precision: Some(WeightPrecision::Bf16),
                    parallel: Some(2),
                    max_ctx: Some(8192),
                    ..Default::default()
                },
            )];
            cfg.draft_step.draft_block = Some(8);
            cfg.draft_step.draft_lookup = Some(4);
            let owners = [None, None, None, Some(DirectAliases { ids: &ids, h6: h6.clone(), profile: None }), None, None];
            let e = start(&mut cfg, owners).unwrap_err();
            assert!(e.contains("--draft-block"), "g4: {e}");
        }

        // 6. An alias's own rows are refused as the server's are.
        {
            let mut cfg = make_cfg(2, WeightPrecision::Bf16);
            cfg.per_model[0].1.draft_lookup = Some(4);
            let err = check_q3(&mut cfg).unwrap_err();
            assert!(err.contains("--draft-lookup"), "own lookup=4: {err}");
        }

        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The checks of a server start take the lanes and the drafters that the engine takes, and no other:
    /// both are asked for the same loads. (The server once refused what the engine had learned.)
    #[test]
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn a_server_starts_with_the_lanes_and_drafters_its_engines_take() {
        use crate::engine::{gemma4::direct as g4, moe::tests::QWEN36_MOE_CONFIG, qwen3::direct as q3};
        use direct::DirectAliases;
        let dir = std::env::temp_dir().join(format!("gaudium-start-{}", std::process::id()));
        let (h6, flash) = (dir.join("h6"), dir.join("T-DFlash2"));
        fs::create_dir_all(&flash).unwrap();
        fs::write(&h6, b"h6").unwrap();
        fs::write(flash.join("config.json"), r#"{
          "architectures": ["DFlash2DraftModel"], "is_causal": false,
          "hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 6, "intermediate_size": 6144,
          "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "rms_norm_eps": 1e-06,
          "rope_theta": 10000000, "sliding_window": 2048, "use_sliding_window": true,
          "dflash_config": {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": 248077,
            "selector_rank": 256, "selector_top_k": 16, "target_layer_ids": [1, 6, 11, 16, 22, 27, 32, 37]}
        }"#).unwrap();
        crate::engine::shared::drafts::dflash2::write_test_headers(&flash, None, None);
        let gemma = crate::engine::gemma4::tests::b31_config().replacen(r#""vocab_size""#, r#""max_position_embeddings": 262144, "vocab_size""#, 1);
        // (the BF16 checkpoint, which needs no table of scales)
        let routed = QWEN36_MOE_CONFIG.replacen(r#""quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]},"#, "", 1);
        assert!(!routed.contains("quantization"));
        let ids = ["a".to_string()];
        // (the family's place among the owners, its checkpoint, a drafter, and the lanes it takes of these)
        let asked = [1, 2, 3, 4, 5, 6, 7, 8, 9, 16];
        // (a start keeps the refusal of a load without room beside its model)
        let refused = |route| match route { direct::Route::Refused(why) => Err(why), _ => Ok(()) };
        let loads = [
            ("Qwen3.6 with DFlash2", 0, routed.as_str(), Some(&flash), &asked[..8]),
            ("Qwen3.6", 0, routed.as_str(), None, &asked[..8]),
            ("Qwen3.8", 0, crate::vision::test_util::QWEN38_27B_CONFIG, None, &asked[..]),
            ("Gemma 4", 3, gemma.as_str(), None, &asked[..]),
        ];
        for (name, place, config, drafter, takes) in loads {
            fs::write(dir.join("config.json"), config).unwrap();
            // (16 lanes of the 31B in BF16 have no room for more)
            let each = if place == 3 { 4096 } else { 8192 };
            for lanes in asked {
                let mut cfg = harness().state.cfg.clone();
                cfg.models = vec![ModelSpecEntry { id: "a".into(), dir: dir.clone() }];
                cfg.per_model = vec![("a".into(), ModelRunOptions { precision: Some(crate::engine::fp8_graph::WeightPrecision::Bf16), draft_model: drafter.cloned(), parallel: Some(lanes), max_ctx: Some(lanes * each), ..Default::default() })];
                let owners = std::array::from_fn(|i| (i == place).then(|| DirectAliases { ids: &ids, h6: h6.clone(), profile: None }));
                let start = direct::prepare(&mut cfg, owners.each_ref().map(Option::as_ref)).and_then(|()| direct::routes_of(&cfg, owners, None, None, false)).and_then(|mut routes| routes.remove("a").ok_or_else(|| "a start without a route".to_string()).and_then(refused));
                let (plan, _) = engine_config_of(&cfg, "a", &dir, each);
                let engine = match (place, lanes) {
                    (0, 1) => q3::serving_bytes(&plan, false).map(|_| ()),
                    (0, _) => q3::serving_lanes(&plan, false).map(|_| ()),
                    (_, 1) => g4::serving_bytes(&plan, false).map(|_| ()),
                    _ => g4::serving_lanes(&plan, false).map(|_| ()),
                };
                assert_eq!((start.is_ok(), engine.is_ok()), (takes.contains(&lanes), takes.contains(&lanes)), "{name}, {lanes} lanes: the server {start:?}, the engine {engine:?}");
            }
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Which served models get a vision tower, and what a load of them is configured with.
    #[test]
    fn vision_tower_follows_the_checkpoint_the_drafter_and_the_options() {
        let dir = std::env::temp_dir().join(format!("gaudium-vis-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            crate::vision::test_util::QWEN38_27B_CONFIG,
        )
        .unwrap();
        std::fs::write(
            dir.join("preprocessor_config.json"),
            crate::vision::test_util::QWEN38_27B_PREPROCESSOR,
        )
        .unwrap();
        std::fs::write(
            dir.join("video_preprocessor_config.json"),
            crate::vision::test_util::QWEN38_27B_VIDEO_PREPROCESSOR,
        )
        .unwrap();
        let opt = |f: &dyn Fn(&mut ModelRunOptions)| {
            let mut o = ModelRunOptions::default();
            f(&mut o);
            o
        };
        let mut cfg = ServerConfig {
            dfusion: None,
            host: "127.0.0.1".into(),
            port: 0,
            models: Vec::new(),
            kernels_dir: PathBuf::from("/kernels"),
            ui_dir: None,
            max_ctx: 262_144,
            cache_dir: None,
            no_cache: false,
            lazy: true,
            mock_engine: None,
            idle_park_secs: 0,
            queue_config: None,
            card_queue: None,
            api_key: None,
            a2ui: false,
            ghost_drafts: false,
            a2ui_prompt: None,
            verbose: false,
            debug_endpoints: false,
            xray: false,
            per_model: vec![
                (
                    "ds".into(),
                    opt(&|o| o.draft_model = Some(PathBuf::from("/m/T-DSpine-b16"))),
                ),
                ("mtp".into(), opt(&|o| o.own_mtp = true)),
                (
                    "block".into(),
                    opt(&|o| o.draft_model = Some(PathBuf::from("/m/T-DFlash2"))),
                ),
                ("off".into(), opt(&|o| o.vision_patches = Some(0))),
                ("big".into(), opt(&|o| o.vision_patches = Some(8192))),
                ("odd".into(), opt(&|o| o.vision_patches = Some(4098))),
                ("tiny".into(), opt(&|o| o.vision_patches = Some(64))),
            ],
            draft_k: Vec::new(),
            draft_tokens: None,
            draft_step: crate::engine::step_opts::StepOpts::default(),
            vision: true,
            vision_max_patches: DEFAULT_VISION_MAX_PATCHES,
            vision_max_tokens: DEFAULT_VISION_MAX_TOKENS,
            vision_host: false,
            vision_host_mb: 0,
            audio_max_tokens: 0,
            prefix_slots: 0,
            prefix_cache_asked: false,
            mcp_proxy: ProxyOptions::default(),
            pdf: crate::pdf::Limits::default(),
            tls_cert: None,
            tls_key: None,
            tls_http: crate::core::listener::PlainHttpMode::LsHttpRedirect,
            hsts_max_age: crate::server::DEFAULT_HSTS_MAX_AGE,
            http_head: Default::default(),
            max_choices: crate::server::choices::DEFAULT_MAX_CHOICES,
            ple_tier: None,
            cache_ram_bytes: Some(0),
            parallel: 1,
            profile: Vec::new(),
            response_store: ResponseStoreLimits::default(),
            files: Default::default(),
            batches: Default::default(),
            turn_prefill: false,
            vdec: crate::media::VdecConfig::default(),
            loop_guard: crate::server::loop_guard::Config::default(),
            embed_batch: crate::engine::embed::DEFAULT_EMBED_BATCH,
            pooling: None,
            embeddings: false,
            switch_hold_secs: 0,
            exit_on_card_fault: None,
        };
        // plain decode and the drafters that passed the vision suite on this (dense) family: the
        // server-wide tower
        let card = crate::decisions::VisDevice::VisCard;
        let host = crate::decisions::VisDevice::VisHost;
        for id in ["plain", "ds", "mtp", "block"] {
            assert_eq!(
                vision_plan_of(&cfg, id, &dir, 262_144),
                Some((4096, 16_384, card)),
                "{id}"
            );
        }
        // the model's own setting wins over the server's
        assert_eq!(vision_plan_of(&cfg, "off", &dir, 262_144), None);
        assert_eq!(
            vision_plan_of(&cfg, "big", &dir, 262_144),
            Some((8192, 16_384, card))
        );
        // the image tokens of a request never exceed the served context
        assert_eq!(
            vision_plan_of(&cfg, "plain", &dir, 4096),
            Some((4096, 4096 - 128, card))
        );
        // The Direct load keeps the image budget without requesting any graph builds.
        let (q, _) = engine_config_of(&cfg, "ds", &dir, 262_144);
        assert_eq!((q.vision_max_patches, q.vision_max_tokens), (4096, 16_384));
        assert!(q.vision_precompile.is_empty());
        let (q, _) = engine_config_of(&cfg, "mtp", &dir, 262_144);
        assert_eq!((q.vision_max_patches, q.vision_max_tokens), (4096, 16_384));
        // what requests may carry
        let serve = vision_serve_of(&cfg, "ds", &dir, 262_144).unwrap().unwrap();
        assert_eq!(
            (serve.max_patches, serve.spec.max_pixels),
            (4096, 1_048_576)
        );
        assert!(serve.spec.video.is_some());
        assert!(vision_serve_of(&cfg, "off", &dir, 262_144)
            .unwrap()
            .is_none());
        // a tower that cannot be loaded is a configuration error at start-up
        assert!(vision_serve_of(&cfg, "odd", &dir, 262_144)
            .unwrap_err()
            .contains("multiple of 4"));
        assert!(vision_serve_of(&cfg, "tiny", &dir, 262_144)
            .unwrap_err()
            .contains("smallest image"));
        // --no-vision: no tower unless the model asks for one itself
        cfg.vision = false;
        assert_eq!(vision_plan_of(&cfg, "plain", &dir, 262_144), None);
        assert_eq!(
            vision_plan_of(&cfg, "big", &dir, 262_144),
            Some((8192, 16_384, card))
        );
        // host-vision per model: native patch cap (65536), no card tower
        cfg.per_model.push((
            "host_auto".into(),
            opt(&|o| o.vision_device = Some(host)),
        ));
        cfg.per_model.push((
            "host_cap".into(),
            opt(&|o| {
                o.vision_device = Some(host);
                o.vision_patches = Some(8192);
            }),
        ));
        assert_eq!(
            vision_plan_of(&cfg, "host_auto", &dir, 262_144),
            Some((65_536, 16_384, host))
        );
        assert_eq!(
            vision_plan_of(&cfg, "host_cap", &dir, 262_144),
            Some((8192, 16_384, host))
        );
        let (qh, _) = engine_config_of(&cfg, "host_auto", &dir, 262_144);
        assert_eq!(qh.vision_device, host);
        assert_eq!(qh.vision_max_patches, 65_536);
        assert!(qh.vision_precompile.is_empty());
        let serve_h = vision_serve_of(&cfg, "host_auto", &dir, 262_144)
            .unwrap()
            .unwrap();
        assert!(serve_h.host_vision);
        assert_eq!(serve_h.max_patches, 65_536);
        // A host budget too small for any image leaves the image out and says why
        cfg.vision_host_mb = 1;
        let serve_tight = vision_serve_of(&cfg, "host_cap", &dir, 262_144)
            .unwrap()
            .unwrap();
        assert_eq!(serve_tight.host_budget_bytes, 1 << 20);
        let left = crate::vision::media::RequestMedia::prepare(
            &[crate::vision::media::MediaRef::Image(image_url(32, 32, 0).into())],
            &serve_tight,
            true,
        )
        .unwrap();
        assert_eq!(left.counts().inputs, 0);
        let req_err = left.left_out().collect::<String>();
        assert!(
            req_err.contains("host vision budget") && req_err.contains("1.0 MiB"),
            "{req_err}"
        );
        cfg.vision_host_mb = 0;
        // the mixture-of-experts family keeps the tower with its own MTP head and in plain decode
        cfg.vision = true;
        let moe = std::fs::read_to_string(dir.join("config.json"))
            .unwrap()
            .replacen("\"qwen3_5_text\"", "\"qwen3_5_moe_text\"", 1);
        std::fs::write(dir.join("config.json"), moe).unwrap();
        assert_eq!(
            crate::vision::model_with_tower(&dir).map(|s| s.family),
            Some(crate::model_spec::ModelFamily::Qwen35Moe)
        );
        assert_eq!(
            vision_plan_of(&cfg, "mtp", &dir, 262_144),
            Some((4096, 16_384, card))
        );
        assert_eq!(
            vision_plan_of(&cfg, "plain", &dir, 262_144),
            Some((4096, 16_384, card))
        );
        // a checkpoint without a tower, or a missing one, has none
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type": "qwen3", "hidden_size": 4096}"#,
        )
        .unwrap();
        cfg.vision = true;
        assert_eq!(vision_plan_of(&cfg, "plain", &dir, 262_144), None);
        assert_eq!(
            vision_plan_of(&cfg, "plain", Path::new("/nonexistent"), 262_144),
            None
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `--max-ctx` / `--model-ctx` is the total of a model's `--parallel` slots: it is split once, and
    /// the engine is planned with the per-slot context and the slot count, never divided again.
    #[test]
    fn the_context_budget_is_split_once_over_the_parallel_slots() {
        let dir = std::env::temp_dir().join(format!("gaudium-ctx-split-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            crate::vision::test_util::QWEN38_27B_CONFIG,
        )
        .unwrap();
        let opt = |f: &dyn Fn(&mut ModelRunOptions)| {
            let mut o = ModelRunOptions::default();
            f(&mut o);
            o
        };
        let cfg = ServerConfig {
            dfusion: None,
            host: "127.0.0.1".into(),
            port: 0,
            models: Vec::new(),
            kernels_dir: PathBuf::from("/kernels"),
            ui_dir: None,
            max_ctx: 524_288,
            cache_dir: None,
            no_cache: false,
            lazy: true,
            mock_engine: None,
            idle_park_secs: 0,
            queue_config: None,
            card_queue: None,
            api_key: None,
            a2ui: false,
            ghost_drafts: false,
            a2ui_prompt: None,
            verbose: false,
            debug_endpoints: false,
            xray: false,
            per_model: vec![
                ("own".into(), opt(&|o| o.max_ctx = Some(65_536))),
                ("solo".into(), opt(&|o| o.parallel = Some(1))),
                (
                    "uneven".into(),
                    opt(&|o| {
                        o.max_ctx = Some(100_000);
                        o.parallel = Some(3)
                    }),
                ),
            ],
            draft_k: Vec::new(),
            draft_tokens: None,
            draft_step: crate::engine::step_opts::StepOpts::default(),
            vision: true,
            vision_max_patches: DEFAULT_VISION_MAX_PATCHES,
            vision_max_tokens: DEFAULT_VISION_MAX_TOKENS,
            vision_host: false,
            vision_host_mb: 0,
            audio_max_tokens: 0,
            prefix_slots: 0,
            prefix_cache_asked: false,
            mcp_proxy: ProxyOptions::default(),
            pdf: crate::pdf::Limits::default(),
            tls_cert: None,
            tls_key: None,
            tls_http: crate::core::listener::PlainHttpMode::LsHttpRedirect,
            hsts_max_age: crate::server::DEFAULT_HSTS_MAX_AGE,
            http_head: Default::default(),
            max_choices: crate::server::choices::DEFAULT_MAX_CHOICES,
            ple_tier: None,
            cache_ram_bytes: Some(0),
            parallel: 4,
            profile: Vec::new(),
            response_store: ResponseStoreLimits::default(),
            files: Default::default(),
            turn_prefill: false,
            vdec: crate::media::VdecConfig::default(),
            loop_guard: crate::server::loop_guard::Config::default(),
            embed_batch: crate::engine::embed::DEFAULT_EMBED_BATCH,
            pooling: None,
            embeddings: false,
            switch_hold_secs: 0,
            exit_on_card_fault: None,
            batches: Default::default(),
        };
        // (id, total, slots, per slot): the server-wide budget over four slots, a model's own
        // total over the server's four slots, one slot keeping the whole server budget, and an
        // uneven split rounded down to whole chunks
        for (id, total, slots, per) in [
            ("plain", 524_288, 4, 131_072),
            ("own", 65_536, 4, 16_384),
            ("solo", 524_288, 1, 524_288),
            ("uneven", 100_000, 3, 32_768),
        ] {
            let budget = crate::server::ctx_budget::CtxBudget::of(&cfg, id);
            assert_eq!((budget.total, budget.slots), (total, slots), "{id}");
            let served = served_max_ctx(&cfg, id, &dir);
            assert_eq!(served, per, "{id}");
            assert!(served * slots <= total, "{id}: the slots exceed the budget");
            // the engine plans that context per lane: nothing divides it again
            let (engine, _) = engine_config_of(&cfg, id, &dir, served);
            assert_eq!(engine.max_ctx, per, "{id}");
            assert_eq!(served_max_ctx(&cfg, id, &dir), served, "{id}: the split is stable");
        }

        // The divisor is the lanes the model really gets, one resolution for every route: a model
        // that serves its four lanes splits the budget; one that falls back to one lane (Gemma 4
        // with a DSpine drafter, which has no batched steps there) keeps all of it; a Direct alias
        // serves the lanes asked (its route refuses what it cannot run), one lane keeping the whole
        // budget. An alias without a route stops at 16 lanes, and gives each its share of all.
        let mut cfg = cfg;
        let draft = dir.join("plain-drafter");
        let g4 = dir.join("g4");
        std::fs::create_dir_all(&g4).unwrap();
        std::fs::write(g4.join("config.json"), crate::engine::gemma4::tests::b31_config()).unwrap();
        cfg.models = ["lanes", "fallback", "most", "direct1", "direct4", "direct32"]
            .iter()
            .map(|id| ModelSpecEntry {
                id: (*id).into(),
                dir: if matches!(*id, "fallback" | "most" | "direct32") { g4.clone() } else { dir.clone() },
            })
            .collect();
        cfg.per_model = vec![
            ("lanes".into(), ModelRunOptions::default()),
            ("fallback".into(), opt(&|o| o.draft_model = Some(draft.clone()))),
            (
                "direct1".into(),
                opt(&|o| {
                    o.direct_family = Some(ModelFamily::Qwen35Dense);
                    o.parallel = Some(1)
                }),
            ),
            (
                "direct4".into(),
                opt(&|o| {
                    o.direct_family = Some(ModelFamily::Qwen35Dense);
                    o.draft_model = Some(draft.clone())
                }),
            ),
            ("most".into(), opt(&|o| o.parallel = Some(32))),
            (
                "direct32".into(),
                opt(&|o| {
                    o.direct_family = Some(ModelFamily::Gemma4);
                    o.parallel = Some(32)
                }),
            ),
        ];
        for (id, lanes, per) in [
            ("lanes", 4, 131_072),
            ("fallback", 1, 524_288),
            ("most", 16, 32_768),
            ("direct1", 1, 524_288),
            ("direct4", 4, 131_072),
            ("direct32", 32, 16_384),
        ] {
            let mdir = &cfg.models.iter().find(|m| m.id == id).unwrap().dir;
            let spec = ModelText::open(mdir).unwrap().spec().unwrap();
            let budget = crate::server::ctx_budget::CtxBudget::of(&cfg, id);
            assert_eq!((budget.total, budget.slots), (524_288, lanes), "{id}");
            let served = served_max_ctx(&cfg, id, mdir);
            assert_eq!(served, crate::engine::clamp_ctx_to_model(per, mdir, crate::engine::rope::RopeScaling::Auto), "{id}: admission and the advertised context");
            let (engine, _) = engine_config_of(&cfg, id, mdir, served);
            assert_eq!(engine.max_ctx, served, "{id}: the memory plan");
            // (the route of "direct4" refuses its drafter)
            if id != "direct4" {
                assert_eq!(served_lanes(&cfg, id, &spec).0 as u64, lanes, "{id}: the lanes served");
                assert_eq!(engine.lanes, lanes, "{id}: the engine starts that many lanes");
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // ------------------------------------------------------------------------------------------------
    // The MCP proxy route and the HTTPS listener, through the server's connection handler
    // ------------------------------------------------------------------------------------------------


    #[test]
    fn audio_clips_reach_the_engine_as_the_processors_runs() {
        let h = media_harness(4096, 16384, Some(audio_serve()));
        let (_, props) = h.get("/props");
        let props = json::parse_json(&props).unwrap();
        assert_eq!(at(&props, &["modalities", "audio"]).as_bool(), Some(true));
        assert_eq!(at(&props, &["audio", "max_clip_tokens"]).as_u64(), Some(100));
        let (_, models) = h.get("/v1/models");
        assert!(models.contains("\"input_modalities\":[\"text\",\"file\",\"image\",\"video\",\"audio\"]"), "{models}");
        // 3.5 s at 16 kHz: 88 soft tokens
        let b64 = audio_in::tests::b64(&audio_in::tests::wav(56_000, 16_000));
        let body = |parts: &str| format!(r#"{{"messages":[{{"role":"user","content":[{parts},{{"type":"text","text":"What is said?"}}]}}],"max_tokens":4}}"#);
        let one = format!(r#"{{"type":"input_audio","input_audio":{{"data":"{b64}","format":"wav"}}}}"#);
        let (status, text) = h.post("/gaudium/count_tokens", &body(&one));
        assert_eq!(status, 200, "{text}");
        let c = json::parse_json(&text).unwrap();
        assert_eq!(at(&c, &["audio_clips"]).as_u64(), Some(1));
        assert_eq!(at(&c, &["audio_tokens"]).as_u64(), Some(88));
        h.replies.lock().unwrap().push_back("It says hello.".into());
        let (status, text) = h.post("/v1/chat/completions", &body(&one));
        assert_eq!(status, 200, "{text}");
        let prompt = h.prompts.lock().unwrap().last().cloned().unwrap();
        let run = format!("<|audio>{}<audio|>", "<|audio|>".repeat(88));
        assert!(prompt.contains(&format!("{run}What is said?")), "{prompt}");
        // the engine got the clip's features
        let seen = h.images.lock().unwrap().last().cloned().unwrap();
        assert_eq!(seen, vec![(1, 88, 349 * 128)]);
        // two clips are more than the 100 audio tokens this model takes a request
        let (status, text) = h.post("/v1/chat/completions", &body(&format!("{one},{one}")));
        assert_eq!(status, 400);
        assert!(text.contains("176") && text.contains("100"), "{text}");
        // 5 s is 125 soft tokens: refused with both lengths, and the conversation that keeps it goes on
        let long = audio_in::tests::b64(&audio_in::tests::wav(80_000, 16_000));
        let long = format!(r#"{{"role":"user","content":[{{"type":"input_audio","input_audio":{{"data":"{long}","format":"wav"}}}},{{"type":"text","text":"And here?"}}]}}"#);
        let (status, text) = h.post("/v1/chat/completions", &format!(r#"{{"messages":[{long}],"max_tokens":4}}"#));
        assert_eq!(status, 400);
        assert!(text.contains("5.00 s (125 soft tokens)") && text.contains("4.00 s (100 soft tokens)"), "{text}");
        let next = r#"{"role":"user","content":"continue"}"#;
        let answer = r#"{"role":"assistant","content":"ok"}"#;
        for msgs in [format!("{long},{next}"), format!("{long},{answer},{next}")] {
            h.script("ok");
            let (status, text) = h.post("/v1/chat/completions", &format!(r#"{{"messages":[{msgs}],"max_tokens":4}}"#));
            assert_eq!(status, 200, "{text}");
            let ig = ignored_of(&json::parse_json(&text).unwrap());
            assert!(ig.len() == 1 && ig[0].starts_with("audio clip 1 (left out: ") && ig[0].contains("5.00 s"), "{ig:?}");
            let prompt = h.last_prompt();
            assert!(prompt.contains("[Audio clip 1 is not heard: it is too long") && !prompt.contains("<|audio|>"), "{prompt}");
        }
        // a format other than WAV
        let mp3 = r#"{"type":"input_audio","input_audio":{"data":"AA==","format":"mp3"}}"#;
        let (status, text) = h.post("/v1/chat/completions", &body(mp3));
        assert_eq!(status, 400);
        assert!(text.contains("WAV"), "{text}");
        // once the conversation repeats what cannot be read, clips and images alike, it goes on without them
        let bad = format!(r#"{{"role":"user","content":[{mp3},{{"type":"image_url","image_url":{{"url":"https://x/y.png"}}}},{{"type":"image_url","image_url":{{"url":"data:image/png;base64,aGVsbG8="}}}},{{"type":"text","text":"And here?"}}]}}"#);
        assert_eq!(h.post("/v1/chat/completions", &format!(r#"{{"messages":[{bad}],"max_tokens":4}}"#)).0, 400);
        h.script("ok");
        let (status, text) = h.post("/v1/chat/completions", &format!(r#"{{"messages":[{bad},{answer},{next}],"max_tokens":4}}"#));
        assert_eq!(status, 200, "{text}");
        let ig = ignored_of(&json::parse_json(&text).unwrap());
        let part = |name: &str| ig.iter().any(|i| i.starts_with(&format!("{name} (left out: ")));
        assert!(ig.len() == 3 && part("audio clip 1") && part("image 1") && part("image 2"), "{ig:?}");
        let prompt = h.last_prompt();
        assert_eq!(prompt.matches("this server could not read it.]").count(), 3, "{prompt}");
        // the Messages API's audio block and the Responses API's input_audio part
        h.replies.lock().unwrap().push_back("Hello.".into());
        let msg = format!(r#"{{"model":"vl","max_tokens":4,"messages":[{{"role":"user","content":[{{"type":"audio","source":{{"type":"base64","media_type":"audio/wav","data":"{b64}"}}}},{{"type":"text","text":"What is said?"}}]}}]}}"#);
        let (status, text) = h.post("/v1/messages", &msg);
        assert_eq!(status, 200, "{text}");
        assert!(h.prompts.lock().unwrap().last().unwrap().contains(&run));
        h.replies.lock().unwrap().push_back("Hello.".into());
        let resp = format!(r#"{{"model":"vl","max_output_tokens":4,"input":[{{"role":"user","content":[{{"type":"input_audio","input_audio":{{"data":"{b64}","format":"wav"}}}},{{"type":"input_text","text":"What is said?"}}]}}]}}"#);
        let (status, text) = h.post("/v1/responses", &resp);
        assert_eq!(status, 200, "{text}");
        assert!(h.prompts.lock().unwrap().last().unwrap().contains(&run));
    }



    #[test]
    fn media_lane_replies_survive_an_unread_backlog() {
        let h = media_harness(4096, 16384, Some(audio_serve()));
        let vs = crate::vision::test_util::qwen38_vision_spec();
        let mut image = crate::vision::PreparedImage::sized((32, 32), 32, 32, &vs);
        image.pixels = vec![0; image.n_patches() * image.row_len];
        let clip = crate::audio::features(&[0.0; 1600]).unwrap();
        let expected = [
            vec![(image.grid_h, image.grid_w, image.pixels.len())],
            vec![(1, clip.tokens, clip.mel.len())],
        ];
        let replies = ["a".repeat(256), "b".repeat(256)];
        for reply in &replies {
            h.script(reply);
        }
        let job = |id, images, audio| LaneJob {
            id,
            prompt: vec![1, 2, 3],
            params: GenParams { max_new: 256, ..Default::default() },
            images,
            audio,
            cancel: Arc::new(AtomicBool::new(false)),
            out: Box::new(|_| unreachable!()),
        };
        let jobs = vec![job(1, Some(vec![image]), None), job(2, None, Some(vec![clip]))];
        let mut feed = join_lanes(&h.state, 0, jobs, None, &|| false).unwrap();
        // After admission, leave both generations unread until their senders have finished.
        wait_until("lane session blocked on the reader", || h.state.lanes.sessions() == 0);
        for (i, text) in replies.iter().enumerate() {
            assert!(matches!(feed.recv(), Some((r, LaneOut::Started { .. })) if r == i));
            let ids = h.state.models[0].tokenizer.encode(text, true);
            assert_eq!(ids.len(), 256);
            for &id in &ids {
                assert!(matches!(feed.recv(), Some((r, LaneOut::Token(t))) if r == i && t == id));
            }
            let Some((r, LaneOut::Done(done))) = feed.recv() else { panic!("missing reply") };
            assert_eq!(r, i);
            assert_eq!(done.report.unwrap().generated_tokens, ids);
            assert_eq!(done.vision.map(|v| v.images), (i == 0).then_some(1));
        }
        assert!(feed.recv().is_none());
        assert_eq!(*h.images.lock().unwrap(), expected);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn qwen_image_switch_waits_for_the_last_chat_and_clears_resident_state() {
        let h = harness();
        let s = &h.state;
        let _op = s.card_op.lock().unwrap();
        s.slot.lock().unwrap().active_requests = 1;
        assert!(s.park_locked(false, "switch", true).is_err());
        assert!(s.slot.lock().unwrap().engine.is_some());
        s.slot.lock().unwrap().active_requests = 0;
        s.park_locked(false, "switch", true).unwrap();
        let slot = s.slot.lock().unwrap();
        assert!(slot.engine.is_none() && slot.prefix.is_none());
        assert_eq!(slot.lifecycle, Lifecycle::Parked);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn qwen_image_rejects_decoder_and_multi_card_settings_before_loading() {
        let mut cfg = harness().state.cfg.clone();
        let id = String::from("image");
        cfg.models = vec![ModelSpecEntry { id: id.clone(), dir: "missing".into() }];
        for opts in [
            ModelRunOptions { cards: Some("auto".into()), ..Default::default() },
            ModelRunOptions { nemochonk_transport: Some(Default::default()), ..Default::default() },
            ModelRunOptions { indexer_kv_dtype: Some(crate::decisions::KvDtype::KvFp8), ..Default::default() },
        ] {
            cfg.per_model = vec![(id.clone(), opts)];
            let error = images::Service::new(cfg.clone(), false).err().unwrap();
            assert!(error.contains("supports only image precision and parallelism"), "{error}");
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn qwen_image_paired_http_admission_cancel_and_reuse() {
        use crate::engine::fp8_graph::WeightPrecision::{Bf16, Fp8};
        use crate::engine::qwen_image::host::{Event::*, Probe};
        const PATH: &str = "/v1/images/generations";
        let mut h = harness();
        let mut cfg = h.state.cfg.clone();
        cfg.kernels_dir = "flow".into();
        cfg.parallel = 1;
        cfg.models.clear();
        cfg.per_model.clear();
        for (id, precision) in [("base", Bf16), ("turbo", Fp8)] {
            cfg.models.push(ModelSpecEntry {
                id: id.into(),
                dir: id.into(),
            });
            let mut opts = ModelRunOptions::default();
            opts.parallel = Some(2);
            opts.precision = Some(precision);
            cfg.per_model.push((id.into(), opts));
        }
        let probe = Probe::default();
        Arc::get_mut(&mut h.state).unwrap().images =
            Some(images::Service::scripted(cfg, probe.clone()));
        let images = h.state.images.as_ref().unwrap();
        let read = |mut client: TcpStream, seed: u64, total: usize| {
            let mut raw = vec![];
            client.read_to_end(&mut raw).unwrap();
            let (status, _, body) = split_response(&raw);
            assert_eq!(status, 200, "{body}");
            let steps = body
                .lines()
                .filter(|line| line.contains("image.progress"))
                .collect::<Vec<_>>();
            assert_eq!(steps.len(), total, "{body}");
            for (i, line) in steps.iter().enumerate() {
                assert!(line.contains(&format!(r#""step":{},"steps":{total}"#, i + 1)));
            }
            let payload = crate::base64::encode(&seed.to_le_bytes());
            assert!(
                body.contains(&format!(r#""b64_json":"{payload}""#)),
                "{body}"
            );
            assert_eq!(body.matches("[DONE]").count(), 1);
        };
        for (id, precision, steps) in [("base", "bf16", [3, 5]), ("turbo", "fp8", [8, 8])] {
            let (status, meta) = h.get(&format!("/v1/models/{id}"));
            assert_eq!(status, 200);
            for field in [
                r#""pair_qkv":true"#,
                r#""pair_mlp":true"#,
                r#""parallel":2"#,
            ] {
                assert!(meta.contains(field), "{meta}");
            }
            assert!(meta.contains(&format!(r#""precision":"{precision}""#)));
            let body = |i: usize, seed: u64, count: usize| {
                let size = ["208x160", "336x208"][i];
                let prompt = ["red", "a long blue ribbon"][i];
                format!(
                    r#"{{"model":"{id}","prompt":"{prompt}","seed":{seed},"size":"{size}","steps":{count},"stream":true}}"#
                )
            };
            for interrupt in [true, false] {
                probe.interrupt.store(interrupt, Ordering::Release);
                let second_pair = interrupt.then(|| probe.watch_second_pair());
                let seed = if interrupt { 40 } else { 70 };
                // Hold the real turn gate until both handlers join, independently
                // of thread start time or the short collection window.
                h.state.turns.set_gate(true);
                let mut left = send_raw(&h.state, PATH, &body(0, seed, steps[0]));
                wait_until("first image ticket", || images.waiting(id) == 1);
                let right = send_raw(&h.state, PATH, &body(1, seed + 1, steps[1]));
                wait_until("second image ticket", || images.waiting(id) == 2);
                assert_eq!(h.post(PATH, &body(0, 99, 1)).0, 400);
                assert_eq!(h.post(PATH, &body(0, 99, steps[0])).0, 503);
                h.state.turns.set_gate(false);
                let pair = |step| Pair(step, [130, 273], true, true);
                if let Some(second_pair) = second_pair {
                    // Read proof of the first step before timing an already running batch.
                    // The scripted worker keeps the channel only for this batch, so an
                    // early exit is distinguishable from a projection that never arrives.
                    read_until_count(&mut left, &mut Vec::new(), "image.progress", 1);
                    let event = second_pair.recv_timeout(Duration::from_secs(5)).unwrap_or_else(|why| {
                        panic!("second paired projection ({why}): {:?}", probe.events.lock().unwrap())
                    });
                    assert_eq!(event, pair(1), "projection trace: {:?}", probe.events.lock().unwrap());
                    let slots = h.get("/slots").1;
                    assert_eq!(slots.matches(r#""step":1,"#).count(), 2, "{slots}");
                    drop(left);
                } else {
                    read(left, seed, steps[0]);
                }
                read(right, seed + 1, steps[1]);
                wait_until("release image slots", || images.slots() == "[]");
                let trace = std::mem::take(&mut *probe.events.lock().unwrap());
                let mut expected = vec![];
                if interrupt {
                    expected.push(Open(id.into()));
                }
                for step in 0..steps[1] {
                    let both = step < if interrupt { 2 } else { steps[0] };
                    if both {
                        expected.push(pair(step));
                    }
                    let shared = both && !(interrupt && step == 1);
                    if shared {
                        expected.push(Lane(0, 0, step, true));
                    }
                    expected.push(Lane(1, usize::from(both), step, shared));
                }
                assert_eq!(trace, expected);
                // Each request has one terminal line of its own, whatever its neighbour did.
                let ended = |seed: u64| {
                    let key = format!("model=\"{id}\" size=");
                    let lines = images::ENDINGS.lock().unwrap();
                    let mine = lines
                        .iter()
                        .filter(|l| l.contains(&key) && l.contains(&format!(" seed={seed} ")))
                        .cloned()
                        .collect::<Vec<_>>();
                    assert_eq!(mine.len(), 1, "{lines:?}");
                    mine[0].split_once(" steps=").unwrap().1.to_owned()
                };
                let whole = |n: usize| format!("{n}/{n} ended=complete");
                assert_eq!(ended(seed + 1), whole(steps[1]));
                if interrupt {
                    assert_eq!(ended(seed), format!("1/{} ended=client-cancelled", steps[0]));
                } else {
                    assert_eq!(ended(seed), whole(steps[0]));
                }
                assert!(images.resident() && !images.closed());
            }
        }
        assert!(images.unload().unwrap());
    }

    /// A lane whose observation cannot be published, or whose projection cannot be released, fails its
    /// group, also when its client leaves or the server is asked to end at that moment. Without the
    /// error the same two reasons stop a lane and nothing else, and its healthy neighbour goes on.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn qwen_image_failure_and_stop_of_a_lane_are_told_apart() {
        use crate::engine::qwen_image::host::{Event::Open, Hold::{self, *}, Probe};
        static DOWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum By {
            Nothing,
            Client,
            Shutdown,
        }
        const PATH: &str = "/v1/images/generations";
        let mut h = harness();
        let mut cfg = h.state.cfg.clone();
        cfg.kernels_dir = "flow".into();
        cfg.per_model.clear();
        cfg.models = vec![ModelSpecEntry { id: "observed".into(), dir: "observed".into() }];
        let opts = ModelRunOptions { parallel: Some(2), ..Default::default() };
        cfg.per_model.push(("observed".into(), opts));
        let probe = Probe::default();
        let mut service = images::Service::scripted(cfg, probe.clone());
        service.shutdown_by(|| DOWN.load(Ordering::Acquire));
        Arc::get_mut(&mut h.state).unwrap().images = Some(service);
        let images = h.state.images.as_ref().unwrap();
        let body = |seed: u64| {
            format!(r#"{{"model":"observed","prompt":"red","seed":{seed},"size":"208x160","steps":3,"stream":true}}"#)
        };
        let ended = |seed: u64| {
            let key = format!("model=\"observed\" size=208x160 seed={seed} ");
            wait_until("terminal line", || images::ENDINGS.lock().unwrap().iter().any(|l| l.contains(&key)));
            let lines = images::ENDINGS.lock().unwrap();
            let mine: Vec<_> = lines.iter().filter(|l| l.contains(&key)).collect();
            assert_eq!(mine.len(), 1, "{lines:?}");
            mine[0].split_once(" steps=").unwrap().1.to_owned()
        };
        let read = |mut client: TcpStream| {
            let mut raw = vec![];
            client.read_to_end(&mut raw).unwrap();
            split_response(&raw).2
        };
        let mut resident = false;
        let cases: [(Hold, By, bool, &str, &str); 10] = [
            (SecondStep, By::Nothing, true, "1/3 ended=error", "1/3 ended=error"),
            (SecondStep, By::Client, true, "1/3 ended=error", "1/3 ended=error"),
            (SecondStep, By::Shutdown, true, "1/3 ended=error", "1/3 ended=error"),
            (SecondStep, By::Client, false, "2/3 ended=client-cancelled", "3/3 ended=complete"),
            (SecondStep, By::Shutdown, false, "2/3 ended=shutdown", "1/3 ended=shutdown"),
            (Prompt, By::Client, false, "0/3 ended=client-cancelled", "3/3 ended=complete"),
            (Prompt, By::Shutdown, false, "0/3 ended=shutdown", "0/3 ended=shutdown"),
            (Prompt, By::Nothing, true, "0/3 ended=error", "0/3 ended=error"),
            (Prompt, By::Client, true, "0/3 ended=error", "0/3 ended=error"),
            (Prompt, By::Shutdown, true, "0/3 ended=error", "0/3 ended=error"),
        ];
        for (n, (at, by, fault, left, right)) in cases
        .into_iter()
        .enumerate()
        {
            let seed = 500 + 10 * n as u64;
            let reached = probe.hold(at, by != By::Nothing, fault);
            h.state.turns.set_gate(true);
            let first = send_raw(&h.state, PATH, &body(seed));
            wait_until("first image ticket", || images.waiting("observed") == 1);
            let second = send_raw(&h.state, PATH, &body(seed + 1));
            wait_until("second image ticket", || images.waiting("observed") == 2);
            h.state.turns.set_gate(false);
            reached.recv_timeout(Duration::from_secs(10)).unwrap();
            let first = match by {
                By::Client => {
                    drop(first);
                    None
                }
                By::Shutdown => {
                    DOWN.store(true, Ordering::Release);
                    Some(first)
                }
                By::Nothing => Some(first),
            };
            let case = format!("{at:?} {by:?} fault={fault}");
            assert_eq!((ended(seed).as_str(), ended(seed + 1).as_str()), (left, right), "{case}");
            for (client, how) in [(first, left), (Some(second), right)] {
                let Some(client) = client else { continue };
                let reply = read(client);
                let whole = how.ends_with("complete");
                assert_eq!(reply.contains("b64_json"), whole, "{case}: {reply}");
                assert_eq!(reply.contains("image generation failed"), !whole, "{case}: {reply}");
            }
            wait_until("release image slots", || images.slots() == "[]");
            DOWN.store(false, Ordering::Release);
            // A failed group closes its worker, and the next one opens another. A stop keeps it.
            let opens = probe.events.lock().unwrap().drain(..).filter(|e| matches!(e, Open(_))).count();
            assert_eq!(opens, usize::from(!resident), "{case}");
            resident = !fault;
            wait_until("worker after the group", || images.resident() == resident);
            assert!(!images.closed(), "{case}");
        }
        assert_eq!(images.unload().unwrap(), resident);
    }
}
