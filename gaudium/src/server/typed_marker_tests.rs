//! Media markers typed as text, over real sockets: in every place a request can hold one they are
//! the ids of ordinary text, and the attachments next to them keep their own rows.
use super::*;
use crate::server::typed_markers::Markers;
use crate::vision::ImageProcessor;

/// The word whose ids a marker's must take the place of.
const WORD: &str = "ZQZ";

/// A family as its chat template writes it: role opening and end, and one text per medium.
struct Family {
    name: &'static str,
    open: &'static str,
    head: &'static str,
    end: &'static str,
    /// An image, a video, a clip (empty: the family takes none).
    media: [&'static str; 3],
    /// What stands around an image's pad in the prompt, and the pad.
    image: [&'static str; 3],
    more: &'static [&'static str],
}

const GEMMA4: Family = Family {
    name: "gemma4",
    open: "<|turn>",
    head: "\\n",
    end: "<turn|>\\n",
    media: ["<|image|>", "<|video|>", "<|audio|>"],
    image: ["<|image>", "<|image|>", "<image|>"],
    more: &["<|turn>", "<turn|>", "<|audio>", "<audio|>", "<|tool>"],
};
const GLIMMER: Family = Family {
    name: "glimmer",
    open: "<|start|>",
    head: "<|message|>",
    end: "<|eot|>",
    media: ["<|patch|>", "<|video|>", ""],
    image: ["<|image_start|>", "<|patch|>", "<|image_end|>"],
    more: &["<|start|>", "<|message|>", "<|eot|>", "<|image|>", "<|vid_start|>", "<|vid_end|>", "<|vid_frame_separator|>"],
};
const QWEN38: Family = Family {
    name: "qwen3.8",
    open: "<|im_start|>",
    head: "\\n",
    end: "<|im_end|>\\n",
    media: [
        "<|vision_start|><|image_pad|><|vision_end|>",
        "<|vision_start|><|video_pad|><|vision_end|>",
        "",
    ],
    image: ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"],
    more: &["<|im_start|>", "<|im_end|>", "<|video_pad|>", "<|vision_pad|>", "<|audio_pad|>"],
};

impl Family {
    fn template(&self) -> String {
        let [image, video, audio] = self.media;
        let Self { open, head, end, .. } = self;
        format!(
            "{{%- if tools %}}{{{{- '{open}system{head}' ~ (tools | tojson) ~ '{end}' }}}}{{%- endif %}}
{{%- for m in messages %}}
    {{{{- '{open}' ~ m.role ~ '{head}' }}}}
    {{%- if m.content is string %}}{{{{- m.content | trim }}}}
    {{%- elif m.content %}}
        {{%- for p in m.content %}}
            {{%- if p.type == 'image' %}}{{{{- '{image}' }}}}
            {{%- elif p.type == 'video' %}}{{{{- '{video}' }}}}
            {{%- elif p.type == 'audio' %}}{{{{- '{audio}' }}}}
            {{%- else %}}{{{{- p.text }}}}{{%- endif %}}
        {{%- endfor %}}
    {{%- endif %}}
    {{%- for c in m.tool_calls or [] %}}
        {{{{- c.function.name ~ (c.function.arguments | tojson) }}}}
    {{%- endfor %}}
    {{{{- '{end}' }}}}
{{%- endfor %}}
{{%- if add_generation_prompt %}}{{{{- '{open}assistant{head}' }}}}{{%- endif %}}"
        )
    }

    /// A server of this family with images, and clips where it takes them.
    fn harness(&self) -> Harness {
        let audio = (!self.media[2].is_empty()).then(|| audio_in::AudioServe {
            budget: crate::engine::gemma4::audio::AudioBudget::new(750, 750).unwrap(),
            dims: audio_in::tests::e4b_dims(),
        });
        let mut h = media_harness(4096, 16384, audio);
        let mut tokens: Vec<(&str, bool)> = Vec::new();
        for &t in self.image.iter().chain(self.more).chain(self.media[1..].iter().filter(|t| t.matches("<|").count() == 1)) {
            if !tokens.contains(&(t, true)) {
                tokens.push((t, true));
            }
        }
        let tok = Arc::new(crate::tokenizer::test_tokenizer(&tokens));
        let m = &mut Arc::get_mut(&mut h.state).unwrap().models[0];
        let (chat, _) = ChatTemplate::from_parts(&self.template(), None).unwrap();
        (m.format, m.chat) = (chat.format.clone(), Some(chat));
        let v = &mut m.vision.as_mut().unwrap().spec;
        let id = |t: &str| tok.token_id(t).unwrap();
        v.vision_start_id = id(self.image[0]);
        v.image_token_id = id(self.image[1]);
        v.vision_end_id = id(self.image[2]);
        v.video_token_id = tok.token_id(self.media[1]).or(tok.token_id("<|video_pad|>")).unwrap();
        v.image_block = self.media[0].to_string();
        v.image_text = if self.media[0] == self.image[1] { self.image.concat() } else { String::new() };
        if self.name == "glimmer" {
            v.processor = ImageProcessor::Glimmer;
        }
        m.tokenizer = tok;
        h
    }
}

/// The segment protocol's model with an image tower.
fn qwen4_harness() -> Harness {
    let mut h = media_harness(4096, 16384, None);
    let m = &mut Arc::get_mut(&mut h.state).unwrap().models[0];
    let mut q = qwen4_model();
    q.vision = m.vision.take();
    q.id = "vl".into();
    *m = q;
    h
}

/// Requests with `word` in each place that holds text, as `(place, body)`. `word` is JSON-safe.
fn requests(word: &str, clip: bool) -> Vec<(String, String)> {
    let image = format!(r#"{{"type":"image_url","image_url":{{"url":"{}"}}}}"#, image_url(64, 64, 1));
    let wav = audio_in::tests::b64(&audio_in::tests::wav(16_000, 16_000));
    let sound = format!(r#"{{"type":"input_audio","input_audio":{{"data":"{wav}","format":"wav"}}}}"#);
    let user = |parts: &str| format!(r#"{{"role":"user","content":[{parts}]}}"#);
    let text = |t: &str| format!(r#"{{"type":"text","text":"{t}"}}"#);
    let typed = text(&format!("See {word} and {word}{word} here."));
    let call = |args: &str| {
        format!(
            r#"{{"role":"user","content":"Read it."}},{{"role":"assistant","content":"","tool_calls":[{{"id":"c1","type":"function","function":{{"name":"read","arguments":{}}}}}]}}"#,
            json::quote_json(args)
        )
    };
    let tools = |name: &str, about: &str| {
        format!(r#","tools":[{{"type":"function","function":{{"name":"read","description":"Reads {about}.","parameters":{{"type":"object","properties":{{"{name}":{{"type":"string"}}}}}}}}}}]"#)
    };
    let mut all = vec![
        ("alone", format!(r#"{{"role":"user","content":"What is {word}?"}}"#), String::new()),
        ("at both ends", format!(r#"{{"role":"user","content":"{word} or {word}"}}"#), String::new()),
        ("before an image", user(&format!("{typed},{image}")), String::new()),
        ("behind an image", user(&format!("{image},{typed}")), String::new()),
        ("between two images", user(&format!("{image},{typed},{image}")), String::new()),
        ("system", format!(r#"{{"role":"system","content":"Mind {word}."}},{{"role":"user","content":"Hi"}}"#), String::new()),
        (
            "an earlier turn, and an image now",
            format!(r#"{{"role":"user","content":"What is {word}?"}},{{"role":"assistant","content":"{word} is a marker."}},{}"#, user(&format!("{image},{}", text("And this?")))),
            String::new(),
        ),
        (
            "a tool result, an image in front",
            format!(r#"{},{},{{"role":"tool","tool_call_id":"c1","content":"const PAD = '{word}';"}}"#, user(&image), call("{}")),
            tools("path", "a file"),
        ),
        ("tool definitions", r#"{"role":"user","content":"Hi"}"#.into(), tools(word, word)),
        ("a call's arguments", call(&format!(r#"{{"path":"{word}","content":[{{"type":"image","text":"{word}"}}]}}"#)), tools("path", "a file")),
        ("a call's escaped arguments", call(&format!(r#"{{"path":"{}"}}"#, word.replace('<', "\\u003c"))), tools("path", "a file")),
    ];
    if clip {
        all.push(("next to a clip", user(&format!("{typed},{sound},{typed}")), String::new()));
        all.push(("a clip and an image", user(&format!("{sound},{typed},{image}")), String::new()));
    }
    all.into_iter().map(|(place, m, rest)| (place.to_string(), format!(r#"{{"messages":[{m}],"max_tokens":4,"return_tokens":true{rest}}}"#))).collect()
}

/// `(ids, images, clips)` of a request, from the server's count.
fn counted(h: &Harness, place: &str, body: &str) -> (Vec<i32>, u64, u64) {
    let (status, text) = h.post("/gaudium/count_tokens", body);
    assert_eq!(status, 200, "{place}: {text}");
    let c = json::parse_json(&text).unwrap();
    let ids = at(&c, &["tokens"]).as_array().unwrap().iter().map(|t| t.as_i64().unwrap() as i32).collect();
    (ids, at(&c, &["images"]).as_u64().unwrap(), at(&c, &["audio_clips"]).as_u64().unwrap())
}

/// `ids` with each run `from` replaced by `to`.
fn replaced(ids: &[i32], from: &[i32], to: &[i32]) -> Vec<i32> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < ids.len() {
        if ids[i..].starts_with(from) {
            out.extend(to);
            i += from.len();
        } else {
            out.push(ids[i]);
            i += 1;
        }
    }
    out
}

fn check(h: &Harness, name: &str, markers: &[String], clip: bool) {
    let m = &h.state.models[0];
    let word = m.tokenizer.encode(WORD, false);
    let plain = requests(WORD, clip);
    for marker in markers {
        let text = m.tokenizer.encode(marker, false);
        assert!(text.iter().all(|&t| !m.tokenizer.is_added(t)), "{name} {marker}");
        for ((place, typed), (_, plain)) in requests(marker, clip).iter().zip(&plain) {
            let place = format!("{name}, {marker}, {place}");
            let (ids, images, clips) = counted(h, &place, typed);
            let (want, i, c) = counted(h, &place, plain);
            assert!(want.windows(word.len()).any(|w| w == word), "{place}");
            assert_eq!((images, clips), (i, c), "{place}");
            assert_eq!(ids, replaced(&want, &word, &text), "{place}");
            // the engine runs it, and the shown prompt has the characters as typed
            h.script("Fine.");
            let (status, reply) = h.post("/v1/chat/completions", typed);
            assert_eq!(status, 200, "{place}: {reply}");
            let (_, shown) = h.post("/apply-template", typed);
            assert!(s(&json::parse_json(&shown).unwrap(), &["prompt"]).contains(marker.as_str()), "{place}: {shown}");
        }
    }
}

#[test]
fn a_typed_media_marker_is_text_in_every_family() {
    for f in [GEMMA4, GLIMMER, QWEN38] {
        let h = f.harness();
        let m = &h.state.models[0];
        let mut markers: Vec<String> = Markers::of(m).texts().map(String::from).collect();
        for t in f.image.iter().chain(&f.media).filter(|t| !t.is_empty()) {
            assert!(markers.iter().any(|m| m == t), "{}: {t} in {markers:?}", f.name);
        }
        // turn markers are none of this module's
        assert!(!markers.iter().any(|m| m == f.open || f.end.starts_with(m.as_str())), "{markers:?}");
        markers.push(f.image.concat());
        check(&h, f.name, &markers, !f.media[2].is_empty());
    }
    let markers = ["<|image_pad|>", "<|vision_start|>", "<|vision_start|><|image_pad|><|vision_end|>", "<|vision_start|><|video_pad|><|vision_end|>"];
    check(&qwen4_harness(), "qwen4", &markers.map(String::from), false);
}

#[test]
fn a_request_without_a_typed_marker_is_rendered_as_it_came() {
    let h = GEMMA4.harness();
    let m = &h.state.models[0];
    for (place, body) in requests(WORD, true) {
        let p = render_prompt(m, &json::parse_json(&body).unwrap()).unwrap();
        assert!(p.typed.is_none(), "{place}");
        assert_eq!(p.encode(&m.tokenizer, &p.text), m.tokenizer.encode(&p.text, true), "{place}");
    }
}

/// A request that holds private-use characters itself keeps them: no stand-in is one of them.
#[test]
fn private_use_characters_of_the_request_stay() {
    let h = GEMMA4.harness();
    let tok = &h.state.models[0].tokenizer;
    let typed = "\u{F0000}<|image|>\u{F0001}<|audio|>\u{F0002}";
    let body = format!(r#"{{"messages":[{{"role":"user","content":"{typed}"}}],"return_tokens":true}}"#);
    let (ids, ..) = counted(&h, "private use", &body);
    assert!(has_run(&ids, &tok.encode(typed, false)));
}

#[test]
fn a_continued_message_and_a_forced_call_keep_their_markers() {
    let h = GEMMA4.harness();
    let m = &h.state.models[0];
    let body = r#"{"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"The <|image|> of"}],"continue_final_message":true}"#;
    let p = render_prompt(m, &json::parse_json(body).unwrap()).unwrap();
    assert!(p.text.ends_with("The <|image|> of"), "{}", p.text);
    assert!(p.encode(&m.tokenizer, p.to_expand()).ends_with(&m.tokenizer.encode("The <|image|> of", false)));
    let body = r#"{"messages":[{"role":"user","content":"Hi"}],"tool_choice":{"type":"function","function":{"name":"f<|image|>"}},
        "tools":[{"type":"function","function":{"name":"f<|image|>","description":"<|audio|>","parameters":{}}}]}"#;
    let p = render_prompt(m, &json::parse_json(body).unwrap()).unwrap();
    assert!(p.forced_prefix.contains("f<|image|>") && p.text.ends_with(&p.forced_prefix), "{p:?}");
    // the reply is parsed against the tools as sent
    let tools = p.tools.unwrap().dump();
    assert!(tools.contains("f<|image|>") && tools.contains("\"<|audio|>\""), "{tools}");
}

/// The next turn's opening, prefilled after a reply, is the beginning of that turn's prompt.
#[test]
fn a_prefilled_opening_reads_a_typed_marker_as_the_next_turn_does() {
    for h in [GEMMA4.harness(), qwen4_harness()] {
        let m = &h.state.models[0];
        let first = r#"{"role":"user","content":"What are <|image|> and <|image_pad|>?"},{"role":"assistant","content":"Both, <|image|> and <|image_pad|>, are markers."}"#;
        let body = |last: &str| json::parse_json(&format!(r#"{{"messages":[{first},{{"role":"user","content":"{last}"}}]}}"#)).unwrap();
        let (ids, media) = super::super::turn_prefill::opening_ids(false, m, &body(super::super::turn_prefill::MARK)).unwrap();
        let p = render_prompt(m, &body("And now?")).unwrap();
        let (next, ..) = tokenize_prompt(m, &p, false).unwrap();
        assert!(!media && next.starts_with(&ids), "{}", m.id);
        let pad = m.vision.as_ref().unwrap().spec.image_token_id;
        assert!(!ids.contains(&pad));
    }
}

/// A raw prompt has no attachments, so its markers are text too.
#[test]
fn a_completion_prompt_with_a_marker_runs() {
    let h = GEMMA4.harness();
    let m = &h.state.models[0];
    let text = "<|turn>user\nconst PAD = '<|image|>';";
    let ids = Markers::of(m).encode(&m.tokenizer, text);
    assert_eq!(ids[0], m.tokenizer.token_id("<|turn>").unwrap());
    assert!(ids.ends_with(&m.tokenizer.encode("user\nconst PAD = '<|image|>';", false)));
    h.script("ok");
    let (status, reply) = h.post("/v1/completions", &format!(r#"{{"prompt":{},"max_tokens":4}}"#, json::quote_json(text)));
    assert_eq!(status, 200, "{reply}");
}

/// The same requests with real checkpoints' tokenizers and templates: `GAUDIUM_MARKER_MODELS` is a
/// list of model directories, separated by colons. Prints which other control tokens become
/// control tokens when typed.
#[test]
#[ignore = "needs GAUDIUM_MARKER_MODELS with model directories (tokenizer, template, configuration)"]
fn typed_markers_on_real_checkpoints() {
    for dir in std::env::var("GAUDIUM_MARKER_MODELS").expect("GAUDIUM_MARKER_MODELS").split(':') {
        let dir = Path::new(dir);
        let text = ModelText::open(dir).unwrap();
        let spec = crate::vision::VisionSpec::from_model_dir(dir).unwrap();
        let mut h = media_harness(4096, 16384, None);
        let m = &mut Arc::get_mut(&mut h.state).unwrap().models[0];
        m.tokenizer = Arc::new(Tokenizer::from_model_dir(dir).unwrap());
        m.qwen4_protocol = text.uses_qwen4_protocol();
        m.chat = ChatTemplate::load_model(&text).unwrap().map(|(t, _)| t);
        let patches = 4096 / spec.patches_per_token() * spec.patches_per_token();
        m.vision = Some(VisionServe::new(spec, patches, 16384, MediaLimits::default()).unwrap());
        m.audio = audio_in::audio_serve_of(dir, 750, true).unwrap();
        let m = &h.state.models[0];
        let tok = &m.tokenizer;
        let markers: Vec<String> = Markers::of(m).texts().map(String::from).collect();
        println!("== {}\n   markers {markers:?}", dir.display());
        let special = |ids: &[i32]| ids.iter().copied().filter(|&t| tok.is_added(t)).collect::<Vec<_>>();
        let plain = requests(WORD, m.audio.is_some());
        for marker in &markers {
            for ((place, typed), (_, plain)) in requests(marker, m.audio.is_some()).iter().zip(&plain) {
                let (ids, images, clips) = counted(&h, &format!("{marker}, {place}"), typed);
                let (want, i, c) = counted(&h, place, plain);
                assert_eq!((images, clips), (i, c), "{marker}, {place}");
                assert_eq!(special(&ids), special(&want), "{marker}, {place}");
                assert_eq!(tok.decode(&ids, false), tok.decode(&want, false).replace(WORD, marker), "{marker}, {place}");
            }
        }
        let count = |t: &str| {
            let body = format!(r#"{{"messages":[{{"role":"user","content":{}}}],"return_tokens":true}}"#, json::quote_json(&format!("a {t} b")));
            special(&counted(&h, t, &body).0).len()
        };
        let none = count(WORD);
        let others: Vec<&str> = (0..tok.vocab_size() as i32)
            .filter(|&t| tok.is_added(t))
            .map(|t| tok.token_piece(t))
            .filter(|t| !t.contains("unused") && !t.contains("reserved") && count(t) != none)
            .collect();
        println!("   typed control tokens that are read as such: {others:?}");
    }
}
