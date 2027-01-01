//! MiniCPM-o 5.5 on the server: its published configuration is served as text on one slot, and
//! what it is refused says why. Set GAUDIUM_MINICPM_O_DIR to a directory with the published files
//! (with weights or without) to check its tokenizer, chat template and tensor list as well.
use super::routes::cases::check_prefix_reporting;
use super::sampling::cases::check_cancel_and_recovery;
use super::*;
use crate::engine::load_formats::{self as table, Support, Weights};
use crate::engine::{self, qwen3};

/// `config.json` of openbmb/MiniCPM-o-5_5 at revision 18ef3e5c94ad00c99fe984c8c111eda0d83c0152.
const CONFIG: &str = include_str!("../../tests/data/minicpm-o-5_5.json");
/// Its `generation_config.json`.
const GENERATION: &str = r#"{"bos_token_id": 248045, "eos_token_id": [248046, 248044], "pad_token_id": 248044,
    "do_sample": true, "temperature": 0.6, "top_k": 20, "top_p": 0.95, "chat_template_kwargs": {"enable_thinking": false}}"#;

/// A directory with the model's description and no weights.
fn described(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gaudium-minicpm-o-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("config.json"), CONFIG).unwrap();
    fs::write(dir.join("generation_config.json"), GENERATION).unwrap();
    let index = r#"{"weight_map": {"llm.model.embed_tokens.weight": "model-00001-of-00016.safetensors",
        "llm.model.layers.0.mlp.experts.gate_up_proj": "model-00001-of-00016.safetensors",
        "llm.lm_head.weight": "model-00015-of-00016.safetensors",
        "vpm.embeddings.patch_embedding.weight": "model-00016-of-00016.safetensors"}}"#;
    fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
    dir
}

/// What every start reads of the checkpoint in `dir`.
fn check_description(dir: &Path) -> ModelSpec {
    let text = ModelText::open(dir).unwrap();
    let spec = text.spec().unwrap();
    spec.validate().unwrap();
    assert_eq!(spec.family, ModelFamily::Qwen35Moe);
    assert_eq!((spec.text_prefix.as_str(), spec.head_tensor.as_str()), ("llm.model.", "llm.lm_head.weight"));
    assert_eq!((spec.tokens, spec.vocab), (248_168, 248_192));
    assert!(spec.minicpm_o.is_some() && spec.has_vision && !spec.fp8_quantized && !text.uses_qwen4_protocol());
    assert_eq!(text.max_positions(), Some(262_144));
    assert_eq!(text.generation_eos_ids(), [248_046, 248_044]);
    assert_eq!(text.suppressed_ids(), Ok(vec![]));
    // its sampler settings are those of the file
    let d = crate::server::state::sampler_defaults_for_model(spec.family, text.generation_config().as_deref());
    assert_eq!((d.temperature, d.top_k, d.top_p), (0.6, 20, 0.95));
    // no engine reads its pictures yet: it has a tower, and none is served
    assert!(crate::vision::model_with_tower(dir).is_none());
    assert!(!formats::has_mtp_head(dir, spec.family));
    let taps = qwen3::tap_model(&spec, spec.kv_dtype);
    assert_eq!(taps.attention_units, (3..40).step_by(4).collect::<Vec<_>>());
    assert_eq!((taps.hidden, taps.units), (2048, 40));
    assert!(engine::applies_penalties(spec.family, 1) && engine::has_logprob_readout(spec.family, 1));
    spec
}

#[test]
fn the_published_description_is_served_as_text_on_one_slot() {
    let dir = described("one-slot");
    let spec = check_description(&dir);
    let mut site = harness().state.cfg.clone();
    site.models.clear();
    site.per_model.clear();
    site.models.push(ModelSpecEntry { id: "minicpm-o".into(), dir: dir.clone() });
    let (cfg, _) = engine_config_of(&site, "minicpm-o", &dir, 262_144);
    assert_eq!((cfg.max_ctx, cfg.lanes, cfg.vision_max_patches), (262_144, 1, 0));
    assert!(cfg.spec.is_none());
    assert!(engine::launch_check(&cfg, None).unwrap().is_none());
    // the weights are those of the file, and the whole plan of its longest context fits one card
    let loaded = table::loaded(&cfg).unwrap();
    assert_eq!((loaded.weights, loaded.drafter), (Weights::Bf16, None));
    let bytes = qwen3::direct::serving_bytes(&cfg, false).unwrap();
    eprintln!("MiniCPM-o 5.5 BF16 at {} positions, one slot: {bytes} bytes", cfg.max_ctx);
    assert!(bytes > 69 << 30 && bytes < 96 << 30, "{bytes}");
    assert!(spec.tokens < spec.vocab);

    // more slots, a drafter and its pictures are refused before a card is opened, each with its issue
    let asked = |change: &dyn Fn(&mut Qwen3Config)| {
        let mut cfg = cfg.clone();
        change(&mut cfg);
        qwen3::direct::serving_bytes(&cfg, false).map(|_| ()).unwrap_err()
    };
    for lanes in [2, 4, 8] {
        let why = asked(&|c| c.lanes = lanes);
        assert!(why.contains("#1559") && why.contains("several lanes") && why.contains("248168 tokens"), "{lanes}: {why}");
        assert!(matches!(table::weights(&table::Shape::of(&spec, lanes, false), Weights::Bf16), Support::NotYet(1559, _)));
    }
    assert_eq!(table::weights(&table::Shape::of(&spec, 1, false), Weights::Bf16), Support::Built);
    let why = asked(&|c| {
        c.spec = Some(qwen3::spec::SpecConfig { method: qwen3::spec::SpecMethod::DFlash2 { draft_model: "d".into() }, draft_k: vec![7] });
    });
    assert!(why.contains("#1559") && why.contains("a drafter"), "{why}");
    let why = asked(&|c| c.vision_max_patches = 4096);
    assert!(why.contains("#1560") && why.contains("--no-vision"), "{why}");
    fs::remove_dir_all(dir).unwrap();
}

/// A request with a picture, a video or a sound is told that this model's are not read yet; the
/// same parts in earlier messages do not stop a chat.
#[test]
fn media_are_refused_with_the_issue_that_adds_them() {
    let mut h = harness();
    Arc::get_mut(&mut h.state).unwrap().models[0].spec = ModelSpec::from_config_json(CONFIG).unwrap();
    let image = format!(r#"{{"type":"image_url","image_url":{{"url":"{}"}}}}"#, image_url(64, 64, 0));
    let video = r#"{"type":"video","video":{"frames":["data:4"]}}"#;
    let clip = r#"{"type":"input_audio","input_audio":{"data":"AA==","format":"wav"}}"#;
    let turn = |part: &str| format!(r#"{{"role":"user","content":[{part},{{"type":"text","text":" look"}}]}}"#);
    for (part, why) in [(image.as_str(), "#1560"), (video, "#1562"), (clip, "#1561")] {
        let (status, text) = h.post("/v1/chat/completions", &format!(r#"{{"messages":[{}]}}"#, turn(part)));
        assert!(status == 400 && text.contains(why) && text.contains("MiniCPM-o") && text.contains("text only"), "{status} {text}");
    }
    assert!(h.prompts.lock().unwrap().is_empty());
    h.script("ok");
    let history = format!(r#"{{"messages":[{},{{"role":"assistant","content":"ok"}},{{"role":"user","content":"And now?"}}]}}"#, turn(&image));
    let (status, text) = h.post("/v1/chat/completions", &history);
    assert_eq!(status, 200, "{text}");
    // speech is asked of a text reply: the fields are named as not applied
    h.script("ok");
    let (status, reply) = h.chat(r#","modalities":["text","audio"],"audio":{"voice":"default","format":"wav"}"#);
    assert_eq!(status, 200);
    let ignored = ignored_of(&reply);
    assert!(ignored.iter().any(|f| f.starts_with("modalities")) && ignored.iter().any(|f| f.starts_with("audio")), "{ignored:?}");
}

#[test]
fn prefix_usage_and_cancellation_follow_the_shared_http_contract() {
    let spec = ModelSpec::from_config_json(CONFIG).unwrap();
    let with_spec = |mut h: Harness| {
        Arc::get_mut(&mut h.state).unwrap().models[0].spec = spec.clone();
        h
    };
    check_prefix_reporting(with_spec(harness()));
    check_cancel_and_recovery(with_spec(harness()));
}

/// The ids of the published tokenizer are those of the reference library, where the file is at
/// hand: for texts of several scripts, code and white space, for combining marks alone, stacked and
/// at the borders of added tokens, and for added tokens side by side, inside words and nearly
/// written. The ids were written by `tools/api_check/hf_tokenizer_check.py --write-ids` from
/// `tokenizer.json` (see `docs/minicpm-o.md`), which runs nothing of the checkpoint.
#[test]
fn the_tokenizer_gives_the_ids_of_the_reference_library() {
    let Some(dir) = std::env::var_os("GAUDIUM_MINICPM_O_DIR").map(PathBuf::from) else {
        return;
    };
    let spec = ModelSpec::from_config_json(CONFIG).unwrap();
    let text = ModelText::open(&dir).unwrap();
    let tok = text.tokenizer_for(&spec).unwrap();
    let fixture = json::parse_json(include_str!("../../tests/data/minicpm-o-5_5-token-ids.json")).unwrap();
    let cases = fixture.get("cases").unwrap().as_array().unwrap();
    let (mut marks, mut added) = (0, 0);
    for case in cases {
        let of = |key: &str| case.get(key).unwrap();
        let (given, decoded) = (of("text").as_str().unwrap(), of("decoded").as_str().unwrap());
        let want: Vec<i32> = of("ids").as_array().unwrap().iter().map(|id| id.as_i64().unwrap() as i32).collect();
        let got = tok.encode(given, true);
        assert_eq!(got, want, "{given:?}");
        assert!(got.iter().all(|&id| (0..spec.tokens as i32).contains(&id)), "{given:?}");
        assert_eq!(tok.decode(&got, false), decoded, "{given:?}");
        marks += usize::from(given.chars().any(|c| ('\u{300}'..='\u{36f}').contains(&c) || ('\u{591}'..='\u{5c7}').contains(&c) || ('\u{64b}'..='\u{65f}').contains(&c)));
        added += usize::from(want.iter().any(|&id| id >= 248_044));
    }
    // (the fixture is the one of this model: its texts of both kinds are there)
    assert!(cases.len() >= 59 && marks >= 8 && added >= 15, "{} texts, {marks} with marks, {added} with added tokens", cases.len());
}

/// The published tokenizer, chat template and tensor list, where the files are at hand.
#[test]
fn the_published_files_are_read_as_their_makers_wrote_them() {
    let Some(dir) = std::env::var_os("GAUDIUM_MINICPM_O_DIR").map(PathBuf::from) else {
        return;
    };
    let digest = |name: &str| crate::sha256::sha256_hex(&fs::read(dir.join(name)).unwrap());
    assert_eq!(crate::sha256::sha256_hex(CONFIG.as_bytes()), digest("config.json"));
    assert_eq!(digest("model.safetensors.index.json"), "c0048a6b22c2228c660022227bbf84ac0bae3eb035b4f2c4146755a4ff0ede3c");
    assert_eq!(digest("tokenizer.json"), "5258fbbb4ba0f29e68974251e7fcbcf36d39c07cc6ccca063b7b6243ea93a14e");
    assert_eq!(digest("chat_template.jinja"), "c5bb3ab9196915df1287b8bd89b41d1391775981aa15a88a91dfa54f0a5a68fd");
    let spec = check_description(&dir);

    // 1,721 tensors in 16 files, 693 of them the text decoder's
    let index = fs::read(dir.join("model.safetensors.index.json")).unwrap();
    assert_eq!(crate::safetensors::indexed_shards(&index).unwrap().len(), 16);
    let map = json::parse_json_bytes(&index).unwrap();
    let names = map.get("weight_map").unwrap().as_object().unwrap();
    assert_eq!((names.len(), names.iter().filter(|(k, _)| k.starts_with("llm.")).count()), (1721, 693));
    assert!(names.iter().all(|(k, _)| !k.starts_with("mtp.") && !k.starts_with("llm.mtp.")));

    // every token of the file has a row, and none of the 24 rows behind them has a token
    let text = ModelText::open(&dir).unwrap();
    let tok = text.tokenizer_for(&spec).unwrap();
    assert_eq!(tok.vocab_size() as u64, spec.tokens);
    for (token, id) in [
        ("<|endoftext|>", 248_044),
        ("<|im_start|>", 248_045),
        ("<|im_end|>", 248_046),
        ("<|image_pad|>", 248_056),
        ("<|audio_start|>", 248_070),
        ("<|audio_pad|>", 248_076),
        ("<image>", 248_078),
        ("<|tts_bos|>", 248_100),
        ("<|listen|>", 248_102),
        ("<|speak|>", 248_103),
        ("<|non_spoken_abort|>", 248_167),
    ] {
        assert_eq!(tok.encode(token, true), [id], "{token}");
    }
    // its tokenizer adds no token to a text, though the file names its turn marker as begin token
    assert_eq!(text.begin_id(&tok), None);
    assert_eq!(tok.decode(&tok.encode("Grüße, 世界! 12345\n", true), false), "Grüße, 世界! 12345\n");

    // the template of the file: ChatML, thinking off unless it is asked for, calls as tagged blocks
    let (source, _) = text.chat_template();
    assert_eq!(crate::sha256::sha256_hex(source.unwrap().as_bytes()), digest("chat_template.jinja"));
    let (t, note) = ChatTemplate::load_model(&text).unwrap().unwrap();
    assert!(note.is_none() && t.supports_tools, "{note:?}");
    let render = |body: &str| chat::render_chat(&t, &json::parse_json(body).unwrap()).unwrap();
    let plain = render(r#"{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hello"}]}"#);
    assert_eq!(plain.text, "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    assert!(!plain.reasoning_open);
    let thinks = render(r#"{"messages":[{"role":"user","content":"Hello"}],"chat_template_kwargs":{"enable_thinking":true}}"#);
    assert_eq!(thinks.text, "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n");
    assert!(thinks.reasoning_open);
    let tools = r#""tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]"#;
    let called = render(&format!(
        r#"{{"messages":[{{"role":"user","content":"Weather in Paris?"}},
        {{"role":"assistant","tool_calls":[{{"id":"one","type":"function","function":{{"name":"weather","arguments":"{{\"city\":\"Paris\"}}"}}}}]}},
        {{"role":"tool","tool_call_id":"one","content":"18 C"}}],{tools}}}"#
    ));
    assert!(called.text.starts_with("<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{"), "{}", called.text);
    assert!(called.text.contains("<tool_call>\n<function=weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>\n"), "{}", called.text);
    assert!(called.text.contains("<|im_start|>user\n<tool_response>\n18 C\n</tool_response><|im_end|>\n"), "{}", called.text);
    assert!(called.tools.is_some());

    // a reply in the template's own form comes back as a call, through the server
    let mut h = harness();
    let model = &mut Arc::get_mut(&mut h.state).unwrap().models[0];
    model.spec = spec;
    model.format = t.format.clone();
    model.chat = Some(t);
    h.script("<tool_call>\n<function=weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>");
    let (status, reply) = h.chat(&format!(",{tools}"));
    assert_eq!(status, 200, "{reply:?}");
    let call = at(&reply, &["choices", "0", "message", "tool_calls", "0", "function"]);
    assert_eq!((s(call, &["name"]), s(call, &["arguments"])), ("weather", r#"{"city":"Paris"}"#));
    assert_eq!(s(&reply, &["choices", "0", "finish_reason"]), "tool_calls");
    assert!(h.last_prompt().ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
}
