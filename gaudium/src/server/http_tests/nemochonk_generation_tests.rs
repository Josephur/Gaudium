//! Actual alias admission, HTTP handlers, sampler and scheduler. Only the
//! model's numerical work is replaced by deterministic worker scores.
use super::nemochonk_insight_tests::{in_interleave_child, load, service, CHAT};
use super::*;
use crate::engine::nemochonk::spec::tests::{FLASH_PARAMS, NANO_PARAMS};
use std::net::TcpStream;

fn pair(ranks: usize, lanes: usize, dir: &std::path::Path) -> Harness {
    let mut h = service(ranks, dir);
    let st = Arc::get_mut(&mut h.state).unwrap();
    let cfg = &mut st.cfg;
    let ids = ["short".to_owned(), "long".to_owned()];
    let h6 = dir.join("h6");
    std::fs::write(&h6, []).unwrap();
    let aliases = direct::DirectAliases {
        ids: &ids,
        h6,
        profile: None,
    };
    for (idx, (_, own)) in cfg.per_model.iter_mut().enumerate() {
        own.cards = Some(
            if ranks == 1 {
                "01:00.0"
            } else {
                "01:00.0,02:00.0,03:00.0,04:00.0"
            }
            .into(),
        );
        let width = if idx == 0 { lanes } else { 2 };
        own.parallel = Some(width as u64);
        own.max_ctx = Some(width as u64 * 8192);
        use crate::engine::fp8_graph::WeightPrecision::{Bf16, HybridMoeFp8};
        own.precision = Some(if idx == 0 { Bf16 } else { HybridMoeFp8 });
        own.indexer_kv_dtype = own.kv_dtype;
        own.direct_family = None;
        own.test_load = Some(|m, cfg| super::nemochonk_insight_tests::open(m, cfg).0);
        own.draft_model = (idx == 1).then(|| "off".into());
        own.vision_patches = Some(if idx == 0 { 0 } else { 64 });
    }
    if lanes == 4 {
        // No alias may turn a malformed request into its default load.
        for unsupported in ["external-drafter", "off"] {
            let mut bad = cfg.clone();
            let own = &mut bad.per_model[0].1;
            own.draft_model = Some(unsupported.into());
            own.own_mtp = unsupported == "off";
            assert!(
                direct::prepare(&mut bad, [None, None, None, None, None, Some(&aliases)]).is_err()
            );
        }
    }
    // Model settings are re-admitted on load and format changes.
    for _ in 0..2 {
        direct::prepare(cfg, [None, None, None, None, None, Some(&aliases)]).unwrap();
        assert!(cfg.per_model[0].1.own_mtp && !cfg.per_model[1].1.own_mtp);
    }
    let routes = direct::routes_of(
        cfg,
        [None, None, None, None, None, Some(aliases)],
        None,
        None,
        false,
    )
    .unwrap();
    for m in &mut st.models {
        match &routes[&m.id] {
            direct::Route::NemoChonk { alias, .. } => assert_eq!(alias, &m.id),
            direct::Route::Refused(e) => panic!("{e}"),
            _ => panic!("wrong family"),
        }
        m.ctx_budget = crate::server::ctx_budget::CtxBudget::of(cfg, &m.id);
        m.max_ctx = m.ctx_budget.per_slot().unwrap();
        m.lanes = m.ctx_budget.slots as usize;
        m.vision = vision_serve_of(cfg, &m.id, dir, m.max_ctx).unwrap();
    }
    st.comparison = Some(direct::Comparison::Aliases(routes));
    h
}

fn request(
    seed: usize,
    k: usize,
    stream: bool,
    count: usize,
    sampled: bool,
    constrained: bool,
) -> String {
    let temp = if sampled { 0.85 } else { 0.0 };
    // Keep two close scores after bias. A third invalid candidate above both
    // must be masked by the grammar, even when drafts match a valid digit.
    let extra = if constrained { r#","160":70"# } else { "" };
    let schema = if constrained {
        r#","response_format":{"type":"json_schema","json_schema":{"name":"digits","strict":true,"schema":{"type":"integer"}}}"#
    } else {
        ""
    };
    format!(
        r#"{{
      "model":"short","messages":[{{"role":"user","content":"test-{seed}"}}],
      "reasoning_effort":"low","max_tokens":{count},"stream":{stream},
      "cache_prompt":false,"temperature":{temp},"seed":{seed},"top_k":2,"top_p":1,"min_p":0,
      "gaudium_method":"{k}","logprobs":true,"top_logprobs":2,
      "repetition_penalty":1.05,"frequency_penalty":0.09,"presence_penalty":0.21,
      "logit_bias":{{"89":2.1{extra}}}{schema}
    }}"#
    )
}

#[derive(PartialEq, Debug)]
struct Reply {
    text: String,
    entries: Vec<JsonValue>,
}

fn read(mut socket: TcpStream, stream: bool, count: usize) -> Reply {
    let mut raw = Vec::new();
    socket.read_to_end(&mut raw).unwrap();
    let (status, _, body) = split_response(&raw);
    assert_eq!(status, 200, "{}", &body[..body.len().min(500)]);
    let (text, entries) = if stream {
        let sse = collect_chat_stream(&body);
        assert!(sse.done);
        let events: Vec<_> = body
            .lines()
            .filter_map(|s| s.strip_prefix("data: "))
            .filter(|s| *s != "[DONE]")
            .map(|v| json::parse_json(v).unwrap())
            .collect();
        let choices: Vec<_> = events
            .iter()
            .filter_map(|e| e.get("choices")?.as_array()?.first())
            .collect();
        (sse.content, logprob_entries(&choices))
    } else {
        let v = json::parse_json(&body).unwrap();
        let c = at(&v, &["choices", "0"]);
        (
            s(c, &["message", "content"]).to_owned(),
            logprob_entries(&[c]),
        )
    };
    assert_eq!(text.len(), count, "{text:?}");
    assert_eq!(entries.len(), count);
    for (byte, e) in text.bytes().zip(&entries) {
        assert!(matches!(byte, b'1' | b'2'), "{text:?}");
        assert_eq!(s(e, &["token"]).as_bytes(), &[byte]);
        assert_eq!(at(e, &["bytes", "0"]).as_u64(), Some(byte as u64));
        let top = at(e, &["top_logprobs"]).as_array().unwrap();
        assert_eq!(top.len(), 2);
        assert!(top
            .iter()
            .any(|v| s(v, &["token"]) == s(e, &["token"])
                && at(v, &["logprob"]) == at(e, &["logprob"])));
    }
    Reply { text, entries }
}

fn exercise(ranks: usize, lanes: usize) {
    let dir = super::nemochonk::checkpoint(if ranks == 1 {
        NANO_PARAMS
    } else {
        FLASH_PARAMS
    });
    let h = pair(ranks, lanes, &dir.0);
    let trace = load(&h, 0);
    if lanes == 1 {
        // Exact parity alone could hide a field ignored on both paths. Remove
        // one control at a time and compare the returned score distributions.
        let controlled = request(47, 0, false, 16, true, false);
        let run = |body: &str| read(send_raw(&h.state, CHAT, body), false, 16);
        let expected = run(&controlled);
        for (from, to) in [("1.05", "1"), ("0.09", "0"), ("0.21", "0"), ("2.1", "0")] {
            let changed = run(&controlled.replace(from, to));
            assert!(
                expected.entries != changed.entries,
                "ignored setting {from}"
            );
        }
    }
    let batch = |k, stream, sampled, constrained| {
        let clients: Vec<_> = (0..lanes)
            .map(|i| {
                send_raw(
                    &h.state,
                    CHAT,
                    &request(i + 41, k, stream, 16, sampled, constrained),
                )
            })
            .collect();
        clients
            .into_iter()
            .map(|sock| read(sock, stream, 16))
            .collect::<Vec<_>>()
    };
    for (sampled, constrained) in [(false, false), (true, false), (false, true), (true, true)] {
        let before = trace.draft_count();
        let plain = batch(0, false, sampled, constrained);
        assert_eq!(trace.draft_count(), before);
        let verified = batch(3, true, sampled, constrained);
        assert!(trace.draft_count() > before && trace.drafted());
        for (want, got) in plain.iter().zip(&verified) {
            assert_eq!(want.text, got.text);
            for (a, b) in want.entries.iter().zip(&got.entries) {
                assert_eq!(a, b);
            }
        }
        if constrained {
            assert!(plain.iter().all(|r| json::parse_json(&r.text).is_ok()));
        }
        if sampled && lanes > 1 {
            assert!(plain.iter().any(|v| v.text != plain[0].text));
        }
    }
    let mut cancelled = send_raw(&h.state, CHAT, &request(11, 3, true, 512, true, false));
    read_until_count(&mut cancelled, &mut vec![], "\"logprobs\"", 3);
    drop(cancelled);
    let run = |k, stream| {
        read(
            send_raw(&h.state, CHAT, &request(11, k, stream, 16, true, true)),
            stream,
            16,
        )
    };
    assert_eq!(run(0, true), run(3, false));
    trace.assert_text_only(ranks, lanes);
}

#[test]
fn nemochonk_generation_is_identical_across_methods_and_transports() {
    if !in_interleave_child() {
        return;
    }
    for ranks in [1, 4] {
        for lanes in (1..=8).chain([16]) {
            eprintln!("ranks={ranks} lanes={lanes}");
            exercise(ranks, lanes);
        }
    }
}

#[test]
fn nemochonk_aliases_keep_their_own_formats_drafter_and_cache() {
    if !in_interleave_child() {
        return;
    }
    use super::nemochonk_media_tests::body;
    use crate::engine::load_formats::{loaded, Cache, Weights};
    for (ranks, params) in [(1, NANO_PARAMS), (4, FLASH_PARAMS)] {
        let dir = super::nemochonk::checkpoint(params);
        let h = pair(ranks, 4, &dir.0);
        let shared = "q".repeat(2048);
        let image = [image_url(28, 28, 1)];
        for idx in [0, 1, 0] {
            let m = &h.state.models[idx];
            let (cfg, _) = engine_config_of(&h.state.cfg, &m.id, &m.dir, m.max_ctx);
            let actual = loaded(&cfg).unwrap();
            assert_eq!(actual.weights, [Weights::Bf16, Weights::Fp8Experts][idx]);
            assert_eq!(actual.cache, [Cache::Bf16, Cache::Fp8][idx]);
            assert_eq!(actual.drafter.is_some(), idx == 0);
            assert_eq!(cfg.vision_max_patches, [0, 64][idx]);
            let trace = load(&h, idx);
            for (i, id) in ["short", "long"].iter().enumerate() {
                let (status, raw) = h.get(&format!("/props?model={id}"));
                assert_eq!(status, 200, "{raw}");
                let props = json::parse_json(&raw).unwrap();
                let p = at(&props, &["model_desc", "precision"]);
                assert_eq!(s(p, &["experts"]), ["MXFP4", "FP8"][i]);
                for key in ["kv", "indexer_keys"] {
                    assert_eq!(s(p, &[key]), ["BF16", "FP8"][i]);
                }
                assert_eq!(
                    p.get("drafter").and_then(JsonValue::as_str),
                    (i == 0).then_some("BF16 dense + MXFP4 experts")
                );
            }
            let req = |images: &[String], stream, k| {
                body(images, &shared, stream, 16, k).replace("short", &m.id)
            };
            let k = [3, 0][idx];
            let mut first = None;
            for hit in [false, true] {
                let (code, data) = h.post(CHAT, &req(&[], false, k));
                assert_eq!(code, 200, "{data}");
                let v = json::parse_json(&data).unwrap();
                assert_eq!(s(&v, &["model"]), m.id);
                let cached = at(&v, &["usage", "prompt_tokens_details", "cached_tokens"])
                    .as_u64()
                    .unwrap_or(0);
                assert_eq!(cached >= 2048, hit, "{data}");
                let text = s(&v, &["choices", "0", "message", "content"]);
                assert_eq!(first.get_or_insert(text.to_owned()), text);
            }
            let (code, data) = h.post(CHAT, &req(&[], true, k));
            assert_eq!(code, 200, "{data}");
            let stream = collect_chat_stream(&data);
            assert!(stream.done);
            assert_eq!(stream.content, first.unwrap());
            for stream in [false, true] {
                let bad = if idx == 0 {
                    req(&image, stream, 0)
                } else {
                    req(&[], stream, 3)
                };
                let (code, data) = h.post(CHAT, &bad);
                assert_eq!(code, 400, "{data}");
            }
            if idx == 1 {
                let (code, data) = h.post(CHAT, &req(&image, true, 0));
                assert_eq!(code, 200, "{data}");
                assert!(collect_chat_stream(&data).done);
                assert_eq!(trace.encoded().len(), 1);
                assert_eq!(trace.staged().len(), 1);
            } else {
                assert!(trace.encoded().is_empty() && trace.staged().is_empty());
            }
            assert_eq!(trace.drafted(), idx == 0);
        }
    }
}

#[test]
fn nemochonk_overlapping_http_requests_switch_only_after_the_resident_stream() {
    if !in_interleave_child() {
        return;
    }
    use super::nemochonk_media_tests::body;
    for (ranks, params) in [(1, NANO_PARAMS), (4, FLASH_PARAMS)] {
        let dir = super::nemochonk::checkpoint(params);
        let h = pair(ranks, 2, &dir.0);
        let message = body(&[], "shared", true, 64, 3);
        let mut current = send_raw(&h.state, CHAT, &message);
        let mut first = vec![];
        read_until_count(&mut current, &mut first, "\"content\"", 3);
        let next = body(&[image_url(28, 28, 1)], "shared", false, 16, 0).replace("short", "long");
        let mut waiting = send_raw(&h.state, CHAT, &next);
        current.read_to_end(&mut first).unwrap();
        let (_, _, data) = split_response(&first);
        let event = collect_chat_stream(&data);
        assert!(event.done);
        assert_eq!(event.content, "2".repeat(64));
        let mut raw = vec![];
        waiting.read_to_end(&mut raw).unwrap();
        let (code, _, data) = split_response(&raw);
        assert_eq!(code, 200, "{data}");
        let v = json::parse_json(&data).unwrap();
        assert_eq!(s(&v, &["model"]), "long");
        let answer = s(&v, &["choices", "0", "message", "content"]);
        assert!(answer.len() == 16 && answer.bytes().all(|b| b.is_ascii_uppercase()));
        let (code, data) = h.post(CHAT, &message);
        assert_eq!(code, 200, "{data}");
        assert_eq!(collect_chat_stream(&data).content, event.content);
    }
}
