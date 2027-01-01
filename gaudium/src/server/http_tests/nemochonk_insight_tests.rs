//! Two served aliases use the same tokenizer and checkpoint. Only the worker
//! implementation is simulated. Requests go through the HTTP handler and LaneHub.
use super::*;
use crate::engine::nemochonk::{
    runtime::multiuser_tests::{http_engine, HttpTrace},
    spec::tests::*,
};
use crate::nic::options;
use crate::decisions::KvDtype::{KvBf16, KvFp8};
use std::net::TcpStream;

pub(super) const CHAT: &str = "/v1/chat/completions";

fn request(
    model: &str,
    prompt: &str,
    tokens: usize,
    stream: bool,
    tapped: bool,
    schema: bool,
) -> String {
    // The fixture prefers digit 2. Bias digit 1 above it even under the penalties.
    // In constrained requests make 'x' the best logit. Only the grammar can exclude it.
    let invalid = if schema { r#","160":80"# } else { "" };
    let constraint = if schema {
        r#","response_format":{"type":"json_schema","json_schema":{"name":"digit","strict":true,"schema":{"type":"integer"}}}"#
    } else {
        ""
    };
    format!(
        r#"{{
        "model":"{model}","messages":[{{"role":"user","content":"{prompt}"}}],
        "stream":{stream},"gaudium_insight":{tapped},"temperature":0,"max_tokens":{tokens},
        "cache_prompt":true,"reasoning_effort":"low","logprobs":true,"top_logprobs":2,
        "presence_penalty":0.2,"frequency_penalty":0.01,"repetition_penalty":1.1,
        "logit_bias":{{"89":30{invalid}}}{constraint}
    }}"#
    )
}

pub(super) fn service(ranks: usize, dir: &std::path::Path) -> Harness {
    let mut h = two_model_harness();
    let st = Arc::get_mut(&mut h.state).unwrap();
    let raw = crate::tokenizer::tekken::tests::synthetic_tekken_json(
        40,
        &crate::tokenizer::tekken::tests::synthetic_nemo_specials(),
        &[],
    );
    let tok = Arc::new(Tokenizer::from_tekken_str(&raw).unwrap());
    let meta = crate::tokenizer::tekken::TekkenMeta::from_json_str(&raw).unwrap();
    let eos = tok.token_id(crate::model_text::mistral_chat::EOS).unwrap();
    let spec = if ranks == 1 {
        nano_spec_for_tests()
    } else {
        flash_spec_for_tests()
    };
    st.cfg.mock_engine = Some(1.0);
    st.cfg.loop_guard = loop_guard::Config {
        repeats: 0,
        tokens: 0,
    };
    st.cfg.models.clear();
    st.cfg.per_model.clear();
    for (i, model) in st.models.iter_mut().enumerate() {
        let slots = [4, 8][i];
        model.id = ["short", "long"][i].into();
        model.dir = dir.to_path_buf();
        model.text = ModelText::open(dir).unwrap();
        model.spec = ModelSpec::from_nemochonk_spec(spec.clone());
        model.spec.kv_dtype = [KvBf16, KvFp8][i];
        model.spec.vocab = tok.vocab_size() as u64;
        model.spec.eos_token_ids = vec![eos];
        model.gen_defaults = crate::server::sampler_defaults_for_model(model.spec.family, None);
        model.format = OutputFormat::mistral_v15();
        model.chat = None;
        model.tekken_meta = Some(meta.clone());
        model.tokenizer = tok.clone();
        model.extra_eos_ids = vec![eos];
        model.lanes = slots;
        model.cards = ranks;
        model.max_ctx = 65536 / slots as u64;
        model.ctx_budget = crate::server::ctx_budget::CtxBudget {
            total: 65536,
            slots: slots as u64,
        };
        st.cfg.models.push(ModelSpecEntry {
            id: model.id.clone(),
            dir: model.dir.clone(),
        });
        st.cfg.per_model.push((
            model.id.clone(),
            ModelRunOptions {
                parallel: Some(slots as u64),
                max_ctx: Some(65536),
                kv_dtype: Some(model.spec.kv_dtype),
                direct_family: Some(ModelFamily::NemoChonk),
                vision_patches: Some(0),
                ..Default::default()
            },
        ));
    }
    assert_eq!(st.models[0].dir, st.models[1].dir);
    let slot = st.slot.get_mut().unwrap();
    slot.insight_off = vec![None; 2];
    slot.engine = None;
    slot.lifecycle = Lifecycle::Parked;
    slot.resident_idx = None;
    h
}

pub(super) fn open(m: &RegisteredModel, cfg: &Qwen3Config) -> (Box<dyn GenEngine>, HttpTrace) {
    assert_eq!(cfg.model_dir, m.dir);
    assert_eq!(cfg.lanes as usize, m.lanes);
    assert_eq!(cfg.max_ctx, m.max_ctx);
    assert_eq!(cfg.kv_dtype, m.spec.kv_dtype);
    assert_eq!(
        cfg.vision_max_patches,
        m.vision.as_ref().map_or(0, |v| v.max_patches)
    );
    if let Some(v) = &m.vision {
        assert_eq!(cfg.vision_max_tokens, v.max_tokens);
    }
    let mut spec = m.spec.clone();
    let nc = spec.nemochonk.as_deref().unwrap();
    let (formats, _) = crate::engine::nemochonk::runtime::engine::admitted_formats(cfg, nc).unwrap();
    (spec.fp8_weights, spec.fp8_moe_experts) = formats.spec_flags();
    spec.indexer_kv_dtype = cfg.indexer_kv_dtype.or(spec.indexer_kv_dtype);
    let (eng, seen) = http_engine(
        spec,
        m.cards,
        m.lanes,
        m.max_ctx,
        options::get().probes_for(Some(&m.id)).is_some(),
        m.vision.as_ref(),
        cfg.spec.is_some(),
    );
    (Box::new(eng), seen)
}

pub(super) fn load(h: &Harness, idx: usize) -> HttpTrace {
    let m = &h.state.models[idx];
    let mut trace = None;
    h.state
        .ensure_loaded_using(idx, true, &|| false, &|_| true, |cfg| {
            let (eng, seen) = open(m, cfg);
            trace = Some(seen);
            Ok(eng)
        })
        .unwrap();
    trace.unwrap()
}

fn switch(h: &Harness, idx: usize) -> HttpTrace {
    let trace = load(h, idx);
    let m = &h.state.models[idx];
    let (status, props) = h.get(&format!("/props?model={}", m.id));
    assert_eq!(status, 200, "{props}");
    let props = json::parse_json(&props).unwrap();
    assert_eq!(
        s(&props, &["model_desc", "precision", "kv"]),
        ["BF16", "FP8"][idx]
    );
    assert_eq!(
        at(&props, &["insight", "radar", "enabled"]).as_bool(),
        Some(true)
    );
    assert_eq!(
        at(&props, &["insight", "mind_reader", "enabled"]).as_bool(),
        Some(idx == 1)
    );
    assert_eq!(
        at(&props, &["insight", "observatory", "enabled"]).as_bool(),
        Some(true)
    );
    trace
}

fn read_stream(
    mut client: TcpStream,
    mut raw: Vec<u8>,
    tapped: bool,
    count: usize,
    mind_reader: bool,
) -> Option<u64> {
    client.read_to_end(&mut raw).unwrap();
    let (status, _, body) = split_response(&raw);
    assert_eq!(status, 200, "{body}");
    let stream = collect_chat_stream(&body);
    assert!(
        stream.done && stream.content == "1".repeat(count),
        "{}",
        &body[..body.len().min(800)]
    );
    let mut job = None;
    let mut scores = 0;
    let mut probes = 0;
    let mut radar = 0;
    for line in body
        .lines()
        .filter_map(|s| s.strip_prefix("data: "))
        .filter(|&s| s != "[DONE]")
    {
        let event = json::parse_json(line).unwrap();
        if let Some(entries) = at(&event, &["choices", "0"])
            .get("logprobs")
            .and_then(|p| p.get("content"))
            .and_then(JsonValue::as_array)
        {
            for entry in entries {
                assert_eq!(s(entry, &["token"]), "1");
                assert!(!at(entry, &["top_logprobs"]).as_array().unwrap().is_empty());
                scores += 1;
            }
        }
        if let Some(ins) = event.get("gaudium_insight") {
            assert!(tapped, "readout on an ordinary stream");
            let id = at(ins, &["job"]).as_u64().unwrap();
            assert_eq!(*job.get_or_insert(id), id);
            if let Some(r) = ins.get("radar") {
                assert!(at(r, &["step"]).as_u64().unwrap() < count as u64 - 1);
                radar += 1;
            }
            if let Some(frames) = ins.get("probes").and_then(JsonValue::as_array) {
                for f in frames {
                    assert_eq!(at(f, &["v", "0", "0"]).as_f64(), Some(id as f64));
                    assert_eq!(at(f, &["step"]).as_u64(), Some(probes));
                    probes += 1;
                }
            }
        }
    }
    assert_eq!(scores, count);
    assert_eq!(radar > 0, tapped);
    assert_eq!(
        probes,
        if tapped && mind_reader {
            count as u64 - 1
        } else {
            0
        }
    );
    job
}

fn exercise(h: &Harness, idx: usize, trace: HttpTrace) {
    let m = &h.state.models[idx];
    // An identical chat replay must restore a pre-end checkpoint and read its own last token.
    let shared = "q".repeat(2048);
    let mut leaving = send_raw(
        &h.state,
        CHAT,
        &request(&m.id, &shared, 512, true, true, false),
    );
    read_until_count(&mut leaving, &mut vec![], "\"gaudium_insight\"", 2);
    let (departing, lane, cached) = trace.requests()[0];
    assert_eq!(cached, 0);
    let mut clients = vec![];
    for i in 1..m.lanes {
        let prompt = if i == 1 {
            "z".repeat(4096)
        } else {
            format!("peer-{i}")
        };
        let tapped = i % 2 == 0;
        let mut socket = send_raw(
            &h.state,
            CHAT,
            &request(&m.id, &prompt, 64, true, tapped, false),
        );
        let mut raw = vec![];
        read_until_count(&mut socket, &mut raw, "\"logprobs\"", 2);
        clients.push((socket, raw, tapped));
    }
    // The lane view is periodically published and may lag the first SSE event.
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let view = h.state.lanes.view(idx);
        if view.iter().all(|l| l.busy) && view.len() == m.lanes {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "lanes {view:?}, starts {:?}, departing steps {}",
            trace.requests(),
            trace.steps(departing)
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    drop(leaving);
    let next = send_raw(
        &h.state,
        CHAT,
        &request(&m.id, &shared, 8, true, true, false),
    );
    let replacement = read_stream(next, vec![], true, 8, idx == 1).unwrap();
    let mut jobs = std::collections::BTreeSet::from([departing, replacement]);
    for (socket, raw, tapped) in clients {
        if let Some(id) = read_stream(socket, raw, tapped, 64, idx == 1) {
            assert!(jobs.insert(id));
        }
    }
    let requests = trace.requests();
    assert_eq!(
        requests
            .iter()
            .map(|r| r.0)
            .collect::<std::collections::BTreeSet<_>>(),
        jobs
    );
    let next = requests.iter().find(|r| r.0 == replacement).unwrap();
    assert_eq!(next.1, lane);
    assert!(
        next.2 >= 2048,
        "expected shared prefix after cancellation: {requests:?}"
    );
    assert!(requests
        .iter()
        .all(|&(id, _, cached)| id == replacement || cached == 0));
    assert!(trace.steps(departing) < 511);
    // JSON schema enters the chat template, so test it separately from the exact replay.
    let (status, body) = h.post(CHAT, &request(&m.id, "independent", 8, false, false, true));
    assert_eq!(status, 200, "{body}");
    let reply = json::parse_json(&body).unwrap();
    let text = s(&reply, &["choices", "0", "message", "content"]);
    assert_eq!(json::parse_json(text).unwrap().as_u64(), Some(11111111));
    assert_eq!(
        at(&reply, &["choices", "0", "logprobs", "content"])
            .as_array()
            .unwrap()
            .len(),
        8
    );
    assert!(!body.contains("gaudium_insight"));
    assert_eq!(trace.requests(), requests);
    let schema = send_raw(
        &h.state,
        CHAT,
        &request(&m.id, "independent", 8, true, true, true),
    );
    let id = read_stream(schema, vec![], true, 8, idx == 1).unwrap();
    assert!(jobs.insert(id));
    for rank in 0..m.cards {
        assert_eq!(
            trace.observed_jobs(rank),
            jobs,
            "unexpected observation on stage {rank}"
        );
    }
}

pub(super) fn in_interleave_child() -> bool {
    const CHILD: &str = "NEMO_HTTP_INSIGHT_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let out = gaudium_base::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                std::thread::current().name().unwrap(),
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("GAUDIUM_NEMO_PREFILL_INTERLEAVE", "1")
            .output()
            .unwrap();
        assert!(
            out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        return false;
    }
    true
}

#[test]
fn nemochonk_http_staggered_insight_switch_and_reuse() {
    if !in_interleave_child() {
        return;
    }
    let file = std::env::temp_dir().join(crate::observatory::new_id());
    std::fs::write(&file, crate::nic::probes::tests::file(24, 1)).unwrap();
    crate::nic::probes::load(&file).unwrap();
    std::fs::remove_file(&file).unwrap();
    options::configure(options::Options {
        radar: true,
        observatory: true,
        probes_by_model: vec![("long".into(), file)],
        ..Default::default()
    });
    // The short alias has no probe. With radar unavailable, Observatory alone
    // must still receive opted-in streams and honor an alias-specific refusal.
    let yes = json::parse_json(r#"{"gaudium_insight":true}"#).unwrap();
    let no = json::parse_json(r#"{"gaudium_insight":false}"#).unwrap();
    let mut off = vec![options::Unavailable {
        flag: options::RADAR_FLAG,
        why: "disabled".into(),
    }];
    let asks = |value, off: &[options::Unavailable]| {
        crate::server::insight::asked(value, Some(off), "short", ModelFamily::NemoChonk)
    };
    assert!(asks(&yes, &off) && !asks(&no, &off));
    off.push(options::Unavailable {
        flag: options::OBSERVATORY_FLAG,
        why: "disabled".into(),
    });
    assert!(!asks(&yes, &off));
    for ranks in [1, 4] {
        let dir = super::nemochonk::checkpoint(if ranks == 1 {
            NANO_PARAMS
        } else {
            FLASH_PARAMS
        });
        let h = service(ranks, &dir.0);
        let (status, models) = h.get("/v1/models");
        assert_eq!(status, 200, "{models}");
        assert!(models.contains("\"short\"") && models.contains("\"long\""));
        for idx in [0, 1, 0] {
            exercise(&h, idx, switch(&h, idx));
        }
        assert_eq!(h.state.slot.lock().unwrap().switches, 2);
    }
}

#[test]
fn mind_reader_per_model_start_option_model_page_and_props_status() {
    if !in_interleave_child() {
        return;
    }
    let dir = super::nemochonk::checkpoint(NANO_PARAMS);
    let h_probe = service(1, &dir.0);
    let hidden = crate::engine::insight::hidden_width(&h_probe.state.models[0].spec);
    drop(h_probe);
    let mut h = service(1, &dir.0);
    {
        let st = Arc::get_mut(&mut h.state).unwrap();
        let ids = ["short".to_owned(), "long".to_owned()];
        let h6 = dir.0.join("h6");
        std::fs::write(&h6, []).unwrap();
        for (_, own) in &mut st.cfg.per_model {
            own.cards = Some("01:00.0".into());
            own.direct_family = None;
            own.test_load = Some(|m, cfg| {
                assert_eq!(
                    cfg.probes_file.is_some(),
                    options::get().probes_for(Some(&m.id)).is_some(),
                    "engine_config_of probes_file must agree with active model options for {}",
                    m.id
                );
                open(m, cfg).0
            });
        }
        let aliases = crate::server::direct::DirectAliases {
            ids: &ids,
            h6,
            profile: None,
        };
        crate::server::direct::prepare(&mut st.cfg, [None, None, None, None, None, Some(&aliases)]).unwrap();
        let routes = crate::server::direct::routes_of(
            &st.cfg,
            [None, None, None, None, None, Some(aliases)],
            None,
            None,
            false,
        )
        .unwrap();
        st.comparison = Some(crate::server::direct::Comparison::Aliases(routes));
    }

    let file = std::env::temp_dir().join(crate::observatory::new_id());
    std::fs::write(&file, crate::nic::probes::tests::file(hidden as usize, 1)).unwrap();
    crate::nic::probes::load(&file).unwrap();
    std::fs::remove_file(&file).unwrap();
    options::configure(options::Options {
        radar: true,
        observatory: true,
        probes_file: Some(file),
        probes_by_model: vec![("short".into(), options::PROBES_OFF.into())],
        ..Default::default()
    });
    // Also verify `with_configured_for` scopes startup / speculative planning per alias cleanly:
    options::begin_load();
    options::with_configured_for("short", || {
        assert!(!options::get().asks_probes());
        assert_eq!(options::get().probes_for(Some("short")), None);
    });
    options::with_configured_for("long", || {
        assert!(options::get().asks_probes());
        assert!(options::get().probes_for(Some("long")).is_some());
    });
    assert!(options::load_notes().is_empty());

    // 1. Model page (`setup`): `short` offers mind reader (`taps == 7`) unchecked (`disabled == 4`),
    //    while `long` offers mind reader (`taps == 7`) checked (`disabled == 0`).
    let (code, setup_raw) = h.post("/gaudium/engine", r#"{"action":"setup"}"#);
    assert_eq!(code, 200, "{setup_raw}");
    let setup_json = json::parse_json(&setup_raw).unwrap();
    let profiles = at(&setup_json, &["profiles"]).as_array().unwrap();
    assert_eq!(at(&profiles[0], &["taps"]).as_u64(), Some(7));
    assert_eq!(at(&profiles[0], &["disabled"]).as_u64(), Some(4));
    assert_eq!(at(&profiles[1], &["taps"]).as_u64(), Some(7));
    assert_eq!(at(&profiles[1], &["disabled"]).as_u64(), Some(0));

    let check_props = |h: &Harness, model: &str, want_on: bool, want_why: Option<&str>| {
        let (st, raw) = h.get(&format!("/props?model={model}"));
        assert_eq!(st, 200, "{raw}");
        let p = json::parse_json(&raw).unwrap();
        assert_eq!(
            at(&p, &["insight", "mind_reader", "enabled"]).as_bool(),
            Some(want_on),
            "{model}: {raw}"
        );
        match want_why {
            Some(substr) => assert!(
                s(&p, &["insight", "mind_reader", "unavailable"]).contains(substr),
                "{model}: {raw}"
            ),
            None => assert!(
                at(&p, &["insight", "mind_reader", "probes"])
                    .as_array()
                    .is_some_and(|a| !a.is_empty()),
                "{model}: {raw}"
            ),
        }
    };

    // 2. Before any load, `/props` reports each model's own mind-reader state.
    check_props(&h, "short", false, Some("--mind-reader <model id>=off"));
    check_props(&h, "long", true, None);

    let check_stream = |model: &str, mind_reader: bool| {
        let sock = send_raw(&h.state, CHAT, &request(model, "hello", 8, true, true, false));
        read_stream(sock, vec![], true, 8, mind_reader);
        // The stream can close before the lane session returns the engine. A tap change
        // during that interval correctly returns 409.
        wait_until("lane session did not return the engine after streaming", || {
            let slot = h.state.slot.lock().unwrap();
            slot.active_requests == 0 && slot.engine.is_some() && slot.switching_for.is_none()
        });
    };

    // 3. Load `short` with its startup default (`short=off`): 0 probe frames, and `/props?model=long`
    //    stays `enabled: true` even while `short` (with mind reader disabled) is resident!
    load(&h, 0);
    check_props(&h, "short", false, Some("--mind-reader <model id>=off"));
    check_props(&h, "long", true, None);
    check_stream("short", false);

    // 4. Turn mind reader ON for `short` from the model page (`disabled_taps: 0`) and reload.
    let settle = |h: &Harness, id: &str| {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let (_, body) = h.get("/gaudium/engine");
            let e = json::parse_json(&body).unwrap();
            if s(&e, &["resident"]) == id
                && s(&e, &["state"]) == "ready"
                && at(&e, &["load", "active"]).as_bool() == Some(false)
            {
                return;
            }
            assert!(Instant::now() < deadline, "{body}");
            std::thread::sleep(Duration::from_millis(10));
        }
    };
    let (code, body) = h.post(
        "/gaudium/engine",
        r#"{"action":"load","model":"short","disabled_taps":0,"client":"tab-1"}"#,
    );
    assert_eq!(code, 200, "{body}");
    settle(&h, "short");
    check_props(&h, "short", true, None);
    check_stream("short", true);

    // 5. Turn mind reader OFF for `long` from the model page (`disabled_taps: 4`) and reload:
    //    `long` reports `enabled: false` ("turned off for this model") and emits 0 probe frames,
    //    while `/props?model=short` still reports `short` as `enabled: true`!
    let (code, body) = h.post(
        "/gaudium/engine",
        r#"{"action":"load","model":"long","disabled_taps":4,"client":"tab-1"}"#,
    );
    assert_eq!(code, 200, "{body}");
    settle(&h, "long");
    check_props(&h, "long", false, Some("turned off for this model"));
    check_props(&h, "short", true, None);
    check_stream("long", false);
}
