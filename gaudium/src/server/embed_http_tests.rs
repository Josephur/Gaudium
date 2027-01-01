//! End-to-end HTTP tests for `/v1/embeddings` and `/embeddings` using `MockEngine`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use super::*;
use crate::model_spec::PoolingType;

static SEQ: AtomicU64 = AtomicU64::new(1);

pub(in crate::server) struct EmbedHarness {
    pub(super) h: Harness,
    _dirs: TempClean,
}

impl EmbedHarness {
    pub(in crate::server) fn server_config(&self) -> ServerConfig {
        self.h.state.cfg.clone()
    }
}

pub(super) struct TempClean(pub(super) Vec<PathBuf>);

impl Drop for TempClean {
    fn drop(&mut self) {
        for d in &self.0 {
            let _ = std::fs::remove_dir_all(d);
        }
    }
}

fn parsed(text: &str) -> JsonValue {
    json::parse_json(text).unwrap_or_else(|e| panic!("{e}: {text}"))
}

pub(super) fn make_temp_model(label: &str, is_embedding: bool, pooling: Option<&str>) -> PathBuf {
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "gaudium-embed-http-{label}-{}-{id}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let cfg = if is_embedding {
        r#"{
            "architectures": ["Qwen3VLForEmbedding"],
            "model_type": "qwen3vl",
            "hidden_size": 256,
            "intermediate_size": 512,
            "vocab_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "max_position_embeddings": 32768
        }"#
    } else {
        r#"{
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "hidden_size": 256,
            "intermediate_size": 512,
            "vocab_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "max_position_embeddings": 32768
        }"#
    };
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    std::fs::write(
        dir.join("tokenizer.json"),
        crate::tokenizer::test_tokenizer_json(&[
            ("<|endoftext|>", true),
            ("<|im_start|>", true),
            ("<|im_end|>", true),
        ]),
    )
    .unwrap();
    if is_embedding {
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"add_bos_token": false, "add_eos_token": true, "eos_token": "<|endoftext|>"}"#,
        )
        .unwrap();
        if let Some(p) = pooling {
            std::fs::create_dir_all(dir.join("1_Pooling")).unwrap();
            let mut flags = Vec::new();
            flags.push(format!(
                "\"pooling_mode_mean_tokens\":{}",
                p == "mean"
            ));
            flags.push(format!(
                "\"pooling_mode_cls_token\":{}",
                p == "cls"
            ));
            flags.push(format!(
                "\"pooling_mode_lasttoken\":{}",
                p == "last"
            ));
            std::fs::write(
                dir.join("1_Pooling/config.json"),
                format!("{{{}}}", flags.join(",")),
            )
            .unwrap();
        }
    }
    dir
}

pub(in crate::server) fn build_embed_harness(
    entries: &[(&str, bool, Option<&str>)],
    max_ctx: u64,
    embed_batch: u64,
    parallel: u64,
    per_model: Vec<(String, ModelRunOptions)>,
    api_key: Option<&str>,
) -> EmbedHarness {
    let mut dirs = Vec::new();
    let mut spec_entries = Vec::new();
    for (id, is_emb, pooling) in entries {
        let dir = make_temp_model(id, *is_emb, *pooling);
        spec_entries.push(ModelSpecEntry {
            id: (*id).to_string(),
            dir: dir.clone(),
        });
        dirs.push(dir);
    }

    let cfg = ServerConfig {
        dfusion: None,
        host: "127.0.0.1".into(),
        port: 0,
        models: spec_entries,
        kernels_dir: PathBuf::from("/nonexistent"),
        ui_dir: None,
        max_ctx,
        cache_dir: None,
        no_cache: true,
        lazy: true,
        mock_engine: Some(10_000.0),
        idle_park_secs: 0,
        queue_config: None,
        card_queue: None,
        api_key: api_key.map(str::to_string),
        a2ui: false,
        a2ui_prompt: None,
        ghost_drafts: false,
        verbose: false,
        debug_endpoints: false,
        xray: false,
        per_model,
        draft_k: Vec::new(),
        draft_tokens: None,
        draft_step: crate::engine::step_opts::StepOpts::default(),
        vision: false,
        vision_max_patches: DEFAULT_VISION_MAX_PATCHES,
        vision_max_tokens: DEFAULT_VISION_MAX_TOKENS,
        vision_host: false,
        vision_host_mb: 0,
        audio_max_tokens: DEFAULT_AUDIO_MAX_TOKENS,
        prefix_slots: 0,
        prefix_cache_asked: false,
        mcp_proxy: ProxyOptions::default(),
        pdf: crate::pdf::Limits::default(),
        tls_cert: None,
        tls_key: None,
        tls_http: crate::core::listener::PlainHttpMode::LsHttpRedirect,
        hsts_max_age: 0,
        http_head: Default::default(),
        ple_tier: None,
        cache_ram_bytes: None,
        parallel,
        max_choices: DEFAULT_MAX_CHOICES,
        profile: Vec::new(),
        response_store: ResponseStoreLimits::default(),
        files: Default::default(),
        batches: Default::default(),
        turn_prefill: false,
        vdec: crate::media::VdecConfig::default(),
        loop_guard: super::loop_guard::Config::default(),
        embed_batch,
        pooling: None,
        embeddings: false,
        switch_hold_secs: 0,
        exit_on_card_fault: None,
    };

    let mut reg = Vec::new();
    for entry in &cfg.models {
        let text = ModelText::open(&entry.dir).unwrap();
        let spec = text.spec().unwrap();
        let tok = Arc::new(text.tokenizer().unwrap());
        let (is_embedding, eb, pool) = embed_settings_of(&cfg, &entry.id, &spec).unwrap();
        let ctx_budget = super::ctx_budget::CtxBudget::of(&cfg, &entry.id);
        let mctx = served_max_ctx(&cfg, &entry.id, &entry.dir);
        let lanes = lanes_of(&cfg, &entry.id, &spec);
        let switch_hold = switch_hold_of(&cfg, &entry.id);
        let n_ctx_train = text.max_positions();
        reg.push(RegisteredModel {
            id: entry.id.clone(),
            dir: entry.dir.clone(),
            spec,
            tokenizer: tok,
            extra_eos_ids: Vec::new(),
            max_ctx: mctx,
            ctx_budget,
            gemma_closes_thought: false,
            chat: None,
            qwen4_protocol: false,
            tekken_meta: None,
            format: OutputFormat::default(),
            suppressed: Vec::new(),
            begin_id: None,
            images_left_out: None,
            gen_defaults: SamplerDefaults::FALLBACK,
            vision: None,
            n_ctx_train,
            n_ctx_max: n_ctx_train,
            audio: None,
            lanes,
            cards: 1,
            text,
            is_embedding,
            embed_batch: eb,
            pooling: pool,
            switch_hold,
        });
    }

    let n = reg.len();
    let state = Arc::new(AppState {
        ui_page: Default::default(),
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        images: None,
        refused: Refusals::new(),
        dfusion: None,
        comparison: None,
        cfg,
        models: reg,
        slot: Mutex::new(EngineSlot {
            weight_selection: Default::default(),
            engine: None,
            resident_idx: None,
            lifecycle: Lifecycle::Parked,
            detail: String::new(),
            since: Instant::now(),
            last_activity: Instant::now(),
            admin_parked: false,
            hold: false,
            active_requests: 0,
            waiting: vec![0; n],
            switches: 0,
            last_switch_s: None,
            disabled_taps: Default::default(),
            live_views: Default::default(),
            loaded_taps_off: 0,
            loads: Default::default(),
            switching_for: None,
            last_warmup_s: None,
            last_live_json: None,
            last_request_json: None,
            hbm_bytes: None,
            facts: None,
            prefix_monitor: None,
            prefix: None,
            host_tier: None,
            idle_due: false,
            insight_off: vec![None; n],
            teardown_failed: None,
        }),
        card_op: Mutex::new(()),
        card: None,
        cancels: Mutex::new(HashMap::new()),
        next_req_id: AtomicU64::new(1),
        hub: EventHub::new(),
        dtypes: Mutex::new(HashMap::new()),
        turns: TurnQueue::default(),
        proxy: proxy::McpProxy::disabled(),
        tls: None,
        host_cache: None,
        lanes: lanes::LaneHub::new(n),
        recent: requests::RecentRequests::new(requests::RECENT_REQUESTS),
        insight_ctx: Mutex::new(insight::Contexts::default()),
        stream_heartbeat_ms: AtomicU64::new(SSE_HEARTBEAT_MS),
        responses: response_store::ResponseStore::new(ResponseStoreLimits::default()),
        files: None,
        batches: None,
        turn: super::turn_prefill::TurnPrefill::default(),
        fault_exit: Default::default(),
        refused_prompts: Default::default(),
        media: Mutex::new(
            crate::media::MediaRuntime::for_tests(32),
        ),
        embeds: embeddings::EmbedHub::new(n),
    });

    EmbedHarness {
        h: Harness {
            state,
            replies: Arc::new(Mutex::new(VecDeque::new())),
            prompts: Arc::new(Mutex::new(Vec::new())),
            images: Arc::new(Mutex::new(Vec::new())),
            tier: Arc::new(Mutex::new(ScriptedTier::default())),
        },
        _dirs: TempClean(dirs),
    }
}

fn floats_of(v: &JsonValue, idx: usize) -> Vec<f32> {
    at(v, &["data", &idx.to_string(), "embedding"])
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

#[test]
fn embeddings_endpoint_handles_text_arrays_token_ids_base64_and_mrl_dimensions() {
    let eh = build_embed_harness(
        &[("qwen3-emb", true, Some("last"))],
        4096,
        512,
        4,
        Vec::new(),
        None,
    );

    // 1. Single string and alias /embeddings
    let (st, body) = eh.h.post("/v1/embeddings", r#"{"input":"Hello"}"#);
    assert_eq!(st, 200, "{body}");
    let v = parsed(&body);
    assert_eq!(s(&v, &["object"]), "list");
    assert_eq!(s(&v, &["model"]), "qwen3-emb");
    let vec_hi = floats_of(&v, 0);
    assert_eq!(vec_hi.len(), 256);
    let norm: f64 = vec_hi.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    assert!((norm - 1.0).abs() < 1e-4, "norm={norm}");

    // 2. Empty string still gets trailing EOS token -> prompt_tokens = 1
    let (st, empty_body) = eh.h.post("/embeddings", r#"{"model":"qwen3-emb","input":""}"#);
    assert_eq!(st, 200, "{empty_body}");
    let ev = parsed(&empty_body);
    assert_eq!(at(&ev, &["usage", "prompt_tokens"]).as_u64(), Some(1));
    assert_eq!(at(&ev, &["usage", "total_tokens"]).as_u64(), Some(1));

    // 3. Batch of strings and base64 encoding roundtrip
    let (st, float_batch) = eh.h.post("/v1/embeddings", r#"{"input":["Hello","world"]}"#);
    assert_eq!(st, 200, "{float_batch}");
    let fb = parsed(&float_batch);
    let f0 = floats_of(&fb, 0);
    let f1 = floats_of(&fb, 1);
    assert_eq!(f0, vec_hi);

    let (st, b64_batch) = eh.h.post(
        "/v1/embeddings",
        r#"{"input":["Hello","world"],"encoding_format":"base64"}"#,
    );
    assert_eq!(st, 200, "{b64_batch}");
    let bb = parsed(&b64_batch);
    for (idx, exp) in [(0, &f0), (1, &f1)] {
        let raw_b64 = s(&bb, &["data", &idx.to_string(), "embedding"]);
        let bytes = crate::vision::media::base64_decode(&raw_b64).unwrap();
        let got: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(&got, exp);
    }

    // 4. Token-ID array & nested token-ID arrays (exact tokens, no automatic EOS appended)
    let eos = eh.h.state.models[0].tokenizer.token_id("<|endoftext|>").unwrap();
    let tok_ids = eh.h.state.models[0]
        .text
        .encode_embedding_text(&eh.h.state.models[0].tokenizer, "Hello");
    assert_eq!(*tok_ids.last().unwrap(), eos);
    let ids_json = format!(
        "[{}]",
        tok_ids.iter().map(ToString::to_string).collect::<Vec<_>>().join(",")
    );
    let (st, id_body) = eh.h.post("/v1/embeddings", &format!(r#"{{"input":{ids_json}}}"#));
    assert_eq!(st, 200, "{id_body}");
    let iv = parsed(&id_body);
    assert_eq!(floats_of(&iv, 0), f0);

    let (st, batch_ids_body) = eh.h.post("/v1/embeddings", r#"{"input":[[1,2],[3,4,5]]}"#);
    assert_eq!(st, 200, "{batch_ids_body}");
    let biv = parsed(&batch_ids_body);
    assert_eq!(at(&biv, &["usage", "prompt_tokens"]).as_u64(), Some(5));
    assert_eq!(at(&biv, &["data"]).as_array().unwrap().len(), 2);

    // 5. MRL dimensions & explicit pooling override
    let (st, mrl_body) = eh.h.post("/v1/embeddings", r#"{"input":"Hello","dimensions":64}"#);
    assert_eq!(st, 200, "{mrl_body}");
    let mrl = floats_of(&parsed(&mrl_body), 0);
    assert_eq!(mrl.len(), 64);
    let mrl_norm: f64 = mrl.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    assert!((mrl_norm - 1.0).abs() < 1e-4);

    let (st, mean_body) = eh.h.post(
        "/v1/embeddings",
        r#"{"input":"Hello world","pooling_type":"mean"}"#,
    );
    assert_eq!(st, 200, "{mean_body}");
    let (st, last_body) = eh.h.post(
        "/v1/embeddings",
        r#"{"input":"Hello world","pooling_type":"last"}"#,
    );
    assert_eq!(st, 200, "{last_body}");
    assert_ne!(floats_of(&parsed(&mean_body), 0), floats_of(&parsed(&last_body), 0));

    // 6. Malformed requests return HTTP 400
    for bad in [
        r#"{"input":[]}"#,
        r#"{"input":[[]]}"#,
        r#"{"input":[-1]}"#,
        r#"{"input":[9999]}"#,
        r#"{"input":"hi","dimensions":0}"#,
        r#"{"input":"hi","dimensions":9999}"#,
        r#"{"input":"hi","encoding_format":"int8"}"#,
        r#"{"input":"hi","pooling_type":"bogus"}"#,
        r#"{"model":"qwen3-emb"}"#,
    ] {
        let (st, err_body) = eh.h.post("/v1/embeddings", bad);
        assert_eq!(st, 400, "bad={bad} -> {err_body}");
    }
}

#[test]
fn context_overflow_emits_exact_exceed_context_size_error_json() {
    let eh = build_embed_harness(
        &[("qwen3-emb", true, Some("last"))],
        512,
        512,
        2,
        Vec::new(),
        None,
    );
    assert_eq!(eh.h.state.models[0].max_ctx, 512);
    let over: Vec<String> = (0..520).map(|i| (i % 100).to_string()).collect();
    let body = format!(r#"{{"input":[{}]}}"#, over.join(","));
    let (st, err_body) = eh.h.post("/v1/embeddings", &body);
    assert_eq!(st, 400, "{err_body}");
    let v = parsed(&err_body);
    assert_eq!(at(&v, &["error", "code"]).as_u64(), Some(400));
    assert_eq!(s(&v, &["error", "type"]), "exceed_context_size_error");
    assert_eq!(at(&v, &["error", "n_prompt_tokens"]).as_u64(), Some(520));
    assert_eq!(at(&v, &["error", "n_ctx"]).as_u64(), Some(512));
    assert_eq!(
        s(&v, &["error", "message"]),
        "request (520 tokens) exceeds the available context size (512 tokens), try increasing it"
    );
}

#[test]
fn props_slots_models_and_api_key_auth_reflect_per_model_batch_ctx_and_parallel() {
    let per_model = vec![
        (
            "emb".to_string(),
            ModelRunOptions {
                max_ctx: Some(512),
                embed_batch: Some(512),
                parallel: Some(6),
                pooling: Some(PoolingType::Mean),
                ..Default::default()
            },
        ),
        (
            "emb_long".to_string(),
            ModelRunOptions {
                max_ctx: Some(512),
                embed_batch: Some(256),
                parallel: Some(2),
                ..Default::default()
            },
        ),
    ];
    let eh = build_embed_harness(
        &[("emb", true, Some("last")), ("emb_long", true, Some("last"))],
        8192,
        512,
        2,
        per_model,
        Some("secret-key"),
    );
    // max_ctx > embed_batch aligns to KV_CHUNK (4096) for long-KV fallback
    assert_eq!(eh.h.state.models[1].max_ctx, 4096);

    // Auth check: unauthenticated /v1/embeddings -> 401
    let (st, _) = eh.h.post("/v1/embeddings", r#"{"input":"hi"}"#);
    assert_eq!(st, 401);
    let (st, ok_body) = eh.h.exchange_with(
        "POST",
        "/v1/embeddings",
        "Authorization: Bearer secret-key\r\n",
        r#"{"input":"hi"}"#,
    );
    assert_eq!(st, 200, "{ok_body}");

    let (st, props_txt) = eh.h.exchange_with(
        "GET",
        "/props",
        "Authorization: Bearer secret-key\r\n",
        "",
    );
    assert_eq!(st, 200, "{props_txt}");
    let props = parsed(&props_txt);
    assert_eq!(
        at(&props, &["default_generation_settings", "n_ctx"]).as_u64(),
        Some(512)
    );
    assert_eq!(at(&props, &["total_slots"]).as_u64(), Some(6));
    assert_eq!(at(&props, &["embedding"]).as_bool(), Some(true));
    assert_eq!(s(&props, &["pooling"]), "mean");
    assert_eq!(at(&props, &["embed_batch"]).as_u64(), Some(512));

    let (st, slots_txt) = eh.h.exchange_with(
        "GET",
        "/slots",
        "Authorization: Bearer secret-key\r\n",
        "",
    );
    assert_eq!(st, 200, "{slots_txt}");
    let slots = parsed(&slots_txt);
    assert_eq!(slots.as_array().unwrap().len(), 6);
    assert_eq!(at(&slots, &["0", "n_ctx"]).as_u64(), Some(512));
    assert!(at(&slots, &["0"]).get("kv_cache").is_none());

    let (st, models_txt) = eh.h.exchange_with(
        "GET",
        "/v1/models",
        "Authorization: Bearer secret-key\r\n",
        "",
    );
    assert_eq!(st, 200, "{models_txt}");
    let models = parsed(&models_txt);
    assert_eq!(
        at(&models, &["data", "0", "meta", "embedding"]).as_bool(),
        Some(true)
    );
    assert_eq!(s(&models, &["data", "0", "meta", "pooling"]), "mean");
}

#[test]
fn concurrent_requests_coalesce_in_embed_hub_with_identical_outputs() {
    let eh = build_embed_harness(
        &[("emb", true, Some("last"))],
        4096,
        512,
        8,
        Vec::new(),
        None,
    );
    let mut reference = Vec::new();
    for i in 0..8 {
        let prompt = format!("concurrent query number {i}");
        let (st, body) = eh.h.post("/v1/embeddings", &format!(r#"{{"input":"{prompt}"}}"#));
        assert_eq!(st, 200, "{body}");
        reference.push(floats_of(&parsed(&body), 0));
    }

    // Hold `card_op` briefly so all 8 client requests enter `EmbedHub` before driver executes
    let op = eh.h.state.card_op.lock().unwrap();
    let outputs: Vec<Vec<f32>> = std::thread::scope(|sc| {
        let handles: Vec<_> = (0..8)
            .map(|i| {
                let h = &eh.h;
                sc.spawn(move || {
                    let prompt = format!("concurrent query number {i}");
                    let (st, body) = h.post("/v1/embeddings", &format!(r#"{{"input":"{prompt}"}}"#));
                    assert_eq!(st, 200, "{body}");
                    floats_of(&parsed(&body), 0)
                })
            })
            .collect();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while eh.h.state.embeds.sessions() == 0 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        std::thread::sleep(Duration::from_millis(15));
        drop(op);
        handles.into_iter().map(|t| t.join().unwrap()).collect()
    });
    assert_eq!(outputs, reference);
}

/// Only a text the model had to close for is one its client is told not to send again by itself.
#[test]
fn a_text_that_costs_a_load_is_not_to_be_sent_again() {
    use crate::engine::direct_close::{Failed, NOT_FINITE};
    let eh = build_embed_harness(&[("emb", true, Some("last"))], 1024, 512, 1, Vec::new(), None);
    for (why, last) in [(Failed::not_finite(false).to_string(), true), (NOT_FINITE.to_string(), false)] {
        let op = eh.h.state.card_op.lock().unwrap();
        let mut c = send_raw(&eh.h.state, "/v1/embeddings", r#"{"model":"emb","input":"hello"}"#);
        wait_until("request is queued", || eh.h.state.embeds.oldest(0).is_some());
        eh.h.state.embeds.fail_waiting(0, &why);
        let mut raw = String::new();
        c.read_to_string(&mut raw).unwrap();
        assert!(raw.contains("HTTP/1.1 500") && raw.contains(NOT_FINITE), "{raw}");
        assert_eq!(raw.to_ascii_lowercase().contains("x-should-retry: false"), last, "{raw}");
        drop(op);
    }
}

/// A request whose client left is dropped before the card runs it; one whose client closed only
/// its sending side is answered.
#[test]
fn an_embedding_request_ends_when_its_client_leaves() {
    let eh = build_embed_harness(&[("emb", true, Some("last"))], 1024, 512, 1, Vec::new(), None);
    let queued = || eh.h.state.embeds.oldest(0).is_some();
    let send = || send_raw(&eh.h.state, "/v1/embeddings", r#"{"model":"emb","input":"hello"}"#);

    let op = eh.h.state.card_op.lock().unwrap();
    let mut c = send();
    wait_until("request is queued", queued);
    c.shutdown(std::net::Shutdown::Write).unwrap();
    std::thread::sleep(super::super::conn::CLIENT_CHECK * 4);
    drop(op);
    let mut raw = String::new();
    c.read_to_string(&mut raw).unwrap();
    assert!(raw.starts_with("HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200"), "{raw}");
    assert_eq!(raw.matches("100 Continue").count(), 1, "{raw}");

    let _op = eh.h.state.card_op.lock().unwrap();
    let c = send();
    wait_until("request is queued", queued);
    assert!(eh.h.state.embeds.drop_cancelled(0), "its client waits");
    drop(c);
    wait_until("the request is cancelled", || !eh.h.state.embeds.drop_cancelled(0));
}

#[test]
fn mixed_server_isolates_chat_and_embedding_endpoints() {
    let eh = build_embed_harness(
        &[("chat", false, None), ("emb", true, Some("last"))],
        4096,
        512,
        4,
        Vec::new(),
        None,
    );

    // Embedding endpoint rejects generative model, accepts embedding model
    let (st, err) = eh.h.post("/v1/embeddings", r#"{"model":"chat","input":"hi"}"#);
    assert_eq!(st, 400, "{err}");
    assert!(err.contains("not an embedding model"), "{err}");

    let (st, ok) = eh.h.post("/v1/embeddings", r#"{"model":"emb","input":"hi"}"#);
    assert_eq!(st, 200, "{ok}");

    // Chat/Completions/Messages/Responses reject embedding model
    let (st, err) = eh.h.post(
        "/v1/chat/completions",
        r#"{"model":"emb","messages":[{"role":"user","content":"hi"}]}"#,
    );
    assert_eq!(st, 400, "{err}");
    assert!(err.contains("embedding model"), "{err}");

    let (st, err) = eh.h.post(
        "/v1/completions",
        r#"{"model":"emb","prompt":"hi"}"#,
    );
    assert_eq!(st, 400, "{err}");
    assert!(err.contains("embedding model"), "{err}");

    let (st, err) = eh.h.post(
        "/v1/messages",
        r#"{"model":"emb","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#,
    );
    assert_eq!(st, 400, "{err}");
    assert!(err.contains("embedding model"), "{err}");

    let (st, err) = eh.h.post(
        "/v1/responses",
        r#"{"model":"emb","input":"hi"}"#,
    );
    assert_eq!(st, 400, "{err}");
    assert!(err.contains("embedding model"), "{err}");
}

#[test]
fn switch_hold_keeps_embedding_model_resident_for_hold_window_then_swaps_cleanly() {
    use std::io::Read;
    // Longer than a loaded host needs for the steps below: the test ends the hold itself.
    const HOLD: u64 = 60;

    let per_model = vec![(
        "emb".to_string(),
        ModelRunOptions {
            switch_hold_secs: Some(HOLD),
            ..Default::default()
        },
    )];
    let eh = build_embed_harness(
        &[("chat", false, None), ("emb", true, Some("last"))],
        4096,
        512,
        2,
        per_model,
        None,
    );
    eh.h.state.stream_heartbeat_ms.store(30, Ordering::Relaxed);
    assert_eq!(eh.h.state.models[0].lanes, 2);

    // 1. Load the embedding model and inspect /gaudium/engine status.
    let (st, ok) = eh.h.post("/v1/embeddings", r#"{"model":"emb","input":"warm"}"#);
    assert_eq!(st, 200, "{ok}");

    let (st, eng_txt) = eh.h.get("/gaudium/engine");
    assert_eq!(st, 200, "{eng_txt}");
    let eng = parsed(&eng_txt);
    assert_eq!(s(&eng, &["resident"]), "emb");
    assert_eq!(at(&eng, &["models", "0", "switch_hold_s"]).as_u64(), Some(0));
    assert_eq!(at(&eng, &["models", "1", "switch_hold_s"]).as_u64(), Some(HOLD));
    assert!(
        at(&eng, &["switch_hold_left_s"]).as_u64().unwrap_or(0) >= 1,
        "{eng_txt}"
    );

    // 2. Send a streamed chat request in lane mode while emb's hold is active.
    let mut c = send_raw(
        &eh.h.state,
        "/v1/chat/completions",
        r#"{"model":"chat","stream":true,"max_tokens":16,"messages":[{"role":"user","content":"Hello"}]}"#,
    );
    c.set_read_timeout(Some(Duration::from_secs(15))).unwrap();

    // Wait for at least one SSE keep-alive comment while the chat request waits on the hold.
    let mut raw = Vec::new();
    read_until_count(&mut c, &mut raw, ": keep-alive\n\n", 1);
    assert!(
        sse_events(&raw).is_empty(),
        "chat should not start generating during hold: {}",
        String::from_utf8_lossy(&raw)
    );

    // 3. Fire 4 separate embedding requests (> group_max_skips = 3) during the active hold; all
    //    must complete immediately on resident emb without swapping to chat yet.
    for i in 0..4 {
        let (st, body) = eh
            .h
            .post("/v1/embeddings", &format!(r#"{{"model":"emb","input":"burst-{i}"}}"#));
        assert_eq!(st, 200, "burst-{i}: {body}");
    }
    let (_, eng_mid) = eh.h.get("/gaudium/engine");
    assert_eq!(s(&parsed(&eng_mid), &["resident"]), "emb", "{eng_mid}");

    // 4. Once the hold is over (the load is made one hold older), the waiting chat request swaps
    //    to chat and streams its reply.
    {
        let mut slot = eh.h.state.slot.lock().unwrap();
        slot.since = slot.since.checked_sub(Duration::from_secs(HOLD)).unwrap();
    }
    c.read_to_end(&mut raw).unwrap();
    let (status, _, body) = split_response(&raw);
    assert_eq!(status, 200, "{body}");
    assert!(body.contains(": keep-alive\n\n"), "{body}");
    let stream_out = collect_chat_stream(&body);
    assert!(stream_out.done, "{body}");
    assert!(stream_out.content.contains("Mock reply"), "{body}");

    let (_, eng_after) = eh.h.get("/gaudium/engine");
    let eng_after_v = parsed(&eng_after);
    assert_eq!(s(&eng_after_v, &["resident"]), "chat", "{eng_after}");
    assert_eq!(at(&eng_after_v, &["switch_hold_left_s"]).as_u64(), Some(0));
}

#[test]
fn switch_hold_honors_cancel_without_swapping_and_allows_explicit_admin_load() {
    for parallel in [2u64, 1u64] {
        let per_model = vec![(
            "emb".to_string(),
            ModelRunOptions {
                switch_hold_secs: Some(30),
                ..Default::default()
            },
        )];
        let eh = build_embed_harness(
            &[("chat", false, None), ("emb", true, Some("last"))],
            4096,
            512,
            parallel,
            per_model,
            None,
        );
        let (st, ok) = eh.h.post("/v1/embeddings", r#"{"model":"emb","input":"warm"}"#);
        assert_eq!(st, 200, "{ok}");

        // Park a streamed chat request behind emb's 30s hold, then cancel it via /control.
        let t0 = Instant::now();
        let (cancel_st, chat_status, chat_body) = std::thread::scope(|sc| {
            let chat_fut = sc.spawn(|| {
                eh.h.post(
                    "/v1/chat/completions",
                    r#"{"model":"chat","stream":true,"max_tokens":16,"messages":[{"role":"user","content":"Cancel me"}]}"#,
                )
            });
            let id = eh.h.queued_request("");
            let deadline = Instant::now() + Duration::from_secs(5);
            while eh.h.state.slot.lock().unwrap().waiting[0] == 0 && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(2));
            }
            assert!(eh.h.state.slot.lock().unwrap().waiting[0] > 0);
            let (cst, cbody) = eh
                .h
                .post("/v1/chat/completions/control", &format!(r#"{{"id":"{id}"}}"#));
            assert!(cbody.contains("true"), "{cbody}");
            let (st, body) = chat_fut.join().unwrap();
            (cst, st, body)
        });
        assert_eq!(cancel_st, 200);
        assert!(
            t0.elapsed() < Duration::from_secs(3),
            "parallel={parallel}: cancel waited for 30s switch hold ({:?})",
            t0.elapsed()
        );
        assert_eq!(chat_status, 200, "{chat_body}");
        assert!(
            chat_body.contains("cancelled"),
            "parallel={parallel}: expected cancelled stream error: {chat_body}"
        );

        // Resident model must remain emb with 0 switches.
        let (_, eng_after_cancel) = eh.h.get("/gaudium/engine");
        let v = parsed(&eng_after_cancel);
        assert_eq!(s(&v, &["resident"]), "emb", "{eng_after_cancel}");
        assert_eq!(at(&v, &["switches"]).as_u64(), Some(0), "{eng_after_cancel}");

        // Explicit admin /models/load bypasses the 30s hold immediately.
        let (lst, lbody) = eh.h.post("/models/load", r#"{"model":"chat"}"#);
        assert_eq!(lst, 200, "{lbody}");
        let (_, eng_after_load) = eh.h.get("/gaudium/engine");
        let v2 = parsed(&eng_after_load);
        assert_eq!(s(&v2, &["resident"]), "chat", "{eng_after_load}");
        assert_eq!(at(&v2, &["switches"]).as_u64(), Some(1), "{eng_after_load}");
    }
}

/// Everything the model screen reads, for each model, with the engine empty and with one loaded:
/// no read loads, stops or changes a model. Only the `load` action does, and the engine record
/// then says who asked.
#[test]
fn the_model_screens_reads_never_touch_the_engine_and_a_load_names_who_asked() {
    let eh = build_embed_harness(&[("chat", false, None), ("emb", true, Some("last"))], 4096, 512, 1, vec![], None);
    let h = &eh.h;
    let engine = || parsed(&h.get("/gaudium/engine").1);
    let act = |body: &str| h.post("/gaudium/engine", body);
    let read_all = || {
        for path in ["/gaudium/engine", "/gaudium/dfusion", "/gaudium/live", "/gaudium/ui", "/props", "/v1/models"] {
            assert_eq!(h.get(path).0, 200, "{path}");
        }
        let (st, catalog) = act(r#"{"action":"setup"}"#);
        assert_eq!(st, 200, "{catalog}");
        for id in ["chat", "emb"] {
            // (the registry is off here: over HTTP these two are refused, and answered below)
            for action in ["heads", "context_limits"] {
                act(&format!(r#"{{"action":"{action}","id":"{id}"}}"#));
            }
            act(r#"{"action":"management"}"#);
            h.get(&format!("/props?model={id}"));
            super::context::describe(&h.state, &h.state.cfg, id).unwrap();
            let _ = super::registry::heads(&h.state, id, None, &[]);
        }
        parsed(&catalog)
    };
    let slot = || {
        let s = h.state.slot.lock().unwrap();
        (s.lifecycle.as_str(), s.resident_idx, s.switching_for, s.switches, s.engine.is_some(), s.disabled_taps.clone())
    };
    let settle = |id: &str| {
        let t0 = Instant::now();
        loop {
            let e = engine();
            if s(&e, &["resident"]) == id && at(&e, &["load", "active"]).as_bool() == Some(false) {
                return e;
            }
            assert!(t0.elapsed() < Duration::from_secs(10), "{}", e.dump());
            std::thread::sleep(Duration::from_millis(10));
        }
    };

    let empty = slot();
    let catalog = read_all();
    assert_eq!(slot(), empty, "a read changed the empty engine");
    assert!(matches!(at(&engine(), &["load"]), JsonValue::Null));
    // the screen gets the context set for the entry and the model's own maximum apart
    let row = &catalog.get("profiles").unwrap().as_array().unwrap()[0];
    assert!(at(row, &["contextMax"]).as_u64() >= at(row, &["context"]).as_u64(), "{}", row.dump());
    assert_eq!(at(row, &["modelMax"]).as_u64(), h.state.models[0].n_ctx_max);

    // a name that is not served loads nothing (it used to load the first model)
    let (st, body) = act(r#"{"action":"load","model":"no-such-model"}"#);
    assert_eq!(st, 400, "{body}");
    assert_eq!(slot(), empty);

    // the button's load names its page
    let (st, body) = act(r#"{"action":"load","model":"chat","disabled_taps":0,"client":"tab-7"}"#);
    assert_eq!(st, 200, "{body}");
    let e = settle("chat");
    assert_eq!((s(&e, &["load", "by"]), s(&e, &["load", "client"])), ("screen", "tab-7"), "{}", e.dump());

    let ready = slot();
    read_all();
    assert_eq!(slot(), ready, "a read changed the loaded engine");

    // a request for the other model is shown as that, not as the page's
    assert_eq!(h.post("/v1/embeddings", r#"{"model":"emb","input":"x"}"#).0, 200);
    let e = settle("emb");
    assert_eq!((s(&e, &["load", "model"]), s(&e, &["load", "by"]), s(&e, &["load", "client"])), ("emb", "request", ""));
    // and so is another program's
    assert_eq!(h.post("/models/load", r#"{"model":"chat"}"#).0, 200);
    assert_eq!(s(&settle("chat"), &["load", "by"]), "program");
}

#[test]
fn gguf_embedding_models_endpoint_reports_disk_and_card_formats_and_two_aliases() {
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let root = std::env::temp_dir().join(format!("gaudium-gguf-http-{}-{id}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let gguf = root.join("Qwen3-VL-Embedding-8B-Q8_0.gguf");
    crate::gguf::qwen3::fixture::write_gguf(
        &gguf,
        &crate::gguf::qwen3::fixture::Qwen3GgufOpts::compact_embed(),
    );
    let chat_dir = make_temp_model("gguf-chat-peer", false, None);
    let _clean = TempClean(vec![root.clone(), chat_dir.clone()]);

    let mut fp8_opts = ModelRunOptions::default();
    fp8_opts.precision = Some(crate::engine::fp8_graph::WeightPrecision::Fp8);
    fp8_opts.pooling = Some(PoolingType::Mean);
    fp8_opts.embed_batch = Some(512);
    fp8_opts.max_ctx = Some(32_768);
    fp8_opts.parallel = Some(1);

    let mut bf16_opts = ModelRunOptions::default();
    bf16_opts.precision = Some(crate::engine::fp8_graph::WeightPrecision::Bf16);
    bf16_opts.embed_batch = Some(1024);
    bf16_opts.max_ctx = Some(65_536);
    bf16_opts.parallel = Some(16);
    bf16_opts.switch_hold_secs = Some(90);

    let cfg = ServerConfig {
        dfusion: None,
        host: "127.0.0.1".into(),
        port: 0,
        models: vec![
            ModelSpecEntry { id: "qwen3vl-embed".into(), dir: gguf.clone() },
            ModelSpecEntry { id: "qwen3vl-embed-fp8".into(), dir: gguf.clone() },
            ModelSpecEntry { id: "chat".into(), dir: chat_dir.clone() },
        ],
        kernels_dir: PathBuf::from("/nonexistent"),
        ui_dir: None,
        max_ctx: 65_536,
        cache_dir: None,
        no_cache: true,
        lazy: true,
        mock_engine: Some(10_000.0),
        idle_park_secs: 0,
        queue_config: None,
        card_queue: None,
        api_key: None,
        a2ui: false,
        a2ui_prompt: None,
        ghost_drafts: false,
        verbose: false,
        debug_endpoints: false,
        xray: false,
        per_model: vec![
            ("qwen3vl-embed".into(), bf16_opts),
            ("qwen3vl-embed-fp8".into(), fp8_opts),
        ],
        draft_k: Vec::new(),
        draft_tokens: None,
        draft_step: crate::engine::step_opts::StepOpts::default(),
        vision: false,
        vision_max_patches: DEFAULT_VISION_MAX_PATCHES,
        vision_max_tokens: DEFAULT_VISION_MAX_TOKENS,
        vision_host: false,
        vision_host_mb: 0,
        audio_max_tokens: DEFAULT_AUDIO_MAX_TOKENS,
        prefix_slots: 0,
        prefix_cache_asked: false,
        mcp_proxy: ProxyOptions::default(),
        pdf: crate::pdf::Limits::default(),
        tls_cert: None,
        tls_key: None,
        tls_http: crate::core::listener::PlainHttpMode::LsHttpRedirect,
        hsts_max_age: 0,
        http_head: Default::default(),
        ple_tier: None,
        cache_ram_bytes: None,
        parallel: 2,
        max_choices: DEFAULT_MAX_CHOICES,
        profile: Vec::new(),
        response_store: ResponseStoreLimits::default(),
        files: Default::default(),
        batches: Default::default(),
        turn_prefill: false,
        vdec: crate::media::VdecConfig::default(),
        loop_guard: super::loop_guard::Config::default(),
        embed_batch: 512,
        pooling: None,
        embeddings: false,
        switch_hold_secs: 0,
        exit_on_card_fault: None,
    };

    let mut reg = Vec::new();
    for entry in &cfg.models {
        let text = ModelText::open(&entry.dir).unwrap();
        let spec = text.spec().unwrap();
        let tok = Arc::new(text.tokenizer_for(&spec).unwrap());
        let (is_embedding, eb, pool) = embed_settings_of(&cfg, &entry.id, &spec).unwrap();
        let ctx_budget = super::ctx_budget::CtxBudget::of(&cfg, &entry.id);
        let mctx = served_max_ctx(&cfg, &entry.id, &entry.dir);
        let lanes = lanes_of(&cfg, &entry.id, &spec);
        let switch_hold = switch_hold_of(&cfg, &entry.id);
        let n_ctx_train = text.max_positions();
        reg.push(RegisteredModel {
            id: entry.id.clone(),
            dir: entry.dir.clone(),
            spec,
            tokenizer: tok,
            extra_eos_ids: Vec::new(),
            max_ctx: mctx,
            ctx_budget,
            gemma_closes_thought: false,
            chat: None,
            qwen4_protocol: false,
            tekken_meta: None,
            format: OutputFormat::default(),
            suppressed: Vec::new(),
            begin_id: None,
            images_left_out: None,
            gen_defaults: SamplerDefaults::FALLBACK,
            vision: None,
            n_ctx_train,
            n_ctx_max: n_ctx_train,
            audio: None,
            lanes,
            cards: 1,
            text,
            is_embedding,
            embed_batch: eb,
            pooling: pool,
            switch_hold,
        });
    }
    assert_eq!(reg[0].embed_batch, 1024);
    assert_eq!(reg[0].switch_hold, Duration::from_secs(90));
    assert_eq!(reg[1].pooling, PoolingType::Mean);

    let n = reg.len();
    let state = Arc::new(AppState {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        images: None,
        ui_page: Default::default(),
        refused: Refusals::new(),
        dfusion: None,
        comparison: None,
        cfg,
        models: reg,
        slot: Mutex::new(EngineSlot {
            weight_selection: Default::default(),
            engine: None,
            resident_idx: None,
            lifecycle: Lifecycle::Parked,
            detail: String::new(),
            since: Instant::now(),
            last_activity: Instant::now(),
            admin_parked: false,
            hold: false,
            active_requests: 0,
            waiting: vec![0; n],
            switches: 0,
            last_switch_s: None,
            disabled_taps: Default::default(),
            live_views: Default::default(),
            loaded_taps_off: 0,
            loads: Default::default(),
            switching_for: None,
            last_warmup_s: None,
            last_live_json: None,
            last_request_json: None,
            hbm_bytes: None,
            facts: None,
            prefix_monitor: None,
            prefix: None,
            host_tier: None,
            idle_due: false,
            insight_off: vec![None; n],
            teardown_failed: None,
        }),
        card_op: Mutex::new(()),
        card: None,
        cancels: Mutex::new(HashMap::new()),
        next_req_id: AtomicU64::new(1),
        hub: EventHub::new(),
        dtypes: Mutex::new(HashMap::new()),
        turns: TurnQueue::default(),
        proxy: proxy::McpProxy::disabled(),
        tls: None,
        host_cache: None,
        lanes: lanes::LaneHub::new(n),
        recent: requests::RecentRequests::new(requests::RECENT_REQUESTS),
        insight_ctx: Mutex::new(insight::Contexts::default()),
        stream_heartbeat_ms: AtomicU64::new(SSE_HEARTBEAT_MS),
        responses: response_store::ResponseStore::new(ResponseStoreLimits::default()),
        files: None,
        batches: None,
        turn: super::turn_prefill::TurnPrefill::default(),
        fault_exit: Default::default(),
        refused_prompts: Default::default(),
        media: Mutex::new(crate::media::MediaRuntime::for_tests(32)),
        embeds: embeddings::EmbedHub::new(n),
    });

    // Check /v1/models reports disk/card formats and context_budget for multi-slot GGUF aliases.
    let v_bf16 = parsed(&state.model_entry_json(0));
    assert_eq!(s(&v_bf16, &["meta", "precision"]), "bf16");
    assert_eq!(s(&v_bf16, &["meta", "weights_on_disk"]), "GGUF Q8_0");
    assert_eq!(at(&v_bf16, &["meta", "embedding"]).as_bool(), Some(true));
    assert_eq!(at(&v_bf16, &["meta", "context_budget", "total"]).as_u64(), Some(65_536));
    assert_eq!(at(&v_bf16, &["meta", "context_budget", "slots"]).as_u64(), Some(16));
    assert_eq!(at(&v_bf16, &["meta", "context_budget", "per_slot"]).as_u64(), Some(4_096));

    let v_fp8 = parsed(&state.model_entry_json(1));
    assert_eq!(s(&v_fp8, &["meta", "precision"]), "fp8");
    assert_eq!(s(&v_fp8, &["meta", "weights_on_disk"]), "GGUF Q8_0");

    let v_chat = parsed(&state.model_entry_json(2));
    assert_eq!(s(&v_chat, &["meta", "precision"]), "bf16");
    assert!(v_chat.get("meta").unwrap().get("weights_on_disk").is_none());

    // Check model_desc.precision surfaces both disk and card wording.
    let desc_bf16 = parsed(&state.model_desc_with(0, &state.run_facts(0)));
    assert_eq!(s(&desc_bf16, &["precision", "disk"]), "GGUF Q8_0");
    assert!(s(&desc_bf16, &["precision", "weights"]).contains("BF16") && s(&desc_bf16, &["precision", "weights"]).contains("GGUF Q8_0"));

    let desc_fp8 = parsed(&state.model_desc_with(1, &state.run_facts(1)));
    assert_eq!(s(&desc_fp8, &["precision", "disk"]), "GGUF Q8_0");
    assert!(s(&desc_fp8, &["precision", "weights"]).contains("FP8") && s(&desc_fp8, &["precision", "weights"]).contains("GGUF Q8_0"));

    let desc_chat = parsed(&state.model_desc_with(2, &state.run_facts(2)));
    assert!(desc_chat.get("precision").unwrap().get("disk").is_none());
}
