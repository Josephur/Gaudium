//! Server startup, TLS setup, connection accept loop, and ordered graceful/panic shutdown.

use super::*;

/// The HTTPS listener's certificate, as the flags and this machine allow
/// (`gaudium/decisions/src/tls_listener.rs`, `ls_start`): `None` serves plain HTTP only; an error refuses
/// the start. The key file is read by the TLS library; neither its contents nor the library's
/// view of it appear in a message.
pub(super) fn start_tls(cfg: &ServerConfig) -> Result<Option<crate::tls::TlsServer>, String> {
    use crate::core::listener;
    let (cert, key) = (cfg.tls_cert.as_deref(), cfg.tls_key.as_deref());
    // the library is only looked for when HTTPS was asked for
    let lib = (cert.is_some() || key.is_some()).then(crate::tls::availability);
    let server = match (cert, key, &lib) {
        (Some(c), Some(k), Some(Ok(_))) => Some(crate::tls::TlsServer::new(c, k)),
        _ => None,
    };
    let start = listener::tls_start(
        cert.is_some(),
        key.is_some(),
        matches!(lib, Some(Ok(_))),
        matches!(server, Some(Ok(_))),
    );
    if listener::start_refused(start) {
        return Err(match server {
            Some(Err(e)) => format!("HTTPS listener (--tls-cert, --tls-key): {e}"),
            _ => "--tls-cert and --tls-key go together: give both files, or neither".into(),
        });
    }
    if listener::start_warns(start) {
        eprintln!(
            "[server] HTTPS was asked for (--tls-cert, --tls-key) and is NOT offered: {}. Serving plain HTTP only.",
            lib.as_ref().and_then(|l| l.as_ref().err()).cloned().unwrap_or_default()
        );
    }
    if !listener::serves_tls(start) {
        return Ok(None);
    }
    if let Some(Ok(version)) = &lib {
        eprintln!("[server] HTTPS on: {version}");
    }
    if let Some(c) = cert {
        log_cert_expiry(c);
    }
    Ok(server.and_then(Result::ok))
}

/// Days before its end from which the start-up line warns that the certificate needs renewing.
pub(super) const CERT_RENEW_WARN_DAYS: i64 = 30;

/// The start-up line on the end of the HTTPS certificate (reported only; the server serves the
/// certificate it was given either way).
pub(super) fn log_cert_expiry(cert: &Path) {
    let renew = "renew it (gaudium --make-cert <dir> --cert-overwrite, then restart)";
    match crate::tls_cert::cert_file_expiry(cert) {
        Ok((until, days)) if days < 0 => eprintln!(
            "[server] WARNING: the HTTPS certificate {} has EXPIRED ({until}): browsers refuse it; {renew}",
            cert.display()
        ),
        Ok((until, days)) if days < CERT_RENEW_WARN_DAYS => eprintln!(
            "[server] WARNING: the HTTPS certificate {} ends in {days} days ({until}): {renew}",
            cert.display()
        ),
        Ok((until, days)) => {
            eprintln!("[server] HTTPS certificate valid until {until} ({days} days left)")
        }
        Err(e) => eprintln!("[server] HTTPS certificate: its end could not be read ({e})"),
    }
}

/// Longest wait for a connection before the accept loop looks at the stop request again.
pub(super) const ACCEPT_WAIT_MS: i32 = 200;

/// Serve real text models on Direct using the same automatic selection as
/// the CLI. Call run_routed_server for per-family H6 files and NIC profiles.
pub fn run_server(cfg: ServerConfig) -> Result<(), String> {
    if cfg.mock_engine.is_none() {
        let managed = registry::managed();
        if !cfg.models.is_empty() {
            // The registry can supply a drafter of its own. With fixed settings
            // reject orphaned widths before opening checkpoint metadata.
            if !managed {
                check_draft_k_target(&cfg)?;
            }
            let mut ids = Default::default();
            direct::complete_direct_selection_for(&cfg.models, &mut ids, cfg.embeddings)?;
            if ids.iter().any(|group| !group.is_empty()) {
                let h6 = crate::engine::direct_target::default_h6()
                    .ok_or("Direct needs an H6 file. Set GAUDIUM_H6")?;
                let owners = ids.each_ref().map(|group| (!group.is_empty()).then(|| DirectAliases {
                    ids: group, h6: h6.clone(), profile: None,
                }));
                return run_routed_server(cfg, owners, None, None);
            }
        }
        if managed {
            return direct::run_managed_server(cfg);
        }
    }
    let mut cfg = cfg;
    registry::restore(&mut cfg)?;
    run_server_with(cfg, None)
}

/// Answers each connection on a thread of its own until the server stops or leaves.
pub(super) fn accept_requests(state: &Arc<AppState>, listener: &TcpListener) {
    accept_while(state, listener, || !crate::signals::term_requested() && !state.fault_exit.due());
}

pub(super) fn accept_while(state: &Arc<AppState>, listener: &TcpListener, on: impl Fn() -> bool) {
    accept_connections(state, listener, on, handle_connection)
}

pub(super) fn accept_connections<S: Send + Sync + 'static>(state: &Arc<S>, listener: &TcpListener, on: impl Fn() -> bool, handle: fn(Arc<S>, TcpStream)) {
    while on() {
        match listener.accept() {
            Ok((stream, _)) => {
                let _ = stream.set_nonblocking(false);
                let st = Arc::clone(state);
                thread::spawn(move || handle(st, stream));
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                // Remove the observatory watch marker once nobody has polled for ~10 s.
                crate::observatory::prune_idle_watch();
                // Nothing to accept: wait for a connection, not for a sleep tick (a request is
                // taken when it arrives). The timeout bounds how long a stop request waits.
                crate::signals::wait_readable(
                    std::os::fd::AsRawFd::as_raw_fd(listener),
                    ACCEPT_WAIT_MS,
                );
            }
            Err(e) => {
                eprintln!("[server] accept error: {e}");
                thread::sleep(Duration::from_millis(50));
            }
        }
    }
}

pub(super) fn run_server_with(cfg: ServerConfig, comparison: Option<direct::Comparison>) -> Result<(), String> {
    run_server_with_selection(cfg, comparison, None)
}

pub(super) fn run_server_with_selection(
    cfg: ServerConfig,
    comparison: Option<direct::Comparison>,
    selection: Option<direct::Selection>,
) -> Result<(), String> {
    super::say_build();
    let _log = crate::log_behind::starts();
    struct WatchCleanup;
    impl Drop for WatchCleanup {
        fn drop(&mut self) {
            crate::observatory::cleanup_watch_file();
        }
    }
    let _watch_cleanup = WatchCleanup;
    if cfg.models.is_empty() {
        return Err("at least one --model <dir> is required for --serve".into());
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let (cfg, images) = images::split(cfg)?;
    check_startup_drafters(&cfg)?;
    fault_exit::check(&cfg)?;
    if let Some(dir) = &cfg.exit_on_card_fault {
        crate::engine::direct_restarts::keep_in(dir, cfg.port);
    }
    // Settings that can refuse the start are checked before anything is loaded.
    let mut proxy = proxy::McpProxy::new(&cfg.mcp_proxy, cfg.api_key.is_some())?;
    let tls = start_tls(&cfg)?;
    // the names of the HTTPS certificate are names the server is opened by
    if let (true, Some(_), Some(cert)) = (proxy.enabled(), &tls, cfg.tls_cert.as_deref()) {
        match crate::tls_cert::cert_file_dns_names(cert) {
            Ok(n) => proxy.add_server_names(&n),
            Err(e) => eprintln!(
                "[server] the names of the HTTPS certificate could not be read ({e}); the MCP proxy takes only localhost, addresses and --server-name"
            ),
        }
    }
    // Shared stop-request handler; re-asserted by the device layer after every card open, because
    // the runtime replaces signal dispositions while initializing.
    crate::signals::install();
    // The readout reads each engine's launch feed and profile block in-process, whether or not
    // a live-record directory is configured.
    crate::live_report::enable_in_memory();
    if let Some(p) = &cfg.a2ui_prompt {
        a2ui::use_prompt_file(p.clone());
    }
    let mut vdec = cfg.vdec;
    if cfg.mock_engine.is_some() {
        // (the mock engine opens no card whose decoder cores a request could borrow)
        (vdec.mode, vdec.hbm_bps) = (crate::decisions::VdecMode::VdecModeCpu, 0);
    }
    let media_rt = match crate::media::MediaRuntime::init(&vdec, Some(0), 32) {
        Ok(rt) => {
            eprintln!("[server] vdec: {}", rt.status_summary());
            rt
        }
        Err(e) => {
            eprintln!("[server] vdec init warning ({e}); using CPU media fallback");
            (vdec.mode, vdec.hbm_bps) = (crate::decisions::VdecMode::VdecModeCpu, 0);
            crate::media::MediaRuntime::init(&vdec, Some(0), 32)
                .expect("CPU fallback MediaRuntime must initialize")
        }
    };

    let mut models = Vec::with_capacity(cfg.models.len());
    let mut tokenizers = crate::model_text::SharedTokenizers::default();
    for entry in &cfg.models {
        // a checkpoint directory or a GGUF file: its text resources from one place
        let text = ModelText::open(&entry.dir).map_err(|e| format!("model '{}': {e}", entry.id))?;
        let spec = text
            .spec()
            .map_err(|e| format!("model description of '{}': {e}", entry.id))?;
        spec.validate()
            .map_err(|e| format!("invalid ModelSpec for '{}': {e}", entry.id))?;
        let tok = tokenizers
            .of(&text, spec.vocab)
            .map_err(|e| format!("load tokenizer for '{}': {e}", entry.id))?;
        let mut extra_eos_ids = Vec::new();
        // `<|tool_response>`: where a Gemma 4 reply hands over to the tool results of its calls
        for special in ["<|im_end|>", "<|endoftext|>", "<turn|>", "<|tool_response>"] {
            if let Some(id) = tok.token_id(special) {
                extra_eos_ids.push(id);
            }
        }
        let mut chat = match ChatTemplate::load_model(&text) {
            Ok(Some((t, note))) => {
                if let Some(note) = note {
                    eprintln!(
                        "[server] model '{}': {note}; reasoning and tool calls are parsed in the default form",
                        entry.id
                    );
                }
                Some(t)
            }
            Ok(None) => {
                eprintln!(
                    "[server] model '{}' has no chat template: built-in text template, no tool calling",
                    entry.id
                );
                None
            }
            Err(e) => {
                eprintln!(
                    "[server] model '{}': chat template not usable ({e}): built-in text template, no tool calling",
                    entry.id
                );
                None
            }
        };
        if let Some(levels) = cfg
            .per_model
            .iter()
            .find(|(k, _)| k == &entry.id)
            .and_then(|(_, o)| o.effort_levels)
        {
            effort_override(chat.as_mut(), levels)
                .map_err(|e| format!("--effort-levels {}: {e}", entry.id))?;
        }
        if let Some(t) = chat.as_ref().filter(|t| t.effort.supported()) {
            eprintln!(
                "[server] model '{}': reasoning effort levels {}",
                entry.id,
                t.effort.advertised().join(", ")
            );
        }
        let qwen4_protocol = text.uses_qwen4_protocol();
        if qwen4_protocol {
            eprintln!(
                "[server] model '{}': Qwen4 chat protocol (segment-safe), reasoning effort levels {}",
                entry.id,
                chat::QWEN4_EFFORT_LEVELS.join(", ")
            );
        }
        let tekken_meta = text
            .tekken_meta()
            .transpose()
            .map_err(|e| format!("model '{}': {e}", entry.id))?;
        if let Some(ref tm) = tekken_meta {
            let levels = tm
                .reasoning_effort
                .as_ref()
                .map(|e| e.values.join(", "))
                .unwrap_or_default();
            eprintln!(
                "[server] model '{}': Mistral {} Tekken chat protocol (segment-safe), reasoning effort levels {}",
                entry.id, tm.version, levels
            );
            if let Some(eos) = tok.token_id(crate::model_text::mistral_chat::EOS) {
                if !extra_eos_ids.contains(&eos) {
                    extra_eos_ids.push(eos);
                }
            }
        }
        let format = match &chat {
            // the protocol fixes the output form
            _ if tekken_meta.is_some() => OutputFormat::mistral_v15(),
            _ if qwen4_protocol => builtin_format(spec.family),
            Some(t) => t.format.clone(),
            None => builtin_format(spec.family),
        };
        // the tokens that end a reply of the model's own output form (a block form: its
        // end-of-sequence token and the other roles' headers)
        for marker in format.stop_markers() {
            if let Some(id) = tok.token_id(marker).filter(|id| !extra_eos_ids.contains(id)) {
                extra_eos_ids.push(id);
            }
        }
        // `--max-ctx` (or the model's own `--model-ctx`), the total of its parallel slots: each
        // slot's share, clamped to the model's own limit.
        let budget = ctx_budget::CtxBudget::of(&cfg, &entry.id);
        let max_ctx = admission::served_max_ctx_over(&cfg, &entry.id, &entry.dir, budget);
        budget.per_slot().map_err(|e| format!("model '{}': {e}", entry.id))?;
        if let Some(line) = budget.log_line(&entry.id, max_ctx) {
            eprintln!("{line}");
        }
        let vision = vision_serve_of(&cfg, &entry.id, &entry.dir, max_ctx)
            .map_err(|e| format!("vision input of '{}': {e}", entry.id))?;
        if crate::nic::options::get().steer_for(Some(&entry.id)).is_some() {
            let apply = crate::steer::apply_status_for(spec.family);
            if !apply.wired {
                eprintln!(
                    "[server] model '{}': --steer changes nothing on this engine ({})",
                    entry.id, apply.why
                );
            }
        }
        if vision.is_none() && spec.has_vision && engine_runs_tower(spec.family) && cfg.vision {
            if let Some((_, kind, _)) =
planned_drafter_of(&cfg, &entry.id).filter(|d| {
                    !drafter_runs_with_vision(Some(d.1), spec.family)
                })
            {
                eprintln!(
                    "[server] model '{}': served text only: its {kind} drafter is not validated with image input for this model family (plain decode, DSpine, a Qwen model's DFlash2 drafter and MTP head, Inkling 2's own drafter and Gemma 4's -assistant drafter are)",
                    entry.id
                );
            }
        }
        if let Some(v) = &vision {
            eprintln!(
                "[server] model '{}': image{} input, images up to {} patches ({} pixels), {} image tokens per request",
                entry.id,
                if v.spec.video.is_some() { " and video" } else { "" },
                v.max_patches,
                v.spec.max_pixels,
                v.max_tokens,
            );
        }
        let audio = audio_in::audio_serve_of(&entry.dir, cfg.audio_max_tokens, vision.is_some())
            .map_err(|e| format!("audio input of '{}': {e}", entry.id))?;
        if let Some(a) = &audio {
            eprintln!(
                "[server] model '{}': audio input, clips up to {} soft tokens ({:.1} s), {} audio tokens per request",
                entry.id,
                a.budget.clip_tokens,
                a.max_clip_s(),
                a.budget.request_tokens,
            );
        }
        let (is_embedding, embed_batch, pooling, cards) = check_model_cards(&cfg, &entry.id, &spec)?;
        if let Some(disk) = &spec.disk_format {
            use crate::engine::fp8_graph::WeightPrecision;
            let asked = cfg
                .per_model
                .iter()
                .find(|(id, _)| *id == entry.id)
                .and_then(|(_, o)| o.precision)
                .unwrap_or(WeightPrecision::Auto);
            crate::engine::fp8_graph::check_gguf_precision(asked, &spec)
                .map_err(|e| format!("model '{}': {e}", entry.id))?;
            let card = asked.of_checkpoint(&spec).flag_name().to_ascii_uppercase();
            eprintln!(
                "[server] model '{}': weights {disk} on disk -> {card} on card",
                entry.id
            );
        }
        // (a Direct owner states the formats it embeds in itself)
        if is_embedding && cfg.per_model.iter().all(|(id, own)| *id != entry.id || own.direct_family.is_none()) {
            let (plan, _) = engine_config_of(&cfg, &entry.id, &entry.dir, max_ctx);
            crate::engine::fp8_graph::require_bf16(&plan, "embedding")
                .map_err(|e| format!("model '{}': {e}", entry.id))?;
        }
        // (every card runs the lanes asked for)
        let lanes = lanes_of(&cfg, &entry.id, &spec) * cards;
        let switch_hold = switch_hold_of(&cfg, &entry.id);
        if !switch_hold.is_zero() {
            eprintln!(
                "[server] model '{}': switch hold {}s (minimum residency before another model may swap it out)",
                entry.id,
                switch_hold.as_secs()
            );
        }
        let n_ctx_train = text.max_positions();
        let n_ctx_max = crate::engine::offered_ctx(
            &entry.dir,
            cfg.per_model.iter().find(|(k, _)| *k == entry.id).map_or_else(Default::default, |(_, o)| o.rope_scaling),
        );
        let model_family = spec.family;
        if model_family != ModelFamily::NemoChonk
            && cfg
                .per_model
                .iter()
                .any(|(id, o)| *id == entry.id && o.indexer_kv_dtype.is_some())
        {
            return Err(format!(
                "model '{}': --indexer-cache is supported on NemoChonk Direct models only",
                entry.id
            ));
        }
        models.push(RegisteredModel {
            id: entry.id.clone(),
            dir: entry.dir.clone(),
            spec,
            chat,
            qwen4_protocol,
            tekken_meta,
            format,
            begin_id: text.begin_id(&tok),
            tokenizer: tok,
            extra_eos_ids,
            max_ctx,
            ctx_budget: budget,
            vision,
            images_left_out: cfg.per_model.iter().find(|(id, _)| *id == entry.id).and_then(|(_, own)| own.images_left_out.clone()),
            gen_defaults: sampler_defaults_for_model(
                model_family,
                text.generation_config().as_deref(),
            ),
            suppressed: text.suppressed_ids().map_err(|e| format!("model {}: {e}", entry.id))?,
            gemma_closes_thought: text
                .chat_template_source()
                .map(|t| crate::tokenizer::gemma4_template_closes_thought(&t))
                .unwrap_or(false),
            n_ctx_train,
            n_ctx_max,
            audio,
            lanes,
            cards,
            text,
            is_embedding,
            embed_batch,
            pooling,
            switch_hold,
        });
    }

    // A context no load can run is refused here, not on the first request for the model.
    let mut refused = Refusals::new();
    if cfg.mock_engine.is_none() {
        let resident = match &comparison {
            Some(direct::Comparison::Direct(owner)) => Some(owner.resident_bytes),
            Some(direct::Comparison::DSpine {resident_bytes,..}) => Some(*resident_bytes),
            _ => None,
        };
        if let Some(planned) = resident {
            if let Some(entry) = cfg.models.first() {
                let max_ctx = served_max_ctx(&cfg, &entry.id, &entry.dir);
                let (qcfg, _) = engine_config_of(&cfg, &entry.id, &entry.dir, max_ctx);
                crate::engine::direct_hbm::check_in_process_placement(&qcfg)?;
            }
            let card_hbm = context::default_capacity(&cfg)?;
            if let Some(capacity) = card_hbm.map(crate::engine::direct_hbm::limit_of).filter(|&n| n < planned) {
                return Err(format!("Direct-SCAL needs {planned} HBM bytes, and a load may use {capacity}"));
            }
            eprintln!("[server] Direct-SCAL resident allocation {planned} bytes including SDK reservations");
        } else {
            refused = launch_checks_with(&cfg, comparison.as_ref(), &context::capacity_for)?;
        }
    }

    // The plans and the tokenizers' files took several hundred MiB that are free again. The next
    // trim comes with the first load, which on a `--lazy` server may be hours away and on any needs
    // the memory itself; the size of the prompt cache below goes by what the host has free.
    crate::hostmem::trim_allocator_heap();
    let host_cache = host_cache_of(&cfg)?;
    let files = match &cfg.files.dir {
        Some(dir) => {
            let st = file_store::FileStore::open(
                dir,
                cfg.files.quota_bytes,
                cfg.files.max_file_bytes,
                cfg.files.max_files,
            )?;
            let (used, free, quota) = st.usage();
            let (count, max_count) = st.file_count();
            eprintln!(
                "[server] Files API on: {used} of {quota} bytes in use, {free} free, files up to {} bytes, {count} of {max_count} files",
                st.cap()
            );
            let (n, bytes) = st.unreachable(&file_store::Owner::of_config(cfg.api_key.as_deref()));
            if n > 0 {
                eprintln!(
                    "[server] Files API: {n} files ({bytes} bytes) are not served (stored under \
                     another API key or none, or with unreadable metadata) and count against the \
                     quota; docs/files-api.md says how to remove them"
                );
            }
            Some(Arc::new(st))
        }
        None => None,
    };

    let batches = match &cfg.batches.dir {
        Some(_) => {
            let st = batches::BatchStore::open(cfg.batches.clone())?;
            eprintln!("[server] batches on: {}", batches::summary(&st));
            Some(Arc::new(st))
        }
        None => None,
    };

    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {addr}: {e}"))?;
    let addr = if cfg.port == 0 {
        listener.local_addr().map_err(|e| format!("bound address: {e}"))?.to_string()
    } else {
        addr
    };
    let _ = listener.set_nonblocking(true);

    let n_models = models.len();
    // a feature on the NIC cores that a model cannot take is off for that model on a server of
    // several models, and fails the load of a server of one (`nic::options::decide`)
    crate::nic::options::set_several_models(serves_several_models(&cfg));
    let dfusion = fusion::open(&cfg, &models, comparison.as_ref(), &refused)?;
    registry::commit()?;
    // TODO(proof #1217): only publish the routed owner and formats after the listener
    // has been reserved and the configuration has passed startup checks.
    if let Some(selection) = selection {
        formats::note_served(&cfg);
        direct::install_selection(selection);
    }
    let state = Arc::new(AppState {
        ui_page: Default::default(),
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        images,
        dfusion,
        comparison,
        cfg: cfg.clone(),
        models,
        refused,
        slot: Mutex::new(EngineSlot {
            weight_selection: Default::default(),
            engine: None,
            resident_idx: Some(0),
            lifecycle: Lifecycle::Parked,
            detail: if cfg.lazy {
                "ready (lazy: will load on first request)".into()
            } else {
                "initializing".into()
            },
            since: Instant::now(),
            last_activity: Instant::now(),
            admin_parked: false,
            hold: false,
            active_requests: 0,
            waiting: vec![0; n_models],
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
            insight_off: vec![None; n_models],
            teardown_failed: None,
        }),
        card_op: Mutex::new(()),
        card: cfg.card_queue.clone().map(card_queue::CardQueue::new),
        cancels: Mutex::new(HashMap::new()),
        next_req_id: AtomicU64::new(1),
        hub: EventHub::new(),
        dtypes: Mutex::new(HashMap::new()),
        turns: TurnQueue::default(),
        proxy,
        tls,
        host_cache,
        files,
        batches,
        turn: turn_prefill::TurnPrefill::pausing(turn_prefill::PAUSE),
        fault_exit: Default::default(),
        refused_prompts: Default::default(),
        lanes: lanes::LaneHub::new(n_models),
        recent: requests::RecentRequests::new(requests::RECENT_REQUESTS),
        insight_ctx: Mutex::new(insight::Contexts::default()),
        stream_heartbeat_ms: AtomicU64::new(SSE_HEARTBEAT_MS),
        responses: response_store::ResponseStore::new(cfg.response_store),
        media: Mutex::new(media_rt),
        embeds: embeddings::EmbedHub::new(n_models),
    });
    if cfg.card_queue.is_some() {
        // the queue's holder record and log are the queue's own: the live record writes neither
        crate::live_report::set_queue_member();
    }
    {
        let weak = Arc::downgrade(&state);
        crate::live_report::set_busy_on_change(Some(Arc::new(move || {
            if let Some(st) = weak.upgrade() {
                st.publish_engine_event();
            }
        })));
    }
    if let Some(cq) = &state.card {
        let weak = Arc::downgrade(&state);
        cq.set_on_change(Box::new(move || {
            if let Some(st) = weak.upgrade() {
                st.publish_engine_event();
            }
        }));
        cq.start();
        let c = cq.config();
        eprintln!(
            "[server] card queue: {} (state {}), owner {}, lease {} min per renewal, idle yield {} s, fair wait {} s / pause {} s, idle release {} s",
            c.tool.display(),
            c.dir.display(),
            c.owner,
            c.lease_min,
            c.limits.yield_s,
            c.limits.fair_s,
            c.limits.pause_s,
            c.limits.release_s
        );
    }

    if state.batches.is_some() {
        batches::spawn_runner(Arc::clone(&state));
    }

    if cfg.turn_prefill {
        for m in state.models.iter().filter(|m| !m.is_embedding) {
            eprintln!("{}", turn_prefill::told(m));
        }
        turn_prefill::spawn(Arc::clone(&state), crate::signals::term_requested).map_err(|e| format!("start the turn prefill: {e}"))?;
    }

    let fusion_worker = fusion::spawn_idle_worker(&state, crate::signals::term_requested)?;

    // Optional eager warm-up in a background thread so HTTP/UI responds immediately!
    if let Some(first) = state.ask_first_load(first_load::restored(), cfg.lazy) {
        let st = Arc::clone(&state);
        crate::threads::spawn_os(
            thread::Builder::new().name("gaudium-eager-load".into()),
            move || st.load_first(first),
        )
        .ok();
    }

    // Card power, temperature and utilization for the readout (`--card-telemetry`), sampled
    // on a thread of its own.
    {
        let st = Arc::clone(&state);
        telemetry::start(move |ev| {
            st.hub.publish(ev);
        });
    }

    // Idle auto-park watchdog thread (keeps card free when unused!).
    if cfg.idle_park_secs > 0 || state.card.is_some() {
        let st = Arc::clone(&state);
        // a member of the queue looks every second: its pauses are short
        let every = Duration::from_secs(if state.card.is_some() { 1 } else { 5 });
        crate::threads::spawn_os(
            thread::Builder::new().name("gaudium-idle-park".into()),
            move || loop {
                if crate::signals::term_requested() {
                    break;
                }
                thread::sleep(every);
                // past the max wait no request starts (those that wait keep their turn), so the
                // card goes back once the running ones end, however close the chats come
                st.turns.set_gate(st.max_wait_due());
                let verdict = || st.idle_verdict(None);
                if verdict().is_some() {
                    // asked again once no other card operation runs: a load that came first is not
                    // undone
                    let _ = st.park_when(false, None, &verdict);
                }
            },
        )
        .ok();
    }

    if let Some(line) = state.proxy.summary(cfg.api_key.is_some()) {
        eprintln!("[server] {line}");
        let loopback = cfg.host.eq_ignore_ascii_case("localhost")
            || cfg
                .host
                .trim_start_matches('[')
                .trim_end_matches(']')
                .parse::<std::net::IpAddr>()
                .is_ok_and(|a| a.is_loopback());
        if !loopback && cfg.api_key.is_none() {
            eprintln!(
                "[server] WARNING: the MCP proxy is reachable from other machines ({}) without authentication: no --api-key is set",
                cfg.host
            );
        }
    }
    if let Some(tok_s) = cfg.mock_engine {
        eprintln!(
            "[server] MOCK ENGINE (--mock-engine): no model runs and the card is never opened; every request gets a fixed reply at {tok_s} tokens a second"
        );
    }
    eprintln!(
        "[server] repetition guard ({}): {}",
        loop_guard::FLAG,
        cfg.loop_guard.describe()
    );
    eprintln!(
        "[server] listening on http://{0}/{1} (models: {2}, lazy={3}, idle_park={4}s, ui={5})",
        addr,
        if state.tls.is_some() {
            use crate::core::listener::PlainHttpMode as M;
            let plain = match cfg.tls_http {
                M::LsHttpRedirect => "redirected to https, loopback clients answered",
                M::LsHttpStrict => "redirected to https",
                M::LsHttpAllow => "answered",
            };
            format!(" and https://{addr}/ (same port; plain HTTP {plain}; --tls-http)")
        } else {
            String::new()
        },
        state
            .models
            .iter()
            .map(|m| m.id.as_str())
            .collect::<Vec<_>>()
            .join(", "),
        cfg.lazy,
        cfg.idle_park_secs,
        cfg.ui_dir
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "none".into()),
    );

    accept_requests(&state, &listener);
    shut_down(&state, &listener, fusion_worker)
}

/// The end of a server that was asked to stop, or leaves. It says how it is until then, and ends by its
/// limit whatever hangs.
pub(super) fn shut_down(state: &Arc<AppState>, listener: &TcpListener, fusion_worker: Option<crate::threads::JoinHandle<()>>) -> Result<(), String> {
    let stopped = state.fault_exit.stop();
    let deadline = fault_exit::Deadline::new(state, stopped);
    let ends = AtomicBool::new(false);
    crate::threads::scope_result(|s| {
        s.spawn(|| accept_while(state, listener, || !ends.load(Ordering::Acquire)));
        s.spawn(|| fault_exit::end_replies(state, stopped, &ends));
        // (also behind a panic, which would else wait for that thread for good)
        struct Ends<'a>(&'a AtomicBool);
        impl Drop for Ends<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let _ends = Ends(&ends);
        let released = close_all(state, fusion_worker);
        // (before the server leaves the queue of the card: its worker may still hold it)
        crate::engine::direct_left::outlive();
        deadline.waited();
        if let Some(cq) = &state.card {
            // (a panic would end the server with a code of its own, maybe beside a worker)
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cq.shutdown()));
        }
        // (a reply that ended late still has a moment to be sent)
        match state.fault_exit.answered(stopped.max(Instant::now() - Duration::from_secs(7))) {
            0 => {}
            n => crate::engine::direct_left::tell(format_args!("[server] {n} replies were still being sent and end here, cut off")),
        }
        if state.comparison.is_some() {
            released?;
        }
        Ok(())
    })
}

/// Closes the engine and whatever else the server runs. A panic in it, or a request that a panic ended,
/// leaves no engine open: its worker would never be asked to close the card.
pub(super) fn close_all(state: &Arc<AppState>, fusion_worker: Option<crate::threads::JoinHandle<()>>) -> Result<(), String> {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    let failed = |_| Err("the shutdown failed with a panic".to_string());
    let released = catch_unwind(AssertUnwindSafe(|| close_in_order(state, fusion_worker))).unwrap_or_else(failed);
    if released.is_err() {
        let last = catch_unwind(AssertUnwindSafe(|| {
            let _stop = state.held(&state.turn.load_stop).claim();
            let _op = state.held(&state.card_op);
            let mut s = state.held(&state.slot);
            // (whoever counted one has ended: each has the card operation)
            s.active_requests = 0;
            let Some(engine) = s.engine.take() else { return Ok(()) };
            s.lifecycle = Lifecycle::Stopping;
            drop(s);
            state.finish_engine_drop(engine, "server shutdown")
        }));
        if let Err(e) = last.unwrap_or_else(failed) {
            crate::engine::direct_left::tell(format_args!("[server] the last engine did not close in order: {e}"));
        }
    }
    released
}

pub(super) fn close_in_order(state: &Arc<AppState>, fusion_worker: Option<crate::threads::JoinHandle<()>>) -> Result<(), String> {
    state.fault_exit.begin();
    // Graceful shutdown on SIGINT / SIGTERM: close SSE streams and release card + cardlock!
    // Interrupt any lesson or turn prefill before joining the DFusion worker.
    let _shutdown_claim = state.cancel_turn_prefill();
    state.hub.close();
    if let Some(cq) = &state.card {
        // no load starts from here on (the park below waits for one that runs)
        cq.stop();
    }
    if let Some(worker) = fusion_worker {
        let _ = crate::threads::wait(worker);
    }
    let released = state.park(false, "server shutdown");
    if let Some((_, runtime)) = &state.dfusion {
        let checkpoint = if released.is_ok() {
            runtime.finish_server()
        } else {
            runtime.save()
        };
        if let Err(e) = checkpoint {
            eprintln!("[server] DFusion shutdown checkpoint failed: {e}");
        }
    }
    released
}

