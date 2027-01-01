//! Shared scripted engines, HTTP test harness, SSE/TLS/lane helpers, and fixture builders.

#[cfg(test)]
pub(super) mod inner {
    use super::super::*;

    pub const TOOLS: &str = r#""tools":[{"type":"function","function":{"name":"get_weather","description":"Weather.","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}},{"type":"function","function":{"name":"now","parameters":{"type":"object","properties":{}}}}]"#;

    /// The tower inputs of each request a scripted engine ran: `(grid rows, grid columns, values)`.
    pub type SeenImages = Arc<Mutex<Vec<Vec<(usize, usize, usize)>>>>;

    /// Emits the next canned reply token by token and records the prompt it was given.
    pub struct ScriptedEngine {
        pub spec: ModelSpec,
        pub tok: Arc<Tokenizer>,
        pub replies: Arc<Mutex<VecDeque<String>>>,
        pub prompts: Arc<Mutex<Vec<String>>>,
        /// Tower inputs handed over for the next request: `(grid rows, grid columns, values)` each.
        pub pending_images: Vec<(usize, usize, usize)>,
        /// The tower inputs each request ran with.
        pub images: SeenImages,
        /// Prefix reuse as an engine reports it: the prompt of the request before, and the counters.
        /// A request takes over the rows it shares with that prompt, in whole 4-row tiles and never
        /// the last row.
        pub held: Vec<i32>,
        pub prefix: crate::engine::qwen3::prefix_cache::PrefixStats,
        /// The host-RAM tier as an engine reports it, and the calls the server made to it.
        pub tier: Arc<Mutex<ScriptedTier>>,
    }

    /// What the scripted engine says about its host tier, and what the server asked of it.
    #[derive(Default)]
    pub struct ScriptedTier {
        /// Reports of the next requests, in order (none: the engine has no host tier).
        pub next: VecDeque<crate::engine::qwen3::host_tier::TierReport>,
        pub last: Option<crate::engine::qwen3::host_tier::TierReport>,
        /// `idle_work` calls, with the number of waiting requests each saw.
        pub idle_waiting: Vec<u64>,
        pub idle_gate: Option<(std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>)>,
        pub releases: u64,
        /// The generation stops after this many tokens until the test clears it (`paused` is set
        /// while it waits).
        pub hold_after: Option<usize>,
        pub paused: bool,
        /// Tokens per launch: a cancel is seen only between launches (0 or 1: between tokens).
        pub launch: usize,
        pub poisoned: bool,
        /// The error of the next request: at once where no reply is scripted, else behind it.
        pub fail: Option<String>,
        pub drop_teardown_err: Option<String>,
        /// Tells the test that the engine closes, and waits for it.
        pub drop_gate: Option<(std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>)>,
        pub teardown_slot: Arc<Mutex<Option<String>>>,
    }

    impl Drop for ScriptedEngine {
        fn drop(&mut self) {
            let (err, slot, gate) = {
                let mut tier = self.tier.lock().unwrap();
                (tier.drop_teardown_err.take(), Arc::clone(&tier.teardown_slot), tier.drop_gate.take())
            };
            if let Some((closes, go)) = gate {
                let _ = (closes.send(()), go.recv());
            }
            if let Some(err) = err {
                *slot.lock().unwrap() = Some(err);
            }
        }
    }

    impl GenEngine for ScriptedEngine {
        fn spec(&self) -> &ModelSpec {
            &self.spec
        }

        fn set_request_images(
            &mut self,
            images: Vec<crate::vision::PreparedImage>,
        ) -> Result<(), String> {
            self.pending_images = images
                .iter()
                .map(|i| (i.grid_h, i.grid_w, i.pixels.len()))
                .collect();
            Ok(())
        }

        fn set_request_audio(&mut self, clips: Vec<crate::audio::ClipFeatures>) -> Result<(), String> {
            // recorded beside the images, as (1, tokens, mel values)
            self.pending_images
                .extend(clips.iter().map(|c| (1, c.tokens, c.mel.len())));
            Ok(())
        }

        fn last_vision_report(&self) -> Option<crate::vision::VisionReport> {
            let last = self.images.lock().unwrap().last().cloned()?;
            (!last.is_empty()).then(|| crate::vision::VisionReport {
                images: last.len(),
                reused_images: 0,
                patches: last.iter().map(|g| (g.0 * g.1) as u64).sum(),
                image_tokens: last.iter().map(|g| (g.0 * g.1 / 4) as u64).sum(),
                prep_ms: 1.0,
                encode_ms: 20.0,
                compile_ms: 0.0,
                rope_ms: 2.0,
                rope_rows: 100,
                rope_delta: -3,
            })
        }

        fn max_ctx(&self) -> u64 {
            16384
        }

        fn prefix_stats(&self) -> Option<crate::engine::qwen3::prefix_cache::PrefixStats> {
            Some(self.prefix)
        }

        fn idle_work(&mut self, waiting: &dyn Fn() -> u64) {
            let idle_gate = {
                let mut tier = self.tier.lock().unwrap();
                tier.idle_waiting.push(waiting());
                tier.idle_gate.take()
            };
            if let Some((started, finish)) = idle_gate {
                started.send(()).unwrap();
                finish.recv_timeout(Duration::from_secs(5)).unwrap();
            }
        }

        fn before_release(&mut self) {
            self.tier.lock().unwrap().releases += 1;
        }

        fn host_tier_facts(&self) -> Option<crate::engine::qwen3::host_tier::TierFacts> {
            use crate::engine::qwen3::host_tier::{Rates, TierFacts};
            self.tier.lock().unwrap().last.map(|last| TierFacts {
                rates: Rates {
                    to_host: 9 << 30,
                    to_device: 14 << 30,
                    prefill_rows: 7000,
                },
                bytes_per_row: 65536,
                bytes_per_state: 150 << 20,
                ring_bytes: 175 << 20,
                last,
            })
        }

        fn hbm_bytes(&self) -> [u64; 5] {
            [0; 5]
        }

        fn is_poisoned(&self) -> bool {
            self.tier.lock().unwrap().poisoned
        }

        fn teardown_status(&self) -> Option<Arc<Mutex<Option<String>>>> {
            Some(Arc::clone(&self.tier.lock().unwrap().teardown_slot))
        }

        fn generate_cancellable(
            &mut self,
            prompt_ids: &[i32],
            params: &GenParams,
            cancel: Option<&AtomicBool>,
            on_token: &mut dyn FnMut(i32),
        ) -> Result<GenReport, String> {
            self.prompts
                .lock()
                .unwrap()
                .push(self.tok.decode(prompt_ids, false));
            self.images
                .lock()
                .unwrap()
                .push(std::mem::take(&mut self.pending_images));
            let fail = self.tier.lock().unwrap().fail.take();
            let reply = self.replies.lock().unwrap().pop_front();
            let reply = reply.ok_or_else(|| fail.clone().unwrap_or("no scripted reply".into()))?;
            // (a reply may show the seed and the presence penalty its generation ran with)
            let reply = reply
                .replace("{seed}", &params.seed.to_string())
                .replace("{presence}", &params.penalties.presence.to_string())
                .replace("{banned}", &params.penalties.bias.banned().to_string())
                .replace("{carried}", &format!("{:?}", params.pen_carried))
                .replace("{plain}", &params.non_speculative.to_string())
                .replace("{spec_k}", &format!("{:?}", params.spec_k))
                .replace("{draft_tokens}", &params.draft_tokens.to_string())
                .replace(
                    "{sampler}",
                    &format!(
                        "T={} k={} p={} mp={}",
                        params.temperature, params.top_k, params.top_p, params.min_p
                    ),
                );
            let ids = self.tok.encode(&reply, true);
            let common = prompt_ids
                .iter()
                .zip(&self.held)
                .take_while(|(a, b)| a == b)
                .count();
            let reused = if params.cache_prompt {
                common.min(prompt_ids.len() - 1) / 4 * 4
            } else {
                0
            };
            self.held = prompt_ids.to_vec();
            self.prefix.requests += 1;
            self.prefix.hits += u64::from(reused > 0);
            self.prefix.reused_rows += reused as u64;
            self.prefix.last_prompt_rows = prompt_ids.len() as u64;
            self.prefix.last_reused_rows = reused as u64;
            self.prefix.last_lcp = common as u64;
            let host_tier = {
                let mut t = self.tier.lock().unwrap();
                let r = t.next.pop_front();
                if r.is_some() {
                    t.last = r;
                }
                r
            };
            let mut rep = GenReport {
                prompt_tokens: prompt_ids.len(),
                method: "scripted".into(),
                reused_tokens: reused as u64,
                prefix_common: common as u64,
                host_tier,
                park: None,
                ..GenReport::default()
            };
            // as the engine: a constrained request's tokens must be ones its grammar admits
            let mut gram = params
                .grammar
                .clone()
                .map(crate::grammar::constraint::Constraint::begin);
            // (held in front of its first token, as while it reads its prompt)
            if self.tier.lock().unwrap().hold_after == Some(0) {
                self.tier.lock().unwrap().paused = true;
                while self.tier.lock().unwrap().hold_after == Some(0) {
                    thread::sleep(Duration::from_millis(1));
                }
                self.tier.lock().unwrap().paused = false;
            }
            for id in ids {
                if let Some(g) = gram.as_mut() {
                    if !g.mask()?.has(id as u32) {
                        return Err(format!(
                            "scripted token {id} ({:?}) is not admitted by {}",
                            self.tok.decode(&[id], false),
                            g.label()
                        ));
                    }
                    g.commit(id)?;
                }
                // as an engine: cancellation is seen between launches
                let launch = self.tier.lock().unwrap().launch.max(1);
                if rep.generated_tokens.len() % launch == 0 && cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    rep.stopped_by_cancel = true;
                    return Ok(rep);
                }
                if rep.generated_tokens.len() as u64 >= params.max_new {
                    return Ok(rep);
                }
                // as an engine: an end-of-sequence id of the request ends the generation
                if params.extra_eos_ids.contains(&id) {
                    rep.generated_tokens.push(id);
                    break;
                }
                rep.generated_tokens.push(id);
                // as the engine's readout: the token's entry goes to the tap before the token
                if let Some(tap) = params.logprobs.as_ref() {
                    let n = rep.generated_tokens.len() as f64;
                    let alts = (0..tap.top as i32)
                        .map(|j| (id + j, -0.5 * (j as f64 + n)))
                        .collect();
                    tap.push(crate::logprobs::TokenLogprob {
                        token: id,
                        logprob: -0.5 * n,
                        top: alts,
                    });
                }
                on_token(id);
                // a test holds the generation here, as a long one would be held
                let n = rep.generated_tokens.len();
                if self.tier.lock().unwrap().hold_after == Some(n) {
                    self.tier.lock().unwrap().paused = true;
                    while self.tier.lock().unwrap().hold_after == Some(n) {
                        thread::sleep(Duration::from_millis(1));
                    }
                    self.tier.lock().unwrap().paused = false;
                }
            }
            if let Some(g) = gram.as_ref().filter(|g| !g.complete()) {
                return Err(format!("scripted reply ends incomplete for {}", g.label()));
            }
            rep.stopped_by_eos = true;
            fail.map_or(Ok(rep), Err)
        }
    }

    pub struct Harness {
        pub state: Arc<AppState>,
        pub replies: Arc<Mutex<VecDeque<String>>>,
        pub prompts: Arc<Mutex<Vec<String>>>,
        pub images: SeenImages,
        pub tier: Arc<Mutex<ScriptedTier>>,
    }

    /// A second model family for the tests: reasoning and tool calls between special tokens, the
    /// call form of a `response_template`.
    pub const CALL_FORM_TEMPLATE: &str = "{{- bos_token }}{% if tools %}<|turn>system\n{% for t in tools %}<|tool>{{ t.function.name }}<tool|>{% endfor %}<turn|>\n{% endif %}\
    {% for m in messages %}<|turn>{{ m.role }}\n{{ m.content }}<turn|>\n{% endfor %}<|turn>model\n";
    pub const CALL_FORM_CONFIG: &str = r#"{"bos_token": "<bos>", "response_template": {"fields": {
        "thinking": {"open": "<|channel>thought\n", "close": "<channel|>"},
        "tool_calls": {"open_pattern": "<\\|tool_call>call:(?P<name>\\w+)", "close": "<tool_call|>", "content": "json",
                       "content_args": {"string_delims": [["<|\"|>", "<|\"|>"]]}}}}}"#;

    pub fn harness() -> Harness {
        harness_with_cache(None)
    }

    /// The harness with a host-RAM tier store in the server (`--cache-ram`), or without one.
    pub fn harness_with_cache(host_cache: Option<Arc<crate::cache_ram::SharedCache>>) -> Harness {
        harness_with(host_cache, None)
    }

    /// The harness's model description (`config.json`).
    pub const HARNESS_CONFIG: &str = r#"{"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text",
                "hidden_size": 5120, "intermediate_size": 17408, "vocab_size": 248320,
                "num_hidden_layers": 64, "num_attention_heads": 24, "num_key_value_heads": 4,
                "head_dim": 256, "full_attention_interval": 4,
                "linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_conv_kernel_dim": 4}}"#;

    /// The harness's added tokens.
    pub const HARNESS_TOKENS: &[(&str, bool)] = &[
            ("<|im_start|>", true),
            ("<|im_end|>", true),
            ("<bos>", true),
            ("<|turn>", true),
            ("<turn|>", true),
            ("<|channel>", true),
            ("<channel|>", true),
            ("<|tool_call>", true),
            ("<tool_call|>", true),
            ("<|\"|>", true),
            ("<|tool_response>", true),
            ("<|tool>", true),
            ("<tool|>", true),
            ("<|vision_start|>", true),
            ("<|vision_end|>", true),
            ("<|image_pad|>", true),
            ("<|video_pad|>", true),
            // the message-block family's markers
            ("<|message_model|>", true),
            ("<|message_user|>", true),
            ("<|message_system|>", true),
            ("<|message_tool|>", true),
            ("<|content_text|>", true),
            ("<|content_thinking|>", true),
            ("<|content_invoke_tool_json|>", true),
            ("<|content_xml|>", true),
            ("<|content_image|>", true),
            ("<|end_message|>", true),
            ("<|content_model_end_sampling|>", true),
            ("<|unused_200054|>", true),
    ];

    /// The harness; `mock`: a server started with `--mock-engine <tok/s>` whose model lives in that
    /// directory, with no engine loaded yet (the first request loads the mock engine).
    pub fn harness_with(
        host_cache: Option<Arc<crate::cache_ram::SharedCache>>,
        mock: Option<(PathBuf, f64)>,
    ) -> Harness {
        let spec = ModelSpec::from_config_json(HARNESS_CONFIG).unwrap();
        let tok = Arc::new(crate::tokenizer::test_tokenizer(HARNESS_TOKENS));
        let model = |id: &str, template: &str, config: Option<&str>| {
            let config = config.map(|c| json::parse_json(c).unwrap());
            let (chat, note) = ChatTemplate::from_parts(template, config.as_ref()).unwrap();
            assert!(note.is_none(), "{note:?}");
            RegisteredModel {
                id: id.into(),
                dir: mock
                    .as_ref()
                    .map_or_else(|| PathBuf::from("/nonexistent"), |m| m.0.clone()),
                spec: spec.clone(),
                format: chat.format.clone(),
                chat: Some(chat),
                qwen4_protocol: false,
            tekken_meta: None,
                tokenizer: Arc::clone(&tok),
                extra_eos_ids: Vec::new(),
                max_ctx: 16384,
                ctx_budget: crate::server::ctx_budget::CtxBudget { total: 16384, slots: 1 },
                gemma_closes_thought: false,
                suppressed: Vec::new(),
                begin_id: None,
                images_left_out: None,
                gen_defaults: SamplerDefaults::FALLBACK,
                vision: None,
                n_ctx_train: None,
                n_ctx_max: None,
                audio: None,
                lanes: 1,
                cards: 1,
                text: ModelText::synthetic(PathBuf::from("/nonexistent")),
                is_embedding: false,
                embed_batch: crate::engine::embed::DEFAULT_EMBED_BATCH,
                pooling: crate::model_spec::PoolingType::Last,
                switch_hold: Duration::ZERO,
            }
        };
        let replies = Arc::new(Mutex::new(VecDeque::new()));
        let prompts = Arc::new(Mutex::new(Vec::new()));
        let images = Arc::new(Mutex::new(Vec::new()));
        let tier = Arc::new(Mutex::new(ScriptedTier::default()));
        let engine = ScriptedEngine {
            spec: spec.clone(),
            tok: Arc::clone(&tok),
            replies: Arc::clone(&replies),
            prompts: Arc::clone(&prompts),
            pending_images: Vec::new(),
            images: Arc::clone(&images),
            held: Vec::new(),
            prefix: crate::engine::qwen3::prefix_cache::PrefixStats {
                slots: 8,
                slot_bytes: 1024,
                ..Default::default()
            },
            tier: Arc::clone(&tier),
        };
        let state = Arc::new(AppState {
            ui_page: Default::default(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            images: None,
            refused: Refusals::new(),
            dfusion: None,
            comparison: None,
            card: None,
            cfg: ServerConfig {
                dfusion: None,
                host: "127.0.0.1".into(),
                port: 0,
                models: Vec::new(),
                kernels_dir: PathBuf::new(),
                ui_dir: None,
                max_ctx: 16384,
                cache_dir: None,
                no_cache: true,
                lazy: true,
                mock_engine: mock.as_ref().map(|m| m.1),
                idle_park_secs: 0,
                queue_config: None,
                card_queue: None,
                api_key: None,
                a2ui: true,
                ghost_drafts: false,
                a2ui_prompt: None,
                verbose: false,
                debug_endpoints: false,
                xray: false,
                per_model: Vec::new(),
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
            },
            models: vec![model("tags", chat::TEST_TEMPLATE, None)],
            slot: Mutex::new(EngineSlot {
                weight_selection: Default::default(),
                engine: if mock.is_some() {
                    None
                } else {
                    Some(Box::new(engine) as Box<dyn GenEngine>)
                },
                resident_idx: if mock.is_some() { None } else { Some(0) },
                lifecycle: if mock.is_some() {
                    Lifecycle::Parked
                } else {
                    Lifecycle::Ready(0)
                },
                detail: String::new(),
                since: Instant::now(),
                last_activity: Instant::now(),
                admin_parked: false,
                hold: false,
                active_requests: 0,
                waiting: vec![0],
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
                insight_off: vec![None],
                teardown_failed: None,
            }),
            card_op: Mutex::new(()),
            cancels: Mutex::new(HashMap::new()),
            next_req_id: AtomicU64::new(1),
            hub: EventHub::new(),
            dtypes: Mutex::new(HashMap::new()),
            turns: TurnQueue::default(),
            proxy: proxy::McpProxy::disabled(),
            tls: None,
            host_cache,
            lanes: lanes::LaneHub::new(1),
            embeds: embeddings::EmbedHub::new(1),
            recent: requests::RecentRequests::new(requests::RECENT_REQUESTS),
            insight_ctx: Mutex::new(insight::Contexts::default()),
            responses: response_store::ResponseStore::new(ResponseStoreLimits::default()),
            media: Mutex::new(
                crate::media::MediaRuntime::for_tests(32),
            ),
            stream_heartbeat_ms: AtomicU64::new(SSE_HEARTBEAT_MS),
            turn: crate::server::turn_prefill::TurnPrefill::default(),
            fault_exit: Default::default(),
            refused_prompts: Default::default(),
            files: None,
            batches: None,
        });
        let _ = model; // (one resident model per harness)
        Harness {
            state,
            replies,
            prompts,
            images,
            tier,
        }
    }

    pub fn dfusion_harness() -> (Harness, std::path::PathBuf) {
        with_dfusion(harness())
    }

    pub fn with_dfusion(mut h: Harness) -> (Harness, std::path::PathBuf) {
        let path = "/gaudium/dfusion";
        assert_eq!(h.get(path), (200, r#"{"enabled":false}"#.into()));
        assert_eq!(h.post(path, r#"{"action":"save"}"#).0, 409);
        let dir = std::env::temp_dir().join(format!(
            "dfusion-http-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&dir).unwrap();
        let cfg = dir.join("config.json");
        std::fs::write(cfg, HARNESS_CONFIG).unwrap();
        std::fs::write(
            dir.join("tokenizer.json"),
            crate::tokenizer::test_tokenizer_json(&[]),
        )
        .unwrap();
        std::fs::write(dir.join("model.safetensors"), b"test binding").unwrap();
        let s = Arc::get_mut(&mut h.state).unwrap();
        let mut args = crate::dfusion::Arguments::default();
        for (flag, value) in [
            (
                "--dfusion-file",
                dir.join("private.dfusion").display().to_string(),
            ),
            ("--dfusion-model", s.models[0].id.clone()),
            ("--dfusion-threshold", "code=80,prose=30".into()),
            ("--dfusion-modes", "idle".into()),
            ("--dfusion-idle-after", "0s".into()),
            ("--dfusion-autonomous-after", "0s".into()),
        ] {
            args.set(flag, value).unwrap();
        }
        s.cfg.dfusion = args.finish().unwrap();
        s.models[0].dir = dir.clone();
        s.cfg.vision = false;
        s.dfusion = fusion::open(&s.cfg, &s.models, None, &s.refused).unwrap();
        (h, dir)
    }

    /// How long [`wait_until`] waits before it fails. It bounds a failure only: a test that passes goes on as
    /// soon as its predicate holds, and a loaded machine may need far longer than an idle one.
    pub const WAIT: Duration = Duration::from_secs(60);

    pub fn wait_until(why: &str, predicate: impl Fn() -> bool) {
        let deadline = Instant::now() + WAIT;
        while !predicate() {
            assert!(Instant::now() < deadline, "{why}");
            thread::sleep(Duration::from_millis(1));
        }
    }


    /// The same harness with the call-form family as its model.
    pub fn call_form_harness() -> Harness {
        model_harness("callform", CALL_FORM_TEMPLATE, Some(CALL_FORM_CONFIG), None)
    }

    /// The same harness with another template (and model family) as its model.
    pub fn model_harness(id: &str, template: &str, config: Option<&str>, spec: Option<&str>) -> Harness {
        model_harness_with(id, template, config, spec, |_| {})
    }

    /// [`model_harness`] with the server configuration changed by `cfg`.
    pub fn model_harness_with(
        id: &str,
        template: &str,
        config: Option<&str>,
        spec: Option<&str>,
        cfg: impl FnOnce(&mut ServerConfig),
    ) -> Harness {
        model_harness_edit(id, template, config, spec, cfg, |_| {})
    }

    /// [`model_harness_with`] with the registered model changed by `edit`.
    pub fn model_harness_edit(
        id: &str,
        template: &str,
        config: Option<&str>,
        spec: Option<&str>,
        cfg: impl FnOnce(&mut ServerConfig),
        edit: impl FnOnce(&mut RegisteredModel),
    ) -> Harness {
        let h = harness();
        let mut server_cfg = h.state.cfg.clone();
        cfg(&mut server_cfg);
        let m = &h.state.models[0];
        let config = config.map(|c| json::parse_json(c).unwrap());
        let (chat, note) = ChatTemplate::from_parts(template, config.as_ref()).unwrap();
        assert!(note.is_none(), "{note:?}");
        let model = RegisteredModel {
            id: id.into(),
            dir: m.dir.clone(),
            spec: spec.map_or_else(|| m.spec.clone(), |s| ModelSpec::from_config_json(s).unwrap()),
            format: chat.format.clone(),
            chat: Some(chat),
            qwen4_protocol: false,
            tekken_meta: None,
            tokenizer: Arc::clone(&m.tokenizer),
            extra_eos_ids: vec![m.tokenizer.token_id("<|tool_response>").unwrap()],
            max_ctx: m.max_ctx,
            ctx_budget: crate::server::ctx_budget::CtxBudget { total: m.max_ctx, slots: 1 },
            gemma_closes_thought: false,
            suppressed: Vec::new(),
            begin_id: None,
            images_left_out: None,
            gen_defaults: m.gen_defaults,
            vision: None,
            n_ctx_train: None,
            n_ctx_max: None,
            audio: None,
            lanes: 1,
            cards: 1,
            text: ModelText::synthetic(PathBuf::from("/nonexistent")),
            is_embedding: false,
            embed_batch: crate::engine::embed::DEFAULT_EMBED_BATCH,
            pooling: crate::model_spec::PoolingType::Last,
            switch_hold: Duration::ZERO,
        };
        let mut model = model;
        edit(&mut model);
        let engine = h.state.slot.lock().unwrap().engine.take();
        let state = Arc::new(AppState {
            ui_page: Default::default(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            images: None,
            refused: Refusals::new(),
            dfusion: None,
            comparison: None,
            card: None,
            cfg: server_cfg,
            models: vec![model],
            slot: Mutex::new(EngineSlot {
                weight_selection: Default::default(),
                engine,
                resident_idx: Some(0),
                lifecycle: Lifecycle::Ready(0),
                detail: String::new(),
                since: Instant::now(),
                last_activity: Instant::now(),
                admin_parked: false,
                hold: false,
                active_requests: 0,
                waiting: vec![0],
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
                insight_off: vec![None],
                teardown_failed: None,
            }),
            card_op: Mutex::new(()),
            cancels: Mutex::new(HashMap::new()),
            next_req_id: AtomicU64::new(1),
            hub: EventHub::new(),
            dtypes: Mutex::new(HashMap::new()),
            turns: TurnQueue::default(),
            proxy: proxy::McpProxy::disabled(),
            tls: None,
            host_cache: None,
            lanes: lanes::LaneHub::new(1),
            embeds: embeddings::EmbedHub::new(1),
            responses: response_store::ResponseStore::new(ResponseStoreLimits::default()),
            media: Mutex::new(
                crate::media::MediaRuntime::for_tests(32),
            ),
            recent: requests::RecentRequests::new(requests::RECENT_REQUESTS),
            insight_ctx: Mutex::new(insight::Contexts::default()),
            stream_heartbeat_ms: AtomicU64::new(SSE_HEARTBEAT_MS),
            turn: crate::server::turn_prefill::TurnPrefill::default(),
            fault_exit: Default::default(),
            refused_prompts: Default::default(),
            files: None,
            batches: None,
        });
        Harness {
            state,
            replies: h.replies,
            prompts: h.prompts,
            images: h.images,
            tier: h.tier,
        }
    }

    /// A chat template with the content macro of a vision-language family: a content list writes
    /// one placeholder block per image / video part, numbered when `add_vision_id` is set.
    pub const VISION_TEMPLATE: &str = r#"{%- set image_count = namespace(value=0) %}
    {%- set video_count = namespace(value=0) %}
    {%- macro render_content(content, is_system_content=false) %}
        {%- if content is string %}
            {{- content }}
        {%- elif content is iterable and content is not mapping %}
            {%- for item in content %}
                {%- if 'image' in item or 'image_url' in item or item.type == 'image' %}
                    {%- if is_system_content %}
                        {{- raise_exception('System message cannot contain images.') }}
                    {%- endif %}
                    {%- set image_count.value = image_count.value + 1 %}
                    {%- if add_vision_id %}
                        {{- 'Picture ' ~ image_count.value ~ ': ' }}
                    {%- endif %}
                    {{- '<|vision_start|><|image_pad|><|vision_end|>' }}
                {%- elif 'video' in item or item.type == 'video' %}
                    {%- set video_count.value = video_count.value + 1 %}
                    {%- if add_vision_id %}
                        {{- 'Video ' ~ video_count.value ~ ': ' }}
                    {%- endif %}
                    {{- '<|vision_start|><|video_pad|><|vision_end|>' }}
                {%- elif item.type == 'audio' %}
                    {{- '<|audio|>' }}
                {%- elif 'text' in item %}
                    {{- item.text }}
                {%- else %}
                    {{- raise_exception('Unexpected item type in content.') }}
                {%- endif %}
            {%- endfor %}
        {%- endif %}
    {%- endmacro %}
    {%- for m in messages %}
        {%- if m.role == 'tool' %}
            {{- '<|im_start|>user\n<tool_response>\n' ~ render_content(m.content) ~ '\n</tool_response><|im_end|>\n' }}
        {%- else %}
            {{- '<|im_start|>' ~ m.role ~ '\n' ~ render_content(m.content, m.role == 'system') ~ '<|im_end|>\n' }}
        {%- endif %}
    {%- endfor %}
    {%- if add_generation_prompt %}
        {{- '<|im_start|>assistant\n' }}
    {%- endif %}"#;

    /// The harness with a vision-language model: the template above, and a tower planned for
    /// images of `max_patches` patches and `max_tokens` image tokens per request.
    pub fn vision_harness(max_patches: u64, max_tokens: u64) -> Harness {
        media_harness(max_patches, max_tokens, None)
    }

    /// The vision harness whose model also takes audio clips (`audio`).
    pub fn media_harness(max_patches: u64, max_tokens: u64, audio: Option<audio_in::AudioServe>) -> Harness {
        let h = harness();
        let m = &h.state.models[0];
        let (chat, _) = ChatTemplate::from_parts(VISION_TEMPLATE, None).unwrap();
        let mut vs = crate::vision::test_util::qwen38_vision_spec();
        let id = |t: &str| m.tokenizer.token_id(t).unwrap();
        vs.image_token_id = id("<|image_pad|>");
        vs.video_token_id = id("<|video_pad|>");
        vs.vision_start_id = id("<|vision_start|>");
        vs.vision_end_id = id("<|vision_end|>");
        let model = RegisteredModel {
            id: "vl".into(),
            dir: m.dir.clone(),
            spec: m.spec.clone(),
            format: chat.format.clone(),
            chat: Some(chat),
            qwen4_protocol: false,
            tekken_meta: None,
            tokenizer: Arc::clone(&m.tokenizer),
            extra_eos_ids: Vec::new(),
            max_ctx: m.max_ctx,
            ctx_budget: crate::server::ctx_budget::CtxBudget { total: m.max_ctx, slots: 1 },
            gemma_closes_thought: false,
            suppressed: Vec::new(),
            begin_id: None,
            images_left_out: None,
            gen_defaults: m.gen_defaults,
            vision: Some(
                VisionServe::new(vs, max_patches, max_tokens, MediaLimits::default()).unwrap(),
            ),
            n_ctx_train: None,
            n_ctx_max: None,
            audio,
            lanes: 1,
            cards: 1,
            text: ModelText::synthetic(PathBuf::from("/nonexistent")),
            is_embedding: false,
            embed_batch: crate::engine::embed::DEFAULT_EMBED_BATCH,
            pooling: crate::model_spec::PoolingType::Last,
            switch_hold: Duration::ZERO,
        };
        let engine = h.state.slot.lock().unwrap().engine.take();
        let state = Arc::new(AppState {
            ui_page: Default::default(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            images: None,
            refused: Refusals::new(),
            dfusion: None,
            comparison: None,
            card: None,
            cfg: h.state.cfg.clone(),
            models: vec![model],
            slot: Mutex::new(EngineSlot {
                weight_selection: Default::default(),
                engine,
                resident_idx: Some(0),
                lifecycle: Lifecycle::Ready(0),
                detail: String::new(),
                since: Instant::now(),
                last_activity: Instant::now(),
                admin_parked: false,
                hold: false,
                active_requests: 0,
                waiting: vec![0],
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
                insight_off: vec![None],
                teardown_failed: None,
            }),
            card_op: Mutex::new(()),
            cancels: Mutex::new(HashMap::new()),
            next_req_id: AtomicU64::new(1),
            hub: EventHub::new(),
            dtypes: Mutex::new(HashMap::new()),
            turns: TurnQueue::default(),
            proxy: proxy::McpProxy::disabled(),
            tls: None,
            host_cache: None,
            responses: response_store::ResponseStore::new(ResponseStoreLimits::default()),
            media: Mutex::new(
                crate::media::MediaRuntime::for_tests(32),
            ),
            lanes: lanes::LaneHub::new(1),
            embeds: embeddings::EmbedHub::new(1),
            recent: requests::RecentRequests::new(requests::RECENT_REQUESTS),
            insight_ctx: Mutex::new(insight::Contexts::default()),
            stream_heartbeat_ms: AtomicU64::new(SSE_HEARTBEAT_MS),
            turn: crate::server::turn_prefill::TurnPrefill::default(),
            fault_exit: Default::default(),
            refused_prompts: Default::default(),
            files: None,
            batches: None,
        });
        Harness {
            state,
            replies: h.replies,
            prompts: h.prompts,
            images: h.images,
            tier: h.tier,
        }
    }

    /// A `data:` URL of a synthetic image (binary PPM, which needs no codec).
    pub fn image_url(w: usize, h: usize, k: usize) -> String {
        let mut f = format!("P6\n{w} {h}\n255\n").into_bytes();
        for y in 0..h {
            for x in 0..w {
                f.extend([(x * 255 / w) as u8, (y * 255 / h) as u8, (k * 40) as u8]);
            }
        }
        format!("data:image/x-portable-pixmap;base64,{}", crate::base64::encode(&f))
    }

    /// Extra request header lines for [`Harness::exchange_with`].
    pub trait HeaderLines {
        fn lines(&self) -> String;
    }

    /// Lines already framed, each ending in `\r\n`.
    impl HeaderLines for str {
        fn lines(&self) -> String {
            self.to_string()
        }
    }

    /// `"Name: value"` lines.
    impl<const N: usize> HeaderLines for [&str; N] {
        fn lines(&self) -> String {
            self.iter().map(|h| format!("{h}\r\n")).collect()
        }
    }

    impl Harness {
        pub fn script(&self, reply: &str) {
            self.replies.lock().unwrap().push_back(reply.to_string());
        }

        pub fn last_prompt(&self) -> String {
            self.prompts
                .lock()
                .unwrap()
                .last()
                .cloned()
                .unwrap_or_default()
        }

        /// One HTTP exchange with the server's connection handler: `(status, body)`, the body with
        /// its transfer chunks joined.
        pub fn post(&self, path: &str, body: &str) -> (u16, String) {
            self.exchange("POST", path, body)
        }

        pub fn get(&self, path: &str) -> (u16, String) {
            self.exchange("GET", path, "")
        }

        pub fn exchange(&self, method: &str, path: &str, body: &str) -> (u16, String) {
            self.exchange_with(method, path, "", body)
        }

        /// [`Self::exchange`] with extra header lines: a string of lines each ending in `\r\n`, or a
        /// list of `"Name: value"` lines. The request's own host is `test`.
        pub fn exchange_with<H: HeaderLines + ?Sized>(
            &self,
            method: &str,
            path: &str,
            headers: &H,
            body: &str,
        ) -> (u16, String) {
            let (status, body, _) = self.exchange_whole(method, path, headers, body);
            (status, body)
        }

        /// The same with the head of the response.
        pub fn exchange_whole<H: HeaderLines + ?Sized>(&self, method: &str, path: &str, headers: &H, body: &str) -> (u16, String, String) {
            let headers = headers.lines();
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let state = Arc::clone(&self.state);
            let server = thread::spawn(move || {
                let (s, _) = listener.accept().unwrap();
                handle_connection(state, s);
            });
            let mut c = TcpStream::connect(addr).unwrap();
            write!(
                c,
                "{method} {path} HTTP/1.1\r\nHost: test\r\n{headers}Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
            let mut raw = Vec::new();
            c.read_to_end(&mut raw).unwrap();
            drop(c);
            server.join().unwrap();
            let split = raw
                .windows(4)
                .position(|w| w == b"\r\n\r\n")
                .expect("a response head");
            let head = String::from_utf8_lossy(&raw[..split]).into_owned();
            let status: u16 = head.split_whitespace().nth(1).unwrap().parse().unwrap();
            let mut rest = &raw[split + 4..];
            if !head.contains("Transfer-Encoding: chunked") {
                return (status, String::from_utf8_lossy(rest).into_owned(), head);
            }
            let mut out = Vec::new();
            loop {
                let eol = rest
                    .windows(2)
                    .position(|w| w == b"\r\n")
                    .expect("a chunk size line");
                let n = usize::from_str_radix(std::str::from_utf8(&rest[..eol]).unwrap().trim(), 16)
                    .unwrap();
                if n == 0 {
                    break;
                }
                out.extend_from_slice(&rest[eol + 2..eol + 2 + n]);
                rest = &rest[eol + 2 + n + 2..];
            }
            (status, String::from_utf8(out).unwrap(), head)
        }

        pub fn chat(&self, extra: &str) -> (u16, JsonValue) {
            let body = format!(
                "{{\"messages\":[{{\"role\":\"user\",\"content\":\"Weather in Oslo?\"}}]{extra}}}"
            );
            let (status, text) = self.post("/v1/chat/completions", &body);
            (
                status,
                json::parse_json(&text).unwrap_or_else(|e| panic!("{e}: {text}")),
            )
        }
    }


    pub fn s<'a>(v: &'a JsonValue, path: &[&str]) -> &'a str {
        at(v, path)
            .as_str()
            .unwrap_or_else(|| panic!("{path:?} is not a string in {}", v.dump()))
    }

    pub fn at<'a>(v: &'a JsonValue, path: &[&str]) -> &'a JsonValue {
        path.iter().fold(v, |cur, key| match key.parse::<usize>() {
            Ok(i) => &cur
                .as_array()
                .unwrap_or_else(|| panic!("{key} of {}", cur.dump()))[i],
            Err(_) => cur
                .get(key)
                .unwrap_or_else(|| panic!("no '{key}' in {}", cur.dump())),
        })
    }

    /// A chat-completion stream put back together.
    #[derive(Default)]
    pub struct ChatStream {
        pub reasoning: String,
        pub content: String,
        /// `(id, name, arguments)` per call index.
        pub calls: Vec<(String, String, String)>,
        pub finish: String,
        pub done: bool,
    }

    pub fn collect_chat_stream(body: &str) -> ChatStream {
        let mut st = ChatStream::default();
        for line in body.lines().filter_map(|l| l.strip_prefix("data: ")) {
            if line == "[DONE]" {
                st.done = true;
                continue;
            }
            let chunk = json::parse_json(line).unwrap();
            let choice = at(&chunk, &["choices", "0"]);
            if let Some(f) = choice.get("finish_reason").and_then(JsonValue::as_str) {
                st.finish = f.to_string();
            }
            let delta = at(choice, &["delta"]);
            let text = |key: &str| delta.get(key).and_then(JsonValue::as_str).unwrap_or("");
            st.reasoning.push_str(text("reasoning_content"));
            st.content.push_str(text("content"));
            for tc in delta
                .get("tool_calls")
                .and_then(JsonValue::as_array)
                .unwrap_or(&[])
            {
                let i = tc.get("index").and_then(JsonValue::as_u64).unwrap() as usize;
                if let Some(id) = tc.get("id").and_then(JsonValue::as_str) {
                    // a call's first fragment: the next index, with its type and name
                    assert_eq!(i, st.calls.len(), "a header for a new index");
                    assert_eq!(s(tc, &["type"]), "function");
                    let name = s(tc, &["function", "name"]).to_string();
                    st.calls.push((id.to_string(), name, String::new()));
                }
                assert!(i < st.calls.len(), "a fragment before its header");
                let args = tc
                    .get("function")
                    .and_then(|f| f.get("arguments"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                st.calls[i].2.push_str(args);
            }
        }
        st
    }

    pub const CALL_REPLY: &str = "I should look it up.\n</think>\n\nLet me check.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo \"S\"\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>";


    pub const MESSAGES_TOOLS: &str = r#""tools":[{"name":"get_weather","description":"Weather.","input_schema":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}]"#;


    /// Sends a request on a fresh connection to the server and returns the connection. A read waits long
    /// enough for a machine that runs several suites at once.
    pub fn send_raw(state: &Arc<AppState>, path: &str, body: &str) -> TcpStream {
        let mut c = TcpStream::connect(serve(state, 1)).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
        write!(
            c,
            "POST {path} HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        c
    }

    /// Reads from `c` until `raw` holds `n` copies of `needle`.
    pub fn read_until_count(c: &mut TcpStream, raw: &mut Vec<u8>, needle: &str, n: usize) {
        let mut buf = [0u8; 4096];
        while String::from_utf8_lossy(raw).matches(needle).count() < n {
            match c.read(&mut buf) {
                Ok(0) => panic!("the stream ended: {:?}", String::from_utf8_lossy(raw)),
                Ok(k) => raw.extend_from_slice(&buf[..k]),
                Err(e) => panic!(
                    "no {needle:?} within the timeout ({e}): {:?}",
                    String::from_utf8_lossy(raw)
                ),
            }
        }
    }


    /// The content blocks a streamed Messages reply rebuilds to, as `(type, text or input)`.
    pub fn streamed_message_blocks(body: &str) -> Vec<(String, String)> {
        let mut blocks: Vec<(String, String)> = Vec::new();
        for e in body.split("\n\n").filter(|e| !e.is_empty()) {
            let (name, data) = e.split_once('\n').unwrap();
            let d = json::parse_json(data.strip_prefix("data: ").unwrap()).unwrap();
            match name.strip_prefix("event: ").unwrap() {
                "content_block_start" => {
                    blocks.push((s(&d, &["content_block", "type"]).to_string(), String::new()))
                }
                "content_block_delta" => {
                    let i = at(&d, &["index"]).as_u64().unwrap() as usize;
                    let delta = at(&d, &["delta"]);
                    let field = match s(delta, &["type"]) {
                        "thinking_delta" => "thinking",
                        "text_delta" => "text",
                        "input_json_delta" => "partial_json",
                        _ => continue,
                    };
                    blocks[i].1.push_str(s(delta, &[field]));
                }
                _ => {}
            }
        }
        for b in blocks.iter_mut().filter(|b| b.0 == "tool_use") {
            b.1 = json::parse_json(&b.1).unwrap().dump();
        }
        blocks
    }


    /// A Gemma 4 model's configuration (the family's template has no effort setting).
    pub const GEMMA4_SPEC: &str = r#"{"architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4",
        "text_config": {"model_type": "gemma4_text", "hidden_size": 5376, "intermediate_size": 21504, "vocab_size": 262144,
            "num_hidden_layers": 60, "num_attention_heads": 32, "num_key_value_heads": 16,
            "head_dim": 256, "global_head_dim": 512, "num_global_key_value_heads": 4,
            "sliding_window": 1024, "attention_k_eq_v": true,
            "rope_parameters": {"sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                "full_attention": {"rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 0.25}}}}"#;


    /// The harness with the MCP proxy, the HTTPS listener and the API key set as given.
    pub fn net_harness(
        proxy: proxy::McpProxy,
        tls: Option<crate::tls::TlsServer>,
        api_key: Option<&str>,
    ) -> Harness {
        let Harness {
            state,
            replies,
            prompts,
            images,
            tier,
        } = harness();
        let mut st = Arc::try_unwrap(state).ok().expect("the harness owns its state");
        st.proxy = proxy;
        st.tls = tls;
        st.cfg.api_key = api_key.map(str::to_string);
        Harness {
            state: Arc::new(st),
            replies,
            prompts,
            images,
            tier,
        }
    }

    /// A proxy that may reach the loopback address (where the tests' target listens).
    pub fn loopback_proxy(keyed: bool) -> proxy::McpProxy {
        let opts = ProxyOptions {
            enabled: true,
            allow_private: vec!["127.0.0.1".into()],
            ..ProxyOptions::default()
        };
        proxy::McpProxy::new(&opts, keyed).unwrap()
    }

    /// A target on a loopback port that answers every request with `body` as JSON and records the
    /// head of each request it got.
    pub fn json_target(body: &'static str) -> (u16, Arc<Mutex<Vec<String>>>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        thread::spawn(move || {
            for tcp in l.incoming() {
                let Ok(mut tcp) = tcp else { break };
                let mut buf = Vec::new();
                let mut b = [0u8; 2048];
                let head_end = loop {
                    if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break Some(i + 4);
                    }
                    match tcp.read(&mut b) {
                        Ok(0) | Err(_) => break None,
                        Ok(n) => buf.extend_from_slice(&b[..n]),
                    }
                };
                // The body is read too before the answer goes out: a socket closed with request
                // bytes still unread resets the connection, and the client loses the answer.
                if let Some(head_end) = head_end {
                    let head = String::from_utf8_lossy(&buf[..head_end]).to_ascii_lowercase();
                    let body_len = head
                        .lines()
                        .find_map(|l| l.strip_prefix("content-length:"))
                        .and_then(|v| v.trim().parse::<usize>().ok())
                        .unwrap_or(0);
                    while buf.len() < head_end + body_len {
                        match tcp.read(&mut b) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => buf.extend_from_slice(&b[..n]),
                        }
                    }
                }
                log.lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&buf).to_ascii_lowercase());
                let _ = write!(
                    tcp,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: s-1\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                );
            }
        });
        (port, seen)
    }

    /// Serves the next `n` connections with the server's connection handler.
    pub fn serve(state: &Arc<AppState>, n: usize) -> std::net::SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let state = Arc::clone(state);
        thread::spawn(move || {
            for _ in 0..n {
                let Ok((s, _)) = listener.accept() else { break };
                let st = Arc::clone(&state);
                thread::spawn(move || handle_connection(st, s));
            }
        });
        addr
    }

    /// `(status, head in lower case, body with its transfer chunks joined)` of a raw response.
    pub fn split_response(raw: &[u8]) -> (u16, String, String) {
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .unwrap_or_else(|| panic!("no response head in {:?}", String::from_utf8_lossy(raw)));
        let head = String::from_utf8_lossy(&raw[..split]).to_ascii_lowercase();
        let status: u16 = head.split_whitespace().nth(1).unwrap().parse().unwrap();
        let mut rest = &raw[split + 4..];
        if !head.contains("transfer-encoding: chunked") {
            return (status, head, String::from_utf8_lossy(rest).into_owned());
        }
        let mut out = Vec::new();
        while let Some(eol) = rest.windows(2).position(|w| w == b"\r\n") {
            let n = usize::from_str_radix(std::str::from_utf8(&rest[..eol]).unwrap().trim(), 16)
                .unwrap();
            if n == 0 {
                break;
            }
            out.extend_from_slice(&rest[eol + 2..eol + 2 + n]);
            rest = &rest[eol + 2 + n + 2..];
        }
        (status, head, String::from_utf8_lossy(&out).into_owned())
    }

    /// One plain-HTTP exchange: `head` is the request line and header lines, `body` its body.
    pub fn plain_exchange(state: &Arc<AppState>, head: &str, body: &str) -> (u16, String, String) {
        let addr = serve(state, 1);
        let mut c = TcpStream::connect(addr).unwrap();
        write!(c, "{head}\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let mut raw = Vec::new();
        let _ = c.read_to_end(&mut raw);
        split_response(&raw)
    }

    pub fn proxy_path(port: u16) -> String {
        format!("/cors-proxy?url=http%3A%2F%2F127.0.0.1%3A{port}%2Fmcp")
    }


    /// One exchange over TLS with the engine's own client: `(status, head, body)`.
    pub fn tls_exchange(
        client: &crate::tls::TlsClient,
        addr: std::net::SocketAddr,
        name: &str,
        head: &str,
        body: &str,
    ) -> (u16, String, String) {
        let mut c = client
            .connect(TcpStream::connect(addr).unwrap(), name)
            .expect("a TLS connection to the server");
        write!(c, "{head}\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let mut raw = Vec::new();
        let _ = c.read_to_end(&mut raw);
        split_response(&raw)
    }


    /// The harness with its model served with `n` lanes (`--parallel`).
    pub fn lane_harness(n: usize) -> Harness {
        lane_harness_family(n, ModelFamily::Qwen35Dense)
    }

    pub fn lane_harness_family(n: usize, family: ModelFamily) -> Harness {
        let h = harness();
        let m = &h.state.models[0];
        let (chat, _) = ChatTemplate::from_parts(chat::TEST_TEMPLATE, None).unwrap();
        let mut spec = m.spec.clone();
        spec.family = family;
        let model = RegisteredModel {
            id: m.id.clone(),
            dir: m.dir.clone(),
            spec,
            format: m.format.clone(),
            chat: Some(chat),
            qwen4_protocol: false,
            tekken_meta: None,
            tokenizer: Arc::clone(&m.tokenizer),
            extra_eos_ids: m.extra_eos_ids.clone(),
            max_ctx: m.max_ctx,
            ctx_budget: crate::server::ctx_budget::CtxBudget { total: m.max_ctx, slots: 1 },
            gemma_closes_thought: false,
            suppressed: Vec::new(),
            begin_id: None,
            images_left_out: None,
            gen_defaults: m.gen_defaults,
            vision: None,
            n_ctx_train: None,
            n_ctx_max: None,
            audio: None,
            lanes: n,
            cards: 1,
            text: ModelText::synthetic(PathBuf::from("/nonexistent")),
            is_embedding: false,
            embed_batch: crate::engine::embed::DEFAULT_EMBED_BATCH,
            pooling: crate::model_spec::PoolingType::Last,
            switch_hold: Duration::ZERO,
        };
        let engine = h.state.slot.lock().unwrap().engine.take();
        let mut cfg = h.state.cfg.clone();
        cfg.parallel = n as u64;
        let state = Arc::new(AppState {
            ui_page: Default::default(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            images: None,
            refused: Refusals::new(),
            dfusion: None,
            comparison: None,
            card: None,
            cfg,
            models: vec![model],
            slot: Mutex::new(EngineSlot {
                weight_selection: Default::default(),
                engine,
                resident_idx: Some(0),
                lifecycle: Lifecycle::Ready(0),
                detail: String::new(),
                since: Instant::now(),
                last_activity: Instant::now(),
                admin_parked: false,
                hold: false,
                active_requests: 0,
                waiting: vec![0],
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
                insight_off: vec![None],
                teardown_failed: None,
            }),
            card_op: Mutex::new(()),
            cancels: Mutex::new(HashMap::new()),
            next_req_id: AtomicU64::new(1),
            hub: EventHub::new(),
            dtypes: Mutex::new(HashMap::new()),
            turns: TurnQueue::default(),
            proxy: proxy::McpProxy::disabled(),
            tls: None,
            host_cache: None,
            lanes: lanes::LaneHub::new(1),
            embeds: embeddings::EmbedHub::new(1),
            recent: requests::RecentRequests::new(requests::RECENT_REQUESTS),
            insight_ctx: Mutex::new(insight::Contexts::default()),
            responses: response_store::ResponseStore::new(ResponseStoreLimits::default()),
            media: Mutex::new(
                crate::media::MediaRuntime::for_tests(32),
            ),
            stream_heartbeat_ms: AtomicU64::new(SSE_HEARTBEAT_MS),
            turn: crate::server::turn_prefill::TurnPrefill::default(),
            fault_exit: Default::default(),
            refused_prompts: Default::default(),
            files: None,
            batches: None,
        });
        Harness { state, ..h }
    }


    /// The stop has marked this reply and released the lock it holds through generation cancellation.
    pub(in crate::server::http_tests) fn stop_finished(entry: &crate::server::prompt_prep::CancelEntry) -> bool {
        entry.ended_by_stop() && entry.engine.try_lock().is_ok()
    }

    #[test]
    fn stop_finished_waits_for_the_generation_cancel() {
        let entry = crate::server::prompt_prep::CancelEntry::rounds();
        assert!(!stop_finished(&entry));
        let cancelling = entry.engine.lock().unwrap();
        entry.by_stop.store(true, Ordering::SeqCst);
        assert!(!stop_finished(&entry));
        drop(cancelling);
        assert!(stop_finished(&entry));
    }

    /// The replies of a server that was asked to stop `ago`, while `during` runs.
    pub fn stops_replies<T>(h: &Harness, ago: u64, during: impl FnOnce() -> T) -> T {
        let ends = AtomicBool::new(false);
        thread::scope(|s| {
            s.spawn(|| crate::server::fault_exit::end_replies(&h.state, Instant::now() - Duration::from_secs(ago), &ends));
            // (also behind a failed check, which would else wait for that thread for good)
            struct Ends<'a>(&'a AtomicBool);
            impl Drop for Ends<'_> {
                fn drop(&mut self) {
                    self.0.store(true, Ordering::Release);
                }
            }
            let _ends = Ends(&ends);
            during()
        })
    }


    /// The harness with an HTTPS listener (when the test certificate can be made) and `--tls-http`.
    pub fn mode_harness(
        tls: Option<crate::tls::TlsServer>,
        mode: crate::core::listener::PlainHttpMode,
    ) -> Harness {
        let Harness {
            state,
            replies,
            prompts,
            images,
            tier,
        } = net_harness(loopback_proxy(false), tls, None);
        let mut st = Arc::try_unwrap(state).ok().expect("the harness owns its state");
        st.cfg.tls_http = mode;
        Harness {
            state: Arc::new(st),
            replies,
            prompts,
            images,
            tier,
        }
    }

    /// One plain-HTTP exchange with a server on `addr`: `(status, head in lower case, body)`.
    pub fn plain_at(addr: std::net::SocketAddr, head: &str, body: &str) -> (u16, String, String) {
        let mut c = TcpStream::connect(addr).unwrap();
        write!(c, "{head}\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let mut raw = Vec::new();
        let _ = c.read_to_end(&mut raw);
        split_response(&raw)
    }


    /// The harness with its server configuration changed by `tweak`.
    pub fn configured_harness(tweak: impl FnOnce(&mut ServerConfig)) -> Harness {
        let Harness {
            state,
            replies,
            prompts,
            images,
            tier,
        } = harness();
        let mut st = Arc::try_unwrap(state)
            .ok()
            .expect("the harness owns its state");
        tweak(&mut st.cfg);
        Harness {
            state: Arc::new(st),
            replies,
            prompts,
            images,
            tier,
        }
    }

    /// The harness serving a second model, `other` (multi-model mode: the model list gives each
    /// model's state). The second model has no chat template; these tests send it no chat.
    pub fn two_model_harness() -> Harness {
        let Harness {
            state,
            replies,
            prompts,
            images,
            tier,
        } = harness();
        let mut st = Arc::try_unwrap(state)
            .ok()
            .expect("the harness owns its state");
        let m = &st.models[0];
        let other = RegisteredModel {
            id: "other".into(),
            dir: m.dir.clone(),
            spec: m.spec.clone(),
            format: m.format.clone(),
            chat: None,
            qwen4_protocol: false,
            tekken_meta: None,
            tokenizer: Arc::clone(&m.tokenizer),
            extra_eos_ids: Vec::new(),
            max_ctx: m.max_ctx,
            ctx_budget: crate::server::ctx_budget::CtxBudget { total: m.max_ctx, slots: 1 },
            gemma_closes_thought: false,
            suppressed: Vec::new(),
            begin_id: None,
            images_left_out: None,
            gen_defaults: m.gen_defaults,
            vision: None,
            n_ctx_train: None,
            n_ctx_max: None,
            audio: None,
            lanes: 1,
            cards: 1,
            text: ModelText::synthetic(PathBuf::from("/nonexistent")),
            is_embedding: false,
            embed_batch: crate::engine::embed::DEFAULT_EMBED_BATCH,
            pooling: crate::model_spec::PoolingType::Last,
            switch_hold: Duration::ZERO,
        };
        st.models.push(other);
        st.slot.get_mut().unwrap().waiting = vec![0; 2];
        st.lanes = lanes::LaneHub::new(2);
        st.embeds = embeddings::EmbedHub::new(2);
        Harness {
            state: Arc::new(st),
            replies,
            prompts,
            images,
            tier,
        }
    }


    /// The JSON of each `data:` event in `raw` (the bytes of an event stream so far, chunk framing
    /// included: the server writes each event in one chunk).
    pub fn sse_events(raw: &[u8]) -> Vec<JsonValue> {
        let text = String::from_utf8_lossy(raw);
        text.split("data: ")
            .skip(1)
            .filter_map(|rest| rest.split_once("\n\n").map(|(json, _)| json))
            .map(|j| json::parse_json(j).unwrap_or_else(|e| panic!("{e}: {j}")))
            .collect()
    }

    /// Reads from `c` until `raw` holds `n` whole events (or the read times out).
    pub fn read_sse_until(c: &mut TcpStream, raw: &mut Vec<u8>, n: usize) -> Vec<JsonValue> {
        let mut buf = [0u8; 4096];
        loop {
            let evs = sse_events(raw);
            if evs.len() >= n {
                return evs;
            }
            match c.read(&mut buf) {
                Ok(0) => panic!("the stream ended after {} events", evs.len()),
                Ok(k) => raw.extend_from_slice(&buf[..k]),
                Err(e) => panic!("no event {} within the timeout: {e}", evs.len() + 1),
            }
        }
    }


    /// `gaudium.ignored` of a chat reply (empty when the reply has none).
    pub fn ignored_of(r: &JsonValue) -> Vec<String> {
        at(r, &["gaudium"])
            .get("ignored")
            .and_then(JsonValue::as_array)
            .map(|a| a.iter().map(|x| x.as_str().unwrap().to_string()).collect())
            .unwrap_or_default()
    }


    /// [`two_model_harness`] with a third served model, `third`: models `tags`, `other`, `third`.
    pub fn three_model_harness() -> Harness {
        let Harness {
            state,
            replies,
            prompts,
            images,
            tier,
        } = two_model_harness();
        let mut st = Arc::try_unwrap(state)
            .ok()
            .expect("the harness owns its state");
        let m = &st.models[1];
        let third = RegisteredModel {
            id: "third".into(),
            dir: m.dir.clone(),
            spec: m.spec.clone(),
            format: m.format.clone(),
            chat: None,
            qwen4_protocol: false,
            tekken_meta: None,
            tokenizer: Arc::clone(&m.tokenizer),
            extra_eos_ids: Vec::new(),
            max_ctx: m.max_ctx,
            ctx_budget: crate::server::ctx_budget::CtxBudget { total: m.max_ctx, slots: 1 },
            gemma_closes_thought: false,
            suppressed: Vec::new(),
            begin_id: None,
            images_left_out: None,
            gen_defaults: m.gen_defaults,
            vision: None,
            n_ctx_train: None,
            n_ctx_max: None,
            audio: None,
            lanes: 1,
            cards: 1,
            text: ModelText::synthetic(PathBuf::from("/nonexistent")),
            is_embedding: false,
            embed_batch: crate::engine::embed::DEFAULT_EMBED_BATCH,
            pooling: crate::model_spec::PoolingType::Last,
            switch_hold: Duration::ZERO,
        };
        st.models.push(third);
        st.slot.get_mut().unwrap().waiting = vec![0; 3];
        st.embeds = embeddings::EmbedHub::new(3);
        Harness {
            state: Arc::new(st),
            replies,
            prompts,
            images,
            tier,
        }
    }

    pub const MESSAGES_HEADERS: &str = "anthropic-version: 2023-06-01\r\n";

    /// The ids of a model list, its `has_more`, `first_id` and `last_id`.
    pub fn model_page(body: &str) -> (Vec<String>, bool, Option<String>, Option<String>) {
        let v = json::parse_json(body).unwrap_or_else(|e| panic!("{e}: {body}"));
        let ids = match at(&v, &["data"]) {
            JsonValue::Array(items) => items
                .iter()
                .map(|m| s(m, &["id"]).to_string())
                .collect(),
            other => panic!("data is not a list: {}", other.dump()),
        };
        let more = match at(&v, &["has_more"]) {
            JsonValue::Bool(b) => *b,
            other => panic!("has_more is not a boolean: {}", other.dump()),
        };
        let id = |k: &str| at(&v, &[k]).as_str().map(str::to_string);
        (ids, more, id("first_id"), id("last_id"))
    }


    pub const STRICT_TOOLS: &str = r#""tools":[{"type":"function","function":{"name":"get_weather","strict":true,"parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city","days"],"additionalProperties":false}}}]"#;


    impl Harness {
        /// Holds the next generation after `n` tokens.
        pub fn hold_after(&self, n: usize) {
            self.tier.lock().unwrap().hold_after = Some(n);
        }

        /// [`Harness::hold_after`] until the answer is dropped. Made inside a scope of threads, it lets the held
        /// one go also where the test fails, before the scope waits for it.
        pub fn hold_until_dropped(&self, n: usize) -> impl Drop + '_ {
            struct Held<'a>(&'a Harness);
            impl Drop for Held<'_> {
                fn drop(&mut self) {
                    self.0.release();
                }
            }
            self.hold_after(n);
            Held(self)
        }

        /// Waits until the generation is held, and returns the id of the request it serves.
        pub fn held_request(&self) -> String {
            let t0 = std::time::Instant::now();
            while !self.tier.lock().unwrap().paused {
                assert!(t0.elapsed() < Duration::from_secs(20), "the generation was never held");
                thread::sleep(Duration::from_millis(1));
            }
            let ids: Vec<String> = self.state.cancels.lock().unwrap().keys().cloned().collect();
            assert_eq!(ids.len(), 1, "{ids:?}");
            ids[0].clone()
        }

        pub fn release(&self) {
            self.tier.lock().unwrap().hold_after = None;
        }
    }


    impl Harness {
        /// Waits until a second request, besides `held`, can be cancelled (it waits for the card),
        /// and returns its id.
        pub fn queued_request(&self, held: &str) -> String {
            let t0 = std::time::Instant::now();
            loop {
                let ids: Vec<String> = self
                    .state
                    .cancels
                    .lock()
                    .unwrap()
                    .keys()
                    .filter(|k| *k != held)
                    .cloned()
                    .collect();
                if let [id] = ids.as_slice() {
                    return id.clone();
                }
                assert!(t0.elapsed() < Duration::from_secs(20), "no second request queued");
                thread::sleep(Duration::from_millis(1));
            }
        }

        /// Waits up to 10 s for `t` to finish while the held generation stays held.
        pub fn ends_while_held<T>(&self, t: &thread::ScopedJoinHandle<'_, T>) {
            let t0 = std::time::Instant::now();
            while !t.is_finished() {
                assert!(
                    t0.elapsed() < Duration::from_secs(10),
                    "the cancelled request still waits for the card"
                );
                thread::sleep(Duration::from_millis(1));
            }
            assert!(self.tier.lock().unwrap().paused, "the held request was let go");
        }

        pub fn engine_prompts(&self) -> usize {
            self.prompts.lock().unwrap().len()
        }
    }

    /// Lets a held generation go when dropped, so a failed assertion never leaves a test waiting.
    pub struct ReleaseOnDrop<'a>(pub &'a Harness);

    impl Drop for ReleaseOnDrop<'_> {
        fn drop(&mut self) {
            self.0.release();
        }
    }


    /// The `logprobs.content` entries of a chat reply, or of every chunk of a stream, in order.
    pub fn logprob_entries(v: &[&JsonValue]) -> Vec<JsonValue> {
        v.iter()
            .filter_map(|c| c.get("logprobs").and_then(|l| l.get("content")))
            .flat_map(|c| c.as_array().unwrap().to_vec())
            .collect()
    }


    /// Clips of up to 100 soft tokens.
    pub fn audio_serve() -> audio_in::AudioServe {
        audio_in::AudioServe {
            budget: crate::engine::gemma4::audio::AudioBudget::new(100, 750).unwrap(),
            dims: audio_in::tests::e4b_dims(),
        }
    }


    /// A model that encodes chats with the Qwen4 segment protocol: the harness's model with the
    /// protocol's think and tool tokens added to its tokenizer.
    pub fn qwen4_model() -> RegisteredModel {
        let h = harness();
        let m = &h.state.models[0];
        let mut tokens = HARNESS_TOKENS.to_vec();
        tokens.extend([
            ("<think>", true),
            ("</think>", true),
            ("<tool_call>", true),
            ("</tool_call>", true),
        ]);
        let mut spec = m.spec.clone();
        spec.family = ModelFamily::Qwen4Moe;
        RegisteredModel {
            id: "qwen4".into(),
            dir: m.dir.clone(),
            spec,
            format: OutputFormat::default(),
            chat: None,
            qwen4_protocol: true,
            tekken_meta: None,
            tokenizer: Arc::new(crate::tokenizer::test_tokenizer(&tokens)),
            extra_eos_ids: Vec::new(),
            max_ctx: m.max_ctx,
            ctx_budget: crate::server::ctx_budget::CtxBudget { total: m.max_ctx, slots: 1 },
            gemma_closes_thought: false,
            suppressed: Vec::new(),
            begin_id: None,
            images_left_out: None,
            gen_defaults: m.gen_defaults,
            vision: None,
            n_ctx_train: None,
            n_ctx_max: None,
            audio: None,
            lanes: 1,
            cards: 1,
            text: ModelText::synthetic(PathBuf::from("/nonexistent")),
            is_embedding: false,
            embed_batch: crate::engine::embed::DEFAULT_EMBED_BATCH,
            pooling: crate::model_spec::PoolingType::Last,
            switch_hold: Duration::ZERO,
        }
    }

    /// The ids of a chat body rendered and tokenized for `m`.
    pub fn qwen4_ids(m: &RegisteredModel, body: &str) -> Result<(ChatPrompt, Vec<i32>), String> {
        let p = render_prompt(m, &json::parse_json(body).unwrap())?;
        let (ids, media, clips) = tokenize_prompt(m, &p, false)?;
        assert!(media.is_none() && clips.heard().next().is_none());
        Ok((p, ids))
    }

    /// Whether `needle` occurs in `hay` as a contiguous run.
    pub fn has_run(hay: &[i32], needle: &[i32]) -> bool {
        hay.windows(needle.len()).any(|w| w == needle)
    }


}

#[cfg(test)]
pub(super) use inner::*;
