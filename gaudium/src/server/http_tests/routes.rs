//! Props, templates, routing, MCP proxy, TLS/HTTPS/HSTS, and X-Ray HTTP route tests.

#[cfg(test)]
pub(super) mod cases {
    use super::super::*;

    #[test]
    fn template_and_token_count_endpoints_and_props() {
        let h = harness();
        let body = format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"Hi\"}}],{TOOLS}}}");
        let (status, text) = h.post("/apply-template", &body);
        assert_eq!(status, 200);
        let prompt = json::parse_json(&text).unwrap();
        assert!(
            s(&prompt, &["prompt"]).contains("<tools>")
                && s(&prompt, &["prompt"]).ends_with("<think>\n")
        );
        let (_, text) = h.post("/gaudium/count_tokens", &body);
        let with_tools = at(&json::parse_json(&text).unwrap(), &["n_prompt_tokens"])
            .as_u64()
            .unwrap();
        let (_, text) = h.post(
            "/gaudium/count_tokens",
            r#"{"messages":[{"role":"user","content":"Hi"}]}"#,
        );
        let without = at(&json::parse_json(&text).unwrap(), &["n_prompt_tokens"])
            .as_u64()
            .unwrap();
        assert!(
            with_tools > without + 100,
            "{with_tools} vs {without}: the tools count"
        );
        let (status, text) = h.post(
            "/v1/messages/count_tokens",
            &format!("{{{MESSAGES_TOOLS},\"messages\":[{{\"role\":\"user\",\"content\":\"Hi\"}}]}}"),
        );
        assert_eq!(status, 200, "{text}");
        assert!(
            at(&json::parse_json(&text).unwrap(), &["input_tokens"])
                .as_u64()
                .unwrap()
                > without
        );

        let props = json::parse_json(&h.state.props_json(0, true)).unwrap();
        let caps = at(&props, &["chat_template_caps"]);
        for key in [
            "supports_tools",
            "supports_tool_calls",
            "supports_parallel_tool_calls",
        ] {
            assert_eq!(
                caps.get(key).and_then(JsonValue::as_bool),
                Some(true),
                "{key}"
            );
        }
    }


    #[test]
    fn props_advertise_the_template_family_and_its_effort_levels() {
        let props = |h: &Harness| {
            let (status, text) = h.get("/props");
            assert_eq!(status, 200, "{text}");
            json::parse_json(&text).unwrap()
        };
        let levels = |p: &JsonValue| -> Vec<String> {
            at(p, &["chat_template_caps", "reasoning_effort_levels"])
                .as_array()
                .unwrap()
                .iter()
                .map(|l| l.as_str().unwrap().to_string())
                .collect()
        };
        let supported =
            |p: &JsonValue| at(p, &["chat_template_caps", "supports_reasoning_effort"]).as_bool();

        // a Qwen3.5-family model whose template has three effort levels
        let h = model_harness("effort", chat::EFFORT_TEMPLATE, None, None);
        let p = props(&h);
        assert_eq!(s(&p, &["chat_template"]), "qwen3.5");
        assert_eq!(supported(&p), Some(true));
        assert_eq!(levels(&p), ["low", "medium", "xhigh"]);
        assert_eq!(at(&p, &["chat_template_caps", "supports_thinking_off"]).as_bool(), Some(true));
        // each advertised level reaches the prompt as the template defines it
        for (level, system) in [("low", true), ("medium", false), ("xhigh", true)] {
            let (status, text) = h.post(
                "/apply-template",
                &format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"Hi\"}}],\"reasoning_effort\":\"{level}\"}}"),
            );
            assert_eq!(status, 200, "{text}");
            let prompt = json::parse_json(&text).unwrap();
            assert_eq!(
                s(&prompt, &["prompt"]).starts_with(&format!("<|im_start|>system\nThink at {level}.")),
                system,
                "{level}"
            );
        }
        // a level the model does not have goes to the nearest one, a name off the scale is refused
        h.script("Fine.");
        let (status, _) = h.chat(",\"reasoning_effort\":\"high\"");
        assert_eq!(status, 200);
        assert!(h.last_prompt().starts_with("<|im_start|>system\nThink at xhigh."));
        let (status, reply) = h.chat(",\"reasoning_effort\":\"turbo\"");
        assert_eq!(status, 400, "{reply:?}");

        // levels only and no switch: a request without reasoning is taken all the same, so the page may offer it
        const LEVELS_ONLY: &str = "{%- if (reasoning_effort | default('high', true)) not in ['low', 'high'] %}{{ raise_exception('no') }}{% endif %}{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
        let h = model_harness("levels", LEVELS_ONLY, None, None);
        let p = props(&h);
        assert_eq!(levels(&p), ["low", "high"]);
        assert_eq!(at(&p, &["chat_template_caps", "supports_thinking_off"]).as_bool(), Some(true));
        h.script("Fine.");
        let (status, reply) = h.chat(",\"chat_template_kwargs\":{\"enable_thinking\":false}");
        assert_eq!(status, 200, "{reply:?}");

        // a Gemma 4 model: its template has no effort setting
        let h = model_harness(
            "gemma",
            CALL_FORM_TEMPLATE,
            Some(CALL_FORM_CONFIG),
            Some(GEMMA4_SPEC),
        );
        let p = props(&h);
        assert_eq!(s(&p, &["chat_template"]), "gemma4");
        assert_eq!(supported(&p), Some(false));
        assert!(levels(&p).is_empty());
        // an effort there only asks for reasoning
        let (status, text) = h.post(
            "/apply-template",
            r#"{"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"turbo"}"#,
        );
        assert_eq!(status, 200, "{text}");
    }

    #[test]
    fn a2ui_declaration_adds_the_instructions_to_the_system_turn() {
        let h = harness();
        // a request that declares nothing renders as before
        h.script("Hello.");
        let (status, _) = h.chat("");
        assert_eq!(status, 200);
        assert!(!h.last_prompt().contains("a2ui"));

        // a declared renderer: the instructions open the conversation as a system turn
        h.script("A form helps.\n</think>\n\nHere.\n<a2ui-json>\n[]\n</a2ui-json>");
        let (status, reply) = h.chat(",\"gaudium_a2ui\":true");
        assert_eq!(status, 200, "{reply:?}");
        let prompt = h.last_prompt();
        assert!(
            prompt.starts_with("<|im_start|>system\n# Interactive interfaces (A2UI 1.0)"),
            "{prompt}"
        );
        assert!(prompt.contains("<|im_end|>\n<|im_start|>user\nWeather in Oslo?"));
        // the model's block reaches the client inside the ordinary content
        assert!(s(&reply, &["choices", "0", "message", "content"]).contains("<a2ui-json>"));

        // the same prompt is what the template and token-count endpoints see
        let body = r#"{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"}],"gaudium_a2ui":{"1.0":{"supportedCatalogIds":["https://a2ui.org/specification/v1_0/catalogs/basic/catalog.json"]}}}"#;
        let (status, text) = h.post("/apply-template", body);
        assert_eq!(status, 200, "{text}");
        let rendered = json::parse_json(&text).unwrap();
        let rendered = s(&rendered, &["prompt"]);
        assert!(rendered.starts_with("<|im_start|>system\nBe brief.\n\n# Interactive interfaces"));
        assert_eq!(rendered.matches("<|im_start|>system").count(), 1);
        let (_, text) = h.post("/gaudium/count_tokens", body);
        let with = at(&json::parse_json(&text).unwrap(), &["n_prompt_tokens"])
            .as_u64()
            .unwrap();
        let (_, text) = h.post(
            "/gaudium/count_tokens",
            r#"{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"}]}"#,
        );
        let without = at(&json::parse_json(&text).unwrap(), &["n_prompt_tokens"])
            .as_u64()
            .unwrap();
        assert!(with > without + 500, "{with} vs {without}");

        // a malformed declaration is refused; the Messages endpoint takes the field too
        let (status, _) = h.chat(",\"gaudium_a2ui\":\"yes\"");
        assert_eq!(status, 400);
        h.script("Hello.");
        let (status, text) = h.post(
            "/v1/messages",
            r#"{"max_tokens":16,"messages":[{"role":"user","content":"Hi"}],"gaudium_a2ui":true}"#,
        );
        assert_eq!(status, 200, "{text}");
        assert!(h
            .last_prompt()
            .contains("# Interactive interfaces (A2UI 1.0)"));

        let props = json::parse_json(&h.state.props_json(0, true)).unwrap();
        assert_eq!(at(&props, &["a2ui", "enabled"]).as_bool(), Some(true));
        assert_eq!(s(&props, &["a2ui", "request_field"]), "gaudium_a2ui");
        assert!(at(&props, &["a2ui"]).get("instructions").is_none());
    }

    #[test]
    fn served_engine_configuration_follows_the_server_options() {
        let mut opts = ModelRunOptions::default();
        opts.draft_model = Some(PathBuf::from("/models/Target-DSpine-b16"));
        opts.precision = Some(crate::engine::fp8_graph::WeightPrecision::Fp8);
        opts.max_ctx = Some(131_072);
        let mut own = ModelRunOptions::default();
        own.own_mtp = true;
        let cfg = ServerConfig {
            dfusion: None,
            host: "127.0.0.1".into(),
            port: 0,
            models: Vec::new(),
            kernels_dir: PathBuf::from("/kernels"),
            ui_dir: None,
            max_ctx: 262_144,
            cache_dir: Some(PathBuf::from("/cache")),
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
            per_model: vec![("a".into(), opts), ("moe".into(), own)],
            draft_k: Vec::new(),
            draft_tokens: None,
            draft_step: crate::engine::step_opts::StepOpts::default(),
            vision: true,
            vision_max_patches: DEFAULT_VISION_MAX_PATCHES,
            vision_max_tokens: DEFAULT_VISION_MAX_TOKENS,
            vision_host: false,
            vision_host_mb: 0,
            audio_max_tokens: 0,
            prefix_slots: 5,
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
        // a DSpine drafter: the adaptive pair of widths, the model's precision and cache
        let (q, drafter) = engine_config_of(&cfg, "a", Path::new("/models/Target"), 131_072);
        // the kept positions the server was started with
        assert_eq!(q.prefix_slots, 5);
        assert_eq!(
            drafter.as_deref(),
            Some(Path::new("/models/Target-DSpine-b16"))
        );
        assert_eq!(q.max_ctx, 131_072);
        assert_eq!(q.cache_dir.as_deref(), Some(Path::new("/cache")));
        assert_eq!(q.precision, crate::engine::fp8_graph::WeightPrecision::Fp8);
        let spec = q.spec.expect("a drafter is planned");
        assert_eq!(spec.draft_k, vec![7, 15]);
        // the model's own MTP head: no checkpoint, four drafts
        let (q, drafter) = engine_config_of(&cfg, "moe", Path::new("/models/Moe"), 262_144);
        assert!(drafter.is_none());
        assert_eq!(q.spec.expect("own MTP head").draft_k, vec![4]);
        // a model without options: no drafter, the server's kernels and cache
        let (q, drafter) = engine_config_of(&cfg, "plain", Path::new("/models/Plain"), 4096);
        assert!(drafter.is_none() && q.spec.is_none());
        assert_eq!(q.kernels_dir, PathBuf::from("/kernels"));
    }

    #[test]
    fn server_start_leaves_existing_cache_staging_alone() {
        let dir = std::env::temp_dir().join(format!("gaudium-server-cache-{}", std::process::id()));
        let stage = dir.join(".compile-locks/00.stage");
        std::fs::create_dir_all(&stage).unwrap();
        let mut cfg = harness().state.cfg.clone();
        cfg.models.push(ModelSpecEntry { id: "model".into(), dir: dir.clone() });
        cfg.cache_dir = Some(dir.clone());
        cfg.no_cache = false;
        // Stop startup at TLS validation, before binding a socket or loading a model.
        cfg.tls_cert = Some(dir.join("cert"));
        cfg.tls_key = None;
        let err = run_server_with(cfg, None).unwrap_err();
        assert!(err.contains("--tls-key"), "{err}");
        assert!(stage.is_dir());
        assert!(!dir.join(".compile-locks/00.lock").exists());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn direct_dfusion_routes_the_selected_alias_with_or_without_its_native_drafter() {
        use crate::engine::fp8_graph::WeightPrecision::{Bf16, Fp8};
        use crate::model_spec::ModelFamily::{MuseGlimmer, Qwen35Dense, Qwen4Moe};

        let mut cfg = harness().state.cfg.clone();
        let mut args = crate::dfusion::Arguments::default();
        args.set("--dfusion-file", "local.dfusion".into()).unwrap();
        args.set("--dfusion-model", "chosen".into()).unwrap();
        args.set("--dfusion-threshold", "code=90%,prose=25%".into())
            .unwrap();
        cfg.dfusion = args.finish().unwrap();
        cfg.models = ["chosen", "other"]
            .map(|id| ModelSpecEntry {
                id: id.into(),
                dir: PathBuf::from(id),
            })
            .to_vec();
        cfg.draft_k.clear();
        cfg.parallel = 1;
        for (family, precision, seed_k, native, widths) in [
            (Qwen35Dense, Bf16, 7, "dspine", vec![7, 15]),
            (Qwen35Dense, Fp8, 7, "dspine", vec![7, 15]),
            (Qwen4Moe, Bf16, 7, "dflash2", vec![7]),
            (MuseGlimmer, Bf16, 15, "dflash2", vec![15]),
        ] {
            let options = ModelRunOptions {
                direct_family: Some(family),
                precision: Some(precision),
                ..Default::default()
            };
            cfg.per_model = vec![
                ("chosen".into(), options.clone()),
                ("other".into(), options),
            ];
            assert_eq!(
                planned_drafter_of(&cfg, "chosen"),
                Some((None, "dfusion", vec![seed_k]))
            );
            assert!(planned_drafter_of(&cfg, "other").is_none());

            // The route determines the proposal source even if the basename
            // suggests a different architecture or has no naming convention.
            let draft = PathBuf::from(if native == "dspine" {
                "renamed-assistant"
            } else {
                "renamed"
            });
            for (_, opts) in &mut cfg.per_model {
                opts.draft_model = Some(draft.clone());
            }
            for id in ["chosen", "other"] {
                assert_eq!(fusion::selected(&cfg, id), id == "chosen");
                assert_eq!(
                    planned_drafter_of(&cfg, id),
                    Some((Some(draft.clone()), native, widths.clone()))
                );
            }

            // A Qwen3 checkpoint with the DFlash2 convolutions and selector is a DFlash2 drafter. The
            // DSpine checkpoints have a `dflash_config` as well.
            if family == Qwen35Dense {
                use crate::engine::qwen3::spec::{dflash2, dspine};
                let dir = std::env::temp_dir().join(format!("gaudium-planned-drafter-{}-{precision:?}", std::process::id()));
                std::fs::create_dir_all(&dir).unwrap();
                cfg.per_model[1].1.draft_model = Some(dir.clone());
                for (config, kind, widths) in [
                    (dflash2::tests::CFG_27B, "dflash2", vec![7]),
                    (dspine::tests::CFG_27B, "dspine", vec![7, 15]),
                    (dspine::tests::CFG_8B, "dspine", vec![7, 15]),
                ] {
                    assert!(config.contains("dflash_config"));
                    std::fs::write(dir.join("config.json"), config).unwrap();
                    assert_eq!(planned_drafter_of(&cfg, "other"), Some((Some(dir.clone()), kind, widths)));
                }
                cfg.per_model[1].1.draft_model = Some(draft.clone());
                std::fs::remove_dir_all(dir).unwrap();
            }

            // K=0 batch teachers must not advertise a single-lane speculative method.
            cfg.per_model[0].1.draft_model = None;
            cfg.per_model[0].1.parallel = Some(2);
            assert!(planned_drafter_of(&cfg, "chosen").is_none());
            assert_eq!(
                planned_drafter_of(&cfg, "other"),
                Some((Some(draft), native, widths))
            );
        }
    }

    #[test]
    fn a_drafter_format_needs_a_drafter_that_has_the_choice() {
        use ModelFamily::{Gemma4, MuseGlimmer, Qwen3, Qwen35Dense, Qwen35Moe, Qwen4Moe};
        let mut cfg = harness().state.cfg.clone();
        cfg.parallel = 1;
        cfg.models = vec![ModelSpecEntry { id: "m".into(), dir: PathBuf::from("/models/M") }];
        for (family, draft, lanes, ok) in [
            (Some(MuseGlimmer), Some("M-DFlash2"), 1, true),
            (Some(MuseGlimmer), None, 1, false),
            (Some(Qwen4Moe), Some("M-DFlash2"), 1, false),
            (Some(Gemma4), Some("M-assistant"), 1, true),
            (None, Some("M-assistant"), 1, false),
            (Some(Qwen3), Some("M-DFlash2"), 1, true),
            (Some(Qwen35Moe), Some("M-DFlash2"), 1, true),
            (Some(Qwen35Dense), Some("M-DSpine"), 1, true),
            (Some(Qwen3), Some("M-DSpine"), 2, true),
            (None, Some("M-DSpine"), 1, false),
            (None, Some("M-DFlash2"), 1, false),
            (None, None, 1, false),
        ] {
            let own = ModelRunOptions {
                direct_family: family,
                draft_model: draft.map(PathBuf::from),
                draft_fp8: Some(false),
                parallel: Some(lanes),
                ..Default::default()
            };
            cfg.per_model = vec![("m".into(), own)];
            let checked = check_draft_format(&cfg);
            assert_eq!(checked.is_ok(), ok, "{family:?} {draft:?}");
            cfg.per_model[0].1.draft_fp8 = None;
            assert!(check_draft_format(&cfg).is_ok());
        }

        // Before `direct::prepare` populates `ModelRunOptions::direct_family` (as on
        // `registry::BASE`), Direct aliases bound in `Selection` resolve the exact same drafter
        // kind, widths, `--draft-fp8` support, and `--draft-beside` admission as after `prepare`.
        let h6 = std::env::temp_dir().join(format!("gaudium-routes-h6-{}", std::process::id()));
        std::fs::write(&h6, b"h6").unwrap();
        let (mg_ids, g4_ids) = (["mg-pre".to_string()], ["g4-pre".to_string()]);
        let owners = [
            None,
            None,
            Some(direct::DirectAliases { ids: &mg_ids, h6: h6.clone(), profile: None }),
            Some(direct::DirectAliases { ids: &g4_ids, h6: h6.clone(), profile: None }),
            None,
            None,
        ];
        let sel = direct::Selection::from_owners(&owners, direct::DirectDefaults::default(), None, None);
        {
            let _scope = direct::scope_selection(&sel);
            cfg.models = vec![
                ModelSpecEntry { id: "mg-pre".into(), dir: PathBuf::from("/models/MG") },
                ModelSpecEntry { id: "g4-pre".into(), dir: PathBuf::from("/models/G4") },
            ];
            let mg_draft = PathBuf::from("/models/Muse-Glimmer-1.5-30B-assistant");
            let g4_draft = PathBuf::from("/models/Gemma-4-31B-assistant");
            cfg.per_model = vec![
                (
                    "mg-pre".into(),
                    ModelRunOptions {
                        direct_family: None,
                        draft_model: Some(mg_draft.clone()),
                        draft_fp8: Some(true),
                        parallel: Some(1),
                        ..Default::default()
                    },
                ),
                (
                    "g4-pre".into(),
                    ModelRunOptions {
                        direct_family: None,
                        draft_model: Some(g4_draft.clone()),
                        draft_fp8: Some(false),
                        draft_beside: Some(PathBuf::from("/models/Gemma-4-31B-dflash2")),
                        parallel: Some(1),
                        ..Default::default()
                    },
                ),
            ];
            assert_eq!(
                planned_drafter_of(&cfg, "mg-pre"),
                Some((Some(mg_draft), "dflash2", vec![15])),
            );
            assert_eq!(
                planned_drafter_of(&cfg, "g4-pre"),
                Some((Some(g4_draft), "mtp", vec![4])),
            );
            assert!(check_draft_format(&cfg).is_ok());
            assert!(check_second_drafter(&cfg).is_ok());
        }
        let _ = std::fs::remove_file(h6);
    }

    /// A second drafter beside the first is for Direct Gemma 4 on one lane, and refused elsewhere at the start.
    #[test]
    fn a_second_drafter_is_taken_only_where_a_load_hands_over() {
        use ModelFamily::*;
        let mut cfg = harness().state.cfg.clone();
        for (family, first, lanes, ok) in [
            (Some(Gemma4), Some("m-assistant"), 1, true),
            (Some(Gemma4), Some("m-assistant"), 2, false),
            (Some(Gemma4), None, 1, false),
            (Some(MuseGlimmer), Some("m-DFlash2"), 1, false),
            (None, Some("m-assistant"), 1, false),
        ] {
            let own = ModelRunOptions { direct_family: family, draft_model: first.map(PathBuf::from), draft_beside: Some("other".into()), parallel: Some(lanes), ..Default::default() };
            cfg.per_model = vec![("m".into(), own)];
            let checked = check_second_drafter(&cfg);
            assert_eq!(checked.is_ok(), ok, "{family:?} {first:?} {lanes}");
            assert!(checked.err().is_none_or(|why| why.contains("--draft-beside m")));
        }
    }

    #[test]
    fn server_draft_widths_require_a_served_dspine_model() {
        let mut cfg = harness().state.cfg.clone();
        let target = ModelSpecEntry {
            id: "target".into(),
            dir: PathBuf::from("/models/Target"),
        };
        cfg.models = vec![target.clone()];
        cfg.per_model = vec![(
            target.id.clone(),
            ModelRunOptions {
                own_mtp: true,
                ..Default::default()
            },
        )];
        assert!(check_draft_k_target(&cfg).is_ok());
        cfg.draft_k = vec![3];
        let message = check_draft_k_target(&cfg).unwrap_err();
        assert!(message.contains("--draft-k") && message.contains("DSpine"));
        assert_eq!(run_server(cfg.clone()).unwrap_err(), message);

        cfg.per_model[0].1 = ModelRunOptions::default();
        assert!(check_draft_k_target(&cfg).is_err());
        for name in ["Target-DFlash2", "Target-assistant"] {
            cfg.per_model[0].1.draft_model = Some(PathBuf::from(name));
            assert!(check_draft_k_target(&cfg).is_err(), "{name}");
        }

        // A DSpine option for a model outside the service cannot consume the flag.
        let other = ModelSpecEntry {
            id: "other".into(),
            dir: PathBuf::from("/models/Other"),
        };
        cfg.per_model.push((
            other.id.clone(),
            ModelRunOptions {
                draft_model: Some(PathBuf::from("/models/Other-DSpine-b16")),
                ..Default::default()
            },
        ));
        assert!(check_draft_k_target(&cfg).is_err());
        cfg.models.push(other.clone());
        assert!(check_draft_k_target(&cfg).is_ok());
        assert_eq!(planned_drafter_of(&cfg, &other.id).unwrap().2, [3]);
        assert_eq!(planned_drafter_of(&cfg, &target.id).unwrap().2, [4]);
    }

    /// The host-RAM tier as a client sees it: where a request's reused rows came from and what was
    /// copied for it, the store and the engine's measured rates in `/props`, and the two moments
    /// the server gives the engine for its saves (after a response, before a release).
    /// A connection that ends while a chat request still holds the card must leave that request's
    /// idle work pending: the request's own connection does it once the card is free.
    #[test]
    fn idle_work_stays_pending_until_a_connection_can_start_it() {
        use crate::engine::qwen3::host_tier::TierReport;
        let cache = Arc::new(crate::cache_ram::SharedCache::new(8 << 30, 256 << 20, false, false));
        let h = harness_with_cache(Some(Arc::clone(&cache)));
        h.tier.lock().unwrap().next.push_back(TierReport::default());
        h.script("First.");
        assert_eq!(h.chat("").0, 200);
        let idles = || h.tier.lock().unwrap().idle_waiting.len();
        let due = || h.state.slot.lock().unwrap().idle_due;
        assert_eq!((idles(), due()), (1, false));
        // A chat request is at its end: it has left idle work pending and still holds the card.
        h.state.slot.lock().unwrap().idle_due = true;
        let card = h.state.card_op.lock().unwrap();
        // Another connection (a token count: no card) comes and goes meanwhile. It cannot start
        // the work, and it must not mark it done.
        let (status, text) = h.post(
            "/gaudium/count_tokens",
            r#"{"messages":[{"role":"user","content":"Weather in Oslo?"}]}"#,
        );
        assert_eq!(status, 200, "{text}");
        assert_eq!((idles(), due()), (1, true));
        // The chat request lets go of the card and its connection ends: now the work is done, once.
        drop(card);
        h.state.idle_work();
        assert_eq!((idles(), due()), (2, false));
        // nothing is pending: a connection that ends starts nothing
        let (status, _) = h.post(
            "/gaudium/count_tokens",
            r#"{"messages":[{"role":"user","content":"Weather in Oslo?"}]}"#,
        );
        assert_eq!(status, 200);
        assert_eq!((idles(), due()), (2, false));
        // work that is pending while a request uses the engine waits for that request too
        {
            let mut s = h.state.slot.lock().unwrap();
            s.idle_due = true;
            s.active_requests = 1;
        }
        h.state.idle_work();
        assert_eq!((idles(), due()), (2, true));
        h.state.slot.lock().unwrap().active_requests = 0;
        h.state.idle_work();
        assert_eq!((idles(), due()), (3, false));
    }

    #[test]
    fn the_host_tier_is_reported_and_given_its_idle_time() {
        use crate::engine::qwen3::host_tier::{Tier, TierReport};
        let cache = Arc::new(crate::cache_ram::SharedCache::new(8 << 30, 256 << 20, false, false));
        let h = harness_with_cache(Some(Arc::clone(&cache)));
        let u = |v: &JsonValue, path: &[&str]| at(v, path).as_u64().unwrap();
        // a first request: everything prefilled
        h.tier.lock().unwrap().next.push_back(TierReport::default());
        h.script("First.");
        let (status, v) = h.chat("");
        assert_eq!(status, 200, "{}", v.dump());
        assert_eq!(at(&v, &["gaudium", "prefix", "tier"]).as_str(), Some("prefilled"));
        assert_eq!(at(&v, &["gaudium", "prefix", "host", "restore_bytes"]).as_u64(), Some(0));
        // the engine got its idle time after the response, with no request waiting
        assert_eq!(h.tier.lock().unwrap().idle_waiting, vec![0]);
        // a second request whose rows came back from host memory, after it paid for a save
        h.tier.lock().unwrap().next.push_back(TierReport {
            tier: Tier::Host,
            restore_ms: 26.9,
            restore_bytes: 407_502_848,
            restore_rows: 1024,
            save_ms: 3.5,
            save_bytes: 1 << 20,
        });
        h.script("Second.");
        let (_, v) = h.chat("");
        assert!(u(&v, &["timings", "cache_n"]) > 0);
        assert_eq!(at(&v, &["gaudium", "prefix", "tier"]).as_str(), Some("host"));
        let host = at(&v, &["gaudium", "prefix", "host"]);
        assert_eq!(u(host, &["restore_bytes"]), 407_502_848);
        assert_eq!(u(host, &["restore_tokens"]), 1024);
        assert_eq!(u(host, &["save_bytes"]), 1 << 20);
        assert!((at(host, &["restore_ms"]).as_f64().unwrap() - 26.9).abs() < 1e-6);
        assert_eq!(h.tier.lock().unwrap().idle_waiting.len(), 2);
        // /props: the store, and the resident engine's rates and entry sizes
        let props = json::parse_json(&h.state.props_json(0, true)).unwrap();
        let cr = at(&props, &["cache_ram"]);
        assert_eq!(u(cr, &["budget_bytes"]), 8 << 30);
        assert_eq!((u(cr, &["held_bytes"]), u(cr, &["entries"])), (0, 0));
        assert_eq!(u(cr, &["engine", "bytes_per_token"]), 65536);
        assert_eq!(u(cr, &["engine", "to_device_bytes_per_s"]), 14 << 30);
        assert_eq!(u(cr, &["engine", "prefill_tokens_per_s"]), 7000);
        assert_eq!(at(cr, &["engine", "last", "tier"]).as_str(), Some("host"));
        // a request with `cache_prompt: false` on the Messages endpoint reaches the engine as one
        h.script("Third.");
        let (status, text) = h.post(
            "/v1/messages",
            r#"{"model":"m","max_tokens":16,"cache_prompt":false,"messages":[{"role":"user","content":"Weather in Oslo?"}]}"#,
        );
        assert_eq!(status, 200, "{text}");
        let m = json::parse_json(&text).unwrap();
        assert_eq!(u(&m, &["usage", "cache_read_input_tokens"]), 0);
        // the release of the card: the engine is told first
        assert_eq!(h.tier.lock().unwrap().releases, 0);
        h.state.park(false, "test").unwrap();
        assert_eq!(h.tier.lock().unwrap().releases, 1);
        // without a store the server gives no idle work and reports no cache
        let plain = harness();
        plain.script("Plain.");
        let (_, v) = plain.chat("");
        assert_eq!(at(&v, &["gaudium", "prefix", "tier"]).as_str(), Some("prefilled"));
        assert!(v.get("gaudium").and_then(|g| g.get("prefix")).and_then(|p| p.get("host")).is_none());
        assert!(plain.tier.lock().unwrap().idle_waiting.is_empty());
        let props = json::parse_json(&plain.state.props_json(0, true)).unwrap();
        assert!(matches!(at(&props, &["cache_ram"]), JsonValue::Null));
        // rows reused by an engine that names no tier came from the device
        plain.script("Again.");
        let (_, v) = plain.chat("");
        assert_eq!(at(&v, &["gaudium", "prefix", "tier"]).as_str(), Some("device"));
    }

    /// Prefix reuse as a client sees it: the rows an engine took over from the request before are
    /// reported apart from the rows it prefilled, in the reply, in `/props` and in the Messages
    /// usage, and `cache_prompt: false` reaches the engine.
    #[test]
    fn props_and_observatory_share_only_the_resident_prefix_counters() {
        use crate::engine::nemochonk::runtime::scheduler::host::{Monitor, PersistenceStats};
        let h = harness();
        h.script("First.");
        assert_eq!(h.chat("").0, 200);
        let owner = Arc::new(Mutex::new(None));
        let stats = Arc::new(Mutex::new(PersistenceStats {
            hits_local: 1, hits_ram: 2, hits_disk: 3, restore_ms: 4.5,
            disk_bytes: 999, disk_entries: 7, rollbacks: 1, capture_total_rows: 32768,
            parent_read_bytes: 524376, parent_read_passes: 1,
            capture_delta_rows: 16384, capture_reused_base_rows: 16384,
            capture_d2h_ms: 1.25, capture_d2h_gbps: 2.75, restore_h2d_ms: 3.5, restore_h2d_gbps: 5.5,
            lookup_attempts: 8, lookup_hits: 6, lookup_accepted_tokens: 42,
            mixed_depth_draft_batches: 7, peak_wave_depth: 3, peak_decode_lanes: 16,
            prewarm_compiled_entries: 37, coalesced_waiters: 5, dropped_writes: 2, catalog_entries: 6,
            ..Default::default()
        }));
        Monitor::register(&owner, &stats);
        assert!(Monitor::for_load(Arc::new(Mutex::new(None))).is_none());
        h.state.slot.lock().unwrap().prefix_monitor = Monitor::for_load(owner.clone());
        for path in ["/props", "/gaudium/observatory", "/gaudium/observatory?view=report"] {
            let (code, body) = h.get(path);
            assert_eq!(code, 200, "{path} {body}");
            let response = json::parse_json(&body).unwrap();
            let p = at(&response, &["prefix_cache"]);
            for (key, n) in [("ram_bytes", 0), ("disk_bytes", 999), ("hits_local", 1),
                ("hits_ram", 2), ("hits_disk", 3), ("evictions", 0), ("prefix_tree_entries", 7), ("rollbacks", 1),
                ("parent_read_bytes", 524376), ("parent_read_passes", 1),
                ("capture_total_rows", 32768), ("capture_delta_rows", 16384), ("capture_reused_base_rows", 16384),
                ("lookup_attempts", 8), ("lookup_hits", 6), ("lookup_accepted_tokens", 42),
                ("mixed_depth_draft_batches", 7), ("peak_wave_depth", 3), ("peak_decode_lanes", 16),
                ("prewarm_compiled_entries", 37), ("coalesced_waiters", 5), ("dropped_writes", 2), ("catalog_entries", 6)] {
                assert_eq!(at(p, &[key]).as_u64(), Some(n), "{path} {key}");
            }
            for (key, value) in [("lookup_hit_rate", 0.75), ("restore_ms", 4.5), ("capture_d2h_ms", 1.25), ("capture_d2h_gbps", 2.75),
                ("restore_h2d_ms", 3.5), ("restore_h2d_gbps", 5.5)] {
                assert_eq!(at(p, &[key]).as_f64(), Some(value), "{path} {key}");
            }
        }
        drop(owner);
        assert!(!h.state.prefix_status(None).unwrap().contains("hits_disk"));
    }

    #[test]
    fn a_delayed_lane_reply_keeps_its_prefix_details_without_replacing_props() {
        use crate::engine::qwen3::prefix_cache::PrefixStats;

        let h = harness();
        h.script("Ready.");
        assert_eq!(h.chat("").0, 200);
        let card = h.state.card_op.lock().unwrap();
        let engine = h.state.slot.lock().unwrap().engine.take();
        assert!(engine.is_some());
        let send = |rows, requests| {
            let (tx, rx) = crate::engine::generation_events();
            let mut send = crate::server::prompt_prep::lane_output(h.state.clone(), 0, 0, tx);
            send(LaneOut::Done(Box::new(LaneDone {
                report: Ok(GenReport::default()),
                vision: None,
                prefix: Some(PrefixStats { requests, last_prompt_rows: rows, ..Default::default() }),
                host_tier: None,
            })));
            rx
        };
        let old = send(8, 1);
        let newer = send(84, 2);
        drop(newer);
        h.state.slot.lock().unwrap().engine = engine;
        drop(card);

        let last_prompt = || {
            let (code, props) = h.get("/props");
            assert_eq!(code, 200, "{props}");
            let body = json::parse_json(&props).unwrap();
            at(&body, &["prefix_cache", "last", "prompt_tokens"]).as_u64()
        };
        assert_eq!(last_prompt(), Some(84));
        let (_, LaneOut::Done(done)) = old.recv().unwrap() else { panic!("missing old reply") };
        assert_eq!(done.prefix.unwrap().last_prompt_rows, 8);
        assert_eq!(last_prompt(), Some(84));
    }

    #[test]
    fn prefix_reuse_is_reported_to_the_client() {
        check_prefix_reporting(harness());
    }

    pub(in crate::server::http_tests) fn check_prefix_reporting(h: Harness) {
        let u = |v: &JsonValue, path: &[&str]| at(v, path).as_u64().unwrap();
        // a first request has nothing to take over
        h.script("First.");
        let (status, v) = h.chat("");
        assert_eq!(status, 200, "{}", v.dump());
        let prompt = u(&v, &["usage", "prompt_tokens"]);
        assert_eq!(u(&v, &["timings", "cache_n"]), 0);
        assert_eq!(u(&v, &["timings", "prompt_n"]), prompt);
        assert_eq!(u(&v, &["usage", "prompt_tokens_details", "cached_tokens"]), 0);
        assert_eq!(at(&v, &["gaudium", "prefix", "hit"]).as_bool(), Some(false));
        // the same prompt again: all but its last rows are taken over
        h.script("Second.");
        let (_, v) = h.chat("");
        let cached = u(&v, &["timings", "cache_n"]);
        assert!(cached > 0 && cached < prompt, "{cached} of {prompt}");
        assert_eq!(cached + u(&v, &["timings", "prompt_n"]), prompt);
        assert_eq!(
            u(&v, &["usage", "prompt_tokens_details", "cached_tokens"]),
            cached
        );
        assert_eq!(u(&v, &["usage", "prompt_tokens"]), prompt);
        assert_eq!(at(&v, &["gaudium", "prefix", "hit"]).as_bool(), Some(true));
        assert_eq!(u(&v, &["gaudium", "prefix", "reused_tokens"]), cached);
        assert_eq!(u(&v, &["gaudium", "prefix", "common_tokens"]), prompt);
        // /props: what the engine keeps and what its requests took over
        let props = json::parse_json(&h.state.props_json(0, true)).unwrap();
        let pc = at(&props, &["prefix_cache"]);
        assert_eq!(u(pc, &["positions"]), 8);
        assert_eq!((u(pc, &["requests"]), u(pc, &["hits"])), (2, 1));
        assert_eq!(u(pc, &["reused_tokens"]), cached);
        assert_eq!(at(pc, &["last", "hit"]).as_bool(), Some(true));
        assert_eq!(u(pc, &["last", "reused_tokens"]), cached);
        assert_eq!(u(pc, &["last", "prompt_tokens"]), prompt);
        // a request that asks for a whole prefill gets one
        h.script("Third.");
        let (_, v) = h.chat(",\"cache_prompt\":false");
        assert_eq!(u(&v, &["timings", "cache_n"]), 0);
        assert_eq!(u(&v, &["timings", "prompt_n"]), prompt);
        assert_eq!(at(&v, &["gaudium", "prefix", "hit"]).as_bool(), Some(false));
        // the stream carries the split in its timings too
        h.script("Fourth.");
        let (_, text) = h.post(
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"Weather in Oslo?"}],"stream":true}"#,
        );
        let last = text
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .rfind(|l| l.contains("\"usage\""))
            .expect("a final chunk with usage");
        let fin = json::parse_json(last).unwrap();
        assert_eq!(u(&fin, &["timings", "cache_n"]), cached);
        assert_eq!(u(&fin, &["timings", "prompt_n"]), prompt - cached);
        // the Messages API: reused rows are cache reads, the rest is input
        h.script("Fifth.");
        let body = r#"{"model":"tags","max_tokens":64,"messages":[{"role":"user","content":"Weather in Oslo?"}]}"#;
        h.post("/v1/messages", body);
        h.script("Sixth.");
        let (status, text) = h.post("/v1/messages", body);
        assert_eq!(status, 200, "{text}");
        let m = json::parse_json(&text).unwrap();
        let read = u(&m, &["usage", "cache_read_input_tokens"]);
        assert!(read > 0);
        assert_eq!(
            read + u(&m, &["usage", "input_tokens"]),
            u(&m, &["timings", "cache_n"]) + u(&m, &["timings", "prompt_n"])
        );
    }


    #[test]
    fn props_offer_xray_only_with_the_flag() {
        // off by default: the Web UI shows no X-ray toggle and asks for no logprobs
        let h = harness();
        let props = json::parse_json(&h.state.props_json(0, true)).unwrap();
        assert_eq!(at(&props, &["xray"]).as_bool(), Some(false));

        let h = configured_harness(|cfg| cfg.xray = true);
        let props = json::parse_json(&h.state.props_json(0, true)).unwrap();
        assert_eq!(at(&props, &["xray"]).as_bool(), Some(true));
    }

    #[test]
    fn props_report_the_proxy_truthfully_and_the_route_says_when_it_is_off() {
        let h = harness();
        let props = json::parse_json(&h.state.props_json(0, true)).unwrap();
        assert_eq!(at(&props, &["cors_proxy_enabled"]).as_bool(), Some(false));
        let (status, _, body) = plain_exchange(
            &h.state,
            "GET /cors-proxy?url=http%3A%2F%2F192.0.2.1%2F HTTP/1.1\r\nHost: localhost",
            "",
        );
        assert_eq!(status, 403);
        assert!(body.contains("feature_disabled") && body.contains("mcp proxy: "), "{body}");

        let h = net_harness(loopback_proxy(false), None, None);
        let (status, _, body) = plain_exchange(&h.state, "GET /props HTTP/1.1\r\nHost: localhost", "");
        assert_eq!(status, 200);
        let props = json::parse_json(&body).unwrap();
        assert_eq!(at(&props, &["cors_proxy_enabled"]).as_bool(), Some(true));

        // GET, POST and DELETE reach the target through the route
        let (port, seen) = json_target("{\"ok\":true}");
        for method in ["GET", "POST", "DELETE"] {
            let (status, head, body) = plain_exchange(
                &h.state,
                &format!("{method} {} HTTP/1.1\r\nHost: localhost", proxy_path(port)),
                "",
            );
            assert_eq!((status, body.as_str()), (200, "{\"ok\":true}"), "{method}");
            assert!(head.contains("mcp-session-id: s-1"), "{head}");
            assert!(!head.contains("access-control-allow-origin"), "{head}");
        }
        let seen = seen.lock().unwrap();
        assert!(seen[0].starts_with("get /mcp http/1.1"), "{}", seen[0]);
        assert!(seen[1].starts_with("post /mcp http/1.1"));
        assert!(seen[2].starts_with("delete /mcp http/1.1"));
        drop(seen);

        let (status, _, body) =
            plain_exchange(&h.state, "GET /gaudium/proxy HTTP/1.1\r\nHost: localhost", "");
        assert_eq!(status, 200);
        let v = json::parse_json(&body).unwrap();
        assert_eq!(at(&v, &["counts", "proxied"]).as_f64(), Some(3.0));
        assert_eq!(s(&v, &["allow_private", "0"]), "127.0.0.1");
    }

    #[test]
    fn the_proxy_route_is_behind_the_api_key_and_never_forwards_it() {
        let h = net_harness(loopback_proxy(true), None, Some("server-key"));
        let (port, seen) = json_target("{\"ok\":true}");
        let path = proxy_path(port);

        let (status, _, body) =
            plain_exchange(&h.state, &format!("POST {path} HTTP/1.1\r\nHost: localhost"), "{}");
        assert_eq!(status, 401);
        assert!(body.contains("authentication_error"), "{body}");
        let (status, _, _) = plain_exchange(
            &h.state,
            &format!("POST {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer wrong"),
            "{}",
        );
        assert_eq!(status, 401);
        assert!(seen.lock().unwrap().is_empty());
        let (status, _, _) =
            plain_exchange(&h.state, "GET /gaudium/proxy HTTP/1.1\r\nHost: localhost", "");
        assert_eq!(status, 401);

        let (status, _, body) = plain_exchange(
            &h.state,
            &format!(
                "POST {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer server-key\r\n\
                 x-gaudium-proxy-header-authorization: Bearer mcp-token\r\n\
                 x-gaudium-proxy-header-content-type: application/json"
            ),
            "{}",
        );
        assert_eq!((status, body.as_str()), (200, "{\"ok\":true}"));
        let seen = seen.lock().unwrap();
        assert!(seen[0].contains("authorization: bearer mcp-token"), "{}", seen[0]);
        assert!(!seen[0].contains("server-key"), "{}", seen[0]);
    }

    /// Behind a front end that ends TLS and forwards plain HTTP (a tunnel, a reverse proxy, a
    /// forwarded router port), the server gets the front end's public name as `Host` and a page whose
    /// origin is https. With that name given (`--server-name`), every answer is the one a direct
    /// request gets; the MCP proxy alone needs the name, every other route answers without it.
    #[test]
    fn a_request_through_a_tls_front_end_gets_the_answers_of_a_direct_one() {
        let named = |names: &[&str]| {
            let opts = ProxyOptions {
                enabled: true,
                allow_private: vec!["127.0.0.1".into()],
                server_names: names.iter().map(|n| n.to_string()).collect(),
                ..ProxyOptions::default()
            };
            proxy::McpProxy::new(&opts, false).unwrap()
        };
        let h = net_harness(named(&["chat.example.com"]), None, None);
        let (port, seen) = json_target("{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{}}");
        let direct = "Host: 127.0.0.1:8090";
        let fronted = "Host: chat.example.com\r\nX-Forwarded-Proto: https\r\n\
                       X-Forwarded-For: 198.51.100.7\r\nX-Forwarded-Host: chat.example.com\r\n\
                       Origin: https://chat.example.com\r\nSec-Fetch-Site: same-origin";
        // a front end that rewrites Host to its upstream's name and adds no forwarding header
        let rewritten = "Host: 127.0.0.1:8090\r\nX-Forwarded-Proto: https\r\n\
                         Origin: https://chat.example.com\r\nSec-Fetch-Site: same-origin";
        // an older browser on the same route (no fetch-site statement): Origin against Host
        let bare = "Host: chat.example.com\r\nX-Forwarded-Proto: https\r\nOrigin: https://chat.example.com";

        let proxied = format!("POST {} HTTP/1.1", proxy_path(port));
        let chat = "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
        for (line, body) in [
            ("GET /health HTTP/1.1", ""),
            ("GET /props HTTP/1.1", ""),
            ("GET /v1/models HTTP/1.1", ""),
            ("GET /gaudium/a2ui HTTP/1.1", ""),
            (proxied.as_str(), "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}"),
            // a target that is not listed (an address: nothing is looked up)
            ("DELETE /cors-proxy?url=http%3A%2F%2F192.0.2.1%2F HTTP/1.1", ""),
            ("POST /tokenize HTTP/1.1", "{\"content\":\"Hello there\"}"),
        ] {
            let (d_status, _, d_body) = plain_exchange(&h.state, &format!("{line}\r\n{direct}"), body);
            for (name, headers) in [("fronted", fronted), ("rewritten", rewritten), ("bare", bare)] {
                let (status, head, got) = plain_exchange(&h.state, &format!("{line}\r\n{headers}"), body);
                assert_eq!((status, &got), (d_status, &d_body), "{line} ({name})");
                // no answer sends the browser anywhere by name
                assert!(!head.contains("location:"), "{line} ({name}): {head}");
                assert!(!head.contains("chat.example.com"), "{line} ({name}): {head}");
            }
        }
        // a chat request runs the same way (its answer carries an id and timings of its own)
        for headers in [direct, fronted] {
            h.script("</think>\n\nHello.");
            let (status, _, body) = plain_exchange(
                &h.state,
                &format!("POST /v1/chat/completions HTTP/1.1\r\n{headers}"),
                chat,
            );
            assert_eq!(status, 200, "{body}");
            let v = json::parse_json(&body).unwrap();
            assert_eq!(s(&v, &["choices", "0", "message", "content"]), "Hello.");
        }
        // the proxied request reached the target each time, and the target saw none of the front
        // end's headers
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 4);
        for head in seen.iter() {
            assert!(head.contains(&format!("host: 127.0.0.1:{port}")), "{head}");
            assert!(!head.contains("x-forwarded") && !head.contains("chat.example.com"), "{head}");
        }
        drop(seen);

        // without the name, the proxy refuses the fronted requests (the public name may be a page
        // of another site that points its own name at this server) and the other routes still answer
        let h = net_harness(named(&[]), None, None);
        let initialize = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}";
        for headers in [fronted, bare] {
            let (status, _, body) =
                plain_exchange(&h.state, &format!("{proxied}\r\n{headers}"), initialize);
            assert_eq!(status, 403, "{body}");
            assert!(body.contains("--server-name"), "{body}");
            let (status, _, _) =
                plain_exchange(&h.state, &format!("GET /health HTTP/1.1\r\n{headers}"), "");
            assert_eq!(status, 200);
        }
        // a front end that rewrites Host to an address passes, its page's statement decides
        let (status, _, _) =
            plain_exchange(&h.state, &format!("{proxied}\r\n{rewritten}"), initialize);
        assert_eq!(status, 200);
    }


    #[test]
    fn http_and_https_share_the_port() {
        let tc = crate::tls::test_util::test_cert(&["DNS:localhost", "DNS:gaudium.example.com", "IP:127.0.0.1"]);
        let server = crate::tls::TlsServer::new(&tc.cert, &tc.key).unwrap();
        let h = net_harness(loopback_proxy(false), Some(server), None);
        let client = crate::tls::TlsClient::new(Some(&tc.cert)).unwrap();
        let (port, _) = json_target("{\"ok\":true}");

        // every connection below goes to ONE listening port
        let addr = serve(&h.state, 16);
        let plain = |head: &str, body: &str| {
            let mut c = TcpStream::connect(addr).unwrap();
            write!(c, "{head}\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
            let mut raw = Vec::new();
            let _ = c.read_to_end(&mut raw);
            split_response(&raw)
        };

        // plain HTTP from this machine goes on working beside HTTPS (the default --tls-http)
        let (status, _, body) = plain("GET /health HTTP/1.1\r\nHost: localhost", "");
        assert_eq!((status, body.as_str()), (200, "{\"status\":\"ok\"}"));

        // HTTPS under each name the page may be opened by: this machine, a LAN name, an address
        for name in ["localhost", "gaudium.example.com", "127.0.0.1"] {
            let (status, _, body) = tls_exchange(
                &client,
                addr,
                name,
                &format!("GET /props HTTP/1.1\r\nHost: {name}"),
                "",
            );
            assert_eq!(status, 200, "{name}");
            let props = json::parse_json(&body).unwrap();
            assert_eq!(at(&props, &["cors_proxy_enabled"]).as_bool(), Some(true), "{name}");
        }

        // the proxy from an HTTPS page to a plain-http MCP server (what a browser cannot do itself)
        let (status, head, body) = tls_exchange(
            &client,
            addr,
            "localhost",
            &format!(
                "POST {} HTTP/1.1\r\nHost: localhost:8090\r\nOrigin: https://localhost:8090\r\n\
                 Sec-Fetch-Site: same-origin\r\nx-gaudium-proxy-header-content-type: application/json",
                proxy_path(port)
            ),
            "{}",
        );
        assert_eq!((status, body.as_str()), (200, "{\"ok\":true}"));
        assert!(head.contains("mcp-session-id: s-1"), "{head}");

        // a streamed chat completion over TLS (the stream writer holds a second handle on the
        // connection)
        h.script("</think>\n\nHello over TLS.");
        let (status, _, body) = tls_exchange(
            &client,
            addr,
            "localhost",
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json",
            "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}",
        );
        assert_eq!(status, 200, "{body}");
        let st = collect_chat_stream(&body);
        assert_eq!(st.content, "Hello over TLS.");
        assert!(st.done);

        // a client that does not know the certificate's issuer refuses the server
        let strict = crate::tls::TlsClient::new(None).unwrap();
        assert!(strict
            .connect(TcpStream::connect(addr).unwrap(), "localhost")
            .is_err());

        // another program's TLS client, when there is one
        let curl = gaudium_base::process::Command::new("curl")
            .args(["--silent", "--show-error", "--max-time", "10", "--cacert"])
            .arg(&tc.cert)
            .arg(format!("https://localhost:{}/health", addr.port()))
            .output();
        match curl {
            Ok(out) => assert_eq!(
                String::from_utf8_lossy(&out.stdout),
                "{\"status\":\"ok\"}",
                "curl: {}",
                String::from_utf8_lossy(&out.stderr)
            ),
            Err(e) => eprintln!("skipped the curl check: curl is not available ({e})"),
        }
    }

    #[test]
    fn a_certificate_from_make_cert_serves_the_web_ui_over_https() {
        use crate::tls_cert::{self, MakeCertOptions, CA_CERT, SERVER_CERT, SERVER_KEY};
        crate::tls::test_util::require_tls();
        let dir = std::env::temp_dir().join(format!("gaudium-make-cert-serve-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        tls_cert::make_cert(&MakeCertOptions {
            dir: dir.clone(),
            names: tls_cert::parse_names("gaudium.example.lan").unwrap(),
            days: tls_cert::DEFAULT_SERVER_DAYS,
            overwrite: false,
            ca_days: tls_cert::CA_DAYS,
        })
        .unwrap();
        let server = crate::tls::TlsServer::new(&dir.join(SERVER_CERT), &dir.join(SERVER_KEY)).unwrap();
        let h = net_harness(loopback_proxy(false), Some(server), None);
        let addr = serve(&h.state, 8);
        // a client that trusts only the authority, as a device that installed ca.crt
        let client = crate::tls::TlsClient::new(Some(&dir.join(CA_CERT))).unwrap();
        for name in ["localhost", "127.0.0.1", "gaudium.example.lan"] {
            let (status, _, body) = tls_exchange(
                &client,
                addr,
                name,
                &format!("GET /props HTTP/1.1\r\nHost: {name}"),
                "",
            );
            assert_eq!(status, 200, "{name}");
            let props = json::parse_json(&body).unwrap();
            assert_eq!(at(&props, &["cors_proxy_enabled"]).as_bool(), Some(true), "{name}");
        }
        // curl with only the authority as its trust store, when curl is here
        let curl = gaudium_base::process::Command::new("curl")
            .args(["--silent", "--show-error", "--max-time", "10", "--cacert"])
            .arg(dir.join(CA_CERT))
            .arg(format!("https://localhost:{}/health", addr.port()))
            .output();
        match curl {
            Ok(out) => assert_eq!(
                String::from_utf8_lossy(&out.stdout),
                "{\"status\":\"ok\"}",
                "curl: {}",
                String::from_utf8_lossy(&out.stderr)
            ),
            Err(e) => eprintln!("skipped the curl check: curl is not available ({e})"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_tls_client_gets_no_http_answer_from_a_server_without_a_certificate() {
        let tc = crate::tls::test_util::test_cert(&["DNS:localhost"]);
        let h = harness();
        let addr = serve(&h.state, 2);
        let client = crate::tls::TlsClient::new(Some(&tc.cert)).unwrap();
        // the handshake is not answered: the connection closes
        assert!(client
            .connect(TcpStream::connect(addr).unwrap(), "localhost")
            .is_err());
        // and the server goes on serving plain HTTP
        let mut c = TcpStream::connect(addr).unwrap();
        write!(c, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n").unwrap();
        let mut raw = Vec::new();
        let _ = c.read_to_end(&mut raw);
        assert_eq!(split_response(&raw).0, 200);
    }

    #[test]
    fn the_https_listener_starts_only_with_both_files_and_says_why_not() {
        let mut cfg = harness().state.cfg.clone();
        assert!(start_tls(&cfg).unwrap().is_none());
        cfg.tls_cert = Some(PathBuf::from("/nonexistent/cert.pem"));
        let e = start_tls(&cfg).err().unwrap();
        assert!(e.contains("--tls-cert and --tls-key go together"), "{e}");
        cfg.tls_key = Some(PathBuf::from("/nonexistent/key.pem"));
        if crate::tls::availability().is_err() {
            // no TLS library on this machine: the server starts, plain HTTP only
            assert!(start_tls(&cfg).unwrap().is_none());
            return;
        }
        let e = start_tls(&cfg).err().unwrap();
        assert!(e.contains("HTTPS listener") && e.contains("/nonexistent/cert.pem"), "{e}");
        let tc = crate::tls::test_util::test_cert(&["DNS:localhost"]);
        cfg.tls_cert = Some(tc.cert.clone());
        cfg.tls_key = Some(tc.key.clone());
        assert!(start_tls(&cfg).unwrap().is_some());
        // the error for a wrong key names the file, never what is in it
        cfg.tls_key = Some(tc.cert.clone());
        let e = start_tls(&cfg).err().unwrap();
        assert!(e.contains("private key file"), "{e}");
        assert!(!e.contains("BEGIN") && !e.contains("MII"), "{e}");
    }


    #[test]
    fn https_location_keeps_host_port_and_target_and_reflects_nothing_unchecked() {
        let ok = |h: &str, t: &str| https_location(h, t);
        assert_eq!(ok("gaudium.lan:8090", "/").as_deref(), Some("https://gaudium.lan:8090/"));
        assert_eq!(
            ok("Gaudium.LAN:8090", "/v1/models?x=1&y=%20").as_deref(),
            Some("https://gaudium.lan:8090/v1/models?x=1&y=%20")
        );
        // no port: the client came in on the default HTTP port, where HTTPS answers too
        assert_eq!(ok("192.0.2.7", "/a").as_deref(), Some("https://192.0.2.7:80/a"));
        assert_eq!(ok("[2001:DB8::1]:9000", "/").as_deref(), Some("https://[2001:db8::1]:9000/"));
        assert_eq!(ok("[::1]", "/").as_deref(), Some("https://[::1]:80/"));
        assert_eq!(ok("host.example.", "/").as_deref(), Some("https://host.example.:80/"));
        // a path that starts with two slashes stays a path of this host
        assert_eq!(ok("h:1", "//evil.example/").as_deref(), Some("https://h:1//evil.example/"));
        for bad_host in [
            "",
            " ",
            "a b",
            "evil.example/x",
            "user@host",
            "host:",
            "host:0",
            "host:65536",
            "host:80:80",
            "host:+80",
            "-host",
            "host-.example",
            "a..b",
            ".",
            "[::1",
            "[not-v6]:80",
            "[fe80::1%25eth0]",
            "[::1]80",
            "h\r\nSet-Cookie: x=1",
            "h\u{e9}",
        ] {
            assert_eq!(ok(bad_host, "/"), None, "{bad_host:?}");
        }
        let long_label = "a".repeat(64);
        assert_eq!(ok(&long_label, "/"), None);
        for bad_target in ["", "*", "http://h/x", "x", "/a b", "/a\r\nX: y", "/\u{7f}", "/\u{e9}"] {
            assert_eq!(ok("h:1", bad_target), None, "{bad_target:?}");
        }
    }


    #[test]
    fn plain_http_is_sent_to_https_and_https_answers_carry_hsts() {
        use crate::core::listener::PlainHttpMode::*;
        let tc = crate::tls::test_util::test_cert(&["DNS:localhost", "IP:127.0.0.1"]);
        let client = crate::tls::TlsClient::new(Some(&tc.cert)).unwrap();

        // strict: the test's client is on the loopback interface, and is redirected all the same
        let h = mode_harness(Some(crate::tls::TlsServer::new(&tc.cert, &tc.key).unwrap()), LsHttpStrict);
        let addr = serve(&h.state, 16);
        let (status, head, body) = plain_at(addr, "GET /v1/models?a=1 HTTP/1.1\r\nHost: localhost:8090", "");
        assert_eq!(status, 308, "{head}");
        assert!(head.contains("\r\nlocation: https://localhost:8090/v1/models?a=1\r\n"), "{head}");
        assert!(head.contains("connection: close") && head.contains("cache-control: no-store"), "{head}");
        // nothing was served: no model list, no header of the server's answers
        assert!(!body.contains("\"data\"") && !head.contains("access-control-allow-origin"), "{body}");
        // the redirect is not marked as HSTS (a browser ignores the header over plain HTTP)
        assert!(!head.contains("strict-transport-security"), "{head}");
        // a POST keeps its method and body through a 308; the chat never runs
        let (status, head, _) = plain_at(
            addr,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:8090\r\nContent-Type: application/json",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}",
        );
        assert_eq!(status, 308, "{head}");
        assert!(head.contains("location: https://127.0.0.1:8090/v1/chat/completions\r\n"), "{head}");
        assert!(h.prompts.lock().unwrap().is_empty());
        // a preflight, too, before it is answered
        let (status, _, _) = plain_at(addr, "OPTIONS /v1/models HTTP/1.1\r\nHost: localhost:8090", "");
        assert_eq!(status, 308);
        // HEAD: the head of the redirect only
        let (status, _, body) = plain_at(addr, "HEAD / HTTP/1.1\r\nHost: localhost:8090", "");
        assert_eq!((status, body.as_str()), (308, ""));
        // without a usable Host the client is refused, not sent anywhere
        for bad in [
            "GET / HTTP/1.1",
            "GET / HTTP/1.1\r\nHost: a b",
            "GET / HTTP/1.1\r\nHost: x/y",
            "GET / HTTP/1.1\r\nHost: localhost:8090\r\nHost: evil.example",
        ] {
            let (status, head, _) = plain_at(addr, bad, "");
            assert_eq!(status, 400, "{bad}: {head}");
            assert!(!head.contains("location:"), "{bad}: {head}");
        }
        // over TLS every answer carries Strict-Transport-Security, a stream included
        let (status, head, _) =
            tls_exchange(&client, addr, "localhost", "GET /health HTTP/1.1\r\nHost: localhost", "");
        assert_eq!(status, 200);
        assert!(head.contains("\r\nstrict-transport-security: max-age=86400\r\n"), "{head}");
        assert!(!head.contains("includesubdomains") && !head.contains("preload"), "{head}");
        h.script("</think>\n\nHi.");
        let (status, head, _) = tls_exchange(
            &client,
            addr,
            "localhost",
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json",
            "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}",
        );
        assert_eq!(status, 200);
        assert!(head.contains("strict-transport-security: max-age=86400"), "{head}");
        let (status, head, _) = tls_exchange(
            &client,
            addr,
            "localhost",
            "GET /cors-proxy?url=http%3A%2F%2F192.0.2.1%2F HTTP/1.1\r\nHost: localhost",
            "",
        );
        assert_ne!(status, 200);
        assert!(head.contains("strict-transport-security: max-age=86400"), "{head}");

        // the default: a loopback client is answered over plain HTTP, without the header
        let h = mode_harness(Some(crate::tls::TlsServer::new(&tc.cert, &tc.key).unwrap()), LsHttpRedirect);
        let addr = serve(&h.state, 2);
        let (status, head, body) = plain_at(addr, "GET /health HTTP/1.1\r\nHost: localhost", "");
        assert_eq!((status, body.as_str()), (200, "{\"status\":\"ok\"}"));
        assert!(!head.contains("strict-transport-security"), "{head}");

        // allow: answered as well
        let h = mode_harness(Some(crate::tls::TlsServer::new(&tc.cert, &tc.key).unwrap()), LsHttpAllow);
        let addr = serve(&h.state, 1);
        let (status, _, _) = plain_at(addr, "GET /health HTTP/1.1\r\nHost: localhost", "");
        assert_eq!(status, 200);
    }

    #[test]
    fn without_tls_plain_http_is_answered_in_every_mode() {
        use crate::core::listener::PlainHttpMode::*;
        for mode in [LsHttpRedirect, LsHttpAllow, LsHttpStrict] {
            let h = mode_harness(None, mode);
            let addr = serve(&h.state, 1);
            let (status, head, _) = plain_at(addr, "GET /health HTTP/1.1\r\nHost: localhost", "");
            assert_eq!(status, 200, "{mode:?}");
            assert!(!head.contains("location:") && !head.contains("strict-transport-security"));
        }
    }

    #[test]
    fn hsts_max_age_is_zero_and_explicit_nonzero_refused_on_port_80_with_tls() {
        use crate::server::{hsts_max_age_for, DEFAULT_HSTS_MAX_AGE};
        // a browser that has HSTS sends http://host/ and http://host:80/ to port 443
        assert_eq!(hsts_max_age_for(true, 80, None), Ok(0));
        assert_eq!(hsts_max_age_for(true, 80, Some(0)), Ok(0));
        let e = hsts_max_age_for(true, 80, Some(3600)).unwrap_err();
        assert!(e.contains("port 80") && e.contains("443"), "{e}");
        // any other port keeps it (http://host:8090/ upgrades to https://host:8090/)
        assert_eq!(hsts_max_age_for(true, 8090, None), Ok(DEFAULT_HSTS_MAX_AGE));
        assert_eq!(hsts_max_age_for(true, 443, Some(3600)), Ok(3600));
        // without TLS nothing is sent; the value is passed through unchanged
        assert_eq!(hsts_max_age_for(false, 80, Some(3600)), Ok(3600));
        assert_eq!(hsts_max_age_for(false, 80, None), Ok(DEFAULT_HSTS_MAX_AGE));
    }

    // ------------------------------------------------------------------------------------------------
    // Recent requests (`/gaudium/requests`), running streams (`/v1/streams/lookup`) and the model
    // list as events (`/models/sse`)
    // ------------------------------------------------------------------------------------------------


}
