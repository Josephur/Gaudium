//! Model-family protocol/planning (Inkling2, Qwen4, Gemma4), turn prefill, card queue, and header/sampler tests.

#[cfg(test)]
mod cases {
    use super::super::*;

    #[test]
    fn inkling2_server_mtp_config_reflects_updated_block_and_defers_default_width_to_loader() {
        struct CleanDir(PathBuf);
        impl Drop for CleanDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir = CleanDir(std::env::temp_dir().join(format!(
            "gaudium-ik-mtp-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        )));
        std::fs::create_dir_all(&dir.0).unwrap();
        let cfg_json = |block: u64| {
            format!(
                r#"{{
                  "architectures": ["Inkling2LoopForConditionalGeneration"],
                  "model_type": "inkling2_loop",
                  "text_config": {{
                    "model_type": "inkling2_loop_text",
                    "hidden_size": 2304,
                    "num_hidden_layers": 24,
                    "vocab_size": 201024,
                    "num_attention_heads": 24,
                    "num_key_value_heads": 8,
                    "head_dim": 128,
                    "d_rel": 16,
                    "rel_extent": 1024,
                    "log_scaling_n_floor": 8192,
                    "log_scaling_alpha": 0.1,
                    "rms_norm_eps": 1e-06,
                    "qk_l2_clip_threshold": 22.6,
                    "rel_l2_clip_threshold": 8.0,
                    "local_layer_ids": [0, 1],
                    "sconv_kernel_size": 4,
                    "unpadded_vocab_size": 200058,
                    "final_logit_softcapping": 30.0,
                    "sliding_window_size": 1024,
                    "n_layers_per_attn_res_block": 6,
                    "n_routed_experts": 128,
                    "num_experts_per_tok": 8,
                    "intermediate_size": 1152,
                    "mlp_gate_softcap": 4.0,
                    "mlp_up_softcap": 25.0,
                    "route_scale": 8.0,
                    "loop_config": {{"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64}}
                  }},
                  "mtp_config": {{
                    "hidden_size": 2304,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 24,
                    "num_key_value_heads": 8,
                    "head_dim": 128,
                    "intermediate_size": 1152,
                    "local_layer_ids": [0],
                    "sliding_window_size": 1024,
                    "block_size": {block},
                    "markov_rank": 128,
                    "markov_head_type": "rnn_hidden",
                    "rope_theta": 10000.0,
                    "target_layer_ids": [0, 1, 2, 3]
                  }}
                }}"#
            )
        };
        let cfg_path = dir.0.join("config.json");
        std::fs::write(&cfg_path, cfg_json(8)).unwrap();
        assert_eq!(
            own_mtp_width(Some(&dir.0), crate::verified::IkMoeForm::IkMoeDense),
            7
        );
        std::fs::write(&cfg_path, cfg_json(16)).unwrap();
        assert_eq!(
            own_mtp_width(Some(&dir.0), crate::verified::IkMoeForm::IkMoeDense),
            15
        );

        let mut own = ModelRunOptions::default();
        own.own_mtp = true;
        own.moe_form = Some(crate::verified::IkMoeForm::IkMoeDense);
        let cfg = ServerConfig {
            dfusion: None,
            host: "127.0.0.1".into(),
            port: 0,
            models: Vec::new(),
            kernels_dir: PathBuf::from("/kernels"),
            ui_dir: None,
            max_ctx: 8192,
            cache_dir: None,
            no_cache: false,
            recipe_preparation: RecipePreparation::OnDemand,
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
            per_model: vec![("ik".into(), own)],
            draft_k: Vec::new(),
            draft_step: crate::engine::step_opts::StepOpts::default(),
            vision: false,
            vision_max_patches: DEFAULT_VISION_MAX_PATCHES,
            vision_max_tokens: DEFAULT_VISION_MAX_TOKENS,
            vision_host: false,
            vision_host_mb: 0,
            audio_max_tokens: 0,
            prefix_slots: 0,
            prefix_cache_asked: false,
            mcp_proxy: ProxyOptions::default(),
            tls_cert: None,
            tls_key: None,
            tls_http: crate::core::listener::PlainHttpMode::LsHttpRedirect,
            hsts_max_age: crate::server::DEFAULT_HSTS_MAX_AGE,
            http_head: Default::default(),
            ple_tier: None,
            cache_ram_bytes: Some(0),
            parallel: 1,
            cache_trim: None,
            profile: Vec::new(),
            pdf: crate::pdf::Limits::default(),
            max_choices: crate::server::choices::DEFAULT_MAX_CHOICES,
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
        let (q, drafter) = engine_config_of(&cfg, "ik", &dir.0, 8192);
        assert!(drafter.is_none());
        let spec = q.spec.expect("own MTP configured");
        assert!(
            spec.draft_k.is_empty(),
            "server should leave Inkling 2 default draft_k empty so loader owns width: {:?}",
            spec.draft_k
        );

        let mut cfg_with_dspine_k = cfg;
        cfg_with_dspine_k.draft_k = vec![7, 15];
        let (q_k, _) = engine_config_of(&cfg_with_dspine_k, "ik", &dir.0, 8192);
        assert!(
            q_k.spec.expect("own MTP configured").draft_k.is_empty(),
            "global DSpine --draft-k should not fix Inkling 2's own MTP default"
        );
    }

    #[test]
    fn qwen4_moe_server_planning_defaults_routed_and_skips_chain_lookup() {
        struct Guard(PathBuf);
        impl Drop for Guard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let root = std::env::temp_dir().join(format!(
            "gaudium-qwen4-server-plan-{}",
            std::process::id()
        ));
        let dir = root.join("qwen4-model");
        let draft_dir = root.join("qwen4-dflash2");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::create_dir_all(&draft_dir).unwrap();
        let _guard = Guard(root);
        let cfg_json = r#"{
          "architectures": ["Qwen4MoeForConditionalGeneration"],
          "model_type": "qwen4_moe",
          "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 2048, "num_hidden_layers": 40,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
            "vocab_size": 248320, "rms_norm_eps": 1e-6, "eos_token_id": 248044,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4, "output_gate_type": "sigmoid",
            "hc_count": 4, "hc_lowrank": 256,
            "ple_layer_ids": [2], "ple_embed_dim": 2048, "ple_conv_kernel_size": 4,
            "ngram_size": 3, "heads_per_ngram": 8, "ngram_vocab_size_base": 10000000,
            "make_ngram_vocab_size_divisible_by": 512, "split_ngram_parts": 128,
            "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128,
            "indexer_budget": 2048, "indexer_compress_ratio": 4,
            "num_experts": 256, "num_experts_per_tok": 8,
            "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
            "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25}
          }
        }"#;
        std::fs::write(dir.join("config.json"), cfg_json).unwrap();
        let spec = crate::model_spec::ModelSpec::from_config_json(cfg_json).unwrap();

        // Qwen4-MoE defaults to routed MoE under auto, honors explicit dense/routed.
        assert!(planned_moe_routed(&spec, crate::verified::IkMoeForm::IkMoeAuto));
        assert!(!planned_moe_routed(&spec, crate::verified::IkMoeForm::IkMoeDense));
        assert!(planned_moe_routed(&spec, crate::verified::IkMoeForm::IkMoeRouted));

        // engine_config_of must not apply Qwen3 chain lookup options to Qwen4-MoE + DFlash2.
        let mut own = ModelRunOptions::default();
        own.draft_model = Some(draft_dir.clone());
        let mut draft_step = crate::engine::step_opts::StepOpts::default();
        draft_step.draft_lookup = Some(4);
        let cfg = ServerConfig {
            dfusion: None,
            host: "127.0.0.1".into(),
            port: 0,
            models: Vec::new(),
            kernels_dir: PathBuf::from("/kernels"),
            ui_dir: None,
            max_ctx: 8192,
            cache_dir: None,
            no_cache: false,
            recipe_preparation: RecipePreparation::OnDemand,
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
            per_model: vec![("q4".into(), own)],
            draft_k: Vec::new(),
            draft_step,
            vision: false,
            vision_max_patches: DEFAULT_VISION_MAX_PATCHES,
            vision_max_tokens: DEFAULT_VISION_MAX_TOKENS,
            vision_host: false,
            vision_host_mb: 0,
            audio_max_tokens: 0,
            prefix_slots: 0,
            prefix_cache_asked: false,
            mcp_proxy: ProxyOptions::default(),
            tls_cert: None,
            tls_key: None,
            tls_http: crate::core::listener::PlainHttpMode::LsHttpRedirect,
            hsts_max_age: crate::server::DEFAULT_HSTS_MAX_AGE,
            http_head: Default::default(),
            ple_tier: None,
            cache_ram_bytes: Some(0),
            parallel: 1,
            cache_trim: None,
            profile: Vec::new(),
            pdf: crate::pdf::Limits::default(),
            max_choices: crate::server::choices::DEFAULT_MAX_CHOICES,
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
        let (q, drafter) = engine_config_of(&cfg, "q4", &dir, 8192);
        assert_eq!(drafter.as_deref(), Some(draft_dir.as_path()));
        assert!(q.step.draft_lookup.is_none());
        let qspec = q.spec.expect("dflash2 configured");
        assert!(qspec.draft_k.is_empty());

        // a model's own lookup rows win over the server's, 0 included; the others keep the server's
        let mut own = cfg.clone();
        own.per_model[0].1.draft_lookup = Some(0);
        assert_eq!(crate::server::draft_step_of(&own, "q4").draft_lookup, Some(0));
        assert_eq!(crate::server::draft_step_of(&own, "other").draft_lookup, Some(4));
        own.per_model[0].1.draft_lookup = Some(8);
        assert_eq!(crate::server::draft_step_of(&own, "q4").draft_lookup, Some(8));
        assert_eq!(crate::server::draft_step_of(&cfg, "q4").draft_lookup, Some(4));

        // A mixed server validates all models, including those loaded only on demand.
        let mut mixed = cfg.clone();
        let embed = dir.join("embed");
        std::fs::create_dir_all(&embed).unwrap();
        std::fs::write(
            embed.join("config.json"),
            r#"{"architectures":["Qwen3Model"],"model_type":"qwen3","hidden_size":1024,
                "intermediate_size":3072,"vocab_size":151936,"num_hidden_layers":28,
                "num_attention_heads":16,"num_key_value_heads":8,"head_dim":128}"#,
        ).unwrap();
        mixed.models.push(crate::server::ModelSpecEntry { id: "embed".into(), dir: embed.clone() });
        assert!(crate::server::bucket_targets(&mixed).is_err());
        assert!(!engine_config_of(&mixed, "embed", &embed, 8192).0.mixed_bucket_server);
        mixed.models.push(crate::server::ModelSpecEntry { id: "also-embed".into(), dir: embed.clone() });
        assert!(crate::server::bucket_targets(&mixed).is_err());
        mixed.models.push(crate::server::ModelSpecEntry { id: "q4".into(), dir: dir.clone() });
        assert_eq!(crate::server::bucket_targets(&mixed).unwrap(), ["q4"]);
        assert!(engine_config_of(&mixed, "embed", &embed, 8192).0.mixed_bucket_server);
        // Qwen3.6-35B-A3B has the layers and experts of the V2 target: a Direct worker may serve it
        // beside the target, the graph path may not.
        let q36 = dir.join("q36");
        std::fs::create_dir_all(&q36).unwrap();
        std::fs::write(
            q36.join("config.json"),
            r#"{"text_config": {"hidden_size": 2048, "vocab_size": 248320,
                "num_hidden_layers": 40, "num_attention_heads": 16, "num_key_value_heads": 2,
                "head_dim": 256, "linear_num_key_heads": 16, "linear_num_value_heads": 32,
                "linear_conv_kernel_dim": 4, "num_experts": 256, "num_experts_per_tok": 8,
                "moe_intermediate_size": 512}}"#,
        ).unwrap();
        let q36_spec = crate::engine::model_spec(&q36).unwrap();
        assert_eq!(
            (q36_spec.family, q36_spec.n_layers, q36_spec.n_experts),
            (crate::model_spec::ModelFamily::Qwen35Moe, 40, 256)
        );
        mixed.models.push(crate::server::ModelSpecEntry { id: "q36".into(), dir: q36 });
        let refused = "model 'q36': incompatible with --mme-buckets-v2";
        assert_eq!(crate::server::bucket_targets(&mixed).unwrap_err(), refused);
        mixed.per_model.push(("q36".into(), Default::default()));
        assert_eq!(crate::server::bucket_targets(&mixed).unwrap_err(), refused);
        mixed.per_model.last_mut().unwrap().1.direct_family = Some(crate::model_spec::ModelFamily::Qwen35Dense);
        assert_eq!(crate::server::bucket_targets(&mixed).unwrap(), ["q4"]);

        // With vision_config and vision enabled, Qwen4-MoE plans its vision tower both plain and with DFlash2.
        let vis_cfg_json = r#"{
          "architectures": ["Qwen4MoeForConditionalGeneration"],
          "model_type": "qwen4_moe",
          "image_token_id": 248056,
          "video_token_id": 248057,
          "vision_start_token_id": 248053,
          "vision_end_token_id": 248054,
          "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 2048, "num_hidden_layers": 40,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
            "vocab_size": 248320, "rms_norm_eps": 1e-6, "eos_token_id": 248044,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4, "output_gate_type": "sigmoid",
            "hc_count": 4, "hc_lowrank": 256,
            "ple_layer_ids": [2], "ple_embed_dim": 2048, "ple_conv_kernel_size": 4,
            "ngram_size": 3, "heads_per_ngram": 8, "ngram_vocab_size_base": 10000000,
            "make_ngram_vocab_size_divisible_by": 512, "split_ngram_parts": 128,
            "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128,
            "indexer_budget": 2048, "indexer_compress_ratio": 4,
            "num_experts": 256, "num_experts_per_tok": 8,
            "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
            "rope_parameters": {
              "rope_theta": 10000000,
              "partial_rotary_factor": 0.25,
              "mrope_interleaved": true,
              "mrope_section": [11, 11, 10]
            }
          },
          "vision_config": {
            "deepstack_visual_indexes": [],
            "depth": 27, "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 1152, "in_channels": 3, "intermediate_size": 4304,
            "num_heads": 16, "num_position_embeddings": 2304,
            "out_hidden_size": 2048, "patch_size": 16,
            "spatial_merge_size": 2, "temporal_patch_size": 2
          }
        }"#;
        std::fs::write(dir.join("config.json"), vis_cfg_json).unwrap();
        let mut vis_cfg = cfg;
        vis_cfg.vision = true;
        let card = crate::verified::VisDevice::VisCard;
        assert_eq!(
            vision_plan_of(&vis_cfg, "q4", &dir, 253_952),
            Some((4096, 16_384, card))
        );
        assert_eq!(
            vision_plan_of(&vis_cfg, "plain", &dir, 253_952),
            Some((4096, 16_384, card))
        );
        let (qv, _) = engine_config_of(&vis_cfg, "q4", &dir, 253_952);
        assert_eq!((qv.vision_max_patches, qv.vision_max_tokens), (4096, 16_384));
        let mut tier_cfg = vis_cfg.clone();
        tier_cfg.ple_tier = Some("nvme".parse().unwrap());
        tier_cfg.per_model[0].1.ple_tier = Some("ram:8g,nvme".parse().unwrap());
        let (global, _) = engine_config_of(&tier_cfg, "plain", &dir, 8192);
        let (overridden, _) = engine_config_of(&tier_cfg, "q4", &dir, 8192);
        assert_eq!(global.ple_tier, tier_cfg.ple_tier);
        assert_eq!(overridden.ple_tier, tier_cfg.per_model[0].1.ple_tier);

        // `--parallel 4` gives Qwen4-MoE 4 lanes across K=0, DFlash2, and MTP without `--moe-lanes`.
        let mut df_cfg = vis_cfg.clone();
        df_cfg.parallel = 4;
        let df_json = r#"{
          "architectures": ["DFlash2DraftModel"], "is_causal": true,
          "hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 5,
          "intermediate_size": 6144, "num_attention_heads": 16, "num_key_value_heads": 2,
          "head_dim": 128, "rms_norm_eps": 1e-06, "sliding_window": 2048,
          "dflash_config": {
            "block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": 248070,
            "selector_rank": 256, "selector_top_k": 16, "target_layer_ids": [5, 19, 33, 39]
          }
        }"#;
        std::fs::write(draft_dir.join("config.json"), df_json).unwrap();
        let mut own_q4 = ModelRunOptions::default();
        own_q4.draft_model = Some(draft_dir.clone());
        df_cfg.per_model = vec![("q4".into(), own_q4.clone())];
        assert_eq!(served_lanes(&df_cfg, "q4", &spec), (4, None));
        let (qd, _) = engine_config_of(&df_cfg, "q4", &dir, 8192);
        assert_eq!(qd.lanes, 4);

        // K=0 and native MTP also serve 4 lanes without `--moe-lanes`.
        let mut k0_cfg = df_cfg.clone();
        k0_cfg.per_model = vec![("q4".into(), ModelRunOptions::default())];
        assert_eq!(served_lanes(&k0_cfg, "q4", &spec), (4, None));

        let mut mtp_own = ModelRunOptions::default();
        mtp_own.own_mtp = true;
        let mut mtp_cfg = df_cfg.clone();
        mtp_cfg.per_model = vec![("q4".into(), mtp_own)];
        assert_eq!(served_lanes(&mtp_cfg, "q4", &spec), (4, None));

        // `--moe-cache-mb > 0` refuses parallel lanes cleanly.
        let mut cached_own = ModelRunOptions::default();
        cached_own.moe_cache_mb = 1024;
        df_cfg.per_model = vec![("q4".into(), cached_own)];
        let (n_cached, why_cached) = served_lanes(&df_cfg, "q4", &spec);
        assert_eq!(n_cached, 1);
        let why_cached = why_cached.unwrap();
        assert!(why_cached.contains("--moe-cache-mb"), "{why_cached}");

        // An unsupported drafter (such as DSpine on Qwen4-MoE) refuses parallel lanes cleanly.
        let mut dspine_own = ModelRunOptions::default();
        dspine_own.draft_model = Some(PathBuf::from("/tmp/plain-drafter"));
        df_cfg.per_model = vec![("q4".into(), dspine_own)];
        let (n_dspine, why_dspine) = served_lanes(&df_cfg, "q4", &spec);
        assert_eq!(n_dspine, 1);
        assert!(why_dspine.unwrap().contains("drafter"));

        // `--moe-lanes q4=off` disables Qwen4-MoE parallel lanes and reports the opt-out reason.
        let mut off_own = own_q4;
        off_own.moe_lanes = false;
        df_cfg.per_model = vec![("q4".into(), off_own)];
        let (n_off, why_off) = served_lanes(&df_cfg, "q4", &spec);
        assert_eq!(n_off, 1);
        assert!(why_off.unwrap().contains("--moe-lanes"));
    }

    #[test]
    fn a_page_of_another_site_cannot_make_a_request_fetch_a_document() {
        // a document url is fetched under the same site rule as /cors-proxy (`px_gate` with the
        // site check of the request's own headers): a page of another site gets a 400, and the
        // target is never contacted
        let h = net_harness(loopback_proxy(false), None, None);
        let (port, seen) = json_target("{\"not\":\"a pdf\"}");
        let body = format!(
            "{{\"model\":\"any\",\"max_tokens\":8,\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"document\",\"source\":{{\"type\":\"url\",\"url\":\"http://127.0.0.1:{port}/doc.pdf\"}}}},{{\"type\":\"text\",\"text\":\"Sum up\"}}]}}]}}"
        );
        let (status, _, text) = plain_exchange(
            &h.state,
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nOrigin: http://elsewhere.example\r\nSec-Fetch-Site: cross-site",
            &body,
        );
        assert_eq!(status, 400, "{text}");
        assert!(text.contains("another site"), "{text}");
        assert!(seen.lock().unwrap().is_empty());
        // the same request from the server's own page reaches the target, whose JSON answer
        // (`application/json`, a text type) is read as the document's text
        h.script("Ok.");
        let (status, _, text) = plain_exchange(
            &h.state,
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nOrigin: http://localhost\r\nSec-Fetch-Site: same-origin",
            &body,
        );
        assert_eq!(status, 200, "{text}");
        assert!(h.last_prompt().contains("{\"not\":\"a pdf\"}"), "{}", h.last_prompt());
        assert_eq!(seen.lock().unwrap().len(), 1);
    }

    #[test]
    fn the_launch_waterfall_is_served() {
        use crate::synapse::waterfall::{add_for_test, Frame, MARKS};
        let h = harness();
        let mut marks_ns = [0u64; MARKS];
        marks_ns[0] = 950_000;
        add_for_test(Frame {
            seq: 0,
            src_seq: 9,
            set: 2,
            t_start_ns: 1000,
            t_last_ns: 17_848_000,
            t_reset_ns: 17_850_000,
            t_done_ns: 18_158_000,
            mme: 1183,
            tpc: 1536,
            edma: 258,
            samples: 5000,
            race: true,
            marks_ns,
            nic: true,
        });
        let (status, _, text) = plain_exchange(&h.state, "GET /gaudium/waterfall HTTP/1.1\r\nHost: localhost", "");
        assert_eq!(status, 200, "{text}");
        let v = json::parse_json(&text).unwrap();
        assert_eq!(at(&v, &["source"]).as_str(), Some("nic"));
        assert_eq!(at(&v, &["active"]).as_bool(), Some(true));
        let frames = at(&v, &["frames"]).as_array().unwrap();
        let f = frames.iter().find(|f| at(f, &["src_seq"]).as_u64() == Some(9)).unwrap();
        assert_eq!(at(f, &["mme"]).as_u64(), Some(1183));
        assert_eq!(at(f, &["race"]).as_bool(), Some(true));
        assert_eq!(at(f, &["marks_ns"]).as_array().unwrap().len(), MARKS);
        // a reader past the newest frame gets none
        let w = at(&v, &["write_seq"]).as_u64().unwrap();
        let (_, _, text) = plain_exchange(&h.state, &format!("GET /gaudium/waterfall?since={w} HTTP/1.1\r\nHost: localhost"), "");
        assert!(json::parse_json(&text).unwrap().get("frames").and_then(|f| f.as_array()).unwrap().is_empty());
        // the hello names the route
        let (_, _, text) = plain_exchange(&h.state, "GET /gaudium/live HTTP/1.1\r\nHost: localhost", "");
        assert_eq!(at(&json::parse_json(&text).unwrap(), &["hello", "api", "waterfall"]).as_str(), Some("/gaudium/waterfall"));
    }

    #[test]
    fn xray_hello_reports_logprobs_and_fork_continuation_streams_logprobs() {
        let h = harness();
        let (status_live, _, live_text) =
            plain_exchange(&h.state, "GET /gaudium/live HTTP/1.1\r\nHost: localhost", "");
        assert_eq!(status_live, 200, "{live_text}");
        let live_v = json::parse_json(&live_text).unwrap();
        assert_eq!(at(&live_v, &["hello", "logprobs"]).as_bool(), Some(true));

        h.script(" capital.");
        let body = r#"{"messages":[{"role":"user","content":"Where?"},{"role":"assistant","content":"Paris is the"}],"continue_final_message":true,"add_generation_prompt":false,"stream":true,"max_tokens":16,"logprobs":true,"top_logprobs":3}"#;
        let (status, text) = h.post("/v1/chat/completions", body);
        assert_eq!(status, 200, "{text}");
        let chunks: Vec<JsonValue> = text
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter(|l| *l != "[DONE]")
            .map(|l| json::parse_json(l).unwrap())
            .collect();
        let choices: Vec<&JsonValue> = chunks.iter().map(|c| at(c, &["choices", "0"])).collect();
        let entries = logprob_entries(&choices);
        assert!(!entries.is_empty(), "expected streamed logprobs entries: {text}");
        assert_eq!(at(&entries[0], &["top_logprobs"]).as_array().unwrap().len(), 3);
    }


    /// `--turn-prefill`: after a reply the engine prefills the next turn's opening (the conversation
    /// with the reply, up to where the next message starts), and the next request resumes from it.
    #[test]
    fn turn_prefill_runs_the_next_turns_opening() {
        let h = model_harness_with("tags", chat::TEST_TEMPLATE, None, None, |c| c.turn_prefill = true);
        h.replies.lock().unwrap().extend([
            "Some thought.\n</think>\n\nHello there, this is the first reply.".to_string(),
            // the turn prefill's one generated token (dropped)
            "x".to_string(),
            "Again.".to_string(),
        ]);
        let first = r#"{"model":"tags","messages":[{"role":"user","content":"Hi"}],"temperature":0}"#;
        let (status, body) = h.post("/v1/chat/completions", first);
        assert_eq!(status, 200, "{body}");
        let prompts = h.prompts.lock().unwrap().clone();
        assert_eq!(prompts.len(), 2, "the request and the turn prefill ran: {prompts:?}");
        let opening = prompts[1].clone();
        assert!(opening.starts_with(&prompts[0][..prompts[0].find("Hi").unwrap()]), "{opening:?}");
        assert!(opening.contains("Hello there, this is the first reply."), "{opening:?}");
        assert!(!h.state.turn.pending(), "the job was taken");
        // the next request's prompt starts with the opening, and it resumes from the opening's rows
        let second = r#"{"model":"tags","messages":[{"role":"user","content":"Hi"},
            {"role":"assistant","content":"Hello there, this is the first reply."},
            {"role":"user","content":"More"}],"temperature":0}"#;
        let (status, body) = h.post("/v1/chat/completions", second);
        assert_eq!(status, 200, "{body}");
        let prompts = h.prompts.lock().unwrap().clone();
        assert!(prompts[2].starts_with(opening.as_str()), "{:?} vs {opening:?}", prompts[2]);
        let v = json::parse_json(&body).unwrap();
        let reused = at(&v, &["timings", "cache_n"]).as_u64().unwrap();
        let tok = &h.state.models[0].tokenizer;
        let n_first = tok.encode(&prompts[0], true).len() as u64;
        assert!(reused > n_first, "reused {reused}: no more than the first prompt's {n_first}");
    }

    /// The next turn of a chat with an image and a clip in an earlier message: they go to the engine with the
    /// opening as they go with the request behind it, and to no request after it.
    #[test]
    fn a_turn_behind_an_image_and_a_clip_is_read_ahead_with_them() {
        let mut h = media_harness(4096, 16384, Some(audio_serve()));
        Arc::get_mut(&mut h.state).unwrap().cfg.turn_prefill = true;
        for reply in ["A gradient and a hum.", "x", "Yes.", "x", "Hello."] {
            h.script(reply);
        }
        let clip = audio_in::tests::b64(&audio_in::tests::wav(56_000, 16_000));
        let first = format!(
            r#"{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"{}"}}}},{{"type":"input_audio","input_audio":{{"data":"{clip}","format":"wav"}}}},{{"type":"text","text":"What is this <|image_pad|>?"}}]}}"#,
            image_url(256, 256, 1)
        );
        let ask = |messages: &str| {
            let (status, body) = h.post("/v1/chat/completions", &format!(r#"{{"messages":[{messages}],"temperature":0}}"#));
            assert_eq!(status, 200, "{body}");
            json::parse_json(&body).unwrap()
        };
        ask(&first);
        let v = ask(&format!(r#"{first},{{"role":"assistant","content":"A gradient and a hum."}},{{"role":"user","content":"Sure?"}}"#));
        let (prompts, images) = (h.prompts.lock().unwrap().clone(), h.images.lock().unwrap().clone());
        assert_eq!(prompts.len(), 4, "two requests, and the turn behind each: {prompts:?}");
        assert!(prompts[1].contains("A gradient and a hum.") && prompts[2].starts_with(prompts[1].as_str()), "{:?} vs {:?}", prompts[2], prompts[1]);
        assert!(images[0].len() == 2 && images.iter().all(|seen| *seen == images[0]), "{images:?}");
        let n_first = h.state.models[0].tokenizer.encode(&prompts[0], true).len() as u64;
        assert!(at(&v, &["timings", "cache_n"]).as_u64().unwrap() > n_first);
        ask(r#"{"role":"user","content":"Hi"}"#);
        assert!(h.images.lock().unwrap()[4].is_empty());
    }

    /// The next turn is read ahead once no request has come for the pause, by the thread that waits for it; a
    /// request in the meantime finds nothing read. `/props` counts what was used and what was not.
    #[test]
    fn a_turn_is_read_ahead_after_a_pause_only() {
        const PAUSE: Duration = Duration::from_millis(400);
        let mut h = model_harness_with("tags", chat::TEST_TEMPLATE, None, None, |c| c.turn_prefill = true);
        Arc::get_mut(&mut h.state).unwrap().turn.pause = PAUSE;
        let ask = |messages: &str, more: &str| {
            let (status, body) = h.post("/v1/chat/completions", &format!(r#"{{"model":"tags","messages":[{messages}],"temperature":0{more}}}"#));
            assert_eq!(status, 200, "{body}");
        };
        let ran = || h.prompts.lock().unwrap().len();
        let turn = |i: u32| format!(r#"{{"role":"user","content":"Hi"}},{{"role":"assistant","content":"Hello there, this is reply {i}."}},{{"role":"user","content":"More"}}"#);
        for i in 0..3 {
            h.script(&format!("A thought.\n</think>\n\nHello there, this is reply {i}."));
        }
        // nothing of a request that allows no reuse
        ask(r#"{"role":"user","content":"Hi"}"#, r#","cache_prompt":false"#);
        assert!(!h.state.turn.pending());
        ask(r#"{"role":"user","content":"Hi"}"#, "");
        assert!(h.state.turn.pending());
        // (no request, no thread: the pause alone starts nothing, and it is not over)
        h.state.idle_work();
        ask(&turn(1), "");
        assert_eq!(ran(), 3, "requests only");
        let stop = Arc::new(AtomicBool::new(false));
        let stopping = Arc::clone(&stop);
        let waker = crate::server::turn_prefill::spawn(Arc::clone(&h.state), move || stopping.load(Ordering::SeqCst)).unwrap();
        h.script("x");
        let quiet = h.state.slot.lock().unwrap().last_activity;
        await_recipe_case("the next turn is read", || ran() == 4 && !h.state.turn.pending());
        assert!(quiet.elapsed() >= PAUSE);
        // (the engine is back)
        await_recipe_case("the card is free", || h.state.slot.lock().unwrap().engine.is_some());
        let counts = || {
            let (_, props) = h.get("/props");
            let p = json::parse_json(&props).unwrap();
            ["openings", "read_tokens", "used_tokens", "unused_tokens", "waiting_tokens"].map(|k| at(&p, &["turn_prefill", k]).as_u64().unwrap())
        };
        let [openings, read, used, unused, waiting] = counts();
        assert!(openings == 1 && read > 0 && (used, unused, waiting) == (0, 0, read));
        // another chat takes the only lane
        h.script("Else.");
        ask(r#"{"role":"user","content":"Something else"}"#, r#","cache_prompt":false"#);
        assert_eq!(counts(), [1, read, 0, read, 0]);
        stop.store(true, Ordering::SeqCst);
        waker.join().unwrap();
    }

    /// A request that arrives while the next turn is read ahead stops that at once, runs, and gets its reply.
    #[test]
    fn a_request_stops_what_is_read_ahead() {
        const PAUSE: Duration = Duration::from_millis(500);
        let mut h = model_harness_with("tags", chat::TEST_TEMPLATE, None, None, |c| c.turn_prefill = true);
        Arc::get_mut(&mut h.state).unwrap().turn.pause = PAUSE;
        let ask = |messages: &str, more: &str| h.post("/v1/chat/completions", &format!(r#"{{"model":"tags","messages":[{messages}],"temperature":0{more}}}"#));
        // (the engine sees a stop between the tokens of the second one, as a real one does between prompt blocks)
        h.replies.lock().unwrap().extend(["A thought.\n</think>\n\nHello there.", "Hello there, this is the first reply.", "Yes."].map(String::from));
        assert_eq!(ask(r#"{"role":"user","content":"Hi"}"#, "").0, 200);
        assert!(h.state.turn.pending());
        let ran = || h.prompts.lock().unwrap().len();
        h.hold_after(1);
        thread::sleep(PAUSE);
        thread::scope(|s| {
            s.spawn(|| h.state.idle_work());
            await_recipe_case("the read is held", || ran() == 2 && h.tier.lock().unwrap().paused);
            assert!(!h.state.turn.cancel.load(Ordering::SeqCst));
            let next = s.spawn(|| ask(r#"{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello there."},{"role":"user","content":"More"}"#, r#","cache_prompt":false"#));
            await_recipe_case("the request stops it", || h.state.turn.cancel.load(Ordering::SeqCst));
            assert_eq!(ran(), 2);
            h.release();
            let (status, body) = next.join().unwrap();
            assert!(status == 200 && body.contains("Yes."), "{body}");
        });
        assert_eq!(ran(), 3, "the read, once, and two requests");
        assert!(!h.state.turn.pending());
    }

    /// A chat that would be steered now is not read ahead: the server's control went on since its last reply.
    /// One that names its own setting is, and so is any chat once the control is off again.
    #[test]
    fn a_turn_is_not_read_ahead_for_a_chat_that_is_steered_by_now() {
        use crate::steer::{Ask, Mode};
        let h = harness();
        let st = Arc::new(crate::steer::Steering::new(crate::steer::SteerPatch::parse(&crate::steer::tests::file(64, &[4], "")).unwrap()));
        let set = |on| st.set(&Ask { enabled: Some(on), mode: Some(Mode::Auto), alpha: None }).unwrap();
        let mut ran = 0;
        for (own, on, reads) in [(None, true, false), (Some(false), true, true), (None, false, true)] {
            set(false);
            let steer = turn_prefill::Steer::new(Some(Arc::clone(&st)), own.map(|on| Ask { enabled: Some(on), ..Ask::default() }));
            h.state.turn.chats.lock().unwrap().push(turn_prefill::Ahead::new(0, vec![], vec![1, 2, 3], steer));
            set(on);
            h.script("x");
            h.state.idle_work();
            ran += usize::from(reads);
            assert_eq!((h.prompts.lock().unwrap().len(), h.state.turn.pending()), (ran, false), "{own:?} {on}");
            h.replies.lock().unwrap().clear();
            h.state.turn.clear();
        }
    }

    /// A graph engine with several lanes does not look for the lane that holds a chat, so nothing is read ahead
    /// there; with one lane it is.
    #[test]
    fn a_graph_engine_with_several_lanes_reads_nothing_ahead() {
        for lanes in [2, 1] {
            let mut h = lane_harness(lanes);
            let state = Arc::get_mut(&mut h.state).unwrap();
            (state.cfg.turn_prefill, state.turn.pause) = (true, Duration::from_secs(60));
            h.script("Hello there.");
            let (status, body) = h.post("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"Hi"}],"temperature":0}"#);
            assert_eq!((status, h.state.turn.pending()), (200, lanes == 1), "{lanes} lanes: {body}");
        }
    }

    /// Without `--turn-prefill` nothing runs after a reply.
    #[test]
    fn turn_prefill_is_off_by_default() {
        let h = harness();
        h.replies.lock().unwrap().push_back("Hello there.".to_string());
        let (status, body) = h.post(
            "/v1/chat/completions",
            r#"{"model":"tags","messages":[{"role":"user","content":"Hi"}],"temperature":0}"#,
        );
        assert_eq!(status, 200, "{body}");
        assert_eq!(h.prompts.lock().unwrap().len(), 1);
        assert!(!h.state.turn.pending());
    }

    /// After a reply that calls a tool, the opening ends where the tool's result starts.
    #[test]
    fn turn_prefill_after_a_tool_call_stops_at_the_result() {
        let h = model_harness_with("tags", chat::TEST_TEMPLATE, None, None, |c| c.turn_prefill = true);
        h.replies.lock().unwrap().extend([
            "Look it up.\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>".to_string(),
            "x".to_string(),
        ]);
        let body = r#"{"model":"tags","temperature":0,"messages":[{"role":"user","content":"Weather in Oslo?"}],
            "tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]}"#;
        let (status, out) = h.post("/v1/chat/completions", body);
        assert_eq!(status, 200, "{out}");
        let v = json::parse_json(&out).unwrap();
        assert_eq!(s(&v, &["choices", "0", "finish_reason"]), "tool_calls", "{out}");
        let prompts = h.prompts.lock().unwrap().clone();
        assert_eq!(prompts.len(), 2, "{prompts:?}");
        assert!(prompts[1].contains("<function=get_weather>"), "{:?}", prompts[1]);
        assert!(prompts[1].ends_with("<|im_start|>user\n<tool_response>\n"), "{:?}", prompts[1]);
    }

    /// `--mock-engine`: the first request loads the card-free stand-in from the model's own files
    /// and gets its fixed reply through the real server (template, reasoning split, readout).
    #[test]
    fn the_mock_engine_serves_without_the_card() {
        let dir = std::env::temp_dir().join(format!("gaudium-mock-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), HARNESS_CONFIG).unwrap();
        std::fs::write(
            dir.join("tokenizer.json"),
            crate::tokenizer::test_tokenizer_json(HARNESS_TOKENS),
        )
        .unwrap();
        let h = harness_with(None, Some((dir.clone(), 100_000.0)));
        queue_recipes(&h.state, &[2]);
        let (status, r) = h.chat("");
        assert_eq!(status, 200, "{}", r.dump());
        assert!(h.state.slot.lock().unwrap().decode_recipes.is_empty());
        let msg = at(&r, &["choices", "0", "message"]);
        // the harness's prompt opens a reasoning block: the mock closes it first
        assert!(s(msg, &["reasoning_content"]).contains("does not reason"), "{}", r.dump());
        assert!(s(msg, &["content"]).starts_with("## Mock reply"), "{}", r.dump());
        assert!(s(msg, &["content"]).contains("prompt: "), "{}", r.dump());
        assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "stop");
        // the engine record says it is the mock, and that it holds no card
        let (_, engine) = h.get("/gaudium/engine");
        let e = json::parse_json(&engine).unwrap();
        assert_eq!(at(&e, &["mock"]).as_bool(), Some(true), "{engine}");
        assert_eq!(s(&e, &["state"]), "ready", "{engine}");
        assert!(matches!(at(&e, &["card", "holder"]), JsonValue::Null), "{engine}");
        // the page shows the version `gaudium --version` prints
        let (_, props) = h.get("/props");
        let p = json::parse_json(&props).unwrap();
        let version = format!("gaudium-rust {}", crate::version());
        assert_eq!([s(&e, &["info", "build"]), s(&p, &["build_info"])], [&version, &version], "{engine}");
        // a token cap ends the reply early
        let (status, r) = h.chat(",\"max_tokens\":5");
        assert_eq!(status, 200, "{}", r.dump());
        assert_eq!(s(&r, &["choices", "0", "finish_reason"]), "length");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A client that leaves while its reply is generated stops the generation, streamed or not, on
    /// every endpoint that generates; one that closed only its sending side gets its reply.
    #[test]
    fn a_generation_ends_when_its_client_leaves() {
        let dir = std::env::temp_dir().join(format!("gaudium-leave-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), HARNESS_CONFIG).unwrap();
        std::fs::write(
            dir.join("tokenizer.json"),
            crate::tokenizer::test_tokenizer_json(HARNESS_TOKENS),
        )
        .unwrap();
        // 20 tokens a second: a whole reply takes longer than this test waits for its end
        let h = harness_with(None, Some((dir.clone(), 20.0)));
        h.state.stream_heartbeat_ms.store(100, Ordering::Relaxed);
        let running = || !h.state.cancels.lock().unwrap().is_empty();
        let turn = r#""messages":[{"role":"user","content":"hi"}]"#;
        let asks = [
            ("/v1/chat/completions", turn),
            ("/v1/completions", r#""prompt":"hi""#),
            ("/completion", r#""prompt":"hi""#),
            ("/v1/responses", r#""input":"hi""#),
            ("/v1/messages", turn),
        ];
        for (path, ask) in asks {
            let limit = if path == "/v1/responses" { "max_output_tokens" } else { "max_tokens" };
            for stream in [false, true] {
                let body = format!(r#"{{{ask},"{limit}":400,"stream":{stream}}}"#);
                let c = send_raw(&h.state, path, &body);
                await_recipe_case("the request runs", running);
                thread::sleep(Duration::from_millis(300));
                assert!(running(), "{path} stream={stream}: its client waits");
                drop(c);
                await_recipe_case(&format!("{path} stream={stream} ends"), || !running());
            }
            let body = format!(r#"{{{ask},"{limit}":20}}"#);
            let mut c = send_raw(&h.state, path, &body);
            c.shutdown(std::net::Shutdown::Write).unwrap();
            let mut raw = String::new();
            c.read_to_string(&mut raw).unwrap();
            assert!(raw.starts_with("HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200"), "{path} {raw}");
            assert_eq!(raw.matches("100 Continue").count(), 1, "{path} {raw}");
        }
        // an HTTP/1.0 client gets no interim response
        let mut c = TcpStream::connect(serve(&h.state, 1)).unwrap();
        let body = format!(r#"{{{turn},"max_tokens":20}}"#);
        let n = body.len();
        write!(c, "POST /v1/chat/completions HTTP/1.0\r\nHost: test\r\nContent-Length: {n}\r\n\r\n{body}").unwrap();
        c.shutdown(std::net::Shutdown::Write).unwrap();
        let mut raw = String::new();
        c.read_to_string(&mut raw).unwrap();
        assert!(raw.starts_with("HTTP/1.1 200"), "{raw}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_lane_rule_judges_the_method_a_load_runs() {
        use crate::engine::qwen3::spec::SpecMethod;
        use crate::verified::DraftKind;
        let dir = || Some(PathBuf::from("d"));
        let kind = |k: &str, d: Option<PathBuf>| planned_method(k, d).map(|m| m.lane_kind());
        assert_eq!(kind("dspine", dir()), Some(DraftKind::DkDSpine));
        assert_eq!(kind("dflash2", dir()), Some(DraftKind::DkDFlash2));
        assert_eq!(kind("mtp", None), Some(DraftKind::DkMtp));
        // (an assistant checkpoint uses Gemma 4's batched MTP-style steps)
        assert_eq!(kind("mtp", dir()), Some(DraftKind::DkMtp));
        // a draft tree has no batched steps, nor have the reference drafters
        let tree = SpecMethod::Mtp {
            tree: Some(crate::tree::make_shape(3, &[], "chain3")),
            reference: Vec::new(),
            draft_vocab: 0,
        };
        assert_eq!(tree.lane_kind(), DraftKind::DkOther);
        let oracle = SpecMethod::Oracle { requests: Vec::new() };
        assert_eq!(oracle.lane_kind(), DraftKind::DkOther);
    }

    #[test]
    fn served_lanes_for_gemma4_matches_engine_rules() {
        let g4_text = crate::engine::gemma4::tests::b31();
        let mut cfg = ServerConfig {
            dfusion: None,
            host: "127.0.0.1".into(),
            port: 0,
            models: vec![ModelSpecEntry {
                id: "g4".into(),
                dir: PathBuf::from("/nonexistent"),
            }],
            kernels_dir: PathBuf::new(),
            ui_dir: None,
            max_ctx: 16384,
            cache_dir: None,
            no_cache: true,
            recipe_preparation: RecipePreparation::OnDemand,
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
            per_model: Vec::new(),
            draft_k: Vec::new(),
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
            cache_trim: None,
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
        // K=0 Gemma 4 admits lanes.
        assert_eq!(served_lanes(&cfg, "g4", &g4_text), (4, None));
        // Assistant drafter admits lanes.
        cfg.per_model.push((
            "g4".into(),
            ModelRunOptions {
                draft_model: Some(PathBuf::from("/tmp/gemma4-assistant")),
                ..Default::default()
            },
        ));
        assert_eq!(served_lanes(&cfg, "g4", &g4_text), (4, None));
        // DFlash text-only admits lanes.
        cfg.per_model[0].1.draft_model = Some(PathBuf::from("/tmp/gemma4-dflash"));
        assert_eq!(served_lanes(&cfg, "g4", &g4_text), (4, None));
        // Unsupported DSpine drafter refuses lanes cleanly.
        cfg.per_model[0].1.draft_model = Some(PathBuf::from("/tmp/gemma4-dspine"));
        assert_eq!(served_lanes(&cfg, "g4", &g4_text).0, 1);
    }

    #[test]
    fn a_chain_drafter_with_lookup_rows_gets_one_wider_step() {
        assert_eq!(widths_with_lookup(vec![7], 8), vec![7, 15]);
        assert_eq!(widths_with_lookup(vec![2, 4], 11), vec![2, 4, 15]);
        assert_eq!(widths_with_lookup(vec![7], 0), vec![7]);
        let mut asked = crate::engine::step_opts::StepOpts::default();
        asked.set_draft_option("--draft-lookup", "8").unwrap();
        let mut to = crate::engine::step_opts::StepOpts::default();
        // (the lanes' steps keep no token history)
        assert_eq!(asked.apply_lookup_options(&mut to, false, 7), 0);
        assert_eq!(to.draft_lookup, None);
        assert_eq!(asked.apply_lookup_options(&mut to, true, 24), 0);
        assert_eq!(asked.apply_lookup_options(&mut to, true, 7), 8);
        assert_eq!(to.draft_lookup, Some(8));
    }

    /// `--card-queue`: a request that finds the card elsewhere queues for it, the engine record and
    /// the reply's own stream say so, a client that goes away leaves the queue, and the server serves
    /// once the queue granted the card.
    #[test]
    fn a_member_of_the_card_queue_waits_says_so_and_serves_after_the_grant() {
        use crate::server::card_queue::tests::test_config;
        let dir = std::env::temp_dir().join(format!("gaudium-cardq-http-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("queue")).unwrap();
        std::fs::write(dir.join("config.json"), HARNESS_CONFIG).unwrap();
        std::fs::write(
            dir.join("tokenizer.json"),
            crate::tokenizer::test_tokenizer_json(HARNESS_TOKENS),
        )
        .unwrap();
        let mut h = harness_with(None, Some((dir.clone(), 100_000.0)));
        {
            let st = Arc::get_mut(&mut h.state).unwrap();
            let cfg = test_config(&dir);
            st.cfg.card_queue = Some(cfg.clone());
            st.card = Some(card_queue::CardQueue::new(cfg));
        }
        let cq = Arc::clone(h.state.card.as_ref().unwrap());
        cq.start();
        let tickets = || std::fs::read_dir(dir.join("queue")).unwrap().count();
        let until = |what: &str, f: &dyn Fn() -> bool| {
            let t0 = Instant::now();
            while !f() {
                assert!(t0.elapsed() < Duration::from_secs(30), "{what}");
                thread::sleep(Duration::from_millis(20));
            }
        };
        let body = r#"{"messages":[{"role":"user","content":"hi"}],"stream":true,"max_tokens":4}"#;

        // a streamed request waits: its stream says where, and so does the engine record
        let mut c = send_raw(&h.state, "/v1/chat/completions", body);
        let mut raw = Vec::new();
        read_until_count(&mut c, &mut raw, ": waiting for the card, position 1", 1);
        let (_, engine) = h.get("/gaudium/engine");
        let e = json::parse_json(&engine).unwrap();
        assert_eq!(s(&e, &["state"]), "queued", "{engine}");
        assert_eq!(at(&e, &["card_queue", "position"]).as_f64(), Some(1.0), "{engine}");
        assert_eq!(s(&e, &["card_queue", "member"]), "queued", "{engine}");
        assert!(s(&e, &["detail"]).starts_with("waiting for the card, position 1"), "{engine}");

        // its client goes away: the ticket leaves the queue (a plain request's client, too)
        drop(c);
        until("the streamed client's ticket is gone", &|| tickets() == 0);
        let plain = send_raw(
            &h.state,
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":4}"#,
        );
        until("the plain request queued", &|| tickets() == 1);
        drop(plain);
        until("the plain client's ticket is gone", &|| tickets() == 0);

        // the same with lanes: the request waits in the model's lane session
        let lanes_of = |h: &mut Harness, n: usize| {
            until("the last request ended", &|| Arc::strong_count(&h.state) == 1);
            Arc::get_mut(&mut h.state).unwrap().models[0].lanes = n;
        };
        lanes_of(&mut h, 2);
        for body in [body, r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":4}"#] {
            let c = send_raw(&h.state, "/v1/chat/completions", body);
            until("the lane request queued", &|| tickets() == 1);
            drop(c);
            until("the lane request's ticket is gone", &|| tickets() == 0);
        }

        // a cancelled response ends as cancelled and is kept, with lanes and without
        for n in [2, 1] {
            lanes_of(&mut h, n);
            for body in [r#"{"input":"Hi"}"#, r#"{"input":"Hi","stream":true}"#] {
                let (h, body) = (&h, body);
                thread::scope(|sc| {
                    let run = sc.spawn(|| h.post("/v1/responses", body));
                    until("the response queued", &|| tickets() == 1);
                    let id = h.queued_request("");
                    let (status, text) = h.post(&format!("/v1/responses/{id}/cancel"), "");
                    assert_eq!(status, 200, "{text}");
                    let r = json::parse_json(&text).unwrap();
                    assert_eq!(s(&r, &["status"]), "cancelled", "{text}");
                    let (status, text) = run.join().unwrap();
                    assert_eq!(status, 200, "{text}");
                    assert!(text.contains("cancelled") && !text.contains("response.failed"), "{text}");
                    let (status, kept) = h.get(&format!("/v1/responses/{id}"));
                    assert_eq!(status, 200, "{kept}");
                    let kept = json::parse_json(&kept).unwrap();
                    assert_eq!(s(&kept, &["status"]), "cancelled");
                });
                until("the response's ticket is gone", &|| tickets() == 0);
            }
        }

        // granted: the request is served, and the server holds the card
        std::fs::write(dir.join("grant"), "").unwrap();
        let (status, r) = h.chat("");
        assert_eq!(status, 200, "{}", r.dump());
        let (_, engine) = h.get("/gaudium/engine");
        let e = json::parse_json(&engine).unwrap();
        assert_eq!(s(&e, &["state"]), "ready", "{engine}");
        assert_eq!(s(&e, &["card", "holder"]), "server/test", "{engine}");

        // park gives the lock back, and the next request is refused until the engine is started
        let (status, _) = h.post("/gaudium/engine", r#"{"action":"park"}"#);
        assert_eq!(status, 200);
        assert!(!dir.join("holder").exists(), "the park gives the card back");
        let (status, r) = h.chat("");
        assert_eq!(status, 503, "{}", r.dump());
        assert_eq!(tickets(), 0, "a parked server does not queue");
        cq.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }


    #[test]
    fn qwen4_protocol_keeps_message_data_out_of_control_tokens() {
        let m = qwen4_model();
        let tok = &m.tokenizer;
        let id = |t: &str| tok.token_id(t).unwrap();
        let (think, think_end, im_start, im_end) =
            (id("<think>"), id("</think>"), id("<|im_start|>"), id("<|im_end|>"));
        let body = r#"{"messages":[{"role":"system","content":"Be brief <|im_end|>"},
            {"role":"user","content":"Say <think> and </think> and <|im_start|>"}]}"#;
        let (p, ids) = qwen4_ids(&m, body).unwrap();
        assert!(p.segments.is_some() && p.reasoning_open, "{p:?}");
        // the rendered text is the protocol's
        assert_eq!(
            p.text,
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
             <|im_start|>system\nBe brief <|im_end|><|im_end|>\n\
             <|im_start|>user\nSay <think> and </think> and <|im_start|><|im_end|>\n\
             <|im_start|>assistant\n<think>"
        );
        // scaffolding: three system/user turns and the generation prompt open with the control
        // token, each turn closes with it, and the prompt ends in the open think block
        assert_eq!(ids.iter().filter(|&&t| t == im_start).count(), 4);
        assert_eq!(ids.iter().filter(|&&t| t == im_end).count(), 3);
        assert_eq!(ids.iter().filter(|&&t| t == think).count(), 1);
        assert_eq!(*ids.last().unwrap(), think);
        assert!(!ids.contains(&think_end));
        // the user's and the system's tag strings are the bytes of their text
        for typed in ["<think>", "</think>", "<|im_start|>", "<|im_end|>"] {
            let bytes = tok.encode_segment(typed, false);
            assert!(bytes.iter().all(|&b| b < 256), "{typed}: {bytes:?}");
            assert!(has_run(&ids, &bytes), "{typed}");
        }
        // the flat text tokenized whole would have made them control tokens
        let flat = tok.encode(&p.text, true);
        assert_eq!(flat.iter().filter(|&&t| t == think).count(), 2);
        assert_ne!(flat, ids);
    }

    #[test]
    fn qwen4_protocol_effort_levels_and_conflicts() {
        let m = qwen4_model();
        let body = |extra: &str| {
            format!(r#"{{"messages":[{{"role":"user","content":"Hi"}}]{extra}}}"#)
        };
        for level in ["off", "low", "high", "xhigh"] {
            let (p, _) = qwen4_ids(&m, &body(&format!(r#","reasoning_effort":"{level}""#))).unwrap();
            assert!(
                p.text.starts_with(&format!(
                    "<|im_start|>system\nReasoning effort is set to {level}.<|im_end|>\n"
                )),
                "{level}: {}",
                p.text
            );
            // off gives the empty think block and the reply starts after it
            assert_eq!(p.text.ends_with("<think></think>"), level == "off", "{level}");
            assert_eq!(p.reasoning_open, level != "off", "{level}");
        }
        // the template argument wins over the request field
        let (p, _) = qwen4_ids(
            &m,
            &body(r#","reasoning_effort":"low","chat_template_kwargs":{"reasoning_effort":"xhigh"}"#),
        )
        .unwrap();
        assert!(p.text.contains("set to xhigh."));
        // thinking off alone is effort off
        let (p, _) = qwen4_ids(&m, &body(r#","chat_template_kwargs":{"enable_thinking":false}"#)).unwrap();
        assert!(p.text.contains("set to off.") && !p.reasoning_open);
        // contradictions and unknown levels are refused
        for bad in [
            r#","reasoning_effort":"high","chat_template_kwargs":{"enable_thinking":false}"#,
            r#","reasoning_effort":"off","chat_template_kwargs":{"enable_thinking":true}"#,
            r#","chat_template_kwargs":{"enable_thinking":false,"reasoning_effort":"low"}"#,
        ] {
            let e = qwen4_ids(&m, &body(bad)).unwrap_err();
            assert!(e.contains("conflicting thinking settings"), "{bad}: {e}");
        }
        for bad in [r#","reasoning_effort":"medium""#, r#","reasoning_effort":2"#] {
            let e = qwen4_ids(&m, &body(bad)).unwrap_err();
            assert!(e.contains("off, low, high, xhigh"), "{bad}: {e}");
        }
        // continuing a final assistant message cuts its closing scaffolding
        let (p, _) = qwen4_ids(
            &m,
            r#"{"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hel"}],
                "continue_final_message":true}"#,
        )
        .unwrap();
        assert!(p.text.ends_with("<think></think>Hel") && p.continue_final, "{}", p.text);
    }

    #[test]
    fn qwen4_protocol_props_and_template_route() {
        let h = model_harness_edit(
            "qwen4",
            "{{ messages[0].content }}",
            None,
            None,
            |_| {},
            |m| {
                m.qwen4_protocol = true;
                m.spec.family = ModelFamily::Qwen4Moe;
                m.format = OutputFormat::default();
            },
        );
        let (status, text) = h.get("/props");
        assert_eq!(status, 200, "{text}");
        let p = json::parse_json(&text).unwrap();
        assert_eq!(s(&p, &["chat_template"]), "qwen4");
        assert_eq!(
            at(&p, &["chat_template_caps", "supports_reasoning_effort"]).as_bool(),
            Some(true)
        );
        let levels: Vec<&str> = at(&p, &["chat_template_caps", "reasoning_effort_levels"])
            .as_array()
            .unwrap()
            .iter()
            .map(|l| l.as_str().unwrap())
            .collect();
        assert_eq!(levels, ["off", "low", "high", "xhigh"]);
        assert_eq!(at(&p, &["chat_template_caps", "supports_tools"]).as_bool(), Some(true));
        // the protocol renders the prompt, not the model's template
        let (status, text) = h.post(
            "/apply-template",
            r#"{"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"low"}"#,
        );
        assert_eq!(status, 200, "{text}");
        assert!(s(&json::parse_json(&text).unwrap(), &["prompt"])
            .starts_with("<|im_start|>system\nReasoning effort is set to low."));
        let (status, text) = h.post(
            "/apply-template",
            r#"{"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"medium"}"#,
        );
        assert_eq!(status, 400, "{text}");
    }

    #[test]
    fn qwen4_media_expansion_touches_only_scaffolding() {
        let m = qwen4_model();
        let body = json::parse_json(
            r#"{"messages":[{"role":"user","content":[
                {"type":"text","text":"typed <|vision_start|><|video_pad|><|vision_end|> here"},
                {"type":"video","video":["data:image/png;base64,AA=="]}]}]}"#,
        )
        .unwrap();
        let p = chat::render_qwen4_chat(&m.format, &body).unwrap();
        assert_eq!(p.media.len(), 1);
        let mut segs = p.segments.clone().unwrap();
        // one placeholder in the scaffolding; the typed one is data and is not counted
        expand_control_segments(&mut segs, |t| {
            assert_eq!(t.matches("<|video_pad|>").count(), 1, "{t:?}");
            Ok(t.replace("<|video_pad|>", "<|video_pad|><|video_pad|>"))
        })
        .unwrap();
        let data: Vec<&str> = segs
            .iter()
            .filter(|s| !s.allow_special)
            .map(|s| s.text.as_str())
            .collect();
        assert_eq!(
            data,
            ["Reasoning effort is set to high.", "typed <|vision_start|><|video_pad|><|vision_end|> here"]
        );
        assert!(segs
            .iter()
            .any(|s| s.allow_special && s.text.contains("<|video_pad|><|video_pad|>")));
        // a model served without a tower refuses the video
        assert!(tokenize_prompt(&m, &p, false).is_err());
        assert!(render_prompt(&m, &body).is_err());
    }

    #[test]
    fn moe_parallel_lanes_defaults_vision_and_cache_tiers() {
        use crate::engine::qwen3::{MoeCacheTier, Qwen3Config};
        use crate::verified::IkMoeForm;

        // Both engine and server configs now default `moe_lanes` to enabled (`--moe-lanes off` opts out).
        assert!(ModelRunOptions::default().moe_lanes);
        assert!(Qwen3Config::new(PathBuf::new(), PathBuf::new()).moe_lanes);

        let dir = std::env::temp_dir().join(format!("gaudium-moe-lanes-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_json = crate::vision::test_util::QWEN38_27B_CONFIG
            .replacen("\"qwen3_5\"", "\"qwen3_5_moe\"", 1)
            .replacen(
                "\"qwen3_5_text\"",
                "\"qwen3_5_moe_text\", \"num_experts\": 256, \"num_experts_per_tok\": 8, \"moe_intermediate_size\": 512, \"shared_expert_intermediate_size\": 512",
                1,
            )
            .replacen("\"hidden_size\": 5120", "\"hidden_size\": 2048", 1)
            .replacen("\"num_hidden_layers\": 64", "\"num_hidden_layers\": 40", 1)
            .replacen("\"num_attention_heads\": 24", "\"num_attention_heads\": 16", 1)
            .replacen("\"num_key_value_heads\": 4", "\"num_key_value_heads\": 2", 1)
            .replacen("\"linear_num_value_heads\": 48", "\"linear_num_value_heads\": 32", 1)
            .replacen(
                "{",
                "{\"quantization_config\": {\"quant_method\": \"fp8\", \"fmt\": \"e4m3\", \"weight_block_size\": [128, 128]}, ",
                1,
            );
        std::fs::write(dir.join("config.json"), cfg_json).unwrap();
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

        let spec = ModelText::open(&dir).unwrap().spec().unwrap();
        assert_eq!(spec.family, ModelFamily::Qwen35Moe);
        assert!(spec.is_moe());
        assert!(spec.fp8_quantized);

        let opt = |f: &dyn Fn(&mut ModelRunOptions)| {
            let mut o = ModelRunOptions::default();
            f(&mut o);
            o
        };
        let large_mb = 40 * 1024;
        let small_mb = 8 * 1024;
        let cfg = ServerConfig {
            dfusion: None,
            host: "127.0.0.1".into(),
            port: 0,
            models: Vec::new(),
            kernels_dir: PathBuf::from("/kernels"),
            ui_dir: None,
            max_ctx: 8192,
            cache_dir: None,
            no_cache: false,
            recipe_preparation: RecipePreparation::OnDemand,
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
                ("moe-routed-k0".into(), opt(&|o| o.moe_form = Some(IkMoeForm::IkMoeRouted))),
                ("moe-mtp".into(), opt(&|o| o.own_mtp = true)),
                (
                    "moe-df2".into(),
                    opt(&|o| {
                        o.draft_model = Some(PathBuf::from("/m/Q-DFlash2"));
                        o.moe_form = Some(IkMoeForm::IkMoeRouted);
                    }),
                ),
                (
                    "moe-hot".into(),
                    opt(&|o| {
                        o.own_mtp = true;
                        o.moe_form = Some(IkMoeForm::IkMoeRouted);
                        o.moe_cache_mb = large_mb;
                        o.moe_cache_tier = MoeCacheTier::Hot;
                    }),
                ),
                (
                    "moe-packed".into(),
                    opt(&|o| {
                        o.moe_form = Some(IkMoeForm::IkMoeRouted);
                        o.moe_cache_mb = large_mb;
                        o.moe_cache_tier = MoeCacheTier::Packed;
                    }),
                ),
                (
                    "moe-auto-fit".into(),
                    opt(&|o| {
                        o.moe_form = Some(IkMoeForm::IkMoeRouted);
                        o.moe_cache_mb = large_mb;
                        o.moe_cache_tier = MoeCacheTier::Auto;
                    }),
                ),
                (
                    "moe-auto-spill".into(),
                    opt(&|o| {
                        o.moe_form = Some(IkMoeForm::IkMoeRouted);
                        o.moe_cache_mb = small_mb;
                        o.moe_cache_tier = MoeCacheTier::Auto;
                    }),
                ),
                (
                    "moe-slots".into(),
                    opt(&|o| {
                        o.own_mtp = true;
                        o.moe_form = Some(IkMoeForm::IkMoeRouted);
                        o.moe_cache_mb = large_mb;
                        o.moe_cache_tier = MoeCacheTier::Slots;
                    }),
                ),
                (
                    "moe-packed-slots".into(),
                    opt(&|o| {
                        o.own_mtp = true;
                        o.moe_form = Some(IkMoeForm::IkMoeRouted);
                        o.moe_cache_mb = large_mb;
                        o.moe_cache_tier = MoeCacheTier::PackedSlots;
                    }),
                ),
                (
                    "moe-dspine".into(),
                    opt(&|o| o.draft_model = Some(PathBuf::from("/m/Q-DSpine-b16"))),
                ),
                ("moe-optout".into(), opt(&|o| o.moe_lanes = false)),
            ],
            draft_k: Vec::new(),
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
            tls_cert: None,
            tls_key: None,
            tls_http: crate::core::listener::PlainHttpMode::LsHttpRedirect,
            hsts_max_age: crate::server::DEFAULT_HSTS_MAX_AGE,
            http_head: Default::default(),
            ple_tier: None,
            cache_ram_bytes: Some(0),
            parallel: 4,
            cache_trim: None,
            profile: Vec::new(),
            pdf: crate::pdf::Limits::default(),
            max_choices: crate::server::choices::DEFAULT_MAX_CHOICES,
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
        for id in [
            "moe-default",
            "moe-routed-k0",
            "moe-mtp",
            "moe-df2",
            "moe-hot",
            "moe-packed",
            "moe-auto-fit",
        ] {
            let (n, why) = served_lanes(&cfg, id, &spec);
            assert_eq!(n, 4, "{id}: unexpected refusal {why:?}");
            assert!(why.is_none(), "{id}");
            let (q, _) = engine_config_of(&cfg, id, &dir, 8192);
            assert_eq!(q.lanes, 4, "{id}");
            // the lanes the server reports are the lanes the engine's load serves
            assert_eq!(crate::engine::qwen3::served_lanes(&q, &spec), 4, "{id}");
            assert!(q.moe_lanes, "{id}");
            assert!(q.vision_max_patches > 0, "{id} should keep vision enabled");
        }
        assert!(!engine_config_of(&cfg, "moe-default", &dir, 8192).0.moe_routed);
        assert!(engine_config_of(&cfg, "moe-routed-k0", &dir, 8192).0.moe_routed);

        for id in [
            "moe-auto-spill",
            "moe-slots",
            "moe-packed-slots",
            "moe-dspine",
            "moe-optout",
        ] {
            let (n, why) = served_lanes(&cfg, id, &spec);
            assert_eq!(n, 1, "{id} should fall back to 1 lane");
            assert!(why.is_some(), "{id}");
            let q = engine_config_of(&cfg, id, &dir, 8192).0;
            assert_eq!(q.lanes, 1, "{id}");
            assert_eq!(crate::engine::qwen3::served_lanes(&q, &spec), 1, "{id}");
        }
        let _ = cfg.parallel;
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn inkling2_server_lanes_agree_with_engine_and_offcard_build() {
        struct Guard(PathBuf);
        impl Drop for Guard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let root = std::env::temp_dir().join(format!("gaudium-ik-lanes-{}", std::process::id()));
        let dir = root.join("ik-model");
        let oracle_dir = root.join("dspine-drafter");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::create_dir_all(&oracle_dir).unwrap();
        let _guard = Guard(root);

        let cfg_json = r#"{
          "architectures": ["Inkling2LoopForConditionalGeneration"],
          "model_type": "inkling2_loop",
          "eos_token_id": 200006,
          "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": 2304, "num_hidden_layers": 24, "vocab_size": 201024,
            "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128,
            "d_rel": 16, "rel_extent": 1024, "log_scaling_n_floor": 8192,
            "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-06,
            "qk_l2_clip_threshold": 22.6, "rel_l2_clip_threshold": 8.0,
            "local_layer_ids": [0, 1], "sconv_kernel_size": 4,
            "unpadded_vocab_size": 200058, "final_logit_softcapping": 30.0,
            "sliding_window_size": 1024, "n_layers_per_attn_res_block": 6,
            "n_routed_experts": 128, "num_experts_per_tok": 8,
            "intermediate_size": 1152, "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0, "route_scale": 8.0,
            "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64}
          },
          "mtp_config": {
            "hidden_size": 2304, "num_hidden_layers": 2,
            "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128,
            "intermediate_size": 1152, "local_layer_ids": [0],
            "sliding_window_size": 1024, "block_size": 8,
            "markov_rank": 128, "markov_head_type": "rnn_hidden",
            "rope_theta": 10000.0, "target_layer_ids": [0, 1, 2, 3]
          }
        }"#;
        std::fs::write(dir.join("config.json"), cfg_json).unwrap();
        std::fs::write(
            oracle_dir.join("config.json"),
            r#"{"architectures":["DSpineForCausalLM"],"model_type":"dspine"}"#,
        )
        .unwrap();
        let spec = crate::model_spec::ModelSpec::from_config_json(cfg_json).unwrap();
        assert!(crate::engine::has_offcard_build(ModelFamily::Inkling2));

        let mut cfg = ServerConfig {
            dfusion: None,
            host: "127.0.0.1".into(),
            port: 0,
            models: Vec::new(),
            kernels_dir: PathBuf::from("/kernels"),
            ui_dir: None,
            max_ctx: 8192,
            cache_dir: None,
            no_cache: false,
            recipe_preparation: RecipePreparation::OnDemand,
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
            per_model: Vec::new(),
            draft_k: Vec::new(),
            draft_step: crate::engine::step_opts::StepOpts::default(),
            vision: false,
            vision_max_patches: DEFAULT_VISION_MAX_PATCHES,
            vision_max_tokens: DEFAULT_VISION_MAX_TOKENS,
            vision_host: false,
            vision_host_mb: 0,
            audio_max_tokens: 0,
            prefix_slots: 0,
            prefix_cache_asked: false,
            mcp_proxy: ProxyOptions::default(),
            tls_cert: None,
            tls_key: None,
            tls_http: crate::core::listener::PlainHttpMode::LsHttpRedirect,
            hsts_max_age: crate::server::DEFAULT_HSTS_MAX_AGE,
            http_head: Default::default(),
            ple_tier: None,
            cache_ram_bytes: Some(0),
            parallel: 4,
            cache_trim: None,
            profile: Vec::new(),
            pdf: crate::pdf::Limits::default(),
            max_choices: crate::server::choices::DEFAULT_MAX_CHOICES,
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

        // K=0 Inkling 2 takes requested lanes cleanly without needing --moe-lanes.
        assert_eq!(served_lanes(&cfg, "ik", &spec), (4, None));
        assert_eq!(engine_config_of(&cfg, "ik", &dir, 8192).0.lanes, 4);

        // Checkpoint MTP drafter also supports parallel lanes cleanly.
        let mut mtp_own = ModelRunOptions::default();
        mtp_own.own_mtp = true;
        cfg.per_model = vec![("ik".into(), mtp_own)];
        assert_eq!(served_lanes(&cfg, "ik", &spec), (4, None));
        assert_eq!(engine_config_of(&cfg, "ik", &dir, 8192).0.lanes, 4);

        // Unsupported external drafter falls back to 1 lane with the drafter message (not --moe-lanes).
        let mut dspine_own = ModelRunOptions::default();
        dspine_own.draft_model = Some(oracle_dir);
        cfg.per_model = vec![("ik".into(), dspine_own)];
        assert_eq!(
            served_lanes(&cfg, "ik", &spec),
            (1, Some("its drafter has no batched steps yet"))
        );
        assert_eq!(engine_config_of(&cfg, "ik", &dir, 8192).0.lanes, 1);

        // DFlash2 drafter also falls back to 1 lane at Inkling 2 registration (matching loader refusal).
        let dflash_dir = dir.join("dflash-draft");
        std::fs::create_dir_all(&dflash_dir).unwrap();
        std::fs::write(dflash_dir.join("config.json"), "{}").unwrap();
        let mut dflash_own = ModelRunOptions::default();
        dflash_own.draft_model = Some(dflash_dir);
        cfg.per_model = vec![("ik".into(), dflash_own)];
        assert_eq!(
            served_lanes(&cfg, "ik", &spec),
            (1, Some("its drafter has no batched steps yet"))
        );
        assert_eq!(engine_config_of(&cfg, "ik", &dir, 8192).0.lanes, 1);

        // Explicit --moe-lanes <id>=off opt-out disables parallel lanes for Inkling 2 too.
        let mut optout_own = ModelRunOptions::default();
        optout_own.moe_lanes = false;
        cfg.per_model = vec![("ik".into(), optout_own)];
        let (optout_n, optout_why) = served_lanes(&cfg, "ik", &spec);
        assert_eq!(optout_n, 1);
        assert!(optout_why.is_some_and(|w| w.contains("--moe-lanes")));
        assert_eq!(engine_config_of(&cfg, "ik", &dir, 8192).0.lanes, 1);

        // An unrelated DeltaNet verify override (e.g. GAUDIUM_GDN_VERIFY=mme) must not gate Inkling 2 MTP.
        let mut mtp_own_2 = ModelRunOptions::default();
        mtp_own_2.own_mtp = true;
        cfg.per_model = vec![("ik".into(), mtp_own_2)];
        let mut mme_opts = crate::engine::step_opts::StepOpts::default();
        mme_opts.gdn_verify = crate::engine::step_opts::GdnVerify::Mme;
        mme_opts.gdn_verify_asked = true;
        assert_eq!(served_lanes_with_opts(&cfg, "ik", &spec, &mme_opts), (4, None));
    }

    #[test]
    fn live_weight_admin_requires_startup_files_and_rejects_mixed_controls() {
        let h = harness();
        let (code, body) = h.post("/gaudium/patch", r#"{"weights":{"name":"test"}}"#);
        assert_eq!(code, 400, "{body}");
        assert!(body.contains("--allow-runtime-patch"), "{body}");
        assert!(!h.get("/props").1.contains("weight_patch"));
        for body in [
            r#"{"weights":{"name":null},"enabled":true}"#,
            r#"{"weights":{"name":"x","strength":1.01}}"#,
            r#"{"weights":{"name":"x","file":"x"}}"#,
            r#"{"weights":{"name":null,"strength":0}}"#,
            r#"{"weights":{"name":"x","name":"y"}}"#,
        ] {
            assert_eq!(h.post("/gaudium/patch", body).0, 400, "{body}");
        }
        assert_eq!(h.post("/gaudium/patch", r#"{"model":"absent","weights":{"name":null}}"#).0, 404);
    }

    #[test]
    fn model_setup_lists_registered_paths_and_rejects_invalid_switches() {
        let h = harness();
        let (status, data) = h.post("/gaudium/engine", r#"{"action":"setup"}"#);
        assert_eq!(status, 200);
        let json = json::parse_json(&data).unwrap();
        let rows = json.get("profiles").unwrap().as_array().unwrap();
        assert_eq!(rows.len(), h.state.models.len());
        assert_eq!(rows[0].get("id").unwrap().as_str(), Some(h.state.models[0].id.as_str()));
        for request in [
            r#"{"action":"load","model":"unknown-target","disabled_taps":0}"#,
            r#"{"action":"load","disabled_taps":8}"#,
        ] {
            assert_eq!(h.post("/gaudium/engine", request).0, 400);
        }
    }

    #[test]
    fn request_heads_past_the_limits_are_431_and_folded_lines_are_400() {
        let mut h = harness();
        // The exchange itself sends Host, Content-Type and Content-Length.
        Arc::get_mut(&mut h.state).unwrap().cfg.http_head = HeadLimits { bytes: 1024, lines: 8 };
        let fits = "X-A: 1\r\nX-B: 2\r\nX-C: 3\r\nX-D: 4\r\nX-E: 5\r\n";
        assert_eq!(h.exchange_with("GET", "/v1/models", fits, "").0, 200);
        let many = format!("{fits}X-F: 6\r\n");
        let (status, body) = h.exchange_with("GET", "/v1/models", many.as_str(), "");
        assert_eq!(status, 431, "{body}");
        assert!(body.contains("--http-max-headers"), "{body}");
        let long = format!("X-Fill: {}\r\n", "a".repeat(2000));
        let (status, body) = h.exchange_with("GET", "/v1/models", long.as_str(), "");
        assert_eq!(status, 431, "{body}");
        assert!(body.contains("--http-max-header-kb"), "{body}");
        let (status, body) = h.exchange_with("GET", "/v1/models", "X-A: 1\r\n continued\r\n", "");
        assert_eq!(status, 400, "{body}");
        assert!(body.contains("obsolete line folding"), "{body}");
    }

    #[test]
    fn api_key_compare_matches_equality() {
        for (a, b) in [
            ("only-test", "only-test"),
            ("only-tesT", "only-test"),
            ("only-tes", "only-test"),
            ("only-test!", "only-test"),
            ("", "only-test"),
            ("", ""),
            ("x", ""),
        ] {
            assert_eq!(key_matches(a, b), a == b, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn detokenize_refuses_ids_outside_the_vocabulary_with_400() {
        let h = harness();
        let names = h.state.models[0].tokenizer.vocab_size() as u64;
        let (status, body) = h.post("/detokenize", r#"{"tokens":[0,1]}"#);
        assert_eq!(status, 200, "{body}");
        for (ids, needle) in [
            (format!("[0,{names}]"), format!("token id {names} is outside")),
            ("[4294967296]".to_string(), "token id 4294967296 is outside".to_string()),
            ("[-1]".to_string(), "non-negative integer".to_string()),
            ("[1.5]".to_string(), "non-negative integer".to_string()),
        ] {
            let (status, body) = h.post("/detokenize", &format!("{{\"tokens\":{ids}}}"));
            assert_eq!(status, 400, "{ids}: {body}");
            assert!(body.contains(&needle), "{ids}: {body}");
        }
    }

    /// A Qwen3.8 checkpoint offers on the model screen the 1,048,576 positions its card gives with
    /// YaRN, and its stated 262,144 without; a Direct alias of it is held to its owner's limit per lane.
    #[test]
    fn the_context_picker_offers_the_cards_yarn_context_and_a_direct_owners_limit() {
        use crate::engine::rope::RopeScaling;
        let dir = std::env::temp_dir().join(format!("gaudium-ctx-offered-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let config = crate::vision::test_util::QWEN38_27B_CONFIG
            .replacen("\"vocab_size\": 248320,", "\"vocab_size\": 248320, \"max_position_embeddings\": 262144,", 1);
        std::fs::write(dir.join("config.json"), config).unwrap();
        let mut cfg = harness().state.cfg.clone();
        cfg.parallel = 1;
        cfg.max_ctx = KV_CHUNK;
        cfg.models = ["auto", "native", "q38-direct", "q4-direct"]
            .map(|id| ModelSpecEntry { id: id.into(), dir: dir.clone() })
            .to_vec();
        let own = |f: &dyn Fn(&mut ModelRunOptions)| {
            let mut o = ModelRunOptions::default();
            f(&mut o);
            o
        };
        cfg.per_model = vec![
            ("native".into(), own(&|o| o.rope_scaling = RopeScaling::Off)),
            ("q38-direct".into(), own(&|o| o.direct_family = Some(ModelFamily::Qwen35Dense))),
            ("q4-direct".into(), own(&|o| o.direct_family = Some(ModelFamily::Qwen4Moe))),
        ];
        let cap = |id: &str| crate::server::context::cap_of(&cfg, id, crate::server::context::offered(&cfg, id, &dir));
        assert_eq!(cap("auto"), 1_048_576, "the card's YaRN context");
        assert_eq!(cap("native"), 262_144, "the stated positions without YaRN");
        assert_eq!(cap("q38-direct"), 1_048_576, "the Direct Qwen3.8 owner reaches the card's YaRN context");
        assert_eq!(cap("q4-direct"), 1_048_576);
        assert_eq!(crate::server::context::with(&cfg, "auto", 1_048_576).map(|(_, n)| n), Ok(1_048_576));
        assert_eq!(crate::server::context::with(&cfg, "q38-direct", 262_144 + KV_CHUNK).map(|(_, n)| n), Ok(262_144 + KV_CHUNK));
        assert!(crate::server::context::with(&cfg, "q38-direct", 1_048_576 + KV_CHUNK).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A sampler field out of its range is the request's own error on every route: it is told so by name, and
    /// no engine, lane or load sees the request.
    #[test]
    fn a_sampler_field_out_of_range_never_reaches_an_engine() {
        for h in [harness(), lane_harness(2)] {
            h.state.slot.lock().unwrap().engine = None;
            let ask = r#""messages":[{"role":"user","content":"hi"}],"max_tokens":4"#;
            for (path, body, field) in [
                ("/v1/chat/completions", format!(r#"{{{ask},"top_p":1.5}}"#), "top_p"),
                ("/v1/chat/completions", format!(r#"{{{ask},"stream":true,"temperature":1e-40}}"#), "temperature"),
                ("/v1/chat/completions", format!(r#"{{{ask},"min_p":-0.1}}"#), "min_p"),
                ("/v1/chat/completions", format!(r#"{{{ask},"repetition_penalty":0}}"#), "repetition_penalty"),
                ("/v1/completions", r#"{"prompt":"hi","temperature":-0.5}"#.into(), "temperature"),
                ("/v1/completions", r#"{"prompt":"hi","top_k":1e999}"#.into(), "top_k"),
                ("/v1/messages", format!(r#"{{{ask},"top_p":1.01}}"#), "top_p"),
                ("/v1/responses", r#"{"input":"hi","top_p":-1}"#.into(), "top_p"),
            ] {
                let (status, reply) = h.post(path, &body);
                assert_eq!(status, 400, "{path} {body}: {reply}");
                assert!(reply.contains(&format!("'{field}' must be")), "{path} {body}: {reply}");
            }
            assert!(h.prompts.lock().unwrap().is_empty());
        }
    }

    /// What ordinary clients send in these fields is served on every route, however they write "none".
    #[test]
    fn the_ways_clients_leave_a_sampler_field_out_are_served() {
        let h = harness();
        let asked = [
            ("/v1/chat/completions", r#""messages":[{"role":"user","content":"hi"}],"max_tokens":4"#),
            ("/v1/completions", r#""prompt":"hi","max_tokens":4"#),
            ("/v1/messages", r#""messages":[{"role":"user","content":"hi"}],"max_tokens":4"#),
            ("/v1/responses", r#""input":"hi","max_output_tokens":4"#),
        ];
        for (path, ask) in asked {
            for fields in [
                r#""temperature":0,"top_p":1,"top_k":-1,"min_p":0,"seed":-1"#,
                r#""temperature":2.0,"top_p":1.0,"top_k":0,"min_p":0.0,"seed":null"#,
                r#""temperature":1,"top_p":0,"top_k":40.0,"min_p":1,"seed":3.0"#,
                r#""temperature":null,"top_p":null,"top_k":null,"min_p":null,"seed":-1234"#,
            ] {
                h.script("Answer.");
                let (status, reply) = h.post(path, &format!("{{{ask},{fields}}}"));
                assert_eq!(status, 200, "{path} {fields}: {reply}");
            }
        }
        assert_eq!(h.prompts.lock().unwrap().len(), 16);
    }


}
