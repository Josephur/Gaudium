//! NemoChonk HTTP chat, streaming, admission, Rule 8 props, sampler defaults, and vision tests.

use std::path::PathBuf;

pub(super) struct Checkpoint(pub PathBuf);
impl Drop for Checkpoint {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub(super) fn checkpoint(params: &str) -> Checkpoint {
    use crate::engine::nemochonk::spec::{NemoChonkSpec, tests::make_index_json};
    let dir = Checkpoint(std::env::temp_dir().join(crate::observatory::new_id()));
    std::fs::create_dir(&dir.0).unwrap();
    std::fs::write(dir.0.join("params.json"), params).unwrap();
    let spec = NemoChonkSpec::from_params_json(params).unwrap();
    std::fs::write(
        dir.0.join("consolidated.safetensors.index.json"),
        make_index_json(&spec.all_tensors(), None),
    ).unwrap();
    dir
}

#[cfg(test)]
mod cases {
    use super::super::*;

    #[test]
    fn flash_thinking_budget_keeps_both_generations_under_one_card_turn() {
        use crate::engine::nemochonk::cards::{pci::PciAddr, stage_loader::StageFormats, transport::TransportKind};

        let mut h = harness();
        let state = Arc::get_mut(&mut h.state).unwrap();
        let id = state.models[0].id.clone();
        state.host_cache = Some(Arc::new(crate::cache_ram::SharedCache::new(64 << 20, 8 << 20, false, false)));
        state.comparison = Some(direct::Comparison::Aliases([(id.clone(), direct::Route::NemoChonk {
            alias: id,
            h6: "unused".into(),
            profile: None,
            bytes: 2 << 30,
            per_card_bytes: vec![1 << 30; 2],
            per_card_usable: vec![90 << 30; 2],
            formats: StageFormats { v2_experts: true, ..StageFormats::BF16 },
            cards: vec![PciAddr::parse("01:00.0").unwrap(), PciAddr::parse("02:00.0").unwrap()],
            transport: TransportKind::NicWtd,
            defer_reply_export: true,
            options_off: Vec::new(),
        })].into()));

        for (budget, sessions) in [("", 1), (r#","thinking_budget_tokens":4"#, 0)] {
            h.script("one two three four five six seven eight\n</think>\n\nFinished.");
            if !budget.is_empty() {
                h.script("\n\nThe answer.");
            }
            thread::scope(|scope| {
                let held = h.hold_until_dropped(0);
                let body = format!(r#","max_tokens":64{budget}"#);
                let request = &h;
                let reply = scope.spawn(move || request.chat(&body));
                wait_until("the generation holds the card", || h.tier.lock().unwrap().paused);
                assert!(h.state.card_op.try_lock().is_err());
                assert_eq!(h.state.lanes.sessions(), sessions);
                drop(held);
                let (status, response) = reply.join().unwrap();
                assert_eq!(status, 200, "{}", response.dump());
                if !budget.is_empty() {
                    assert_eq!(s(&response, &["choices", "0", "message", "content"]), "The answer.");
                }
            });
            wait_until("the lane session has released the card", || h.state.lanes.sessions() == 0);
        }
    }

    #[test]
    fn nemochonk_engine_serves_http_chat_streaming_sampling_tools_reasoning_json_and_slots() {
        use crate::engine::direct_close::Teardown;
        use crate::engine::nemochonk::block::{LaneStepSlice, TileArgs};
        use crate::engine::nemochonk::cards::pci::parse_pci_list;
        use crate::engine::nemochonk::cards::transport::{
            CardMemoryIo, CardRank, CardSpan, HostMemoryTransport, TransportKind, HBM_BASE,
            HBM_GUARD_BYTES,
        };
        use crate::engine::nemochonk::cards::worker::{
            build_chain_rings, read_open_spec, serve_card_worker, CardStageBackend,
            WorkerHandle, WorkerOpenSpec,
        };
        use crate::engine::nemochonk::runtime::drafter::NullDrafter;
        use crate::engine::nemochonk::runtime::engine::NemoChonkEngine;
        use crate::engine::nemochonk::runtime::scheduler::SchedulerConfig;
        use std::os::unix::net::UnixStream;

        let tekken_json = crate::tokenizer::tekken::tests::synthetic_tekken_json(
            40,
            &crate::tokenizer::tekken::tests::synthetic_nemo_specials(),
            &[],
        );
        let meta = crate::tokenizer::tekken::TekkenMeta::from_json_str(&tekken_json).unwrap();
        let tok = Arc::new(Tokenizer::from_tekken_str(&tekken_json).unwrap());
        let vocab = tok.vocab_size();
        let eos_id = tok.token_id(crate::model_text::mistral_chat::EOS).unwrap();

        // Scripted 4-stage mock NemoChonk cluster emitting real Tekken token IDs + full FP32 logits
        // so every server feature (streaming, reasoning split, tools, JSON grammar, seeded sampling,
        // penalties, logprobs, prefix reuse, /props, /slots) runs through the real NemoChonkEngine.
        struct MockNcIo {
            rx: Arc<Mutex<Vec<u8>>>,
            tx: Arc<Mutex<Vec<u8>>>,
        }
        impl CardMemoryIo for MockNcIo {
            fn read_from_card(&mut self, src: CardSpan, dst: &mut [u8]) -> Result<(), String> {
                let b = self.tx.lock().unwrap();
                dst.copy_from_slice(&b[src.offset as usize..src.offset as usize + src.bytes as usize]);
                Ok(())
            }
            fn write_to_card(&mut self, dst: CardSpan, src: &[u8]) -> Result<(), String> {
                let mut b = self.rx.lock().unwrap();
                b[dst.offset as usize..dst.offset as usize + dst.bytes as usize].copy_from_slice(src);
                Ok(())
            }
        }

        struct ScriptedNcStage {
            rank: usize,
            world_size: usize,
            vocab: usize,
            row_bytes: usize,
            rx: Arc<Mutex<Vec<u8>>>,
            tx: Arc<Mutex<Vec<u8>>>,
            script_queue: Arc<Mutex<VecDeque<Vec<i32>>>>,
            lane_active: Vec<Vec<i32>>,
            lane_step: Vec<usize>,
            eos_id: i32,
        }
        impl ScriptedNcStage {
            fn logits_prefer(&self, target: i32) -> Vec<f32> {
                let mut row = vec![-4.0f32; self.vocab];
                if (target as usize) < self.vocab {
                    row[target as usize] = 8.0;
                }
                // Give a small cluster of valid ASCII bytes moderate scores too so JSON grammar /
                // sampling can select legal tokens cleanly.
                for b in b"{}\"city:Paris0123456789 " {
                    let id = 40 + (*b as usize);
                    if id < self.vocab && id != target as usize {
                        row[id] = 2.0;
                    }
                }
                row
            }
            fn next_tok(&mut self, lane: usize) -> i32 {
                let idx = self.lane_step[lane];
                self.lane_step[lane] += 1;
                self.lane_active[lane].get(idx).copied().unwrap_or(self.eos_id)
            }
        }
        impl CardStageBackend for ScriptedNcStage {
            fn hbm_used_bytes(&self) -> u64 {
                16 << 30
            }
            fn rx_span(&self, rows: u32) -> Result<CardSpan, String> {
                CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + 4096, 0, 0, (rows as usize * self.row_bytes) as u64)
            }
            fn tx_span(&self, rows: u32) -> Result<CardSpan, String> {
                CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + (64 << 20), 1, 0, (rows as usize * self.row_bytes) as u64)
            }
            fn exec_step(&mut self, input_tokens: &[i32], slices: &[LaneStepSlice], _snap: bool) -> Result<Vec<i32>, String> {
                Ok(self.exec_step_with_logits(input_tokens, slices, false, false)?.0)
            }
            fn exec_step_with_logits(
                &mut self,
                input_tokens: &[i32],
                slices: &[LaneStepSlice],
                _snap: bool,
                want_logits: bool,
            ) -> Result<(Vec<i32>, Vec<f32>), String> {
                let s = slices[0];
                let rows = s.row_count as usize;
                let bytes = rows * self.row_bytes;
                if self.rank == 0 {
                    let mut tx = self.tx.lock().unwrap();
                    tx[..bytes].fill(0);
                    for (r, &t) in input_tokens.iter().enumerate() {
                        tx[r * self.row_bytes..r * self.row_bytes + 4].copy_from_slice(&t.to_le_bytes());
                    }
                } else {
                    let rx = self.rx.lock().unwrap();
                    let mut tx = self.tx.lock().unwrap();
                    tx[..bytes].copy_from_slice(&rx[..bytes]);
                }
                if self.rank + 1 == self.world_size {
                    if self.lane_step[s.lane] == 0 {
                        self.lane_step[s.lane] = 1;
                    }
                    let mut tokens = Vec::with_capacity(rows);
                    let mut logits_f32 = Vec::new();
                    for _ in 0..rows {
                        let t = self.next_tok(s.lane);
                        tokens.push(t);
                        if want_logits {
                            logits_f32.extend(self.logits_prefer(t));
                        }
                    }
                    Ok((tokens, logits_f32))
                } else {
                    Ok((Vec::new(), Vec::new()))
                }
            }
            fn exec_tile(&mut self, input_tokens: &[i32], tile: TileArgs) -> Result<Option<i32>, String> {
                Ok(self.exec_tile_with_logits(input_tokens, tile, false)?.0)
            }
            fn exec_tile_with_logits(
                &mut self,
                input_tokens: &[i32],
                tile: TileArgs,
                want_logits: bool,
            ) -> Result<(Option<i32>, Vec<f32>), String> {
                let rows = tile.active_rows as usize;
                let bytes = rows * self.row_bytes;
                if self.rank == 0 {
                    let mut tx = self.tx.lock().unwrap();
                    tx[..bytes].fill(0);
                    for (r, &t) in input_tokens.iter().enumerate() {
                        tx[r * self.row_bytes..r * self.row_bytes + 4].copy_from_slice(&t.to_le_bytes());
                    }
                } else {
                    let rx = self.rx.lock().unwrap();
                    let mut tx = self.tx.lock().unwrap();
                    tx[..bytes].copy_from_slice(&rx[..bytes]);
                }
                if self.rank + 1 == self.world_size {
                    if self.lane_active[tile.lane].is_empty()
                        || self.lane_step[tile.lane] >= self.lane_active[tile.lane].len()
                    {
                        self.lane_active[tile.lane] = self
                            .script_queue
                            .lock()
                            .unwrap()
                            .pop_front()
                            .unwrap_or_else(|| vec![self.eos_id]);
                        self.lane_step[tile.lane] = 0;
                    }
                    // Return the first reply token without advancing `lane_step`, so multi-tile
                    // prompts deliver `active[0]` on the final tile and `active[1..]` on decode steps.
                    let t = self.lane_active[tile.lane]
                        .first()
                        .copied()
                        .unwrap_or(self.eos_id);
                    let logits_f32 = if want_logits { self.logits_prefer(t) } else { Vec::new() };
                    Ok((Some(t), logits_f32))
                } else {
                    Ok((None, Vec::new()))
                }
            }
            fn reset_lane(&mut self, lane: usize) -> Result<(), String> {
                self.lane_active[lane].clear();
                self.lane_step[lane] = 0;
                Ok(())
            }
            fn rollback_lane(&mut self, _lane: usize, _accepted_pos: u64) -> Result<(), String> {
                Ok(())
            }
            fn drain_and_close(&mut self) -> Result<(), String> {
                Ok(())
            }
        }

        let script_queue = Arc::new(Mutex::new(VecDeque::<Vec<i32>>::new()));
        let push_reply = |text: &str| {
            let mut ids = tok.encode(text, true);
            ids.push(eos_id);
            script_queue.lock().unwrap().push_back(ids);
        };

        // Build a 4-card mock CardCluster behind real NemoChonkEngine.
        let addrs = parse_pci_list("43:00.0,44:00.0,19:00.0,1a:00.0").unwrap();
        let n = addrs.len();
        let row_bytes = 256usize;
        let max_slot = row_bytes * 64;
        let (rings, per_rank) = build_chain_rings(n, 2, max_slot).unwrap();
        let mut launched = Vec::with_capacity(n);
        for (rank, ((tx_map, rx_map), pci)) in per_rank.into_iter().zip(addrs).enumerate() {
            let (parent_sock, mut child_sock) = UnixStream::pair().unwrap();
            let spec = WorkerOpenSpec {
                rank,
                world_size: n,
                pci: pci.clone(),
                accel_index: rank as u32,
                module_id: Some(rank as u8),
                block_start: rank * 12,
                block_end: (rank + 1) * 12,
                has_embedding: rank == 0,
                has_vision: false,
                has_final_head: rank + 1 == n,
                has_drafter: false,
                max_ctx: 8192,
                lanes: 2,
                max_step_rows: 1,
                tile_rows: 16,
                border_token_bytes: row_bytes as u64,
                planned_hbm_bytes: 16 << 30,
                transport_kind: TransportKind::HostMemory,
                allow_network_firmware: false,
                ring_slots: 2,
                max_slot_bytes: max_slot,
                kv_format_tag: 0,
                indexer_format_tag: 0,
                vision_max_patches: 0,
                model_dir: PathBuf::from("/model"),
                kernels_dir: PathBuf::from("/kernels"),
            };
            let sq = Arc::clone(&script_queue);
            let handle = std::thread::spawn(move || {
                let open = read_open_spec(&mut child_sock).map_err(|e| e.to_string())?;
                let rx = Arc::new(Mutex::new(vec![0u8; max_slot]));
                let tx = Arc::new(Mutex::new(vec![0u8; max_slot]));
                let io = MockNcIo { rx: Arc::clone(&rx), tx: Arc::clone(&tx) };
                let backend = ScriptedNcStage {
                    rank,
                    world_size: n,
                    vocab,
                    row_bytes,
                    rx,
                    tx,
                    script_queue: sq,
                    lane_active: vec![Vec::new(); 2],
                    lane_step: vec![0; 2],
                    eos_id,
                };
                let tag = open.live_tag("http");
                let t = HostMemoryTransport::new(CardRank(rank), n, Duration::from_secs(5), io, tx_map, rx_map);
                serve_card_worker(&mut child_sock, &open, &tag, backend, t)
            });
            launched.push((spec, parent_sock, WorkerHandle::Thread(Some(handle))));
        }
        let cluster = crate::engine::nemochonk::cards::worker::CardCluster::start_with(
            launched,
            rings,
            Teardown::default(),
            Duration::from_secs(5),
        )
        .unwrap();

        let mut nc_spec = ModelSpec::from_nemochonk_spec(crate::engine::nemochonk::spec::tests::nano_spec_for_tests());
        nc_spec.vocab = vocab as u64;
        nc_spec.eos_token_ids = vec![eos_id];
        let mut scfg = SchedulerConfig::for_cluster(2, 8192, 16, n);
        scfg.eos_id = Some(eos_id);
        scfg.vocab_size = vocab;
        let nc_engine = NemoChonkEngine::new(
            nc_spec.clone(),
            cluster,
            Box::new(NullDrafter),
            scfg,
            [40 << 30, 1 << 30, 1 << 30, 1 << 30, 1 << 30],
        );

        let h = model_harness_edit(
            "nemochonk",
            "{{ messages[0].content }}",
            None,
            None,
            |c| {
                c.parallel = 2;
                c.max_ctx = 16384;
            },
            |m| {
                m.spec = nc_spec.clone();
                m.gen_defaults = crate::server::sampler_defaults_for_model(m.spec.family, None);
                m.format = OutputFormat::mistral_v15();
                m.chat = None;
                m.tekken_meta = Some(meta.clone());
                m.tokenizer = Arc::clone(&tok);
                m.extra_eos_ids = vec![eos_id];
                m.lanes = 2;
                m.max_ctx = 8192;
                m.ctx_budget = crate::server::ctx_budget::CtxBudget { total: 16384, slots: 2 };
            },
        );
        h.state.slot.lock().unwrap().engine = Some(Box::new(nc_engine));

        // 1. /props and /slots (including separate NemoChonk format labels and publisher sampling defaults)
        let (st, props_raw) = h.get("/props");
        assert_eq!(st, 200, "{props_raw}");
        let props = json::parse_json(&props_raw).unwrap();
        assert_eq!(at(&props, &["chat_template_caps", "supports_tools"]).as_bool(), Some(true));
        assert_eq!(at(&props, &["chat_template_caps", "supports_reasoning_effort"]).as_bool(), Some(true));
        assert_eq!(s(&props, &["bos_token"]), "<s>");
        assert_eq!(s(&props, &["eos_token"]), "</s>");
        assert_eq!(at(&props, &["default_generation_settings", "params", "temperature"]).as_f64(), Some(1.0));
        assert_eq!(at(&props, &["default_generation_settings", "params", "top_k"]).as_u64(), Some(0));
        assert_eq!(at(&props, &["default_generation_settings", "params", "top_p"]).as_f64(), Some(1.0));
        assert!(
            (at(&props, &["default_generation_settings", "params", "min_p"]).as_f64().unwrap() - 0.005).abs() < 1e-6
        );
        assert_eq!(s(&props, &["model_desc", "precision", "dense"]), "BF16");
        assert_eq!(s(&props, &["model_desc", "precision", "experts"]), "MXFP4");
        assert_eq!(s(&props, &["model_desc", "precision", "kv"]), "BF16");
        assert_eq!(s(&props, &["model_desc", "precision", "indexer_keys"]), "FP8");
        assert_eq!(s(&props, &["model_desc", "precision", "state"]), "FP32");
        assert_eq!(s(&props, &["model_desc", "precision", "weights"]), "BF16 dense + MXFP4 experts");
        assert_eq!(s(&props, &["model_desc", "precision", "formats", "recurrent"]), "bf16");
        assert_eq!(s(&props, &["model_desc", "precision", "formats", "target-head"]), "bf16");
        let levels: Vec<&str> = at(&props, &["chat_template_caps", "reasoning_effort_levels"])
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(levels, ["low", "high", "max"]);
        // no level "none": it always reasons, and a request to go without is refused
        assert_eq!(at(&props, &["chat_template_caps", "supports_thinking_off"]).as_bool(), Some(false));
        let (st, why) = h.chat(",\"chat_template_kwargs\":{\"enable_thinking\":false}");
        assert_eq!(st, 400, "{why:?}");
        let (st, slots_raw) = h.get("/slots");
        assert_eq!(st, 200, "{slots_raw}");
        let slots = json::parse_json(&slots_raw).unwrap();
        assert_eq!(s(&slots, &["0", "kv_cache"]), "bf16");
        assert_eq!(s(&slots, &["0", "precision"]), "bf16+mxfp4");
        assert_eq!(s(&slots, &["0", "dense"]), "bf16");
        assert_eq!(s(&slots, &["0", "experts"]), "mxfp4");
        assert_eq!(s(&slots, &["0", "indexer_keys"]), "fp8");
        assert_eq!(s(&slots, &["0", "recurrent_state"]), "fp32");
        assert_eq!(s(&slots, &["0", "formats", "dense+shared"]), "bf16");
        assert_eq!(at(&slots, &["0", "params", "temperature"]).as_f64(), Some(1.0));
        assert_eq!(at(&slots, &["0", "params", "top_k"]).as_u64(), Some(0));
        assert_eq!(at(&slots, &["0", "params", "top_p"]).as_f64(), Some(1.0));
        assert!((at(&slots, &["0", "params", "min_p"]).as_f64().unwrap() - 0.005).abs() < 1e-6);

        // 2. Non-streaming chat with reasoning split ([THINK]...[/THINK]) and reasoning_effort="high"
        push_reply("[THINK]step[/THINK]Paris.");
        let (st, body) = h.post(
            "/v1/chat/completions",
            r#"{"model":"nemochonk","messages":[{"role":"user","content":"Capital?"}],"temperature":0,"reasoning_effort":"high","max_tokens":64}"#,
        );
        assert_eq!(st, 200, "{body}");
        let v = json::parse_json(&body).unwrap();
        assert_eq!(s(&v, &["choices", "0", "message", "reasoning_content"]), "step");
        assert_eq!(s(&v, &["choices", "0", "message", "content"]), "Paris.");

        // 3. Streaming SSE chat
        push_reply("[THINK]ok[/THINK]1,2,3");
        let (st, sse) = h.post(
            "/v1/chat/completions",
            r#"{"model":"nemochonk","messages":[{"role":"user","content":"Count"}],"temperature":0,"stream":true,"reasoning_effort":"low","max_tokens":64}"#,
        );
        assert_eq!(st, 200, "{sse}");
        assert!(sse.contains("data: [DONE]"), "{sse}");
        assert!(sse.contains("1,2,3") || sse.contains("\"content\":\"1"), "{sse}");

        // 4. Tool call parsing through shared Mistral v15 parser
        push_reply(r#"[TOOL_CALLS]get_weather[ARGS]{"city":"Paris"}"#);
        let (st, tb) = h.post(
            "/v1/chat/completions",
            &format!(r#"{{"model":"nemochonk","messages":[{{"role":"user","content":"Weather?"}}],"temperature":0,"reasoning_effort":"low","max_tokens":64,{TOOLS}}}"#),
        );
        assert_eq!(st, 200, "{tb}");
        let tv = json::parse_json(&tb).unwrap();
        assert_eq!(s(&tv, &["choices", "0", "finish_reason"]), "tool_calls");
        assert_eq!(s(&tv, &["choices", "0", "message", "tool_calls", "0", "function", "name"]), "get_weather");

        // A required call without a name: the reply starts at the name, never with reasoning
        push_reply(r#"get_weather[ARGS]{"city":"Paris"}"#);
        let (st, rb) = h.post(
            "/v1/chat/completions",
            &format!(r#"{{"model":"nemochonk","messages":[{{"role":"user","content":"Paris"}}],"temperature":0,"reasoning_effort":"low","max_tokens":64,"tool_choice":"required",{TOOLS}}}"#),
        );
        assert_eq!(st, 200, "{rb}");
        let rv = json::parse_json(&rb).unwrap();
        assert_eq!(s(&rv, &["choices", "0", "finish_reason"]), "tool_calls");
        assert_eq!(s(&rv, &["choices", "0", "message", "tool_calls", "0", "function", "name"]), "get_weather");

        // 5. Seeded sampling + penalties + logprobs from BF16 logits
        push_reply("Paris.");
        let (st, sb) = h.post(
            "/v1/chat/completions",
            r#"{"model":"nemochonk","messages":[{"role":"user","content":"Say Paris"}],"temperature":0.7,"seed":42,"presence_penalty":0.5,"logprobs":true,"top_logprobs":2,"reasoning_effort":"low","max_tokens":16}"#,
        );
        assert_eq!(st, 200, "{sb}");
        let sv = json::parse_json(&sb).unwrap();
        let lp = at(&sv, &["choices", "0", "logprobs", "content"]).as_array().unwrap();
        assert!(!lp.is_empty(), "expected logprobs from host BF16 logits readout: {sb}");

        // 6. Constrained JSON schema output via host BF16 logits
        push_reply(r#"{"city":"Paris"}"#);
        let (st, jb) = h.post(
            "/v1/chat/completions",
            r#"{"model":"nemochonk","messages":[{"role":"user","content":"JSON"}],"temperature":0,"reasoning_effort":"low","max_tokens":32,"response_format":{"type":"json_schema","json_schema":{"name":"c","strict":true,"schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}}}"#,
        );
        assert_eq!(st, 200, "{jb}");
        let jv = json::parse_json(&jb).unwrap();
        let content = s(&jv, &["choices", "0", "message", "content"]);
        let parsed = json::parse_json(content).expect("constrained output must be valid JSON");
        assert_eq!(parsed.get("city").and_then(|x| x.as_str()), Some("Paris"));

        // 7. Invalid reasoning_effort returns 400 cleanly
        let (st, bad) = h.post(
            "/v1/chat/completions",
            r#"{"model":"nemochonk","messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"medium"}"#,
        );
        assert_eq!(st, 400, "{bad}");
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn nemochonk_two_aliases_share_checkpoint_but_keep_their_own_load_and_props() {
        use crate::engine::nemochonk::spec::tests::{FLASH_PARAMS, NANO_PARAMS};
        use crate::server::ctx_budget::CtxBudget;
        use crate::decisions::KvDtype::{KvBf16, KvFp8};

        for (params, cards) in [(NANO_PARAMS, "01:00.0"), (FLASH_PARAMS, "01:00.0,02:00.0,03:00.0,04:00.0")] {
            let dir = super::checkpoint(params);
            let h6 = dir.0.join("h6");
            std::fs::write(&h6, []).unwrap();
            let mut h = two_model_harness();
            let state = Arc::get_mut(&mut h.state).unwrap();
            let ids: Vec<_> = state.models.iter().map(|m| m.id.clone()).collect();
            let aliases = direct::DirectAliases { ids: &ids, h6, profile: None };
            let cfg = &mut state.cfg;
            cfg.mock_engine = Some(1.0);
            cfg.vision = true;
            cfg.vision_max_patches = 64;
            cfg.vision_max_tokens = 16;
            cfg.models.clear();
            cfg.per_model.clear();
            for (id, parallel, kv) in [(&ids[0], 4, KvBf16), (&ids[1], 8, KvFp8)] {
                cfg.models.push(ModelSpecEntry { id: id.clone(), dir: dir.0.clone() });
                cfg.per_model.push((id.clone(), ModelRunOptions {
                    parallel: Some(parallel),
                    max_ctx: Some(131_072),
                    cards: Some(cards.into()),
                    kv_dtype: Some(kv),
                    vision_patches: (id == &ids[1]).then_some(0),
                    ..Default::default()
                }));
            }
            direct::prepare(cfg, [None, None, None, None, None, Some(&aliases)]).unwrap();
            let routes = direct::routes_of(cfg, [None, None, None, None, None, Some(aliases)], None, None, false).unwrap();
            for (i, model) in state.models.iter_mut().enumerate() {
                match &routes[&model.id] {
                    direct::Route::NemoChonk { alias, .. } => assert_eq!(alias, &model.id),
                    direct::Route::Refused(reason) => panic!("{reason}"),
                    _ => panic!("wrong direct route"),
                }
                model.dir = dir.0.clone();
                model.text = ModelText::open(&dir.0).unwrap();
                model.spec = model.text.spec().unwrap();
                assert_eq!(model.spec.family, ModelFamily::NemoChonk);
                model.ctx_budget = CtxBudget::of(cfg, &model.id);
                model.max_ctx = model.ctx_budget.per_slot().unwrap();
                let (load, _) = engine_config_of(cfg, &model.id, &model.dir, model.max_ctx);
                assert_eq!(load.model_dir, dir.0);
                assert_eq!(load.lanes, [4, 8][i]);
                assert_eq!(load.max_ctx, [32_768, 16_384][i]);
                assert_eq!(load.kv_dtype, [KvBf16, KvFp8][i]);
                assert_eq!(load.cards.as_deref(), Some(cards));
                model.vision = vision_serve_of(cfg, &model.id, &model.dir, model.max_ctx).unwrap();
                assert_eq!(load.vision_max_patches, [64, 0][i]);
                assert_eq!(model.vision.is_some(), i == 0);
                assert!(load.spec.is_some());
                model.lanes = load.lanes as usize;
            }
            for i in [1, 0, 1] {
                let (status, body) = h.get(&format!("/props?model={}", ids[i]));
                assert_eq!(status, 200, "{body}");
                let props = json::parse_json(&body).unwrap();
                assert_eq!(s(&props, &["model_desc", "precision", "kv"]), ["BF16", "FP8"][i]);
            }
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn nemochonk_admission_checks_lanes_context_vision_and_clear_errors() {
        let mut cfg = harness().state.cfg.clone();
        cfg.models.push(ModelSpecEntry { id: "nc".into(), dir: PathBuf::from("missing") });
        let aliases = direct::DirectAliases { ids: &["nc".to_string()], h6: PathBuf::from("h6"), profile: None };

        // 1..=16 lanes admitted by prepare
        for lanes in [1u64, 4, 8, 9, 16] {
            let mut c = cfg.clone();
            c.parallel = lanes;
            direct::prepare(&mut c, [None, None, None, None, None, Some(&aliases)]).unwrap();
            let own = &c.per_model.iter().find(|(k, _)| k == "nc").unwrap().1;
            assert_eq!(own.direct_family, Some(ModelFamily::NemoChonk));
        }

        // 0 and 17 lanes refused with a clear message before opening any card
        for bad_lanes in [0u64, 17] {
            let mut c = cfg.clone();
            c.parallel = bad_lanes;
            let err = direct::prepare(&mut c, [None, None, None, None, None, Some(&aliases)]).unwrap_err();
            assert!(err.contains("1 to 16 lanes"), "unexpected err: {err}");
        }

        // Host vision and embedding/PLE options refused cleanly
        let mut global = cfg.clone();
        global.vision = true;
        global.vision_host = true;
        let err = direct::prepare(&mut global, [None, None, None, None, None, Some(&aliases)]).unwrap_err();
        assert!(err.contains("card alone"), "{err}");

        let mut c_host_vis = cfg.clone();
        c_host_vis.per_model.push((
            "nc".into(),
            ModelRunOptions {
                vision_patches: Some(4096),
                vision_device: Some(crate::decisions::VisDevice::VisHost),
                ..Default::default()
            },
        ));
        let err = direct::prepare(&mut c_host_vis, [None, None, None, None, None, Some(&aliases)]).unwrap_err();
        assert!(err.contains("card alone"), "unexpected err: {err}");

        let mut c_emb = cfg.clone();
        c_emb.per_model.push((
            "nc".into(),
            ModelRunOptions { embed_batch: Some(8), ..Default::default() },
        ));
        let err = direct::prepare(&mut c_emb, [None, None, None, None, None, Some(&aliases)]).unwrap_err();
        assert!(err.contains("no DFusion seed, PLE, or embedding"), "unexpected err: {err}");

        // Both --kv-cache bf16 (default) and --kv-cache fp8 are admitted pre-open with accurate HBM
        // planning (FP8 K/V uses strictly less HBM than BF16 K/V); unsupported mixed/4-bit modes refuse.
        let mut c_bf16 = cfg.clone();
        c_bf16.per_model.push((
            "nc".into(),
            ModelRunOptions { kv_dtype: Some(crate::decisions::KvDtype::KvBf16), ..Default::default() },
        ));
        direct::prepare(&mut c_bf16, [None, None, None, None, None, Some(&aliases)]).unwrap();
        let mut c_fp8 = cfg.clone();
        c_fp8.per_model.push((
            "nc".into(),
            ModelRunOptions { kv_dtype: Some(crate::decisions::KvDtype::KvFp8), ..Default::default() },
        ));
        direct::prepare(&mut c_fp8, [None, None, None, None, None, Some(&aliases)]).unwrap();

        // Every word of --precision that a Direct NemoChonk load runs is admitted; lossless packed
        // weights and an output layer with exact row scales, which it has not, are refused while the options are read.
        {
            use crate::engine::fp8_graph::WeightPrecision as P;
            for word in [P::Auto, P::Bf16, P::HybridMoeFp8, P::Fp8, P::Fp8All] {
                let mut c = cfg.clone();
                c.per_model.push(("nc".into(), ModelRunOptions { precision: Some(word), ..Default::default() }));
                direct::prepare(&mut c, [None, None, None, None, None, Some(&aliases)]).unwrap();
            }
            let mut c = cfg.clone();
            c.per_model.push(("nc".into(), ModelRunOptions { precision: Some(P::Lbf16), ..Default::default() }));
            let err = direct::prepare(&mut c, [None, None, None, None, None, Some(&aliases)]).unwrap_err();
            assert!(err.contains("--precision lbf16"), "unexpected err: {err}");
            // (the output layer runs in BF16 or FP8, with one kind of row scales)
            use crate::engine::lm_head::LmHeadPrecision as Head;
            for (head, runs) in [(Head::Bf16, true), (Head::Fp8, true), (Head::Fp8Amax, false)] {
                let mut c = cfg.clone();
                c.per_model.push(("nc".into(), ModelRunOptions { precision: Some(P::Fp8), lm_head: Some(head), ..Default::default() }));
                let got = direct::prepare(&mut c, [None, None, None, None, None, Some(&aliases)]);
                assert_eq!(got.is_ok(), runs, "{head:?}: {got:?}");
                assert!(got.err().is_none_or(|e| e.contains("--lm-head")), "{head:?}");
            }
        }

        let mut c_mixed = cfg.clone();
        c_mixed.per_model.push((
            "nc".into(),
            ModelRunOptions { kv_fp8_values: Some(true), ..Default::default() },
        ));
        let err = direct::prepare(&mut c_mixed, [None, None, None, None, None, Some(&aliases)]).unwrap_err();
        assert!(err.contains("--kv-cache bf16"), "unexpected err: {err}");

        let mut c_k8v4 = cfg.clone();
        c_k8v4.per_model.push((
            "nc".into(),
            ModelRunOptions { kv_dtype: Some(crate::decisions::KvDtype::KvK8v4), ..Default::default() },
        ));
        let err = direct::prepare(&mut c_k8v4, [None, None, None, None, None, Some(&aliases)]).unwrap_err();
        assert!(err.contains("--kv-cache bf16"), "unexpected err: {err}");

        // Selectable --indexer-cache fp8 (default) and bf16 admitted pre-open with exact HBM scaling;
        // invalid indexer formats and non-NemoChonk aliases refuse pre-open.
        for idx in [crate::decisions::KvDtype::KvFp8, crate::decisions::KvDtype::KvBf16] {
            let mut c_idx = cfg.clone();
            c_idx.per_model.push((
                "nc".into(),
                ModelRunOptions { indexer_kv_dtype: Some(idx), ..Default::default() },
            ));
            direct::prepare(&mut c_idx, [None, None, None, None, None, Some(&aliases)]).unwrap();
        }
        let mut c_idx_bad = cfg.clone();
        c_idx_bad.per_model.push((
            "nc".into(),
            ModelRunOptions {
                indexer_kv_dtype: Some(crate::decisions::KvDtype::KvK8v4),
                ..Default::default()
            },
        ));
        let err = direct::prepare(&mut c_idx_bad, [None, None, None, None, None, Some(&aliases)]).unwrap_err();
        assert!(err.contains("--indexer-cache"), "unexpected err: {err}");
        let nc_spec = crate::engine::nemochonk::spec::tests::nano_spec_for_tests();
        let tr = crate::engine::nemochonk::cards::transport::TransportConfig::default();
        let bud = || {
            Some(vec![crate::engine::nemochonk::cards::placement::CardBudget::test_hl225(
                crate::engine::nemochonk::cards::pci::PciAddr::parse("fe:00.0").unwrap(),
            )])
        };
        let plan_fp8 = crate::engine::nemochonk::runtime::engine::plan_from_spec_with_formats(
            &nc_spec,
            "fe:00.0",
            8192,
            1,
            256,
            false,
            crate::engine::nemochonk::runtime::drafter::DrafterKind::None,
            None,
            Some(crate::engine::nemochonk::spec::IndexerCacheFormat::Fp8Group128),
            &tr,
            bud(),
        )
        .unwrap();
        let plan_bf16 = crate::engine::nemochonk::runtime::engine::plan_from_spec_with_formats(
            &nc_spec,
            "fe:00.0",
            8192,
            1,
            256,
            false,
            crate::engine::nemochonk::runtime::drafter::DrafterKind::None,
            None,
            Some(crate::engine::nemochonk::spec::IndexerCacheFormat::Bf16),
            &tr,
            bud(),
        )
        .unwrap();
        assert!(
            plan_bf16.ledger[1] > plan_fp8.ledger[1],
            "BF16 indexer keys should reserve strictly more KV/indexer HBM than FP8: bf16={} fp8={}",
            plan_bf16.ledger[1],
            plan_fp8.ledger[1]
        );
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn nemochonk_rule8_props_reports_disabled_nic_features_for_network_and_keeps_single_card() {
        use crate::engine::multi_card::transport::TransportKind;
        use crate::engine::multi_card::nic_policy::{
            check_nic_core_features, FeatureAsk, NicCoreFeature, NicCoreFeatureRequest,
        };

        // 1. Every NIC-core feature on 2 networked cards: explicit ask refused pre-open; server-wide default
        //    disabled and reported cleanly through /props `options_off` + `insight` (`decided: true`).
        let mut all_default = NicCoreFeatureRequest::default();
        for f in NicCoreFeature::ALL {
            let err = check_nic_core_features(
                2, TransportKind::NicWtd,
                "flash-2c",
                &NicCoreFeatureRequest::default().with_feature(f, FeatureAsk::ExplicitForModel),
            )
            .unwrap_err();
            assert!(err.contains(f.flag()), "expected {} in refusal: {err}", f.flag());
            // Single-card model keeps the exact same feature unchanged.
            let dec1 = check_nic_core_features(
                1, TransportKind::SingleCard,
                "nano-1c",
                &NicCoreFeatureRequest::default().with_feature(f, FeatureAsk::ExplicitForModel),
            )
            .unwrap();
            assert!(dec1.nic_cores_available_for_tools && dec1.options_off.is_empty());
            all_default = all_default.with_feature(f, FeatureAsk::ServerDefault);
        }
        let dec2 = check_nic_core_features(2, TransportKind::NicWtd, "flash-2c", &all_default).unwrap();
        assert!(!dec2.nic_cores_available_for_tools);
        assert_eq!(dec2.options_off.len(), NicCoreFeature::ALL.len());

        // 2. Verify `/props` surfaces pre-open Rule 8 `options_off` from `Route::NemoChonk` on a
        //    2-card model (before load!) while keeping 1-card Nano untouched.
        let mut routes = std::collections::BTreeMap::new();
        let formats = crate::engine::nemochonk::cards::stage_loader::StageFormats::BF16;
        routes.insert(
            "flash2".to_string(),
            direct::Route::NemoChonk {
                formats,
                alias: "nc".into(),
                h6: PathBuf::from("h6"),
                profile: None,
                bytes: 60 << 30,
                per_card_bytes: vec![60 << 30, 60 << 30],
                per_card_usable: vec![96 << 30, 96 << 30],
                cards: vec![
                    crate::engine::nemochonk::cards::pci::PciAddr::parse("01:00.0").unwrap(),
                    crate::engine::nemochonk::cards::pci::PciAddr::parse("02:00.0").unwrap(),
                ],
                transport: crate::engine::nemochonk::cards::transport::TransportKind::NicWtd,
                defer_reply_export: false,
                options_off: dec2.options_off.clone(),
            },
        );
        let h = model_harness_edit("flash2", "{{ messages[0].content }}", None, None, |_| {}, |_| {});
        // Attach the pre-open Route::NemoChonk directly via `options_off` check through `props_member`.
        let member = crate::engine::option_support::props_member(Some(&dec2.options_off));
        for expected in [
            "--observatory",
            "--direct-nic",
        ] {
            assert!(member.contains(expected), "options_off missing {expected}: {member}");
        }
        let comp = direct::Comparison::Aliases(routes);
        assert_eq!(comp.options_off("flash2").map(|v| v.len()), Some(NicCoreFeature::ALL.len()));
        assert!(comp.options_off("nano1").is_none());
        assert_eq!(comp.nemo_formats("flash2"), Some(formats));
        assert!(comp.nemo_formats("nano1").is_none());
        // it reports no drafts, so the server offers no ghost drafts for it
        assert!(!comp.preview_worker("flash2") && !comp.preview_worker("nano1"));
        let _ = h;
    }

    #[test]
    fn props_slots_and_omitted_request_fields_use_model_sampler_defaults_including_min_p() {
        // 1. Standard non-NemoChonk fallback model keeps historical defaults (0.7 / 20 / 0.8 / 0.0).
        let h_std = harness();
        let (st, props_raw) = h_std.get("/props");
        assert_eq!(st, 200);
        let props = json::parse_json(&props_raw).unwrap();
        assert!((at(&props, &["default_generation_settings", "params", "temperature"]).as_f64().unwrap() - 0.7).abs() < 1e-6);
        assert_eq!(at(&props, &["default_generation_settings", "params", "top_k"]).as_u64(), Some(20));
        assert!((at(&props, &["default_generation_settings", "params", "top_p"]).as_f64().unwrap() - 0.8).abs() < 1e-6);
        assert_eq!(at(&props, &["default_generation_settings", "params", "min_p"]).as_f64(), Some(0.0));
        let (st, slots_raw) = h_std.get("/slots");
        assert_eq!(st, 200);
        let slots = json::parse_json(&slots_raw).unwrap();
        assert!((at(&slots, &["0", "params", "temperature"]).as_f64().unwrap() - 0.7).abs() < 1e-6);
        assert_eq!(at(&slots, &["0", "params", "top_k"]).as_u64(), Some(20));
        assert!((at(&slots, &["0", "params", "top_p"]).as_f64().unwrap() - 0.8).abs() < 1e-6);
        assert_eq!(at(&slots, &["0", "params", "min_p"]).as_f64(), Some(0.0));

        // 2. Request omitting all sampling fields on NemoChonk receives (1.0, 0, 1.0, 0.005);
        //    explicit request fields override any subset cleanly.
        let mut h_nc = harness();
        {
            let st = Arc::get_mut(&mut h_nc.state).unwrap();
            st.models[0].spec.family = ModelFamily::NemoChonk;
            st.models[0].gen_defaults = crate::server::sampler_defaults_for_model(ModelFamily::NemoChonk, None);
        }
        h_nc.script("{sampler}");
        let (st, body) = h_nc.chat("");
        assert_eq!(st, 200, "{}", body.dump());
        assert_eq!(
            s(&body, &["choices", "0", "message", "reasoning_content"]),
            "T=1 k=0 p=1 mp=0.005"
        );

        h_nc.script("{sampler}");
        let (st, body2) = h_nc.chat(r#","temperature":0.2,"min_p":0.0,"top_k":40"#);
        assert_eq!(st, 200, "{}", body2.dump());
        assert_eq!(
            s(&body2, &["choices", "0", "message", "reasoning_content"]),
            "T=0.2 k=40 p=1 mp=0"
        );

        // Omitted / "default" gaudium_method leaves the number of drafts to the engine (paced via the shared
        // LanePace); an explicit numeric gaudium_method ("3") names that many on NemoChonk.
        {
            let mut facts = h_nc.state.run_facts(0);
            facts.from_engine = true;
            facts.drafter = Some(crate::server::readout::DrafterFacts {
                kind: "mtp".into(),
                draft_k: vec![3],
                samples: true,
                tree: None,
                matrix: None,
                checkpoint: None,
            });
            h_nc.state.slot.lock().unwrap().facts = Some(facts);
        }
        h_nc.script("{draft_tokens}");
        let (st, body3) = h_nc.chat("");
        assert_eq!(st, 200, "{}", body3.dump());
        assert_eq!(s(&body3, &["choices", "0", "message", "reasoning_content"]), "auto");
        h_nc.script("{draft_tokens}");
        let (st, body3d) = h_nc.chat(r#","gaudium_method":"default""#);
        assert_eq!(st, 200, "{}", body3d.dump());
        assert_eq!(s(&body3d, &["choices", "0", "message", "reasoning_content"]), "auto");
        h_nc.script("{draft_tokens}");
        let (st, body4) = h_nc.chat(r#","gaudium_method":"3""#);
        assert_eq!(st, 200, "{}", body4.dump());
        assert_eq!(s(&body4, &["choices", "0", "message", "reasoning_content"]), "3");
        // Exercise the complete streaming request used for concurrent MTP vs K=0 comparisons.
        for method in ["0", "3"] {
            for temperature in [0.0, 0.7] {
                h_nc.script("answer");
                let payload = format!(r#"{{
                    "model":"tags","messages":[{{"role":"user","content":"Hello"}}],
                    "temperature":{temperature},"seed":42,"max_tokens":16,
                    "gaudium_method":"{method}","reasoning_effort":"low",
                    "cache_prompt":false,"gaudium_return_tokens":true,
                    "stream":true,"stream_options":{{"include_usage":true}}
                }}"#);
                let (status, body) = h_nc.post("/v1/chat/completions", &payload);
                assert_eq!(status, 200, "{body}");
                let (data, _) = body.split_once("data: [DONE]").expect("complete stream");
                let chunks = sse_events(data.as_bytes());
                let last = chunks.last().unwrap();
                assert!(at(last, &["gaudium", "tokens"]).as_array().is_some_and(|t| !t.is_empty()), "{body}");
            }
        }
    }

    /// `/props` and `/slots` say every part of a NemoChonk alias in the format its `--precision`
    /// loads: the words of a BF16 load where nothing was asked, and never FP8 for a part that stays BF16.
    #[test]
    fn nemochonk_props_and_slots_say_the_formats_of_the_precision() {
        use crate::engine::fp8_graph::WeightPrecision as P;
        let nano = ModelSpec::from_nemochonk_spec(crate::engine::nemochonk::spec::tests::nano_spec_for_tests());
        let said = |precision: Option<P>| {
            let h = model_harness_edit(
                "nemochonk",
                "{{ messages[0].content }}",
                None,
                None,
                |c| c.per_model.push(("nemochonk".into(), ModelRunOptions { precision, ..Default::default() })),
                |m| m.spec = nano.clone(),
            );
            let (st, props) = h.get("/props");
            assert_eq!(st, 200, "{props}");
            let (st, slots) = h.get("/slots");
            assert_eq!(st, 200, "{slots}");
            (json::parse_json(&props).unwrap(), json::parse_json(&slots).unwrap(), props)
        };
        let part = |v: &JsonValue, name: &str| s(v, &["model_desc", "precision", "formats", name]).to_string();

        for word in [None, Some(P::Auto), Some(P::Bf16)] {
            let (props, slots, _) = said(word);
            assert_eq!(s(&props, &["model_desc", "precision", "weights"]), "BF16 dense + MXFP4 experts");
            assert_eq!(s(&props, &["model_desc", "precision", "dense"]), "BF16");
            assert_eq!(s(&props, &["model_desc", "precision", "experts"]), "MXFP4");
            for name in ["dense+shared", "draft-head", "recurrent", "attention", "latent", "router", "target-head", "drafter-layers"] {
                assert_eq!(part(&props, name), "bf16", "{word:?} {name}");
            }
            assert_eq!((part(&props, "experts"), part(&props, "drafter-experts")), ("file".into(), "file".into()));
            assert_eq!(s(&slots, &["0", "precision"]), "bf16+mxfp4");
            assert_eq!((s(&slots, &["0", "dense"]), s(&slots, &["0", "experts"])), ("bf16", "mxfp4"));
        }

        let (props, slots, _) = said(Some(P::HybridMoeFp8));
        assert_eq!(s(&props, &["model_desc", "precision", "weights"]), "BF16 dense + FP8 experts");
        assert_eq!((part(&props, "experts"), part(&props, "dense+shared"), part(&props, "recurrent")), ("fp8-v2".into(), "bf16".into(), "bf16".into()));
        assert_eq!(part(&props, "draft-head"), "bf16");
        assert_eq!(s(&slots, &["0", "precision"]), "bf16+fp8");
        assert_eq!((s(&slots, &["0", "dense"]), s(&slots, &["0", "experts"])), ("bf16", "fp8"));

        for word in [P::Fp8, P::Fp8All] {
            let (props, slots, _) = said(Some(word));
            assert_eq!(s(&props, &["model_desc", "precision", "weights"]), "FP8 dense + FP8 experts + FP8 recurrent mixers");
            assert_eq!((s(&props, &["model_desc", "precision", "dense"]), s(&props, &["model_desc", "precision", "experts"])), ("FP8", "FP8"));
            assert_eq!((part(&props, "experts"), part(&props, "dense+shared"), part(&props, "recurrent")), ("fp8-v2".into(), "fp8".into(), "fp8".into()));
            assert_eq!(part(&props, "draft-head"), "bf16");
            // what this word leaves in BF16 is never called FP8
            for name in ["attention", "latent", "router", "target-head", "drafter-layers"] {
                assert_eq!(part(&props, name), "bf16", "{word:?} {name}");
            }
            assert_eq!(s(&slots, &["0", "precision"]), "fp8+fp8");
            assert_eq!((s(&slots, &["0", "dense"]), s(&slots, &["0", "experts"])), ("fp8", "fp8"));
            assert_eq!(s(&slots, &["0", "formats", "recurrent"]), "fp8");
            assert_eq!(s(&slots, &["0", "formats", "target-head"]), "bf16");
        }

        // A word the load refuses at its start names no parts: nothing is said to run in it.
        let (props, slots, raw) = said(Some(P::Lbf16));
        assert!(!raw.contains("\"formats\""), "{raw}");
        assert_eq!(s(&props, &["model_desc", "precision", "weights"]), "BF16 dense + MXFP4 experts");
        assert_eq!(s(&slots, &["0", "precision"]), "bf16+mxfp4");
    }

    #[test]
    fn nemochonk_http_vision_encodes_png_exif_multi_image_kept_cache_and_prefix_isolation() {
        use crate::engine::direct_close::Teardown;
        use crate::engine::nemochonk::block::{LaneStepSlice, TileArgs};
        use crate::engine::nemochonk::cards::pci::parse_pci_list;
        use crate::engine::nemochonk::cards::transport::{
            CardMemoryIo, CardRank, CardSpan, HostMemoryTransport, TransportKind, HBM_BASE,
            HBM_GUARD_BYTES,
        };
        use crate::engine::nemochonk::cards::worker::{
            build_chain_rings, read_open_spec, serve_card_worker, CardStageBackend, WorkerHandle,
            WorkerOpenSpec,
        };
        use crate::engine::nemochonk::runtime::drafter::NullDrafter;
        use crate::engine::nemochonk::runtime::engine::NemoChonkEngine;
        use crate::engine::nemochonk::runtime::scheduler::SchedulerConfig;
        use crate::engine::qwen3::Qwen3Config;
        use crate::tokenizer::tekken::TekkenMeta;
        use crate::vision::media::VisionServe;
        use crate::vision::PreparedImage;
        use std::os::unix::net::UnixStream;
        use std::path::PathBuf;
        use std::time::Duration;

        // Minimal valid uncompressed RGB8 PNG builder with optional EXIF orientation chunk.
        fn build_png(w: u32, h: u32, rgb: [u8; 3], exif_orientation: Option<u16>) -> Vec<u8> {
            fn crc32(data: &[u8]) -> u32 {
                let mut c = 0xffff_ffffu32;
                for &b in data {
                    c ^= u32::from(b);
                    for _ in 0..8 {
                        c = if c & 1 != 0 { (c >> 1) ^ 0xedb8_8320 } else { c >> 1 };
                    }
                }
                !c
            }
            fn chunk(out: &mut Vec<u8>, ty: &[u8; 4], data: &[u8]) {
                out.extend_from_slice(&(data.len() as u32).to_be_bytes());
                let start = out.len();
                out.extend_from_slice(ty);
                out.extend_from_slice(data);
                let crc = crc32(&out[start..]);
                out.extend_from_slice(&crc.to_be_bytes());
            }
            let mut out = Vec::new();
            out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
            let mut ihdr = Vec::new();
            ihdr.extend_from_slice(&w.to_be_bytes());
            ihdr.extend_from_slice(&h.to_be_bytes());
            ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
            chunk(&mut out, b"IHDR", &ihdr);
            if let Some(orient) = exif_orientation {
                let mut exif: [u8; 26] = [
                    b'M', b'M', 0, 42, 0, 0, 0, 8,
                    0, 1,
                    0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, 0, 0, 0,
                    0, 0, 0, 0,
                ];
                exif[18..20].copy_from_slice(&orient.to_be_bytes());
                chunk(&mut out, b"eXIf", &exif);
            }
            let mut raw = Vec::with_capacity((h as usize) * (1 + (w as usize) * 3));
            for _ in 0..h {
                raw.push(0);
                for _ in 0..w {
                    raw.extend_from_slice(&rgb);
                }
            }
            let mut zlib = vec![0x78u8, 0x01];
            let mut off = 0usize;
            while off < raw.len() {
                let take = (raw.len() - off).min(65535);
                zlib.push(u8::from(off + take == raw.len()));
                let len = take as u16;
                zlib.extend_from_slice(&len.to_le_bytes());
                zlib.extend_from_slice(&(!len).to_le_bytes());
                zlib.extend_from_slice(&raw[off..off + take]);
                off += take;
            }
            let (mut s1, mut s2) = (1u32, 0u32);
            for &b in &raw {
                s1 = (s1 + u32::from(b)) % 65521;
                s2 = (s2 + s1) % 65521;
            }
            zlib.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());
            chunk(&mut out, b"IDAT", &zlib);
            chunk(&mut out, b"IEND", &[]);
            out
        }

        fn b64_encode(bytes: &[u8]) -> String {
            const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut s = String::with_capacity(bytes.len().div_ceil(3) * 4);
            for c in bytes.chunks(3) {
                let b0 = u32::from(c[0]);
                let b1 = u32::from(*c.get(1).unwrap_or(&0));
                let b2 = u32::from(*c.get(2).unwrap_or(&0));
                let n = (b0 << 16) | (b1 << 8) | b2;
                s.push(T[((n >> 18) & 63) as usize] as char);
                s.push(T[((n >> 12) & 63) as usize] as char);
                s.push(if c.len() > 1 { T[((n >> 6) & 63) as usize] as char } else { '=' });
                s.push(if c.len() > 2 { T[(n & 63) as usize] as char } else { '=' });
            }
            s
        }

        // Tekken tokenizer with real Mistral v15 control IDs (incl. [IMG]=10, [IMG_BREAK]=12, [IMG_END]=13).
        let tekken_json = crate::tokenizer::tekken::tests::synthetic_tekken_json(
            40,
            &crate::tokenizer::tekken::tests::synthetic_nemo_specials(),
            &[],
        );
        let meta = TekkenMeta::from_json_str(&tekken_json).unwrap();
        let tok = Arc::new(Tokenizer::from_tekken_str(&tekken_json).unwrap());
        let vocab_len = tok.vocab_size();
        let eos_id = tok.token_id(crate::model_text::mistral_chat::EOS).unwrap();

        let nano_nc = crate::engine::nemochonk::spec::tests::nano_spec_for_tests();
        let vs = crate::engine::nemochonk::vision::vision_spec(&nano_nc, None).unwrap();
        let decoder_dim = 8usize;

        struct VisionMockIo {
            rx: Arc<Mutex<Vec<u8>>>,
            tx: Arc<Mutex<Vec<u8>>>,
        }
        impl CardMemoryIo for VisionMockIo {
            fn read_from_card(&mut self, src: CardSpan, dst: &mut [u8]) -> Result<(), String> {
                let b = self.tx.lock().unwrap();
                dst.copy_from_slice(&b[src.offset as usize..src.offset as usize + src.bytes as usize]);
                Ok(())
            }
            fn write_to_card(&mut self, dst: CardSpan, src: &[u8]) -> Result<(), String> {
                let mut b = self.rx.lock().unwrap();
                b[dst.offset as usize..dst.offset as usize + dst.bytes as usize].copy_from_slice(src);
                Ok(())
            }
        }

        struct VisionNcStage {
            rank: usize,
            world_size: usize,
            row_bytes: usize,
            decoder_dim: usize,
            rx: Arc<Mutex<Vec<u8>>>,
            tx: Arc<Mutex<Vec<u8>>>,
            encode_log: Arc<Mutex<Vec<(usize, usize, usize, u16)>>>,
            staged_log: Arc<Mutex<Vec<(usize, Vec<u64>, Vec<u16>)>>>,
            eos_id: i32,
            reply_tok: i32,
            step_done: Vec<bool>,
        }
        impl CardStageBackend for VisionNcStage {
            fn hbm_used_bytes(&self) -> u64 {
                16 << 30
            }
            fn rx_span(&self, rows: u32) -> Result<CardSpan, String> {
                CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + 4096, 0, 0, (rows as usize * self.row_bytes) as u64)
            }
            fn tx_span(&self, rows: u32) -> Result<CardSpan, String> {
                CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + (64 << 20), 1, 0, (rows as usize * self.row_bytes) as u64)
            }
            fn encode_images(&mut self, images: &[PreparedImage]) -> Result<Vec<Vec<u16>>, String> {
                let mut out = Vec::with_capacity(images.len());
                for im in images {
                    let first_px = im.pixels.first().copied().unwrap_or(0);
                    self.encode_log
                        .lock()
                        .unwrap()
                        .push((self.rank, im.grid_h, im.grid_w, first_px));
                    out.push(vec![first_px ^ 0x1234; im.n_tokens() * self.decoder_dim]);
                }
                Ok(out)
            }
            fn stage_soft_embeddings(
                &mut self,
                lane: usize,
                positions: &[u64],
                hidden_bf16: &[u16],
            ) -> Result<(), String> {
                if self.rank == 0 {
                    self.staged_log.lock().unwrap().push((
                        lane,
                        positions.to_vec(),
                        hidden_bf16.iter().step_by(self.decoder_dim).copied().collect(),
                    ));
                }
                Ok(())
            }
            fn exec_step(
                &mut self,
                _input_tokens: &[i32],
                slices: &[LaneStepSlice],
                _snapshot: bool,
            ) -> Result<Vec<i32>, String> {
                let _ = (&self.rx, &self.tx);
                if self.rank + 1 == self.world_size {
                    Ok(slices.iter().map(|_| self.eos_id).collect())
                } else {
                    Ok(Vec::new())
                }
            }
            fn exec_tile(&mut self, _input_tokens: &[i32], tile: TileArgs) -> Result<Option<i32>, String> {
                self.step_done[tile.lane] = true;
                if self.rank + 1 == self.world_size {
                    Ok(Some(self.reply_tok))
                } else {
                    Ok(None)
                }
            }
            fn reset_lane(&mut self, lane: usize) -> Result<(), String> {
                self.step_done[lane] = false;
                Ok(())
            }
            fn rollback_lane(&mut self, _lane: usize, _accepted_pos: u64) -> Result<(), String> {
                Ok(())
            }
            fn drain_and_close(&mut self) -> Result<(), String> {
                Ok(())
            }
        }

        let encode_log = Arc::new(Mutex::new(Vec::<(usize, usize, usize, u16)>::new()));
        let staged_log = Arc::new(Mutex::new(Vec::<(usize, Vec<u64>, Vec<u16>)>::new()));
        let reply_tok = tok.encode("O", false)[0];

        let addrs = parse_pci_list("43:00.0,44:00.0").unwrap();
        let n = addrs.len();
        let row_bytes = 256usize;
        let max_slot = row_bytes * 64;
        let (rings, per_rank) = build_chain_rings(n, 2, max_slot).unwrap();
        let mut launched = Vec::with_capacity(n);
        for (rank, ((tx_map, rx_map), pci)) in per_rank.into_iter().zip(addrs).enumerate() {
            let (parent_sock, mut child_sock) = UnixStream::pair().unwrap();
            let spec = WorkerOpenSpec {
                rank,
                world_size: n,
                pci,
                accel_index: rank as u32,
                module_id: Some(rank as u8),
                block_start: rank * 12,
                block_end: (rank + 1) * 12,
                has_embedding: rank == 0,
                has_vision: true,
                has_final_head: rank + 1 == n,
                has_drafter: false,
                max_ctx: 8192,
                lanes: 2,
                max_step_rows: 1,
                tile_rows: 64,
                border_token_bytes: row_bytes as u64,
                planned_hbm_bytes: 16 << 30,
                transport_kind: TransportKind::HostMemory,
                allow_network_firmware: false,
                ring_slots: 2,
                max_slot_bytes: max_slot,
                kv_format_tag: 0,
                indexer_format_tag: 0,
                vision_max_patches: 4096,
                model_dir: PathBuf::from("/model"),
                kernels_dir: PathBuf::from("/kernels"),
            };
            let el = Arc::clone(&encode_log);
            let sl = Arc::clone(&staged_log);
            let handle = std::thread::spawn(move || {
                let open = read_open_spec(&mut child_sock).map_err(|e| e.to_string())?;
                let rx = Arc::new(Mutex::new(vec![0u8; max_slot]));
                let tx = Arc::new(Mutex::new(vec![0u8; max_slot]));
                let io = VisionMockIo { rx: Arc::clone(&rx), tx: Arc::clone(&tx) };
                let backend = VisionNcStage {
                    rank,
                    world_size: n,
                    row_bytes,
                    decoder_dim,
                    rx,
                    tx,
                    encode_log: el,
                    staged_log: sl,
                    eos_id,
                    reply_tok,
                    step_done: vec![false; 2],
                };
                let t = HostMemoryTransport::new(CardRank(rank), n, Duration::from_secs(5), io, tx_map, rx_map);
                serve_card_worker(&mut child_sock, &open, "http-vis", backend, t)
            });
            launched.push((spec, parent_sock, WorkerHandle::Thread(Some(handle))));
        }
        let cluster = crate::engine::nemochonk::cards::worker::CardCluster::start_with(
            launched,
            rings,
            Teardown::default(),
            Duration::from_secs(5),
        )
        .unwrap();

        let mut nc_spec = ModelSpec::from_nemochonk_spec(nano_nc);
        nc_spec.vocab = vocab_len as u64;
        nc_spec.hidden = decoder_dim as u64;
        nc_spec.eos_token_ids = vec![eos_id];
        let mut scfg = SchedulerConfig::for_cluster(2, 8192, 64, n);
        scfg.eos_id = Some(eos_id);
        scfg.vocab_size = vocab_len;
        let mut qcfg = Qwen3Config::new(PathBuf::from("/model"), PathBuf::from("/kernels"));
        qcfg.max_ctx = 8192;
        qcfg.vision_max_patches = 4096;
        qcfg.vision_max_tokens = 2048;
        let nc_engine = NemoChonkEngine::new(
            nc_spec.clone(),
            cluster,
            Box::new(NullDrafter),
            scfg,
            [40 << 30, 1 << 30, 1 << 30, 1 << 30, 1 << 30],
        )
        .with_vision_cfg(vs.clone(), &qcfg);

        let vserve = VisionServe::new(
            vs.clone(),
            4096,
            2048,
            crate::core::vision::MediaLimits::default(),
        )
        .unwrap();
        let h = model_harness_edit(
            "nemochonk",
            "{{ messages[0].content }}",
            None,
            None,
            |c| {
                c.parallel = 2;
                c.max_ctx = 16384;
            },
            |m| {
                m.spec = nc_spec.clone();
                m.gen_defaults = crate::server::sampler_defaults_for_model(m.spec.family, None);
                m.format = OutputFormat::mistral_v15();
                m.chat = None;
                m.tekken_meta = Some(meta.clone());
                m.tokenizer = Arc::clone(&tok);
                m.extra_eos_ids = vec![eos_id];
                m.lanes = 2;
                m.max_ctx = 8192;
                m.ctx_budget = crate::server::ctx_budget::CtxBudget { total: 16384, slots: 2 };
                m.vision = Some(vserve.clone());
            },
        );
        h.state.slot.lock().unwrap().engine = Some(Box::new(nc_engine));

        let img_red_url = format!("data:image/png;base64,{}", b64_encode(&build_png(56, 56, [255, 0, 0], None)));
        let img_blue_url = format!("data:image/png;base64,{}", b64_encode(&build_png(56, 56, [0, 0, 255], None)));
        let img_exif6_url = format!("data:image/png;base64,{}", b64_encode(&build_png(196, 140, [0, 255, 0], Some(6))));

        // 1. Single EXIF-6 rotated PNG (196x140 -> 140x196 -> grid 14x10 -> 7x5 = 35 [IMG] tokens)
        //    runs ONLY on rank 0 and stages all 35 soft-token positions on rank 0.
        let req_exif = format!(
            r#"{{"model":"nemochonk","messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"{img_exif6_url}"}}}},{{"type":"text","text":"Describe"}}]}}],"temperature":0,"reasoning_effort":"low","max_tokens":4}}"#
        );
        let (st, body) = h.post("/v1/chat/completions", &req_exif);
        assert_eq!(st, 200, "{body}");
        let enc = encode_log.lock().unwrap().clone();
        assert_eq!(enc.len(), 1, "single image must encode once: {enc:?}");
        assert_eq!((enc[0].0, enc[0].1, enc[0].2), (0, 14, 10), "EXIF=6 must rotate before counting [IMG] grid and run on rank 0");
        let stg = staged_log.lock().unwrap().clone();
        assert_eq!(stg.len(), 1);
        assert_eq!(stg[0].1.len(), 35, "expected 7x5=35 staged [IMG] positions");

        // 2. Two distinct images in one turn fan out in parallel across rank 0 and rank 1!
        encode_log.lock().unwrap().clear();
        staged_log.lock().unwrap().clear();
        let req_two = format!(
            r#"{{"model":"nemochonk","messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"{img_red_url}"}}}},{{"type":"image_url","image_url":{{"url":"{img_blue_url}"}}}},{{"type":"text","text":"Compare"}}]}}],"temperature":0,"reasoning_effort":"low","max_tokens":4}}"#
        );
        let (st, body2) = h.post("/v1/chat/completions", &req_two);
        assert_eq!(st, 200, "{body2}");
        let mut enc2 = encode_log.lock().unwrap().clone();
        enc2.sort_by_key(|e| e.0);
        assert_eq!(enc2.len(), 2, "two new images must encode: {enc2:?}");
        assert_eq!(enc2[0].0, 0);
        assert_eq!(enc2[1].0, 1, "second image must dispatch in parallel to rank 1");
        let stg2 = staged_log.lock().unwrap().clone();
        assert_eq!(stg2[0].1.len(), 8, "two 56x56 images = 4 + 4 = 8 staged [IMG] positions");

        // 3. Repeating the exact same image (red 56x56) with a different text prompt hits KeptImages
        //    (0 card encodes!) while still staging its cached BF16 embeddings on rank 0.
        encode_log.lock().unwrap().clear();
        staged_log.lock().unwrap().clear();
        let req_red_again = format!(
            r#"{{"model":"nemochonk","messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"{img_red_url}"}}}},{{"type":"text","text":"Again"}}]}}],"temperature":0,"reasoning_effort":"low","max_tokens":4}}"#
        );
        let (st, body3) = h.post("/v1/chat/completions", &req_red_again);
        assert_eq!(st, 200, "{body3}");
        assert!(encode_log.lock().unwrap().is_empty(), "KeptImages must skip card encode on repeated image");
        assert_eq!(staged_log.lock().unwrap()[0].1.len(), 4);

        // 4. Multi-turn follow-up with the SAME red image reuses Turn-1 READ prompt checkpoint
        //    (`cached_tokens > 0`) AND performs 0 vision encodes!
        encode_log.lock().unwrap().clear();
        staged_log.lock().unwrap().clear();
        let req_red_turn2 = format!(
            r#"{{"model":"nemochonk","messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"{img_red_url}"}}}},{{"type":"text","text":"Again"}}]}},{{"role":"assistant","content":"O"}},{{"role":"user","content":"More"}}],"temperature":0,"reasoning_effort":"low","max_tokens":4}}"#
        );
        let (st, body4) = h.post("/v1/chat/completions", &req_red_turn2);
        assert_eq!(st, 200, "{body4}");
        let v4 = json::parse_json(&body4).unwrap();
        let cached4 = at(&v4, &["usage", "prompt_tokens_details", "cached_tokens"]).as_u64().unwrap_or(0);
        assert!(cached4 > 0, "same-image Turn 2 must reuse Turn-1 READ checkpoint: {body4}");
        assert!(encode_log.lock().unwrap().is_empty(), "prefix-covered image must skip card encode");
        assert!(staged_log.lock().unwrap().is_empty(), "prefix-covered image needs 0 soft-embed uploads");

        // 5. Same-size DIFFERENT image (blue 56x56) with identical prompt tokens MUST NOT falsely
        //    reuse the red image's prefix (`cached_tokens == 0`)!
        encode_log.lock().unwrap().clear();
        let req_blue_turn2 = format!(
            r#"{{"model":"nemochonk","messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"{img_blue_url}"}}}},{{"type":"text","text":"Again"}}]}},{{"role":"assistant","content":"O"}},{{"role":"user","content":"More"}}],"temperature":0,"reasoning_effort":"low","max_tokens":4}}"#
        );
        let (st, body5) = h.post("/v1/chat/completions", &req_blue_turn2);
        assert_eq!(st, 200, "{body5}");
        let v5 = json::parse_json(&body5).unwrap();
        let cached5 = at(&v5, &["usage", "prompt_tokens_details", "cached_tokens"]).as_u64().unwrap_or(0);
        assert_eq!(cached5, 0, "different same-size image must NEVER collide in PrefixTracker: {body5}");
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn nemochonk_flash_4hpu_opt_in_fp8_kv_and_indexer_admission_and_props() {
        use crate::engine::nemochonk::cards::pci::PciAddr;
        use crate::engine::nemochonk::cards::placement::CardBudget;
        use crate::engine::nemochonk::cards::transport::TransportConfig;
        use crate::engine::nemochonk::runtime::drafter::DrafterKind;
        use crate::engine::nemochonk::runtime::engine::plan_from_spec_with_formats;
        use crate::engine::nemochonk::spec::{IndexerCacheFormat, KvCacheFormat};

        // 1. Exact 4-HPU Flash-422B (trunk + MTP-3) ledger[1] HBM accounting at 1M context.
        let flash = crate::engine::nemochonk::spec::tests::flash_spec_for_tests();
        let pcis = "01:00.0,02:00.0,03:00.0,04:00.0";
        let tr = TransportConfig::default();
        let budgets = || {
            Some(
                ["01:00.0", "02:00.0", "03:00.0", "04:00.0"]
                    .into_iter()
                    .map(|p| CardBudget::test_hl225(PciAddr::parse(p).unwrap()))
                    .collect::<Vec<_>>(),
            )
        };
        let mtp = DrafterKind::BuiltInMtp { depth: 3 };
        let p_def = plan_from_spec_with_formats(
            &flash, pcis, 1_048_576, 4, 1024, false, mtp, None, None, &tr, budgets(),
        )
        .unwrap();
        let p_fp8 = plan_from_spec_with_formats(
            &flash,
            pcis,
            1_048_576,
            4,
            1024,
            false,
            mtp,
            Some(KvCacheFormat::Fp8Group128F32Scale),
            Some(IndexerCacheFormat::Fp8Group128),
            &tr,
            budgets(),
        )
        .unwrap();
        let p_bb = plan_from_spec_with_formats(
            &flash,
            pcis,
            1_048_576,
            4,
            1024,
            false,
            mtp,
            Some(KvCacheFormat::Bf16),
            Some(IndexerCacheFormat::Bf16),
            &tr,
            budgets(),
        )
        .unwrap();

        // 12 trunk '*' + 1 MTP = 13 layers across 4 lanes at 1M tokens:
        // FP8 KV saves 496 B/tok/layer = 13 * 496 * 1M * 4 bytes vs default BF16 KV + FP8 Indexer!
        assert_eq!(p_def.ledger[1] - p_fp8.ledger[1], 13 * 496 * 1_048_576 * 4);
        // BF16 Indexer adds 124 B/tok/layer = 13 * 124 * 1M * 4 bytes vs default FP8 Indexer!
        assert_eq!(p_bb.ledger[1] - p_def.ledger[1], 13 * 124 * 1_048_576 * 4);

        // 2. Verify /props and /slots advertise exact kv and indexer_keys for default, FP8 KV+Idx, and BF16 Idx.
        for (label, kv_opt, idx_opt, want_props_kv, want_props_idx, want_slot_kv, want_slot_idx) in [
            ("default", None, None, "BF16", "FP8", "bf16", "fp8"),
            (
                "fp8-kv-fp8-idx",
                Some(crate::decisions::KvDtype::KvFp8),
                Some(crate::decisions::KvDtype::KvFp8),
                "FP8",
                "FP8",
                "fp8",
                "fp8",
            ),
            (
                "bf16-kv-bf16-idx",
                Some(crate::decisions::KvDtype::KvBf16),
                Some(crate::decisions::KvDtype::KvBf16),
                "BF16",
                "BF16",
                "bf16",
                "bf16",
            ),
        ] {
            let flash_model = ModelSpec::from_nemochonk_spec(
                crate::engine::nemochonk::spec::tests::flash_spec_for_tests(),
            );
            let h = model_harness_edit(
                "flash-422b",
                "{{ messages[0].content }}",
                None,
                None,
                |cfg| {
                    cfg.per_model.push((
                        "flash-422b".into(),
                        ModelRunOptions {
                            kv_dtype: kv_opt,
                            indexer_kv_dtype: idx_opt,
                            ..Default::default()
                        },
                    ));
                },
                |m| {
                    m.spec = flash_model.clone();
                },
            );
            let (st, body) = h.get("/props?model=flash-422b");
            assert_eq!(st, 200, "{label}: {body}");
            let props = json::parse_json(&body).unwrap();
            assert_eq!(
                s(&props, &["model_desc", "precision", "kv"]),
                want_props_kv,
                "{label}: unexpected /props kv in {body}"
            );
            assert_eq!(
                s(&props, &["model_desc", "precision", "indexer_keys"]),
                want_props_idx,
                "{label}: unexpected /props indexer_keys in {body}"
            );
            let (st_slots, slots_raw) = h.get("/slots");
            assert_eq!(st_slots, 200, "{label}: {slots_raw}");
            let slots = json::parse_json(&slots_raw).unwrap();
            assert_eq!(
                s(&slots, &["0", "kv_cache"]),
                want_slot_kv,
                "{label}: unexpected /slots kv_cache in {slots_raw}"
            );
            assert_eq!(
                s(&slots, &["0", "indexer_keys"]),
                want_slot_idx,
                "{label}: unexpected /slots indexer_keys in {slots_raw}"
            );
        }

        // 3. Verify --indexer-cache on a non-NemoChonk Direct alias refuses cleanly pre-open.
        let tmp = std::env::temp_dir().join(format!(
            "gaudium-nc-idx-nonnc-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let h6 = tmp.join("h6.bin");
        std::fs::write(&h6, [0u8; 32]).unwrap();
        let mut cfg = harness().state.cfg.clone();
        cfg.models.push(ModelSpecEntry { id: "q3".into(), dir: tmp.clone() });
        cfg.per_model.push((
            "q3".into(),
            ModelRunOptions {
                indexer_kv_dtype: Some(crate::decisions::KvDtype::KvBf16),
                ..Default::default()
            },
        ));
        let q3_ids = vec!["q3".to_string()];
        let q3_aliases = direct::DirectAliases { ids: &q3_ids, h6: h6.clone(), profile: None };
        let err = direct::prepare(&mut cfg, [Some(&q3_aliases), None, None, None, None, None])
            .unwrap_err();
        assert!(err.contains("--indexer-cache"), "unexpected err: {err}");
        let _ = std::fs::remove_dir_all(&tmp);
    }

}
