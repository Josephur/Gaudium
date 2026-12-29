//! DFusion, idle work, model switching and cancellation over HTTP.

#[cfg(test)]
mod cases {
    use super::super::*;

    #[test]
    fn dfusion_resume_cannot_enroll_a_request_already_waiting_for_the_card() {
        let (h, dir) = dfusion_harness();
        h.state.stream_heartbeat_ms.store(20, Ordering::Relaxed);
        let path = "/gaudium/dfusion";
        let mode = |value: &str| {
            let (code, reply) = h.post(path, &format!(r#"{{"action":"modes","value":"{value}"}}"#));
            assert_eq!(code, 200, "{reply}");
        };
        let trained = || {
            let status = crate::json::parse_json(&h.get(path).1).unwrap();
            let s = status.get("state").unwrap();
            let count = |k| s.get(k).unwrap().as_u64().unwrap();
            count("steps") + count("buffer")
        };
        let chat = "/v1/chat/completions";
        let body = r#"{"stream":true,"messages":[{"role":"user","content":"Hi"}],"gaudium_dfusion":true,"gaudium_dfusion_category":"code","max_tokens":80}"#;
        for initial in ["idle", "paused", "disabled", "autonomous"] {
            mode(initial);
            let turn = h.state.turns.acquire(0, || Some(0), TurnLimits::default);
            h.script("This was already queued.");
            let mut c = send_raw(&h.state, chat, body);
            let mut raw = Vec::new();
            read_until_count(&mut c, &mut raw, ": keep-alive\n\n", 2);
            mode("paused");
            mode("idle");
            drop(turn);
            c.read_to_end(&mut raw).unwrap();
            let (status, _, reply) = split_response(&raw);
            assert_eq!(status, 200, "{reply}");
            assert!(collect_chat_stream(&reply).done, "{reply}");
            assert_eq!(trained(), 0, "captured a request admitted in {initial}");
        }
        h.script("This request arrived after the resume.");
        assert_eq!(h.post(chat, body).0, 200);
        assert!(trained() > 0);
        drop(h);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn dfusion_request_controls_survive_every_generation_api() {
        let (h, dir) = dfusion_harness();
        let state = || {
            let status = crate::json::parse_json(&h.get("/gaudium/dfusion").1).unwrap();
            let s = status.get("state").unwrap();
            let count = |k| s.get(k).unwrap().as_u64().unwrap();
            (count("steps"), count("buffer"))
        };
        let chat = r#""max_tokens":80,"messages":[{"role":"user","content":"Hi"}]"#;
        for (path, fields) in [
            ("/v1/chat/completions", chat),
            ("/v1/messages", chat),
            ("/v1/responses", r#""input":"Hi","max_output_tokens":80"#),
            ("/v1/completions", r#""prompt":"Hi","max_tokens":80"#),
            ("/completion", r#""prompt":"Hi","n_predict":80"#),
        ] {
            let send = |controls: &str| h.post(path, &format!("{{{fields},{controls}}}"));
            for invalid in [
                r#""gaudium_dfusion_category":"absent""#,
                r#""gaudium_dfusion":null"#,
                r#""gaudium_dfusion":false,"gaudium_dfusion_category":"code""#,
            ] {
                let (code, reply) = send(invalid);
                assert_eq!(code, 400, "{path} {invalid}: {reply}");
            }
            let (steps, pending) = state();
            assert_eq!(pending, 0);
            h.script("This reply must stay out of training.");
            let (code, reply) = send(r#""gaudium_dfusion":false"#);
            assert_eq!(code, 200, "{path}: {reply}");
            assert!(!reply.contains("gaudium_dfusion"), "{path}: {reply}");
            assert_eq!(state(), (steps, 0), "{path} collected a bypassed reply");
            h.script("This reply can enter training.");
            let (code, reply) = send(r#""gaudium_dfusion":true,"gaudium_dfusion_category":"prose""#);
            assert_eq!(code, 200, "{path}: {reply}");
            assert!(!reply.contains("gaudium_dfusion"), "{path}: {reply}");
            wait_until(path, || {
                let (n, pending) = state();
                n > steps && pending == 0
            });
        }
        drop(h);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn dfusion_api_respects_admin_gate_labels_and_slot_ownership() {
        let (mut h, dir) = dfusion_harness();
        let path = "/gaudium/dfusion";
        let s = &h.state;
        let ordinary = crate::json::parse_json("{}").unwrap();
        let admission = s.fusion_admission();
        let explicit = crate::json::parse_json(r#"{"gaudium_dfusion":true}"#).unwrap();
        // (a request with media too: the owner never replays its placeholders)
        for (val, media) in [(&ordinary, false), (&ordinary, true), (&explicit, true)] {
            assert!(s.fusion_request(0, val, media, admission).unwrap().0.is_some());
        }
        let (status, body) = h.get(path);
        assert_eq!(status, 200, "{body}");
        assert!(!body.contains("private.dfusion"));
        let status = crate::json::parse_json(&body).unwrap();
        assert_eq!(status.get("release_policy").unwrap().as_str(), Some("--idle-park"));
        assert_eq!(
            status.get("state").unwrap().get("autonomous_after_s").unwrap().as_u64(),
            Some(0)
        );
        assert_eq!(
            h.post(
                path,
                r#"{"action":"modes","value":"paused","source":"both"}"#
            )
            .0,
            400
        );
        assert_eq!(
            h.post(path, r#"{"action":"modes","value":"idle,idle"}"#).0,
            400
        );
        assert_eq!(
            h.exchange_with(
                "POST",
                path,
                "Sec-Fetch-Site: cross-site\r\n",
                r#"{"action":"save"}"#
            )
            .0,
            403
        );
        assert_eq!(h.post(path, r#"{"action":"lock","value":"fixed"}"#).0, 200);
        assert_eq!(h.post(path, r#"{"action":"threshold","value":"new=75%"}"#).0, 400);
        let (code, body) = h.post(path, r#"{"action":"threshold","value":"code=75%"}"#);
        assert_eq!(code, 200, "{body}");
        assert!(body.contains(r#""category":"code","target":0.75"#));
        let (code, body) = h.post(path, r#"{"action":"discovery","value":"suggest"}"#);
        assert_eq!(code, 200, "{body}");
        assert!(body.contains(r#""discovery":"suggest""#));
        let (code, body) = h.post(path, r#"{"action":"modes","value":"paused"}"#);
        assert_eq!(code, 200, "{body}");
        assert!(body.contains(r#""modes":"paused""#));
        assert_eq!(
            h.post(
                "/v1/chat/completions",
                r#"{"messages":[{"role":"user","content":"test"}],"gaudium_dfusion_category":"absent"}"#
            )
            .0,
            400
        );
        assert!(!h.state.idle_fusion_tick(&|| false));
        assert!(h.state.slot.lock().unwrap().engine.is_some());
        assert_eq!(
            h.post(path, r#"{"action":"modes","value":"autonomous"}"#).0,
            200
        );
        h.script("A synthetic lesson.");
        let mut request = WaitTicket::enter(&h.state, 0);
        assert!(!h.state.idle_fusion_tick(&|| false));
        request.leave(&mut h.state.slot.lock().unwrap());
        // Even a bypassing chat retains priority between admission and exit.
        assert!(!h.state.idle_fusion_tick(&|| false));
        drop(request);
        assert!(!h.state.idle_fusion_tick(&|| true));
        assert!(h.state.idle_fusion_tick(&|| false));
        assert!(h.get(path).1.contains(r#""lessons":1"#));
        assert!(h.state.slot.lock().unwrap().engine.is_some());
        Arc::get_mut(&mut h.state).unwrap().cfg.api_key = Some("only-test".into());
        assert_eq!(h.post(path, r#"{"action":"save"}"#).0, 401);
        assert_eq!(h.get(path).0, 401);
        drop(h);
        std::fs::remove_dir_all(dir).unwrap();
    }

    fn engine_for_test_load(state: &AppState) -> Box<dyn GenEngine> {
        let mut s = state.slot.lock().unwrap();
        s.lifecycle = Lifecycle::Parked;
        s.engine.take().unwrap()
    }

    /// A load that ends only when it is asked to stop, and says when it runs.
    fn load_until_stopped(state: &AppState, idx: usize, running: std::sync::mpsc::Sender<()>) -> Result<(), String> {
        state.ensure_loaded_using(idx, true, &|| false, &|_| true, |cfg| {
            running.send(()).unwrap();
            wait_until("the load was asked to stop", || cfg.load_stop.asked());
            Err("stopped by the test".into())
        })
    }

    #[test]
    fn an_unload_stops_the_load_that_runs_and_the_idle_watchdog_does_not() {
        let h = harness();
        drop(engine_for_test_load(&h.state));
        let state = &h.state;
        let (running, runs) = std::sync::mpsc::channel();
        thread::scope(|scope| {
            let load = scope.spawn(move || load_until_stopped(state, 0, running));
            runs.recv_timeout(Duration::from_secs(5)).unwrap();
            let idle = scope.spawn(|| state.park_when(false, None, &|| None));
            wait_until("the watchdog claimed the card", || state.turn.parks.load(Ordering::SeqCst) == 1);
            assert!(!state.turn.load_stop.lock().unwrap().asked());
            state.park(false, "unloaded by the test").unwrap();
            assert_eq!(load.join().unwrap().unwrap_err(), "stopped by the test");
            idle.join().unwrap().unwrap();
        });
        assert!(matches!(state.slot.lock().unwrap().lifecycle, Lifecycle::Parked));
        // the unload has the card: the next load is not stopped
        assert!(!state.turn.load_stop.lock().unwrap().next().asked());
    }

    #[test]
    fn a_model_switch_stops_a_load_no_request_waits_for_and_keeps_the_card() {
        let dir = std::env::temp_dir().join(format!("gaudium-load-switch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("queue")).unwrap();
        std::fs::write(dir.join("config.json"), HARNESS_CONFIG).unwrap();
        std::fs::write(dir.join("tokenizer.json"), crate::tokenizer::test_tokenizer_json(HARNESS_TOKENS)).unwrap();
        let mock = || harness_with(None, Some((dir.clone(), 100_000.0)));
        let mut h = mock();
        let mut other = Arc::get_mut(&mut mock().state).unwrap().models.pop().unwrap();
        other.id = "other".into();
        {
            let st = Arc::get_mut(&mut h.state).unwrap();
            st.models.push(other);
            let mut s = st.slot.lock().unwrap();
            s.engine = None;
            s.resident_idx = None;
            s.lifecycle = Lifecycle::Parked;
            s.waiting = vec![0; 2];
            s.insight_off = vec![None; 2];
            drop(s);
            st.card = Some(card_queue::CardQueue::new(card_queue::tests::test_config(&dir)));
        }
        let state = &h.state;
        let cq = state.card.as_ref().unwrap();
        cq.start();
        std::fs::write(dir.join("grant"), "").unwrap();
        let (running, runs) = std::sync::mpsc::channel();
        thread::scope(|scope| {
            let load = scope.spawn(move || load_until_stopped(state, 0, running));
            runs.recv_timeout(Duration::from_secs(10)).unwrap();
            // a request waits for the model that loads: the switch waits for the load
            state.slot.lock().unwrap().waiting[0] = 1;
            let waits = scope.spawn(|| state.switch_to(1));
            wait_until("the switch waits for the card", || state.turn.blockers.load(Ordering::SeqCst) == 2);
            assert!(!state.turn.load_stop.lock().unwrap().asked());
            // none waits any more: the next switch ends the load
            state.slot.lock().unwrap().waiting[0] = 0;
            state.switch_to(1).unwrap();
            waits.join().unwrap().unwrap();
            assert_eq!(load.join().unwrap().unwrap_err(), "stopped by the test");
        });
        assert!(matches!(state.slot.lock().unwrap().lifecycle, Lifecycle::Ready(1)));
        assert_eq!(state.turn.switches.load(Ordering::SeqCst), 0);
        assert_eq!(cq.state(), CsState::CsHeld);
        let calls = std::fs::read_to_string(dir.join("calls")).unwrap();
        assert_eq!(calls.lines().filter(|l| l.starts_with("lock ")).count(), 1, "one turn served both loads: {calls}");
        assert!(!calls.contains("unlock"), "{calls}");
        state.park(true, "test end").unwrap();
        cq.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_switch_that_does_not_load_gives_the_kept_card_back() {
        let dir = std::env::temp_dir().join(format!("gaudium-kept-turn-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut h = harness();
        drop(engine_for_test_load(&h.state));
        let q = card_queue::CardQueue::new(card_queue::tests::test_config(&dir));
        card_queue::tests::grant_test_turn(&q);
        Arc::get_mut(&mut h.state).unwrap().card = Some(Arc::clone(&q));
        assert_eq!(q.state(), CsState::CsHeld);
        h.state.give_back_unused_turn();
        assert_ne!(q.state(), CsState::CsHeld);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn half_closed_http_clients_can_read_the_reply() {
        for stream in [false, true] {
            let h = harness();
            h.script("Answer.");
            let op = h.state.card_op.lock().unwrap();
            let body = format!(r#"{{"messages":[{{"role":"user","content":"Hi"}}],"stream":{stream}}}"#);
            let mut c = send_raw(&h.state, "/v1/chat/completions", &body);
            c.shutdown(std::net::Shutdown::Write).unwrap();
            drop(op);
            let mut raw = String::new();
            c.read_to_string(&mut raw).unwrap();
            // (a reply that takes longer than the client check follows one interim response)
            let reply = raw.strip_prefix("HTTP/1.1 100 Continue\r\n\r\n").unwrap_or(&raw);
            assert!(reply.starts_with("HTTP/1.1 200"), "stream={stream} {raw}");
            if stream {
                assert!(raw.contains("[DONE]") && !raw.contains("was cancelled"), "{raw}");
            } else {
                assert!(raw.contains("Answer."), "{raw}");
            }
            assert_eq!(h.prompts.lock().unwrap().len(), 1);
        }
    }

    #[test]
    fn an_explicit_cancel_during_the_load_path_is_rechecked_before_generation() {
        let h = harness();
        let op = h.state.card_op.lock().unwrap();
        let mut c = send_raw(&h.state, "/v1/chat/completions", r#"{"messages":[{"role":"user","content":"Hi"}]}"#);
        wait_until("request reached ensure_loaded", || h.state.turn.blockers.load(Ordering::SeqCst) > 0);
        let id = h.queued_request("");
        h.state.cancels.lock().unwrap().get(&id).unwrap().cancel();
        drop(op);
        let mut raw = String::new();
        c.read_to_string(&mut raw).unwrap();
        assert!(raw.starts_with("HTTP/1.1 409"), "{raw}");
        assert!(h.prompts.lock().unwrap().is_empty());
    }

    fn idle_test_queue(h: &mut Harness, label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("gaudium-idle-{label}-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("queue")).unwrap();
        let state = Arc::get_mut(&mut h.state).unwrap();
        state.card = Some(card_queue::CardQueue::new(card_queue::tests::test_config(&dir)));
        dir
    }

    #[test]
    fn an_external_ticket_does_not_suppress_either_kind_of_existing_idle_work() {
        for prefill in [false, true] {
            let cache = Arc::new(crate::cache_ram::SharedCache::new(8 << 30, 256 << 20, false, false));
            let mut h = harness_with_cache(Some(cache));
            let dir = idle_test_queue(&mut h, if prefill { "turn" } else { "save" });
            let cq = h.state.card.as_ref().unwrap();
            card_queue::tests::grant_test_turn(cq);
            std::fs::write(dir.join("queue/external"), "owner=other/test
    pid=999
    ").unwrap();
            assert_eq!(cq.fusion_facts(), (true, true));
            if prefill {
                h.state.turn.chats.lock().unwrap().push(turn_prefill::Ahead::new(0, vec![], vec![1], Default::default()));
                h.script("Prefix.");
            } else {
                h.state.slot.lock().unwrap().idle_due = true;
            }
            h.state.idle_work();
            if prefill {
                assert!(!h.state.turn.pending());
                assert_eq!(h.prompts.lock().unwrap().len(), 1);
            } else {
                assert!(!h.state.slot.lock().unwrap().idle_due);
                assert_eq!(h.tier.lock().unwrap().idle_waiting, [0]);
            }
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn dfusion_rechecks_the_queue_and_shutdown_after_a_host_save() {
        for external in [true, false] {
            let cache = Arc::new(crate::cache_ram::SharedCache::new(8 << 30, 256 << 20, false, false));
            let (mut h, model) = with_dfusion(harness_with_cache(Some(cache)));
            let dir = idle_test_queue(&mut h, if external { "arriving" } else { "stop" });
            let cq = h.state.card.as_ref().unwrap();
            let runtime = &h.state.dfusion.as_ref().unwrap().1;
            runtime.control("modes", Some("autonomous")).unwrap();
            h.script("A synthetic lesson.");
            assert!(runtime.ready());
            assert!(!h.state.idle_fusion_tick(&|| false));
            card_queue::tests::grant_test_turn(cq);
            h.state.slot.lock().unwrap().idle_due = true;
            let (started, saving) = std::sync::mpsc::channel();
            let (finish, resume) = std::sync::mpsc::channel();
            h.tier.lock().unwrap().idle_gate = Some((started, resume));
            let stop = AtomicBool::new(false);
            thread::scope(|scope| {
                let tick = scope.spawn(|| h.state.idle_fusion_tick(&|| stop.load(Ordering::SeqCst)));
                saving.recv_timeout(Duration::from_secs(5)).unwrap();
                if external {
                    std::fs::write(dir.join("queue/external"), "owner=other/test\npid=999\n").unwrap();
                } else {
                    stop.store(true, Ordering::SeqCst);
                }
                finish.send(()).unwrap();
                assert!(!tick.join().unwrap());
            });
            assert_eq!(h.tier.lock().unwrap().idle_waiting, [0]);
            assert!(h.prompts.lock().unwrap().is_empty());
            assert!(h.state.slot.lock().unwrap().engine.is_some());
            if external {
                assert_eq!(cq.fusion_facts(), (true, true));
                std::fs::remove_file(dir.join("queue/external")).unwrap();
                card_queue::tests::lose_test_turn(cq);
                assert!(!h.state.idle_fusion_tick(&|| false));
            } else {
                assert!(h.state.idle_fusion_tick(&|| false));
            }
            drop(h);
            std::fs::remove_dir_all(dir).unwrap();
            std::fs::remove_dir_all(model).unwrap();
        }
    }

    #[test]
    fn paused_dfusion_retries_prefill_and_save_after_a_connection_misses_the_lock() {
        let cache = Arc::new(crate::cache_ram::SharedCache::new(8 << 30, 256 << 20, false, false));
        let (h, dir) = with_dfusion(harness_with_cache(Some(cache)));
        h.state.dfusion.as_ref().unwrap().1.control("modes", Some("paused")).unwrap();
        {
            let _op = h.state.card_op.lock().unwrap();
            h.state.turn.chats.lock().unwrap().push(turn_prefill::Ahead::new(0, vec![], vec![1], Default::default()));
            h.script("Prefix.");
            h.state.slot.lock().unwrap().idle_due = true;
            h.state.idle_work();
            assert!(!h.state.idle_fusion_tick(&|| false));
            assert!(h.state.slot.lock().unwrap().idle_due && h.state.turn.pending());
        }
        assert!(!h.state.idle_fusion_tick(&|| false));
        assert!(!h.state.slot.lock().unwrap().idle_due);
        assert!(!h.state.turn.pending());
        assert_eq!(h.prompts.lock().unwrap().len(), 1);
        assert_eq!(h.tier.lock().unwrap().idle_waiting, [0]);
        drop(h);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_failed_dfusion_teardown_blocks_reopening_the_card() {
        let (h, dir) = dfusion_harness();
        h.state.dfusion.as_ref().unwrap().1.control("modes", Some("autonomous")).unwrap();
        {
            let mut tier = h.tier.lock().unwrap();
            tier.poisoned = true;
            tier.drop_teardown_err = Some("injected DFusion release failure".into());
        }
        h.script("A synthetic lesson.");
        assert!(!h.state.idle_fusion_tick(&|| false));
        assert!(h.state.slot.lock().unwrap().engine.is_none());
        let err = h.state.ensure_loaded_using(0, true, &|| false, &|_| true, |_| {
            panic!("a failed teardown must block the next load")
        }).unwrap_err();
        assert!(err.contains("injected DFusion release failure"), "{err}");
        drop(h);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn only_dfusion_starts_an_idle_worker_and_shutdown_joins_it_before_park() {
        assert!(fusion::spawn_idle_worker(&harness().state, || true).unwrap().is_none());
        let (h, dir) = dfusion_harness();
        h.state.dfusion.as_ref().unwrap().1.control("modes", Some("autonomous")).unwrap();
        h.script("A synthetic lesson.");
        h.hold_after(0);
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = Arc::clone(&stop);
        let worker = fusion::spawn_idle_worker(&h.state, move || stopped.load(Ordering::SeqCst))
            .unwrap().expect("DFusion worker");
        wait_until("the worker borrows the engine", || h.tier.lock().unwrap().paused);
        assert!(h.state.card_op.try_lock().is_err());
        assert!(h.state.slot.lock().unwrap().engine.is_none());
        stop.store(true, Ordering::SeqCst);
        thread::scope(|scope| {
            let closing = scope.spawn(|| shutdown::close_all(&h.state, Some(worker)));
            wait_until("shutdown claims the card", || h.state.turn.blockers.load(Ordering::SeqCst) > 0);
            assert_eq!(h.tier.lock().unwrap().releases, 0);
            h.release();
            closing.join().unwrap().unwrap();
        });
        assert_eq!(h.tier.lock().unwrap().releases, 1);
        assert!(matches!(h.state.slot.lock().unwrap().lifecycle, Lifecycle::Parked));
        assert!(dir.join("private.dfusion").is_file());
        drop(h);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
