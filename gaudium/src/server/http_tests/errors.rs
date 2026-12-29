//! Lane errors, poisoned engines, teardown faults, graceful stop/panic, and refusal HTTP tests.

#[cfg(test)]
mod cases {
    use super::super::*;

    #[test]
    fn slots_and_description_distinguish_kv_cache_with_identical_weights() {
        use crate::verified::KvDtype::{KvBf16, KvFp8, KvK8v4};

        let h = lane_harness(2);
        let mut facts = h.state.run_facts(0);
        let planned = json::parse_json(&h.state.slots_json()).unwrap();
        assert_eq!(at(&planned, &["0", "loaded"]).as_bool(), Some(false));
        assert_eq!(s(&planned, &["0", "kv_cache"]), "bf16");
        facts.from_engine = true;
        facts.fp8_weights = true;
        for (dtype, values, flag, label) in [
            (KvK8v4, false, "k8v4", "FP8 K / INT4 V"),
            (KvFp8, false, "fp8", "FP8"),
            (KvBf16, true, "bf16-fp8", "BF16 keys, FP8 values"),
            (KvBf16, false, "bf16", "BF16"),
        ] {
            (facts.kv_dtype, facts.fp8_values) = (dtype, values);
            h.state.slot.lock().unwrap().facts = Some(facts.clone());
            let (status, props) = h.get("/props");
            assert_eq!(status, 200);
            let props = json::parse_json(&props).unwrap();
            assert_eq!(s(&props, &["model_desc", "precision", "kv"]), label);
            let (status, slots) = h.get("/slots");
            assert_eq!(status, 200);
            let slots = json::parse_json(&slots).unwrap();
            let lanes = slots.as_array().unwrap();
            assert_eq!(lanes.len(), 2);
            for lane in lanes {
                assert_eq!(lane.get("loaded").and_then(|v| v.as_bool()), Some(true));
                assert_eq!(s(lane, &["precision"]), "fp8");
                assert_eq!(s(lane, &["kv_cache"]), flag);
            }
        }
    }

    /// A Direct Glimmer that is not loaded shows the values its registration settled on, in the slots and in the
    /// description, and its status reads no file: the folder of this one is gone.
    #[test]
    fn a_model_that_waits_shows_its_values_without_its_files() {
        let mut h = harness();
        let state = Arc::get_mut(&mut h.state).unwrap();
        let id = state.models[0].id.clone();
        let worker = direct::Route::Glimmer { h6: "unused".into(), profile: None, bytes: 1, beside: None };
        state.comparison = Some(direct::Comparison::Aliases([(id.clone(), worker)].into()));
        let opts = ModelRunOptions { precision: Some(crate::engine::fp8_graph::WeightPrecision::Fp8), ..Default::default() };
        state.cfg.per_model = vec![(id, opts)];
        state.models[0].spec.family = ModelFamily::MuseGlimmer;
        for (bf16_values, flag, label) in [(false, "bf16-fp8", "BF16 keys, FP8 values"), (true, "bf16", "BF16")] {
            let state = Arc::get_mut(&mut h.state).unwrap();
            state.models[0].spec.bf16_values = bf16_values;
            assert!(!state.models[0].dir.exists());
            let slots = json::parse_json(&state.slots_json()).unwrap();
            assert_eq!((s(&slots, &["0", "precision"]), s(&slots, &["0", "kv_cache"])), ("fp8", flag));
            let props = json::parse_json(&state.props_json(0, true)).unwrap();
            assert_eq!(s(&props, &["model_desc", "precision", "kv"]), label);
        }
    }

    /// A model served with lanes: concurrent requests go through the model's lane session (here an
    /// engine without batched steps, which runs them one at a time), each gets its own reply, the
    /// lanes are advertised, and the session gives the engine back when nothing is left.
    #[test]
    fn lane_requests_run_through_the_lane_session() {
        let h = Arc::new(lane_harness(3));
        let replies = ["Alpha.", "Bravo.", "Charlie."];
        for r in replies {
            h.script(r);
        }
        let threads: Vec<_> = (0..3)
            .map(|_| {
                let h = Arc::clone(&h);
                thread::spawn(move || h.chat(""))
            })
            .collect();
        let mut got: Vec<String> = threads
            .into_iter()
            .map(|t| {
                let (status, v) = t.join().unwrap();
                assert_eq!(status, 200, "{}", v.dump());
                // (the test template opens a reasoning block)
                s(&v, &["choices", "0", "message", "reasoning_content"]).to_string()
            })
            .collect();
        got.sort();
        assert_eq!(got, replies.map(str::to_string));
        let props = json::parse_json(&h.state.props_json(0, true)).unwrap();
        assert_eq!(at(&props, &["total_slots"]).as_u64(), Some(3));
        let (status, slots) = h.get("/slots");
        assert_eq!(status, 200);
        let slots = json::parse_json(&slots).unwrap();
        assert_eq!(slots.as_array().map(|a| a.len()), Some(3));
        // the session ends once nothing waits: the engine is back in the slot
        let t0 = Instant::now();
        loop {
            let back = {
                let s = h.state.slot.lock().unwrap();
                s.engine.is_some() && s.active_requests == 0
            };
            if back {
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(5), "the session never ended");
            thread::sleep(Duration::from_millis(10));
        }
        // and a request after it starts the next session
        h.script("Delta.");
        let (status, v) = h.chat("");
        assert_eq!(status, 200, "{}", v.dump());
        assert_eq!(
            s(&v, &["choices", "0", "message", "reasoning_content"]),
            "Delta."
        );
    }

    /// While every lane is busy, a request whose client has gone leaves the line, streamed or not, and
    /// those behind it keep their place.
    #[test]
    fn a_request_whose_client_left_does_not_wait_for_a_lane() {
        let h = lane_harness(2);
        h.state.stream_heartbeat_ms.store(20, Ordering::Relaxed);
        h.script("Sunny in Oslo.");
        let waiting = |n: u64| {
            let t = Instant::now();
            while h.state.slot.lock().unwrap().waiting[0] != n {
                assert!(t.elapsed() < Duration::from_secs(5), "not {n} requests in the line");
                thread::sleep(Duration::from_millis(5));
            }
        };
        let ask = |stream: bool| {
            let body = format!(r#"{{"stream":{stream},"messages":[{{"role":"user","content":"Weather?"}}]}}"#);
            send_raw(&h.state, "/v1/chat/completions", &body)
        };
        // (the session has the card and takes nobody, as with every lane busy)
        let busy = h.state.card_op.lock().unwrap();
        let gone = [ask(true), ask(false)];
        waiting(2);
        let mut stays = ask(true);
        waiting(3);
        drop(gone);
        waiting(1);
        assert!(h.prompts.lock().unwrap().is_empty());
        drop(busy);
        let mut raw = Vec::new();
        stays.read_to_end(&mut raw).unwrap();
        let (status, _, body) = split_response(&raw);
        assert_eq!(status, 200);
        assert!(collect_chat_stream(&body).done, "{body}");
        assert_eq!(h.prompts.lock().unwrap().len(), 1, "a request without a client was served");
    }

    #[test]
    fn poisoned_lane_engine_is_dropped_without_reuse() {
        let h = Arc::new(lane_harness(2));
        h.tier.lock().unwrap().poisoned = true;
        // Empty scripted replies triggers a lane session error with `is_poisoned() == true`.
        let (status, _v) = h.chat("");
        assert_ne!(status, 200);
        let t0 = Instant::now();
        let dropped = loop {
            let state_ok = {
                let s = h.state.slot.lock().unwrap();
                s.engine.is_none()
                    && s.resident_idx.is_none()
                    && s.active_requests == 0
                    && matches!(s.lifecycle, Lifecycle::Failed(_))
            };
            if state_ok {
                break true;
            }
            if t0.elapsed() >= Duration::from_secs(5) {
                break false;
            }
            thread::sleep(Duration::from_millis(10));
        };
        assert!(dropped, "poisoned lane engine was not discarded from slot");
    }

    /// A request that comes while the engine closes behind another one's failure had no part in it: the model is
    /// loaded again for it, unless the card must stay closed.
    #[test]
    fn a_request_beside_a_failed_one_waits_for_the_next_load() {
        for teardown in [None, Some("injected synDeviceRelease failure".to_string())] {
            // (its model has no files, so the load itself is what the second request is told of)
            let (h, told) = (Arc::new(lane_harness(2)), teardown.clone().unwrap_or("no config.json".into()));
            let (closes, closing) = std::sync::mpsc::channel();
            let (go, gate) = std::sync::mpsc::channel();
            {
                let mut t = h.tier.lock().unwrap();
                (t.poisoned, t.drop_teardown_err, t.drop_gate) = (true, teardown, Some((closes, gate)));
            }
            let ask = || thread::spawn({ let h = Arc::clone(&h); move || h.chat("") });
            let failed = ask();
            closing.recv_timeout(Duration::from_secs(10)).unwrap();
            well(&h, true);
            let beside = ask();
            let t0 = Instant::now();
            while h.state.lanes.oldest(0).is_none() {
                assert!(t0.elapsed() < Duration::from_secs(10), "the second request never waited");
                thread::sleep(Duration::from_millis(2));
            }
            go.send(()).unwrap();
            assert_ne!(failed.join().unwrap().0, 200);
            let (status, reply) = beside.join().unwrap();
            assert!(status == 503 && reply.dump().contains(&told), "{status} {}", reply.dump());
            // (a model that did not load again is no closed card)
            well(&h, !told.contains("injected"));
        }
    }

    /// `GET /health` calls the server well, or tells in one word that its card is closed for good.
    fn well(h: &Harness, yes: bool) {
        for path in ["/health", "/v1/health"] {
            let (status, body) = h.get(path);
            let v = json::parse_json(&body).unwrap();
            if yes {
                assert_eq!((status, body.as_str()), (200, r#"{"status":"ok"}"#), "{path}");
            } else {
                assert_eq!((status, s(&v, &["status"]), s(&v, &["reason"])), (503, "error", "card_closed"), "{path}");
                assert!(!body.contains("injected"), "{path} tells the fault: {body}");
            }
        }
    }

    /// A client that waits for a server to start, or to load a model again, never takes it for one that has
    /// to be started again.
    #[test]
    fn a_server_that_loads_is_well() {
        let h = harness();
        for state in [Lifecycle::Parked, Lifecycle::Loading(0), Lifecycle::Ready(0), Lifecycle::Failed("load failed: no config.json".into()), Lifecycle::Loading(0)] {
            h.state.slot.lock().unwrap().lifecycle = state;
            well(&h, true);
        }
    }

    #[test]
    fn failed_teardown_blocks_subsequent_card_reuse() {
        let h = Arc::new(lane_harness(2));
        {
            let mut t = h.tier.lock().unwrap();
            t.poisoned = true;
            t.drop_teardown_err = Some("injected synDeviceRelease failure".into());
        }
        let (status, _v) = h.chat("");
        assert_ne!(status, 200);
        let t0 = Instant::now();
        let failed_msg = loop {
            let td = h.state.slot.lock().unwrap().teardown_failed.clone();
            if let Some(msg) = td {
                break Some(msg);
            }
            if t0.elapsed() >= Duration::from_secs(5) {
                break None;
            }
            thread::sleep(Duration::from_millis(10));
        };
        let msg = failed_msg.expect("teardown_failed was not recorded");
        assert!(msg.contains("injected synDeviceRelease failure"), "{msg}");
        let s = h.state.slot.lock().unwrap();
        assert!(s.admin_parked);
        assert!(matches!(s.lifecycle, Lifecycle::Failed(ref why) if why.contains("injected synDeviceRelease failure")));
        drop(s);
        // The next request and the state of the engine say in words what to do.
        let said = "the card is closed after a fault; restart the server (";
        let (status, reply) = h.chat("");
        assert!(status == 503 && reply.dump().contains(said), "{status} {}", reply.dump());
        let state = json::parse_json(&h.get("/gaudium/engine").1).unwrap();
        assert_eq!(self::s(&state, &["state"]), "failed");
        assert!(self::s(&state, &["last_error"]).starts_with(said), "{}", state.dump());
        well(&h, false);

        let err = h
            .state
            .ensure_loaded_using(0, false, &|| false, &|| false, |_cfg| {
                panic!("must not reopen card after failed teardown")
            })
            .unwrap_err();
        assert!(err.contains("injected synDeviceRelease failure"), "{err}");
    }

    /// Reading a checkpoint's description takes milliseconds, which a request to a loaded model must not wait for.
    #[test]
    fn a_loaded_model_is_not_asked_for_its_probes_again() {
        let h = harness();
        let asked = || direct::PROBES_ASKED.with(|n| n.get());
        let before = asked();
        for _ in 0..3 {
            h.state.ensure_loaded(0, false).unwrap();
        }
        assert_eq!(asked(), before);
        // a load does ask (this one then fails: the harness has no checkpoint)
        {
            let mut s = h.state.slot.lock().unwrap();
            (s.engine, s.resident_idx, s.lifecycle) = (None, None, Lifecycle::Parked);
        }
        h.state.ensure_loaded(0, false).unwrap_err();
        assert_eq!(asked(), before + 1);
    }

    /// A server with `--exit-on-card-fault dir` whose engine fails and does not close.
    fn faulty(dir: Option<&Path>) -> Harness {
        let mut h = harness();
        Arc::get_mut(&mut h.state).unwrap().cfg.exit_on_card_fault = dir.map(Path::to_path_buf);
        let mut t = h.tier.lock().unwrap();
        (t.poisoned, t.drop_teardown_err) = (true, Some("injected device failure".into()));
        drop(t);
        h
    }

    #[test]
    fn only_a_server_told_so_leaves_behind_a_card_fault_and_not_a_third_time() {
        let dir = std::env::temp_dir().join(format!("gaudium-exit-decision-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (told, leaves) in [(false, false), (true, true), (true, true), (true, false)] {
            let h = faulty(told.then_some(&dir));
            assert!(!h.state.fault_exit.due_beside(false));
            assert_ne!(h.chat("").0, 200);
            assert_eq!(h.state.fault_exit.due_beside(false), leaves);
            assert!(!h.state.fault_exit.due_beside(true), "it left while its worker may hold the card");
            // Until it is gone, and where it stays, it tells the reason.
            let (status, reply) = h.chat("");
            let said = "the card is closed after a fault; restart the server (";
            assert!(status == 503 && reply.dump().contains(said), "{status} {}", reply.dump());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A request whose step named no expert would end the model again each time it comes.
    #[test]
    fn a_request_the_card_refused_is_refused_before_it_reaches_the_card_again() {
        let h = harness();
        let refused = "step at 7: a step named no expert of the model, as it does when its scores are not finite, and the card refused it (fault 4)";
        let ask = |path: &str, content: &str, extra: &str| {
            let body = format!("{{\"max_tokens\":9,\"messages\":[{{\"role\":\"user\",\"content\":\"{content}\"}}]{extra}}}");
            let (status, body, head) = h.exchange_whole("POST", path, "", &body);
            (status, body, head.to_ascii_lowercase().contains("x-should-retry: false"))
        };
        let (chat, messages) = ("/v1/chat/completions", "/v1/messages");
        let ran = || h.prompts.lock().unwrap().len();
        // The first time the client gets the reason, and is asked not to send it again by itself.
        h.tier.lock().unwrap().fail = Some(refused.into());
        let (status, body, asked) = ask(chat, "Hot?", "");
        assert!(status == 500 && body.contains("named no expert") && asked, "{status} {body}");
        // The second time it doesn't reach the engine, whatever the settings of its reply and the API.
        for (path, extra) in [(chat, ""), (chat, ",\"temperature\":0.7,\"seed\":3"), (messages, "")] {
            let (status, body, asked) = ask(path, "Hot?", extra);
            assert!(status == 422 && body.contains("invalid_request_error") && body.contains("because of this same request") && asked, "{status} {body}");
            assert!(!body.contains("Hot?"));
        }
        // Nor does the chat that goes on from it.
        let on = r#"{"messages":[{"role":"user","content":"Hot?"},{"role":"user","content":"Try again"}]}"#;
        assert_eq!(h.post(chat, on).0, 422);
        let (status, body, _) = ask(chat, "Hot?", ",\"stream\":true");
        assert!(status == 200 && body.contains("because of this same request"), "{status} {body}");
        assert_eq!(ran(), 1);
        // A longer message that begins the same runs, as another prompt does. Refused while it wrote, only the whole request is known.
        for other in ["Hot? Or cold?", "Cold?"] {
            h.script("Yes");
            assert!(matches!(ask(chat, other, ""), (200, _, false)));
        }
        h.script("Yes");
        h.tier.lock().unwrap().fail = Some(refused.into());
        let seeded = ",\"temperature\":0.7,\"seed\":3";
        assert!(matches!(ask(chat, "Warm?", seeded), (500, _, true)));
        assert_eq!(ask(chat, "Warm?", seeded).0, 422);
        h.script("Yes");
        assert!(matches!(ask(chat, "Warm?", ",\"temperature\":0.7,\"seed\":4"), (200, _, false)));
        // Any other failure is told as before, and the request may come again.
        h.tier.lock().unwrap().fail = Some("completion timeout".into());
        assert!(matches!(ask(chat, "Why?", ""), (500, _, false)));
        h.script("Yes");
        assert_eq!(ask(chat, "Why?", "").0, 200);
    }

    /// The same where the engine saw the scores itself. One that a cancelled request may have broken comes once more.
    #[test]
    fn a_request_with_broken_scores_is_told_so_and_not_run_again() {
        use crate::engine::direct_close::Failed;
        let h = harness();
        let ask = |content: &str| {
            let body = format!("{{\"max_tokens\":9,\"messages\":[{{\"role\":\"user\",\"content\":\"{content}\"}}]}}");
            let (status, body, head) = h.exchange_whole("POST", "/v1/chat/completions", "", &body);
            (status, body, head.to_ascii_lowercase().contains("x-should-retry: false"))
        };
        for (content, doubt, then) in [("Hot?", false, 422), ("Cold?", true, 200)] {
            h.tier.lock().unwrap().fail = Some(Failed::not_finite(doubt).to_string());
            let (status, body, asked) = ask(content);
            assert!(status == 500 && body.contains("the model's scores for this request are not finite") && asked, "{status} {body}");
            h.script("Yes");
            assert_eq!(ask(content).0, then);
        }
    }

    /// What the card refused while the server read ahead is not read ahead again: that would cost a load.
    #[test]
    fn a_refused_opening_is_not_read_ahead_again() {
        let h = harness_with_cache(Some(Arc::new(crate::cache_ram::SharedCache::new(8 << 30, 256 << 20, false, false))));
        let ran_after = |ids: &[i32]| {
            h.state.turn.chats.lock().unwrap().push(turn_prefill::Ahead::new(0, vec![], ids.to_vec(), Default::default()));
            h.state.idle_work();
            assert!(h.state.slot.lock().unwrap().engine.is_some());
            h.prompts.lock().unwrap().len()
        };
        let refused = "a step named no expert of the model, as it does when its scores are not finite, and the card refused it (fault 4)";
        h.tier.lock().unwrap().fail = Some(refused.into());
        assert_eq!((ran_after(&[1, 2, 3]), ran_after(&[1, 2, 3])), (1, 1));
        h.script("Yes");
        assert_eq!(ran_after(&[1, 2, 4]), 2);
    }

    /// The server of the test below, in a process of its own: its shutdown ends the process.
    #[test]
    fn leaving_server_peer() {
        let Some(dir) = std::env::var_os("FAULT_EXIT_TEST").map(PathBuf::from) else { return };
        let h = faulty(Some(&dir));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let client = thread::spawn(move || {
            let mut c = TcpStream::connect(addr).unwrap();
            let body = r#"{"messages":[{"role":"user","content":"Hi"}]}"#;
            write!(c, "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
            let mut reply = String::new();
            c.read_to_string(&mut reply).unwrap();
            reply
        });
        crate::server::accept_requests(&h.state, &listener);
        let reply = client.join().unwrap();
        assert!(reply.contains("no scripted reply"), "{reply}");
        assert_eq!(crate::server::fault_exit::end_code(false), 0);
        h.state.fault_exit.begin();
        assert!(crate::signals::term_requested());
        std::process::exit(crate::server::fault_exit::end_code(false));
    }

    #[test]
    fn a_server_that_leaves_answers_first_and_ends_with_its_own_code() {
        let dir = std::env::temp_dir().join(format!("gaudium-exit-code-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "--nocapture", concat!(module_path!(), "::leaving_server_peer").strip_prefix("gaudium::").unwrap()])
            .env("FAULT_EXIT_TEST", &dir)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(crate::server::fault_exit::EXIT_CODE), "{out:?}");
        assert!(String::from_utf8_lossy(&out.stderr).contains("restart 1 of at most 2"), "{out:?}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The server of the test below, in a process of its own. A request's thread panics in Rattle code.
    #[cfg(all(feature = "rattle-trial", target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn rattle_panic_server_peer() {
        if std::env::var_os("RATTLE_PANIC_TEST").is_none() {
            return;
        }
        crate::signals::install();
        crate::panic_guard::install().unwrap();
        let h = harness();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let state = Arc::clone(&h.state);
        thread::spawn(move || {
            assert!(TcpStream::connect(addr).is_ok());
            // as a request does while it reads its body and while the card works for it
            let _answering = state.fault_exit.answering();
            gaudium_base::trial_panic(0);
        });
        crate::server::accept_requests(&h.state, &listener);
        let served = crate::server::shut_down(&h.state, &listener, None);
        eprintln!("shut down in order: {}", served.is_ok());
        std::process::exit(crate::server::fault_exit::end_code(served.is_err()));
    }

    #[cfg(all(feature = "rattle-trial", target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn a_panic_in_rattle_code_of_a_request_shuts_the_server_down_in_order() {
        let start = Instant::now();
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "--nocapture", concat!(module_path!(), "::rattle_panic_server_peer").strip_prefix("gaudium::").unwrap()])
            .env("RATTLE_PANIC_TEST", "1")
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        println!("{:?} after {:?}\n{err}", out.status, start.elapsed());
        // (nothing counts the starts of this server, so it stays down; one that is counted is in `panic_tests`)
        assert_eq!(out.status.code(), Some(crate::panic_guard::EXIT_NOT_IN_ORDER), "{err}");
        for words in ["index out of bounds", "shut down in order: true", "nothing counts how often", "no card is open"] {
            assert!(err.contains(words), "{words}: {err}");
        }
        assert!(start.elapsed() < Duration::from_secs(40), "{:?}", start.elapsed());
    }

    /// The server of the test below, in a process of its own, asked to stop by a signal. Its worker is a shell
    /// that holds no card and lasts until the test writes a file.
    #[test]
    fn stopping_server_peer() {
        let Ok(what) = std::env::var("STOP_TEST") else { return };
        let [kind, limit, until] = what.splitn(3, ' ').collect::<Vec<_>>()[..] else { panic!("{what}") };
        crate::engine::direct_left::set_stop_limit(Duration::from_secs(limit.parse().unwrap()));
        crate::signals::install();
        let fault = matches!(kind, "fault" | "panic" | "exits");
        let dir = PathBuf::from(format!("{until}.d"));
        if kind == "exits" {
            std::fs::create_dir_all(&dir).unwrap();
        }
        let mut h = if fault { faulty((kind == "exits").then_some(&dir)) } else { harness() };
        // (as every Direct server, whose failed close is an error of the server)
        Arc::get_mut(&mut h.state).unwrap().comparison = Some(direct::Comparison::WaveSteps);
        let worker = std::process::Command::new("bash")
            .args(["-c", &format!("{}; while [ ! -e '{until}' ]; do sleep 0.05; done; :", if fault { "printf gaudium-fault > /proc/$$/comm" } else { ":" })])
            // (its own output: the test takes the end of the server's for the end of the server)
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let pid = worker.id();
        let (line, _far) = std::os::unix::net::UnixStream::pair().unwrap();
        let mut worker = crate::engine::direct_left::started(worker, std::os::fd::AsFd::as_fd(&line));
        let state = Arc::clone(&h.state);
        let (ready, is) = std::sync::mpsc::channel();
        let hangs = move |with: fn(&mut crate::server::EngineSlot)| {
            thread::spawn(move || {
                let _op = state.card_op.lock().unwrap();
                with(&mut state.slot.lock().unwrap());
                ready.send(()).unwrap();
                loop {
                    thread::park();
                }
            });
            is.recv().unwrap();
        };
        match kind {
            // the worker of a request told a fault; behind it a request ended with a panic, or the server is one
            // that exits to be started again
            "fault" | "panic" | "exits" => {
                assert_ne!(h.chat("").0, 200);
                crate::engine::direct_left::fault_for_test(&mut worker);
                if kind == "panic" {
                    let state = Arc::clone(&h.state);
                    let dies = thread::spawn(move || {
                        let _op = state.card_op.lock().unwrap();
                        let _slot = state.slot.lock().unwrap();
                        let _stop = state.turn.load_stop.lock().unwrap();
                        panic!("a panic of the test");
                    });
                    assert!(dies.join().is_err() && h.state.card_op.is_poisoned() && h.state.slot.is_poisoned());
                }
            }
            // a request, or a load, whose worker neither answers nor ends
            "request" => hangs(|s| (s.engine, s.active_requests) = (None, 1)),
            "load" => hangs(|s| (s.engine, s.lifecycle) = (None, Lifecycle::Loading(0))),
            // a request failed and its worker, which told no fault, is still closing the card
            "failed" => {
                let mut s = h.state.slot.lock().unwrap();
                (s.engine, s.lifecycle) = (None, Lifecycle::Failed("a request failed".into()));
                thread::spawn(move || crate::engine::direct_left::wait_for_test(&mut worker).unwrap());
                while !crate::engine::direct_left::closing() {
                    thread::sleep(Duration::from_millis(1));
                }
            }
            _ => panic!("{kind}"),
        }
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        eprintln!("PEER {} {pid}", listener.local_addr().unwrap().port());
        crate::server::accept_requests(&h.state, &listener);
        let served = crate::server::shut_down(&h.state, &listener, None);
        std::process::exit(crate::server::fault_exit::end_code(served.is_err()));
    }

    /// Whoever stops it, and whatever that does to the processes a server leaves behind: while its worker may
    /// hold the card the server is there up to its limit, says what it waits for, takes no request, and never
    /// ends the worker. That holds behind a panic too, and where a request or a load hangs with the card.
    #[test]
    fn a_server_asked_to_stop_outlives_a_worker_that_holds_the_card() {
        use std::io::BufRead;
        let get = |port: u16, line: &str| {
            let mut c = TcpStream::connect(("127.0.0.1", port)).ok()?;
            write!(c, "{line} HTTP/1.1\r\nHost: test\r\nContent-Length: 2\r\n\r\n{{}}").ok()?;
            let mut reply = String::new();
            c.read_to_string(&mut reply).ok()?;
            (!reply.is_empty()).then_some(reply)
        };
        // (`X`: it has ended and is being removed, as the server sees it too)
        let there = |pid: &str| std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|s| !s.contains(") Z ") && !s.contains(") X "));
        // (what holds the card, the limit of the stop, the stop signals, whether the worker leaves, `/health`
        // before the stop and during it)
        let run = |what: &str, limit: &str, signals: usize, leaves: bool, before: &str, reason: &str| {
            let (kind, unread) = what.strip_suffix(" unread").map_or((what, false), |kind| (kind, true));
            let until = std::env::temp_dir().join(format!("gaudium-stop-{}-{kind}-{signals}-{leaves}-{unread}", std::process::id()));
            let _ = std::fs::remove_file(&until);
            let mut peer = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "--nocapture", concat!(module_path!(), "::stopping_server_peer").strip_prefix("gaudium::").unwrap()])
                .env("STOP_TEST", format!("{kind} {limit} {}", until.display()))
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::piped())
                .spawn()
                .unwrap();
            let mut log = Some(std::io::BufReader::new(peer.stderr.take().unwrap()));
            let mut said = String::new();
            // (the harness of the test may have begun the line)
            let read_to = |log: &mut Option<std::io::BufReader<_>>, said: &mut String, word: &str| loop {
                let at = said.len();
                assert_ne!(log.as_mut().unwrap().read_line(said).unwrap(), 0, "{word}: {said}");
                if let Some((_, l)) = said[at..].split_once(word) {
                    return l.trim().to_string();
                }
            };
            let line = read_to(&mut log, &mut said, "PEER ");
            if unread {
                log = None;
            }
            let (port, worker) = line.split_once(' ').unwrap();
            let port = port.parse::<u16>().unwrap();
            assert!(get(port, "GET /health").unwrap().contains(before), "before the stop");
            let asked = Instant::now();
            for _ in 0..signals {
                assert!(crate::signals::stop_child(&mut peer));
                // it is there, and says why
                let waits = loop {
                    let v = get(port, "GET /health").unwrap_or_default();
                    if v.contains(reason) || asked.elapsed() > Duration::from_secs(10) {
                        break v;
                    }
                    thread::sleep(Duration::from_millis(20));
                };
                let (head, body) = waits.split_once("\r\n\r\n").unwrap_or_else(|| panic!("{kind}: no answer"));
                let v = json::parse_json(body).unwrap();
                assert!(head.contains(" 503 ") && (s(&v, &["status"]), s(&v, &["reason"])) == ("stopping", reason), "{waits}");
                assert!(body.contains(&format!(r#""limit_s":{limit},"#)) && !body.contains(worker), "{body}");
                let refused = get(port, "POST /v1/chat/completions").unwrap();
                assert!(refused.contains(" 503 ") && refused.contains("the server is stopping"), "{refused}");
            }
            if unread {
                // (a message with no reader ends nothing: the server is there after its first words)
                thread::sleep(Duration::from_secs(1));
                assert!(get(port, "GET /health").unwrap().contains(reason) && there(worker));
            } else if leaves {
                read_to(&mut log, &mut said, if signals > 1 { "asked to stop again" } else { "the server stops once" });
                assert!(there(worker) && matches!(peer.try_wait(), Ok(None)), "{said}");
            }
            if leaves {
                std::fs::write(&until, "").unwrap();
            }
            if let Some(log) = &mut log {
                log.read_to_string(&mut said).unwrap();
            }
            let (code, took, left) = (peer.wait().unwrap().code(), asked.elapsed(), !there(worker));
            let _ = std::process::Command::new("kill").args(["-KILL", worker]).stderr(std::process::Stdio::null()).status();
            let _ = (std::fs::remove_file(&until), std::fs::remove_dir_all(format!("{}.d", until.display())));
            // (beside a worker always 0; else the card fault is an error, or asks for a new server)
            let ends_with = match kind {
                "exits" if leaves => crate::server::fault_exit::EXIT_CODE,
                "fault" | "panic" if leaves => 1,
                _ => 0,
            };
            assert_eq!((code, left), (Some(ends_with), leaves), "{what}: {said}");
            assert!(leaves || took >= Duration::from_secs(limit.parse().unwrap()), "{what}: {took:?}");
            if unread {
                return said;
            }
            assert!(leaves || said.contains(&format!("worker {worker} (state ")), "{kind}: {said}");
            assert_eq!(said.contains("the worker has left after"), leaves, "{kind}: {said}");
            said
        };
        let (closed, well) = (r#""reason":"card_closed""#, r#""status":"ok""#);
        thread::scope(|s| {
            for (kind, signals, before) in [("fault", 1, closed), ("fault", 2, closed), ("panic", 1, closed), ("exits", 1, closed), ("failed", 1, well), ("fault unread", 1, closed), ("failed unread", 1, well)] {
                s.spawn(move || run(kind, "60", signals, true, before, "card_closing"));
            }
            for (kind, before, reason, word) in [
                ("fault", closed, "card_closing", "at the end of the longest stop"),
                ("request", well, "request_ending", "ended the work under way"),
                ("load", well, "load_ending", "ended the load of a model"),
                ("exits", closed, "card_closing", "at the end of the longest stop"),
                ("request unread", well, "request_ending", ""),
            ] {
                s.spawn(move || {
                    let said = run(kind, "15", 1, false, before, reason);
                    assert!(said.contains(word), "{said}");
                });
            }
        });
    }

    #[test]
    fn a_server_that_stops_says_what_it_waits_for() {
        use crate::server::fault_exit::Waits;
        let reason = |closed, waits: Option<Waits>| {
            let (status, body) = crate::server::health(closed, waits.map(|w| (Instant::now(), w)));
            let v = json::parse_json(&body).unwrap();
            (status, s(&v, &["status"]).to_string(), v.get("reason").map(|_| s(&v, &["reason"]).to_string()))
        };
        let is = |code, status: &str, reason: &str| (code, status.to_string(), Some(reason.to_string()));
        assert_eq!(reason(false, None), (200, "ok".into(), None));
        assert_eq!(reason(true, None), is(503, "error", "card_closed"));
        for closed in [false, true] {
            for (waits, name) in [(Waits::Close, "card_closing"), (Waits::Load, "load_ending"), (Waits::Request, "request_ending"), (Waits::Rest, "stopping")] {
                assert_eq!(reason(closed, Some(waits)), is(503, "stopping", name));
            }
        }
    }

    /// Before a stop, what a panic left behind stays closed: no request runs on it.
    #[test]
    fn a_lock_behind_a_panic_opens_only_for_a_stop() {
        let h = harness();
        let state = Arc::clone(&h.state);
        let dies = || {
            let state = Arc::clone(&state);
            assert!(thread::spawn(move || { let _op = state.card_op.lock().unwrap(); panic!("a panic of the test") }).join().is_err());
        };
        dies();
        let tries = || std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(state.held(&state.card_op)))).is_ok();
        assert!(!tries() && state.card_op.is_poisoned());
        state.fault_exit.stopped_for_test();
        assert!(tries() && !state.card_op.is_poisoned());
    }


    /// While it reads its prompt or writes, with and without drafts, alone and in a lane: it goes on for a
    /// while, and one that ends by itself then is whole; behind that it ends at its next step and says so.
    #[test]
    fn a_stop_lets_a_running_reply_finish_for_a_while_and_then_ends_it() {
        let ended = |h: &Harness| h.state.cancels.lock().unwrap().values().any(|e| e.ended_by_stop());
        for (lanes, launch) in [(1, 1), (1, 4), (2, 1), (2, 4)] {
            let mut h = harness();
            Arc::get_mut(&mut h.state).unwrap().models[0].lanes = lanes;
            for (held, ago) in [(0, 0), (4, 0), (0, 16), (4, 16)] {
                let what = format!("lanes {lanes}, launch {launch}, held after {held}, stopped {ago} s ago");
                h.script("</think>\n\nabcdefghijklmnopqrstuvwxyz");
                h.tier.lock().unwrap().launch = launch;
                h.hold_after(held);
                let (status, r) = thread::scope(|s| {
                    let run = s.spawn(|| h.chat(""));
                    h.held_request();
                    await_recipe_case("the reply runs", || h.state.cancels.lock().unwrap().values().any(|e| e.runs.load(Ordering::SeqCst)));
                    stops_replies(&h, ago, || {
                        if ago > 0 {
                            await_recipe_case(&what, || ended(&h));
                        } else {
                            thread::sleep(Duration::from_millis(100));
                            assert!(!ended(&h), "{what}");
                        }
                        h.release();
                        run.join().unwrap()
                    })
                });
                let (text, reason) = (s(&r, &["choices", "0", "message", "content"]), s(&r, &["choices", "0", "finish_reason"]));
                assert_eq!(status, 200, "{what}: {}", r.dump());
                if ago == 0 {
                    assert_eq!((text, reason), ("abcdefghijklmnopqrstuvwxyz", "stop"), "{what}");
                } else {
                    assert_eq!(reason, "cancelled", "{what}: {}", r.dump());
                    assert!(!text.contains('z'), "{what}: {text}");
                }
                assert!(h.state.cancels.lock().unwrap().is_empty());
            }
        }
    }

    /// A real reply of an engine that writes 20 tokens a second, on every endpoint, streamed or not; the
    /// request behind it, which has not begun, is refused at once.
    #[test]
    fn a_stop_refuses_what_waits_and_every_endpoint_tells_a_cut_reply() {
        let dir = std::env::temp_dir().join(format!("gaudium-stop-replies-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), HARNESS_CONFIG).unwrap();
        std::fs::write(dir.join("tokenizer.json"), crate::tokenizer::test_tokenizer_json(HARNESS_TOKENS)).unwrap();
        let mut h = harness_with(None, Some((dir.clone(), 20.0)));
        let turn = r#""messages":[{"role":"user","content":"hi"}]"#;
        let said = |mut c: TcpStream| {
            let mut raw = String::new();
            c.read_to_string(&mut raw).unwrap();
            raw
        };
        let entries = |h: &Harness| h.state.cancels.lock().unwrap().len();
        for lanes in [1, 2] {
            await_recipe_case("the last request ended", || Arc::strong_count(&h.state) == 1);
            Arc::get_mut(&mut h.state).unwrap().models[0].lanes = lanes;
            for (path, ask, cut) in [
                ("/v1/chat/completions", turn, r#""finish_reason":"cancelled""#),
                ("/v1/completions", r#""prompt":"hi""#, r#""finish_reason":"cancelled""#),
                ("/completion", r#""prompt":"hi""#, r#""stop_type":"none""#),
                ("/v1/responses", r#""input":"hi""#, r#""status":"cancelled""#),
                // (its protocol has no word for it: as a reply that ran out of tokens)
                ("/v1/messages", turn, r#""stop_reason":"max_tokens""#),
            ] {
                let limit = if path == "/v1/responses" { "max_output_tokens" } else { "max_tokens" };
                for stream in [false, true] {
                    let what = format!("{path}, stream {stream}, lanes {lanes}");
                    let body = format!(r#"{{{ask},"{limit}":400,"stream":{stream}}}"#);
                    // the card is taken: the request waits, and is refused although the stop has just begun. In
                    // the line of the lanes it is so while the card stays taken, and also when it gets a lane in
                    // that moment.
                    for frees in [true, false] {
                        if !frees && lanes == 1 {
                            continue;
                        }
                        let what = format!("{what}, the card gets free {frees}");
                        let op = h.state.card_op.lock().unwrap();
                        let waits = send_raw(&h.state, path, &body);
                        await_recipe_case(&what, || entries(&h) == 1 && (lanes == 1 || h.state.lanes.oldest(0).is_some()));
                        stops_replies(&h, 0, || await_recipe_case(&what, || h.state.cancels.lock().unwrap().values().all(|e| e.ended_by_stop())));
                        let mut op = Some(op);
                        if frees {
                            op.take();
                        }
                        let raw = said(waits);
                        drop(op);
                        assert!(raw.contains("the server is stopping") && !raw.contains("cancelled"), "{what}: {raw}");
                        assert!(stream || raw.contains("HTTP/1.1 503") || raw.contains("HTTP/1.1 529"), "{what}: {raw}");
                        await_recipe_case(&what, || entries(&h) == 0);
                    }
                    // the same request runs
                    let runs = send_raw(&h.state, path, &body);
                    await_recipe_case(&what, || h.state.cancels.lock().unwrap().values().any(|e| e.runs.load(Ordering::SeqCst)));
                    thread::sleep(Duration::from_millis(150));
                    let raw = stops_replies(&h, 16, || said(runs));
                    let flat = raw.replace("\": ", "\":");
                    assert!(raw.contains("HTTP/1.1 200") && flat.contains(cut) && flat.contains(r#""cut":"stop""#) && !raw.contains("the server is stopping"), "{what}: {raw}");
                    await_recipe_case(&what, || entries(&h) == 0);
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn poisoned_serial_engine_is_disposed_without_reuse() {
        let h = harness();
        h.tier.lock().unwrap().poisoned = true;
        // Empty scripted replies triggers a generation error while `is_poisoned() == true`.
        let (status, _v) = h.chat("");
        assert_ne!(status, 200);
        {
            let s = h.state.slot.lock().unwrap();
            assert!(s.engine.is_none(), "poisoned engine must not return to slot");
            assert!(s.resident_idx.is_none());
            assert_eq!(s.active_requests, 0);
            assert!(matches!(s.lifecycle, Lifecycle::Failed(_)));
        }

        // Even with a fresh scripted reply, the slot stays failed and cannot run without reload.
        h.script("Should never execute.");
        let before_prompts = h.prompts.lock().unwrap().len();
        let (status2, _v2) = h.chat("");
        assert_eq!(status2, 503);
        assert_eq!(h.prompts.lock().unwrap().len(), before_prompts);
    }

    #[test]
    fn park_release_and_unload_preserve_latched_teardown_failure() {
        let h = harness();
        {
            let mut t = h.tier.lock().unwrap();
            t.poisoned = true;
            t.drop_teardown_err = Some("injected serial synDeviceRelease failure".into());
        }
        let (status, _v) = h.chat("");
        assert_ne!(status, 200);
        {
            let s = h.state.slot.lock().unwrap();
            assert!(
                s.teardown_failed
                    .as_deref()
                    .is_some_and(|m| m.contains("injected serial synDeviceRelease failure")),
                "{:?}",
                s.teardown_failed
            );
            assert!(s.admin_parked);
            assert!(matches!(
                s.lifecycle,
                Lifecycle::Failed(ref why) if why.contains("injected serial synDeviceRelease failure")
            ));
        }

        for (path, body) in [
            ("/gaudium/engine", r#"{"action":"release"}"#),
            ("/gaudium/engine", r#"{"action":"park"}"#),
            ("/models/unload", "{}"),
        ] {
            let (st, resp) = h.post(path, body);
            assert_eq!(st, 409, "{path} {body} -> {resp}");
            let resp_json = json::parse_json(&resp).unwrap();
            let msg = s(&resp_json, &["error", "message"]);
            assert!(
                msg.contains("injected serial synDeviceRelease failure"),
                "{path} {body}: {msg}"
            );
            let s_guard = h.state.slot.lock().unwrap();
            assert!(s_guard.admin_parked);
            assert!(s_guard.teardown_failed.is_some());
            assert!(matches!(
                s_guard.lifecycle,
                Lifecycle::Failed(ref why) if why.contains("injected serial synDeviceRelease failure")
            ));
        }
    }

    #[test]
    fn poisoned_turn_prefill_engine_is_disposed_without_reuse() {
        let h = harness();
        {
            let mut t = h.tier.lock().unwrap();
            t.poisoned = true;
            t.drop_teardown_err = Some("injected turn_prefill synDeviceRelease failure".into());
        }
        h.state.turn.chats.lock().unwrap().push(crate::server::turn_prefill::Ahead::new(0, vec![], vec![1, 2, 3], Default::default()));
        h.state.idle_work();
        let s = h.state.slot.lock().unwrap();
        assert!(s.engine.is_none(), "poisoned engine must not return to slot");
        assert!(s.resident_idx.is_none());
        assert!(
            s.teardown_failed
                .as_deref()
                .is_some_and(|m| m.contains("injected turn_prefill synDeviceRelease failure")),
            "{:?}",
            s.teardown_failed
        );
        assert!(matches!(
            s.lifecycle,
            Lifecycle::Failed(ref why) if why.contains("injected turn_prefill synDeviceRelease failure")
        ));
    }

    #[test]
    fn failed_load_teardown_blocks_subsequent_opens_even_with_force_unpark() {
        let h = lane_harness(2);
        {
            let mut s = h.state.slot.lock().unwrap();
            s.engine = None;
            s.resident_idx = None;
            s.lifecycle = Lifecycle::Parked;
        }
        let err = h
            .state
            .ensure_loaded_using(0, false, &|| false, &|| false, |cfg| {
                if let Some(slot) = &cfg.teardown_err {
                    *slot.lock().unwrap() = Some("injected load synDeviceRelease failure".into());
                }
                Err("injected weight upload failure".into())
            })
            .unwrap_err();
        assert!(err.contains("injected weight upload failure"), "{err}");
        assert!(err.contains("injected load synDeviceRelease failure"), "{err}");
        {
            let s = h.state.slot.lock().unwrap();
            assert!(s.admin_parked);
            assert!(s
                .teardown_failed
                .as_deref()
                .is_some_and(|m| m.contains("injected load synDeviceRelease failure")));
        }
        // Even an explicit force_unpark attempt must be blocked without invoking loader.
        let err2 = h
            .state
            .ensure_loaded_using(0, true, &|| false, &|| false, |_cfg| {
                panic!("must not reopen card after failed-load teardown failure")
            })
            .unwrap_err();
        assert!(err2.contains("injected load synDeviceRelease failure"), "{err2}");
    }

    #[test]
    fn failed_eager_prepare_teardown_blocks_subsequent_opens() {
        let base = harness();
        let tier = Arc::new(Mutex::new(ScriptedTier {
            recipe_jobs: vec![1],
            recipe_results: VecDeque::from([Err("injected eager compile error".into())]),
            drop_teardown_err: Some("injected eager synDestroy failure".into()),
            ..Default::default()
        }));
        let mut cfg = base.state.cfg.clone();
        cfg.recipe_preparation = RecipePreparation::Eager;
        let m = &base.state.models[0];
        let (chat, _) = ChatTemplate::from_parts(chat::TEST_TEMPLATE, None).unwrap();
        let model = RegisteredModel {
            id: m.id.clone(),
            dir: m.dir.clone(),
            spec: m.spec.clone(),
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
            lanes: 1,
            cards: 1,
            text: ModelText::synthetic(PathBuf::from("/nonexistent")),
            is_embedding: false,
            embed_batch: crate::engine::embed::DEFAULT_EMBED_BATCH,
            pooling: crate::model_spec::PoolingType::Last,
            switch_hold: Duration::ZERO,
        };
        let state = Arc::new(AppState {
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
                engine: None,
                resident_idx: None,
                lifecycle: Lifecycle::Parked,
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
                decode_recipes: VecDeque::new(),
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
        let tok = Arc::clone(&state.models[0].tokenizer);
        let spec = state.models[0].spec.clone();
        let tier_c = Arc::clone(&tier);
        let err = state
            .ensure_loaded_using_with_stop(0, false, &|| false, &|| false, &|| true, &|_| true, move |_| {
                Ok(Box::new(ScriptedEngine {
                    spec,
                    tok,
                    replies: Arc::new(Mutex::new(VecDeque::new())),
                    prompts: Arc::new(Mutex::new(Vec::new())),
                    pending_images: Vec::new(),
                    images: Arc::new(Mutex::new(Vec::new())),
                    held: Vec::new(),
                    prefix: Default::default(),
                    tier: tier_c,
                }) as Box<dyn GenEngine>)
            })
            .unwrap_err();
        assert!(err.contains("eager recipe preparation"), "{err}");
        assert!(err.contains("injected eager synDestroy failure"), "{err}");
        let err2 = state
            .ensure_loaded_using(0, true, &|| false, &|| false, |_| {
                panic!("must not reopen after eager-prepare teardown failure")
            })
            .unwrap_err();
        assert!(err2.contains("injected eager synDestroy failure"), "{err2}");
    }

    #[test]
    fn failed_engine_drop_with_card_queue_keeps_lock_stuck_without_unlocking() {
        let d = std::env::temp_dir().join(format!("gaudium-http-tdq-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("queue")).unwrap();
        let q = crate::server::card_queue::CardQueue::new(crate::server::card_queue::tests::test_config(&d));
        q.start();
        let w = q.want();
        std::fs::write(d.join("grant"), "").unwrap();
        q.wait_turn(&|| false).unwrap();
        q.begin_load().unwrap();
        q.end_load(true);
        drop(w);
        assert_eq!(q.state(), crate::verified::CsState::CsHeld);

        let h = harness();
        h.tier.lock().unwrap().drop_teardown_err = Some("injected drop synDeviceRelease failure".into());
        let eng = h.state.slot.lock().unwrap().engine.take().unwrap();
        let m = &h.state.models[0];
        let (chat, _) = ChatTemplate::from_parts(chat::TEST_TEMPLATE, None).unwrap();
        let model = RegisteredModel {
            id: m.id.clone(),
            dir: m.dir.clone(),
            spec: m.spec.clone(),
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
            lanes: 1,
            cards: 1,
            text: ModelText::synthetic(PathBuf::from("/nonexistent")),
            is_embedding: false,
            embed_batch: crate::engine::embed::DEFAULT_EMBED_BATCH,
            pooling: crate::model_spec::PoolingType::Last,
            switch_hold: Duration::ZERO,
        };
        let state = Arc::new(AppState {
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            images: None,
            refused: Refusals::new(),
            dfusion: None,
            comparison: None,
            card: Some(Arc::clone(&q)),
            cfg: h.state.cfg.clone(),
            models: vec![model],
            slot: Mutex::new(EngineSlot {
                weight_selection: Default::default(),
                engine: None,
                resident_idx: None,
                lifecycle: Lifecycle::Stopping,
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
                decode_recipes: VecDeque::new(),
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

        let err = state.finish_engine_drop(eng, "park").unwrap_err();
        assert!(err.contains("injected drop synDeviceRelease failure"), "{err}");
        assert_eq!(q.state(), crate::verified::CsState::CsStuck);
        assert!(d.join("holder").exists(), "queue holder lock must stay held");
        let calls = std::fs::read_to_string(d.join("calls")).unwrap_or_default();
        assert!(!calls.contains("unlock"), "queue must not unlock: {calls}");
        let reopen_err = state
            .ensure_loaded_using(0, true, &|| false, &|| false, |_| {
                panic!("must not reopen while teardown_failed is latched")
            })
            .unwrap_err();
        assert!(reopen_err.contains("injected drop synDeviceRelease failure"), "{reopen_err}");

        q.shutdown();
        let _ = std::fs::remove_dir_all(&d);
    }


    #[test]
    fn only_admitted_graph_aliases_require_glue() {
        use direct::{Comparison, Route};
        let dir = embed_http_tests::make_temp_model("graph-admission", false, None);
        fs::write(dir.join("config.json"), HARNESS_CONFIG).unwrap();
        fs::write(dir.join("model.safetensors.index.json"), r#"{"weight_map":{}}"#).unwrap();
        let mut cfg = harness().state.cfg.clone();
        cfg.kernels_dir = dir.clone();
        cfg.models = ["graph", "direct"].map(|id| ModelSpecEntry { id: id.into(), dir: dir.clone() }).to_vec();
        cfg.per_model = vec![("graph".into(), ModelRunOptions { own_mtp: true, ..Default::default() })];
        let route = Route::Q3Batch { h6: "unused".into(), profile: None, bytes: 1, beside: None };
        let selection = Comparison::Aliases([("direct".into(), route)].into());
        let check = |cfg: &ServerConfig| {
            launch_checks(cfg, Some(100 << 30), Some(&selection), || {
                crate::kernels::KernelEnv::configure_for_server(&cfg.kernels_dir, false)
            })
        };

        // No MTP head. The graph alias stays refused and the Direct owner still fits.
        let refused = check(&cfg).unwrap();
        assert_eq!(refused.keys().collect::<Vec<_>>(), ["graph"]);
        assert!(refused["graph"].contains("mtp.fc.weight"), "{refused:?}");
        assert!(selection.direct_alias("direct"));
        let mut alone = cfg.clone();
        alone.models.truncate(1);
        assert_eq!(check(&alone).unwrap_err(), refused["graph"]);

        // Missing glue refuses only graph aliases. A graph-only server
        // still has to refuse the start, including when lazy.
        cfg.per_model.clear();
        assert!(cfg.lazy);
        let refused = check(&cfg).unwrap();
        assert_eq!(refused.keys().collect::<Vec<_>>(), ["graph"]);
        assert!(refused["graph"].contains("missing Synapse GC glue library"), "{refused:?}");
        cfg.models.truncate(1);
        assert_eq!(check(&cfg).unwrap_err(), refused["graph"]);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_model_that_does_not_fit_is_refused_by_itself() {
        use direct::{Comparison, Route};
        let mut h = two_model_harness();
        let state = Arc::get_mut(&mut h.state).unwrap();
        let dir = state.models[0].dir.clone();
        let first = state.models[0].id.clone();
        let mut cfg = state.cfg.clone();
        cfg.models = [&first, "other"].map(|id| ModelSpecEntry { id: id.to_string(), dir: dir.clone() }).to_vec();
        let card = 100 << 30;
        let of = |sizes: [u64; 2]| {
            let route = |bytes| Route::Glimmer { h6: "unused".into(), profile: None, bytes, beside: None };
            Comparison::Aliases([(first.clone(), route(sizes[0])), ("other".into(), route(sizes[1]))].into())
        };
        let check = |sizes| launch_checks(&cfg, Some(card), Some(&of(sizes)), || panic!("Direct needs no graph glue"));
        assert!(check([1, 1]).unwrap().is_empty());
        let refused = check([1, card]).unwrap();
        assert_eq!(refused.keys().collect::<Vec<_>>(), ["other"]);
        let why = refused["other"].clone();
        assert!(why.starts_with("other needs 100.00 GiB of card memory"), "{why}");
        // the first model may be the one, and a server without any model does not start
        assert_eq!(check([card, 1]).unwrap().keys().collect::<Vec<_>>(), [&first]);
        let e = check([card, card]).unwrap_err();
        assert_eq!(e.lines().count(), 2, "{e}");
        state.refused = refused;

        // the list says so, its requests end with the numbers, and the model on the card stays there
        let entry = json::parse_json(&state.model_entry_json(1)).unwrap();
        assert_eq!(s(&entry, &["status", "value"]), "failed");
        let row = json::parse_json(&setup::catalog(state)).unwrap();
        assert_eq!(s(&row, &["profiles", "1", "refused"]), why);
        assert!(matches!(at(&row, &["profiles", "0", "refused"]), JsonValue::Null));
        let (status, r) = h.chat(r#","model":"other""#);
        assert_eq!((status, s(&r, &["error", "message"])), (400, why.as_str()));
        assert_eq!(h.state.switch_to(1).unwrap_err(), why);
        assert_eq!(h.state.ensure_loaded(1, true).unwrap_err(), why);
        assert!(matches!(h.state.slot.lock().unwrap().lifecycle, Lifecycle::Ready(0)));
        h.script("Hello.");
        assert_eq!(h.chat("").0, 200);
    }

    /// A plan that is too large refuses its model alone. An option its engine does not have ends the
    /// start, also beside a model that works.
    #[test]
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn a_wrong_option_ends_the_start_and_a_large_plan_does_not() {
        use direct::DirectAliases;
        let dir = std::env::temp_dir().join(format!("gaudium-refused-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let h6 = dir.join("h6");
        fs::write(&h6, b"h6").unwrap();
        let config = crate::engine::gemma4::tests::b31_config().replacen(r#""vocab_size""#, r#""max_position_embeddings": 262144, "vocab_size""#, 1);
        fs::write(dir.join("config.json"), config).unwrap();
        let ids = ["gemma".to_string()];
        let start = |own: ModelRunOptions| {
            let mut cfg = harness().state.cfg.clone();
            cfg.models = ["gemma", "works"].map(|id| ModelSpecEntry { id: id.into(), dir: dir.clone() }).to_vec();
            cfg.per_model = vec![("gemma".into(), own)];
            let g4 = Some(DirectAliases { ids: &ids, h6: h6.clone(), profile: None });
            direct::routes_of(&cfg, [None, None, None, g4, None, None], None, None, false).map(|routes| routes["gemma"].check_memory("gemma", None))
        };
        let own = |lanes, ctx| ModelRunOptions { parallel: Some(lanes), max_ctx: Some(ctx), ..Default::default() };
        assert_eq!(start(own(1, 8192)), Ok(Ok(())));
        let e = start(ModelRunOptions { lm_head: Some(crate::engine::lm_head::LmHeadPrecision::Fp8), ..own(1, 8192) }).unwrap_err();
        assert!(e.contains("gemma") && e.contains("keeps the readout in BF16"), "{e}");
        let e = start(own(16, 16 * 262_144)).unwrap().unwrap_err();
        assert!(e.starts_with("Direct alias gemma: ") && e.contains("16 lanes of 262144 positions do not fit"), "{e}");
        let _ = fs::remove_dir_all(&dir);
    }

    /// Images that are only the server's default give way to the context, the lanes and the drafter: a command
    /// line that loaded before its model read images still loads, and tells the firmware check of its lanes.
    /// Those the model asks for itself do not.
    #[test]
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn images_by_default_give_way_and_images_asked_for_are_refused_with_the_numbers() {
        use crate::engine::direct_hbm::SCAL_POOLS;
        use crate::verified::VisDevice::VisCard;
        use direct::{DirectAliases, Route};
        let dir = std::env::temp_dir().join(format!("gaudium-left-out-{}", std::process::id()));
        let request = crate::engine::qwen4::direct::fp8_request(&dir);
        crate::engine::qwen4::direct::add_tower(&dir);
        let h6 = dir.join("h6");
        fs::write(&h6, b"h6").unwrap();
        let ids = ["q4".to_string()];
        let checks = std::cell::Cell::new(0);
        // as the server starts, and as it plans the same settings again
        let start = |mut cfg: ServerConfig, card: Option<u64>| {
            let q4 = Some(DirectAliases { ids: &ids, h6: h6.clone(), profile: None });
            let owners = [None, q4, None, None, None, None];
            direct::prepare(&mut cfg, owners.each_ref().map(Option::as_ref)).unwrap();
            let ready = || { checks.set(checks.get() + 1); Ok(()) };
            let routes = direct::planned_routes(&mut cfg, owners, [None, None], Some(&ready), card).unwrap();
            let bytes = if let Route::Q4Batch { bytes, .. } = &routes["q4"] { *bytes } else { 0 };
            (cfg, bytes, routes["q4"].check_memory("q4", card))
        };
        let base = harness().state.cfg.clone();
        let small = |patches| {
            let mut cfg = base.clone();
            (cfg.vision, cfg.vision_max_patches, cfg.prefix_slots) = (true, DEFAULT_VISION_MAX_PATCHES, 0);
            cfg.models = vec![ModelSpecEntry { id: "q4".into(), dir: dir.clone() }];
            let own = ModelRunOptions { parallel: Some(4), max_ctx: Some(4 * 4096), precision: Some(request.precision), fp8_act: request.fp8_act.clone(), vision_patches: patches, ..Default::default() };
            cfg.per_model = vec![("q4".into(), own)];
            cfg
        };
        let own = |cfg: &ServerConfig| {
            let o = &cfg.per_model[0].1;
            (o.vision_patches, o.vision_device, o.parallel, o.max_ctx, o.images_left_out.clone())
        };
        let seen = |cfg: &ServerConfig| vision_plan_of(cfg, "q4", &dir, served_max_ctx(cfg, "q4", &dir)).is_some();

        // cards with room for all of it, for the text alone and for neither
        let (all, most, told) = start(small(None), None);
        assert_eq!((told, own(&all), seen(&all)), (Ok(()), (None, Some(VisCard), Some(4), Some(4 * 4096), None), true));
        let (off, least, told) = start(small(Some(0)), None);
        assert!(told.is_ok() && own(&off).4.is_none() && least < most);
        let [room, text, neither] = [most, least, least - 1].map(|bytes| Some(bytes + SCAL_POOLS));
        assert!(own(&start(small(None), room).0).4.is_none());
        checks.set(0);
        let (left, bytes, told) = start(small(None), text);
        assert!(told.is_ok() && bytes == least && !seen(&left) && own(&left).4.is_some());
        assert_eq!(checks.get(), 1, "the lanes that go without images run on the same firmware");
        // planned again: the same on this card, and with its images where there is room
        assert_eq!(own(&start(left.clone(), text).0), own(&left));
        let (again, bytes, told) = start(left, room);
        assert!(told.is_ok() && bytes == most && seen(&again) && own(&again).4.is_none());
        // what has no room without them either keeps its settings and its refusal
        let (none, _, told) = start(small(None), neither);
        assert!(told.is_err() && seen(&none) && own(&none).4.is_none());
        let (none, _, told) = start(small(Some(4096)), text);
        assert!(told.is_err() && seen(&none) && own(&none).4.is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    /// Default images also give way to what makes several lanes fast. One lane, and a model that asks for its
    /// images, keep them; what they cost is told either way.
    #[test]
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn images_by_default_cost_lanes_no_kept_prompt_and_no_wide_tile() {
        use crate::engine::{direct_beside::Beside, direct_hbm::{no_room, TEST_CARD_BYTES}};
        use direct::{DirectAliases, Route};
        let dir = std::env::temp_dir().join(format!("gaudium-images-cost-{}", std::process::id()));
        crate::engine::qwen4::direct::fp8_request(&dir);
        crate::engine::qwen4::direct::add_tower(&dir);
        let ids = ["q4".to_string()];
        let card = Some(TEST_CARD_BYTES);
        let base = harness().state.cfg.clone();
        // a model with images as planned first and the same without them: is it asked, what is left out, and why
        let settle = |patches, with: Result<Option<Beside>, &str>, without: Option<Beside>| {
            let mut cfg = base.clone();
            (cfg.vision, cfg.vision_max_patches) = (true, DEFAULT_VISION_MAX_PATCHES);
            cfg.models = vec![ModelSpecEntry { id: "q4".into(), dir: dir.clone() }];
            cfg.per_model = vec![("q4".into(), ModelRunOptions { parallel: Some(8), max_ctx: Some(8 * 262_144), vision_patches: patches, ..Default::default() })];
            let q4 = DirectAliases { ids: &ids, h6: dir.join("h6"), profile: None };
            direct::prepare(&mut cfg, [None, Some(&q4), None, None, None, None]).unwrap();
            let before = cfg.per_model[0].1.clone();
            let route = |plan: Result<Option<Beside>, String>| {
                Route::planned("q4", plan, |beside| Route::Q4Batch { h6: "h6".into(), profile: None, bytes: 90 << 30, beside }).unwrap()
            };
            let mut routes = [("q4".to_string(), route(with.map_err(no_room)))].into();
            let plans = std::cell::Cell::new(0);
            direct::leave_out_images(&mut cfg, &mut routes, card, &|_, _| {
                plans.set(plans.get() + 1);
                Some(route(Ok(without.clone())))
            });
            let (now, fits) = (&cfg.per_model[0].1, routes["q4"].check_memory("q4", card));
            assert_eq!((now.parallel, now.max_ctx, &now.draft_model), (before.parallel, before.max_ctx, &before.draft_model));
            let seen = vision_plan_of(&cfg, "q4", &dir, 262_144).is_some();
            assert_eq!(seen, now.images_left_out.is_none(), "images go only with a reason");
            (now.images_left_out.clone(), fits, plans.get())
        };
        let full = Beside { kept: 2, asked: 2, tiles: vec![512], ordered: true, short: false, encoders: 0 };
        let images = |b: Beside| Ok(Some(Beside { encoders: 1131 << 20, short: true, ..b }));
        let refusal = "8 lanes of 262144 positions do not fit: they need 95.93 GiB of HBM and a load may take 95.10";
        let bare = || Some(full.clone());

        // everything fits: nothing is planned twice
        assert_eq!(settle(None, Ok(bare()), bare()), (None, Ok(()), 0));
        // fewer kept positions are no loss of the last one, and what the text has no room for either is no cost
        assert_eq!(settle(None, images(Beside { kept: 1, ..full.clone() }), bare()), (None, Ok(()), 1));
        let narrow = Beside { kept: 0, tiles: vec![256], ordered: false, ..full.clone() };
        assert_eq!(settle(None, images(narrow.clone()), Some(narrow.clone())), (None, Ok(()), 1));
        let cost = Beside { kept: 1, encoders: 1131 << 20, ..full.clone() }.fewer_kept().unwrap();
        assert!(cost.contains("1.10 GiB") && cost.contains("1 of 2"), "{cost}");
        assert!([Beside { encoders: 1, ..full.clone() }, Beside { kept: 1, ..full.clone() }].iter().all(|b| b.fewer_kept().is_none()));
        // each of the three it would give up, and no room at all
        for (with, lost) in [
            (Beside { kept: 0, ..full.clone() }, "all 2 prompt positions each lane keeps"),
            (Beside { tiles: vec![256], ..full.clone() }, "its 512-row prompt tiles"),
            (Beside { ordered: false, ..full.clone() }, "in the order of the prompt tiles"),
        ] {
            let (why, fits, _) = settle(None, images(with.clone()), bare());
            let why = why.unwrap();
            assert!(fits.is_ok() && why.contains(lost) && why.contains("1.10 GiB"), "{why}");
            // asked for: they stay
            assert_eq!(settle(Some(4096), images(with), bare()), (None, Ok(()), 1));
        }
        let (why, fits, _) = settle(None, Err(refusal), bare());
        let why = why.unwrap();
        assert!(fits.is_ok() && why.contains(refusal) && why.starts_with("this model is served without images: "), "{why}");
        let (left, fits, plans) = settle(Some(4096), Err(refusal), bare());
        assert!(left.is_none() && plans == 0 && fits.unwrap_err().contains(refusal));
        // one lane gives up nothing for speed
        assert_eq!(settle(None, Ok(None), None), (None, Ok(()), 0));
        let _ = fs::remove_dir_all(&dir);

        // a request with an image is told the reason, and one with audio where the model hears
        let mut h = harness();
        let m = &mut Arc::get_mut(&mut h.state).unwrap().models[0];
        (m.vision, m.images_left_out) = (None, Some(why.clone()));
        let told = untaken(m);
        assert_eq!((told.visual, told.audio), (Some(why), Some("audio input is not supported by this model".into())));
    }

    /// The starts of the test below, in a process of its own whose displays are on.
    #[test]
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn start_with_displays_peer() {
        use crate::nic::options::{self, OBSERVATORY_FLAG, RADAR_FLAG};
        use direct::DirectAliases;
        let Some(dir) = std::env::var_os("DISPLAYS_TEST").map(PathBuf::from) else { return };
        options::configure(options::Options { radar: true, observatory: true, ..Default::default() });
        let (h6, nic) = (dir.join("h6"), Some(dir.join("nic")));
        let [routes, works] = ["routes", "works"].map(|id| [id.to_string()]);
        let start = |ids: &[&str]| {
            let mut cfg = harness().state.cfg.clone();
            cfg.max_ctx = 8192;
            cfg.models = ids.iter().map(|id| ModelSpecEntry { id: id.to_string(), dir: dir.join(id) }).collect();
            options::begin_load();
            let of = |ids| Some(DirectAliases { ids, h6: h6.clone(), profile: nic.clone() });
            let g4 = of(&works).filter(|_| ids.len() > 1);
            direct::routes_of(&cfg, [of(&routes), None, None, g4, None, None], None, None, false)
                .map(|routes| routes.keys().cloned().collect::<Vec<_>>())
        };
        // beside another model it is served without them, and says why
        assert_eq!(start(&["routes", "works"]), Ok(vec!["routes".to_string(), "works".into()]));
        let off = options::load_notes();
        assert_eq!(off.iter().map(|u| u.flag).collect::<Vec<_>>(), [RADAR_FLAG, OBSERVATORY_FLAG]);
        let why = "--context-radar and --observatory need a staged NIC profile: add --direct-nic <dir> and name a folder with this engine's MME image and the NIC image";
        assert!(off.iter().all(|u| u.why.starts_with(why)), "{off:?}");
        let family = crate::model_spec::ModelFamily::Qwen35Moe;
        let props = crate::server::insight::props_member(Some(&off), "routes", family, true) + &crate::engine::option_support::props_member(Some(&off));
        assert!(props.contains(r#""radar":{"enabled":false,"unavailable":"--context-radar and"#), "{props}");
        assert!(props.contains(r#""options_off":[{"flag":"--observatory""#), "{props}");
        // alone it does not start without what was asked for
        let refused = start(&["routes"]).unwrap_err();
        assert!(refused.contains(why), "{refused}");
    }

    /// A model that routes experts, on images without the readers' own, never keeps the other models of its
    /// server from starting.
    #[test]
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn a_model_whose_images_lack_the_readers_is_served_without_displays() {
        let dir = std::env::temp_dir().join(format!("gaudium-no-readers-{}", std::process::id()));
        let gemma = crate::engine::gemma4::tests::b31_config().replacen(r#""vocab_size""#, r#""max_position_embeddings": 262144, "vocab_size""#, 1);
        let quantized = r#""quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]},"#;
        let experts = crate::engine::moe::tests::QWEN36_MOE_CONFIG;
        assert_eq!(experts.matches(quantized).count(), 1);
        for (id, config) in [("routes", experts.replace(quantized, "")), ("works", gemma)] {
            fs::create_dir_all(dir.join(id)).unwrap();
            fs::write(dir.join(id).join("config.json"), config).unwrap();
        }
        fs::write(dir.join("h6"), b"h6").unwrap();
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "--nocapture", concat!(module_path!(), "::start_with_displays_peer").strip_prefix("gaudium::").unwrap()])
            .env("DISPLAYS_TEST", &dir)
            .env_remove("GAUDIUM_DIRECT_ROUTED_PROFILE")
            .output()
            .unwrap();
        assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"), "{out:?}");
        let log = String::from_utf8_lossy(&out.stderr);
        assert_eq!(log.matches("[nic] Qwen3 is served without what was asked for: ").count(), 1, "{log}");
        fs::remove_dir_all(&dir).unwrap();
    }


}
