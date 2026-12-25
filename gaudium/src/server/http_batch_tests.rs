//! Request batches over real sockets (a child of `http_tests`, whose harness it uses): both
//! shapes, the runner's background rules, cancel and the OpenAI shape's files.

use super::*;

fn tmp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("gaudium-http-batches-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    d
}

/// `h` with a batch store in `dir` and a file store beside it.
fn with_batches(h: Harness, dir: &Path) -> Harness {
    let Harness { state, replies, prompts, images, tier } = h;
    let mut st = Arc::try_unwrap(state).ok().expect("the harness owns its state");
    st.files = Some(Arc::new(
        file_store::FileStore::open(&dir.join("files"), 1 << 30, 1 << 26, 1000).unwrap(),
    ));
    st.batches = Some(Arc::new(
        batches::BatchStore::open(batches::BatchOptions {
            dir: Some(dir.join("batches")),
            ..Default::default()
        })
        .unwrap(),
    ));
    Harness { state: Arc::new(st), replies, prompts, images, tier }
}

fn messages_post(h: &Harness, path: &str, body: &str) -> (u16, JsonValue) {
    let (status, text) = h.exchange_with("POST", path, "anthropic-version: 2023-06-01\r\n", body);
    (status, json::parse_json(&text).unwrap_or_else(|e| panic!("{e:?}: {text}")))
}

fn messages_get(h: &Harness, path: &str) -> (u16, String) {
    h.exchange_with("GET", path, "anthropic-version: 2023-06-01\r\n", "")
}

/// Runs the runner until it finds nothing to do; returns the steps that ran a request.
fn drain(h: &Harness) -> usize {
    let store = h.state.batches.clone().unwrap();
    let mut n = 0;
    while batches::step(&h.state, &store) {
        n += 1;
        assert!(n < 100, "the runner does not stop");
    }
    n
}

#[test]
fn batches_are_off_without_a_directory() {
    let h = harness();
    let (status, v) = messages_post(&h, "/v1/messages/batches", r#"{"requests":[]}"#);
    assert_eq!(status, 400);
    assert!(v.dump().contains("--batch-dir"), "{}", v.dump());
    let (status, text) = h.post("/v1/batches", "{}");
    assert_eq!(status, 400);
    assert!(text.contains("--batch-dir"), "{text}");
}

#[test]
fn a_messages_batch_runs_behind_interactive_work_and_returns_its_results() {
    let dir = tmp_dir("messages");
    let h = with_batches(harness(), &dir);
    let req = |cid: &str, extra: &str| {
        format!(r#"{{"custom_id":"{cid}","params":{{"max_tokens":64,{extra}"messages":[{{"role":"user","content":"Hi {cid}"}}]}}}}"#)
    };
    // refusals before anything is stored
    for (body, why) in [
        (format!(r#"{{"requests":[{},{}]}}"#, req("a", ""), req("a", "")), "used twice"),
        (format!(r#"{{"requests":[{}]}}"#, req("a b", "")), "custom_id"),
        (format!(r#"{{"requests":[{}]}}"#, req("a", r#""stream":true,"#)), "not streamed"),
    ] {
        let (status, v) = messages_post(&h, "/v1/messages/batches", &body);
        assert_eq!(status, 400, "{body}");
        assert!(v.dump().contains(why), "{}", v.dump());
    }
    let body = format!(
        r#"{{"requests":[{},{},{}]}}"#,
        req("one", ""),
        req("bad", r#""temperature":"hot","#),
        req("two", "")
    );
    let (status, v) = messages_post(&h, "/v1/messages/batches", &body);
    assert_eq!(status, 200, "{}", v.dump());
    let id = s(&v, &["id"]).to_string();
    assert!(id.starts_with("msgbatch_"));
    assert_eq!(s(&v, &["processing_status"]), "in_progress");
    assert_eq!(at(&v, &["request_counts", "processing"]).as_u64(), Some(3));
    // an interactive request waiting, or a model that is not resident: nothing runs
    h.state.slot.lock().unwrap().waiting[0] = 1;
    assert_eq!(drain(&h), 0);
    h.state.slot.lock().unwrap().waiting[0] = 0;
    h.state.slot.lock().unwrap().admin_parked = true;
    assert_eq!(drain(&h), 0);
    h.state.slot.lock().unwrap().admin_parked = false;
    // the batch's requests are no activity to the idle rules
    let quiet = Instant::now() - Duration::from_secs(600);
    h.state.slot.lock().unwrap().last_activity = quiet;
    h.script("</think>\n\nfirst answer");
    h.script("</think>\n\nsecond answer");
    assert_eq!(drain(&h), 3);
    assert_eq!(h.state.slot.lock().unwrap().last_activity, quiet);
    assert!(h.prompts.lock().unwrap().iter().any(|p| p.contains("Hi two")));
    let (status, text) = messages_get(&h, &format!("/v1/messages/batches/{id}"));
    assert_eq!(status, 200, "{text}");
    let v = json::parse_json(&text).unwrap();
    assert_eq!(s(&v, &["processing_status"]), "ended");
    assert_eq!(at(&v, &["request_counts", "succeeded"]).as_u64(), Some(2));
    assert_eq!(at(&v, &["request_counts", "errored"]).as_u64(), Some(1));
    assert!(s(&v, &["results_url"]).ends_with(&format!("/v1/messages/batches/{id}/results")));
    let (status, text) = messages_get(&h, &format!("/v1/messages/batches/{id}/results"));
    assert_eq!(status, 200, "{text}");
    let lines: Vec<JsonValue> = text.lines().map(|l| json::parse_json(l).unwrap()).collect();
    assert_eq!(lines.len(), 3, "{text}");
    let by = |cid: &str| lines.iter().find(|l| s(l, &["custom_id"]) == cid).unwrap();
    assert_eq!(s(by("one"), &["result", "type"]), "succeeded");
    assert_eq!(s(by("one"), &["result", "message", "type"]), "message");
    assert!(by("two").dump().contains("second answer"), "{}", by("two").dump());
    assert_eq!(s(by("bad"), &["result", "type"]), "errored");
    assert_eq!(s(by("bad"), &["result", "error", "type"]), "error");
    // listed, then deleted
    let (status, text) = messages_get(&h, "/v1/messages/batches?limit=5");
    assert_eq!(status, 200);
    assert!(text.contains(&id) && text.contains("\"has_more\":false"), "{text}");
    let (status, _) = h.exchange_with("DELETE", &format!("/v1/messages/batches/{id}"), "anthropic-version: 2023-06-01\r\n", "");
    assert_eq!(status, 200);
    assert_eq!(messages_get(&h, &format!("/v1/messages/batches/{id}")).0, 404);
    let _ = fs::remove_dir_all(&dir);
}

/// A stop of the server cuts a batch request, while it waits for the card or while it runs, or refuses it:
/// it gets no result then, and the next start of the server runs it again.
#[test]
fn a_batch_request_that_a_stop_ends_runs_again() {
    let dir = tmp_dir("stop");
    let h = with_batches(harness(), &dir);
    let body = r#"{"requests":[{"custom_id":"cut","params":{"max_tokens":64,"messages":[{"role":"user","content":"Hi cut"}]}}]}"#;
    let (status, v) = messages_post(&h, "/v1/messages/batches", body);
    assert_eq!(status, 200, "{}", v.dump());
    let id = s(&v, &["id"]).to_string();
    let store = h.state.batches.clone().unwrap();
    let count = |what: &str| {
        let (status, text) = messages_get(&h, &format!("/v1/messages/batches/{id}"));
        assert_eq!(status, 200, "{text}");
        at(&json::parse_json(&text).unwrap(), &["request_counts", what]).as_u64()
    };
    let ended = || h.state.cancels.lock().unwrap().values().any(|e| e.ended_by_stop());
    // it waits: another one has the card
    let turn = h.state.turns.acquire(0, || Some(0), TurnLimits::default);
    std::thread::scope(|sc| {
        let runner = sc.spawn(|| batches::step(&h.state, &store));
        await_recipe_case("the batch request waits", || h.state.slot.lock().unwrap().waiting[0] > 0);
        stops_replies(&h, 0, || runner.join().unwrap());
    });
    drop(turn);
    assert_eq!((count("processing"), count("errored")), (Some(1), Some(0)));
    assert!(h.prompts.lock().unwrap().is_empty(), "it never reached the engine");
    // it runs
    h.script("</think>\n\ncut in the middle of this");
    h.hold_after(4);
    std::thread::scope(|sc| {
        let runner = sc.spawn(|| batches::step(&h.state, &store));
        h.held_request();
        stops_replies(&h, 16, || {
            await_recipe_case("the stop ends it", ended);
            h.release();
            runner.join().unwrap()
        });
    });
    assert_eq!((count("processing"), count("succeeded")), (Some(1), Some(0)));
    // the next start
    h.script("</think>\n\nthe whole answer");
    assert_eq!(drain(&h), 1);
    assert_eq!((count("processing"), count("succeeded")), (Some(0), Some(1)));
    let (_, text) = messages_get(&h, &format!("/v1/messages/batches/{id}/results"));
    assert!(text.contains("the whole answer") && !text.contains("cut in"), "{text}");
    let _ = fs::remove_dir_all(&dir);
}

/// A batch request that waits for the card's turn longer than the runner's poll (a slow engine, a
/// loaded host) is its job's own request, not interactive work: it runs once and keeps its
/// answer. (Its wait ticket counted as an interactive request: the runner gave the job back and
/// ran it again.)
#[test]
fn a_batch_request_waiting_for_its_turn_does_not_preempt_its_own_job() {
    let dir = tmp_dir("own-wait");
    let h = with_batches(harness(), &dir);
    let body = r#"{"requests":[{"custom_id":"slow","params":{"max_tokens":64,"messages":[{"role":"user","content":"Hi slow"}]}}]}"#;
    let (status, v) = messages_post(&h, "/v1/messages/batches", body);
    assert_eq!(status, 200, "{}", v.dump());
    let id = s(&v, &["id"]).to_string();
    h.script("</think>\n\nthe only answer");
    let store = h.state.batches.clone().unwrap();
    // the card's turn is taken: the job's request waits for it, past several runner polls
    let turn = h.state.turns.acquire(0, || Some(0), TurnLimits::default);
    std::thread::scope(|sc| {
        let runner = sc.spawn(|| batches::step(&h.state, &store));
        let t0 = Instant::now();
        while h.state.slot.lock().unwrap().waiting[0] == 0 {
            assert!(t0.elapsed() < Duration::from_secs(10), "the job's request never waited");
            std::thread::sleep(Duration::from_millis(5));
        }
        std::thread::sleep(Duration::from_millis(300));
        assert!(!h.state.interactive_waiting(), "the job's own request is not interactive work");
        drop(turn);
        assert!(runner.join().unwrap(), "the job ran");
    });
    assert!(!batches::step(&h.state, &store), "nothing was given back to run again");
    let (status, text) = messages_get(&h, &format!("/v1/messages/batches/{id}"));
    assert_eq!(status, 200, "{text}");
    let v = json::parse_json(&text).unwrap();
    assert_eq!(s(&v, &["processing_status"]), "ended", "{text}");
    assert_eq!(at(&v, &["request_counts", "succeeded"]).as_u64(), Some(1), "{text}");
    let runs = h.prompts.lock().unwrap().iter().filter(|p| p.contains("Hi slow")).count();
    assert_eq!(runs, 1, "the request ran once");
    // an interactive request waiting still preempts
    h.state.slot.lock().unwrap().waiting[0] = 1;
    assert!(h.state.interactive_waiting());
    h.state.slot.lock().unwrap().waiting[0] = 0;
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_canceled_batch_ends_its_pending_requests_and_survives_a_restart() {
    let dir = tmp_dir("cancel");
    let h = with_batches(harness(), &dir);
    let body = r#"{"requests":[{"custom_id":"x","params":{"max_tokens":8,"messages":[{"role":"user","content":"x"}]}},
                               {"custom_id":"y","params":{"max_tokens":8,"messages":[{"role":"user","content":"y"}]}}]}"#;
    let (_, v) = messages_post(&h, "/v1/messages/batches", body);
    let id = s(&v, &["id"]).to_string();
    let (status, v) = messages_post(&h, &format!("/v1/messages/batches/{id}/cancel"), "");
    assert_eq!(status, 200);
    assert_eq!(s(&v, &["processing_status"]), "ended");
    assert_eq!(at(&v, &["request_counts", "canceled"]).as_u64(), Some(2));
    assert!(at(&v, &["cancel_initiated_at"]).as_str().is_some());
    assert_eq!(drain(&h), 0);
    // read back from disk
    let again = batches::BatchStore::open(batches::BatchOptions {
        dir: Some(dir.join("batches")),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(again.count(), 1);
    let (status, text) = messages_get(&h, &format!("/v1/messages/batches/{id}/results"));
    assert_eq!(status, 200);
    assert_eq!(text.matches("\"canceled\"").count(), 2, "{text}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn an_openai_batch_reads_its_input_file_and_writes_its_output_files() {
    let dir = tmp_dir("openai");
    let h = with_batches(harness(), &dir);
    let files = h.state.files.clone().unwrap();
    let input = "{\"custom_id\":\"c1\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{\"messages\":[{\"role\":\"user\",\"content\":\"Q1\"}]}}\n\
                 {\"custom_id\":\"c2\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{\"temperature\":\"hot\",\"messages\":[{\"role\":\"user\",\"content\":\"Q2\"}]}}\n";
    let owner = file_store::Owner::everyone();
    let f = files.create(&owner, "in.jsonl", Some("application/jsonl"), "batch", true, input.as_bytes()).unwrap();
    let wrong = files
        .create(&owner, "bad.jsonl", None, "batch", true, b"{\"custom_id\":\"c\",\"method\":\"POST\",\"url\":\"/v1/embeddings\",\"body\":{}}\n")
        .unwrap();
    let make = |fid: &str| format!(r#"{{"input_file_id":"{fid}","endpoint":"/v1/chat/completions","completion_window":"24h","metadata":{{"k":"v"}}}}"#);
    let (status, text) = h.post("/v1/batches", &make(&wrong.id));
    assert_eq!(status, 400);
    assert!(text.contains("url must be the batch's endpoint"), "{text}");
    let (status, text) = h.post("/v1/batches", &make(&f.id));
    assert_eq!(status, 200, "{text}");
    let v = json::parse_json(&text).unwrap();
    let id = s(&v, &["id"]).to_string();
    assert_eq!(s(&v, &["object"]), "batch");
    assert_eq!(s(&v, &["status"]), "in_progress");
    assert_eq!(s(&v, &["metadata", "k"]), "v");
    h.script("</think>\n\nanswer one");
    assert_eq!(drain(&h), 2);
    let (status, text) = h.get(&format!("/v1/batches/{id}"));
    assert_eq!(status, 200);
    let v = json::parse_json(&text).unwrap();
    assert_eq!(s(&v, &["status"]), "completed", "{text}");
    assert_eq!(at(&v, &["request_counts", "completed"]).as_u64(), Some(1));
    assert_eq!(at(&v, &["request_counts", "failed"]).as_u64(), Some(1));
    let out = s(&v, &["output_file_id"]).to_string();
    let err = s(&v, &["error_file_id"]).to_string();
    let (status, text) = h.get(&format!("/v1/files/{out}/content"));
    assert_eq!(status, 200);
    let line = json::parse_json(text.trim()).unwrap();
    assert_eq!(s(&line, &["custom_id"]), "c1");
    assert_eq!(at(&line, &["response", "status_code"]).as_u64(), Some(200));
    assert!(s(&line, &["response", "body", "choices", "0", "message", "content"]).contains("answer one"));
    let (_, text) = h.get(&format!("/v1/files/{err}/content"));
    let line = json::parse_json(text.trim()).unwrap();
    assert_eq!(s(&line, &["custom_id"]), "c2");
    assert_eq!(s(&line, &["error", "code"]), "request_failed");
    let (status, text) = h.get("/v1/batches?limit=1");
    assert_eq!(status, 200);
    assert!(text.contains(&id) && text.contains("\"object\":\"list\""), "{text}");
    let _ = fs::remove_dir_all(&dir);
}

/// A request for a model the server refuses ends with the refusal, and those behind it run.
#[test]
fn a_batch_request_for_a_refused_model_ends_with_the_refusal() {
    let dir = tmp_dir("refused");
    let mut h = with_batches(two_model_harness(), &dir);
    let why = "other needs 100.00 GiB of card memory";
    Arc::get_mut(&mut h.state).unwrap().refused.insert("other".into(), why.into());
    let request = |id: &str, model: &str| format!(r#"{{"custom_id":"{id}","params":{{"max_tokens":64{model},"messages":[{{"role":"user","content":"Q"}}]}}}}"#);
    let body = format!(
        r#"{{"requests":[{},{}]}}"#,
        request("refused", r#","model":"other""#),
        request("runs", &format!(r#","model":"{}""#, h.state.models[0].id)),
    );
    let (status, v) = messages_post(&h, "/v1/messages/batches", &body);
    assert_eq!(status, 200, "{}", v.dump());
    let id = s(&v, &["id"]).to_string();
    h.script("</think>\n\nanswer");
    assert_eq!(drain(&h), 2);
    let (_, text) = messages_get(&h, &format!("/v1/messages/batches/{id}/results"));
    let lines: Vec<_> = text.lines().map(|l| json::parse_json(l).unwrap()).collect();
    let kind = |i: usize| (s(&lines[i], &["custom_id"]), s(&lines[i], &["result", "type"]));
    assert_eq!([kind(0), kind(1)], [("refused", "errored"), ("runs", "succeeded")], "{text}");
    assert!(lines[0].dump().contains(why), "{text}");
    assert!(matches!(h.state.slot.lock().unwrap().lifecycle, Lifecycle::Ready(0)));
}
