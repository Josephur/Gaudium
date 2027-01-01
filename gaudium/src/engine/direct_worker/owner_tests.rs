//! Tests of the worker link with a scripted engine as the owner.
//!
//! No device, runtime libraries, model files, external queue or listening socket.
//! Re-exec this exact unit test with one private socket for the owner endpoint.
use super::*;
use crate::{
    engine::qwen4::tests::spec_35b,
    nic::insight::{Item, ProbeFrame, RadarFrame},
};

/// What the test owner reports parking did for a request that resumed `rows`.
fn parked(rows: u64) -> crate::engine::shared::park::ParkReport {
    crate::engine::shared::park::ParkReport {
        parked: true,
        park_bytes: 229_310_464,
        park_ms: 0.25,
        restored: true,
        restore_bytes: 229_310_464,
        restore_rows: rows,
        edma: true,
        ..Default::default()
    }
}

struct TestDecode {
    remote: Arc<Remote>,
    spec: ModelSpec,
    /// Whether a step was refused.
    ended: bool,
}

impl GenEngine for TestDecode {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }
    fn max_ctx(&self) -> u64 {
        4096
    }
    fn hbm_bytes(&self) -> [u64; 5] {
        [1, 2, 3, 4, 5]
    }
    fn is_poisoned(&self) -> bool {
        self.ended
    }
    fn prefix_stats(&self) -> Option<PrefixStats> {
        Some(PrefixStats::of_words(std::array::from_fn(|i| i as u64 + 7)))
    }
    fn set_request_images(&mut self, images: Vec<crate::vision::PreparedImage>) -> Result<(), String> {
        images.is_empty().then_some(()).ok_or_else(|| "text only".into())
    }
    fn generate_cancellable(
        &mut self,
        prompt: &[i32],
        p: &GenParams,
        cancel: Option<&AtomicBool>,
        _: &mut dyn FnMut(i32),
    ) -> Result<GenReport, String> {
        if prompt == [101] {
            return Err("rejected before execution".into());
        }
        if prompt == [102] {
            self.ended = true;
            return Err("step refused".into());
        }
        let mut r = GenReport {
            prompt_tokens: prompt.len(),
            ..Default::default()
        };
        if p.cache_prompt && prompt.len() > 2 {
            r.prefix_common = prompt.len() as u64 - 1;
            r.reused_tokens = r.prefix_common - 1;
            r.park = Some(parked(r.reused_tokens));
        }
        if self.remote.prompt_progress(r.reused_tokens, r.reused_tokens).unwrap()
            || self.remote.prompt_progress(prompt.len() as u64, r.reused_tokens).unwrap()
        {
            r.stopped_by_cancel = true;
            return Ok(r);
        }
        for pos in 0..p.max_new {
            if cancel.unwrap().load(Ordering::Acquire) {
                r.stopped_by_cancel = true;
                break;
            }
            let id = if self.remote.needs_row() {
                let mut row = vec![0xC1A0u16; VOCAB]; // -20.0 lies beyond the sampling window
                if prompt == [202] && pos == 1 {
                    // 80-way tie at 3.5 -> spills past top-64, MUST trigger NEED_ROW exact fallback!
                    for k in 0..80 {
                        row[k * 2000 + 5] = 0x4060; // 3.5
                    }
                } else {
                    row[10] = 0x4080; // 4.0
                    row[25] = 0x4060; // 3.5
                    row[40] = 0x4040; // 3.0
                }
                if self.remote.wants_shortlist() {
                    let sl = crate::engine::qwen4::direct::shortlist::extract_shortlist_cpu(
                        &row,
                        crate::engine::qwen4::direct::shortlist::SHORTLIST_CH,
                    );
                    match self.remote.pick_shortlist(10, &sl).unwrap() {
                        PickReply::Token(tok) => tok,
                        PickReply::NeedRow => self
                            .remote
                            .pick(10, &row)
                            .unwrap()
                            .ok_or("host picker error")?,
                        PickReply::Rejected => return Err("host picker error".into()),
                    }
                } else {
                    self.remote
                        .pick(10, &row)
                        .unwrap()
                        .ok_or("host picker error")?
                }
            } else {
                10 + pos as i32
            };
            if pos > 0 {
                if let Some(t) = &p.insight {
                    let base = t.base();
                    let step = pos - 1;
                    let gen_from = base + step;
                    t.push(Item::Radar(RadarFrame {
                        step,
                        gen_from,
                        gen_to: gen_from + 1,
                        chunk_tokens: 32,
                        scores: vec![1, -3, 9],
                        exp: -3,
                        core_us: 17.,
                    }));
                    t.push(Item::Probes(ProbeFrame {
                        step,
                        base,
                        gen_from,
                        values: vec![vec![-1., step as f32]],
                        core_us: 33.,
                    }));
                }
            }
            r.generated_tokens.push(id);
            if self.remote.block(&[id], 0, p.insight.as_ref()).unwrap() {
                r.stopped_by_cancel = true;
                break;
            }
        }
        r.launches = r.generated_tokens.len().saturating_sub(1) as u64;
        Ok(r)
    }
}

#[test]
fn protocol_peer() {
    let Ok(mode) = std::env::var("DIRECT_OWNER_TEST") else {
        return;
    };
    let socket = UnixStream::from(io::stdin().as_fd().try_clone_to_owned().unwrap());
    let remote = Arc::new(Remote {
        wire: Mutex::new(Link::new(socket).unwrap()),
        rows: AtomicBool::new(false),
        shortlist: AtomicBool::new(false),
        previews: AtomicBool::new(false),
        steer_dose: std::sync::atomic::AtomicU32::new(0),
        steer_mode: std::sync::atomic::AtomicU8::new(0),
        steer_live_override: AtomicBool::new(false),
        steer_auto: Mutex::new(None),
        queue_member: None,
    });
    let mut engine = TestDecode {
        remote: remote.clone(),
        spec: spec_35b(),
        ended: false,
    };
    if mode == "bad-digest" {
        // Send READY with a non-matching steering patch digest, then wait for CLOSE cleanly.
        {
            let mut w = remote.link().unwrap();
            w.tag(READY).unwrap();
            for n in [1u64, 2, 3, 4, 5] {
                w.send(n).unwrap();
            }
            w.send(VERSION).unwrap();
            crate::engine::direct_steer::write_worker_digest(
                &mut *w,
                Some([0xdead_beef, 0xcafe_babe]),
                |l, t| l.tag(t),
                |l, v| l.send(v),
            )
            .unwrap();
            w.flush().unwrap();
            assert_eq!(w.code().unwrap(), CLOSE);
            w.respond(CLOSED).unwrap();
        }
        return;
    }
    remote.serve_blocks(&mut engine, dspine::Kind::DFlash2).unwrap();
    drop(engine);
    if mode == "normal" {
        remote.link().unwrap().respond(CLOSED).unwrap();
    }
}

fn test_worker(mode: &str) -> Worker {
    let (parent, socket) = UnixStream::pair().unwrap();
    parent
        .set_read_timeout(Some(std::time::Duration::from_secs(30)))
        .unwrap();
    let mut link = Link::new(parent).unwrap();
    let child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            concat!(module_path!(), "::protocol_peer")
                .strip_prefix("gaudium::")
                .unwrap(),
        ])
        .env("DIRECT_OWNER_TEST", mode)
        .stdin(Stdio::from(OwnedFd::from(socket)))
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    assert_eq!(link.code().unwrap(), READY);
    let ledger = std::array::from_fn(|_| link.recv().unwrap());
    assert_eq!(ledger, [1, 2, 3, 4, 5]);
    assert_eq!(link.recv().unwrap(), VERSION);
    assert_eq!(link.code().unwrap(), 0);
    Worker {
        // (a load without a drafter)
        ds: dspine::Client::qwen4(&EngineConfig::new("model".into(), "kernels".into()), &crate::engine::qwen4::tests::spec_35b(), None, false).unwrap(),
        child: direct_left::Launched::for_test(child),
        link,
        spec: spec_35b(),
        state: State::Idle,
        ledger,
        live: LiveReporter::in_memory("test", "test", "test"),
        teardown: Teardown::default(),
        repeats: Repeats::alone(),
        together: false,
        _wide: None,
    }
}

#[test]
fn real_socket_reuses_the_owner_for_radar_probes_plain_generation_and_cancellation() {
    let mut engine = test_worker("normal");
    let tap = InsightTap::new();
    tap.set_base(11);
    let mut p = GenParams {
        max_new: 3,
        insight: Some(tap.clone()),
        ..Default::default()
    };
    let mut streamed = Vec::new();
    let r = engine
        .generate_cancellable(&[1], &p, None, &mut |id| streamed.push(id))
        .unwrap();
    assert_eq!(r.generated_tokens, streamed);
    assert_eq!(r.generated_tokens, [10, 11, 12]);
    let items = tap.drain();
    assert_eq!(items.len(), 4);
    assert!(
        matches!(&items[0],Item::Radar(f) if f.gen_from==11 && f.exp==-3 && f.scores==[1,-3,9])
    );
    assert!(
        matches!(&items[3],Item::Probes(f) if f.base==11 && f.gen_from==12 && f.values[0]==[-1.,1.])
    );
    p.insight = None;
    let normal = engine
        .generate_cancellable(&[1], &p, None, &mut |_| {})
        .unwrap();
    assert_eq!(r.generated_tokens, normal.generated_tokens);
    assert!(tap.drain().is_empty());
    assert!(engine
        .generate_cancellable(&[101], &p, None, &mut |_| {})
        .is_err());
    assert!(!engine.is_poisoned());
    let stop = AtomicBool::new(false);
    let r = engine
        .generate_cancellable(&[1], &p, Some(&stop), &mut |_| {
            stop.store(true, Ordering::Release)
        })
        .unwrap();
    assert!(r.stopped_by_cancel);
    assert_eq!(r.generated_tokens, [10]);
    let r = engine
        .generate_cancellable(&[1], &p, Some(&stop), &mut |_| panic!("cancelled"))
        .unwrap();
    assert!(r.stopped_by_cancel && r.generated_tokens.is_empty());
    let td = engine.teardown_status().unwrap();
    drop(engine);
    assert_eq!(*td.lock().unwrap(), None);
}

#[test]
fn parent_applies_forcing_and_logprobs_before_handing_a_token_back() {
    let mut engine = test_worker("normal");
    let lp = crate::logprobs::LogprobTap::new(1);
    let p = GenParams {
        max_new: 2,
        force_tokens: Some(vec![8, 9]),
        logprobs: Some(lp.clone()),
        ..Default::default()
    };
    let r = engine
        .generate_cancellable(&[1], &p, None, &mut |_| {})
        .unwrap();
    assert_eq!(r.generated_tokens, [8, 9]);
    assert_eq!(r.forks.len(), 2);
    assert!(lp.pop().is_some() && lp.pop().is_some() && lp.pop().is_none());
}

#[test]
fn a_reply_carries_its_prompt_reuse_only_where_it_was_allowed() {
    let mut engine = test_worker("normal");
    assert!(engine.prefix_stats().is_none());
    for (cache_prompt, reused) in [(true, 3), (false, 0)] {
        let p = GenParams { max_new: 1, cache_prompt, ..Default::default() };
        let r = engine.generate_cancellable(&[1, 2, 3, 4, 5], &p, None, &mut |_| {}).unwrap();
        assert_eq!((r.reused_tokens, r.prefix_common), (reused, reused + u64::from(cache_prompt)));
        // what parking did crosses the worker protocol whole
        assert_eq!(r.park, cache_prompt.then(|| parked(reused)));
    }
    let stats = engine.prefix_stats().unwrap();
    assert_eq!((stats.slots, stats.last_lcp), (7, 16));
    assert_eq!(PrefixStats::of_words(stats.words()), stats);
}

/// The worker leaves behind a refused step. Only its receipt gives the card back.
#[test]
fn a_refused_step_gives_the_card_back_with_the_receipt_of_its_close() {
    for (mode, clean) in [("normal", true), ("missing", false)] {
        let mut engine = test_worker(mode);
        let told = engine.generate_cancellable(&[102], &GenParams::default(), None, &mut |_| {});
        assert!(told.is_err_and(|e| e.contains("step refused")) && engine.is_poisoned());
        let td = engine.teardown_status().unwrap();
        drop(engine);
        assert_eq!(td.lock().unwrap().is_none(), clean);
    }
}

/// An error that stays would load the model for every request.
#[test]
fn a_third_refused_step_within_half_an_hour_keeps_the_card_closed() {
    let repeats = Repeats::alone();
    // (whole and cancelled replies in between change nothing)
    let cancelled = AtomicBool::new(true);
    for (reply, back) in [(None, true), (Some(false), true), (Some(true), false), (Some(false), false)] {
        let mut engine = test_worker("normal");
        engine.repeats = repeats.next();
        let p = GenParams { max_new: 2, ..Default::default() };
        if let Some(cancel) = reply {
            engine.generate_cancellable(&[1], &p, cancel.then_some(&cancelled), &mut |_| {}).unwrap();
        }
        assert!(engine.generate_cancellable(&[102], &p, None, &mut |_| {}).is_err());
        let td = engine.teardown_status().unwrap();
        drop(engine);
        let closed = td.lock().unwrap().clone();
        assert_eq!(closed.is_none(), back, "{closed:?}");
        assert!(closed.is_none_or(|why| why.contains("step refused") && why.contains("not loaded again")));
    }
}

#[test]
fn absence_of_a_clean_close_blocks_reuse_even_on_zero_exit() {
    let engine = test_worker("missing");
    let td = engine.teardown_status().unwrap();
    drop(engine);
    assert!(td
        .lock()
        .unwrap()
        .as_deref()
        .unwrap()
        .contains("receipt=false"));
}

#[test]
fn reject_unbounded_frames_invalid_offsets_and_unowned_tokens() {
    let (a, b) = UnixStream::pair().unwrap();
    let (mut src, mut dst) = (Link::new(a).unwrap(), Link::new(b).unwrap());
    src.send(u64::MAX).unwrap();
    src.send(VOCAB as u64).unwrap();
    src.send(4).unwrap();
    src.flush().unwrap();
    assert!(dst.recv_ids(4096).is_err());
    assert!(dst.id().is_err());
    assert!(dst.receive(RADAR, 0, 1, 1, 1, true).is_err());
}

#[test]
fn profile_and_filters_are_process_local() {
    let before = std::env::var_os("SCAL_CFG_OVERRIDE_PATH");
    let profile = Path::new("/private/mock-profile");
    // The isolated worker must make the same prompt plan as its parent.
    for selected in [None, Some(profile)] {
        let key = crate::engine::qwen4::direct::replay::PREFILL_COMMIT_ENV;
        let child = command(selected).unwrap();
        let inherited = child.get_envs().find(|(name, _)| *name == key).and_then(|(_, value)| value);
        assert_eq!(inherited, std::env::var_os(key).as_deref());
    }
    let plain = command(None).unwrap();
    for key in ["SCAL_CFG_OVERRIDE_PATH", "HABANA_SCAL_BIN_PATH"] {
        let selected = plain
            .get_envs()
            .find(|(name, _)| *name == key)
            .and_then(|(_, v)| v);
        assert_eq!(selected, std::env::var_os(key).as_deref());
    }
    let cmd = command(Some(profile)).unwrap();
    let vars: std::collections::BTreeMap<_, _> = cmd
        .get_envs()
        .map(|(k, v)| (k.to_string_lossy().into_owned(), v.unwrap().to_owned()))
        .collect();
    assert_eq!(vars["SCAL_CFG_OVERRIDE_PATH"], profile.join("config.json"));
    assert_eq!(vars["HABANA_SCAL_BIN_PATH"], profile.join("images"));
    assert_eq!(vars["HABANA_SHIM_DISABLE"], "1");
    assert!(!vars.contains_key("HABANA_SCAL_DEBUG_BIN_PATH"));
    assert_eq!(before, std::env::var_os("SCAL_CFG_OVERRIDE_PATH"));
}

// The queue flag is process-wide. Exercise each mode in its own child so
// the test neither changes the parent's reporter policy nor uses a live queue.
#[test]
fn reporter_peer() {
    let Some(dir) = std::env::var_os("DIRECT_REPORTER_TEST") else {
        return;
    };
    let socket = UnixStream::from(io::stdin().as_fd().try_clone_to_owned().unwrap());
    let mut wire = Link::new(socket).unwrap();
    let remote = Remote {
        queue_member: read_open(&mut wire).unwrap(),
        wire: Mutex::new(wire),
        rows: AtomicBool::new(false),
        shortlist: AtomicBool::new(false),
        previews: AtomicBool::new(false),
        steer_dose: std::sync::atomic::AtomicU32::new(0),
        steer_mode: std::sync::atomic::AtomicU8::new(0),
        steer_live_override: AtomicBool::new(false),
        steer_auto: Mutex::new(None),
    };
    remote.inherit_queue_membership();
    let live = LiveReporter::from_env("gaudium", "test", "engine", false);
    live.set_model("direct-test");
    live.set_phase("idle", "ready");
    let file = Path::new(&dir)
        .join("live")
        .join(format!("worker.{}.json", std::process::id()));
    live.flush_for_test();
    assert!(std::fs::read_to_string(&file)
        .unwrap()
        .contains("direct-test"));
    drop(live);
    LiveReporter::wait_for_removal_for_test(&file);
}

#[test]
fn worker_reports_live_but_only_external_leases_update_the_holder() {
    use std::fs;
    let root = std::env::temp_dir().join(format!("direct-reporter-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let dir = root.join("live");
    fs::create_dir(&dir).unwrap();
    fs::write(root.join(".meta"), b"").unwrap();
    let original = "owner=test-worker\nnote=queue ticket\nprogress=queue status\n";
    for tag in [OPEN_QUEUED, OPEN] {
        fs::write(root.join("holder"), original).unwrap();
        let (parent, socket) = UnixStream::pair().unwrap();
        let mut link = Link::new(parent).unwrap();
        link.tag(tag).unwrap();
        link.send(VERSION).unwrap();
        link.flush().unwrap();
        let out = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                concat!(module_path!(), "::reporter_peer")
                    .strip_prefix("gaudium::")
                    .unwrap(),
            ])
            .env_clear()
            .env("DIRECT_REPORTER_TEST", &root)
            .env("GAUDI_CARDLOCK_DIR", &root)
            .env("GAUDI_CARD_OWNER", "test-worker")
            .env("GAUDI_LIVE_DIR", &dir)
            .env("GAUDI_LIVE_TAG", "worker")
            .env("GAUDI_CARD_NO_HBM_REPORT", "1")
            .stdin(Stdio::from(OwnedFd::from(socket)))
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        let current = fs::read_to_string(root.join("holder")).unwrap();
        if tag == OPEN_QUEUED {
            assert_eq!(current, original);
        } else {
            assert!(current.contains("direct-test"), "{current}");
        }
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn k0_worker_shortlist_and_need_row_fallback_match_full_row_bit_for_bit() {
    use crate::sampler::{sample_row, SampleParams};

    let mut engine = test_worker("normal");
    let p_short = GenParams {
        max_new: 3,
        temperature: 0.7,
        top_k: 32,
        top_p: 0.95,
        seed: 4242,
        ..Default::default()
    };
    let r = engine
        .generate_cancellable(&[202], &p_short, None, &mut |_| {})
        .unwrap();
    assert_eq!(r.generated_tokens.len(), 3);

    // Independently compute exact full-row `sample_row` for every position:
    // pos 0 & 2 use SHORTLIST fast path; pos 1 has an 80-way tie triggering NEED_ROW -> ROW fallback.
    let dev = SampleParams {
        temperature: p_short.temperature,
        top_k: p_short.top_k,
        top_p: p_short.top_p,
        min_p: p_short.min_p,
        seed: p_short.seed,
        ..SampleParams::default()
    }
    .to_dev(VOCAB as u64);
    for pos in 0..3usize {
        let mut row = vec![0xC1A0u16; VOCAB];
        if pos == 1 {
            for k in 0..80 {
                row[k * 2000 + 5] = 0x4060;
            }
        } else {
            row[10] = 0x4080;
            row[25] = 0x4060;
            row[40] = 0x4040;
        }
        let expected = sample_row(&row, &dev, 0, pos as u32, true).token as i32;
        assert_eq!(r.generated_tokens[pos], expected, "pos={pos}");
    }
    assert_eq!((r.shortlist_rows, r.full_rows), (2, 1));

    // Ineligible request (top_k = 0) stays on full-row readout cleanly.
    let p_full = GenParams {
        max_new: 2,
        temperature: 0.7,
        top_k: 0,
        top_p: 0.95,
        seed: 4242,
        ..Default::default()
    };
    let r_full = engine
        .generate_cancellable(&[202], &p_full, None, &mut |_| {})
        .unwrap();
    assert_eq!(r_full.generated_tokens.len(), 2);
    assert_eq!((r_full.shortlist_rows, r_full.full_rows), (0, 2));

    let td = engine.teardown_status().unwrap();
    drop(engine);
    assert_eq!(*td.lock().unwrap(), None);
}

#[test]
fn ready_digest_mismatch_closes_child_cleanly() {
    let (parent, socket) = UnixStream::pair().unwrap();
    parent
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .unwrap();
    let child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            concat!(module_path!(), "::protocol_peer")
                .strip_prefix("gaudium::")
                .unwrap(),
        ])
        .env("DIRECT_OWNER_TEST", "bad-digest")
        .stdin(Stdio::from(OwnedFd::from(socket)))
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let teardown = Teardown::default();
    let mut worker = Worker {
        ds: dspine::Client::qwen4(&EngineConfig::new("model".into(), "kernels".into()), &crate::engine::qwen4::tests::spec_35b(), None, false).unwrap(),
        child: direct_left::Launched::for_test(child),
        link: Link::new(parent).unwrap(),
        spec: spec_35b(),
        state: State::Busy,
        ledger: [0; 5],
        live: LiveReporter::in_memory("test", "test", "test"),
        teardown: teardown.clone(),
        repeats: Repeats::alone(),
        together: false,
        _wide: None,
    };
    let err = finish_ready(&mut worker)
        .expect("handshake io should succeed")
        .expect_err("mismatched steering digest must be rejected");
    assert!(err.contains("digest") || err.contains("steering"), "unexpected error: {err}");
    assert!(worker.state == State::Idle, "complete READY frame must mark worker Idle for CLOSE");
    drop(worker);
    assert_eq!(
        *teardown.lock().unwrap(),
        None,
        "child must receive CLOSE, reply CLOSED, and exit cleanly without holding the card"
    );
}

/// Over the real worker socket, a blocked or panicking Qwen4 close must still deliver `ERROR`
/// immediately so the parent leaves `exchange()` into `State::Closing` (where `Worker::drop`
/// starts its `CLOSES` deadline) and the child's teardown retains the fuller diagnostic.
#[test]
fn qwen4_worker_delivers_error_before_blocked_or_panicking_close() {
    use std::sync::mpsc;
    use std::time::Duration;

    // 1. Blocked close with work + readout flush failure.
    {
        let (parent_sock, child_sock) = UnixStream::pair().unwrap();
        parent_sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut parent_link = Link::new(parent_sock).unwrap();
        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let (dropping_tx, dropping_rx) = mpsc::channel::<bool>();
        let teardown = Teardown::default();
        let child_td = teardown.clone();
        let child = std::thread::spawn(move || {
            let remote = Arc::new(Remote {
                wire: Mutex::new(Link::new(child_sock).unwrap()),
                rows: AtomicBool::new(false),
                shortlist: AtomicBool::new(false),
                previews: AtomicBool::new(false),
                steer_dose: std::sync::atomic::AtomicU32::new(0),
                steer_mode: std::sync::atomic::AtomicU8::new(0),
                steer_live_override: AtomicBool::new(false),
                steer_auto: Mutex::new(None),
                queue_member: None,
            });
            let mut engine = decode::test_owner_engine(
                child_td,
                || Err("device".into()),
                || Err("flush".into()),
                || Ok(()),
                move || {
                    entered_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    Err("session".into())
                },
            );
            let res = remote.serve_blocks(engine.as_mut(), dspine::Kind::DFlash2);
            dropping_tx.send(res.is_ok()).unwrap();
            drop(engine);
        });
        assert_eq!(parent_link.code().unwrap(), READY);
        let _ledger = std::array::from_fn::<_, 5, _>(|_| parent_link.recv().unwrap());
        assert_eq!(parent_link.recv().unwrap(), VERSION);
        assert_eq!(parent_link.code().unwrap(), 0);
        let mut ds = dspine::Client::qwen4(
            &EngineConfig::new("model".into(), "kernels".into()),
            &spec_35b(),
            None,
            false,
        )
        .unwrap();
        let mut state = State::Idle;
        let live = LiveReporter::in_memory("test", "test", "test");
        let err = ds
            .generate(&mut state, &mut parent_link, &live, &[1], &GenParams::default(), None, &mut |_| {})
            .unwrap_err();
        assert_eq!(err, "device; then flush");
        assert!(state == State::Closing, "parent must leave exchange into Closing for Worker::drop CLOSES");
        assert!(dropping_rx.recv_timeout(Duration::from_secs(5)).unwrap());
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(teardown.lock().unwrap().as_deref(), Some("device; then flush"));
        release_tx.send(()).unwrap();
        child.join().unwrap();
        assert_eq!(
            teardown.lock().unwrap().as_deref(),
            Some("device; then flush; then Direct-SCAL close: session")
        );
    }

    // 2. Panicking close behind a recoverable refusal (with and without an earlier NIC failure).
    for nic_err in [false, true] {
        let (parent_sock, child_sock) = UnixStream::pair().unwrap();
        parent_sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut parent_link = Link::new(parent_sock).unwrap();
        let teardown = Teardown::default();
        let child_td = teardown.clone();
        let refused = crate::engine::direct_close::Failed::step_refused("routing mismatch");
        let expected_early = refused.to_string();
        let child = std::thread::spawn(move || {
            let remote = Arc::new(Remote {
                wire: Mutex::new(Link::new(child_sock).unwrap()),
                rows: AtomicBool::new(false),
                shortlist: AtomicBool::new(false),
                previews: AtomicBool::new(false),
                steer_dose: std::sync::atomic::AtomicU32::new(0),
                steer_mode: std::sync::atomic::AtomicU8::new(0),
                steer_live_override: AtomicBool::new(false),
                steer_auto: Mutex::new(None),
                queue_member: None,
            });
            let mut engine = decode::test_owner_engine(
                child_td,
                move || Err(refused.into()),
                || Ok(None),
                move || if nic_err { Err("mailbox".into()) } else { Ok(()) },
                || panic!("session close panic"),
            );
            remote.serve_blocks(engine.as_mut(), dspine::Kind::DFlash2).unwrap();
            drop(engine);
        });
        assert_eq!(parent_link.code().unwrap(), READY);
        let _ledger = std::array::from_fn::<_, 5, _>(|_| parent_link.recv().unwrap());
        assert_eq!(parent_link.recv().unwrap(), VERSION);
        assert_eq!(parent_link.code().unwrap(), 0);
        let mut ds = dspine::Client::qwen4(
            &EngineConfig::new("model".into(), "kernels".into()),
            &spec_35b(),
            None,
            false,
        )
        .unwrap();
        let mut state = State::Idle;
        let live = LiveReporter::in_memory("test", "test", "test");
        let err = ds
            .generate(&mut state, &mut parent_link, &live, &[1], &GenParams::default(), None, &mut |_| {})
            .unwrap_err();
        assert_eq!(err, expected_early);
        assert!(state == State::Closing);
        child.join().unwrap();
        let expected_note = if nic_err {
            format!("{expected_early}; then Direct NIC close: mailbox; then Direct-SCAL owner panicked")
        } else {
            format!("{expected_early}; then Direct-SCAL owner panicked")
        };
        assert_eq!(teardown.lock().unwrap().as_deref(), Some(expected_note.as_str()));
    }
}
