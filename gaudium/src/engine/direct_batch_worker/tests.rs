//! Tests of the worker link of several lanes, with scripted lanes on both ends.

use super::*;
use std::sync::Mutex;

/// The load that a worker of `profile` reads from what its parent sends for `cfg`, which loads as `spec`.
pub(in crate::engine) fn told(profile: WorkerProfile, cfg: &EngineConfig, spec: &ModelSpec) -> Reply<EngineConfig> {
    let (a, b) = UnixStream::pair().map_err(|e| e.to_string())?;
    let (mut parent, mut child) = (Link::new(a).map_err(|e| e.to_string())?, Link::new(b).map_err(|e| e.to_string())?);
    let drafter = cfg.spec.as_ref().and_then(|s| Some((s.draft_model()?, s.draft_k.clone())));
    client::send_open_frame(&mut parent, profile, direct_owner::OPEN, cfg, cfg.lanes, false, false, None, drafter.as_ref(), spec)
        .map_err(|e| e.to_string())?;
    let version = child.code().and_then(|_| child.recv_u64()).map_err(|e| e.to_string())?;
    let mut read = None;
    let ended = serve_open_in(profile, &mut child, None, version, |o, _| {
        read = Some(o.cfg.clone());
        Err("read".into())
    });
    read.ok_or_else(|| format!("the worker read no load: {ended:?}"))
}

#[test]
fn a_stop_during_the_last_look_at_the_programs_ends_a_worker_without_an_error() {
    let stop = crate::engine::shared::lease::STOPPED_BETWEEN_PROGRAMS;
    assert_eq!(after_serving(Ok(()), false), Ok(()));
    assert_eq!(after_serving(Err(stop.into()), true), Ok(()));
    // nobody asked, the close failed too, or something else went wrong
    let close = format!("Direct teardown failed, owner Err(..), request Err({stop:?})");
    for (why, asked) in [(stop, false), (close.as_str(), true), ("completion timeout", true)] {
        assert_eq!(after_serving(Err(why.into()), asked), Err(why.into()));
    }
}

#[test]
fn a_load_announces_the_draft_widths_its_worker_loaded() {
    let asked = SpecInfo { method: "dflash2", draft_k: vec![1, 3, 7], samples: true, tree: None, drafter_matrix: None };
    // the worker gets the widths of the first drafter alone where a second one stands beside it
    let mut cfg = EngineConfig::new("m".into(), "k".into());
    let method = crate::engine::qwen3::spec::SpecMethod::Assistant { draft_model: "a".into() };
    cfg.spec = Some(crate::engine::qwen3::spec::SpecConfig { method, draft_k: vec![4] });
    assert_eq!(own_widths(&cfg, &asked), [1, 3, 7]);
    cfg.draft_beside = Some("b".into());
    assert_eq!(own_widths(&cfg, &asked), [4]);
    for (loaded, says) in [(None, Some(vec![1, 3, 7])), (Some(vec![1, 7]), Some(vec![1, 7])), (Some(vec![]), None)] {
        let (a, b) = UnixStream::pair().unwrap();
        let (mut worker, mut parent) = (Link::new(a).unwrap(), Link::new(b).unwrap());
        worker.send_widths(loaded.as_deref()).unwrap();
        worker.flush().unwrap();
        let told = parent.recv_widths().unwrap();
        assert_eq!(told, loaded);
        assert_eq!(announced(Some(asked.clone()), told.clone()).map(|d| d.draft_k), says);
        assert_eq!(announced(None, told), None);
    }
}

#[test]
fn batch_requests_refuse_what_the_link_cannot_carry() {
    let plain = || GenParams { max_new: 1, ..Default::default() };
    assert_eq!(untransmitted(&plain(), true, false, false), None);
    assert_eq!(untransmitted(&GenParams { spec_k: Some(0), ..plain() }, false, false, false), None);
    // A drafting load takes a pinned width, and nothing else more.
    let pinned = GenParams { spec_k: Some(3), ..plain() };
    assert_eq!(untransmitted(&pinned, false, true, false), None);
    assert!(untransmitted(&GenParams { steer: Some(crate::steer::Request::new(None)), ..plain() }, false, true, false).is_some());
    assert_eq!(untransmitted(&GenParams { steer: Some(crate::steer::Request::new(None)), ..plain() }, false, true, true), None);
    for p in [
        GenParams { spec_k: Some(1), ..plain() },
        GenParams { force_draft_k: Some(0), ..plain() },
        GenParams { steer: Some(crate::steer::Request::new(None)), ..plain() },
        GenParams { ghost: Some(crate::ghost::GhostTap::new(|_| {})), ..plain() },
    ] {
        assert!(untransmitted(&p, true, false, false).is_some());
    }
    // Readouts only from a worker that bound the taps (or manual steering, which ignores the UI's readout flag).
    let read = GenParams { insight: Some(InsightTap::new()), ..plain() };
    assert!(untransmitted(&read, false, false, false).is_some());
    assert_eq!(untransmitted(&read, true, false, false), None);
    assert_eq!(untransmitted(&read, false, false, true), None);
}

#[test]
fn lanes_refuse_prompts_without_room_but_take_long_prompts() {
    let p = GenParams { max_new: 1, ..Default::default() };
    let refuse = |len, ctx| lane_refusal("MG", len, ctx, &p, &[], false, false);
    assert!(refuse(0, 32_768).is_some());
    assert!(refuse(32_768, 32_768).is_some_and(|e| e.contains("32768 tokens")));
    assert_eq!(refuse(32_767, 32_768), None);
    assert_eq!(refuse(131_071, 131_072), None);
    for (temperature, top_p, min_p) in [(0.7, 1.5, 0.0), (0.7, 1.0, -0.1), (1e-40, 1.0, 0.0), (f32::INFINITY, 1.0, 0.0)] {
        let bad = GenParams { temperature, top_p, min_p, ..p.clone() };
        assert!(lane_refusal("MG", 10, 4096, &bad, &[], false, false).is_some_and(|e| e.contains("sampler")));
    }
    // A pinned width is sure to run on one lane alone, whatever the lanes are loaded with.
    let spec = GenParams { spec_k: Some(2), ..p.clone() };
    assert!(lane_refusal("MG", 10, 4096, &spec, &[], false, false).is_some_and(|e| e.contains("K=0")));
    for (loaded, k) in [(&[4][..], 4), (&[7, 3], 3)] {
        let spec = GenParams { spec_k: Some(k), ..p.clone() };
        assert!(lane_refusal("MG", 10, 4096, &spec, loaded, false, false).is_some_and(|e| e.contains("only available on one lane")));
        assert_eq!(lane_refusal("MG", 10, 4096, &GenParams { spec_k: Some(0), ..p.clone() }, loaded, false, false), None);
    }
    // Per-request steering is accepted iff the worker loaded `--steer`.
    let steered_req = GenParams { steer: Some(crate::steer::Request::new(None)), ..p.clone() };
    assert!(lane_refusal("MG", 10, 4096, &steered_req, &[], true, false).is_some());
    assert_eq!(lane_refusal("MG", 10, 4096, &steered_req, &[], false, true), None);
    // Lanes that draft show their drafts, the others have none.
    let shown = GenParams { ghost: Some(crate::ghost::GhostTap::new(|_| ())), ..p.clone() };
    assert!(lane_refusal("Qwen4", 10, 4096, &shown, &[], true, false).is_some_and(|e| e.contains("ghost drafts")));
    assert_eq!(lane_refusal("Qwen4", 10, 4096, &shown, &[7], false, false), None);
}

#[test]
fn batch_wire_preserves_draw_settings() -> io::Result<()> {
    let (sender, receiver) = UnixStream::pair()?;
    let mut tx = Link::new(sender)?;
    let mut rx = Link::new(receiver)?;
    for (coupled, draft_trunc) in [(true, false), (false, true)] {
        let p = GenParams {
            max_new: 128,
            temperature: 0.65,
            top_k: 30,
            top_p: 0.92,
            min_p: 0.07,
            seed: 0xbbaa_9988_7766_5544,
            coupled,
            draft_trunc,
            stop_on_eos: false,
            extra_eos_ids: vec![11, 22],
            force_tokens: Some(vec![7, 8, 9]),
            ..Default::default()
        };
        tx.send_params(&p)?;
        tx.flush()?;
        let q = rx.recv_params()?;
        assert_eq!(q.max_new, p.max_new);
        assert_eq!(
            (q.temperature, q.top_p, q.min_p),
            (p.temperature, p.top_p, p.min_p)
        );
        assert_eq!((q.seed, q.top_k), (p.seed, p.top_k));
        assert_eq!((q.coupled, q.draft_trunc), (coupled, draft_trunc));
        assert_eq!(q.stop_on_eos, p.stop_on_eos);
        assert_eq!(q.extra_eos_ids, p.extra_eos_ids);
        assert_eq!(q.force_tokens, p.force_tokens);
    }
    Ok(())
}

#[test]
fn batch_wire_rejects_unknown_sampler_flags() -> io::Result<()> {
    let (sender, receiver) = UnixStream::pair()?;
    let mut tx = Link::new(sender)?;
    let mut rx = Link::new(receiver)?;
    tx.send_u64(16)?;
    tx.send_f32(0.7)?;
    tx.send_f32(0.9)?;
    tx.send_f32(0.0)?;
    tx.tag(4)?;
    tx.flush()?;
    let err = rx.recv_params().expect_err("flags > 3 must fail");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    Ok(())
}

#[test]
fn batch_wire_report_round_trip() -> io::Result<()> {
    let (sender, receiver) = UnixStream::pair()?;
    let mut tx = Link::new(sender)?;
    let mut rx = Link::new(receiver)?;
    let report = GenReport {
        prompt_tokens: 17,
        generated_tokens: vec![101, 102, 103],
        ttft_ms: 12.5,
        prefill_tok_s: 1360.0,
        decode_ms: 30.0,
        decode_tok_s: 100.0,
        ms_per_step: 10.0,
        stopped_by_eos: true,
        stopped_by_cancel: false,
        launches: 4,
        tokens_per_launch: 0.75,
        method: "direct-batch".into(),
        ..Default::default()
    };
    tx.send_base_report(&report, true)?;
    tx.flush()?;
    let got = rx.recv_base_report(None)?;
    assert_eq!(got.prompt_tokens, report.prompt_tokens);
    assert_eq!(got.generated_tokens, report.generated_tokens);
    assert_eq!(got.stopped_by_eos, report.stopped_by_eos);
    assert_eq!(got.stopped_by_cancel, report.stopped_by_cancel);
    assert_eq!(got.launches, report.launches);
    assert_eq!(got.method, report.method);

    tx.send_base_report(&report, false)?;
    tx.flush()?;
    let streamed = rx.recv_base_report(Some(vec![101, 102, 103]))?;
    assert_eq!(streamed.generated_tokens, vec![101, 102, 103]);

    tx.send_base_report(&report, false)?;
    tx.flush()?;
    let mismatch = rx
        .recv_base_report(Some(vec![101]))
        .expect_err("token count mismatch must fail");
    assert_eq!(mismatch.kind(), io::ErrorKind::InvalidData);
    Ok(())
}

struct FakeServer {
    ledger: [u64; 5],
    clears: usize,
}

impl LaneServer for FakeServer {
    fn hbm_bytes(&self) -> [u64; 5] {
        self.ledger
    }

    fn prefix_stats(&self) -> Option<PrefixStats> {
        Some(PrefixStats::of_words(std::array::from_fn(|i| i as u64 + 1)))
    }

    fn clear_all(&mut self) {
        self.clears += 1;
    }

    fn step_lanes(
        &mut self,
        admits: Vec<BatchLaneAdmit>,
        cancels: &[usize],
        _host: HostRows<'_>,
    ) -> Stepped {
        let mut tokens = Vec::new();
        let mut dones = Vec::new();
        for &lane in cancels {
            let mut r = GenReport::default();
            r.stopped_by_cancel = true;
            dones.push((lane, r));
        }
        for admit in admits {
            let tok = admit.prompt.last().copied().unwrap_or(0) + 1;
            tokens.push((admit.lane, tok));
            let mut r = GenReport::default();
            r.prompt_tokens = admit.prompt.len();
            // A stand-in for a reused prefix: all but the last token, when it may.
            r.prefix_common = r.prompt_tokens as u64;
            r.reused_tokens = if admit.params.cache_prompt { r.prefix_common - 1 } else { 0 };
            r.generated_tokens = vec![tok];
            r.stopped_by_eos = true;
            r.method = "fake-batch".into();
            dones.push((admit.lane, r));
        }
        Ok(BatchLaneStepResult { tokens, dones, ..Default::default() })
    }
}

impl BatchLaneServer for FakeServer {
    fn open_with_parent(_: &EngineConfig, _: &Path, lanes: u32, _: Option<u32>) -> Reply<Self> {
        Ok(Self { ledger: [lanes.into(); 5], clears: 0 })
    }

    fn close(self, left: Left) -> Reply<()> {
        if self.clears == 0 {
            Ok(())
        } else {
            Err(format!("{left:?} closed after {}", self.clears))
        }
    }
}

/// A server is closed however serving it ended, with both failures reported in order.
#[test]
fn cleanup_errors_from_serving_and_closing_the_batch_server() {
    let cfg = EngineConfig::new("m".into(), "k".into());
    let run = |end: Reply<Left>, close_fails| {
        let o = Opening { cfg: &cfg, h6: Path::new("h6"), lanes: 3, parent: None };
        open_serve_close::<FakeServer>(o, &mut |srv| {
            assert_eq!(srv.hbm_bytes(), [3; 5]);
            if close_fails {
                srv.clear_all();
            }
            end.clone()
        })
    };
    for left in [Left::Whole, Left::Refused] {
        assert_eq!(run(Ok(left), false), Ok(()));
        assert_eq!(run(Ok(left), true), Err(format!("Direct batch close: {left:?} closed after 1")));
    }
    assert_eq!(run(Err("link lost".into()), false), Err("link lost".into()));
    assert_eq!(run(Err("link lost".into()), true), Err("link lost; then Direct batch close: Whole closed after 1".into()));
}

/// A server whose requests run until they are cancelled or reach their length: `quiet` steps
/// without a token (prompt tiles), then a token a step, picked by the parent if it asks.
struct Counting {
    quiet: usize,
    lane: Option<(GenParams, usize, Vec<i32>)>,
    steps: Arc<std::sync::atomic::AtomicUsize>,
}

impl LaneServer for Counting {
    fn hbm_bytes(&self) -> [u64; 5] {
        [0; 5]
    }

    fn prompt_rows(&self) -> Option<[u64; 2]> {
        self.lane.as_ref().map(|l| [l.1.min(self.quiet) as u64, 1])
    }

    // The first two tokens of a step's drafts are right.
    fn take_drafts(&mut self) -> Vec<i32> {
        let out = self.lane.as_ref().map_or(&[][..], |l| &l.2);
        if out.len() < 2 { vec![] } else { vec![out[out.len() - 1], 2] }
    }

    fn clear_all(&mut self) {
        self.lane = None;
    }

    fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, cancels: &[usize], mut host: HostRows<'_>) -> Stepped {
        self.steps.fetch_add(1, Ordering::SeqCst);
        for a in admits {
            self.lane = Some((a.params, 0, Vec::new()));
        }
        let end = |out: Vec<i32>, cancelled| GenReport { generated_tokens: out, stopped_by_cancel: cancelled, ..Default::default() };
        if cancels.contains(&0) {
            let (_, _, out) = self.lane.take().ok_or("no lane to cancel")?;
            return Ok(BatchLaneStepResult { tokens: vec![], dones: vec![(0, end(out, true))], ..Default::default() });
        }
        let (p, n, out) = self.lane.as_mut().ok_or("no lane")?;
        *n += 1;
        if *n <= self.quiet {
            return Ok(BatchLaneStepResult { tokens: vec![], dones: vec![], ..Default::default() });
        }
        let tok = if host.needs(0) {
            let row: Vec<u8> = [0.0f32, 2.0, 1.0, 0.5].iter().flat_map(|&x| crate::fp8::f32_to_bf16_rne(x).to_le_bytes()).collect();
            host.pick_strided(0, &row, 4, 4).map_err(|e| e.to_string())?.ok_or("refused")?
        } else {
            *n as i32
        };
        if let Some(tap) = &p.insight {
            // A step's readout is published beside the next one.
            if let Some(step) = (out.len() as u64).checked_sub(1) {
                let at = tap.base() + step;
                tap.push(Item::Probes(crate::nic::insight::ProbeFrame { step, base: tap.base(), gen_from: at, values: vec![vec![at as f32]], core_us: 1.0 }));
            }
        }
        out.push(tok);
        let dones = if out.len() as u64 >= p.max_new { vec![(0, end(self.lane.take().unwrap().2, false))] } else { vec![] };
        Ok(BatchLaneStepResult { tokens: vec![(0, tok)], dones, ..Default::default() })
    }
}

/// The parent's side of a worker behind `link`, whose hello is read.
fn proxy_on(profile: WorkerProfile, link: Link, lanes: usize) -> Proxy {
    let mut spec = crate::engine::gemma4::tests::b12();
    spec.vocab = 4;
    Proxy {
        profile,
        link,
        // `Drop` waits for a child: one that has already ended.
        child: crate::engine::direct_left::Launched::for_test(std::process::Command::new("true").spawn().unwrap()),
        spec,
        max_ctx: 4096,
        lanes,
        ledger: [0; 5],
        prefix: None,
        homes: LaneHomes::new(lanes),
        ahead: None,
        tapped: true,
        capture: false,
        drafter: None,
        steer: None,
        images: Images { spec: None, limits: ImageLimits::new("TEST", &EngineConfig::new("m".into(), "k".into()), None), next: vec![], report: None },
        audio: None,
        clips: vec![],
        feed: Feed::new("test"),
        teardown: Teardown::default(),
        broken: false,
        repeats: Repeats::alone(),
        _copy: None,
    }
}

/// The server ends a session whenever no request is left: the next one still knows which lane keeps
/// which conversation, so a new one takes an empty lane and a follow-up goes home.
#[test]
fn a_later_session_knows_what_the_lanes_keep() {
    struct Once(Option<LaneJob>);
    impl LaneFeed for Once {
        fn head(&mut self, _idle: bool) -> FeedHead {
            if self.0.is_some() { FeedHead::Job { exclusive: false } } else { FeedHead::End }
        }
        fn take(&mut self) -> Option<LaneJob> {
            self.0.take()
        }
        fn lanes(&mut self, _view: &[LaneView]) {}
    }
    const PROFILE: WorkerProfile = WorkerProfile {
        version: 1,
        worker_arg: "--test-batch-worker",
        long_name: "Test Direct batch",
        short_name: "TEST",
        environment: Environment::Inherited,
        dense_conversion: false,
        predicted_position: false,
    };
    let (parent, child) = UnixStream::pair().unwrap();
    let worker = std::thread::spawn(move || {
        serve_on_link(PROFILE, &mut Link::new(child).unwrap(), &mut FakeServer { ledger: [0; 5], clears: 0 })
    });
    let mut link = Link::new(parent).unwrap();
    assert_eq!(link.code().unwrap(), READY);
    for _ in 0..6 {
        link.recv_u64().unwrap();
    }
    let prefix = link.recv_prefix().unwrap();
    link.recv_widths().unwrap();
    assert_eq!(link.code().unwrap(), 0);
    let mut proxy = proxy_on(PROFILE, link, 3);
    proxy.prefix = prefix;
    let mut lane_of = |prompt: Vec<i32>| {
        let at = Arc::new(std::sync::atomic::AtomicUsize::new(usize::MAX));
        let seen = at.clone();
        let out = Box::new(move |ev| match ev {
            LaneOut::Started { lane, .. } => seen.store(lane, Ordering::SeqCst),
            LaneOut::Done(d) => assert!(d.report.is_ok()),
            _ => {}
        });
        let job = LaneJob { id: 1, prompt, params: GenParams::default(), images: None, audio: None, cancel: Arc::default(), out };
        proxy.serve_lanes(&mut Once(Some(job))).unwrap();
        at.load(Ordering::SeqCst)
    };
    let (a, b) = (vec![1; 900], vec![2; 800]);
    assert_eq!([&a, &b].map(|p| lane_of(p.clone())), [0, 1]);
    assert_eq!([[a, vec![3; 9]].concat(), [b, vec![3; 9]].concat(), vec![3; 700]].map(&mut lane_of), [0, 1, 2]);
    drop(proxy);
    let _ = worker.join().unwrap().unwrap();
}

/// The next turn of a chat is read ahead in the lane that holds the chat, and in none once another chat
/// has that lane. It stops for a request, and the ones behind it run as ever.
#[test]
fn a_turn_is_read_ahead_only_where_its_chat_is() {
    struct Lanes {
        seen: Arc<Mutex<Vec<(usize, usize, bool, bool)>>>,
        run: Option<(usize, u32)>,
    }
    impl LaneServer for Lanes {
        fn hbm_bytes(&self) -> [u64; 5] { [0; 5] }
        fn clear_all(&mut self) { self.run = None; }
        fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, cancels: &[usize], _: HostRows<'_>) -> Stepped {
            for a in admits {
                self.seen.lock().unwrap().push((a.lane, a.prompt.len(), a.params.cache_prompt, a.params.read_ahead));
                self.run = Some((a.lane, 5));
            }
            let (lane, n) = self.run.ok_or("no lane")?;
            let done = |out, stopped_by_cancel| vec![(lane, GenReport { generated_tokens: out, stopped_by_cancel, ..Default::default() })];
            if cancels.contains(&lane) {
                self.run = None;
                return Ok(BatchLaneStepResult { dones: done(vec![], true), ..Default::default() });
            }
            assert!(cancels.is_empty(), "the cancel of another lane");
            if n > 0 {
                // (its prompt is still read)
                self.run = Some((lane, n - 1));
                return Ok(BatchLaneStepResult::default());
            }
            self.run = None;
            Ok(BatchLaneStepResult { tokens: vec![(lane, 3)], dones: done(vec![3], false), ..Default::default() })
        }
    }
    const PROFILE: WorkerProfile = WorkerProfile {
        version: 1,
        worker_arg: "--test-batch-worker",
        long_name: "Test Direct batch",
        short_name: "TEST",
        environment: Environment::Inherited,
        dense_conversion: false,
        predicted_position: false,
    };
    let (parent, child) = UnixStream::pair().unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let to = seen.clone();
    let worker = std::thread::spawn(move || serve_on_link(PROFILE, &mut Link::new(child).unwrap(), &mut Lanes { seen: to, run: None }));
    let mut link = Link::new(parent).unwrap();
    assert_eq!(link.code().unwrap(), READY);
    for _ in 0..6 {
        link.recv_u64().unwrap();
    }
    assert!(link.recv_prefix().unwrap().is_none());
    link.recv_widths().unwrap();
    assert_eq!(link.code().unwrap(), 0);
    let mut proxy = proxy_on(PROFILE, link, 3);
    let (a, b, c) = (vec![1; 900], vec![2; 800], vec![3; 700]);
    proxy.homes.give(2, &a, 0);
    proxy.homes.give(1, &b, 0);
    let go = AtomicBool::new(false);
    let next = |p: &[i32]| [p, &[3; 50]].concat();
    let one = GenParams { max_new: 1, ..Default::default() };
    let read = proxy.read_ahead(&a, &next(&a), None, &go).unwrap().unwrap();
    assert!(!read.stopped_by_cancel);
    // (the lane still counts as the chat's, by the prompt it had)
    assert_eq!((proxy.homes.holding(&a, 0), proxy.homes.holding(&next(&a), 0)), (Some(2), None));
    assert!(proxy.read_ahead(&c, &next(&c), None, &go).unwrap().is_none());
    // a request alone runs in the first lane, and that lane is its chat's from then on
    proxy.generate_cancellable(&c, &one, None, &mut |_| {}).unwrap();
    assert!(proxy.read_ahead(&c, &next(&c), None, &go).unwrap().is_some());
    let stop = AtomicBool::new(true);
    assert!(proxy.read_ahead(&b, &next(&b), None, &stop).unwrap().unwrap().stopped_by_cancel);
    proxy.generate_cancellable(&c, &GenParams { cache_prompt: false, ..one }, None, &mut |_| {}).unwrap();
    assert!(!proxy.is_poisoned());
    drop(proxy);
    let _ = worker.join().unwrap().unwrap();
    assert_eq!(*seen.lock().unwrap(), [(2, 950, true, true), (0, 700, true, false), (0, 750, true, true), (1, 850, true, true), (0, 700, false, false)]);
}

/// On a load with steering a turn is read ahead without a dose, whatever the server's control says when it
/// begins or while it runs. A request that is steered, or finds out whether it is, may go on from none of
/// it, and one that is not from all.
#[test]
fn a_turn_is_read_ahead_without_the_dose_of_the_server() {
    use crate::engine::qwen3::prefix_cache::Reuse;
    use crate::steer::{Ask, Mode, Request};
    type Seen = Vec<(usize, Reuse, Option<u32>)>;
    struct Lanes {
        seen: Arc<Mutex<Seen>>,
        st: Arc<crate::steer::Steering>,
        next: Option<(usize, Option<u32>)>,
        run: Option<(usize, u32)>,
        live: Arc<Mutex<Vec<f32>>>,
    }
    impl LaneServer for Lanes {
        fn hbm_bytes(&self) -> [u64; 5] { [0; 5] }
        fn clear_all(&mut self) { self.run = None; }
        fn set_steer_dose_next(&mut self, lane: usize, dose: f32, _mode: u8) -> Reply<()> {
            self.next = Some((lane, Some(dose.to_bits())));
            Ok(())
        }
        fn set_steer_auto_next(&mut self, lane: usize, _: Option<usize>, _: usize) -> Reply<()> {
            self.next = Some((lane, None));
            Ok(())
        }
        fn set_steer_dose_live(&mut self, _: usize, dose: f32, _mode: u8) -> Reply<()> {
            self.live.lock().unwrap().push(dose);
            Ok(())
        }
        fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, _: &[usize], _: HostRows<'_>) -> Stepped {
            for a in admits {
                let (lane, dose) = self.next.take().ok_or("a request without its dose")?;
                assert_eq!(lane, a.lane, "the dose of another lane");
                self.seen.lock().unwrap().push((lane, a.params.reuse(), dose));
                self.run = Some((lane, 6));
            }
            let (lane, n) = self.run.ok_or("no lane")?;
            if n == 4 && self.seen.lock().unwrap().len() == 2 {
                // (someone turns the server's control on while the second prompt is read)
                self.st.set(&Ask { enabled: Some(true), mode: Some(Mode::Manual), alpha: Some(2.0) })?;
            }
            self.run = Some((lane, n.saturating_sub(1)));
            if n > 0 {
                return Ok(BatchLaneStepResult::default());
            }
            let report = GenReport { generated_tokens: vec![3], ..Default::default() };
            Ok(BatchLaneStepResult { tokens: vec![(lane, 3)], dones: vec![(lane, report)], ..Default::default() })
        }
    }
    const PROFILE: WorkerProfile = WorkerProfile {
        version: 1,
        worker_arg: "--test-batch-worker",
        long_name: "Test Direct batch",
        short_name: "TEST",
        environment: Environment::Inherited,
        dense_conversion: false,
        predicted_position: false,
    };
    let st = test_steering(1.0, 1.0);
    let (parent, child) = UnixStream::pair().unwrap();
    let (seen, live) = (Arc::new(Mutex::new(Vec::new())), Arc::new(Mutex::new(Vec::new())));
    let mut lanes = Lanes { seen: seen.clone(), st: st.clone(), next: None, run: None, live: live.clone() };
    let worker = std::thread::spawn(move || serve_on_link(PROFILE, &mut Link::new(child).unwrap(), &mut lanes));
    let mut link = Link::new(parent).unwrap();
    assert_eq!(link.code().unwrap(), READY);
    for _ in 0..6 {
        link.recv_u64().unwrap();
    }
    assert!(link.recv_prefix().unwrap().is_none());
    link.recv_widths().unwrap();
    assert_eq!(link.code().unwrap(), 0);
    let mut proxy = proxy_on(PROFILE, link, 3);
    proxy.steer = Some(st.clone());
    let a = vec![1; 900];
    proxy.homes.give(2, &a, 0);
    let go = AtomicBool::new(false);
    let off = Ask { enabled: Some(false), ..Ask::default() };
    let next = [&a[..], &[3; 50]].concat();
    // the control is on when the first read begins, and goes on during the second
    proxy.read_ahead(&a, &next, Some(Request::off()), &go).unwrap().unwrap();
    st.set(&off).unwrap();
    proxy.read_ahead(&a, &next, Some(Request::off()), &go).unwrap().unwrap();
    assert!(st.control().enabled && live.lock().unwrap().is_empty());
    let mut ask = |ask: Option<Ask>| {
        let p = GenParams { max_new: 1, steer: Some(Request::new(ask)), ..Default::default() };
        proxy.generate_cancellable(&next, &p, None, &mut |_| {}).unwrap();
    };
    ask(None);
    ask(Some(off));
    ask(Some(Ask { enabled: Some(true), mode: Some(Mode::Auto), alpha: None }));
    st.set(&off).unwrap();
    ask(None);
    drop(proxy);
    let _ = worker.join().unwrap().unwrap();
    let dose = |d: f32| Some(d.to_bits());
    assert_eq!(*seen.lock().unwrap(), [
        (2, Reuse::Ahead, dose(0.0)),
        (2, Reuse::Ahead, dose(0.0)),
        (0, Reuse::Asked, dose(2.0)),
        (0, Reuse::Keep, dose(0.0)),
        (0, Reuse::Asked, None),
        (0, Reuse::Keep, dose(0.0)),
    ]);
}

/// Lanes that draft have several tokens a step: the parent picks each of their rows at its own
/// place in the reply, and counts what was drafted and kept.
#[test]
fn a_step_of_a_drafting_lane_picks_several_rows_and_reports_its_drafts() {
    const PROFILE: WorkerProfile = WorkerProfile {
        version: 1,
        worker_arg: "--test-batch-worker",
        long_name: "Test Direct batch",
        short_name: "TEST",
        environment: Environment::Inherited,
        dense_conversion: false,
        predicted_position: false,
    };
    /// Three rows a step, each picked by the parent, behind a prompt of so many tokens.
    struct Three(u64);
    impl LaneServer for Three {
        fn hbm_bytes(&self) -> [u64; 5] {
            [0; 5]
        }
        fn clear_all(&mut self) {}
        fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, _: &[usize], mut host: HostRows<'_>) -> Stepped {
            assert_eq!(admits[0].params.spec_k, None);
            let row: Vec<u8> = [0.0f32, 2.0, 1.9, 1.8].iter().flat_map(|&x| crate::fp8::f32_to_bf16_rne(x).to_le_bytes()).collect();
            let picks: Vec<i32> = (0..3).map(|_| host.pick_row(1, 0, &row, 4, 4).unwrap().unwrap()).collect();
            let tokens = picks.iter().map(|&t| (1, t)).collect();
            let report = GenReport { generated_tokens: picks, drafted: 3, draft_accepted: 2, ..Default::default() };
            Ok(BatchLaneStepResult { tokens, dones: vec![(1, report)], drafted: vec![(1, 3)], read: Some((1, [self.0, 512])), ..Default::default() })
        }
    }
    struct Once(Option<LaneJob>, Vec<u64>);
    impl LaneFeed for Once {
        fn head(&mut self, _idle: bool) -> FeedHead {
            if self.0.is_some() { FeedHead::Job { exclusive: false } } else { FeedHead::End }
        }
        fn take(&mut self) -> Option<LaneJob> {
            self.0.take()
        }
        fn lanes(&mut self, view: &[LaneView]) {
            self.1.push(view[1].reused);
        }
    }
    let (parent, child) = UnixStream::pair().unwrap();
    let worker = std::thread::spawn(move || serve_on_link(PROFILE, &mut Link::new(child).unwrap(), &mut Three(700)));
    let mut link = Link::new(parent).unwrap();
    assert_eq!(link.code().unwrap(), READY);
    for _ in 0..6 {
        link.recv_u64().unwrap();
    }
    link.recv_prefix().unwrap();
    link.recv_widths().unwrap();
    assert_eq!(link.code().unwrap(), 0);
    let mut proxy = proxy_on(PROFILE, link, 2);
    // (lane 0 keeps another conversation, so this one takes lane 1)
    proxy.homes.give(0, &[9; 600], 0);
    proxy.prefix = Some(PrefixStats::of_words(std::array::from_fn(|i| i as u64 + 1)));
    proxy.drafter = Some(SpecInfo { method: "dflash2", draft_k: vec![1, 3, 7], samples: true, tree: None, drafter_matrix: None });
    let events = Arc::new(Mutex::new(Vec::new()));
    let mut ask = |spec_k: Option<u64>| {
        let seen = events.clone();
        let out = Box::new(move |ev| {
            seen.lock().unwrap().push(match ev {
                LaneOut::Started { lane, .. } => format!("lane {lane}"),
                LaneOut::Token(t) => format!("token {t}"),
                LaneOut::Step { emitted, drafted, accepted } => format!("step {emitted} {drafted} {accepted}"),
                LaneOut::Done(d) => d.report.map_or_else(|e| e, |r| format!("done {:?}", r.generated_tokens)),
                LaneOut::PromptCached(n) => format!("cached {n}"),
                LaneOut::PromptRead { rows, cached } => format!("read {rows}, {cached} kept"),
                LaneOut::Drafts(d) => format!("drafts {:?}", d.ids),
            });
        });
        // (a repetition penalty: the pick of a row depends on the rows before it)
        let penalties = crate::sampler_penalty::Penalties { presence: 0.15, ..crate::sampler_penalty::Penalties::for_vocab(4) };
        let params = GenParams { spec_k, penalties, temperature: 0.0, ..Default::default() };
        let job = LaneJob { id: 1, prompt: vec![0; 700], params, images: None, audio: None, cancel: Arc::default(), out };
        let mut feed = Once(Some(job), vec![]);
        proxy.serve_lanes(&mut feed).unwrap();
        // (the overview shows what the lane took over once its prompt is read on, and nothing without a request)
        assert_eq!(feed.1, if spec_k.is_none() { vec![0, 512, 0, 0] } else { vec![0] });
        std::mem::take(&mut *events.lock().unwrap())
    };
    assert_eq!(ask(None), ["lane 1", "read 700, 512 kept", "token 1", "token 2", "token 1", "step 2 3 2", "done [1, 2, 1]"]);
    // A pinned width, loaded or not, is refused before the lane is taken.
    for k in [2, 3] {
        assert!(matches!(&ask(Some(k))[..], [e] if e.contains("only available on one lane")));
    }
    drop(proxy);
    let _ = worker.join().unwrap().unwrap();
}

/// What two requests of six tokens hear on lanes that announce these draft widths, of which the first
/// asks to see its drafts.
fn heard_on_lanes_with(widths: &[u64]) -> [Vec<String>; 2] {
    const PROFILE: WorkerProfile = WorkerProfile {
        version: 1,
        worker_arg: "--test-batch-worker",
        long_name: "Test Direct batch",
        short_name: "TEST",
        environment: Environment::Inherited,
        dense_conversion: false,
        predicted_position: false,
    };
    /// A token behind each prompt, then steps that verify three drafts, of which two are right, or
    /// steps of one token on lanes that draft nothing.
    struct Drafting(Vec<u64>, [Option<(GenParams, Vec<i32>)>; 2]);
    impl LaneServer for Drafting {
        fn hbm_bytes(&self) -> [u64; 5] {
            [0; 5]
        }
        fn draft_widths(&self) -> Option<Vec<u64>> {
            Some(self.0.clone())
        }
        fn clear_all(&mut self) {}
        fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, _: &[usize], mut host: HostRows<'_>) -> Stepped {
            let mut r = BatchLaneStepResult::default();
            let plain = self.0.is_empty();
            for a in admits {
                assert!(!plain || a.params.ghost.is_none(), "an engine without drafts refuses the mark");
                self.1[a.lane] = Some((a.params, vec![]));
            }
            for (lane, slot) in self.1.iter_mut().enumerate() {
                let Some((p, out)) = slot else { continue };
                let step = if plain || out.is_empty() { &[0][..] } else { &[1, 2, 0] };
                if step.len() > 1 {
                    r.drafted.push((lane, 3));
                    if p.ghost.is_some() {
                        host.show_drafts(lane, &[1, 2, 3]).map_err(|e| e.to_string())?;
                    }
                }
                let step = &step[..step.len().min(p.max_new as usize - out.len())];
                r.tokens.extend(step.iter().map(|&t| (lane, t)));
                out.extend(step);
                if out.len() == p.max_new as usize {
                    r.dones.push((lane, GenReport { generated_tokens: std::mem::take(out), ..Default::default() }));
                    *slot = None;
                }
            }
            Ok(r)
        }
    }
    struct Queue(Vec<LaneJob>);
    impl LaneFeed for Queue {
        fn head(&mut self, _idle: bool) -> FeedHead {
            if self.0.is_empty() { FeedHead::End } else { FeedHead::Job { exclusive: false } }
        }
        fn take(&mut self) -> Option<LaneJob> {
            self.0.pop()
        }
        fn lanes(&mut self, _view: &[LaneView]) {}
    }
    let (parent, child) = UnixStream::pair().unwrap();
    let mut srv = Drafting(widths.to_vec(), [None, None]);
    let worker = std::thread::spawn(move || serve_on_link(PROFILE, &mut Link::new(child).unwrap(), &mut srv));
    let mut link = Link::new(parent).unwrap();
    assert_eq!(link.code().unwrap(), READY);
    for _ in 0..6 {
        link.recv_u64().unwrap();
    }
    link.recv_prefix().unwrap();
    let told = link.recv_widths().unwrap();
    assert_eq!(link.code().unwrap(), 0);
    let mut proxy = proxy_on(PROFILE, link, 2);
    proxy.drafter = announced(Some(SpecInfo { method: "test", draft_k: vec![3], samples: true, tree: None, drafter_matrix: None }), told);
    let events = [(); 2].map(|_| Arc::new(Mutex::new(Vec::new())));
    let jobs = events.iter().zip([true, false]).map(|(events, asks)| {
        let seen = events.clone();
        let out = Box::new(move |ev| {
            seen.lock().unwrap().push(match ev {
                LaneOut::Token(t) => format!("{t}"),
                LaneOut::Drafts(d) => format!("{:?} of {}, {}", d.ids, d.width, d.before_report),
                LaneOut::Step { emitted, drafted, accepted } => format!("step {emitted} {drafted} {accepted}"),
                LaneOut::Done(d) => format!("done {:?}", d.report.map(|r| r.generated_tokens.len())),
                _ => return,
            });
        });
        let ghost = asks.then(|| crate::ghost::GhostTap::new(|_| panic!("the request's own thread shows them")));
        let params = GenParams { max_new: 6, ghost, ..Default::default() };
        LaneJob { id: 1, prompt: vec![0; 9], params, images: None, audio: None, cancel: Arc::default(), out }
    });
    proxy.serve_lanes(&mut Queue(jobs.collect())).unwrap();
    drop(proxy);
    let _ = worker.join().unwrap().unwrap();
    events.map(|e| std::mem::take(&mut *e.lock().unwrap()))
}

/// The drafts of a lane's step reach its request behind the tokens of the step before and ahead of its
/// own, no more of them than the request still takes. One that did not ask hears of none.
#[test]
fn the_drafts_of_a_lane_s_step_reach_the_request_that_asked_ahead_of_their_tokens() {
    let [asked, quiet] = heard_on_lanes_with(&[3]);
    let steps = ["0", "[1, 2, 3] of 3, false", "1", "2", "0", "step 3 3 2", "[1, 2] of 3, false", "1", "2", "step 2 3 1", "done Ok(6)"];
    assert_eq!(asked, steps);
    assert_eq!(quiet, steps.into_iter().filter(|s| !s.starts_with('[')).collect::<Vec<_>>());
}

/// A server with a drafter marks a request that wants to see its drafts before the load says that no
/// drafted step found room. Such lanes answer it like any other request.
#[test]
fn a_wish_to_see_drafts_is_no_error_on_lanes_that_draft_nothing() {
    let [asked, quiet] = heard_on_lanes_with(&[]);
    let step = ["0", "step 1 0 0"];
    let all: Vec<&str> = std::iter::once("0").chain([step; 5].concat()).chain(["done Ok(6)"]).collect();
    assert_eq!(asked, all);
    assert_eq!(quiet, all);
}

/// Every lane's readouts arrive in the tap of the request they are of: behind its earlier tokens,
/// also those of its last step, and never in the lane's next request. One whose lane gives no
/// more is told why, and so is one whose worker stops.
#[test]
fn each_lane_s_readouts_reach_their_own_request() {
    const PROFILE: WorkerProfile = WorkerProfile {
        version: 1,
        worker_arg: "--test-batch-worker",
        long_name: "Test Direct batch",
        short_name: "TEST",
        environment: Environment::Inherited,
        dense_conversion: false,
        predicted_position: false,
    };
    /// A token a lane and step. A step's readout is published beside the next token, the last one
    /// beside its own.
    struct Telling(Vec<Option<(GenParams, Vec<i32>)>>);
    impl LaneServer for Telling {
        fn hbm_bytes(&self) -> [u64; 5] {
            [0; 5]
        }
        fn clear_all(&mut self) {}
        fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, _: &[usize], _: HostRows<'_>) -> Stepped {
            for a in admits {
                if a.prompt == [13] {
                    return Err("an unlucky prompt".into());
                }
                self.0[a.lane] = Some((a.params, vec![]));
            }
            let mut r = BatchLaneStepResult::default();
            for (lane, slot) in self.0.iter_mut().enumerate() {
                let Some((p, out)) = slot else { continue };
                out.push(lane as i32);
                r.tokens.push((lane, lane as i32));
                let (n, ends) = (out.len() as u64, out.len() as u64 == p.max_new);
                if let Some(tap) = &p.insight {
                    let told = (n.saturating_sub(2)..n).filter(|&s| s + 2 == n || (ends && s + 1 == n));
                    told.for_each(|step| {
                        let values = vec![vec![(10 * lane as u64 + step) as f32]];
                        tap.push(Item::Probes(crate::nic::insight::ProbeFrame { step, base: tap.base(), gen_from: tap.base() + step, values, core_us: 1.0 }));
                    });
                    if (lane, n) == (1, 2) {
                        tap.no_readout("its reader stopped");
                    }
                }
                if ends {
                    r.dones.push((lane, GenReport { generated_tokens: std::mem::take(out), ..Default::default() }));
                    *slot = None;
                }
            }
            Ok(r)
        }
    }
    struct Queue(std::collections::VecDeque<LaneJob>);
    impl LaneFeed for Queue {
        fn head(&mut self, _idle: bool) -> FeedHead {
            if self.0.is_empty() { FeedHead::End } else { FeedHead::Job { exclusive: false } }
        }
        fn take(&mut self) -> Option<LaneJob> {
            self.0.pop_front()
        }
        fn lanes(&mut self, _view: &[LaneView]) {}
    }
    let (parent, child) = UnixStream::pair().unwrap();
    let worker = std::thread::spawn(move || serve_on_link(PROFILE, &mut Link::new(child).unwrap(), &mut Telling(vec![None, None])));
    let mut link = Link::new(parent).unwrap();
    assert_eq!(link.code().unwrap(), READY);
    for _ in 0..6 {
        link.recv_u64().unwrap();
    }
    link.recv_prefix().unwrap();
    link.recv_widths().unwrap();
    assert_eq!(link.code().unwrap(), 0);
    let mut proxy = proxy_on(PROFILE, link, 2);
    let taps: Vec<InsightTap> = (0..5).map(|_| InsightTap::new()).collect();
    taps[0].set_base(10);
    let job = |id: usize, max_new, prompt: Vec<i32>, asks: bool| {
        let insight = asks.then(|| taps[id].clone());
        LaneJob { id: id as u64, prompt, params: GenParams { max_new, insight, ..Default::default() }, images: None, audio: None, cancel: Arc::default(), out: Box::new(|_| ()) }
    };
    // Lane 0 serves the requests 0, 2 and 3 one after the other, lane 1 the longer one beside them.
    let queue = [job(0, 3, vec![1], true), job(1, 9, vec![1], true), job(2, 2, vec![1], false), job(3, 2, vec![1], true)];
    proxy.serve_lanes(&mut Queue(queue.into())).unwrap();
    let got = |tap: &InsightTap| -> Vec<(u64, u64, f32)> {
        let of = |i| match i {
            Item::Probes(p) => (p.step, p.gen_from, p.values[0][0]),
            _ => panic!("probes"),
        };
        tap.drain().into_iter().map(of).collect()
    };
    assert_eq!(got(&taps[0]), [(0, 10, 0.0), (1, 11, 1.0), (2, 12, 2.0)]);
    assert_eq!(got(&taps[1]), (0..9).map(|n| (n, n, 10.0 + n as f32)).collect::<Vec<_>>());
    assert_eq!(got(&taps[2]), []);
    assert_eq!(got(&taps[3]), [(0, 0, 0.0), (1, 1, 1.0)]);
    let reasons: Vec<_> = taps.iter().map(InsightTap::no_readout_reason).collect();
    assert_eq!(reasons, [None, Some("its reader stopped".to_string()), None, None, None]);
    // The worker's end is told to every request it leaves.
    assert!(proxy.serve_lanes(&mut Queue([job(4, 3, vec![13], true)].into())).is_err_and(|e| e.contains("unlucky")));
    assert!(taps[4].take_no_readout().is_some_and(|e| e.contains("did not finish")));
    drop(proxy);
    assert!(worker.join().unwrap().is_err_and(|e| e.to_string().contains("unlucky")));
}

/// Lanes that take images: each request's go to its own lane and its report comes back, a request
/// the worker refuses ends alone, and one whose images are not its placeholders' never leaves.
#[test]
fn a_lane_takes_its_requests_images_and_may_refuse_them() {
    use crate::engine::direct_image::tests as pictures;
    const PROFILE: WorkerProfile = WorkerProfile {
        version: 1,
        worker_arg: "--test-batch-worker",
        long_name: "Test Direct batch",
        short_name: "TEST",
        environment: Environment::Inherited,
        dense_conversion: false,
        predicted_position: false,
    };
    /// Replies with the value of each of its images; refuses one of 13s.
    struct Seeing {
        spec: VisionSpec,
        images: Vec<Vec<PreparedImage>>,
    }
    impl LaneServer for Seeing {
        fn hbm_bytes(&self) -> [u64; 5] {
            [0; 5]
        }
        fn image_input(&self) -> Option<(&VisionSpec, ImageLimits)> {
            Some((&self.spec, limits(&self.spec)))
        }
        fn prefix_stats_of(&self, _: usize) -> Option<PrefixStats> {
            Some(PrefixStats::of_words(std::array::from_fn(|i| i as u64 + 1)))
        }
        fn set_images(&mut self, lane: usize, images: Vec<PreparedImage>) {
            self.images[lane] = images;
        }
        fn vision_report_of(&mut self, lane: usize) -> Option<VisionReport> {
            (!self.images[lane].is_empty()).then(|| VisionReport { images: self.images[lane].len(), ..Default::default() })
        }
        fn clear_all(&mut self) {}
        fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, _: &[usize], _: HostRows<'_>) -> Stepped {
            let mut r = BatchLaneStepResult::default();
            for a in admits {
                let seen: Vec<i32> = self.images[a.lane].iter().map(|im| i32::from(im.pixels[0])).collect();
                if seen.contains(&13) {
                    r.refused.push((a.lane, "an unlucky image".into()));
                } else {
                    r.tokens.extend(seen.iter().map(|&t| (a.lane, t)));
                    r.dones.push((a.lane, GenReport { generated_tokens: seen, ..Default::default() }));
                }
            }
            Ok(r)
        }
    }
    fn limits(spec: &VisionSpec) -> ImageLimits {
        ImageLimits::new("TEST", &pictures::cfg(spec, 6, 12), Some(spec))
    }
    struct Queue(std::collections::VecDeque<LaneJob>);
    impl LaneFeed for Queue {
        fn head(&mut self, _idle: bool) -> FeedHead {
            if self.0.is_empty() { FeedHead::End } else { FeedHead::Job { exclusive: false } }
        }
        fn take(&mut self) -> Option<LaneJob> {
            self.0.pop_front()
        }
        fn lanes(&mut self, _view: &[LaneView]) {}
    }
    let spec = crate::vision::test_util::qwen38_vision_spec();
    let served = spec.clone();
    let (parent, child) = UnixStream::pair().unwrap();
    let worker = std::thread::spawn(move || {
        serve_on_link(PROFILE, &mut Link::new(child).unwrap(), &mut Seeing { spec: served, images: vec![vec![]; 2] })
    });
    let mut link = Link::new(parent).unwrap();
    assert_eq!(link.code().unwrap(), READY);
    for _ in 0..6 {
        link.recv_u64().unwrap();
    }
    link.recv_prefix().unwrap();
    link.recv_widths().unwrap();
    assert_eq!(link.code().unwrap(), 0);
    let mut proxy = proxy_on(PROFILE, link, 2);
    proxy.images.limits = limits(&spec);
    let pad = spec.pads()[0];
    proxy.images.spec = Some(spec.clone());
    let image = |v: u16| pictures::image(&spec, (2, 3), v);
    let rows = image(0).n_tokens();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let job = |id: u64, runs: usize, images: Vec<PreparedImage>| {
        let events = seen.clone();
        let out = Box::new(move |ev| {
            if let LaneOut::Done(d) = ev {
                assert_eq!(d.prefix.is_some(), d.report.is_ok(), "a refusal tells nothing of another's reuse");
                let said = d.report.map_or_else(|e| e, |r| format!("{:?}", r.generated_tokens));
                events.lock().unwrap().push((id, said, d.vision.map(|v| v.images)));
            }
        });
        let prompt = (0..runs).flat_map(|_| std::iter::once(1).chain(std::iter::repeat_n(pad, rows))).chain([2]).collect();
        LaneJob { id, prompt, params: GenParams::default(), images: Some(images), audio: None, cancel: Arc::default(), out }
    };
    let queue = [
        job(1, 2, vec![image(5), image(6)]),
        job(2, 1, vec![image(13)]),
        job(3, 1, vec![]),
        job(4, 0, vec![]),
        job(5, 1, vec![image(7)]),
    ];
    proxy.serve_lanes(&mut Queue(queue.into())).unwrap();
    let mut seen = std::mem::take(&mut *seen.lock().unwrap());
    seen.sort();
    let got: Vec<_> = seen.iter().map(|(id, said, images)| (*id, said.as_str(), *images)).collect();
    assert!(matches!(got[..], [(1, "[5, 6]", Some(2)), (2, "an unlucky image", None), (3, _, None), (4, "[]", None), (5, "[7]", Some(1))]), "{got:?}");
    assert!(got[2].1.contains("placeholder"), "{got:?}");
    assert!(!proxy.is_poisoned());
    drop(proxy);
    let _ = worker.join().unwrap().unwrap();
}

#[test]
fn a_cancelled_request_ends_within_two_steps_and_the_worker_serves_the_next_one() {
    const PROFILE: WorkerProfile = WorkerProfile {
        version: 1,
        worker_arg: "--test-batch-worker",
        long_name: "Test Direct batch",
        short_name: "TEST",
        environment: Environment::Inherited,
        dense_conversion: false,
        predicted_position: false,
    };
    let (parent, child) = UnixStream::pair().unwrap();
    let steps = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let seen = steps.clone();
    let worker = std::thread::spawn(move || {
        let mut link = Link::new(child).unwrap();
        serve_on_link(PROFILE, &mut link, &mut Counting { quiet: 3, lane: None, steps: seen })
    });
    let mut link = Link::new(parent).unwrap();
    assert_eq!(link.code().unwrap(), READY);
    for _ in 0..6 {
        link.recv_u64().unwrap();
    }
    assert!(link.recv_prefix().unwrap().is_none());
    assert_eq!(link.recv_widths().unwrap(), None);
    assert_eq!(link.code().unwrap(), 0);
    let mut proxy = proxy_on(PROFILE, link, 1);
    let plain = |max_new| GenParams { max_new, ..Default::default() };
    let penal = |max_new| GenParams {
        logprobs: Some(crate::logprobs::LogprobTap::new(1)),
        ..plain(max_new)
    };
    // Uncancelled, plain and with rows picked by the parent.
    let mut got = Vec::new();
    let r = proxy.generate_cancellable(&[1, 2], &plain(4), None, &mut |t| got.push(t)).unwrap();
    assert_eq!((r.generated_tokens, r.stopped_by_cancel), (vec![4, 5, 6, 7], false));
    assert_eq!(got, vec![4, 5, 6, 7]);
    let r = proxy.generate_cancellable(&[1, 2], &penal(3), None, &mut |_| {}).unwrap();
    assert_eq!((r.generated_tokens, r.stopped_by_cancel), (vec![1, 1, 1], false));
    // The parent counts what the worker did, and a request that asks sees each step's drafts first.
    let (launches, shown) = (Arc::new(Mutex::new(vec![])), Arc::new(Mutex::new(vec![])));
    let (to, show) = (launches.clone(), shown.clone());
    proxy.live_profile().unwrap().set_launch_sink(Some(Box::new(move |ev| to.lock().unwrap().push(Launch::of(ev)))));
    let ghost = Some(crate::ghost::GhostTap::new(move |d| show.lock().unwrap().push(d.ids.clone())));
    proxy.spec.vocab = 8;
    proxy.drafter = Some(SpecInfo { method: "test", draft_k: vec![2], samples: true, tree: None, drafter_matrix: None });
    proxy.generate_cancellable(&[1, 2], &GenParams { ghost, ..plain(4) }, None, &mut |_| {}).unwrap();
    (proxy.drafter, proxy.spec.vocab) = (None, 4);
    proxy.live_profile().unwrap().set_launch_sink(None);
    let step = |drafted| Launch::Step { emitted: 1, drafted, accepted: drafted / 2 };
    let launches = std::mem::take(&mut *launches.lock().unwrap());
    assert_eq!(launches[..3], [1, 2, 2].map(|rows| Launch::Prompt { rows, cached: 1 }));
    assert!(matches!(launches[3], Launch::First { .. }));
    // (the last step has given its lane up)
    assert_eq!(launches[4..], [step(2), step(2), step(0)]);
    assert_eq!(*shown.lock().unwrap(), [vec![5, 2], vec![6, 2]]);
    // A request's readouts arrive in its own tap, numbered behind its earlier tokens.
    let tap = InsightTap::new();
    tap.set_base(10);
    let read = GenParams { insight: Some(tap.clone()), ..plain(4) };
    let r = proxy.generate_cancellable(&[1, 2], &read, None, &mut |_| {}).unwrap();
    assert_eq!(r.generated_tokens, vec![4, 5, 6, 7]);
    let got: Vec<_> = tap.drain().into_iter().map(|i| match i {
        Item::Probes(p) => (p.step, p.gen_from, p.values[0][0]),
        _ => panic!("probes"),
    }).collect();
    assert_eq!(got, vec![(0, 10, 10.0), (1, 11, 11.0), (2, 12, 12.0)]);
    // Cancelled before the prompt is read, and after a few tokens; both ways of picking.
    for p in [plain(1_000_000), penal(1_000_000)] {
        let stop = AtomicBool::new(true);
        let before = steps.load(Ordering::SeqCst);
        let r = proxy.generate_cancellable(&[1, 2], &p, Some(&stop), &mut |_| panic!("a token after the cancel")).unwrap();
        assert!(r.stopped_by_cancel && r.generated_tokens.is_empty());
        assert!(steps.load(Ordering::SeqCst) - before <= 3);
        let stop = AtomicBool::new(false);
        let mut n = 0;
        let r = proxy
            .generate_cancellable(&[1, 2], &p, Some(&stop), &mut |_| {
                n += 1;
                stop.store(n == 5, Ordering::Relaxed);
            })
            .unwrap();
        assert!(r.stopped_by_cancel && (5..=7).contains(&r.generated_tokens.len()), "{}", r.generated_tokens.len());
        assert!(!proxy.is_poisoned());
    }
    let r = proxy.generate_cancellable(&[1, 2], &plain(2), None, &mut |_| {}).unwrap();
    assert_eq!(r.generated_tokens, vec![4, 5]);
    drop(proxy);
    let _ = worker.join().unwrap().unwrap();
}

#[test]
fn batch_wire_worker_loop_round_trip() -> io::Result<()> {
    const PROFILE: WorkerProfile = WorkerProfile {
        version: u64::from_le_bytes(*b"TESTDRW1"),
        worker_arg: "--test-batch-worker",
        long_name: "Test Direct batch",
        short_name: "TEST",
        environment: Environment::Inherited,
        dense_conversion: false,
        predicted_position: false,
    };
    let (parent_sock, child_sock) = UnixStream::pair()?;
    let ledger = [10, 20, 30, 40, 50];
    let handle = std::thread::spawn(move || {
        let mut link = Link::new(child_sock).unwrap();
        serve_on_link(PROFILE, &mut link, &mut FakeServer { ledger, clears: 0 })
    });

    let mut client = Link::new(parent_sock)?;
    assert_eq!(client.code()?, READY);
    let mut got_ledger = [0u64; 5];
    for slot in &mut got_ledger {
        *slot = client.recv_u64()?;
    }
    assert_eq!(got_ledger, ledger);
    assert_eq!(client.recv_u64()?, PROFILE.version);
    let reuse = PrefixStats::of_words(std::array::from_fn(|i| i as u64 + 1));
    assert_eq!(client.recv_prefix()?.map(|s| s.words()), Some(reuse.words()));
    assert_eq!(client.recv_widths()?, None);
    assert_eq!(client.code()?, 0);

    // Single-shot GENERATE round trip.
    client.tag(GENERATE)?;
    send_request(&mut client, &[4, 9], &GenParams { cache_prompt: true, ..Default::default() }, &[], &[])?;
    client.flush()?;
    assert_eq!(client.code()?, TOKEN);
    let tok = client.recv_i32()?;
    assert_eq!(tok, 10);
    assert_eq!(client.code()?, LAUNCH);
    assert!(matches!(client.recv_launch()?, Launch::First { .. }));
    assert_eq!(client.code()?, DONE);
    let mut report = client.recv_base_report(Some(vec![tok]))?;
    client.recv_acceptance(&mut report)?;
    client.recv_reuse(&mut report)?;
    assert_eq!((report.reused_tokens, report.prefix_common), (1, 2));
    assert_eq!(client.recv_prefix()?.map(|s| s.words()), Some(reuse.words()));
    assert!(client.recv_vision_report()?.is_none());
    assert_eq!(report.prompt_tokens, 2);
    assert_eq!(report.method, "fake-batch");

    // Lane session admit + cancel + end round trip.
    client.tag(LANE_SESSION_START)?;
    client.tag(LANE_STEP)?;
    client.send_u64(1)?;
    client.send_u64(1)?;
    send_request(&mut client, &[41], &GenParams { cache_prompt: false, ..Default::default() }, &[], &[])?;
    client.send_u64(1)?;
    client.send_u64(0)?;
    client.flush()?;
    assert_eq!(client.code()?, LANE_STEP_RESULT);
    assert_eq!(client.recv_u64()?, 1);
    assert_eq!(client.recv_u64()?, 1);
    assert_eq!(client.recv_i32()?, 42);
    assert_eq!([client.recv_u64()?, client.recv_u64()?, client.recv_u64()?], [0; 3], "drafts, readouts, and lanes without them");
    assert_eq!(client.recv_u64()?, 2);
    assert_eq!(client.recv_u64()?, 0);
    let mut cancelled = client.recv_base_report(None)?;
    client.recv_acceptance(&mut cancelled)?;
    client.recv_reuse(&mut cancelled)?;
    client.recv_prefix()?;
    assert!(client.recv_vision_report()?.is_none());
    assert!(cancelled.stopped_by_cancel);
    assert_eq!(client.recv_u64()?, 1);
    let mut completed = client.recv_base_report(None)?;
    client.recv_acceptance(&mut completed)?;
    client.recv_reuse(&mut completed)?;
    client.recv_prefix()?;
    assert!(client.recv_vision_report()?.is_none());
    assert_eq!(completed.reused_tokens, 0);
    assert_eq!(completed.generated_tokens, vec![42]);
    assert_eq!(client.recv_u64()?, 0, "no lane refused its request");

    client.tag(LANE_SESSION_END)?;
    client.flush()?;
    assert_eq!(client.code()?, DONE);

    client.tag(CLOSE)?;
    client.flush()?;
    let _ = handle.join().unwrap().unwrap();
    Ok(())
}

#[test]
fn lane_session_routes_initial_and_live_steer_doses_per_lane() -> io::Result<()> {
    const PROFILE: WorkerProfile = WorkerProfile {
        version: u64::from_le_bytes(*b"STEERST1"),
        worker_arg: "--test-steer-worker",
        long_name: "Steer test",
        short_name: "Steer",
        environment: Environment::Inherited,
        predicted_position: false,
        dense_conversion: false,
    };
    struct RecordingServer {
        next: Vec<(usize, f32)>,
        live: Vec<(usize, f32)>,
    }
    impl LaneServer for RecordingServer {
        fn hbm_bytes(&self) -> [u64; 5] { [0; 5] }
        fn clear_all(&mut self) {}
        fn set_steer_dose_next(&mut self, lane: usize, dose: f32, _mode: u8) -> Reply<()> {
            self.next.push((lane, dose));
            Ok(())
        }
        fn set_steer_dose_live(&mut self, lane: usize, dose: f32, _mode: u8) -> Reply<()> {
            self.live.push((lane, dose));
            Ok(())
        }
        fn step_lanes(&mut self, _admits: Vec<BatchLaneAdmit>, _cancels: &[usize], _host: HostRows<'_>) -> Stepped {
            Ok(BatchLaneStepResult::default())
        }
    }
    let (a, b) = UnixStream::pair()?;
    let mut client = Link::new(a)?;
    let handle = std::thread::spawn(move || {
        let mut srv = RecordingServer { next: Vec::new(), live: Vec::new() };
        let mut link = Link::new(b).unwrap();
        serve_session(PROFILE, &mut link, &mut srv).unwrap();
        (srv.next, srv.live)
    });
    client.tag(STEER_DOSE)?;
    client.send_u64(0)?;
    client.send_f32(0.0)?;
    client.tag(crate::engine::direct_steer::WIRE_MODE_OFF)?;
    client.tag(STEER_DOSE)?;
    client.send_u64(1)?;
    client.send_f32(3.5)?;
    client.tag(crate::engine::direct_steer::WIRE_MODE_MANUAL)?;
    client.tag(LANE_STEP)?;
    client.send_u64(0)?;
    client.send_u64(0)?;
    client.flush()?;
    assert_eq!(client.code()?, LANE_STEP_RESULT);
    assert_eq!(client.recv_u64()?, 0); // tokens
    assert_eq!(client.recv_u64()?, 0); // drafted
    assert_eq!([client.recv_u64()?, client.recv_u64()?], [0; 2]); // readouts, and lanes without them
    assert_eq!(client.recv_u64()?, 0); // dones
    assert_eq!(client.recv_u64()?, 0); // refused

    client.tag(STEER_DOSE_LIVE)?;
    client.send_u64(0)?;
    client.send_f32(2.0)?;
    client.tag(crate::engine::direct_steer::WIRE_MODE_MANUAL)?;
    client.tag(LANE_SESSION_END)?;
    client.flush()?;
    assert_eq!(client.code()?, DONE);
    let (next, live) = handle.join().unwrap();
    assert_eq!(next, vec![(0, 0.0), (1, 3.5)]);
    assert_eq!(live, vec![(0, 2.0)]);
    Ok(())
}

fn test_steering(dir_sign: f32, alpha: f64) -> Arc<crate::steer::Steering> {
    use crate::steer::{self, Ask, Direction, Layer, Mode, RuleSpec, SteerPatch, Steering};
    let mut dir = vec![0.0f32; 128];
    dir[0] = dir_sign;
    let (weights, w_unit, quant_cos) = steer::quantise(&dir);
    let d = Direction {
        direction: dir,
        weights,
        w_unit,
        quant_cos,
        threshold: 0.5,
        mean_base: 0.0,
        std_base: 1.0,
        mean_target: 1.0,
    };
    let patch = SteerPatch {
        name: "test-patch".into(),
        title: "Test".into(),
        what: "unit test".into(),
        base_label: "base".into(),
        target_label: "target".into(),
        model: "test".into(),
        hidden: 128,
        x_base: 127,
        layers: vec![Layer { layer: 4, dir: d }],
        trigger: 0,
        prompt: vec![],
        rule: RuleSpec { alpha, release: 0.2, ramp: 0.0, hold: None },
        alpha_min: -4.0,
        alpha_max: 4.0,
    };
    let st = Arc::new(Steering::new(patch));
    st.set(&Ask { enabled: Some(true), mode: Some(Mode::Manual), alpha: Some(alpha) }).unwrap();
    st
}

/// Finding 1: a partial per-request `gaudium_steer` (enabled=true, mode=manual, alpha=None)
/// pins the resolved dose on run 1 and keeps it through a resumed run (e.g. thinking-budget
/// cut) even when the server's live alpha changes before run 2.
#[test]
fn partial_steer_ask_keeps_resolved_dose_across_resumed_runs() {
    use crate::steer::{Ask, Mode, Request};
    let st = test_steering(1.0, 1.0);
    let req = Request::new(Some(Ask {
        enabled: Some(true),
        mode: Some(Mode::Manual),
        alpha: None,
    }));
    let run1 = crate::engine::direct_steer::effective_manual_dose_for(&st, Some(&req)).unwrap();
    assert!((run1 - 1.0).abs() < 1e-4);
    // Live alpha changes to 2.0 before thinking-budget resume.
    st.set(&Ask { enabled: None, mode: None, alpha: Some(2.0) }).unwrap();
    let resumed = req.clone();
    let run2 = crate::engine::direct_steer::effective_manual_dose_for(&st, Some(&resumed)).unwrap();
    assert_eq!(run2.to_bits(), run1.to_bits(), "resumed run must keep pinned alpha=1.0, not live 2.0");
    // A request with no per-request ask still tracks live control.
    let live_req = Request::new(None);
    let live_dose = crate::engine::direct_steer::effective_manual_dose_for(&st, Some(&live_req)).unwrap();
    assert!((live_dose - 2.0).abs() < 1e-4);
}

/// Finding 2: a worker whose loaded steering patch digest disagrees with the parent's cached
/// patch is rejected during READY handshake even when the HBM ledger matches.
#[test]
fn worker_ready_handshake_rejects_mismatched_steer_patch_digest() -> io::Result<()> {
    const PROFILE: WorkerProfile = WorkerProfile {
        version: u64::from_le_bytes(*b"STEERDG1"),
        worker_arg: "--test-digest-worker",
        long_name: "Steer digest test",
        short_name: "Steer",
        environment: Environment::Inherited,
        predicted_position: false,
        dense_conversion: false,
    };
    struct DigestServer(Option<[u64; 2]>);
    impl LaneServer for DigestServer {
        fn hbm_bytes(&self) -> [u64; 5] { [1, 2, 3, 4, 5] }
        fn clear_all(&mut self) {}
        fn steer_digest(&self) -> Option<[u64; 2]> { self.0 }
        fn step_lanes(&mut self, _: Vec<BatchLaneAdmit>, _: &[usize], _: HostRows<'_>) -> Stepped {
            Ok(BatchLaneStepResult::default())
        }
    }
    let parent_st = test_steering(1.0, 1.0);
    let other_st = test_steering(-1.0, 1.0);
    assert_ne!(
        crate::engine::direct_steer::patch_digest(&parent_st),
        crate::engine::direct_steer::patch_digest(&other_st),
    );
    for (worker_digest, expect_ok) in [
        (Some(crate::engine::direct_steer::patch_digest(&parent_st)), true),
        (Some(crate::engine::direct_steer::patch_digest(&other_st)), false),
        (None, false),
    ] {
        let (a, b) = UnixStream::pair()?;
        let handle = std::thread::spawn(move || {
            serve_on_link(PROFILE, &mut Link::new(b).unwrap(), &mut DigestServer(worker_digest))
        });
        let mut link = Link::new(a)?;
        assert_eq!(link.code()?, READY);
        for _ in 0..6 {
            let _ = link.recv_u64()?;
        }
        let _ = link.recv_prefix()?;
        assert_eq!(link.recv_widths()?, None);
        let got = crate::engine::direct_steer::read_worker_digest(&mut link, |l| l.code(), |l| l.recv_u64())?;
        let res = crate::engine::direct_steer::verify_worker_digest(Some(&parent_st), got);
        assert_eq!(res.is_ok(), expect_ok, "worker_digest={worker_digest:?} res={res:?}");
        link.tag(CLOSE)?;
        link.flush()?;
        let _ = handle.join().unwrap().unwrap();
    }
    Ok(())
}

/// Finding 3: if a steering dose reset fails on session clear (or cancel), `check_healthy`
/// fails `LANE_SESSION_END` and terminates the worker rather than accepting another session.
#[test]
fn failed_dose_reset_on_clear_ends_worker_session() -> io::Result<()> {
    const PROFILE: WorkerProfile = WorkerProfile {
        version: u64::from_le_bytes(*b"STEERFL1"),
        worker_arg: "--test-fault-worker",
        long_name: "Steer fault test",
        short_name: "Steer",
        environment: Environment::Inherited,
        predicted_position: false,
        dense_conversion: false,
    };
    struct FaultingClear {
        fault: Option<String>,
    }
    impl LaneServer for FaultingClear {
        fn hbm_bytes(&self) -> [u64; 5] { [0; 5] }
        fn clear_all(&mut self) {
            self.fault = Some("simulated H2D dose reset failure".into());
        }
        fn check_healthy(&self) -> Reply<()> {
            if let Some(e) = &self.fault {
                return Err(e.clone());
            }
            Ok(())
        }
        fn step_lanes(&mut self, _: Vec<BatchLaneAdmit>, _: &[usize], _: HostRows<'_>) -> Stepped {
            self.check_healthy()?;
            Ok(BatchLaneStepResult::default())
        }
    }
    let (a, b) = UnixStream::pair()?;
    let handle = std::thread::spawn(move || {
        let mut srv = FaultingClear { fault: None };
        serve_on_link(PROFILE, &mut Link::new(b).unwrap(), &mut srv)
    });
    let mut client = Link::new(a)?;
    assert_eq!(client.code()?, READY);
    for _ in 0..6 {
        let _ = client.recv_u64()?;
    }
    let _ = client.recv_prefix()?;
    assert_eq!(client.recv_widths()?, None);
    assert_eq!(client.code()?, 0);
    client.tag(LANE_SESSION_START)?;
    client.tag(LANE_SESSION_END)?;
    client.flush()?;
    assert_eq!(client.code()?, ERROR, "failed clear_all must return ERROR instead of DONE");
    let err = client.recv_text()?;
    assert!(err.contains("dose reset failure"), "{err}");
    // (no named harmless error: the card stays closed)
    let ended = handle.join().unwrap().unwrap_err();
    assert!(ended.to_string().contains("dose reset failure"), "{ended}");
    Ok(())
}

/// A step whose report is refused ends the worker behind its reason, not with an error of its own:
/// whether the card may be used again is what the family finds behind the last step. Any other
/// error of a step is the worker's too.
#[test]
fn a_refused_step_of_the_lanes_ends_the_worker_without_an_error() -> io::Result<()> {
    const PROFILE: WorkerProfile = WorkerProfile {
        version: u64::from_le_bytes(*b"REFUSED1"),
        worker_arg: "--test-refused-worker",
        long_name: "Refused step test",
        short_name: "Refused",
        environment: Environment::Inherited,
        predicted_position: false,
        dense_conversion: false,
    };
    const WHY: &str = "T128 step routing 34/606/76 expected stock=76";
    struct Refusing(Failed);
    impl LaneServer for Refusing {
        fn hbm_bytes(&self) -> [u64; 5] { [0; 5] }
        fn clear_all(&mut self) {}
        fn step_lanes(&mut self, _: Vec<BatchLaneAdmit>, _: &[usize], _: HostRows<'_>) -> Stepped {
            Err(self.0.clone())
        }
    }
    for failed in [Failed::step_refused(WHY), Failed::not_finite(false), WHY.into()] {
        let (a, b) = UnixStream::pair()?;
        let mut srv = Refusing(failed.clone());
        let handle = std::thread::spawn(move || serve_on_link(PROFILE, &mut Link::new(b).unwrap(), &mut srv));
        let mut client = Link::new(a)?;
        assert_eq!(client.code()?, READY);
        for _ in 0..6 {
            let _ = client.recv_u64()?;
        }
        let _ = client.recv_prefix()?;
        assert_eq!(client.recv_widths()?, None);
        assert_eq!(client.code()?, 0);
        client.tag(LANE_SESSION_START)?;
        client.tag(LANE_STEP)?;
        client.send_u64(0)?;
        client.send_u64(0)?;
        client.flush()?;
        assert_eq!((client.code()?, client.recv_text()?), (ERROR, failed.to_string()));
        assert_eq!(handle.join().unwrap(), failed.closed_as_usual().map_err(|e| e.to_string()));
    }
    Ok(())
}

/// On a steered, untapped batched server (`proxy.tapped == false`), a streamed request with
/// `gaudium_insight=true` forwards `insight` to the worker, receives per-token `SteerFrame`s
/// with no `no_readout` reason, and leaves unsteered/non-insight behavior untouched.
#[test]
fn steered_untapped_lanes_forward_insight_and_deliver_steer_frames() {
    use crate::nic::insight::{Item, SteerFrame};
    const PROFILE: WorkerProfile = WorkerProfile {
        version: u64::from_le_bytes(*b"STEERIN1"),
        worker_arg: "--test-insight-worker",
        long_name: "Steer insight test",
        short_name: "Steer",
        environment: Environment::Inherited,
        predicted_position: false,
        dense_conversion: false,
    };
    struct OneTok;
    impl LaneServer for OneTok {
        fn hbm_bytes(&self) -> [u64; 5] { [0; 5] }
        fn clear_all(&mut self) {}
        fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, _: &[usize], _: HostRows<'_>) -> Stepped {
            let mut r = BatchLaneStepResult::default();
            for a in admits {
                let tap = a
                    .params
                    .insight
                    .as_ref()
                    .expect("steered untapped lane must forward insight to worker");
                let base = tap.base();
                tap.push(Item::Steer(SteerFrame {
                    step: 0,
                    base,
                    gen_from: base,
                    dot: vec![vec![Some(1.25), None]],
                    norm: vec![vec![Some(4.0), None]],
                    alpha_in: 1.0,
                    alpha: vec![1.0],
                    armed: false,
                    fired: 0,
                    fired_all: 0,
                    rows_all: 1,
                    mode: "manual",
                    saturated: 0,
                    core_us: 0.0,
                    applied: Some(1.0),
                    prompt: false,
                    reading: None,
                }));
                r.tokens.push((a.lane, 7));
                r.dones.push((a.lane, GenReport { generated_tokens: vec![7], ..Default::default() }));
            }
            Ok(r)
        }
    }
    struct Once(Option<LaneJob>);
    impl LaneFeed for Once {
        fn head(&mut self, _idle: bool) -> FeedHead {
            if self.0.is_some() { FeedHead::Job { exclusive: false } } else { FeedHead::End }
        }
        fn take(&mut self) -> Option<LaneJob> { self.0.take() }
        fn lanes(&mut self, _: &[LaneView]) {}
    }
    let (parent, child) = UnixStream::pair().unwrap();
    let worker = std::thread::spawn(move || {
        serve_on_link(PROFILE, &mut Link::new(child).unwrap(), &mut OneTok)
    });
    let mut link = Link::new(parent).unwrap();
    assert_eq!(link.code().unwrap(), READY);
    for _ in 0..6 {
        let _ = link.recv_u64().unwrap();
    }
    let _ = link.recv_prefix().unwrap();
    assert_eq!(link.recv_widths().unwrap(), None);
    assert_eq!(link.code().unwrap(), 0);
    let mut proxy = proxy_on(PROFILE, link, 2);
    proxy.tapped = false;
    proxy.steer = Some(test_steering(1.0, 1.0));
    let tap = InsightTap::new();
    let job = LaneJob {
        id: 1,
        prompt: vec![1, 2, 3],
        params: GenParams { insight: Some(tap.clone()), ..Default::default() },
        images: None,
        audio: None,
        cancel: Arc::default(),
        out: Box::new(|_| {}),
    };
    proxy.serve_lanes(&mut Once(Some(job))).unwrap();
    assert!(tap.take_no_readout().is_none(), "steered untapped lane emits readouts and records no unavailable reason");
    let items = tap.drain();
    assert_eq!(items.len(), 1);
    assert!(matches!(
        &items[0],
        Item::Steer(f) if !f.prompt && f.dot == vec![vec![Some(1.25), None]] && f.norm == vec![vec![Some(4.0), None]]
    ));
    drop(proxy);
    let _ = worker.join().unwrap().unwrap();
}

/// Recheck Finding 1: on a 2-lane worker whose `clear_all()` wipes pending per-lane doses,
/// calling `GenEngine::generate_cancellable` (both `GENERATE` and `HOST_GENERATE`) with a
/// pinned nonzero `gaudium_steer` must preserve the pending dose across `clear_all()`.
#[test]
fn generate_cancellable_preserves_pinned_steer_dose_across_clear_all_on_two_lanes() {
    use crate::steer::{Ask, Mode, Request};
    const PROFILE: WorkerProfile = WorkerProfile {
        version: u64::from_le_bytes(*b"STEER1L1"),
        worker_arg: "--test-one-steer-worker",
        long_name: "Steer single-shot test",
        short_name: "Steer",
        environment: Environment::Inherited,
        predicted_position: false,
        dense_conversion: false,
    };
    struct ClearWipesNextDose {
        next_dose: [Option<f32>; 2],
        seen: Arc<Mutex<Vec<Option<f32>>>>,
    }
    impl LaneServer for ClearWipesNextDose {
        fn hbm_bytes(&self) -> [u64; 5] { [0; 5] }
        fn clear_all(&mut self) {
            self.next_dose = [None; 2];
        }
        fn set_steer_dose_next(&mut self, lane: usize, dose: f32, _mode: u8) -> Reply<()> {
            self.next_dose[lane] = Some(dose);
            Ok(())
        }
        fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, _: &[usize], mut host: HostRows<'_>) -> Stepped {
            let mut r = BatchLaneStepResult::default();
            for a in admits {
                let dose = self.next_dose[a.lane].take();
                self.seen.lock().unwrap().push(dose);
                let tok = if host.mask != 0 {
                    let row: Vec<u8> = [0.0f32, 3.0, 1.0, 0.5]
                        .iter()
                        .flat_map(|&x| crate::fp8::f32_to_bf16_rne(x).to_le_bytes())
                        .collect();
                    host.pick_row(a.lane, 0, &row, 4, 4).unwrap().unwrap()
                } else {
                    2
                };
                r.tokens.push((a.lane, tok));
                r.dones.push((a.lane, GenReport { generated_tokens: vec![tok], ..Default::default() }));
            }
            Ok(r)
        }
    }
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_w = seen.clone();
    let (parent, child) = UnixStream::pair().unwrap();
    let worker = std::thread::spawn(move || {
        let mut srv = ClearWipesNextDose { next_dose: [None; 2], seen: seen_w };
        serve_on_link(PROFILE, &mut Link::new(child).unwrap(), &mut srv)
    });
    let mut link = Link::new(parent).unwrap();
    assert_eq!(link.code().unwrap(), READY);
    for _ in 0..6 {
        let _ = link.recv_u64().unwrap();
    }
    let _ = link.recv_prefix().unwrap();
    let _ = link.recv_widths().unwrap();
    assert_eq!(link.code().unwrap(), 0);
    let mut proxy = proxy_on(PROFILE, link, 2);
    proxy.steer = Some(test_steering(1.0, 0.0));
    let ask = Ask { enabled: Some(true), mode: Some(Mode::Manual), alpha: Some(3.5) };
    // Path 1: GENERATE (greedy, card-picked).
    let p_greedy = GenParams { max_new: 1, steer: Some(Request::new(Some(ask.clone()))), ..Default::default() };
    proxy.generate_cancellable(&[1, 2], &p_greedy, None, &mut |_| {}).unwrap();
    // Path 2: HOST_GENERATE (logprobs -> host-picked).
    let p_host = GenParams {
        max_new: 1,
        logprobs: Some(crate::logprobs::LogprobTap::new(1)),
        steer: Some(Request::new(Some(ask))),
        ..Default::default()
    };
    proxy.generate_cancellable(&[1, 2], &p_host, None, &mut |_| {}).unwrap();
    drop(proxy);
    let _ = worker.join().unwrap().unwrap();
    let got = seen.lock().unwrap().clone();
    assert_eq!(got, vec![Some(3.5), Some(3.5)], "pending steer dose was wiped by clear_all in serve_one");
}

#[test]
fn steer_auto_wire_round_trip_and_verdict_persists_across_runs() {
    use crate::steer::{Ask, Mode, Request};
    const PROFILE: WorkerProfile = WorkerProfile {
        version: u64::from_le_bytes(*b"AUTOST01"),
        worker_arg: "--test-auto-steer-worker",
        long_name: "AutoSteer test",
        short_name: "AutoSteer",
        environment: Environment::Inherited,
        predicted_position: false,
        dense_conversion: false,
    };
    struct AutoMock {
        seen: Arc<Mutex<Vec<String>>>,
        next_auto: [Option<(Option<usize>, usize)>; 2],
        next_dose: [Option<f32>; 2],
    }
    impl LaneServer for AutoMock {
        fn hbm_bytes(&self) -> [u64; 5] { [0; 5] }
        fn clear_all(&mut self) {
            self.next_auto = [None; 2];
            self.next_dose = [None; 2];
        }
        fn set_steer_dose_next(&mut self, lane: usize, dose: f32, _mode: u8) -> Reply<()> {
            self.next_dose[lane] = Some(dose);
            self.next_auto[lane] = None;
            Ok(())
        }
        fn set_steer_auto_next(&mut self, lane: usize, reading: Option<usize>, verdict_row: usize) -> Reply<()> {
            self.next_auto[lane] = Some((reading, verdict_row));
            self.next_dose[lane] = None;
            Ok(())
        }
        fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, _: &[usize], _: HostRows<'_>) -> Stepped {
            let mut r = BatchLaneStepResult::default();
            for a in admits {
                if let Some((reading, vrow)) = self.next_auto[a.lane].take() {
                    self.seen.lock().unwrap().push(format!("auto:{reading:?}:{vrow}"));
                    r.steer_verdicts.push((a.lane, super::super::direct_steer::AutoVerdict::test(true, 2.5)));
                } else if let Some(dose) = self.next_dose[a.lane].take() {
                    self.seen.lock().unwrap().push(format!("fixed:{dose:.2}"));
                }
                r.tokens.push((a.lane, 7));
                r.dones.push((a.lane, GenReport { generated_tokens: vec![7], ..Default::default() }));
            }
            Ok(r)
        }
    }
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_w = seen.clone();
    let (parent, child) = UnixStream::pair().unwrap();
    let worker = std::thread::spawn(move || {
        let mut srv = AutoMock { seen: seen_w, next_auto: [None; 2], next_dose: [None; 2] };
        serve_on_link(PROFILE, &mut Link::new(child).unwrap(), &mut srv)
    });
    let mut link = Link::new(parent).unwrap();
    assert_eq!(link.code().unwrap(), READY);
    for _ in 0..6 {
        let _ = link.recv_u64().unwrap();
    }
    let _ = link.recv_prefix().unwrap();
    let _ = link.recv_widths().unwrap();
    assert_eq!(link.code().unwrap(), 0);
    let mut proxy = proxy_on(PROFILE, link, 2);
    proxy.steer = Some(test_steering(1.0, 2.5));

    // Run 1: Mode::Auto sends STEER_AUTO(None, 3); worker returns STEER_VERDICT(0, true) which
    // calls req.set_verdict(true).
    let req = Request::new(Some(Ask { enabled: Some(true), mode: Some(Mode::Auto), alpha: None }));
    let p1 = GenParams { max_new: 1, steer: Some(req.clone()), ..Default::default() };
    proxy.generate_cancellable(&[10, 20, 30, 40], &p1, None, &mut |_| {}).unwrap();
    // Run 2 (simulated thinking-budget cut with the same steer::Request): MUST skip probing and
    // send STEER_DOSE(2.50) directly!
    let p2 = GenParams { max_new: 1, steer: Some(req), ..Default::default() };
    proxy.generate_cancellable(&[10, 20, 30, 40, 7], &p2, None, &mut |_| {}).unwrap();

    drop(proxy);
    let _ = worker.join().unwrap().unwrap();
    assert_eq!(
        *seen.lock().unwrap(),
        vec!["auto:None:3".to_string(), "fixed:2.50".to_string()],
        "first run must probe Mode::Auto and resumed run must reuse the armed verdict as fixed dose"
    );
}

#[test]
fn batch_worker_process_receives_each_alias_load() {
    use crate::{engine::fp8_graph::WeightPrecision, decisions::KvDtype};

    const CASE: &str = "GAUDIUM_TEST_WORKER_ALIAS";
    const TEST: &str = "engine::direct_batch_worker::tests::batch_worker_process_receives_each_alias_load";
    const PROFILE: WorkerProfile = WorkerProfile {
        version: u64::from_le_bytes(*b"ALIASES1"),
        worker_arg: "--test-alias-worker",
        long_name: "Alias worker test",
        short_name: "Alias worker",
        environment: Environment::Inherited,
        predicted_position: false,
        dense_conversion: true,
    };

    let settings = |alias: &str| {
        let mut cfg = EngineConfig::new("shared-checkpoint".into(), "kernels".into());
        if alias == "compressed" {
            (cfg.max_ctx, cfg.lanes, cfg.prefix_slots) = (16384, 4, 8);
            cfg.precision = WeightPrecision::Fp8All;
            cfg.fp8_act = Some("compressed.act".into());
            cfg.fp8_cache = Some("compressed-weights".into());
            cfg.kv_fp8_values = Some(true);
        } else {
            assert_eq!(alias, "plain");
            (cfg.max_ctx, cfg.lanes, cfg.prefix_slots) = (8192, 2, 0);
            cfg.precision = WeightPrecision::Bf16;
            cfg.kv_fp8_values = Some(false);
            cfg.no_cache = true;
        }
        cfg.cache_dir = Some(PathBuf::from(alias));
        cfg
    };
    if let Ok(alias) = std::env::var(CASE) {
        let expected = settings(&alias);
        let card = crate::engine::direct_hbm::TestFixture::from_cards(
            &[("02:00.0", 0, Some(crate::engine::direct_hbm::TEST_CARD_BYTES))],
            Ok(Some("/dev/accel/accel_controlD0".into())),
        );
        crate::engine::direct_hbm::with_test_probes(card, || {
            serve_worker_in(PROFILE, |opening, _| {
                let cfg = opening.cfg;
                assert_eq!(cfg.model_dir, expected.model_dir);
                assert_eq!(cfg.max_ctx, expected.max_ctx);
                assert_eq!(cfg.lanes, expected.lanes);
                assert_eq!(cfg.prefix_slots, expected.prefix_slots);
                assert_eq!(cfg.precision, expected.precision);
                assert_eq!(cfg.kv_dtype, KvDtype::KvBf16);
                assert_eq!(cfg.kv_fp8_values, expected.kv_fp8_values);
                assert_eq!(cfg.fp8_act, expected.fp8_act);
                assert_eq!(cfg.fp8_cache, expected.fp8_cache);
                assert_eq!(cfg.cache_dir, expected.cache_dir);
                assert_eq!(cfg.no_cache, expected.no_cache);
                // The normal worker would acquire the device here.
                Err("alias settings received".into())
            })
        }).unwrap();
        return;
    }

    for alias in ["plain", "compressed"] {
        let cfg = settings(alias);
        let mut spec = crate::engine::qwen4::tests::spec_35b();
        spec.fp8_weights = alias == "compressed";
        spec.fp8_moe_experts = alias == "compressed";
        spec.fp8_values = alias == "compressed";
        spec.kv_dtype = KvDtype::KvBf16;
        let (socket, worker) = UnixStream::pair().unwrap();
        socket.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        socket.set_write_timeout(Some(Duration::from_secs(20))).unwrap();
        let mut link = Link::new(socket).unwrap();
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", TEST, "--nocapture"])
            .env(CASE, alias)
            .stdin(std::process::Stdio::from(OwnedFd::from(worker)))
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn().unwrap();
        let reply = (|| -> io::Result<_> {
            client::send_open_frame(&mut link, PROFILE, direct_owner::OPEN, &cfg, cfg.lanes, false, false, None, None, &spec)?;
            Ok((link.code()?, link.recv_text()?))
        })();
        if reply.is_err() {
            let _ = child.kill();
        }
        let output = child.wait_with_output().unwrap();
        assert!(
            output.status.success(),
            "worker failed for {alias}: {reply:?}\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(reply.unwrap(), (ERROR, "alias settings received".into()), "{alias}");
    }
}

#[test]
fn batch_open_frame_carries_hbm_limit_and_clears_cards() {
    const PROFILE: WorkerProfile = WorkerProfile {
        version: u64::from_le_bytes(*b"HBMCAP01"),
        worker_arg: "--test-hbm-cap-worker",
        long_name: "HBM cap test",
        short_name: "HBM cap",
        environment: Environment::Inherited,
        predicted_position: false,
        dense_conversion: false,
    };
    let spec = crate::engine::qwen4::tests::spec_35b();
    for cap in [None, Some(48u64 << 30)] {
        let (parent, child) = UnixStream::pair().unwrap();
        let mut tx = Link::new(parent).unwrap();
        let mut rx = Link::new(child).unwrap();
        let mut cfg = EngineConfig::new("model".into(), "kernels".into());
        cfg.max_ctx = 8192;
        cfg.lanes = 2;
        cfg.cards = Some("02:00.0".into());
        cfg.hbm_limit_bytes = cap;
        client::send_open_frame(&mut tx, PROFILE, direct_owner::OPEN, &cfg, 2, false, false, None, None, &spec).unwrap();

        let open = rx.code().unwrap();
        assert_eq!(open, direct_owner::OPEN);
        let version = rx.recv_u64().unwrap();
        let mut seen = None;
        serve_open_in(PROFILE, &mut rx, None, version, |opening, _| {
            seen = Some((opening.cfg.hbm_limit_bytes, opening.cfg.cards.clone(), opening.lanes));
            Err("inspected".into())
        })
        .unwrap();
        assert_eq!(seen, Some((cap, None, 2)));
        assert_eq!(tx.code().unwrap(), ERROR);
        assert_eq!(tx.recv_text().unwrap(), "inspected");
    }

    // Missing physical card in worker: inherited cap must NOT mask the missing card.
    let cardless = crate::engine::direct_hbm::TestFixture::from_cards(&[], Ok(None));
    crate::engine::direct_hbm::with_test_probes(cardless, || {
        let (parent, child) = UnixStream::pair().unwrap();
        let mut tx = Link::new(parent).unwrap();
        let mut rx = Link::new(child).unwrap();
        let mut cfg = EngineConfig::new("model".into(), "kernels".into());
        cfg.max_ctx = 8192;
        cfg.lanes = 2;
        cfg.cards = Some("02:00.0".into());
        cfg.hbm_limit_bytes = Some(40u64 << 30);
        client::send_open_frame(&mut tx, PROFILE, direct_owner::OPEN, &cfg, 2, false, false, None, None, &spec).unwrap();

        assert_eq!(rx.code().unwrap(), direct_owner::OPEN);
        let version = rx.recv_u64().unwrap();
        let mut entered = false;
        serve_open_in(PROFILE, &mut rx, None, version, |_, _| {
            entered = true;
            Ok(())
        })
        .unwrap();
        assert!(!entered, "worker must fail before load when no physical card is visible");
        assert_eq!(tx.code().unwrap(), ERROR);
        let err = tx.recv_text().unwrap();
        assert!(err.contains("no card is on this machine"), "{err}");
    });
}

#[test]
fn auto_steer_prompt_frame_counts_isolates_lanes_and_handles_cancel_and_resume() {
    use crate::engine::direct_steer::AutoVerdict;
    use crate::nic::insight::{InsightTap, Item};
    use crate::steer::{Ask, Mode, Request};
    use std::sync::atomic::AtomicUsize;

    const PROFILE: WorkerProfile = WorkerProfile {
        version: u64::from_le_bytes(*b"AUTOFR01"),
        worker_arg: "--test-auto-frame-worker",
        long_name: "AutoFrame test",
        short_name: "AutoFrame",
        environment: Environment::Inherited,
        predicted_position: false,
        dense_conversion: false,
    };

    struct CountingMock {
        auto_calls: Arc<AtomicUsize>,
        dose_calls: Arc<AtomicUsize>,
        verdicts_sent: Arc<AtomicUsize>,
        next_auto: [Option<(Option<usize>, usize)>; 2],
        next_dose: [Option<f32>; 2],
        /// Per-lane scripted verdict on probe: `(armed, reading_dot, dose)`.
        script: [Option<(bool, f32, f32)>; 2],
        /// Optional lane that stays pending for one step so a cancel can arrive before its verdict.
        delay_lane: Option<usize>,
        pending: [Option<(Option<usize>, usize)>; 2],
    }

    impl LaneServer for CountingMock {
        fn hbm_bytes(&self) -> [u64; 5] { [0; 5] }
        fn clear_all(&mut self) {
            self.next_auto = [None; 2];
            self.next_dose = [None; 2];
            self.pending = [None; 2];
        }
        fn set_steer_dose_next(&mut self, lane: usize, dose: f32, _mode: u8) -> Reply<()> {
            self.dose_calls.fetch_add(1, Ordering::Relaxed);
            self.next_dose[lane] = Some(dose);
            self.next_auto[lane] = None;
            Ok(())
        }
        fn set_steer_auto_next(&mut self, lane: usize, reading: Option<usize>, verdict_row: usize) -> Reply<()> {
            self.auto_calls.fetch_add(1, Ordering::Relaxed);
            self.next_auto[lane] = Some((reading, verdict_row));
            self.next_dose[lane] = None;
            Ok(())
        }
        fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, cancels: &[usize], _: HostRows<'_>) -> Stepped {
            let mut r = BatchLaneStepResult::default();
            for &lane in cancels {
                self.pending[lane] = None;
                self.next_auto[lane] = None;
                r.dones.push((lane, GenReport { stopped_by_cancel: true, ..Default::default() }));
            }
            for a in admits {
                if self.delay_lane == Some(a.lane) {
                    self.pending[a.lane] = self.next_auto[a.lane].take();
                    continue;
                }
                if let Some((reading, _)) = self.next_auto[a.lane].take() {
                    let (armed, dot, dose) = self.script[a.lane].unwrap_or((true, 8.5, 2.5));
                    let v = AutoVerdict {
                        armed,
                        reading,
                        dose,
                        raw_dot: if armed { 200 } else { -50 },
                        threshold: 100,
                        trigger_dot: dot,
                        reading_dot: dot,
                        norm: 25.0,
                        saturated: 0,
                    };
                    self.verdicts_sent.fetch_add(1, Ordering::Relaxed);
                    r.steer_verdicts.push((a.lane, v));
                }
                let _ = self.next_dose[a.lane].take();
                r.tokens.push((a.lane, 7));
                r.dones.push((a.lane, GenReport { generated_tokens: vec![7], ..Default::default() }));
            }
            Ok(r)
        }
    }

    let spawn_proxy = |script: [Option<(bool, f32, f32)>; 2], delay_lane: Option<usize>, steer: Option<Arc<crate::steer::Steering>>| {
        let auto_calls = Arc::new(AtomicUsize::new(0));
        let dose_calls = Arc::new(AtomicUsize::new(0));
        let verdicts_sent = Arc::new(AtomicUsize::new(0));
        let (ac, dc, vc) = (auto_calls.clone(), dose_calls.clone(), verdicts_sent.clone());
        let (parent, child) = UnixStream::pair().unwrap();
        let worker = std::thread::spawn(move || {
            let mut srv = CountingMock {
                auto_calls: ac,
                dose_calls: dc,
                verdicts_sent: vc,
                next_auto: [None; 2],
                next_dose: [None; 2],
                script,
                delay_lane,
                pending: [None; 2],
            };
            serve_on_link(PROFILE, &mut Link::new(child).unwrap(), &mut srv)
        });
        let mut link = Link::new(parent).unwrap();
        assert_eq!(link.code().unwrap(), READY);
        for _ in 0..6 {
            let _ = link.recv_u64().unwrap();
        }
        let _ = link.recv_prefix().unwrap();
        let _ = link.recv_widths().unwrap();
        assert_eq!(link.code().unwrap(), 0);
        let mut proxy = proxy_on(PROFILE, link, 2);
        proxy.tapped = false;
        proxy.steer = steer;
        (proxy, worker, auto_calls, dose_calls, verdicts_sent)
    };

    // 1. Counting: request WITHOUT steering performs zero STEER_AUTO / STEER_DOSE / STEER_VERDICT messages.
    {
        let (mut proxy, worker, auto_calls, dose_calls, verdicts_sent) =
            spawn_proxy([None, None], None, None);
        let p = GenParams { max_new: 1, ..Default::default() };
        proxy.generate_cancellable(&[10, 20, 30], &p, None, &mut |_| {}).unwrap();
        drop(proxy);
        let _ = worker.join().unwrap().unwrap();
        assert_eq!(auto_calls.load(Ordering::Relaxed), 0);
        assert_eq!(dose_calls.load(Ordering::Relaxed), 0);
        assert_eq!(verdicts_sent.load(Ordering::Relaxed), 0);
    }

    // 2. Counting + Resume: Mode::Off and Mode::Manual send 0 STEER_AUTO / 0 verdicts;
    //    Mode::Auto Run 1 with insight emits 1 prompt frame and suppresses NO_READOUT_REASON;
    //    Mode::Auto Run 1 without insight emits 0 frames;
    //    Mode::Auto Run 2 (resumed) sends 0 STEER_AUTO / 0 verdicts and emits 0 duplicate frames.
    {
        let (mut proxy, worker, auto_calls, dose_calls, verdicts_sent) =
            spawn_proxy([Some((true, 9.5, 2.5)), None], None, Some(test_steering(1.0, 2.5)));

        // Off with insight on a steered worker: 0 auto probes, 0 verdicts, insight forwarded (no NO_READOUT_REASON).
        let tap_off = InsightTap::new();
        let p_off = GenParams {
            max_new: 1,
            steer: Some(Request::new(Some(Ask { enabled: Some(false), mode: None, alpha: None }))),
            insight: Some(tap_off.clone()),
            ..Default::default()
        };
        proxy.generate_cancellable(&[10, 20, 30], &p_off, None, &mut |_| {}).unwrap();
        assert_eq!(auto_calls.load(Ordering::Relaxed), 0);
        assert_eq!(verdicts_sent.load(Ordering::Relaxed), 0);
        assert!(tap_off.drain().is_empty());
        assert!(tap_off.take_no_readout().is_none());

        // Mode::Auto Run 1 WITH insight: 1 auto probe, 1 verdict, 1 prompt frame, NO unavailable reason.
        let req = Request::new(Some(Ask { enabled: Some(true), mode: Some(Mode::Auto), alpha: None }));
        let tap_auto = InsightTap::new();
        let p_r1 = GenParams {
            max_new: 1,
            steer: Some(req.clone()),
            insight: Some(tap_auto.clone()),
            ..Default::default()
        };
        proxy.generate_cancellable(&[10, 20, 30, 40], &p_r1, None, &mut |_| {}).unwrap();
        assert_eq!(auto_calls.load(Ordering::Relaxed), 1);
        assert_eq!(verdicts_sent.load(Ordering::Relaxed), 1);
        assert!(tap_auto.take_no_readout().is_none(), "prompt frame must suppress NO_READOUT_REASON");
        let frames = tap_auto.drain();
        assert_eq!(frames.len(), 1);
        match &frames[0] {
            Item::Steer(f) => {
                assert!(f.prompt && f.armed && f.mode == "auto");
                assert_eq!(f.applied, Some(2.5));
                assert_eq!(f.dot, vec![vec![Some(9.5)]]);
            }
            other => panic!("expected prompt SteerFrame, got {other:?}"),
        }

        // Mode::Auto Run 2 (resumed after thinking-budget cut): 0 new auto probes, 0 verdicts, 0 duplicate frames.
        let doses_before = dose_calls.load(Ordering::Relaxed);
        let p_r2 = GenParams {
            max_new: 1,
            steer: Some(req),
            insight: Some(tap_auto.clone()),
            ..Default::default()
        };
        proxy.generate_cancellable(&[10, 20, 30, 40, 7], &p_r2, None, &mut |_| {}).unwrap();
        assert_eq!(auto_calls.load(Ordering::Relaxed), 1, "resumed run must not re-probe");
        assert_eq!(verdicts_sent.load(Ordering::Relaxed), 1, "resumed run must not emit a second verdict");
        assert_eq!(dose_calls.load(Ordering::Relaxed), doses_before + 1);
        assert!(tap_auto.drain().is_empty(), "resumed run must not emit a duplicate prompt frame");
        assert!(tap_auto.take_no_readout().is_none(), "resumed auto run must not emit NO_READOUT_REASON");

        // Mode::Auto WITHOUT insight: 1 verdict for req.set_verdict, zero insight taps touched.
        let req_no_ins = Request::new(Some(Ask { enabled: Some(true), mode: Some(Mode::Auto), alpha: None }));
        let p_no_ins = GenParams { max_new: 1, steer: Some(req_no_ins.clone()), ..Default::default() };
        proxy.generate_cancellable(&[10, 20, 30], &p_no_ins, None, &mut |_| {}).unwrap();
        assert_eq!(req_no_ins.begin_run(), Some(true));

        drop(proxy);
        let _ = worker.join().unwrap().unwrap();
    }

    // 3. Multi-lane isolation: two concurrent lanes (lane 0 armed + insight, lane 1 unarmed + insight)
    //    each receive strictly their own prompt frame and never each other's.
    {
        let (mut proxy, worker, _, _, verdicts_sent) = spawn_proxy(
            [Some((true, 9.5, 2.5)), Some((false, -1.5, 0.0))],
            None,
            Some(test_steering(1.0, 2.5)),
        );
        let tap0 = InsightTap::new();
        let tap1 = InsightTap::new();
        let done0 = Arc::new(AtomicBool::new(false));
        let done1 = Arc::new(AtomicBool::new(false));
        let (d0, d1) = (done0.clone(), done1.clone());
        let jobs = vec![
            LaneJob {
                id: 1,
                prompt: vec![1, 2, 3],
                params: GenParams {
                    max_new: 1,
                    steer: Some(Request::new(Some(Ask { enabled: Some(true), mode: Some(Mode::Auto), alpha: None }))),
                    insight: Some(tap0.clone()),
                    ..Default::default()
                },
                images: None,
                audio: None,
                cancel: Arc::default(),
                out: Box::new(move |ev| {
                    if matches!(ev, LaneOut::Done(_)) { d0.store(true, Ordering::Relaxed); }
                }),
            },
            LaneJob {
                id: 2,
                prompt: vec![4, 5, 6],
                params: GenParams {
                    max_new: 1,
                    steer: Some(Request::new(Some(Ask { enabled: Some(true), mode: Some(Mode::Auto), alpha: None }))),
                    insight: Some(tap1.clone()),
                    ..Default::default()
                },
                images: None,
                audio: None,
                cancel: Arc::default(),
                out: Box::new(move |ev| {
                    if matches!(ev, LaneOut::Done(_)) { d1.store(true, Ordering::Relaxed); }
                }),
            },
        ];
        struct TwoJobs(std::collections::VecDeque<LaneJob>);
        impl LaneFeed for TwoJobs {
            fn head(&mut self, _: bool) -> FeedHead {
                if self.0.is_empty() { FeedHead::End } else { FeedHead::Job { exclusive: false } }
            }
            fn take(&mut self) -> Option<LaneJob> { self.0.pop_front() }
            fn lanes(&mut self, _: &[LaneView]) {}
        }
        let mut feed = TwoJobs(jobs.into());
        proxy.serve_lanes(&mut feed).unwrap();
        drop(proxy);
        let _ = worker.join().unwrap().unwrap();
        assert!(done0.load(Ordering::Relaxed) && done1.load(Ordering::Relaxed));
        assert_eq!(verdicts_sent.load(Ordering::Relaxed), 2);
        let f0 = tap0.drain();
        let f1 = tap1.drain();
        assert_eq!(f0.len(), 1);
        assert_eq!(f1.len(), 1);
        assert!(tap0.take_no_readout().is_none());
        assert!(tap1.take_no_readout().is_none());
        match (&f0[0], &f1[0]) {
            (Item::Steer(a), Item::Steer(b)) => {
                assert!(a.prompt && a.armed && a.applied == Some(2.5) && a.dot == vec![vec![Some(9.5)]]);
                assert!(b.prompt && !b.armed && b.applied == Some(0.0) && b.dot == vec![vec![Some(-1.5)]]);
            }
            other => panic!("expected isolated SteerFrames, got {other:?}"),
        }
    }

    // 4. Cancel before verdict: delayed lane 0 is cancelled before verdict -> 0 frames emitted on lane 0.
    {
        let (mut proxy, worker, _, _, verdicts_sent) =
            spawn_proxy([Some((true, 9.5, 2.5)), None], Some(0), Some(test_steering(1.0, 2.5)));
        let tap = InsightTap::new();
        let cancel = Arc::new(AtomicBool::new(false));
        let c_trigger = cancel.clone();
        struct CancelOnce {
            job: Option<LaneJob>,
            cancel: Arc<AtomicBool>,
            polled: usize,
        }
        impl LaneFeed for CancelOnce {
            fn head(&mut self, _: bool) -> FeedHead {
                if self.job.is_some() {
                    return FeedHead::Job { exclusive: false };
                }
                self.polled += 1;
                if self.polled >= 2 {
                    self.cancel.store(true, Ordering::Relaxed);
                }
                FeedHead::End
            }
            fn take(&mut self) -> Option<LaneJob> { self.job.take() }
            fn lanes(&mut self, _: &[LaneView]) {}
        }
        let mut feed = CancelOnce {
            job: Some(LaneJob {
                id: 3,
                prompt: vec![1, 2, 3],
                params: GenParams {
                    max_new: 1,
                    steer: Some(Request::new(Some(Ask { enabled: Some(true), mode: Some(Mode::Auto), alpha: None }))),
                    insight: Some(tap.clone()),
                    ..Default::default()
                },
                images: None,
                audio: None,
                cancel,
                out: Box::new(|_| {}),
            }),
            cancel: c_trigger,
            polled: 0,
        };
        proxy.serve_lanes(&mut feed).unwrap();
        drop(proxy);
        let _ = worker.join().unwrap().unwrap();
        assert_eq!(verdicts_sent.load(Ordering::Relaxed), 0);
        assert!(tap.drain().is_empty(), "cancelled request before verdict must emit no prompt frame");
    }

    // Per-token SteerFrame wire streaming on untapped steered workers (1-lane + 2-lane isolation)
    // and zero wire traffic when insight is off.
    {
        struct SteerFrameMock {
            taps: [Option<InsightTap>; 2],
            doses: [f32; 2],
            modes: [u8; 2],
            emitted: Arc<AtomicUsize>,
        }
        impl LaneServer for SteerFrameMock {
            fn hbm_bytes(&self) -> [u64; 5] { [0; 5] }
            fn clear_all(&mut self) { self.taps = [None, None]; }
            fn set_steer_dose_next(&mut self, lane: usize, dose: f32, mode: u8) -> Reply<()> {
                self.doses[lane] = dose;
                self.modes[lane] = mode;
                Ok(())
            }
            fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, _: &[usize], _: HostRows<'_>) -> Stepped {
                let mut r = BatchLaneStepResult::default();
                for a in admits {
                    let lane = a.lane;
                    let base = a.params.insight.as_ref().map_or(0, InsightTap::base);
                    if let Some(tap) = a.params.insight {
                        self.emitted.fetch_add(1, Ordering::Relaxed);
                        tap.push(Item::Steer(crate::nic::insight::SteerFrame {
                            step: 0,
                            base,
                            gen_from: base,
                            dot: vec![vec![None, Some(if lane == 0 { 12.5 } else { -3.25 }), Some(0.0)]],
                            norm: vec![vec![None, Some(40.0), Some(10.0)]],
                            alpha_in: self.doses[lane],
                            alpha: vec![self.doses[lane]],
                            armed: false,
                            fired: 0,
                            fired_all: 0,
                            rows_all: 1,
                            mode: if self.modes[lane] == crate::engine::direct_steer::WIRE_MODE_MANUAL { "manual" } else { "off" },
                            saturated: 0,
                            core_us: 0.0,
                            applied: Some(self.doses[lane]),
                            prompt: false,
                            reading: None,
                        }));
                        self.taps[lane] = Some(tap);
                    }
                    r.tokens.push((lane, 5));
                    r.dones.push((lane, GenReport { generated_tokens: vec![5], ..Default::default() }));
                }
                Ok(r)
            }
        }
        let emitted = Arc::new(AtomicUsize::new(0));
        let em_w = emitted.clone();
        let (parent, child) = UnixStream::pair().unwrap();
        let worker = std::thread::spawn(move || {
            let mut srv = SteerFrameMock { taps: [None, None], doses: [0.0; 2], modes: [0; 2], emitted: em_w };
            serve_on_link(PROFILE, &mut Link::new(child).unwrap(), &mut srv)
        });
        let mut link = Link::new(parent).unwrap();
        assert_eq!(link.code().unwrap(), READY);
        for _ in 0..6 { let _ = link.recv_u64().unwrap(); }
        let _ = link.recv_prefix().unwrap();
        let _ = link.recv_widths().unwrap();
        assert_eq!(link.code().unwrap(), 0);
        let mut proxy = proxy_on(PROFILE, link, 2);
        proxy.tapped = false;
        proxy.steer = Some(test_steering(1.0, 1.25));

        // 1-lane: with insight -> receives exact SteerFrame preserving None vs Some(0.0); without insight -> 0 frames.
        let tap = InsightTap::new();
        tap.set_base(11);
        let p_in = GenParams {
            max_new: 1,
            steer: Some(Request::new(Some(Ask { enabled: Some(true), mode: Some(Mode::Manual), alpha: Some(1.25) }))),
            insight: Some(tap.clone()),
            ..Default::default()
        };
        proxy.generate_cancellable(&[1, 2, 3], &p_in, None, &mut |_| {}).unwrap();
        assert!(tap.take_no_readout().is_none());
        let got = tap.drain();
        assert_eq!(got.len(), 1);
        match &got[0] {
            Item::Steer(f) => {
                assert_eq!((f.base, f.gen_from, f.mode, f.applied), (11, 11, "manual", Some(1.25)));
                assert_eq!(f.dot, vec![vec![None, Some(12.5), Some(0.0)]]);
                assert_eq!(f.norm, vec![vec![None, Some(40.0), Some(10.0)]]);
            }
            other => panic!("expected SteerFrame, got {other:?}"),
        }

        let before = emitted.load(Ordering::Relaxed);
        let p_no_in = GenParams { max_new: 1, ..Default::default() };
        proxy.generate_cancellable(&[1, 2, 3], &p_no_in, None, &mut |_| {}).unwrap();
        assert_eq!(emitted.load(Ordering::Relaxed), before, "request without insight must emit zero SteerFrames");

        // 2-lane serve_lanes: lane 0 insight ON vs lane 1 insight OFF -> lane 0 gets its frame, lane 1 emits 0.
        let tap_l0 = InsightTap::new();
        struct TwoJobs(std::collections::VecDeque<LaneJob>);
        impl LaneFeed for TwoJobs {
            fn head(&mut self, _: bool) -> FeedHead {
                if self.0.is_empty() { FeedHead::End } else { FeedHead::Job { exclusive: false } }
            }
            fn take(&mut self) -> Option<LaneJob> { self.0.pop_front() }
            fn lanes(&mut self, _: &[LaneView]) {}
        }
        let mut jobs = std::collections::VecDeque::new();
        jobs.push_back(LaneJob {
            id: 10,
            prompt: vec![1, 2],
            params: GenParams {
                max_new: 1,
                steer: Some(Request::new(Some(Ask { enabled: Some(true), mode: Some(Mode::Manual), alpha: Some(1.25) }))),
                insight: Some(tap_l0.clone()),
                ..Default::default()
            },
            images: None,
            audio: None,
            cancel: Arc::new(AtomicBool::new(false)),
            out: Box::new(|_| {}),
        });
        jobs.push_back(LaneJob {
            id: 11,
            prompt: vec![3, 4],
            params: GenParams { max_new: 1, ..Default::default() },
            images: None,
            audio: None,
            cancel: Arc::new(AtomicBool::new(false)),
            out: Box::new(|_| {}),
        });
        let before_lanes = emitted.load(Ordering::Relaxed);
        proxy.serve_lanes(&mut TwoJobs(jobs)).unwrap();
        assert_eq!(emitted.load(Ordering::Relaxed), before_lanes + 1, "only insight lane may produce a SteerFrame");
        let l0_items = tap_l0.drain();
        assert_eq!(l0_items.len(), 1);
        assert!(matches!(&l0_items[0], Item::Steer(f) if f.dot == vec![vec![None, Some(12.5), Some(0.0)]]));

        drop(proxy);
        let _ = worker.join().unwrap().unwrap();
    }
}

#[test]
fn proxy_generate_and_serve_lanes_answer_row_logprob_for_unmasked_and_masked_requests() {
    use crate::logprobs::LogprobTap;
    use crate::sampler_penalty::{Bias, Penalties, TokenMask};

    const PROFILE: WorkerProfile = WorkerProfile {
        version: 1,
        worker_arg: "--test-batch-worker",
        long_name: "Test Direct batch",
        short_name: "TEST",
        environment: Environment::Inherited,
        dense_conversion: false,
        predicted_position: false,
    };

    struct CaptureMock {
        captured: Arc<Mutex<Vec<f32>>>,
    }
    impl LaneServer for CaptureMock {
        fn hbm_bytes(&self) -> [u64; 5] {
            [0; 5]
        }
        fn clear_all(&mut self) {}
        fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, _: &[usize], mut host: HostRows<'_>) -> Stepped {
            assert_eq!(admits.len(), 1);
            let row: Vec<u8> = [0.0f32, 3.0, 2.0, 1.0]
                .iter()
                .flat_map(|&x| crate::fp8::f32_to_bf16_rne(x).to_le_bytes())
                .collect();
            let mut lps = Vec::new();
            let mut scoped = HostRows {
                mask: host.mask,
                lists: host.lists,
                link: host.link.as_deref_mut(),
                logprobs: Some(&mut lps),
            };
            let tok = scoped.pick_row_with_logprob(0, 0, &row, 4, 4).map_err(|e| e.to_string())?.unwrap();
            self.captured.lock().unwrap().extend(lps);
            let report = GenReport { generated_tokens: vec![tok], ..Default::default() };
            Ok(BatchLaneStepResult { tokens: vec![(0, tok)], dones: vec![(0, report)], ..Default::default() })
        }
    }

    struct Once(Option<LaneJob>);
    impl LaneFeed for Once {
        fn head(&mut self, _idle: bool) -> FeedHead {
            if self.0.is_some() { FeedHead::Job { exclusive: false } } else { FeedHead::End }
        }
        fn take(&mut self) -> Option<LaneJob> {
            self.0.take()
        }
        fn lanes(&mut self, _: &[LaneView]) {}
    }

    let captured = Arc::new(Mutex::new(Vec::new()));
    let cap_worker = Arc::clone(&captured);
    let (parent, child) = UnixStream::pair().unwrap();
    let worker = std::thread::spawn(move || {
        serve_on_link(PROFILE, &mut Link::new(child).unwrap(), &mut CaptureMock { captured: cap_worker })
    });
    let mut link = Link::new(parent).unwrap();
    assert_eq!(link.code().unwrap(), READY);
    for _ in 0..6 {
        link.recv_u64().unwrap();
    }
    link.recv_prefix().unwrap();
    link.recv_widths().unwrap();
    assert_eq!(link.code().unwrap(), 0);
    let mut proxy = proxy_on(PROFILE, link, 1);
    proxy.capture = true;

    // 1. Single-request HOST_GENERATE (unmasked greedy with logprobs: true): matches API LogprobTap.
    let tap1 = LogprobTap::new(0);
    let p1 = GenParams { max_new: 1, temperature: 0.0, logprobs: Some(tap1.clone()), ..Default::default() };
    let r1 = proxy.generate_cancellable(&[1, 2], &p1, None, &mut |_| {}).unwrap();
    assert_eq!(r1.generated_tokens, vec![1]);
    let api1 = tap1.pop().unwrap();
    let got1 = captured.lock().unwrap().drain(..).collect::<Vec<_>>();
    assert_eq!(got1.len(), 1);
    assert_eq!(got1[0].to_bits(), (api1.logprob as f32).to_bits());

    // 2. Single-request HOST_GENERATE (masked logit_bias + logprobs: true): API gets post-mask
    //    logprob while capture receives NaN.
    let tap2 = LogprobTap::new(0);
    let p2 = GenParams {
        max_new: 1,
        temperature: 0.0,
        penalties: Penalties { bias: TokenMask::new(vec![(1, Bias::Ban)]), ..Penalties::for_vocab(4) },
        logprobs: Some(tap2.clone()),
        ..Default::default()
    };
    let r2 = proxy.generate_cancellable(&[1, 2], &p2, None, &mut |_| {}).unwrap();
    assert_eq!(r2.generated_tokens, vec![2]);
    let api2 = tap2.pop().unwrap();
    assert!(api2.logprob.is_finite());
    let got2 = captured.lock().unwrap().drain(..).collect::<Vec<_>>();
    assert_eq!(got2.len(), 1);
    assert!(got2[0].is_nan());

    // 3. One-lane routed server HOST_STEP (unmasked seeded with logprobs: true): matches API LogprobTap.
    let tap3 = LogprobTap::new(0);
    let p3 = GenParams { max_new: 1, temperature: 0.8, seed: 5, logprobs: Some(tap3.clone()), ..Default::default() };
    let done = Arc::new(Mutex::new(None));
    let done_cb = Arc::clone(&done);
    let job = LaneJob {
        id: 1,
        prompt: vec![1, 2],
        params: p3,
        images: None,
        audio: None,
        cancel: Arc::default(),
        out: Box::new(move |ev| {
            if let LaneOut::Done(d) = ev {
                *done_cb.lock().unwrap() = Some(d.report.unwrap().generated_tokens);
            }
        }),
    };
    proxy.serve_lanes(&mut Once(Some(job))).unwrap();
    let api3 = tap3.pop().unwrap();
    assert_eq!(*done.lock().unwrap(), Some(vec![api3.token]));
    let got3 = captured.lock().unwrap().drain(..).collect::<Vec<_>>();
    assert_eq!(got3.len(), 1);
    assert_eq!(got3[0].to_bits(), (api3.logprob as f32).to_bits());

    drop(proxy);
    let _ = worker.join().unwrap().unwrap();

    // 4. Capture-off proxy (`capture == false`) never checks for ROW_LOGPROB on ordinary rows:
    //    if a peer sends ROW_LOGPROB on a capture-off connection, both HOST_GENERATE and
    //    HOST_STEP refuse it as an unexpected frame.
    for routed in [false, true] {
        let cap_off = Arc::new(Mutex::new(Vec::new()));
        let (parent, child) = UnixStream::pair().unwrap();
        let worker = std::thread::spawn(move || {
            serve_on_link(PROFILE, &mut Link::new(child).unwrap(), &mut CaptureMock { captured: cap_off })
        });
        let mut link = Link::new(parent).unwrap();
        assert_eq!(link.code().unwrap(), READY);
        for _ in 0..6 {
            link.recv_u64().unwrap();
        }
        link.recv_prefix().unwrap();
        link.recv_widths().unwrap();
        assert_eq!(link.code().unwrap(), 0);
        let mut proxy = proxy_on(PROFILE, link, 1);
        assert!(!proxy.capture);
        let p = GenParams { max_new: 1, temperature: 0.0, logprobs: Some(LogprobTap::new(0)), ..Default::default() };
        let err = if !routed {
            proxy.generate_cancellable(&[1, 2], &p, None, &mut |_| {}).unwrap_err()
        } else {
            let job = LaneJob {
                id: 2,
                prompt: vec![1, 2],
                params: p,
                images: None,
                audio: None,
                cancel: Arc::default(),
                out: Box::new(|_| {}),
            };
            proxy.serve_lanes(&mut Once(Some(job))).unwrap_err()
        };
        assert!(err.contains("unexpected"), "routed={routed}: expected unexpected-frame refusal, got {err}");
        drop(proxy);
        let _ = worker.join();
    }
}

/// A mismatch between parent and worker wire versions (for example G4DRAW05 vs G4DRAW06) is
/// refused in both directions at the start, before any card is opened, with a clear message naming
/// both versions.
#[test]
fn wire_version_mismatch_is_refused_in_both_directions_before_card_open() {
    let old_profile = WorkerProfile {
        version: u64::from_le_bytes(*b"G4DRAW05"),
        ..crate::engine::gemma4::direct::worker::PROFILE
    };
    let new_profile = crate::engine::gemma4::direct::worker::PROFILE;
    assert_eq!(new_profile.version, u64::from_le_bytes(*b"G4DRAW06"));

    // Both open-frame directions: old parent -> new worker, and new parent -> old worker.
    for (label, parent_prof, worker_prof, want_got, want_exp) in [
        ("old-parent-new-worker", old_profile, new_profile, "G4DRAW05", "G4DRAW06"),
        ("new-parent-old-worker", new_profile, old_profile, "G4DRAW06", "G4DRAW05"),
    ] {
        let (a, b) = UnixStream::pair().unwrap();
        let opened = Arc::new(AtomicBool::new(false));
        let opened_worker = Arc::clone(&opened);
        let worker = std::thread::spawn(move || {
            let mut link = Link::new(b).unwrap();
            let _open_tag = link.code().unwrap();
            let version = link.recv_u64().unwrap();
            serve_open_in(worker_prof, &mut link, None, version, |_, _| {
                opened_worker.store(true, Ordering::SeqCst);
                Ok(())
            })
        });
        let mut parent = Link::new(a).unwrap();
        parent.tag(direct_owner::OPEN).unwrap();
        parent.send_u64(parent_prof.version).unwrap();
        parent.flush().unwrap();
        assert_eq!(parent.code().unwrap(), ERROR, "{label}: worker must reply ERROR on version mismatch");
        let msg = parent.recv_text().unwrap();
        let worker_err = worker.join().unwrap().unwrap_err();
        assert!(!opened.load(Ordering::SeqCst), "{label}: card open must never run on version mismatch");
        for text in [&msg, &worker_err] {
            assert!(
                text.contains("incompatible") && text.contains(want_got) && text.contains(want_exp),
                "{label}: expected clear mismatch text with {want_got} and {want_exp}, got: {text}"
            );
        }
    }

    // Also cover the parent's READY check if a mismatched peer ever replies READY with an old version.
    let err = check_wire_version(new_profile, old_profile.version).unwrap_err();
    assert!(
        err.contains("incompatible") && err.contains("G4DRAW05") && err.contains("G4DRAW06"),
        "READY version check mismatch text unclear: {err}"
    );
    assert!(check_wire_version(new_profile, new_profile.version).is_ok());
}
