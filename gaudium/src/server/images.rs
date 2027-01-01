//! Image aliases on a resident stock Direct lease. The HTTP listener and gate
//! are shared with chat. No text decoder or chat turn is created.
use super::*;
use super::{handlers::serve_asset, shutdown::{accept_connections, start_tls}, turn_queue::Turn};
use crate::engine::{
    fp8_graph::WeightPrecision,
    qwen_image::{Model, Request},
};
use crate::json::{parse_json_bytes, quote_json, JsonValue as J};

use crate::engine::qwen_image::{outcome, Observation, Prepared, ResidentSession, CANCELLED};
use card_queue::CardQueue;
use std::sync::{atomic::AtomicUsize, mpsc, OnceLock};
mod lanes;
type Cancel = Arc<dyn Fn() -> bool + Send + Sync>;
fn watch_client(watch: Conn) -> Cancel {
    Arc::new(move || watch.peer_closed())
}

enum Job {
    Single(Box<dyn FnOnce(&mut ResidentSession<'_>) + Send>),
    Batch(
        Vec<crate::engine::qwen_image::ImageJob>,
        mpsc::SyncSender<Result<(), String>>,
    ),
}
struct Worker {
    id: String,
    jobs: mpsc::SyncSender<Job>,
    thread: thread::JoinHandle<Result<(), String>>,
    last: Instant,
}

impl Worker {
    // The thread that opens SCAL owns it through drain. Closing the sole
    // job sender ends its serve loop, even on early return.
    fn open(
        service: &Service,
        id: &str,
        watch: Cancel,
        card: Option<&CardQueue>,
    ) -> Result<Self, String> {
        let model = service.models[id].clone();
        let kernels = service.cfg.kernels_dir.clone();
        let edits = service.edits;
        let failed = service.failed.clone();
        let grant = card.map(|c| (c.config().owner.clone(), c.config().dir.clone()));
        let (jobs, rx) = mpsc::sync_channel::<Job>(0);
        let (ready, started) = mpsc::sync_channel(0);
        let thread = crate::threads::spawn_os(
            thread::Builder::new().name("image-owner".into()),
            move || {
                let watch = Mutex::new(Some(watch));
                let grant = grant
                    .as_ref()
                    .map(|(owner, dir)| (owner.as_str(), dir.as_path()));
                model.with_resident(
                    &kernels,
                    edits,
                    &failed,
                    grant,
                    &|| {
                        watch.lock().unwrap().as_ref().is_some_and(|gone| gone())
                            || crate::signals::term_requested()
                    },
                    |session| {
                        watch.lock().unwrap().take();
                        if ready.send(()).is_ok() {
                            for job in rx {
                                match job {
                                    Job::Single(run) => run(session),
                                    Job::Batch(jobs, complete) => {
                                        let _ = complete.send(session.render_batch(jobs));
                                    }
                                }
                            }
                        }
                        Ok(())
                    },
                )
            },
        )
        .map_err(|e| e.to_string())?;
        let worker = Self {
            id: id.to_owned(),
            thread,
            jobs,
            last: Instant::now(),
        };
        if started.recv().is_err() {
            worker.join(&service.failed)?;
            return Err("image owner ended during initialization".into());
        }
        Ok(worker)
    }
    fn join(self, failed: &AtomicBool) -> Result<(), String> {
        drop(self.jobs);
        self.thread.join().map_err(|_| {
            failed.store(true, Ordering::Release);
            "image owner panicked".to_string()
        })?
    }
    fn run(
        &self,
        r: Request,
        p: Prepared,
        watch: Conn,
        ending: Arc<Ending>,
        observe: impl Fn(usize, Option<Observation>) -> Result<(), String> + Send + 'static,
        progress: impl FnMut(usize, usize) -> Result<(), String>,
    ) -> Result<Vec<u8>, String> {
        let (events, rx) = mpsc::sync_channel(0);
        let owner = ending.clone();
        self.jobs
            .send(Job::Single(Box::new(move |s| {
                own(&owner, || watch.peer_closed(), observe, events, |cancel, progress| {
                    s.render(&r, p, cancel, progress)
                })
            })))
            .map_err(|_| "image worker lost")?;
        follow(rx, &ending, progress)
    }
}

enum Event {
    Step(usize, usize),
    End(Result<Vec<u8>, String>),
}

/// One render on the thread that owns the card, from its first look at the client to its last line.
fn own(
    ending: &Ending,
    left: impl Fn() -> bool + Sync,
    observe: impl Fn(usize, Option<Observation>) -> Result<(), String>,
    events: mpsc::SyncSender<Event>,
    render: impl FnOnce(
        &(dyn Fn() -> bool + Sync),
        &mut dyn FnMut(usize, usize, Option<Observation>) -> Result<(), String>,
    ) -> Result<Vec<u8>, String>,
) {
    let result = render(&|| ending.stop.asked(&left), &mut |i, n, sample| {
        observe(i, sample)?;
        ending.step(i);
        // The thread that writes the reply ended first. It recorded why.
        events
            .send(Event::Step(i, n))
            .map_err(|_| CANCELLED.to_string())
    });
    ending.log(&result);
    let _ = events.send(Event::End(result));
}

/// The same render on the thread that writes the reply.
fn follow(
    rx: mpsc::Receiver<Event>,
    ending: &Ending,
    mut progress: impl FnMut(usize, usize) -> Result<(), String>,
) -> Result<Vec<u8>, String> {
    for event in &rx {
        match event {
            Event::End(result) => return result,
            Event::Step(i, n) => {
                if let Err(e) = progress(i, n) {
                    // Before the receiver goes, because the owner may notice that first.
                    ending.stop.give_up();
                    return Err(e);
                }
            }
        }
    }
    Err("image worker ended without a reply".into())
}

/// Publishes what a watched step showed. The owner of the card calls it, so an error is the end of
/// the request and is not taken for a client that leaves at the same time.
fn observe(
    sample: Option<Observation>,
    run: &str,
    alias: &str,
    precision: &str,
    step: usize,
) -> Result<(), String> {
    if let Some(sample) = sample {
        crate::observatory::publish(sample.record(run, alias, precision, step)?)?;
    }
    Ok(())
}

/// Why a request ends early: the first reason that was seen. Nothing that happens while it cleans
/// up changes it.
struct Stop {
    why: OnceLock<&'static str>,
    shutdown: fn() -> bool,
}

impl Stop {
    fn new(shutdown: fn() -> bool) -> Self {
        Self {
            why: OnceLock::new(),
            shutdown,
        }
    }
    /// Looks for a reason to stop, and from the first one on says yes.
    // TODO(proof #1217): the recorded reason never changes, and a client is the reason only if no shutdown was asked for before it was seen to leave.
    fn asked(&self, left: impl FnOnce() -> bool) -> bool {
        if self.why.get().is_none() {
            // In this order. A shutdown that is not there now came after the client left.
            let left = left();
            if (self.shutdown)() {
                let _ = self.why.set("shutdown");
            } else if left {
                let _ = self.why.set("client-cancelled");
            }
        }
        self.why.get().is_some()
    }
    /// Stops the request for any other reason, unless it already has one.
    fn give_up(&self) {
        let _ = self.why.set("stopped");
    }
    /// How a request with this result ended, and for a cancelled one why. A picture or a device
    /// error stays one, whoever left.
    fn outcome<T>(&self, result: &Result<T, String>) -> &'static str {
        match outcome(result) {
            "cancelled" => self.why.get().copied().unwrap_or("stopped"),
            other => other,
        }
    }
}

/// How the thread that owns the card finished one request.
struct Ending {
    request: String,
    done: AtomicUsize,
    total: usize,
    stop: Arc<Stop>,
}

#[cfg(test)]
pub(super) static ENDINGS: Mutex<Vec<String>> = Mutex::new(vec![]);

impl Ending {
    fn new(run: &str, model: &str, request: &Request, total: usize, stop: Arc<Stop>) -> Self {
        Self {
            request: format!("run={run} model={} {}", quote_json(model), request.label()),
            done: AtomicUsize::new(0),
            total,
            stop,
        }
    }
    fn step(&self, n: usize) {
        self.done.store(n, Ordering::Relaxed);
    }
    fn line(&self, result: &Result<Vec<u8>, String>) -> String {
        format!(
            "image request {} steps={}/{} ended={}",
            self.request,
            self.done.load(Ordering::Relaxed),
            self.total,
            self.stop.outcome(result)
        )
    }
    /// The one terminal line of a request that reached the card's owner. It tells what was
    /// recorded when the request was stopped, and does not look at the client again.
    fn log(&self, result: &Result<Vec<u8>, String>) {
        let line = self.line(result);
        crate::log_behind!("{line}");
        #[cfg(test)]
        ENDINGS.lock().unwrap().push(line);
    }
}

#[test]
fn the_first_reason_to_stop_a_request_is_the_one_that_is_told() {
    let told = |stop: &Stop| {
        // A client that leaves does not turn a device error or a finished picture into a cancellation.
        assert_eq!(stop.outcome::<()>(&Err("queue timeout".into())), "error");
        assert_eq!(stop.outcome(&Ok(())), "complete");
        stop.outcome::<()>(&Err(CANCELLED.into()))
    };
    let (up, down): (fn() -> bool, fn() -> bool) = (|| false, || true);

    let stop = Stop::new(up);
    assert!(!stop.asked(|| false));
    assert_eq!(told(&stop), "stopped");
    assert!(stop.asked(|| true));
    // What comes later is no reason any more.
    let stop = Stop { shutdown: down, ..stop };
    stop.give_up();
    assert!(stop.asked(|| false));
    assert_eq!(told(&stop), "client-cancelled");

    // The shutdown stops it, and the client leaves while it cleans up.
    let stop = Stop::new(down);
    assert!(stop.asked(|| false));
    assert!(stop.asked(|| true));
    assert_eq!(told(&stop), "shutdown");
    // Both are there at the first look, so nothing shows that the client was first.
    let stop = Stop::new(down);
    assert!(stop.asked(|| true));
    assert_eq!(told(&stop), "shutdown");

    // A stalled reply ends the request, and the client leaves after that.
    let stop = Stop::new(up);
    stop.give_up();
    assert!(stop.asked(|| true));
    assert_eq!(told(&stop), "stopped");
}

/// The dashboard and the server's line tell the same end of a render on one lane, from its result.
/// What stops the request after a failure changes neither.
#[test]
fn one_lane_ends_as_its_result_says_whatever_stops_it_later() {
    use crate::engine::qwen_image::host::one_lane;
    use std::sync::atomic::AtomicU8;
    const CLIENT: u8 = 1;
    const SHUTDOWN: u8 = 2;
    static NOW: AtomicU8 = AtomicU8::new(0);
    let is = |what: u8| NOW.load(Ordering::Acquire) == what;
    let down: fn() -> bool = || NOW.load(Ordering::Acquire) == SHUTDOWN;
    let request = parse(false, "", br#"{"prompt":"red","size":"256x256","seed":5}"#)
        .unwrap()
        .request;
    let root = crate::engine::test_dir::TestDir::new("image_one_lane");
    let live = crate::live_report::LiveReporter::in_dir(&*root, "engine", "test", "engine", false);
    // What goes wrong in the render itself, if anything.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Fault {
        Nothing,
        /// The observation of step 2 cannot be published.
        Observation,
        /// The program of a prompt projection cannot be released.
        Projection,
        /// The kept programs cannot be released at the end.
        Release,
    }
    use Fault::*;
    // What happens, and when: `Prompt` before the prompt, `Dispatch` between the preparation and the
    // start of its projection, `At(n)` at the look before step n, `Reader` while the reply writes
    // step 2, `Late` once the render has failed or painted its last step.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum When {
        Never,
        Prompt,
        Dispatch,
        At(usize),
        Reader,
        Late,
    }
    use When::*;
    for (case, (fault, what, when, dashboard, line)) in [
        (Nothing, 0, Never, "complete", "3/3 ended=complete"),
        (Observation, 0, Never, "error", "1/3 ended=error"),
        (Observation, CLIENT, Late, "error", "1/3 ended=error"),
        (Observation, SHUTDOWN, Late, "error", "1/3 ended=error"),
        (Release, 0, Never, "error", "3/3 ended=error"),
        (Release, CLIENT, Late, "error", "3/3 ended=error"),
        (Release, SHUTDOWN, Late, "error", "3/3 ended=error"),
        (Release, CLIENT, At(2), "error", "1/3 ended=error"),
        (Nothing, CLIENT, At(2), "cancelled", "1/3 ended=client-cancelled"),
        (Nothing, SHUTDOWN, At(2), "cancelled", "1/3 ended=shutdown"),
        (Nothing, CLIENT, At(1), "cancelled", "0/3 ended=client-cancelled"),
        // The reply ends while the owner is in step 3, which then finds that nobody listens any more.
        (Nothing, CLIENT, Reader, "cancelled", "3/3 ended=client-cancelled"),
        (Nothing, 0, Reader, "cancelled", "3/3 ended=stopped"),
        // A picture that is done stays complete.
        (Nothing, CLIENT, Late, "complete", "3/3 ended=complete"),
        (Nothing, CLIENT, Dispatch, "cancelled", "0/3 ended=client-cancelled"),
        (Nothing, SHUTDOWN, Dispatch, "cancelled", "0/3 ended=shutdown"),
        (Projection, 0, Never, "error", "0/3 ended=error"),
        (Projection, CLIENT, Dispatch, "error", "0/3 ended=error"),
        (Projection, SHUTDOWN, Dispatch, "error", "0/3 ended=error"),
        // A client that leaves before the prompt never comes to it.
        (Nothing, CLIENT, Prompt, "cancelled", "0/3 ended=client-cancelled"),
    ]
    .into_iter()
    .enumerate()
    {
        NOW.store(0, Ordering::Release);
        let run = format!("one-lane-{case}");
        let stop = Arc::new(Stop::new(down));
        let ending = Ending::new(&run, "quick", &request, 3, stop.clone());
        let (events, rx) = mpsc::sync_channel(0);
        let looks = AtomicUsize::new(0);
        let left = || {
            let now = match looks.fetch_add(1, Ordering::AcqRel) {
                0 => Prompt,
                1 => Dispatch,
                n => At(n - 1),
            };
            if when == now {
                NOW.store(what, Ordering::Release);
            }
            is(CLIENT)
        };
        let (entered, in_step) = mpsc::channel();
        let (gone, reader) = mpsc::channel::<()>();
        let watched = move |step, sample| {
            if when == Reader && step == 3 {
                entered.send(()).unwrap();
                let _ = reader.recv_timeout(Duration::from_secs(10));
            }
            let result = observe(sample, "one-lane", "quick", "bf16", step);
            if result.is_err() && when == Late {
                NOW.store(what, Ordering::Release);
            }
            result
        };
        let result = thread::scope(|scope| {
            let (live, ending) = (&live, &ending);
            scope.spawn(move || {
                own(ending, left, watched, events, |cancel, progress| {
                    let late = |e: Result<(), String>| {
                        // The programs are released after the last look of the render.
                        if when == Late {
                            NOW.store(what, Ordering::Release);
                        }
                        e
                    };
                    let invalid = (fault == Observation).then_some(2);
                    let release = match fault {
                        Release => Err("release: queue timeout".to_string()),
                        _ => Ok(()),
                    };
                    let look = || cancel();
                    one_lane(live, invalid, fault == Projection, || late(release), &look, progress)
                })
            });
            let result = follow(rx, ending, |step, _| {
                if when == Reader && step == 2 {
                    in_step.recv_timeout(Duration::from_secs(10)).unwrap();
                    NOW.store(what, Ordering::Release);
                    stop.asked(|| is(CLIENT));
                    return Err("broken pipe".into());
                }
                Ok(())
            });
            drop(gone);
            result
        });
        let case = format!("{case}: {fault:?} {what} {when:?} {result:?}");
        assert_eq!(result.is_ok(), dashboard == "complete", "{case}");
        // After the late stop, as the old question would have been asked.
        assert!(when != Late || stop.asked(|| is(CLIENT)), "{case}");
        live.flush_for_test();
        let text = std::fs::read_to_string(live.path().unwrap()).unwrap();
        let record = parse_json_bytes(text.as_bytes()).unwrap();
        assert_eq!(record.get("outcome").unwrap().as_str(), Some(dashboard), "{case}");
        let lines = ENDINGS.lock().unwrap();
        let mine: Vec<_> = lines.iter().filter(|l| l.contains(&format!("run={run} "))).collect();
        assert!(mine.len() == 1 && mine[0].ends_with(line), "{case}: {mine:?}");
    }
}

// Resolve one pair of settings for every alias on the listener.
fn pairing_switches() -> [Option<std::ffi::OsString>; 2] {
    [
        std::env::var_os("GAUDIUM_IMAGE_PAIR_QKV"),
        std::env::var_os("GAUDIUM_IMAGE_PAIR_MLP"),
    ]
}

pub(super) struct Service {
    cfg: ServerConfig,
    tls: Option<crate::tls::TlsServer>,
    models: BTreeMap<String, Arc<Model>>,
    worker: Mutex<Option<Worker>>,
    // Standalone counterparts of AppState.card_op and its resident status.
    operation: Mutex<()>,
    loaded: Mutex<Option<String>>,
    failed: Arc<AtomicBool>,
    /// Whether the process was asked to end.
    shutdown: fn() -> bool,
    slot: lanes::Slots,
    pending: lanes::Pending,
    #[cfg(test)]
    host: Option<crate::engine::qwen_image::host::Probe>,
    edits: bool,
    turns: TurnQueue,
    card: Option<Arc<CardQueue>>,
}

impl Service {
    pub(super) fn new(cfg: ServerConfig, standalone: bool) -> Result<Self, String> {
        let switches = pairing_switches();
        Self::build(
            cfg,
            standalone,
            switches.each_ref().map(|s| s.as_deref()),
            Model::open,
            Model::validate_files,
        )
    }

    fn build(
        cfg: ServerConfig,
        standalone: bool,
        switches: [Option<&std::ffi::OsStr>; 2],
        open: impl Fn(&std::path::Path, WeightPrecision) -> Result<Model, String>,
        validate: impl Fn(&Model, &std::path::Path, bool) -> Result<(), String>,
    ) -> Result<Self, String> {
        let mut models = BTreeMap::new();
        let edits =
            !cfg.kernels_dir.as_os_str().is_empty() && std::env::var_os("GAUDIUM_H6").is_some();
        for entry in &cfg.models {
            if models
                .keys()
                .any(|id: &String| id.eq_ignore_ascii_case(&entry.id))
            {
                return Err(format!("duplicate image alias {}", entry.id));
            }
            let opts = cfg
                .per_model
                .iter()
                .find(|(id, _)| id == &entry.id)
                .map(|(_, o)| o.clone())
                .unwrap_or_default();
            // TODO(proof #1217): an image alias cannot silently discard a decoder or multi-card setting.
            if opts.direct_family.is_some()
                || opts.cards.is_some()
                || opts.nemochonk_transport.is_some()
                || opts.indexer_kv_dtype.is_some()
                || opts.draft_model.is_some()
                || opts.draft_beside.is_some()
                || opts.draft_lookup.is_some()
                || opts.draft_tokens.is_some()
                || opts.draft_fp8.is_some()
                || opts.draft_head.is_some()
                || opts.own_mtp
                || opts.kv_dtype.is_some()
                || opts.kv_fp8_values.is_some()
                || opts.kv_scales.is_some()
                || opts.lm_head.is_some()
                || opts.parts != Default::default()
                || opts.max_ctx.is_some()
                || opts.fp8_act.is_some()
                || opts.fp8_cache.is_some()
                || opts.vision_patches.is_some()
                || opts.vision_device.is_some()
                || opts.pooling.is_some()
                || opts.embed_batch.is_some()
                || opts.moe_form.is_some()
                || opts.ple_tier.is_some()
                || opts.prefix_cache.is_some()
                || opts.switch_hold_secs.is_some()
                || opts.effort_levels.is_some()
                || opts.moe_cache_mb != 0
                || opts.moe_cache_host_mb != 0
                || opts.rope_scaling != Default::default()
                || opts.moe_cache_tier != Default::default()
                || !opts.moe_lanes
            {
                return Err(format!(
                    "{} supports only image precision and parallelism",
                    entry.id
                ));
            }
            let model = open(&entry.dir, opts.precision.unwrap_or(WeightPrecision::Auto))?
                .with_lanes(
                    opts.parallel.unwrap_or(cfg.parallel),
                    &cfg.kernels_dir,
                    switches,
                )?;
            validate(&model, &cfg.kernels_dir, edits)?;
            models.insert(entry.id.clone(), Arc::new(model));
        }
        let tls = if standalone { start_tls(&cfg)? } else { None };
        let card = if standalone {
            cfg.card_queue.clone().map(CardQueue::new)
        } else {
            None
        };
        Ok(Self {
            cfg,
            tls,
            models,
            worker: Mutex::default(),
            operation: Mutex::default(),
            loaded: Mutex::default(),
            failed: Arc::default(),
            shutdown: crate::signals::term_requested,
            slot: Default::default(),
            pending: Default::default(),
            #[cfg(test)]
            host: None,
            edits,
            card,
            turns: TurnQueue::default(),
        })
    }
    pub(super) fn closed(&self) -> bool {
        self.worker.is_poisoned() || self.failed.load(Ordering::Acquire)
    }
    pub(super) fn ids(&self) -> impl Iterator<Item = &str> {
        self.models.keys().map(String::as_str)
    }
    pub(super) fn entry(&self, id: &str) -> Option<String> {
        let m = self.models.get(id)?;
        let flow = if self.cfg.kernels_dir.as_os_str().is_empty() {
            "host"
        } else {
            "direct"
        };
        let loaded = self.loaded.lock().unwrap().as_deref() == Some(id);
        Some(format!(
            r#"{{"id":{},"object":"model","precision":"{}","native_fp8":{},"vae_precision":"bf16","vision_precision":"bf16","steps":{},"fixed_steps":{},"image_generation":true,"image_editing":{},"rgba":true,"parallel":{},"pair_mlp":{},"pair_qkv":{},"flow":"{flow}","prefix_cache":true,"loaded":{loaded}}}"#,
            quote_json(id),
            m.precision(),
            m.native_fp8(),
            m.steps(),
            m.fixed_steps(),
            self.edits,
            m.lanes,
            m.pair_mlp,
            m.pair_qkv
        ))
    }
    pub(super) fn slots(&self) -> String {
        self.slot.json()
    }

    // TODO(proof #1217): finish and join the sole opener before allowing another alias to open.
    fn drain(&self, worker: &mut Option<Worker>) -> Result<bool, String> {
        if let Some(w) = worker.take() {
            self.loaded.lock().unwrap().take();
            w.join(&self.failed)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }
    pub(super) fn unload(&self) -> Result<bool, String> {
        let mut w = self.worker.lock().map_err(|_| "image worker lost")?;
        if self.closed() {
            return Err("image owner closed".into());
        }
        self.drain(&mut w)
    }
    fn standalone_unload(&self, reason: &str) -> Result<(), String> {
        let _op = self.operation.lock().map_err(|_| "image operation lost")?;
        let result = self.unload();
        if let Some(q) = &self.card {
            match &result {
                Ok(true) => q.released_engine(reason),
                Err(e) => q.teardown_failed(e),
                _ => {}
            }
        }
        result.map(drop)
    }
    fn standalone_idle(&self) {
        let Ok(_op) = self.operation.try_lock() else {
            return;
        };
        let Ok(mut worker) = self.worker.try_lock() else {
            return;
        };
        let Some(w) = worker.as_ref() else { return };
        let idle = w.last.elapsed().as_secs();
        let due = self.card.as_ref().map_or(
            self.cfg.idle_park_secs > 0 && idle >= self.cfg.idle_park_secs,
            |q| q.idle_verdict(0, 0, false, idle).is_some(),
        );
        if due {
            let result = self.drain(&mut worker);
            if let Some(q) = &self.card {
                match result {
                    Ok(_) => q.released_engine("idle image worker"),
                    Err(e) => q.teardown_failed(&e),
                }
            }
        }
    }
}

pub fn serve(cfg: ServerConfig, flags: &[&str]) -> Result<(), String> {
    super::say_build();
    for &flag in flags {
        if !matches!(
            flag,
            "--serve"
                | "--model"
                | "--precision"
                | "--kernels"
                | "--ui-dir"
                | "--host"
                | "--port"
                | "--api-key"
                | "--tls-cert"
                | "--tls-key"
                | "--tls-http"
                | "--hsts-max-age"
                | "--parallel"
                | "--lazy"
                | "--idle-park"
                | "--card-queue"
                | "--card-queue-dir"
                | "--card-owner"
                | "--card-lane"
                | "--card-lease"
                | "--idle-yield"
                | "--idle-release"
                | "--card-fair-wait"
                | "--card-fair-pause"
                | "--card-fair-max-wait"
                | "--card-telemetry"
                | "--card-telemetry-device"
        ) {
            return Err(format!("unsupported image server option {flag}"));
        }
    }
    if cfg
        .per_model
        .iter()
        .any(|(id, _)| !cfg.models.iter().any(|m| &m.id == id))
    {
        return Err("image serving requires known aliases".into());
    }
    let state = Arc::new(Service::new(cfg, true)?);
    let cfg = &state.cfg;
    let listener = TcpListener::bind((cfg.host.as_str(), cfg.port)).map_err(|e| e.to_string())?;
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    super::registry::commit()?;
    crate::signals::install();
    crate::live_report::enable_in_memory();
    telemetry::start(|_| {});
    if let Some(card) = &state.card {
        crate::live_report::set_queue_member();
        card.start();
    }
    if state.card.is_some() || cfg.idle_park_secs > 0 {
        let weak = Arc::downgrade(&state);
        thread::spawn(move || {
            while let Some(s) = weak.upgrade() {
                if crate::signals::term_requested() {
                    break;
                }
                s.standalone_idle();
                drop(s);
                thread::sleep(Duration::from_secs(1));
            }
        });
    }
    accept_connections(
        &state,
        &listener,
        || !crate::signals::term_requested(),
        connection,
    );
    // Shutdown cannot return while the device owner is draining its session.
    if let Some(q) = &state.card {
        q.stop()
    }
    let result = state.standalone_unload("image shutdown");
    if let Some(q) = &state.card {
        q.shutdown();
    }
    result?;
    Ok(())
}

fn connection(s: Arc<Service>, tcp: TcpStream) {
    let local = tcp
        .peer_addr()
        .is_ok_and(|a| a.ip().to_canonical().is_loopback());
    let Some(mut io) = Conn::open(tcp, s.tls.as_ref(), s.cfg.hsts_max_age) else {
        return;
    };
    let Some(req) = incoming(&s.cfg, s.tls.is_some(), &mut io, local) else {
        return;
    };
    if !routes::admits(
        &req.method,
        &req.path,
        s.cfg.api_key.is_some(),
        check_auth(&s.cfg, &req),
    ) {
        write_error(
            &mut io,
            401,
            "authentication_error",
            "invalid or missing API key",
        );
        return;
    }
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health" | "/v1/health") => {
            if s.closed() {
                write_error(&mut io, 503, "server_error", "image owner closed")
            } else {
                write_json(&mut io, 200, r#"{"status":"ok"}"#)
            }
        }
        ("GET", "/props" | "/models" | "/v1/models") => {
            let filter = req.query.get("model");
            let items = s
                .ids()
                .filter(|&id| filter.is_none_or(|f| f == id))
                .filter_map(|id| s.entry(id))
                .collect::<Vec<_>>();
            if items.is_empty() {
                write_error(&mut io, 404, "not_found_error", "unknown image model")
            } else {
                write_json(
                    &mut io,
                    200,
                    &format!(r#"{{"object":"list","data":[{}]}}"#, items.join(",")),
                )
            }
        }
        ("GET", "/gaudium/observatory") => {
            if req.query.get("view").is_some_and(|v| v != "frames")
                || req.query.contains_key("layer")
            {
                return write_error(
                    &mut io,
                    400,
                    "invalid_request_error",
                    "image observations support frames only",
                );
            }
            observation_page(None, &req, &mut io);
        }
        ("GET", "/slots") => write_json(&mut io, 200, &s.slots()),
        ("GET", "/gaudium/live") => {
            let card = telemetry::active().map_or("null".into(), |t| t.json());
            let slot = s.slots();
            write_json(
                &mut io,
                200,
                &format!(r#"{{"slots":{slot},"card":{card}}}"#),
            );
        }
        ("POST", "/v1/images/generations" | "/v1/images/edits") => s.render(None, &req, &mut io),
        ("POST", "/models/load") => {
            let body = parse_json_bytes(&req.body).ok();
            match body
                .as_ref()
                .and_then(|j| j.get("model"))
                .and_then(J::as_str)
            {
                Some(id) if s.contains(id) => s.preload(None, id, &mut io),
                _ => write_error(
                    &mut io,
                    400,
                    "invalid_request_error",
                    "expected a served image alias",
                ),
            }
        }
        ("POST", "/models/unload") => match s.standalone_unload("image unload") {
            Ok(()) => write_json(&mut io, 200, r#"{"success":true}"#),
            Err(e) => write_error(&mut io, 503, "server_error", &e),
        },
        ("GET" | "HEAD", p) if !routes::api_path(p) => serve_asset(
            &s.cfg,
            None,
            if matches!(p, "/" | "/ui" | "/ui/") {
                "/images.html"
            } else {
                p
            },
            &mut io,
            req.method == "GET",
        ),
        _ => write_error(&mut io, 404, "not_found_error", "unknown image route"),
    }
}

struct Input {
    model: Option<String>,
    request: Request,
    images: Vec<Vec<u8>>,
    stream: bool,
}

fn parse(edit: bool, content: &str, bytes: &[u8]) -> Result<Input, String> {
    let mut images = vec![];
    let j = if content.starts_with("multipart/form-data") {
        let mut parts = multipart::Multipart::new(bytes, &multipart::boundary(content)?);
        let mut fields = vec![];
        while let Some(part) = parts.next_part().map_err(|e| e.to_string())? {
            let mut value = vec![];
            parts
                .part()
                .read_to_end(&mut value)
                .map_err(|e| e.to_string())?;
            if matches!(part.name.as_str(), "image" | "image[]") {
                images.push(value);
                continue;
            }
            let v = match part.name.as_str() {
                "seed" | "steps" | "n" | "stream" => {
                    parse_json_bytes(&value).map_err(|e| e.to_string())?
                }
                _ => J::Str(String::from_utf8(value).map_err(|_| "expected text field")?),
            };
            fields.push((part.name, v));
        }
        J::Object(fields)
    } else {
        parse_json_bytes(bytes).map_err(|e| e.to_string())?
    };
    let mut seen = std::collections::BTreeSet::new();
    for (key, v) in j.as_object().ok_or("expected image request object")? {
        if !seen.insert(key) {
            return Err(format!("duplicate field {key}"));
        }
        match key.as_str() {
            "model" | "prompt" | "size" if v.as_str().is_some() => {}
            "seed" | "steps" if matches!(v,J::Int(x) if *x>=0) => {}
            "stream" if v.as_bool().is_some() => {}
            "background" if matches!(v.as_str(), Some("transparent" | "opaque")) => {}
            "response_format" if v.as_str() == Some("b64_json") => {}
            "output_format" if v.as_str() == Some("png") => {}
            "n" if matches!(v, J::Int(1)) => {}
            "image" if edit => {
                for item in v.as_array().unwrap_or(std::slice::from_ref(v)) {
                    let text = item.as_str().ok_or("expected base64 image")?;
                    let data = text.split_once(";base64,").map_or(text, |(_, s)| s);
                    images.push(crate::base64::decode(data).ok_or("invalid base64 image")?);
                }
            }
            _ => return Err(format!("unsupported image field or value: {key}")),
        }
    }
    if edit == images.is_empty() || images.len() > 10 {
        return Err("send 1 to 10 images only to the edits route".into());
    }
    let string = |k: &str| j.get(k).and_then(J::as_str);
    let request = Request::new(
        string("prompt").ok_or("missing prompt")?.into(),
        string("size").unwrap_or("1024x1024"),
        j.get("seed").and_then(J::as_u64).unwrap_or(0),
        j.get("steps").and_then(J::as_u64).map(|n| n as usize),
        string("background") == Some("transparent"),
    )?;
    Ok(Input {
        model: string("model").map(str::to_owned),
        request,
        images,
        stream: j.get("stream").and_then(J::as_bool).unwrap_or(false),
    })
}

impl Service {
    fn resolve(&self, req: &HttpRequest) -> Result<(&str, &Model, Input), String> {
        let edit = req.path.ends_with("/edits");
        if edit && !self.edits {
            return Err("image editing needs kernels and H6".into());
        }
        let input = parse(
            edit,
            req.headers.get("content-type").map_or("", String::as_str),
            &req.body,
        )?;
        let id = input.model.as_deref().unwrap_or(&self.cfg.models[0].id);
        let (id, m) = self.models.get_key_value(id).ok_or("unknown image model")?;
        Ok((id, m, input))
    }

    fn prepare(m: &Model, mut input: Input) -> Result<(Request, Prepared, usize), String> {
        for data in input.images {
            input.request.reference(m, &data)?;
        }
        let prepared = m.prepare(&input.request)?;
        let steps = prepared.steps();
        Ok((input.request, prepared, steps))
    }

    // The ordinary turn covers load and execution. The operation mutex
    // also excludes admin loads, idle parking and shutdown.
    fn execute<T>(
        &self,
        app: Option<&AppState>,
        id: &str,
        watch: &Cancel,
        run: impl FnOnce(&Worker) -> Result<T, String>,
    ) -> Result<T, String> {
        let cancelled = || watch() || crate::signals::term_requested() || self.closed();
        let card = app.and_then(|a| a.card.as_deref()).or(self.card.as_deref());
        if self.card.as_ref().is_some_and(|q| q.max_wait_due(false)) {
            self.standalone_idle();
        }
        let _claim = app.map(|a| a.cancel_turn_prefill());
        let _want = card.map(CardQueue::want);
        let _op = loop {
            if cancelled() {
                return Err(CANCELLED.into());
            }
            if let Some(c) = card {
                c.wait_turn(&cancelled)?;
            }
            let op = app
                .map_or(&self.operation, |a| &a.card_op)
                .lock()
                .map_err(|_| "card operation lost")?;
            if card.is_none_or(CardQueue::has_turn) {
                break op;
            }
        };
        if cancelled() {
            return Err(CANCELLED.into());
        }
        if let Some(a) = app {
            let slot = a.slot.lock().unwrap();
            if slot.admin_parked
                || slot.teardown_failed.is_some()
                || slot.active_requests != 0
                || a.fault_exit.stopping().is_some()
            {
                return Err("card unavailable for image load".into());
            }
            if slot.engine.is_some() {
                drop(slot);
                a.park_locked(false, "switching to image generation", true)?;
            }
        }
        let mut current = self.worker.lock().map_err(|_| "image worker lost")?;
        let result = (|| {
            if cancelled() {
                // A disconnect may race the drain of the previous chat owner.
                if let Some(q) = card
                    .filter(|q| current.is_none() && q.state() == CsState::CsHeld && !self.closed())
                {
                    q.released_engine("image switch cancelled");
                }
                return Err(CANCELLED.into());
            }
            if current.as_ref().is_none_or(|w| w.id != id) {
                self.drain(&mut current)?;
                let loaded = (|| {
                    #[cfg(test)]
                    if let Some(probe) = &self.host {
                        assert!(card.is_none());
                        return Ok(Worker::host(self, id, probe.clone()));
                    }
                    if let Some(q) = card {
                        q.reopen_if_held()?;
                        q.begin_load()?;
                    } else {
                        card_queue::wait_device_free(
                            &CardControl::from_env(),
                            Duration::from_secs(15),
                        )?;
                    }
                    Worker::open(self, id, watch.clone(), card)
                })();
                if let Some(q) = card {
                    if self.closed() {
                        q.teardown_failed("image session open or close unconfirmed")
                    }
                    q.end_load(loaded.is_ok());
                }
                *current = Some(loaded?);
                *self.loaded.lock().unwrap() = Some(id.to_owned());
            }
            let w = current.as_mut().unwrap();
            let result = run(w);
            w.last = Instant::now();
            if let Some(a) = app {
                a.slot.lock().unwrap().last_activity = w.last;
            }
            if result.is_err() {
                self.drain(&mut current)?;
                if let Some(q) = card {
                    q.released_engine("image request stopped")
                }
            }
            result
        })();
        drop(current);
        if self.closed() {
            let why = "image worker teardown unconfirmed";
            if let Some(a) = app {
                return Err(a.record_teardown_failure(why));
            }
            if let Some(q) = card {
                q.teardown_failed(why)
            }
        }
        result
    }

    fn turn<'a>(&'a self, app: Option<&'a AppState>, gone: impl Fn() -> bool) -> Option<Turn<'a>> {
        let turns = app.map_or(&self.turns, |a| &a.turns);
        turns.acquire_unless(
            app.map_or(0, |a| a.models.len()),
            || app.map_or(ResidentState::unheld(None), AppState::resident_state),
            || TurnLimits::read(self.cfg.queue_config.as_deref()),
            || gone() || crate::signals::term_requested() || self.closed(),
        )
    }
    pub(super) fn preload(&self, app: Option<&AppState>, id: &str, io: &mut Conn) {
        let Ok(watch) = io.try_clone() else { return };
        let watch = watch_client(watch);
        let Some(_turn) = self.turn(app, || watch()) else {
            return write_error(io, 503, "server_error", "image owner unavailable");
        };
        match self.execute(app, id, &watch, |_| Ok(())) {
            Ok(()) => write_json(io, 200, r#"{"success":true}"#),
            Err(e) => {
                eprintln!("[images] {e}");
                write_error(io, 503, "server_error", "image load failed")
            }
        }
    }
    pub(super) fn render(&self, app: Option<&AppState>, req: &HttpRequest, io: &mut Conn) {
        let Ok(watch) = io.try_clone() else { return };
        // Keep single-lane servers behind their original turn gate even
        // during body parsing. A grouped listener needs the alias first.
        let turn = if self.models.values().all(|m| m.lanes == 1) {
            let Some(turn) = self.turn(app, || watch.peer_closed()) else {
                return write_error(io, 503, "server_error", "image owner unavailable");
            };
            Some(turn)
        } else {
            None
        };
        let (id, m, input) = match self.resolve(req) {
            Ok(v) => v,
            Err(e) => return write_error(io, 400, "invalid_request_error", &e),
        };
        if m.lanes > 1 {
            return self.render_lanes(app, id, m, input, io);
        }
        let watch = watch_client(watch);
        let Some(turn) = turn.or_else(|| self.turn(app, || watch())) else {
            return write_error(io, 503, "server_error", "image owner unavailable");
        };
        let stream = input.stream;
        let (request, prepared, steps) = match Self::prepare(m, input) {
            Ok(p) => p,
            Err(e) => return write_error(io, 400, "invalid_request_error", &e),
        };
        let Ok(client) = io.try_clone() else { return };
        let _ = io.set_write_timeout(Some(Duration::from_secs(30)));
        if stream && write_sse_headers(io).is_err() {
            return;
        }
        let run = crate::observatory::new_id();
        let slot = self.slot.start(0, &run, id, steps);
        let stop = Arc::new(Stop::new(self.shutdown));
        let ending = Arc::new(Ending::new(&run, id, &request, steps, stop.clone()));
        let (alias, precision) = (id.to_owned(), m.precision());
        let watched = move |step, sample| observe(sample, &run, &alias, precision, step);
        let result = self.execute(app, id, &watch, |w| {
            w.run(request, prepared, client, ending, watched, |step, total| {
                slot.publish(step);
                if stream {
                    if let Err(e) = Self::progress(io, step, total) {
                        stop.asked(|| io.peer_closed());
                        return Err(e);
                    }
                }
                Ok(())
            })
        });
        drop(slot);
        drop(turn);
        Self::reply(io, stream, result)
    }

    fn progress(io: &mut Conn, step: usize, total: usize) -> Result<(), String> {
        let event = format!(r#"{{"type":"image.progress","step":{step},"steps":{total}}}"#);
        write_sse_chunk(io, format!("data: {event}\n\n").as_bytes()).map_err(|e| e.to_string())
    }

    fn reply(io: &mut Conn, stream: bool, result: Result<Vec<u8>, String>) {
        let data = match result {
            Ok(png) => {
                let created = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs();
                format!(
                    r#"{{"created":{created},"data":[{{"b64_json":"{}"}}]}}"#,
                    crate::base64::encode(&png)
                )
            }
            Err(e) => {
                eprintln!("[images] {e}");
                if !stream {
                    return write_error(io, 500, "server_error", "image generation failed");
                }
                r#"{"error":{"message":"image generation failed"}}"#.into()
            }
        };
        if stream {
            let _ = write_sse_chunk(io, format!("data: {data}\n\ndata: [DONE]\n\n").as_bytes());
            write_sse_end(io);
        } else {
            write_json(io, 200, &data)
        }
    }
}

#[test]
fn qwen_image_http() {
    let body=br#"{"model":"quick","prompt":"red","size":"512x768","steps":8,"stream":true,"background":"transparent","seed":8}"#;
    let r = parse(false, "", body).unwrap();
    assert!(r.stream && r.model.as_deref() == Some("quick"));
    assert!(parse(true, "", body).is_err());
    assert!(parse(false, "", br#"{"prompt":"a","mask":"b"}"#).is_err());
    assert!(parse(false, "", br#"{"prompt":"a","seed":-1}"#).is_err());
    let form=b"--x\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nred\r\n--x\r\nContent-Disposition: form-data; name=\"image\"; filename=\"in.png\"\r\n\r\nabc\r\n--x--\r\n";
    assert_eq!(
        parse(true, "multipart/form-data; boundary=x", form)
            .unwrap()
            .images,
        [b"abc"]
    );
    for p in ["/v1/images/generations", "/v1/images/edits"] {
        assert!(!routes::admits("POST", p, true, false));
        assert!(routes::admits("POST", p, true, true));
    }
}

// Keep image pipelines out of chat tokenizers, generation defaults and
// decoder planning. Both registries use the same listener and card turn.
pub(super) fn split(mut cfg: ServerConfig) -> Result<(ServerConfig, Option<Service>), String> {
    if !cfg
        .models
        .iter()
        .any(|m| m.dir.join("model_index.json").is_file())
    {
        return Ok((cfg, None));
    }
    let mut images = cfg.clone();
    (images.models, cfg.models) = cfg
        .models
        .into_iter()
        .partition(|m| m.dir.join("model_index.json").is_file());
    let is_image = |id: &String| images.models.iter().any(|m| &m.id == id);
    if cfg.models.is_empty()
        || cfg.models.iter().any(|m| {
            images
                .models
                .iter()
                .any(|i| i.id.eq_ignore_ascii_case(&m.id))
        })
        || cfg.mock_engine.is_some()
    {
        return Err("mixed service requires distinct image and real chat aliases".into());
    }
    cfg.per_model.retain(|(id, _)| !is_image(id));
    images.per_model.retain(|(id, _)| is_image(id));
    Ok((cfg, Some(Service::new(images, false)?)))
}
impl Service {
    pub(super) fn contains(&self, id: &str) -> bool {
        self.models.contains_key(id)
    }
    /// Lets a test ask one service to end without a signal to the whole process.
    #[cfg(test)]
    pub(super) fn shutdown_by(&mut self, shutdown: fn() -> bool) {
        self.shutdown = shutdown;
    }

    pub(super) fn resident(&self) -> bool {
        self.loaded.lock().unwrap().is_some()
    }
}

#[test]
fn qwen_image_worker_waits_for_close_and_latches_a_lost_owner() {
    let failed = AtomicBool::new(false);
    let worker = |lost| {
        let (jobs, rx) = mpsc::sync_channel::<Job>(0);
        Worker {
            id: "ink".into(),
            jobs,
            thread: thread::spawn(move || {
                assert!(rx.recv().is_err());
                if lost {
                    panic!("simulated lost owner")
                }
                Ok(())
            }),
            last: Instant::now(),
        }
    };
    worker(false).join(&failed).unwrap();
    assert!(!failed.load(Ordering::Acquire));
    assert!(worker(true).join(&failed).is_err());
    assert!(failed.load(Ordering::Acquire));
    let turns = TurnQueue::default();
    let held = turns.acquire(0, || None, TurnLimits::default);
    assert!(turns
        .acquire_unless(
            1,
            || ResidentState::unheld(None),
            TurnLimits::default,
            || true
        )
        .is_none());
    drop(held);
    drop(turns.acquire(1, || None, TurnLimits::default));
}

#[cfg(test)]
impl Worker {
    fn host(service: &Service, id: &str, probe: crate::engine::qwen_image::host::Probe) -> Self {
        let model = service.models[id].clone();
        let (jobs, rx) = mpsc::sync_channel(0);
        probe
            .events
            .lock()
            .unwrap()
            .push(crate::engine::qwen_image::host::Event::Open(id.into()));
        let thread = thread::spawn(move || {
            for job in rx {
                let Job::Batch(batch, complete) = job else {
                    panic!("expected grouped image request")
                };
                let _ = complete.send(probe.batch(&model, batch));
            }
            Ok(())
        });
        Self {
            id: id.into(),
            jobs,
            thread,
            last: Instant::now(),
        }
    }
}

#[cfg(test)]
impl Service {
    pub(super) fn scripted(
        cfg: ServerConfig,
        probe: crate::engine::qwen_image::host::Probe,
    ) -> Self {
        let mut service = Self::build(
            cfg,
            false,
            [Some(std::ffi::OsStr::new("1")); 2],
            crate::engine::qwen_image::host::model,
            |m, _, _| m.generation_hbm().map(drop),
        )
        .unwrap();
        service.host = Some(probe);
        service
    }

    pub(super) fn set_resident(&self, id: &str) {
        *self.loaded.lock().unwrap() = Some(id.into());
    }

    pub(super) fn waiting(&self, id: &str) -> usize {
        self.pending.waiting(id)
    }
}
