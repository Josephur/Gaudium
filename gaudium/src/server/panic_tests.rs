//! What a panic in Rattle, or a fault in a build without it, does to a server and its Direct worker, each in a process
//! of its own.
//!
//! The server is the real one from its accept loop to its exit code, and so are the worker's client, its process, its
//! protocol and its end. Only the card is made up: the worker opens a file that is named like one, which the guard
//! takes for one, and its close takes as long as the case says. Nothing here opens a card.
use super::*;
use crate::engine::direct_batch_worker::{self as batch, BatchLaneAdmit, BatchLaneServer, BatchLaneStepResult, Environment, Features, LaneServer, Stepped, WorkerProfile};
use crate::engine::direct_batch_pick::HostRows;
use crate::engine::direct_close::{Left, Teardown};
use crate::engine::mem_report::MemReport;
use crate::engine::EngineConfig;
use crate::panic_guard::{self, EXIT_CODE, EXIT_NOT_IN_ORDER};
#[cfg(feature = "rattle-trial")]
use gaudium_base::both::{self, Part};
use crate::engine::multi_card::describe::{LaneStepSlice, TileArgs};
use crate::engine::multi_card::pci::parse_pci_list;
use crate::engine::multi_card::transport::{CardSpan, SingleCardTransport, TransportKind};
use crate::engine::multi_card::worker::{read_open_spec, serve_card_worker, CardCluster, CardStageBackend, WorkerHandle, WorkerOpenSpec, CACHE_FMT_DEFAULT};
use std::os::fd::AsFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::process::{Child, Command, Stdio};

const SERVER: &str = "--panic-test-server";
const WORKER: &str = "--panic-test-worker";
/// One of the workers of several cards: it finds its server by a socket in the folder.
const CARD_WORKER: &str = "--panic-test-card-worker";
/// The case: where it panics, `--stop-limit` in seconds, what the close of the card takes in milliseconds, a folder.
const CASE: &str = "GAUDIUM_TEST_PANIC_SERVER";

const PROFILE: WorkerProfile = WorkerProfile {
    version: u64::from_le_bytes(*b"PANICTS1"),
    worker_arg: WORKER,
    long_name: "Panic test",
    short_name: "PT",
    environment: Environment::Inherited,
    dense_conversion: false,
    predicted_position: false,
};

struct Case {
    how: String,
    limit: u64,
    drain: Duration,
    dir: PathBuf,
}

impl Case {
    fn of_process() -> Self {
        let case = std::env::var(CASE).unwrap();
        let [how, limit, drain, dir] = case.splitn(4, ' ').collect::<Vec<_>>()[..] else { panic!("{case}") };
        Self { how: how.into(), limit: limit.parse().unwrap(), drain: Duration::from_millis(drain.parse().unwrap()), dir: dir.into() }
    }
}

/// The processes of these tests begin here, ahead of the test program's own `main`.
pub(crate) fn peer(arg: &str) {
    let code = match arg {
        SERVER => server(),
        WORKER => {
            panic_guard::install().unwrap();
            crate::engine::run_direct_worker(|| batch::serve_worker_in(PROFILE, batch::open_serve_close::<MadeUp>))
        }
        CARD_WORKER => {
            panic_guard::install().unwrap();
            crate::signals::install();
            card_worker().map_or(2, |()| 0)
        }
        // the program's own workers, as `main` starts them
        _ if std::env::var_os(CASE).is_some() => {
            panic_guard::install().unwrap();
            #[cfg(feature = "rattle-trial")]
            both::panic_in(Part::Json);
            // (without Rattle the fault comes on a thread beside the worker's own; keep the main
            // thread from racing into `serve_direct_worker` -> `exit(2)` -> `leave(2)` ahead of `watch`)
            #[cfg(not(feature = "rattle-trial"))]
            {
                panic_guard::this_is_a_worker();
                thread::spawn(|| gaudium_base::trial_panic(0));
                thread::sleep(Duration::from_secs(10));
            }
            match crate::engine::serve_direct_worker(arg) {
                Some(code) => code,
                None => return,
            }
        }
        _ => return,
    };
    std::process::exit(code)
}

/// The worker's lanes on the made-up card.
struct MadeUp {
    card: std::fs::File,
    case: Case,
    out: Vec<i32>,
}

impl LaneServer for MadeUp {
    fn hbm_bytes(&self) -> [u64; 5] {
        report().totals()
    }
    fn clear_all(&mut self) {
        self.out.clear();
    }
    fn idle(&mut self, _: &mut dyn FnMut() -> bool) -> Result<(), String> {
        if self.case.how == "http-stuck-idle" {
            gaudium_base::trial_panic(0);
        }
        Ok(())
    }
    fn step_lanes(&mut self, _: Vec<BatchLaneAdmit>, cancels: &[usize], _: HostRows<'_>) -> Stepped {
        thread::sleep(Duration::from_millis(20));
        if (self.case.how == "owner" && self.out.len() == 3)
            || (self.case.how == "http-stuck-active" && self.out.len() == 2)
        {
            gaudium_base::trial_panic(0);
        }
        if self.case.how == "worker-active" && self.out.len() == 3 {
            thread::spawn(|| gaudium_base::trial_panic(5));
        }
        if !cancels.is_empty() {
            let end = GenReport { stopped_by_cancel: true, generated_tokens: self.out.clone(), method: "made up".into(), ..Default::default() };
            return Ok(BatchLaneStepResult { dones: vec![(0, end)], ..Default::default() });
        }
        self.out.push(1);
        Ok(BatchLaneStepResult { tokens: vec![(0, 1)], ..Default::default() })
    }
}

impl BatchLaneServer for MadeUp {
    fn open_with_parent(_: &EngineConfig, _: &Path, _: u32, _: Option<u32>) -> Result<Self, String> {
        let case = Case::of_process();
        gaudium_base::before_a_card()?;
        let card = std::fs::File::open(case.dir.join("accel/accel0")).unwrap();
        if matches!(case.how.as_str(), "owner" | "http-stuck-active" | "http-stuck-idle") {
            panic_guard::set_limit(Duration::from_secs(1));
        }
        if matches!(case.how.as_str(), "worker" | "worker-child") {
            let how = case.how.clone();
            let freed = case.dir.join("freed");
            thread::spawn(move || {
                if how == "worker-child" {
                    let _ = Command::new("sh").args(["-c", "until [ -e \"$0\" ]; do sleep 0.02; done"]).arg(freed).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
                }
                thread::sleep(Duration::from_millis(300));
                gaudium_base::trial_panic(5);
            });
        }
        Ok(Self { card, case, out: Vec::new() })
    }
    fn close(self, left: Left) -> Result<(), String> {
        assert_eq!(left, Left::Whole);
        if self.case.how == "worker-active" {
            std::fs::write(self.case.dir.join("closing"), "").unwrap();
            let begun = Instant::now();
            while !self.case.dir.join("release-drain").exists() && begun.elapsed() < Duration::from_secs(30) {
                thread::sleep(Duration::from_millis(10));
            }
        } else {
            thread::sleep(self.case.drain);
        }
        std::fs::write(self.case.dir.join("drained"), "").unwrap();
        drop(self.card);
        Ok(())
    }
}

impl CardStageBackend for MadeUp {
    fn hbm_used_bytes(&self) -> u64 {
        5
    }
    fn rx_span(&self, _: u32) -> Result<CardSpan, String> {
        Err("no stream".into())
    }
    fn tx_span(&self, _: u32) -> Result<CardSpan, String> {
        Err("no stream".into())
    }
    fn exec_step(&mut self, _: &[i32], _: &[LaneStepSlice], _: bool) -> Result<Vec<i32>, String> {
        if self.case.how == "cluster-stuck" {
            gaudium_base::trial_panic(0);
        }
        Err("no step".into())
    }
    fn exec_tile(&mut self, _: &[i32], _: TileArgs) -> Result<Option<i32>, String> {
        Err("no tile".into())
    }
    fn reset_lane(&mut self, _: usize) -> Result<(), String> {
        Ok(())
    }
    fn rollback_lane(&mut self, _: usize, _: u64) -> Result<(), String> {
        Ok(())
    }
    fn drain_and_close(&mut self) -> Result<(), String> {
        thread::sleep(self.case.drain);
        std::fs::write(self.case.dir.join("drained"), "").map_err(|e| e.to_string())
    }
}

/// The loop of a worker of several cards, on the made-up card.
fn card_worker() -> Result<(), String> {
    gaudium_base::before_a_card()?;
    let case = Case::of_process();
    if case.how == "cluster-stuck" {
        panic_guard::set_limit(Duration::from_secs(1));
    }
    let mut sock = UnixStream::connect(case.dir.join("sock")).unwrap();
    // Match the real `live_worker.rs` entry point so the panic guard sets `gaudium-panic` and
    // shuts down reads on fault signals.
    panic_guard::this_is_a_worker_on(sock.as_fd());
    let open = read_open_spec(&mut sock).unwrap();
    let card = std::fs::File::open(case.dir.join("accel/accel0")).unwrap();
    serve_card_worker(&mut sock, &open, "test", MadeUp { card, case, out: Vec::new() }, SingleCardTransport::new())
}

/// Starts such a worker as `spawn_live_cluster` does: it is this server's before it has connected.
fn cluster(case: &Case) -> CardCluster {
    let listener = UnixListener::bind(case.dir.join("sock")).unwrap();
    let child = Command::new(std::env::current_exe().unwrap()).arg(CARD_WORKER).stdin(Stdio::null()).stdout(Stdio::null()).spawn().unwrap();
    let mut child = crate::engine::direct_left::started(child, listener.as_fd());
    let (sock, _) = listener.accept().unwrap();
    crate::engine::direct_left::connected(&mut child, sock.as_fd());
    let spec = WorkerOpenSpec {
        rank: 0,
        world_size: 1,
        pci: parse_pci_list("01:00.0").unwrap().remove(0),
        accel_index: 0,
        module_id: None,
        block_start: 0,
        block_end: 1,
        has_embedding: true,
        has_vision: false,
        has_final_head: true,
        has_drafter: false,
        max_ctx: 4096,
        lanes: 1,
        max_step_rows: 1,
        tile_rows: 16,
        border_token_bytes: 4096,
        planned_hbm_bytes: 5,
        transport_kind: TransportKind::SingleCard,
        allow_network_firmware: false,
        ring_slots: 2,
        max_slot_bytes: 1 << 20,
        kv_format_tag: CACHE_FMT_DEFAULT,
        indexer_format_tag: CACHE_FMT_DEFAULT,
        vision_max_patches: 0,
        model_dir: case.dir.clone(),
        kernels_dir: "k".into(),
    };
    CardCluster::start_with(vec![(spec, sock, WorkerHandle::Process(child))], Vec::new(), Teardown::default(), Duration::from_secs(20)).unwrap()
}

fn report() -> MemReport {
    let mut r = MemReport::new();
    r.add(crate::decisions::HbmCat::CatOther, "test", "made up", 5);
    r
}

fn engine(profile: WorkerProfile, model: &Path, teardown: &Teardown) -> Result<Box<dyn GenEngine>, String> {
    let mut cfg = EngineConfig::new(model.to_path_buf(), "k".into());
    cfg.teardown_err = Some(teardown.clone());
    let mut spec = crate::engine::gemma4::tests::e2b();
    spec.vocab = 4;
    let h6 = model.join("h6");
    batch::start_featured(profile, &cfg, &h6, Features::default(), None, |_, _| Ok((spec, report(), 5)))
}

/// Panics on a thread of its own while it has what `with` gives.
fn parks<T>(with: impl FnOnce() -> T + Send + 'static) {
    thread::spawn(move || {
        let _held = with();
        gaudium_base::trial_panic(0);
    });
}

fn server() -> i32 {
    let case = Case::of_process();
    let how = case.how.as_str();
    crate::engine::direct_left::set_stop_limit(Duration::from_secs(case.limit));
    // (as for `--stop-limit`)
    assert_eq!(panic_guard::limit(), Duration::from_secs(case.limit) + crate::engine::direct_left::BEHIND_STOP);
    crate::signals::install();
    panic_guard::install().unwrap();
    crate::engine::direct_left::ONE_SERVER.store(true, Ordering::Relaxed);
    if how == "old-limit" {
        // the guard's limit as it was: shorter than the drain
        panic_guard::set_limit(Duration::from_secs(1));
    }
    if std::fs::exists(case.dir.join("count")).unwrap() {
        crate::engine::direct_restarts::keep_in(&case.dir.join("count"), 1);
    }
    let mut h = harness();
    Arc::get_mut(&mut h.state).unwrap().comparison = Some(direct::Comparison::Aliases(Default::default()));
    let teardown = Teardown::default();
    if how == "load" {
        // the real worker of Gemma 4 panics while it reads the model's description, ahead of its grant
        let start = Instant::now();
        let real = WorkerProfile { environment: Environment::Inherited, ..crate::engine::gemma4::direct::worker::PROFILE };
        let e = engine(real, &case.dir, &teardown).err().unwrap();
        eprintln!("LOAD {} s: {e}; {:?}", start.elapsed().as_secs(), teardown.lock().unwrap());
        return 0;
    }
    if how == "cluster-stuck" {
        let mut c = cluster(&case);
        let worker_pid = match &c.members[0].handle {
            WorkerHandle::Process(w) => w.id(),
            WorkerHandle::Thread(_) => unreachable!(),
        };
        eprintln!("CLUSTER_WORKER {worker_pid}");
        let slices = [LaneStepSlice { lane: 0, row_offset: 0, row_count: 1, start_pos: 0 }];
        let first = c.run_step(1, &[1], &slices, false);
        eprintln!("STEP1 {first:?}");
        let healthy = c.is_healthy();
        let second = c.run_step(2, &[1], &slices, false);
        eprintln!("STEP2 healthy={healthy} {second:?}");
        return 0;
    }
    // (its owner never closes it: a server that is parked in a lock does not get there either)
    let _cluster = (how == "cluster").then(|| std::mem::ManuallyDrop::new(cluster(&case)));
    if !matches!(how, "cluster" | "worker-reaped") {
        let made_up = engine(PROFILE, &case.dir, &teardown).unwrap();
        h.state.slot.lock().unwrap().engine = Some(made_up);
    }
    let state = Arc::clone(&h.state);
    match how {
        // as a request does while it reads its body
        "request" | "old-limit" => parks(move || std::mem::forget(state.fault_exit.answering())),
        // another request has the card at that time (`owner`: its worker panics on the thread that drives the card)
        "busy" | "owner" => {
            let (runs, is) = std::sync::mpsc::channel();
            let other = Arc::clone(&state);
            thread::spawn(move || {
                let _op = other.card_op.lock().unwrap();
                let mut engine = other.slot.lock().unwrap().engine.take().unwrap();
                let ends = crate::signals::term_flag();
                let mut n = 0;
                let r = engine.generate_cancellable(&[1, 2], &crate::engine::GenParams { max_new: 1000, ..Default::default() }, Some(ends), &mut |_| {
                    n += 1;
                    if n == 3 {
                        runs.send(()).unwrap();
                    }
                });
                eprintln!("CUT {:?}", r.map(|r| (r.stopped_by_cancel, r.generated_tokens.len() >= 3)));
                other.slot.lock().unwrap().engine = Some(engine);
            });
            is.recv().unwrap();
            if how == "busy" {
                parks(|| ());
            }
        }
        // the parked thread has a lock that the way out needs, so nobody asks the worker to close
        "lock" | "helper" | "cluster" => {
            if how == "helper" {
                // as the waiter of the card's queue: it ends with the server, and the server must not wait for it
                let waiter = Command::new("sleep").arg("600").stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
                panic_guard::started_a_helper(waiter.id());
                eprintln!("HELPER {}", waiter.id());
            }
            let (has, is) = std::sync::mpsc::channel();
            parks(move || {
                let op = state.card_op.lock().unwrap();
                std::mem::forget(op);
                has.send(()).unwrap();
            });
            is.recv().unwrap();
        }
        "main" => {
            gaudium_base::trial_panic(0);
        }
        // the worker panics with the card open; the server is asked to stop later, by the test
        "worker" | "worker-child" | "http-stuck-active" | "http-stuck-idle" => eprintln!("OPEN"),
        // active request enters dispose_poisoned_engine while the failed worker is still draining
        "worker-active" => {
            let other = Arc::clone(&state);
            thread::spawn(move || {
                let _op = other.card_op.lock().unwrap();
                let mut engine = other.slot.lock().unwrap().engine.take().unwrap();
                let ends = crate::signals::term_flag();
                let r = engine.generate_cancellable(&[1, 2], &crate::engine::GenParams { max_new: 1000, ..Default::default() }, Some(ends), &mut |_| {});
                let why = match r {
                    Err(e) => e,
                    Ok(_) => "worker stopped mid-request".into(),
                };
                assert!(engine.is_poisoned(), "expected poisoned engine after worker panic: {why}");
                let _ = other.dispose_poisoned_engine(engine, why, false);
                eprintln!("DISPOSED");
            });
        }
        // failed worker has already been reaped and dropped from Launched, before teardown_failed is recorded
        "worker-reaped" => {
            let listener = UnixListener::bind(case.dir.join("reaped.sock")).unwrap();
            let child = Command::new("sh").args(["-c", &format!("exit {EXIT_CODE}")]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
            let mut launched = crate::engine::direct_left::started(child, listener.as_fd());
            let err = crate::engine::direct_left::wait_for_test(&mut launched).unwrap_err();
            assert!(err.contains(&format!("unix_wait_status({})", EXIT_CODE << 8)), "{err}");
            drop(launched);
            assert!(crate::engine::direct_left::one_failed(), "one_failed dropped to false after Launched::drop");
            state.slot.lock().unwrap().lifecycle = Lifecycle::Failed("poisoned before teardown_failed".into());
        }
        _ => panic!("{how}"),
    }
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    write_port(&mut std::io::stderr(), listener.local_addr().unwrap().port());
    super::super::accept_requests(&h.state, &listener);
    let served = super::super::shut_down(&h.state, &listener, None);
    eprintln!("CLOSED {served:?} {:?}", teardown.lock().unwrap());
    super::super::fault_exit::end_code(served.is_err())
}

/// Says the server's port in one write. Its worker writes to the same file, and `eprintln!` writes a line in pieces: a
/// message about a fault, which starts with a line break, could come between `PORT ` and the number.
fn write_port(out: &mut impl Write, port: u16) {
    out.write_all(format!("PORT {port}\n").as_bytes()).unwrap();
}

/// The port that a server's output names, or `None` while the line with it is not complete.
fn port_in(err: &str) -> Option<u16> {
    let (line, _) = err.split_once("PORT ")?.1.split_once('\n')?;
    Some(line.parse().unwrap_or_else(|e| panic!("no port in {line:?}: {e}\n{err}")))
}

struct Run {
    child: Child,
    dir: PathBuf,
    start: Instant,
}

impl Run {
    fn new(how: &str, limit: u64, drain_ms: u64, count: Option<&Path>) -> Self {
        static N: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!("gaudium-panic-server-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(dir.join("accel")).unwrap();
        for file in ["accel/accel0", "h6"] {
            std::fs::write(dir.join(file), "").unwrap();
        }
        std::fs::write(dir.join("config.json"), r#"{"model_type":"gemma4"}"#).unwrap();
        if let Some(c) = count {
            std::os::unix::fs::symlink(c, dir.join("count")).unwrap();
        }
        let child = Command::new(std::env::current_exe().unwrap())
            .arg(SERVER)
            // (no grant, no queue and no profile of this machine)
            .env_clear()
            .env("GAUDIUM_RATTLE", "rattle")
            .env(CASE, format!("{how} {limit} {drain_ms} {}", dir.display()))
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(std::fs::File::create(dir.join("err")).unwrap())
            .spawn()
            .unwrap();
        Self { child, dir, start: Instant::now() }
    }

    fn err(&self) -> String {
        std::fs::read_to_string(self.dir.join("err")).unwrap()
    }

    fn until(&mut self, what: impl Fn(&Self) -> bool) {
        while !what(self) {
            assert!(self.child.try_wait().unwrap().is_none() && self.start.elapsed() < Duration::from_secs(40), "{}", self.err());
            thread::sleep(Duration::from_millis(10));
        }
    }

    /// The port of the server, as soon as it has written the whole line.
    fn port(&mut self) -> u16 {
        self.until(|r| port_in(&r.err()).is_some());
        port_in(&self.err()).unwrap()
    }

    /// What `GET path` answers.
    fn get(&mut self, path: &str) -> String {
        let port = self.port();
        let mut c = TcpStream::connect(("127.0.0.1", port)).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        write!(c, "GET {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n").unwrap();
        let mut all = String::new();
        c.read_to_string(&mut all).unwrap();
        all
    }

    /// What `POST path` with JSON `body` answers.
    fn post_json(&mut self, path: &str, body: &str) -> String {
        let port = self.port();
        let mut c = TcpStream::connect(("127.0.0.1", port)).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(15))).unwrap();
        write!(
            c,
            "POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut all = String::new();
        c.read_to_string(&mut all).unwrap();
        all
    }
    /// Its code, what it wrote, whether its worker closed the card, and how long it took.
    fn end(mut self) -> (Option<i32>, String, bool, Duration) {
        while self.child.try_wait().unwrap().is_none() {
            if self.start.elapsed() > Duration::from_secs(60) {
                // (no card is there: the test ends its own process)
                self.child.kill().unwrap();
            }
            thread::sleep(Duration::from_millis(10));
        }
        let took = self.start.elapsed();
        let all = (self.child.wait().unwrap().code(), self.err(), self.dir.join("drained").exists(), took);
        std::fs::remove_dir_all(&self.dir).unwrap();
        all
    }
}

fn counting(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gaudium-panic-count-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    dir
}

/// A read of the output can end anywhere in the line with the port: it counts only once its line break is there.
#[test]
fn the_port_is_read_only_from_a_complete_line() {
    let (before, line) = ("OPEN\n", "PORT 43211\n");
    let all = format!("{before}{line}CLOSED Ok(()) None\n");
    for read in 0..=all.len() {
        let whole = read >= before.len() + line.len();
        assert_eq!(port_in(&all[..read]), whole.then_some(43211), "{:?}", &all[..read]);
    }
}

/// Nothing that the worker writes can come between the parts of the line with the port: it has only one.
#[test]
fn the_port_is_said_in_one_write() {
    struct Writes(Vec<Vec<u8>>);
    impl Write for Writes {
        fn write(&mut self, part: &[u8]) -> std::io::Result<usize> {
            self.0.push(part.to_vec());
            Ok(part.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut out = Writes(Vec::new());
    write_port(&mut out, 43211);
    assert_eq!(out.0, [b"PORT 43211\n"]);
}

/// The server waits for the whole drain, up to `--stop-limit`, and the guard for the server.
#[test]
fn a_slow_drain_behind_a_panic_is_in_order() {
    let count = counting("drain");
    thread::scope(|s| {
        for (how, words) in [("request", ""), ("busy", "CUT Ok((true, true))")] {
            let dir = count.join(how);
            std::fs::create_dir(&dir).unwrap();
            s.spawn(move || {
                let (code, err, drained, took) = Run::new(how, 20, 4000, Some(&dir)).end();
                assert!(code == Some(EXIT_CODE) && drained && took >= Duration::from_secs(4), "{how}: {code:?} {took:?} {err}");
                assert!(err.contains("CLOSED Ok(()) None") && err.contains("went well") && err.contains(words), "{how}: {err}");
            });
        }
        // the limit the guard had before cannot tell a slow drain from one that hangs
        s.spawn(|| {
            let (code, err, drained, _) = Run::new("old-limit", 20, 4000, None).end();
            assert!(code == Some(EXIT_NOT_IN_ORDER) && drained && err.contains("did not end in time"), "{code:?} {err}");
        });
    });
    std::fs::remove_dir_all(count).unwrap();
}

/// Whatever keeps the server from closing its worker in time, the worker drains to its end, is never killed, and the
/// server is there until then. Neither waits for the other for good.
#[test]
fn a_worker_always_drains_and_the_server_ends_behind_it() {
    thread::scope(|s| {
        for (how, limit, drain, words) in [
            ("request", 5, 13_000, "at the end of the longest stop"),
            ("lock", 5, 1500, "the stop took longer than 5 s"),
            ("helper", 5, 1500, "HELPER"),
            // the worker of several cards, whose connection came after its start
            ("cluster", 5, 1500, "the stop took longer than 5 s"),
            ("main", 60, 1500, "the parked thread is the program's first"),
        ] {
            s.spawn(move || {
                let (code, err, drained, took) = Run::new(how, limit, drain, None).end();
                assert!(code == Some(EXIT_NOT_IN_ORDER) && drained && err.contains(words), "{how}: {code:?} drained {drained} {took:?} {err}");
                assert!(took < Duration::from_secs(30), "{how}: {took:?} {err}");
                if let Some(helper) = err.split_once("HELPER ").map(|(_, l)| l.lines().next().unwrap()) {
                    assert!(!Path::new(&format!("/proc/{helper}")).exists(), "the helper is still there");
                }
            });
        }
    });
}

/// A worker that panics never takes its server with it, and drains the card that it has. One with a child of its own
/// stays until that child has ended, and the server waits for it.
#[test]
fn a_panic_in_a_worker_ends_that_worker_in_order() {
    thread::scope(|s| {
        for (how, code) in [("worker", EXIT_CODE), ("worker-child", EXIT_NOT_IN_ORDER)] {
            s.spawn(move || {
                let mut run = Run::new(how, 20, 1500, None);
                // the worker waits in a read for the next request: it closes the card, and the server is not well meanwhile
                run.until(|r| r.err().contains("gaudium: a panic"));
                let shown = |run: &mut Run| {
                    let health = run.get("/health");
                    assert!(health.contains(" 503 ") && health.contains(r#""reason":"worker_failed""#), "{how}: {health}");
                    let engine = run.get("/gaudium/engine");
                    assert!(engine.contains(r#""state":"failed""#) && !engine.contains(r#""state":"ready""#), "{how}: {engine}");
                };
                shown(&mut run);
                assert!(!run.dir.join("drained").exists(), "{how}: too late to see it");
                run.until(|r| r.dir.join("drained").exists());
                // nor behind it, whether the worker has ended or not
                for _ in 0..20 {
                    shown(&mut run);
                    thread::sleep(Duration::from_millis(20));
                }
                if how == "worker-child" {
                    run.until(|r| r.err().contains("a child process is still there"));
                }
                assert!(run.child.try_wait().unwrap().is_none(), "the server ended with its worker: {}", run.err());
                assert!(crate::signals::stop_child(&mut run.child));
                if how == "worker-child" {
                    thread::sleep(Duration::from_secs(1));
                    assert!(run.child.try_wait().unwrap().is_none(), "the server did not wait: {}", run.err());
                    std::fs::write(run.dir.join("freed"), "").unwrap();
                }
                let (ended, err, ..) = run.end();
                // (the server has no panic: its own code says that a worker did not close as it should)
                assert_eq!(ended, Some(1), "{how}: {err}");
                assert!(err.contains(&format!("exit=Ok(Some(ExitStatus(unix_wait_status({}))))", code << 8)), "{how}: {err}");
            });
        }
        // the program's own worker, ahead of its grant: the load fails at once and says so
        s.spawn(|| {
            let (code, err, _, took) = Run::new("load", 20, 0, None).end();
            assert!(code == Some(0) && err.contains("a worker that has taken no card ends at once"), "{code:?} {err}");
            assert!(err.contains("LOAD ") && took < Duration::from_secs(15), "{took:?} {err}");
            assert!(err.contains(&format!("unix_wait_status({})", EXIT_NOT_IN_ORDER << 8)), "{err}");
        });
    });
}

/// A worker whose own card thread is parked cannot close the card. It stays, says which card it has and that nothing else
/// may open it, and the server does not call it well.
#[test]
fn a_worker_that_cannot_close_its_card_says_so() {
    let mut run = Run::new("owner", 5, 0, None);
    run.until(|r| r.err().contains("in docs/server.md"));
    let err = run.err();
    let pid = err.split_once("gaudium: process ").unwrap().1.split(' ').next().unwrap().to_string();
    for words in ["NOT IN ORDER", "Do not kill it", " may still hold card /dev/accel/accel0. Let nothing else open it"] {
        assert!(err.contains(words), "{words}: {err}");
    }
    let health = run.get("/health");
    assert!(health.contains(" 503 ") && health.contains("worker_failed"), "{health}");
    // the server ends at its limit, without the worker
    assert!(crate::signals::stop_child(&mut run.child));
    let (code, err, drained, _) = run.end();
    let there = Path::new("/proc").join(&pid).exists();
    // (no card is there: the test ends its own process)
    let _ = Command::new("kill").args(["-KILL", &pid]).status();
    assert!(code == Some(0) && !drained && there && err.contains(&format!("worker {pid} (state ")), "{code:?} {there}: {err}");
}

/// `#1131` Part 2: an HTTP request waiting on a Direct worker whose owner thread hangs behind a
/// fault signal (either mid-generation or while idle before the request arrives) ends promptly
/// with a clear error, leaves the stuck worker alive holding its card, and later requests to that
/// model also fail immediately with a clear error.
#[test]
fn requests_to_a_worker_stuck_behind_a_fault_signal_end_with_clear_error() {
    let req_body = r#"{"model":"tags","messages":[{"role":"user","content":"hi"}],"max_tokens":16,"stream":false}"#;
    for how in ["http-stuck-active", "http-stuck-idle"] {
        let mut run = Run::new(how, 5, 0, None);
        if how == "http-stuck-idle" {
            run.until(|r| r.err().contains("in docs/server.md"));
        }
        let first = run.post_json("/v1/chat/completions", req_body);
        assert!(
            (first.contains(" 500 ") || first.contains(" 503 "))
                && (first.contains("stopped behind a fault signal")
                    || first.contains("card is closed after a fault")),
            "{how}: first reply={first}\nstderr={}",
            run.err()
        );
        run.until(|r| r.err().contains("in docs/server.md"));
        let err = run.err();
        let pid = err
            .split_once("gaudium: process ")
            .unwrap()
            .1
            .split(' ')
            .next()
            .unwrap()
            .to_string();
        // Worker stays alive (never killed while holding its card).
        assert!(Path::new("/proc").join(&pid).exists(), "{how}: stuck worker {pid} vanished");
        // Later requests to the same model also end immediately with a clear error.
        let second = run.post_json("/v1/chat/completions", req_body);
        assert!(
            (second.contains(" 500 ") || second.contains(" 503 "))
                && second.contains("card is closed after a fault"),
            "{how}: second reply={second}\nstderr={}",
            run.err()
        );
        let health = run.get("/health");
        assert!(health.contains(" 503 "), "{how}: health={health}");
        assert!(crate::signals::stop_child(&mut run.child));
        let (code, err, drained, _) = run.end();
        let there = Path::new("/proc").join(&pid).exists();
        let _ = Command::new("kill").args(["-KILL", &pid]).status();
        assert!(
            code == Some(0) && !drained && there,
            "{how}: code={code:?} drained={drained} there={there}\n{err}"
        );
    }
}

/// `#1131` Part 2: a multi-card `CardCluster` step waiting on a card worker whose owner thread
/// hangs behind a fault signal ends promptly with a clear error and poisons the cluster for later
/// steps without killing the stuck worker.
#[test]
fn cluster_step_waiting_on_a_stuck_card_worker_ends_with_clear_error() {
    let (code, err, drained, took) = Run::new("cluster-stuck", 5, 0, None).end();
    let pid = err
        .split_once("CLUSTER_WORKER ")
        .and_then(|(_, rest)| rest.lines().next())
        .unwrap_or("")
        .to_string();
    let there = !pid.is_empty() && Path::new("/proc").join(&pid).exists();
    if there {
        let _ = Command::new("kill").args(["-KILL", &pid]).status();
    }
    assert!(
        code == Some(0)
            && !drained
            && there
            && took < Duration::from_secs(15)
            && err.contains("STEP1 Err(")
            && err.contains("stopped behind a fault signal")
            && err.contains("STEP2 healthy=false Err("),
        "code={code:?} drained={drained} there={there} took={took:?}\n{err}"
    );
}

/// `/health` stays 503 during both teardown windows (#1161):
/// 1. while `dispose_poisoned_engine` has switched `lifecycle` to `Failed` and `drop(eng)` is still waiting for the
///    panicked worker to drain the card, and
/// 2. after `direct_left::wait` reaps the failed worker and `Launched::drop` unlists it, before `record_teardown_failure`
///    sets `slot.teardown_failed`.
#[test]
fn health_stays_503_through_worker_drain_and_reap_handoff() {
    thread::scope(|s| {
        // Window 1: active request enters dispose_poisoned_engine while worker drain is held open.
        s.spawn(|| {
            let mut run = Run::new("worker-active", 20, 0, None);
            run.until(|r| r.dir.join("closing").exists());
            // Wait until dispose_poisoned_engine has flipped lifecycle to Failed and entered drop(eng).
            let begun = Instant::now();
            loop {
                let engine = run.get("/gaudium/engine");
                if engine.contains("engine poisoned:") {
                    assert!(engine.contains(r#""state":"failed""#) && !engine.contains(r#""state":"ready""#), "{engine}");
                    break;
                }
                assert!(begun.elapsed() < Duration::from_secs(15), "never entered dispose_poisoned_engine: {engine}\n{}", run.err());
                thread::sleep(Duration::from_millis(10));
            }
            // Worker is still draining and teardown_failed is still None: /health must stay 503 worker_failed, never 200 ok.
            for _ in 0..10 {
                let health = run.get("/health");
                assert!(health.contains(" 503 ") && health.contains(r#""reason":"worker_failed""#), "during drain: {health}");
                thread::sleep(Duration::from_millis(10));
            }
            std::fs::write(run.dir.join("release-drain"), "").unwrap();
            run.until(|r| r.err().contains("DISPOSED"));
            let health = run.get("/health");
            assert!(health.contains(" 503 ") && health.contains(r#""reason":"card_closed""#), "after dispose: {health}");
            let engine = run.get("/gaudium/engine");
            assert!(engine.contains(r#""state":"failed""#) && engine.contains("the card is closed after a fault"), "{engine}");
            assert!(crate::signals::stop_child(&mut run.child));
            let (ended, err, drained, _) = run.end();
            // (the server has no panic: its own code says that a worker did not close as it should)
            assert!(ended == Some(1) && drained, "{ended:?} drained={drained}: {err}");
        });
        // Window 2: worker already reaped and Launched dropped, before teardown_failed is recorded.
        s.spawn(|| {
            let mut run = Run::new("worker-reaped", 20, 0, None);
            let health = run.get("/health");
            assert!(health.contains(" 503 ") && health.contains(r#""reason":"worker_failed""#), "after reap+drop: {health}");
            assert!(crate::signals::stop_child(&mut run.child));
            let (ended, err, _, _) = run.end();
            assert_eq!(ended, Some(0), "{err}");
        });
    });
}

/// Only a start that is counted on disk may follow a panic by itself, and not a third one within the window.
#[test]
fn a_server_is_started_again_behind_a_panic_only_while_that_is_counted() {
    let count = counting("restarts");
    for (kept, code, words) in [
        (false, EXIT_NOT_IN_ORDER, "nothing counts how often"),
        (true, EXIT_CODE, "restart 1 of at most 2"),
        (true, EXIT_CODE, "restart 2 of at most 2"),
        (true, EXIT_NOT_IN_ORDER, "2 times within 30 minutes"),
    ] {
        let (ended, err, drained, _) = Run::new("request", 20, 0, kept.then_some(&count)).end();
        assert!(ended == Some(code) && drained && err.contains(words), "{ended:?} {err}");
        assert_eq!(err.contains("NOT TO BE STARTED AGAIN"), code != EXIT_CODE, "{err}");
    }
    std::fs::remove_dir_all(count).unwrap();
}

/// The guard's limit is behind every end that the server gives itself, whatever `--stop-limit` says.
#[test]
fn the_guard_waits_longer_than_the_server() {
    use crate::engine::direct_left::{BEHIND_STOP, STOP};
    assert_eq!(panic_guard::LIMIT, STOP + BEHIND_STOP);
    assert!(BEHIND_STOP >= super::super::fault_exit::TAIL + Duration::from_secs(10));
}

/// A service manager starts no server again that did not end in order.
#[test]
fn the_packaged_service_stays_down_behind_a_way_out_that_failed() {
    let unit = include_str!("../../../packaging/linux/gaudium.service");
    let set = |key: &str| unit.lines().filter_map(|l| l.strip_prefix(key)?.strip_prefix('=')).collect::<Vec<_>>();
    assert_eq!(set("Restart"), ["on-failure"]);
    assert_eq!(set("RestartPreventExitStatus"), [EXIT_NOT_IN_ORDER.to_string()]);
}
