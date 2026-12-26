//! Live telemetry reporter for the Gaudi card status dashboard (`schema: 1` live-stats protocol).
//!
//! Writes an atomic JSON status file (`<dir>/<tag>.<pid>.json`) refreshed on every phase
//! transition, at most once per second during decode, and on a 1-second background heartbeat so
//! long recipe compiles or weight uploads stay live.
//!
//! A reporter created with the heartbeat has one writer thread, and that thread does every file
//! write after the first: a status change only wakes it. A file write can block in the filesystem
//! for tens of milliseconds (replacing a file whose previous version is still being written out),
//! and the thread that reports a change is the one running the request. Who writes is the verified
//! `live_write_route`.
//!
//! Device engines also publish to the administrator-installed /etc/gaudium-live directory link.
//! The optional job copy is configured separately:
//! - `GAUDI_LIVE=0`: disables the job copy.
//! - `GAUDI_LIVE_DIR`: target directory for live JSON records.
//! - `GAUDIUM_LIVE_ROOT`: fallback root (uses `<root>/.cardlock/live` if `GAUDI_LIVE_DIR` is unset).
//! - `GAUDI_LIVE_TAG`: optional filename prefix (defaults to hostname or `"job"`).
//! - `GAUDI_CARD_OWNER`: optional owner label shown in the dashboard.
//! - `GAUDI_CARDLOCK_DIR`: the card lock's directory (default: the parent of a live directory
//!   named `live`).
//!
//! The card lock's holder record belongs to the lock tool (`gaudi-card`): its grant writes it and
//! its release removes it. A reporter never creates, removes or takes it and writes no lock log
//! line. A record is the process's own only when it was read cleanly and names the owner the
//! process was given (`GAUDI_CARD_OWNER`; the verified `live_holder_mine`). The reporter only
//! rewrites the record's `note` and `progress` lines, under the tool's meta lock, while the record
//! is its own and not STUCK (`live_holder_may_note`). [`card_lock_refusal`] keeps an engine off the
//! device while a record exists that is not its own or is STUCK (`live_lock_may_open`). Both use
//! one lock directory ([`card_lock_dir_in`]), found from the named live directory even when the
//! records are off. A card-queue member leaves the lock's files alone.
//!
//! Every operation is infallible and becomes a zero-cost no-op when reporting is disabled or the
//! target directory does not exist.
//!
//! # Calls an engine makes per request
//!
//! ```text
//! live.begin_request(prompt_tokens, method, notes);   // phase prefill, request clock starts
//! live.set_cached(reused_tokens);                     // optional: prompt rows not prefilled
//! live.prefill_tile(done, launches, key, || traffic); // per synchronised tile (or prefill_progress(done))
//! live.first_token(Some(ttft_ms), 1);                 // phase decode, TTFT
//! loop {
//!     live.launch_begin_with(key, || traffic);        // right before the launch call (or launch_begin())
//!     /* launch */
//!     live.launch_submitted();                        // right after the launch call returns
//!     /* tokens reach the host */
//!     live.step(emitted, drafted, accepted);          // once per consumed launch; greedy: (1, 0, 0)
//! }
//! live.end_request();                                 // phase idle; or end_request_with("cancelled" | "error")
//! ```
//!
//! `step` counts are per launch: `emitted` tokens appended to the output (accepted drafts plus the
//! bonus token), `drafted` draft tokens the launch verified, `accepted` drafts it kept. They give
//! `tok_per_launch`, `ms_per_launch` and `accept_rate` over the rolling ~5 s window. `set_method`
//! changes the method label mid-request. Every exit path of a request (end, cancel, error) must
//! reach `end_request` / `end_request_with`, or the record stays in its last phase.
//!
//! # Record fields beyond the base protocol (all optional for consumers)
//!
//! - `request_seq`: counts `begin_request` calls of this process, so two consecutive requests
//!   with the same prompt length and method are told apart.
//! - `prefill_pos`, `prefill_tok_s` (rolling ~5 s), `prefill_tok_s_run` (rows prefilled / time
//!   so far; rows prefilled / TTFT from the first token on), `prefill_eta_s`: present once an
//!   engine reports prefill progress. While such an engine prefills, `context_pos` is the prefill
//!   cursor instead of `prompt_tokens + gen_tokens`.
//! - `outcome`: how the last request ended, while the phase is `idle`.
//! - `progress_at`: wall-clock seconds of the process's last unit of real work: a status change
//!   an engine reported (phase, request, prefill tile, launch, HBM figures) or the end of an
//!   operation marked with [`busy`]. The 1-second heartbeat refreshes `ts` but never this field,
//!   so a card-lock watchdog can tell an engine that works from one that only still exists.
//! - `busy_since`, `busy`: when the oldest operation still running in this process started, and
//!   what it is ([`busy`]; the graph compile marks every recipe it compiles). Absent when nothing
//!   runs.
//! - `profile`: built by the reporter from the launch marks and the engine's byte model
//!   (`crate::live_profile`) unless the engine supplies its own with `set_profile`. During
//!   prefill it carries the running `prefill` entry only. A process that opened its card itself
//!   ([`LiveReporter::for_active_device`]) has what the card counted (`crate::card_meter`) in place
//!   of the byte model, and the time split of its engine's marks (`crate::live_profile::part`).
//!
//! # In-process readers
//!
//! A server in the same process reads the same measurements through a [`ProfileHandle`]: the
//! `profile` block, the request's per-launch log ([`RequestSummary`]) and, pushed on the engine's
//! thread, one [`LaunchEvent`] per `first_token` / `step` call ([`ProfileHandle::set_launch_sink`]).
//! [`enable_in_memory`] keeps this state for reporters created without a live directory (no file
//! is written then); without that call such a reporter stays a no-op.
//!
//! A decode loop that sets no launch marks (more than one launch in flight) can hand the reporter
//! a [`LaunchModel`]: the byte model of the launch that `step` reports, so the `profile` block
//! still carries the HBM flow and the step split, timed by the token arrivals alone.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::card_meter::{Meter, Report};
use crate::live_profile::{self, StepSample as LaunchSample, StepTimeline, Traffic};
use crate::verified::{live_write_route, LiveWrite};

/// Process-wide: reporters created without a live directory keep their state in memory.
static IN_MEMORY: AtomicBool = AtomicBool::new(false);

/// Process-wide: this process is a member of the card queue (`--card-queue`), so the queue's
/// holder record, its log and its release stamp are the queue tool's alone.
static QUEUE_MEMBER: AtomicBool = AtomicBool::new(false);

/// Makes every reporter created from here on leave the card lock's files alone (no holder
/// record, no lock log lines, no release stamp): the card queue writes them at its grant and
/// release.
pub fn set_queue_member() {
    QUEUE_MEMBER.store(true, Ordering::Relaxed);
}

/// Makes every reporter created from here on keep its request state in memory even when no live
/// directory is configured (or `GAUDI_LIVE=0`), so an in-process reader (`ProfileHandle`) gets
/// the profile block and the launch feed. No file is written for such a reporter.
pub fn enable_in_memory() {
    IN_MEMORY.store(true, Ordering::Relaxed);
}

/// Process-wide: wall-clock milliseconds of the last unit of real work ([`note_progress`]).
static PROGRESS_AT_MS: AtomicU64 = AtomicU64::new(0);

/// Process-wide: the operations running now ([`busy`]), by start order: id -> (start, what).
static BUSY: Mutex<BTreeMap<u64, (f64, String)>> = Mutex::new(BTreeMap::new());
static BUSY_SEQ: AtomicU64 = AtomicU64::new(0);
static BUSY_ON_CHANGE: Mutex<Option<Arc<dyn Fn() + Send + Sync>>> = Mutex::new(None);

/// The newest profile block of the card this process opened, until its parent took it. Empty: the
/// request it was about is over.
static FORWARD: Mutex<Option<String>> = Mutex::new(None);

/// The block a worker sends its parent, if there is a newer one than it sent last.
pub(crate) fn forward_profile() -> Option<String> {
    FORWARD.lock().unwrap().take()
}

fn wall_now_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

/// Records that the process did a unit of real work now (`progress_at` of every record). Every
/// status change a reporter is given counts; code with no reporter at hand calls this directly.
pub fn note_progress() {
    PROGRESS_AT_MS.fetch_max((wall_now_s() * 1000.0) as u64, Ordering::Relaxed);
}

/// `progress_at` in wall-clock seconds, once anything noted progress.
fn progress_at_s() -> Option<f64> {
    match PROGRESS_AT_MS.load(Ordering::Relaxed) {
        0 => None,
        ms => Some(ms as f64 / 1000.0),
    }
}

/// The oldest operation running now: (start in wall-clock seconds, what).
fn oldest_busy() -> Option<(f64, String)> {
    BUSY.lock()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .next()
        .cloned()
}

/// The oldest long operation running now in this process, as `(elapsed_secs, what)`.
pub fn current_busy() -> Option<(u64, String)> {
    let (since, what) = oldest_busy()?;
    let elapsed = (wall_now_s() - since).max(0.0).round() as u64;
    Some((elapsed, what))
}

/// Registers a callback invoked whenever a [`busy`] operation begins or ends (after releasing
/// the internal busy table lock). Pass `None` to clear.
pub fn set_busy_on_change(cb: Option<Arc<dyn Fn() + Send + Sync>>) {
    *BUSY_ON_CHANGE.lock().unwrap_or_else(|e| e.into_inner()) = cb;
}

fn notify_busy_changed() {
    let cb = BUSY_ON_CHANGE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    if let Some(cb) = cb {
        cb();
    }
}

/// Marks a long operation (a recipe compile) as running until the guard drops: the records show
/// `busy_since` and `busy` meanwhile, and its end counts as progress. A watchdog outside the
/// process uses it to tell one operation that runs far too long from an engine that is working.
#[must_use = "the operation counts as running only while the guard lives"]
pub fn busy(what: impl Into<String>) -> BusyGuard {
    let id = BUSY_SEQ.fetch_add(1, Ordering::Relaxed);
    {
        BUSY.lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id, (wall_now_s(), what.into()));
    }
    notify_busy_changed();
    BusyGuard { id }
}

/// See [`busy`].
pub struct BusyGuard {
    id: u64,
}

impl Drop for BusyGuard {
    fn drop(&mut self) {
        {
            BUSY.lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&self.id);
        }
        note_progress();
        notify_busy_changed();
    }
}

/// Most launches the per-request launch log keeps (a request can not run more decode launches
/// than the largest context has positions).
const LAUNCH_LOG_MAX: usize = 1 << 20;

/// What a [`LaunchEvent`] reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaunchKind {
    /// Prefill progress (`prefill_progress` / `prefill_tile`): `prefill_pos` prompt tokens are
    /// in the model's context.
    Prefill,
    /// The first token is on the host: the prefill ended (`first_token`).
    First,
    /// One decode launch was consumed (`step`).
    Step,
}

/// One `first_token` / `step` call with the request's running totals, as the engine reported it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaunchEvent {
    pub kind: LaunchKind,
    /// Tokens generated so far, the first token included.
    pub gen_tokens: u64,
    /// Decode launches consumed so far (the prefill's readout is not one).
    pub launches: u64,
    /// Drafts verified / accepted so far.
    pub drafted: u64,
    pub accepted: u64,
    /// This launch alone: tokens it added, drafts it verified, drafts it kept (0 for `First`).
    pub launch_emitted: u64,
    pub launch_drafted: u64,
    pub launch_accepted: u64,
    /// First token on the host -> this launch's tokens on the host, on the reporter's clock.
    pub decode_ms: f64,
    /// The engine's time to first token, as passed to `first_token` (else measured from
    /// `begin_request`); 0 before the first token.
    pub ttft_ms: f64,
    /// Prompt tokens in the model's context so far (the whole prompt from the first token on).
    pub prefill_pos: u64,
    /// Prompt tokens taken over from the previous request (`set_cached`), not prefilled.
    pub prompt_cached: u64,
    /// `begin_request` -> this event, on the reporter's clock.
    pub request_ms: f64,
}

/// Receiver of the launch feed; called on the engine's thread, outside the reporter's locks.
pub type LaunchSink = Box<dyn FnMut(&LaunchEvent) + Send>;

/// Byte model of the launches a decode loop reports with `step` but does not mark with
/// `launch_begin_with` (see the module documentation).
pub trait LaunchModel: Send {
    /// Cache key of the launch that verified `drafted` drafts with row 0 at context position
    /// `pos`; `None` when this launch is not modelled. Keys must be stable for the process.
    fn key(&self, drafted: u64, pos: u64) -> Option<u64>;
    /// The traffic of one launch with that key (built once per key, then cached).
    fn build(&self, key: u64) -> Traffic;
}

/// Keeps a [`LaunchModel`]'s keys apart from the keys of marked launches and prefill tiles.
const MODEL_KEY_BIT: u64 = 1 << 62;

/// Keeps the keys of batched lane steps apart from an engine's single-stream keys (small
/// numbers: chunk counts, row counts), from [`LaunchModel`] keys and from prefill tile keys.
const LANE_KEY_BIT: u64 = 1 << 61;

/// The traffic-cache key of a batched lane step described by `desc` (any hashable description of
/// the step recipe: its family, slot rows, chunk count, readout kind), for
/// [`LiveReporter::step_with`] and [`LiveReporter::launch_begin_with`]. Stable for the process.
pub fn lane_key(desc: &impl std::hash::Hash) -> u64 {
    use std::hash::Hasher;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    desc.hash(&mut h);
    (h.finish() & (LANE_KEY_BIT - 1)) | LANE_KEY_BIT
}

/// One consumed decode launch of the current request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaunchRec {
    /// First token on the host -> this launch's tokens on the host.
    pub decode_ms: f32,
    pub emitted: u16,
    pub drafted: u16,
    pub accepted: u16,
}

/// The current (or last) request as the engine reported it: totals, rolling rates and the
/// per-launch log. Every rate is `None` until the engine's calls can give it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RequestSummary {
    pub request_seq: u64,
    pub phase: String,
    pub method: String,
    pub prompt_tokens: Option<u64>,
    pub gen_tokens: u64,
    pub launches: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub ttft_ms: Option<f64>,
    /// Rolling ~5 s window, first token excluded.
    pub decode_tok_s: Option<f64>,
    /// Whole request so far, first token excluded.
    pub decode_tok_s_run: Option<f64>,
    pub tok_per_launch: Option<f64>,
    pub ms_per_launch: Option<f64>,
    pub accept_rate: Option<f64>,
    pub log: Vec<LaunchRec>,
}

#[derive(Debug, Clone, Copy)]
struct StepSample {
    t_s: f64,
    decode_tokens: u64,
    launches: u64,
    drafted: u64,
    accepted: u64,
}

/// A lane session spans admissions and releases. Decode counters cover the whole
/// session. Prompt rows cover one group of overlapping prefills, TTFT the latest
/// first token, and context the longest currently decoding sequence.
#[derive(Default)]
struct Lanes {
    running: usize,
    context: Option<u64>,
    current: usize,
    cursors: HashMap<usize, u64>,
    joined: bool,
}

struct State {
    lanes: Option<Lanes>,
    engine: String,
    version: String,
    source: String,
    owner: String,
    model: String,
    method: String,
    notes: String,
    phase: String,
    hbm_detail: String,
    hbm_kinds: String,
    sources: String,
    profile: String,
    host_parts: BTreeMap<String, (f64, bool)>,

    pid: u32,
    prompt_tokens: Option<u64>,
    prompt_cached: u64,
    gen_tokens: u64,
    first_n: u64,
    launches: u64,
    drafted: u64,
    accepted: u64,

    ttft_ms: Option<f64>,
    rate: Option<f64>,
    rate_run: Option<f64>,
    tok_per_launch: Option<f64>,
    ms_per_launch: Option<f64>,
    accept_rate: Option<f64>,

    origin: Instant,
    t_begin_s: f64,
    t_first_s: f64,
    last_write_s: f64,

    hbm_gb: Option<[f64; 5]>,
    hbm_used_bytes: Option<u64>,
    samples: VecDeque<StepSample>,

    // Request lifecycle detail: prefill progress, per-launch host timing, byte model.
    req_seq: u64,
    notes_is_status: bool,
    outcome: String,
    prefill_reporting: bool,
    prefill_seen: bool,
    prefill_done: u64,
    prefill_rate: Option<f64>,
    prefill_rate_run: Option<f64>,
    prefill_samples: VecDeque<(f64, u64)>,
    t_launch_begin: Option<f64>,
    t_launch_submitted: Option<f64>,
    t_prev_tokens: Option<f64>,
    traffic_cache: HashMap<u64, Arc<Traffic>>,
    cur_traffic: Option<(u64, Arc<Traffic>)>,
    timeline: StepTimeline,
    profile_auto: bool,
    launch_log: Vec<LaunchRec>,
}

struct Shared {
    state: Mutex<State>,
    /// `false`: an in-memory reporter (no live directory); nothing is written or removed.
    write_files: bool,
    sink: Mutex<Option<LaunchSink>>,
    model: Mutex<Option<Box<dyn LaunchModel>>>,
    /// Counts what the card does, where this process opened it. Taken before `state`.
    meter: Mutex<Option<Meter>>,
    write_lock: Mutex<()>,
    /// The writer thread's mailbox.
    wake: (Mutex<Wake>, Condvar),
    /// The writer thread runs: status changes are handed to it instead of written by the caller.
    has_writer: AtomicBool,
    /// The thread that wrote the record last.
    #[cfg(test)]
    last_writer: Mutex<Option<thread::ThreadId>>,
    path: PathBuf,
    tmp_path: PathBuf,
    job_copy: Option<(PathBuf, PathBuf)>,
    lock_dir: Option<PathBuf>,
    holder_path: Option<PathBuf>,
    holder_tmp_path: Option<PathBuf>,
    /// The owner name this process was given (`GAUDI_CARD_OWNER`): the only name that can own a
    /// holder record (the live record's `owner` field falls back to a default).
    card_owner: Option<String>,
    shm_path: Option<PathBuf>,
}

/// What the writer thread is asked to do.
#[derive(Debug, Default)]
struct Wake {
    /// The reporter is being dropped.
    stop: bool,
    /// A forced write is waiting (several requests before the thread runs make one write of the
    /// newest state).
    forced: bool,
}

/// Thread-safe, RAII live-stats writer. Unlinks its status record cleanly when dropped.
pub struct LiveReporter {
    shared: Option<Arc<Shared>>,
    heartbeat: Option<JoinHandle<()>>,
}

/// Report completed copies to the stall monitor, and update the visible
/// total once per GiB. A heartbeat alone never advances this counter.
pub(crate) struct WeightUpload<'a> {
    live: &'a LiveReporter,
    bytes: u64,
}

impl WeightUpload<'_> {
    pub(crate) fn completed(&mut self, len: usize) {
        self.completed_through(self.bytes.saturating_add(len as u64));
    }

    #[cfg(test)]
    pub(crate) fn confirmed_bytes(&self) -> u64 {
        self.bytes
    }

    /// A synchronized stream marker covers the bytes submitted before it.
    /// Seeing the same marker twice is not new work.
    pub(crate) fn completed_through(&mut self, bytes: u64) {
        if bytes <= self.bytes {
            return;
        }
        note_progress();
        let old_gib = self.bytes >> 30;
        self.bytes = bytes;
        let gib = self.bytes >> 30;
        if gib != old_gib {
            self.live.set_phase("loading", format!("uploaded {gib} GiB of weights"));
        }
    }
}

impl LiveReporter {
    pub(crate) fn weight_upload(&self) -> WeightUpload<'_> {
        WeightUpload { live: self, bytes: 0 }
    }

    /// Creates a reporter configured from `GAUDI_LIVE*` environment variables.
    /// Returns a no-op reporter if `GAUDI_LIVE=0` or no existing live directory is configured.
    pub fn from_env(
        engine: impl Into<String>,
        engine_version: impl Into<String>,
        source: impl Into<String>,
        heartbeat: bool,
    ) -> Self {
        match live_dir_from_env() {
            Some(dir) => {
                let lock = card_lock_dir_from_env().map(|d| (d, given_owner()));
                Self::in_dir_with_shm(dir, engine, engine_version, source, heartbeat, true, lock, None)
            }
            None if IN_MEMORY.load(Ordering::Relaxed) => {
                Self::in_memory(engine, engine_version, source)
            }
            None => Self::disabled(),
        }
    }

    /// A reporter that keeps its state for in-process readers and writes no file.
    pub fn in_memory(
        engine: impl Into<String>,
        engine_version: impl Into<String>,
        source: impl Into<String>,
    ) -> Self {
        let state = State::new(
            engine.into(),
            engine_version.into(),
            source.into(),
            String::new(),
        );
        Self {
            shared: Some(Arc::new(Shared {
                state: Mutex::new(state),
                write_files: false,
                sink: Mutex::new(None),
                model: Mutex::new(None),
                meter: Mutex::new(None),
                write_lock: Mutex::new(()),
                wake: (Mutex::new(Wake::default()), Condvar::new()),
                has_writer: AtomicBool::new(false),
                #[cfg(test)]
                last_writer: Mutex::new(None),
                path: PathBuf::new(),
                tmp_path: PathBuf::new(),
                job_copy: None,
                lock_dir: None,
                holder_path: None,
                holder_tmp_path: None,
                card_owner: None,
                shm_path: None,
            })),
            heartbeat: None,
        }
    }

    /// Creates a reporter targeting a specific directory (primarily for tests or explicit config).
    pub fn in_dir(
        dir: impl AsRef<Path>,
        engine: impl Into<String>,
        engine_version: impl Into<String>,
        source: impl Into<String>,
        heartbeat: bool,
    ) -> Self {
        // no lock directory from the environment and no owner: such a reporter never notes in a
        // holder record (only `from_env` resolves the process's card lock)
        Self::in_dir_with_shm(dir, engine, engine_version, source, heartbeat, false, None, None)
    }

    /// A reporter in `dir` that notes in the card lock at `lock_dir` as `owner` (tests).
    #[cfg(test)]
    fn in_dir_as(dir: &Path, lock_dir: &Path, owner: Option<&str>, heartbeat: bool) -> Self {
        let lock = Some((lock_dir.to_path_buf(), owner.map(str::to_string)));
        Self::in_dir_with_shm(dir, "gaudium-rust", "v0.1", "engine", heartbeat, false, lock, None)
    }

    /// Start the PID's only writer before the driver can show an active context.
    /// This runs after grant checks and gives no card-lock authority.
    pub(crate) fn for_device_open() -> Self {
        let site = Path::new("/etc/gaudium-live");
        let live = if site.is_symlink() && site.is_dir() {
            Self::device_in(site, live_dir_from_env(), true)
        } else {
            Self::from_env("gaudium-rust", env!("CARGO_PKG_VERSION"), "engine", true)
        };
        live.set_phase("loading", "opening device");
        live
    }

    fn preparing(&self, model: &Path) {
        self.set_model(model.file_name().and_then(|s| s.to_str()).unwrap_or("gaudium-model"));
        self.set_phase("loading", "preparing recipes");
    }

    /// Keep the device writer across acquisition, model load and teardown.
    /// Recipe-only builds have no device and must not publish a record.
    pub(crate) fn for_device(
        device: Option<&crate::synapse::device::HpuDevice>,
        model: &Path,
    ) -> Arc<Self> {
        let Some(dev) = device else {
            return Arc::new(Self::disabled());
        };
        dev.live.preparing(model);
        Arc::clone(&dev.live)
    }

    /// Direct workers start this after verifying their grant, before opening SCAL. It counts what
    /// the card does for its requests, also where nobody reads its records: the server shows it.
    pub(crate) fn for_active_device(model: &Path) -> Self {
        let mut live = Self::for_device_open();
        if live.shared.is_none() {
            live = Self::in_memory("gaudium-rust", env!("CARGO_PKG_VERSION"), "engine");
        }
        live.preparing(model);
        // (the card's counters and its engine trace exclude each other)
        if !crate::engine::direct_trace::traced() {
            live.count_with(Meter::of_this_card());
        }
        live
    }

    fn count_with(&self, meter: Meter) {
        if let Some(s) = &self.shared {
            *s.meter.lock().unwrap() = Some(meter);
            s.state.lock().unwrap().timeline.counting(None);
        }
    }

    fn device_in(site: &Path, job: Option<PathBuf>, production: bool) -> Self {
        let copy = job.filter(|d| !matches!((d.canonicalize(), site.canonicalize()),
            (Ok(a), Ok(b)) if a == b));
        let lock = if production {
            card_lock_dir_from_env().map(|d| (d, given_owner()))
        } else {
            None
        };
        Self::in_dir_with_shm(site, "gaudium-rust", env!("CARGO_PKG_VERSION"), "engine",
            production, production, lock, copy)
    }

    #[allow(clippy::too_many_arguments)]
    fn in_dir_with_shm(
        dir: impl AsRef<Path>,
        engine: impl Into<String>,
        engine_version: impl Into<String>,
        source: impl Into<String>,
        heartbeat: bool,
        enable_shm: bool,
        lock: Option<(PathBuf, Option<String>)>,
        copy: Option<PathBuf>,
    ) -> Self {
        let dir = dir.as_ref();
        if !dir.is_dir() {
            return Self::disabled();
        }
        let raw_tag = env::var("GAUDI_LIVE_TAG")
            .ok()
            // Hidden files are ignored by collectors. Leave room for the PID and temp suffix.
            .filter(|s| !s.is_empty() && !s.starts_with('.') && s.len() <= 200)
            .or_else(read_hostname)
            .unwrap_or_else(|| "job".to_string());
        let tag: String = raw_tag
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let pid = std::process::id();
        let path = dir.join(format!("{tag}.{pid}.json"));
        // A crashed writer can leave a temp file across PID reuse.
        let tmp_name = format!(".{tag}.{pid}.{}.tmp", wall_now_s().to_bits());
        let tmp_path = dir.join(&tmp_name);
        let job_copy = copy.map(|d| (d.join(format!("{tag}.{pid}.json")), d.join(&tmp_name)));
        let engine_str: String = engine.into();
        let owner = given_owner().unwrap_or_else(|| format!("server/{engine_str}"));

        let (lock_dir, card_owner) = match lock {
            Some((d, o)) => (Some(d), o),
            None => (None, None),
        };
        let holder_path = lock_dir.as_ref().map(|d| d.join("holder"));
        let holder_tmp_path = lock_dir
            .as_ref()
            .map(|d| d.join(format!(".holder.{pid}.tmp")));
        let shm_path = if enable_shm && env::var("GAUDI_CARD_NO_HBM_REPORT").as_deref() != Ok("1") {
            let given = env::var("GAUDI_CARD_ACCEL_INDEX").ok().filter(|s| !s.is_empty());
            let number = given.or_else(|| match crate::media::probe::card_number() {
                Ok(n) => n.map(|n| n.to_string()),
                Err(why) => {
                    eprintln!("[gaudium] no record of the device memory in use: {why}");
                    None
                }
            });
            let shm_dir = Path::new("/dev/shm");
            number.filter(|_| shm_dir.is_dir()).map(|n| shm_dir.join(format!("mem_usage_accel{n}")))
        } else {
            None
        };
        let state = State::new(engine_str, engine_version.into(), source.into(), owner);

        let shared = Arc::new(Shared {
            state: Mutex::new(state),
            write_files: true,
            sink: Mutex::new(None),
            model: Mutex::new(None),
            meter: Mutex::new(None),
            write_lock: Mutex::new(()),
            wake: (Mutex::new(Wake::default()), Condvar::new()),
            has_writer: AtomicBool::new(false),
            #[cfg(test)]
            last_writer: Mutex::new(None),
            path,
            tmp_path,
            job_copy,
            lock_dir,
            holder_path,
            holder_tmp_path,
            card_owner,
            shm_path,
        });
        // The first record exists before this returns. Every
        // later write is the writer thread's, when there is one.
        note_progress();
        flush(&shared, true, false);

        let hb_handle = if heartbeat {
            let s = Arc::clone(&shared);
            thread::Builder::new()
                .name("gaudium-live-hb".into())
                .spawn(move || writer_loop(&s))
                .ok()
        } else {
            None
        };
        shared
            .has_writer
            .store(hb_handle.is_some(), Ordering::Release);

        Self {
            shared: Some(shared),
            heartbeat: hb_handle,
        }
    }

    pub fn disabled() -> Self {
        Self {
            shared: None,
            heartbeat: None,
        }
    }

    /// Whether this reporter writes live records (an in-memory reporter does not).
    pub fn is_enabled(&self) -> bool {
        self.shared.as_ref().is_some_and(|s| s.write_files)
    }

    pub fn path(&self) -> Option<&Path> {
        self.shared
            .as_ref()
            .filter(|s| s.write_files)
            .map(|s| s.path.as_path())
    }

    pub fn set_model(&self, model: impl Into<String>) {
        if let Some(s) = &self.shared {
            s.state.lock().unwrap().model = model.into();
            request_write(s, true);
        }
    }

    pub fn set_phase(&self, phase: impl Into<String>, notes: impl Into<String>) {
        if let Some(s) = &self.shared {
            {
                let mut st = s.state.lock().unwrap();
                st.phase = phase.into();
                let n = notes.into();
                if !n.is_empty() {
                    st.notes = n;
                    st.notes_is_status = true;
                }
            }
            request_write(s, true);
        }
    }

    pub fn set_notes(&self, notes: impl Into<String>) {
        if let Some(s) = &self.shared {
            let mut st = s.state.lock().unwrap();
            st.notes = notes.into();
            st.notes_is_status = false;
        }
    }

    /// Sets the 5-category HBM ledger values from exact byte counts (converted to decimal GB).
    pub fn set_hbm_bytes(&self, weights: u64, kv: u64, state: u64, scratch: u64, other: u64) {
        if let Some(s) = &self.shared {
            let total = weights
                .saturating_add(kv)
                .saturating_add(state)
                .saturating_add(scratch)
                .saturating_add(other);
            let mut st = s.state.lock().unwrap();
            st.hbm_used_bytes = Some(total);
            st.hbm_gb = Some([
                weights as f64 / 1e9,
                kv as f64 / 1e9,
                state as f64 / 1e9,
                scratch as f64 / 1e9,
                other as f64 / 1e9,
            ]);
            drop(st);
            request_write(s, true);
        }
    }

    /// Sets the 5-category HBM ledger values in decimal GB (`bytes / 1e9`).
    pub fn set_hbm_gb(
        &self,
        weights_gb: f64,
        kv_gb: f64,
        state_gb: f64,
        scratch_gb: f64,
        other_gb: f64,
    ) {
        if let Some(s) = &self.shared {
            let total_gb = (weights_gb + kv_gb + state_gb + scratch_gb + other_gb).max(0.0);
            let mut st = s.state.lock().unwrap();
            st.hbm_used_bytes = Some((total_gb * 1e9) as u64);
            st.hbm_gb = Some([weights_gb, kv_gb, state_gb, scratch_gb, other_gb]);
            drop(st);
            request_write(s, true);
        }
    }

    /// Sets an optional JSON object for `"hbm_detail"`.
    pub fn set_hbm_detail(&self, json_obj: impl Into<String>) {
        if let Some(s) = &self.shared {
            s.state.lock().unwrap().hbm_detail = json_obj.into();
        }
    }

    /// Sets an optional JSON object for `"hbm_kinds"`: under each category and named part of
    /// `hbm_detail`, the part's buffers by kind as `[[kind, GB, buffers], ...]`.
    pub fn set_hbm_kinds(&self, json_obj: impl Into<String>) {
        if let Some(s) = &self.shared {
            s.state.lock().unwrap().hbm_kinds = json_obj.into();
        }
    }

    /// Sets an optional JSON object for `"sources"`.
    pub fn set_sources(&self, json_obj: impl Into<String>) {
        if let Some(s) = &self.shared {
            s.state.lock().unwrap().sources = json_obj.into();
        }
    }

    /// Sets an optional JSON object for `"profile"` (level-0 HBM flow & step split).
    pub fn set_profile(&self, json_obj: impl Into<String>) {
        if let Some(s) = &self.shared {
            s.state.lock().unwrap().profile = json_obj.into();
        }
    }

    /// Records a named component of process host RAM (in decimal GB); `gb <= 0.0` removes it.
    pub fn set_host_part(&self, name: impl Into<String>, gb: f64, file_backed: bool) {
        if let Some(s) = &self.shared {
            let mut st = s.state.lock().unwrap();
            let k = name.into();
            if gb > 0.0 {
                st.host_parts.insert(k, (gb, file_backed));
            } else {
                st.host_parts.remove(&k);
            }
        }
    }

    pub fn begin_request(
        &self,
        prompt_tokens: u64,
        method: impl Into<String>,
        notes: impl Into<String>,
    ) {
        if let Some(s) = &self.shared {
            {
                let mut st = s.state.lock().unwrap();
                st.lanes = None;
                st.phase = "prefill".to_string();
                st.prompt_tokens = Some(prompt_tokens);
                st.prompt_cached = 0;
                st.gen_tokens = 0;
                st.first_n = 0;
                st.launches = 0;
                st.drafted = 0;
                st.accepted = 0;
                st.ttft_ms = None;
                st.rate = None;
                st.rate_run = None;
                st.tok_per_launch = None;
                st.ms_per_launch = None;
                st.accept_rate = None;
                st.method = method.into();
                let n = notes.into();
                let has_notes = !n.is_empty();
                if !n.is_empty() {
                    st.notes = n;
                }
                st.t_begin_s = st.origin.elapsed().as_secs_f64();
                st.clear_profile();
                st.samples.clear();
                st.on_begin_request(has_notes);
            }
            s.count(Report::Begin);
            request_write(s, true);
        }
    }

    pub(crate) fn begin_lane(&self, lane: usize, prompt: u64, method: &str, alone: bool) {
        let Some(s) = &self.shared else { return };
        if alone {
            self.begin_request(prompt, method, "");
        }
        {
            let mut st = s.state.lock().unwrap();
            if !alone {
                // A new prompt must not reset the rolling launch samples or generation totals.
                if st.lanes.as_ref().is_none_or(|l| l.cursors.is_empty()) {
                    st.prompt_tokens = Some(0);
                    st.prompt_cached = 0;
                    st.prefill_samples.clear();
                    st.prefill_seen = false;
                    st.prefill_done = 0;
                    st.t_begin_s = st.origin.elapsed().as_secs_f64();
                    st.timeline.reset();
                    st.clear_profile();
                    st.req_seq += 1;
                }
                st.prompt_tokens = Some(st.prompt_tokens.unwrap_or(0) + prompt);
                st.phase = "prefill".into();
                st.method = method.into();
            }
            let l = st.lanes.get_or_insert_with(Lanes::default);
            l.joined |= !alone;
            l.current = lane;
            l.cursors.insert(lane, 0);
            l.running = if alone { 1 } else { l.running.max(2) };
        }
        self.prefill_progress(0);
    }

    /// Interleaved prefill slices can belong to different prompts.
    pub(crate) fn select_prefill_lane(&self, lane: usize) {
        if let Some(s) = &self.shared {
            if let Some(l) = &mut s.state.lock().unwrap().lanes {
                l.current = lane;
            }
        }
    }

    pub(crate) fn lane_view(&self, view: &[crate::engine::LaneView]) {
        let Some(s) = &self.shared else { return };
        let mut st = s.state.lock().unwrap();
        let Some(l) = &mut st.lanes else { return };
        let n = view.iter().filter(|v| v.busy).count();
        let changed = n != l.running;
        l.running = n;
        if let Some(max) = view.iter().filter(|v| v.busy && v.generated > 0)
            .map(|v| v.prompt_tokens + v.generated).max() {
            l.context = Some(max);
        }
        l.cursors.retain(|&i, _| view.get(i).is_some_and(|v| v.state == "prefill"));
        drop(st);
        if changed {
            request_write(s, true);
        }
    }

    /// Every lane emits a first token, but only the first starts the decode clock.
    pub(crate) fn lane_first(&self, ttft_ms: f64) {
        let Some(s) = &self.shared else { return };
        let mut st = s.state.lock().unwrap();
        if st.first_n == 0 {
            drop(st);
            self.first_token(Some(ttft_ms), 1);
            return;
        }
        let t = st.origin.elapsed().as_secs_f64();
        st.first_n += 1;
        st.gen_tokens += 1;
        st.ttft_ms = Some(ttft_ms);
        st.phase = "decode".into();
        // the step that made this token is another lane's too, and ends when the engine reports it
        let step = st.t_prev_tokens.filter(|_| live_profile::marked());
        st.on_first_token(t);
        st.t_prev_tokens = step.or(Some(t));
        drop(st);
        request_write(s, true);
    }

    /// What the card ran since the last step decoded nothing: the next step begins here.
    // TODO(rusty-bends-overhaul): a step's time and its parts begin at the same moment.
    pub(crate) fn no_step(&self) {
        let Some(s) = &self.shared else { return };
        let mut st = s.state.lock().unwrap();
        live_profile::begin_steps();
        let t = st.origin.elapsed().as_secs_f64();
        st.t_prev_tokens = st.t_prev_tokens.map(|_| t);
    }

    pub fn set_cached(&self, cached_tokens: u64) {
        if let Some(s) = &self.shared {
            {
                let mut st = s.state.lock().unwrap();
                st.prompt_cached = cached_tokens;
                st.prefill_done = st.prefill_done.max(cached_tokens);
                if let Some(l) = &mut st.lanes {
                    l.cursors.insert(l.current, cached_tokens);
                }
            }
            request_write(s, true);
        }
    }

    pub fn first_token(&self, ttft_ms: Option<f64>, tokens: u64) {
        if let Some(s) = &self.shared {
            s.count(Report::First);
            live_profile::begin_steps();
            let ev = {
                let mut st = s.state.lock().unwrap();
                let t = st.origin.elapsed().as_secs_f64();
                st.ttft_ms = Some(ttft_ms.unwrap_or_else(|| (t - st.t_begin_s) * 1e3));
                st.phase = "decode".to_string();
                st.gen_tokens = tokens;
                st.first_n = tokens;
                st.t_first_s = t;
                st.samples.clear();
                st.samples.push_back(StepSample {
                    t_s: t,
                    decode_tokens: 0,
                    launches: 0,
                    drafted: 0,
                    accepted: 0,
                });
                st.on_first_token(t);
                st.launch_event(LaunchKind::First, t, (0, 0, 0))
            };
            notify(s, &ev);
            request_write(s, true);
        }
    }

    pub fn step(&self, emitted: u64, drafted: u64, accepted: u64) {
        self.step_traffic(emitted, drafted, accepted, None);
    }

    /// `step` for a launch the decode loop did not mark (it keeps launches in flight, as the
    /// batched lane steps do), with its byte model: `build` returns the traffic of the launch
    /// this call consumes (built once per `key`, see [`lane_key`], then reused). Used in place of
    /// a [`LaunchModel`], whose key (drafts and position of one stream) cannot name a batched
    /// launch. A launch mark left pending is dropped: this launch was not marked.
    /// Records a decode launch whose start (`begin`) and submission (`submitted`) instants were
    /// captured on the launch object itself (supports async queue-ahead without colliding on the
    /// single-slot `launch_begin`/`launch_submitted` markers).
    #[allow(clippy::too_many_arguments)]
    pub fn step_timed_with(
        &self,
        emitted: u64,
        drafted: u64,
        accepted: u64,
        begin: Instant,
        submitted: Instant,
        key: u64,
        build: impl FnOnce() -> Traffic,
    ) {
        let Some(s) = &self.shared else {
            note_progress();
            return;
        };
        let tr = cached_traffic(s, key, build);
        {
            let mut st = s.state.lock().unwrap();
            let tb = begin.saturating_duration_since(st.origin).as_secs_f64();
            let ts = submitted
                .saturating_duration_since(st.origin)
                .as_secs_f64()
                .max(tb);
            st.t_launch_begin = Some(tb);
            st.t_launch_submitted = Some(ts);
            st.cur_traffic = Some((key, Arc::clone(&tr)));
            st.profile_auto = true;
        }
        self.step_traffic(emitted, drafted, accepted, Some((key, tr)));
    }

    pub fn step_with(
        &self,
        emitted: u64,
        drafted: u64,
        accepted: u64,
        key: u64,
        build: impl FnOnce() -> Traffic,
    ) {
        let Some(s) = &self.shared else {
            note_progress();
            return;
        };
        let tr = cached_traffic(s, key, build);
        {
            let mut st = s.state.lock().unwrap();
            st.t_launch_begin = None;
            st.t_launch_submitted = None;
        }
        self.step_traffic(emitted, drafted, accepted, Some((key, tr)));
    }

    fn step_traffic(
        &self,
        emitted: u64,
        drafted: u64,
        accepted: u64,
        explicit: Option<(u64, Arc<Traffic>)>,
    ) {
        note_progress(); // every decode launch is progress, also between record writes
        let Some(s) = &self.shared else { return };
        // An unmarked launch takes its byte model from the caller (`step_with`), else from the
        // engine's `LaunchModel`, if it set one.
        let modelled = if explicit.is_some() {
            explicit
        } else {
            let (unmarked, pos) = {
                let st = s.state.lock().unwrap();
                (
                    st.t_launch_begin.is_none(),
                    st.prompt_tokens.unwrap_or(0) + st.gen_tokens.saturating_sub(1),
                )
            };
            if unmarked {
                let key = s
                    .model
                    .lock()
                    .unwrap()
                    .as_ref()
                    .and_then(|m| m.key(drafted, pos));
                key.map(|k| {
                    let ck = k | MODEL_KEY_BIT;
                    (
                        ck,
                        cached_traffic(s, ck, || {
                            s.model
                                .lock()
                                .unwrap()
                                .as_ref()
                                .map_or_else(Traffic::default, |m| m.build(k))
                        }),
                    )
                })
            } else {
                None
            }
        };
        s.count(Report::Step);
        let (due, ev) = {
            let mut st = s.state.lock().unwrap();
            let t = st.origin.elapsed().as_secs_f64();
            if st.t_launch_begin.is_none() {
                st.cur_traffic = modelled;
                if st.cur_traffic.is_some() {
                    st.profile_auto = true;
                }
            }
            if st.samples.is_empty() {
                st.t_first_s = t;
                st.samples.push_back(StepSample {
                    t_s: t,
                    decode_tokens: 0,
                    launches: 0,
                    drafted: 0,
                    accepted: 0,
                });
            }
            st.gen_tokens += emitted;
            st.launches += 1;
            st.drafted += drafted;
            st.accepted += accepted;
            let prev_d = st.samples.back().map_or(0, |b| b.decode_tokens);
            let launches = st.launches;
            let drafted_tot = st.drafted;
            let accepted_tot = st.accepted;
            st.samples.push_back(StepSample {
                t_s: t,
                decode_tokens: prev_d + emitted,
                launches,
                drafted: drafted_tot,
                accepted: accepted_tot,
            });
            while st.samples.len() > 2 && st.samples[1].t_s <= t - 5.0 {
                st.samples.pop_front();
            }
            if st.samples.len() > 4096 {
                st.samples.pop_front();
            }
            let r = *st.samples.front().unwrap();
            let l = *st.samples.back().unwrap();
            let dt = l.t_s - r.t_s;
            let nl = l.launches.saturating_sub(r.launches);
            let dd = l.decode_tokens.saturating_sub(r.decode_tokens);
            let dr = l.drafted.saturating_sub(r.drafted);
            let da = l.accepted.saturating_sub(r.accepted);

            st.rate = if dt > 0.0 { Some(dd as f64 / dt) } else { None };
            st.tok_per_launch = if nl > 0 {
                Some(dd as f64 / nl as f64)
            } else {
                None
            };
            st.ms_per_launch = if nl > 0 {
                Some(dt * 1e3 / nl as f64)
            } else {
                None
            };
            st.accept_rate = if dr > 0 {
                Some(da as f64 / dr as f64)
            } else {
                None
            };
            let run_dt = t - st.t_first_s;
            st.rate_run = if run_dt > 0.0 {
                Some(st.gen_tokens.saturating_sub(st.first_n) as f64 / run_dt)
            } else {
                None
            };
            st.on_step(t);
            st.phase = "decode".to_string();
            if st.launch_log.len() < LAUNCH_LOG_MAX {
                let decode_ms = ((t - st.t_first_s) * 1e3).max(0.0) as f32;
                st.launch_log.push(LaunchRec {
                    decode_ms,
                    emitted: emitted.min(u64::from(u16::MAX)) as u16,
                    drafted: drafted.min(u64::from(u16::MAX)) as u16,
                    accepted: accepted.min(u64::from(u16::MAX)) as u16,
                });
            }
            (
                (t - st.last_write_s) >= 1.0,
                st.launch_event(LaunchKind::Step, t, (emitted, drafted, accepted)),
            )
        };
        notify(s, &ev);
        if due {
            request_write(s, false);
        }
    }

    /// Sets (or clears) the byte model of the launches the decode loop does not mark; see
    /// [`LaunchModel`]. Call it before the request's first `step`.
    pub fn set_launch_model(&self, model: Option<Box<dyn LaunchModel>>) {
        if let Some(s) = &self.shared {
            *s.model.lock().unwrap() = model;
        }
    }

    pub fn end_request(&self) {
        self.end_request_with("done");
    }

    /// Like `end_request`, recording how the request ended (`"done"`, `"cancelled"`, `"error"`,
    /// ...) in the record's `outcome` field. Call exactly one of the two on every exit path of a
    /// request (normal end, cancellation, error return), after the last launch is synchronised.
    pub fn end_request_with(&self, outcome: &str) {
        if let Some(s) = &self.shared {
            s.count(Report::End);
            {
                let mut st = s.state.lock().unwrap();
                st.phase = "idle".to_string();
                st.on_end_request(outcome);
            }
            request_write(s, true);
        }
    }

    /// Changes the method label during a request (e.g. an adaptive speculative mode switching
    /// its draft length); written with the next record.
    pub fn set_method(&self, method: impl Into<String>) {
        if let Some(s) = &self.shared {
            s.state.lock().unwrap().method = method.into();
        }
    }

    /// Prefill progress: `done_tokens` prompt tokens of the current request are now in the
    /// model's context (prefix reuse included). Call once per synchronised prefill tile, never
    /// per launch. The record's `context_pos` follows it while the phase is `prefill`, and
    /// `prefill_tok_s` (rolling ~5 s) / `prefill_tok_s_run` (whole prefill so far) are derived
    /// from the call times. Written at most once per second.
    pub fn prefill_progress(&self, done_tokens: u64) {
        let Some(s) = &self.shared else { return };
        s.count_rows(done_tokens);
        let (first, ev) = {
            let mut st = s.state.lock().unwrap();
            let t = st.origin.elapsed().as_secs_f64();
            let first = st.on_prefill(t, done_tokens);
            (first, st.launch_event(LaunchKind::Prefill, t, (0, 0, 0)))
        };
        notify(s, &ev);
        request_write(s, first);
    }

    /// `prefill_progress` plus the byte model of the tile that just finished: its `launches`
    /// launches together moved the traffic `build` returns (built once per `key`, e.g. a key of
    /// tile width and cache chunk count, then reused). Feeds the profile block's `prefill` entry.
    pub fn prefill_tile(
        &self,
        done_tokens: u64,
        launches: u64,
        key: u64,
        build: impl FnOnce() -> Traffic,
    ) {
        let Some(s) = &self.shared else { return };
        let tr = cached_traffic(s, key | PREFILL_KEY_BIT, build);
        s.count_rows(done_tokens);
        let (first, ev) = {
            let mut st = s.state.lock().unwrap();
            let t = st.origin.elapsed().as_secs_f64();
            let t0 = st.t_begin_s;
            st.timeline.prefill_launches(&tr, launches, t, t0);
            st.profile_auto = true;
            let first = st.on_prefill(t, done_tokens);
            (first, st.launch_event(LaunchKind::Prefill, t, (0, 0, 0)))
        };
        notify(s, &ev);
        request_write(s, first);
    }

    /// Builds the byte model of a decode launch's `key` ([`Self::launch_begin_with`]) into the
    /// traffic cache now, for example while the engine loads, so that the first request to use
    /// the recipe does not pay for the build inside its timed launches. Nothing when disabled.
    pub fn prime_launch(&self, key: u64, build: impl FnOnce() -> Traffic) {
        if let Some(s) = &self.shared {
            cached_traffic(s, key, build);
        }
    }

    /// [`Self::prime_launch`] for a prefill tile's `key` ([`Self::prefill_tile`]).
    pub fn prime_prefill_tile(&self, key: u64, build: impl FnOnce() -> Traffic) {
        if let Some(s) = &self.shared {
            cached_traffic(s, key | PREFILL_KEY_BIT, build);
        }
    }

    /// Marks the host time right before the launch call of a decode step (the verify launch of a
    /// speculative step, or the first launch of a group that one `step` call consumes). Together
    /// with `launch_submitted` and `step` it gives the profile block's host timing: launch call,
    /// wait for the tokens, launch-outstanding time and the idle gap between launches. Costs one
    /// clock read under an uncontended lock; no device call.
    pub fn launch_begin(&self) {
        if let Some(s) = &self.shared {
            let mut st = s.state.lock().unwrap();
            st.profile_auto = true;
            st.t_launch_begin = Some(st.origin.elapsed().as_secs_f64());
            st.t_launch_submitted = None;
        }
    }

    /// `launch_begin` plus the byte model of the launch: `build` returns the traffic of one
    /// launch of the step recipe (built once per `key`, e.g. the recipe's chunk count and draft
    /// length, then reused). Feeds the profile block's HBM GB/s and step split.
    pub fn launch_begin_with(&self, key: u64, build: impl FnOnce() -> Traffic) {
        let Some(s) = &self.shared else { return };
        let same = {
            let st = s.state.lock().unwrap();
            st.cur_traffic.as_ref().is_some_and(|c| c.0 == key)
        };
        if !same {
            let tr = cached_traffic(s, key, build);
            s.state.lock().unwrap().cur_traffic = Some((key, tr));
        }
        self.launch_begin();
    }

    /// Marks the host time right after the launch call returned.
    pub fn launch_submitted(&self) {
        if let Some(s) = &self.shared {
            let mut st = s.state.lock().unwrap();
            st.t_launch_submitted = Some(st.origin.elapsed().as_secs_f64());
        }
    }

    /// The current `profile` block (level-0 timing and byte model), if one has been built.
    pub fn profile_snapshot(&self) -> Option<String> {
        let s = self.shared.as_ref()?;
        let st = s.state.lock().unwrap();
        if st.profile.is_empty() {
            None
        } else {
            Some(st.profile.clone())
        }
    }

    /// A cheap cloneable reader of the measured `profile` block, for consumers that cannot hold
    /// the engine while it generates (e.g. an event stream fed from the token callback).
    pub fn profile_handle(&self) -> ProfileHandle {
        ProfileHandle {
            shared: self.shared.clone(),
        }
    }
}

/// Read-only view of a [`LiveReporter`]'s measured `profile` block.
#[derive(Clone)]
pub struct ProfileHandle {
    shared: Option<Arc<Shared>>,
}

impl ProfileHandle {
    /// The current `profile` JSON object, if the engine has built one.
    pub fn snapshot(&self) -> Option<String> {
        let s = self.shared.as_ref()?;
        let st = s.state.lock().unwrap();
        if st.profile.is_empty() {
            None
        } else {
            Some(st.profile.clone())
        }
    }

    /// Like `snapshot`, after rebuilding the block over the newest launches (the block is
    /// otherwise rebuilt at most every 0.5 s, so a request's last launches may be missing).
    pub fn final_snapshot(&self) -> Option<String> {
        let s = self.shared.as_ref()?;
        let mut st = s.state.lock().unwrap();
        if st.profile_auto && st.timeline.steps() > 0 {
            let t = st.origin.elapsed().as_secs_f64();
            st.timeline.invalidate();
            st.timeline.refresh(t, "decode");
            st.profile = st.timeline.block_str().to_string();
        }
        if st.profile.is_empty() {
            None
        } else {
            Some(st.profile.clone())
        }
    }

    /// Whether the engine's reporter keeps request state (so the launch feed will arrive).
    pub fn is_live(&self) -> bool {
        self.shared.is_some()
    }

    /// Sets (or clears) the receiver of the launch feed. The sink runs on the engine's thread
    /// inside `first_token` / `step`, so it must be quick and must not call back into the
    /// engine. Clear it when the request ends.
    pub fn set_launch_sink(&self, sink: Option<LaunchSink>) {
        if let Some(s) = &self.shared {
            *s.sink.lock().unwrap() = sink;
        }
    }

    /// An engine with a separate owner thread must order launch callbacks
    /// with token delivery while a consumer is listening.
    pub(crate) fn has_launch_sink(&self) -> bool {
        self.shared
            .as_ref()
            .is_some_and(|s| s.sink.lock().unwrap().is_some())
    }

    /// The current (or last) request's totals, rolling rates and per-launch log.
    pub fn request_summary(&self) -> Option<RequestSummary> {
        self.summary(true)
    }

    /// `request_summary` without the per-launch log (cheap enough to call while decoding).
    pub fn request_rates(&self) -> Option<RequestSummary> {
        self.summary(false)
    }

    fn summary(&self, with_log: bool) -> Option<RequestSummary> {
        let s = self.shared.as_ref()?;
        let st = s.state.lock().unwrap();
        Some(RequestSummary {
            request_seq: st.req_seq,
            phase: st.phase.clone(),
            method: st.method.clone(),
            prompt_tokens: st.prompt_tokens,
            gen_tokens: st.gen_tokens,
            launches: st.launches,
            drafted: st.drafted,
            accepted: st.accepted,
            ttft_ms: st.ttft_ms,
            decode_tok_s: st.rate,
            decode_tok_s_run: st.rate_run,
            tok_per_launch: st.tok_per_launch,
            ms_per_launch: st.ms_per_launch,
            accept_rate: st.accept_rate,
            log: if with_log {
                st.launch_log.clone()
            } else {
                Vec::new()
            },
        })
    }
}

impl Shared {
    /// Tells the meter what the engine reports, and the profile what the card counted by then.
    fn count(&self, report: Report) {
        let mut meter = self.meter.lock().unwrap();
        let Some(m) = &mut *meter else { return };
        let done = m.at(report);
        let tl = &mut self.state.lock().unwrap().timeline;
        tl.counting(m.refused());
        if let Some(c) = done {
            // the prompt's window ends with the first token; one without work is nobody's
            if c.steps + c.tiles > 0 || report == Report::First {
                tl.counted(c.steps > 0, c);
            }
        }
    }

    /// [`Self::count`] for prompt rows, if the current lane's cursor moves to `done`.
    fn count_rows(&self, done: u64) {
        let at = {
            let st = self.state.lock().unwrap();
            st.lanes.as_ref().map_or(st.prefill_done, |l| l.cursors.get(&l.current).copied().unwrap_or(0))
        };
        if done > at {
            self.count(Report::Tile);
        }
    }
}

/// Hands one launch event to the registered sink, outside the state lock.
fn notify(s: &Shared, ev: &LaunchEvent) {
    if let Some(f) = s.sink.lock().unwrap().as_mut() {
        f(ev);
    }
}

/// Keeps prefill tile keys apart from decode step keys in the shared traffic cache.
const PREFILL_KEY_BIT: u64 = 1 << 63;

/// Looks `key` up in the reporter's traffic cache, building it outside the state lock on a miss.
fn cached_traffic(s: &Shared, key: u64, build: impl FnOnce() -> Traffic) -> Arc<Traffic> {
    if let Some(tr) = s.state.lock().unwrap().traffic_cache.get(&key) {
        return Arc::clone(tr);
    }
    let tr = Arc::new(build());
    let mut st = s.state.lock().unwrap();
    if st.traffic_cache.len() >= 4096 {
        st.traffic_cache.clear();
    }
    Arc::clone(st.traffic_cache.entry(key).or_insert(tr))
}

fn fmt_eta(secs: f64) -> String {
    let s = secs.max(0.0).round() as u64;
    if s >= 3600 {
        format!("{}h{:02}m", s / 3600, (s % 3600) / 60)
    } else if s >= 60 {
        format!("{}m{:02}s", s / 60, s % 60)
    } else {
        format!("{s}s")
    }
}

impl State {
    fn new(engine: String, version: String, source: String, owner: String) -> Self {
        Self {
            lanes: None,
            engine,
            version,
            source,
            owner,
            model: String::new(),
            method: String::new(),
            notes: String::new(),
            phase: "idle".to_string(),
            hbm_detail: String::new(),
            hbm_kinds: String::new(),
            sources: String::new(),
            profile: String::new(),
            host_parts: BTreeMap::new(),
            pid: std::process::id(),
            prompt_tokens: None,
            prompt_cached: 0,
            gen_tokens: 0,
            first_n: 0,
            launches: 0,
            drafted: 0,
            accepted: 0,
            ttft_ms: None,
            rate: None,
            rate_run: None,
            tok_per_launch: None,
            ms_per_launch: None,
            accept_rate: None,
            origin: Instant::now(),
            t_begin_s: 0.0,
            t_first_s: 0.0,
            last_write_s: -1e9,
            hbm_gb: None,
            hbm_used_bytes: None,
            samples: VecDeque::new(),
            req_seq: 0,
            notes_is_status: false,
            outcome: String::new(),
            prefill_reporting: false,
            prefill_seen: false,
            prefill_done: 0,
            prefill_rate: None,
            prefill_rate_run: None,
            prefill_samples: VecDeque::new(),
            t_launch_begin: None,
            t_launch_submitted: None,
            t_prev_tokens: None,
            traffic_cache: HashMap::new(),
            cur_traffic: None,
            timeline: StepTimeline::default(),
            profile_auto: false,
            launch_log: Vec::new(),
        }
    }

    fn launch_event(&self, kind: LaunchKind, t: f64, launch: (u64, u64, u64)) -> LaunchEvent {
        LaunchEvent {
            kind,
            gen_tokens: self.gen_tokens,
            launches: self.launches,
            drafted: self.drafted,
            accepted: self.accepted,
            launch_emitted: launch.0,
            launch_drafted: launch.1,
            launch_accepted: launch.2,
            decode_ms: if kind == LaunchKind::Prefill {
                0.0
            } else {
                ((t - self.t_first_s) * 1e3).max(0.0)
            },
            ttft_ms: self.ttft_ms.unwrap_or(0.0),
            prefill_pos: self.prefill_done,
            prompt_cached: self.prompt_cached,
            request_ms: ((t - self.t_begin_s) * 1e3).max(0.0),
        }
    }

    fn on_begin_request(&mut self, has_notes: bool) {
        self.req_seq += 1;
        if has_notes {
            self.notes_is_status = false;
        } else if self.notes_is_status {
            // a status note of an earlier phase ("ready", "uploading ...") is not this request's
            self.notes.clear();
            self.notes_is_status = false;
        }
        self.outcome.clear();
        self.prefill_seen = false;
        self.prefill_done = 0;
        self.prefill_rate = None;
        self.prefill_rate_run = None;
        self.prefill_samples.clear();
        self.t_launch_begin = None;
        self.t_launch_submitted = None;
        self.t_prev_tokens = None;
        self.cur_traffic = None;
        self.timeline.reset();
        self.profile_auto = self.timeline.counts();
        self.launch_log.clear();
    }

    fn clear_profile(&mut self) {
        self.profile.clear();
        if self.timeline.counts() {
            *FORWARD.lock().unwrap() = Some(String::new());
        }
    }

    /// Rebuilds the profile block, if it is due.
    fn refresh_profile(&mut self, t: f64, phase: &str) {
        if self.timeline.refresh(t, phase) {
            self.profile = self.timeline.block_str().to_string();
            if self.timeline.counts() {
                *FORWARD.lock().unwrap() = Some(self.profile.clone());
            }
        }
    }

    /// Returns whether this is the request's first progress report (written at once).
    fn on_prefill(&mut self, t: f64, done_tokens: u64) -> bool {
        let done_tokens = if let Some(l) = &mut self.lanes {
            self.phase = "prefill".into();
            let prev = l.cursors.insert(l.current, done_tokens).unwrap_or(0);
            self.prefill_done + done_tokens.saturating_sub(prev)
        } else {
            done_tokens
        };
        let first = !self.prefill_seen;
        self.prefill_seen = true;
        self.prefill_reporting = true;
        let prompt = self.prompt_tokens.unwrap_or(u64::MAX);
        let done = done_tokens.min(prompt).max(self.prompt_cached.min(prompt));
        self.prefill_done = done;
        if self.prefill_samples.is_empty() {
            self.prefill_samples
                .push_back((self.t_begin_s, self.prompt_cached.min(done)));
        }
        self.prefill_samples.push_back((t, done));
        while self.prefill_samples.len() > 2 && self.prefill_samples[1].0 <= t - 5.0 {
            self.prefill_samples.pop_front();
        }
        let (rt, rd) = self.prefill_samples[0];
        self.prefill_rate = if t - rt > 0.0 {
            Some(done.saturating_sub(rd) as f64 / (t - rt))
        } else {
            None
        };
        let run_dt = t - self.t_begin_s;
        self.prefill_rate_run = if run_dt > 0.0 {
            Some(done.saturating_sub(self.prompt_cached) as f64 / run_dt)
        } else {
            None
        };
        if self.profile_auto {
            // running prefill entry of the profile block: modelled bytes so far / time so far
            self.timeline.prefill_running(run_dt * 1e3);
            self.refresh_profile(t, "prefill");
        }
        first
    }

    fn on_first_token(&mut self, t: f64) {
        let mixed = self.lanes.as_ref().is_some_and(|l| l.joined);
        if let Some(p) = self.prompt_tokens.filter(|_| !mixed) {
            self.prefill_done = p;
            if let Some(ttft) = self.ttft_ms.filter(|&x| x > 0.0) {
                // the request's prefill rate: rows actually prefilled / time to first token
                let r = p.saturating_sub(self.prompt_cached) as f64 / (ttft / 1e3);
                self.prefill_rate_run = Some(r);
                self.prefill_rate = Some(r);
            }
        }
        self.prefill_samples.clear();
        self.t_prev_tokens = Some(t);
        self.t_launch_begin = None;
        self.t_launch_submitted = None;
        if self.profile_auto {
            let ms = if mixed { (t - self.t_begin_s) * 1e3 } else { self.ttft_ms.unwrap_or(0.0) };
            self.timeline.prefill_done(ms);
            self.refresh_profile(t, "decode");
            // the first decode launch replaces the prefill-only block at once
            self.timeline.invalidate();
        }
    }

    fn on_step(&mut self, t: f64) {
        let parts = live_profile::end_step();
        let traffic = self.cur_traffic.as_ref().map(|c| Arc::clone(&c.1));
        if let Some(tb) = self.t_launch_begin.take() {
            let ts = self.t_launch_submitted.take().unwrap_or(tb);
            let prev = self.t_prev_tokens;
            // For queue-ahead launches submitted before the previous launch landed on the host
            // (`tb < prev`), the device could not begin this launch until `prev`; clamping keeps
            // `dev_ms + gap_ms == wall_ms` and prevents pipelined steps from inflating `dev_ms`.
            let dev_start = prev.map_or(tb, |p| tb.max(p));
            let wait_start = prev.map_or(ts, |p| ts.max(p));
            self.timeline.add(LaunchSample {
                t_s: t,
                wall_ms: (t - prev.unwrap_or(tb)) * 1e3,
                dev_ms: ((t - dev_start) * 1e3).max(0.0),
                gap_ms: prev.map(|p| ((tb - p) * 1e3).max(0.0)),
                enqueue_us: (ts - tb) * 1e6,
                launch_us: (ts - tb) * 1e6,
                wait_ms: ((t - wait_start) * 1e3).max(0.0),
                marked: true,
                parts,
                traffic,
            });
            self.refresh_profile(t, "decode");
        } else if let Some(prev) = self.t_prev_tokens.filter(|_| traffic.is_some() || self.timeline.counts()) {
            // no launch marks: the token inter-arrival time is the only timing of this launch,
            // beside the parts its engine marked
            self.timeline.add(LaunchSample {
                t_s: t,
                wall_ms: (t - prev) * 1e3,
                dev_ms: 0.0,
                gap_ms: None,
                enqueue_us: 0.0,
                launch_us: 0.0,
                wait_ms: 0.0,
                marked: false,
                parts,
                traffic,
            });
            self.refresh_profile(t, "decode");
        }
        self.t_prev_tokens = Some(t);
    }

    fn on_end_request(&mut self, outcome: &str) {
        if self.timeline.counts() {
            // from here on the block is about the whole reply, not its last second
            self.timeline.finish();
            self.refresh_profile(self.origin.elapsed().as_secs_f64(), "decode");
        }
        self.outcome = outcome.to_string();
        self.t_launch_begin = None;
        self.t_launch_submitted = None;
        self.t_prev_tokens = None;
        self.prefill_samples.clear();
    }

    /// Position of the next token in the model's context: the prefill cursor while an engine
    /// that reports prefill progress is prefilling, `prompt + generated` otherwise.
    fn context_pos_now(&self, prompt: u64) -> u64 {
        if self.phase == "prefill" && self.prefill_reporting {
            self.prefill_done.max(self.prompt_cached).min(prompt)
        } else {
            self.lanes.as_ref().and_then(|l| l.context).unwrap_or(prompt + self.gen_tokens)
        }
    }

    /// Optional record fields beyond the base protocol (consumers ignore unknown fields).
    fn push_lifecycle_fields(&self, j: &mut String) {
        j.push_str(&format!(",\"request_seq\":{}", self.req_seq));
        if self.prefill_reporting && self.req_seq > 0 {
            let prompt = self.prompt_tokens.unwrap_or(0);
            let done = self.prefill_done.min(prompt);
            let eta = match (self.phase.as_str(), self.prefill_rate) {
                ("prefill", Some(r)) if r > 0.0 => Some(prompt.saturating_sub(done) as f64 / r),
                _ => None,
            };
            j.push_str(&format!(
                ",\"prefill_pos\":{done},\"prefill_tok_s\":{},\"prefill_tok_s_run\":{},\"prefill_eta_s\":{}",
                json_opt_f64(self.prefill_rate, 1),
                json_opt_f64(self.prefill_rate_run, 1),
                json_opt_f64(eta, 1),
            ));
        }
        if !self.outcome.is_empty() {
            j.push_str(",\"outcome\":");
            j.push_str(&json_quote(&self.outcome));
        }
    }

    /// One-line progress text for the card-lock holder file, when there is something to say.
    fn progress_text(&self) -> Option<String> {
        let prompt = self.prompt_tokens?;
        match self.phase.as_str() {
            "prefill" if self.prefill_reporting => {
                let done = self.prefill_done.min(prompt);
                let pct = if prompt > 0 {
                    100.0 * done as f64 / prompt as f64
                } else {
                    100.0
                };
                let mut s = format!("prefill {done}/{prompt} tok ({pct:.1}%)");
                if let Some(r) = self.prefill_rate.filter(|&r| r > 0.0) {
                    s.push_str(&format!(
                        ", {r:.0} tok/s, ETA {}",
                        fmt_eta(prompt.saturating_sub(done) as f64 / r)
                    ));
                }
                Some(s)
            }
            "prefill" => Some(format!("prefill {prompt} tok")),
            "decode" => {
                let mut s = format!("decode {} tok", self.gen_tokens);
                if let Some(r) = self.rate {
                    s.push_str(&format!(", {r:.1} tok/s"));
                }
                if let Some(tpl) = self.tok_per_launch.filter(|_| self.drafted > 0) {
                    s.push_str(&format!(", {tpl:.2} tok/launch"));
                }
                if let Some(a) = self.accept_rate {
                    s.push_str(&format!(", accept {:.0}%", 100.0 * a));
                }
                s.push_str(&format!(", ctx {}", self.context_pos_now(prompt)));
                Some(s)
            }
            "idle" if !self.outcome.is_empty() => {
                let mut s = format!(
                    "idle, last request {}: {} tok",
                    self.outcome, self.gen_tokens
                );
                if let Some(r) = self.rate_run {
                    s.push_str(&format!(" at {r:.1} tok/s"));
                }
                Some(s)
            }
            _ => None,
        }
    }
}

impl Drop for LiveReporter {
    fn drop(&mut self) {
        if let Some(s) = &self.shared {
            let (lk, cv) = &s.wake;
            lk.lock().unwrap().stop = true;
            cv.notify_all();
        }
        if let Some(handle) = self.heartbeat.take() {
            // the thread writes a waiting forced record before it ends
            let _ = handle.join();
        }
        if let Some(s) = &self.shared {
            s.has_writer.store(false, Ordering::Release);
        }
        if let Some(s) = self.shared.as_ref().filter(|s| s.write_files) {
            let _ = fs::remove_file(&s.path);
            let _ = fs::remove_file(&s.tmp_path);
            if let Some((path, tmp)) = &s.job_copy {
                let _ = fs::remove_file(path);
                let _ = fs::remove_file(tmp);
            }
            if let Some(shm) = &s.shm_path {
                let _ = fs::remove_file(shm);
            }
            // the holder record is the card-lock tool's: its release removes it, never an engine
            if let Some(ht) = &s.holder_tmp_path {
                let _ = fs::remove_file(ht);
            }
        }
    }
}

/// The live directory the environment names: `GAUDI_LIVE_DIR`, else
/// `<GAUDIUM_LIVE_ROOT>/.cardlock/live`, whether or not it exists and whatever `GAUDI_LIVE` says.
/// The card lock is found from this name, so turning the records off never turns the device-open
/// check off.
fn named_live_dir(get: &dyn Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    get("GAUDI_LIVE_DIR")
        .map(PathBuf::from)
        .or_else(|| get("GAUDIUM_LIVE_ROOT").map(|r| PathBuf::from(r).join(".cardlock").join("live")))
}

/// The directory the live records go to: the named live directory, if it exists; none with
/// `GAUDI_LIVE=0`. This decides the reporter alone, never the card lock.
fn live_dir_in(get: &dyn Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    if get("GAUDI_LIVE").as_deref() == Some(std::ffi::OsStr::new("0")) {
        return None;
    }
    named_live_dir(get).filter(|d| d.is_dir())
}

fn live_dir_from_env() -> Option<PathBuf> {
    live_dir_in(&|k| env::var_os(k))
}

/// The process's card-lock directory, the one rule both the reporter's note and the device-open
/// check use: none for a card-queue member (the queue writes the holder record and the server
/// waits for its own grant); otherwise `GAUDI_CARDLOCK_DIR`, else the parent of the named live
/// directory when that is named `live` (the lock tool's layout; the `live` directory itself need
/// not exist, and `GAUDI_LIVE=0` does not change the answer).
fn card_lock_dir_in(get: &dyn Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    if QUEUE_MEMBER.load(Ordering::Relaxed) {
        return None;
    }
    get("GAUDI_CARDLOCK_DIR")
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
        .or_else(|| {
            let dir = named_live_dir(get)?;
            (dir.file_name().and_then(|s| s.to_str()) == Some("live"))
                .then(|| dir.parent().filter(|p| p.is_dir()).map(Path::to_path_buf))
                .flatten()
        })
}

fn card_lock_dir_from_env() -> Option<PathBuf> {
    card_lock_dir_in(&|k| env::var_os(k))
}

/// The owner name this process was given (`GAUDI_CARD_OWNER`), if any.
fn given_owner() -> Option<String> {
    owner_in(&|k| env::var_os(k))
}

fn owner_in(get: &dyn Fn(&str) -> Option<OsString>) -> Option<String> {
    get("GAUDI_CARD_OWNER").and_then(|v| v.into_string().ok()).filter(|s| !s.is_empty())
}

/// The holder record as the lock directory holds it.
enum Holder {
    /// No record: the file is absent.
    Absent,
    /// A record that could not be read, or is not valid text; read lossily for the message.
    Unreadable(String),
    /// A record read cleanly, as written.
    Clean(String),
}

fn read_holder(path: &Path) -> Holder {
    match fs::read(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Holder::Absent,
        Err(e) => Holder::Unreadable(format!("owner=(unreadable: {e})\n")),
        Ok(bytes) => match String::from_utf8(bytes) {
            Ok(text) => Holder::Clean(text),
            Err(e) => Holder::Unreadable(String::from_utf8_lossy(e.as_bytes()).into_owned()),
        },
    }
}

/// The value of `key` in a record's `key=value` lines.
fn holder_get<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    text.lines().find_map(|l| l.strip_prefix(key).and_then(|r| r.strip_prefix('=')))
}

/// What the verified rules are asked about a record: (exists, the engine's own, STUCK).
fn holder_facts(h: &Holder, owner: Option<&str>) -> (bool, bool, bool) {
    let (exists, readable, text) = match h {
        Holder::Absent => (false, false, ""),
        Holder::Unreadable(t) => (true, false, t.as_str()),
        Holder::Clean(t) => (true, true, t.as_str()),
    };
    let matches = owner.is_some_and(|o| holder_get(text, "owner") == Some(o));
    let mine = crate::verified::live_holder_mine(readable, owner.is_some(), matches);
    let stuck = holder_get(text, "stuck").is_some_and(|v| !v.is_empty());
    (exists, mine, stuck)
}

/// Rewrites the `note` and `progress` lines of the card lock's holder record (what the dashboard
/// shows) when the verified rules let this engine: the record exists, is its own (read cleanly,
/// naming the owner the process was given) and is not STUCK. Every other line (`since`,
/// `lease_until`, the tool's own keys) stays byte for byte. It runs under the lock tool's meta
/// lock (`<dir>/.meta`, `flock`), so it never lands between the tool's read and write of the
/// record, and never re-creates a record the tool removed; when the meta lock is busy the next
/// write tries again.
fn note_holder(dir: &Path, holder: &Path, tmp: &Path, owner: Option<&str>, note: &str, progress: &str) {
    let Ok(meta) = fs::OpenOptions::new().write(true).open(dir.join(".meta")) else {
        return;
    };
    if meta.try_lock().is_err() {
        return;
    }
    let rec = read_holder(holder);
    let (exists, mine, stuck) = holder_facts(&rec, owner);
    if let (true, Holder::Clean(text)) = (crate::verified::live_holder_may_note(exists, mine, stuck), &rec) {
        let mut body = String::new();
        let (mut has_note, mut has_progress) = (false, false);
        for line in text.lines() {
            if line.starts_with("note=") {
                has_note = true;
                body.push_str(&format!("note={note}\n"));
            } else if line.starts_with("progress=") {
                has_progress = true;
                body.push_str(&format!("progress={progress}\n"));
            } else {
                body.push_str(line);
                body.push('\n');
            }
        }
        if !has_note {
            body.push_str(&format!("note={note}\n"));
        }
        if !has_progress {
            body.push_str(&format!("progress={progress}\n"));
        }
        if let Ok(mut f) = fs::File::create(tmp) {
            let ok = f.write_all(body.as_bytes()).is_ok();
            let _ = fs::set_permissions(tmp, fs::Permissions::from_mode(0o666));
            drop(f);
            if ok {
                let _ = fs::rename(tmp, holder);
            } else {
                let _ = fs::remove_file(tmp);
            }
        }
    }
    let _ = meta.unlock();
}

/// Why this engine must not open the card now, or `None` (the verified `live_lock_may_open`):
/// the card lock's holder record is not its own (another owner, no owner given, or a record
/// that cannot be read), or it is STUCK. A card-queue member (the server waits for its own
/// grant) and a process with no lock directory are never refused here.
pub fn card_lock_refusal() -> Option<String> {
    card_lock_refusal_in(&|k| env::var_os(k))
}

fn card_lock_refusal_in(get: &dyn Fn(&str) -> Option<OsString>) -> Option<String> {
    let dir = card_lock_dir_in(get)?;
    lock_refusal_in(&dir, owner_in(get).as_deref())
}

fn lock_refusal_in(dir: &Path, owner: Option<&str>) -> Option<String> {
    let rec = read_holder(&dir.join("holder"));
    let (exists, mine, stuck) = holder_facts(&rec, owner);
    if crate::verified::live_lock_may_open(exists, mine, stuck) {
        return None;
    }
    let text = match &rec {
        Holder::Absent => "",
        Holder::Unreadable(t) | Holder::Clean(t) => t.as_str(),
    };
    let holder = holder_get(text, "owner").unwrap_or("?");
    let note = holder_get(text, "note").unwrap_or("");
    let me = owner.unwrap_or("no owner (GAUDI_CARD_OWNER is not set)");
    let why = if stuck {
        "the card is marked STUCK: a person decides"
    } else if matches!(rec, Holder::Unreadable(_)) {
        "the holder record cannot be read cleanly"
    } else {
        "it is not this engine's"
    };
    Some(format!(
        "card lock: the card is held by {holder} ({note}); {why}. This engine runs as {me} and does not open the device (run it under `gaudi-card run`, or wait until the lock is free)"
    ))
}

fn read_hostname() -> Option<String> {
    fs::read_to_string("/proc/sys/kernel/hostname")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn read_proc_ram_gb() -> Option<[Option<f64>; 5]> {
    let text = fs::read_to_string("/proc/self/status").ok()?;
    let keys = ["VmRSS:", "RssAnon:", "RssFile:", "RssShmem:", "VmSwap:"];
    let mut vals = [None; 5];
    for line in text.lines() {
        for (i, key) in keys.iter().enumerate() {
            if let Some(rest) = line.strip_prefix(key) {
                if let Some(num_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = num_str.parse::<f64>() {
                        vals[i] = Some(kb * 1024.0 / 1e9);
                    }
                }
            }
        }
    }
    vals[0].map(|_| vals)
}

fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_opt_f64(v: Option<f64>, prec: usize) -> String {
    match v {
        Some(x) if x.is_finite() && x >= 0.0 => format!("{x:.prec$}"),
        _ => "null".to_string(),
    }
}

/// A status change is to reach the record. With a writer thread the caller only wakes it (a
/// forced change) or leaves the change to its next periodic write; without one the caller writes.
fn request_write(shared: &Shared, force: bool) {
    note_progress();
    if !shared.write_files {
        return;
    }
    match live_write_route(shared.has_writer.load(Ordering::Acquire), force) {
        LiveWrite::LwInline => flush(shared, force, false),
        LiveWrite::LwWake => {
            let (lk, cv) = &shared.wake;
            let mut w = lk.lock().unwrap();
            if !w.forced {
                w.forced = true;
                cv.notify_one();
            }
        }
        LiveWrite::LwDefer => {}
    }
}

/// The writer thread: a forced write as soon as one is asked for, else the 1-second heartbeat
/// write. A forced write that is still waiting when the reporter is dropped is written first.
fn writer_loop(shared: &Shared) {
    let (lk, cv) = &shared.wake;
    let mut w = lk.lock().unwrap();
    loop {
        if w.forced {
            w.forced = false;
            drop(w);
            flush(shared, true, false);
            w = lk.lock().unwrap();
            continue;
        }
        if w.stop {
            break;
        }
        let (guard, timeout) = cv.wait_timeout(w, Duration::from_secs(1)).unwrap();
        w = guard;
        if timeout.timed_out() && !w.forced && !w.stop {
            drop(w);
            flush(shared, false, true);
            w = lk.lock().unwrap();
        }
    }
}

fn flush(shared: &Shared, force: bool, heartbeat: bool) {
    if !shared.write_files {
        return;
    }
    let _wg = shared.write_lock.lock().unwrap();
    #[cfg(test)]
    {
        *shared.last_writer.lock().unwrap() = Some(thread::current().id());
    }
    let host_ram = read_proc_ram_gb();
    let wall_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    let now_unix = wall_s as u64;

    let (payload, holder_note, hbm_used_bytes) = {
        let mut st = shared.state.lock().unwrap();
        let t = st.origin.elapsed().as_secs_f64();
        if !force && !heartbeat && (t - st.last_write_s) < 1.0 {
            return;
        }
        if heartbeat && (t - st.last_write_s) < 0.5 {
            return;
        }
        st.last_write_s = t;

        let mut j = String::with_capacity(768);
        j.push_str("{\"schema\":1,\"engine\":");
        j.push_str(&json_quote(&st.engine));
        j.push_str(",\"engine_version\":");
        j.push_str(&json_quote(&st.version));
        j.push_str(",\"source\":");
        j.push_str(&json_quote(&st.source));
        j.push_str(",\"owner\":");
        j.push_str(&json_quote(&st.owner));
        j.push_str(&format!(
            ",\"pid\":{},\"ts\":{:.3},\"phase\":",
            st.pid, wall_s
        ));
        j.push_str(&json_quote(&st.phase));
        if let Some(p) = progress_at_s() {
            j.push_str(&format!(",\"progress_at\":{p:.3}"));
        }
        if let Some((since, what)) = oldest_busy() {
            j.push_str(&format!(",\"busy_since\":{since:.3},\"busy\":"));
            j.push_str(&json_quote(&what));
        }

        if !st.model.is_empty() {
            j.push_str(",\"model\":");
            j.push_str(&json_quote(&st.model));
        }
        if !st.method.is_empty() {
            j.push_str(",\"method\":");
            j.push_str(&json_quote(&st.method));
        }

        match st.prompt_tokens {
            Some(p) => j.push_str(&format!(",\"prompt_tokens\":{p}")),
            None => j.push_str(",\"prompt_tokens\":null"),
        }
        j.push_str(&format!(
            ",\"prompt_cached\":{},\"gen_tokens\":{}",
            st.prompt_cached, st.gen_tokens
        ));
        match st.prompt_tokens {
            Some(p) => j.push_str(&format!(",\"context_pos\":{}", st.context_pos_now(p))),
            None => j.push_str(",\"context_pos\":null"),
        }

        j.push_str(&format!(
            ",\"decode_tok_s\":{},\"decode_tok_s_run\":{},\"ttft_ms\":{}",
            json_opt_f64(st.rate, 2),
            json_opt_f64(st.rate_run, 2),
            json_opt_f64(st.ttft_ms, 1),
        ));
        j.push_str(&format!(
            ",\"tok_per_launch\":{},\"ms_per_launch\":{},\"accept_rate\":{}",
            json_opt_f64(st.tok_per_launch, 3),
            json_opt_f64(st.ms_per_launch, 2),
            json_opt_f64(st.accept_rate, 3),
        ));
        let running = if matches!(st.phase.as_str(), "prefill" | "decode") {
            st.lanes.as_ref().map_or(1, |l| l.running)
        } else { 0 };
        if let Some(l) = &st.lanes {
            j.push_str(&format!(",\"lane_session\":{}", l.joined));
        }
        j.push_str(&format!(",\"requests_running\":{running}"));
        st.push_lifecycle_fields(&mut j);

        if let Some(h) = st.hbm_gb {
            j.push_str(&format!(
                ",\"hbm\":{{\"weights_gb\":{},\"kv_gb\":{},\"state_gb\":{},\"scratch_gb\":{},\"other_gb\":{}}}",
                json_opt_f64(Some(h[0]), 3),
                json_opt_f64(Some(h[1]), 3),
                json_opt_f64(Some(h[2]), 3),
                json_opt_f64(Some(h[3]), 3),
                json_opt_f64(Some(h[4]), 3),
            ));
            if !st.hbm_detail.is_empty() {
                j.push_str(",\"hbm_detail\":");
                j.push_str(&st.hbm_detail);
            }
            if !st.hbm_kinds.is_empty() {
                j.push_str(",\"hbm_kinds\":");
                j.push_str(&st.hbm_kinds);
            }
        }
        if !st.sources.is_empty() {
            j.push_str(",\"sources\":");
            j.push_str(&st.sources);
        }
        if let Some(hr) = host_ram {
            j.push_str(&format!(
                ",\"host_ram\":{{\"rss_gb\":{},\"anon_gb\":{},\"file_gb\":{},\"shmem_gb\":{},\"swap_gb\":{},\"parts\":{{",
                json_opt_f64(hr[0], 3),
                json_opt_f64(hr[1], 3),
                json_opt_f64(hr[2], 3),
                json_opt_f64(hr[3], 3),
                json_opt_f64(hr[4], 3),
            ));
            let media = crate::hostmem::media_held();
            let media = (media > 0).then(|| ("pictures and clips of the requests", media as f64 / 1e9, false));
            let parts = st.host_parts.iter().map(|(k, &(gb, file_backed))| (k.as_str(), gb, file_backed));
            for (idx, (k, gb, file_backed)) in parts.chain(media).enumerate() {
                if idx > 0 {
                    j.push(',');
                }
                j.push_str(&format!(
                    "{}:{{\"gb\":{},\"file\":{}}}",
                    json_quote(k),
                    json_opt_f64(Some(gb), 3),
                    if file_backed { "true" } else { "false" }
                ));
            }
            j.push_str("}}");
        }
        if !st.profile.is_empty() {
            j.push_str(",\"profile\":");
            j.push_str(&st.profile);
        }
        j.push_str(",\"notes\":");
        j.push_str(&json_quote(&st.notes));
        j.push_str("}\n");

        let model_label = if st.model.is_empty() {
            st.engine.as_str()
        } else {
            st.model.as_str()
        };
        let note_line = if st.notes.is_empty() {
            format!("{model_label} ({})", st.phase)
        } else {
            format!("{model_label} ({}: {})", st.phase, st.notes)
        };
        let progress_line = if st.notes.is_empty() {
            st.phase.clone()
        } else {
            format!("{}: {}", st.phase, st.notes)
        };
        let progress_line = st.progress_text().unwrap_or(progress_line);
        let holder = shared.holder_path.is_some().then(|| {
            (
                note_line.replace('\n', " "),
                progress_line.replace('\n', " "),
            )
        });

        (j, holder, st.hbm_used_bytes)
    };

    // Publish the machine copy first, even when the optional job destination fails.
    let publish = |path: &Path, tmp: &Path| {
        if let Ok(mut f) = fs::File::create_new(tmp) {
            let _ = f.set_permissions(fs::Permissions::from_mode(0o666));
            if f.write_all(payload.as_bytes()).is_err() || fs::rename(tmp, path).is_err() {
                let _ = fs::remove_file(tmp);
            }
        }
    };
    publish(&shared.path, &shared.tmp_path);
    if let Some((path, tmp)) = &shared.job_copy {
        publish(path, tmp);
    }

    if let (Some(dir), Some(hp), Some(ht), Some((note, progress))) = (
        &shared.lock_dir,
        &shared.holder_path,
        &shared.holder_tmp_path,
        holder_note,
    ) {
        note_holder(dir, hp, ht, shared.card_owner.as_deref(), &note, &progress);
    }

    if let (Some(shm_path), Some(used_bytes)) = (&shared.shm_path, hbm_used_bytes) {
        let mut shm_buf = [0u8; 24];
        shm_buf[0..8].copy_from_slice(&1u64.to_ne_bytes());
        shm_buf[8..16].copy_from_slice(&now_unix.to_ne_bytes());
        shm_buf[16..24].copy_from_slice(&used_bytes.to_ne_bytes());
        if let Ok(mut f) = fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(shm_path)
        {
            let _ = f.write_all(&shm_buf);
            let _ = fs::set_permissions(shm_path, fs::Permissions::from_mode(0o644));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json;

    #[test]
    fn writes_schema_v1_json_and_unlinks_on_drop() {
        let root = env::temp_dir().join(format!("gaudium_live_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let dir = root.join("live");
        fs::create_dir_all(&dir).unwrap();
        let holder_path = root.join("holder");
        let log_path = root.join("log");
        let last_release_path = root.join("last_release");
        hold(&root, OWNER);

        let record_path;
        {
            let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), false);
            assert!(rep.is_enabled());
            record_path = rep.path().unwrap().to_path_buf();
            assert!(record_path.exists());

            rep.set_model("Qwen3.8-27B");
            rep.set_hbm_bytes(
                50_000_000_000,
                500_000_000,
                100_000_000,
                400_000_000,
                256_000_000,
            );
            rep.set_hbm_detail("{\"other_gb\":{\"workspace\":0.256}}");
            rep.set_hbm_kinds("{\"weights_gb\":{\"target\":[[\"W_up\",30.5,64]]}}");
            rep.begin_request(39, "K=0 BF16", "code");
            rep.first_token(Some(35.2), 1);
            thread::sleep(Duration::from_millis(5));
            rep.step(1, 0, 0);
            rep.end_request();

            let raw = fs::read_to_string(&record_path).unwrap();
            let v = json::parse_json(&raw).expect("valid JSON output");
            assert_eq!(v.get("schema").and_then(|x| x.as_u64()), Some(1));
            assert_eq!(
                v.get("engine").and_then(|x| x.as_str()),
                Some("gaudium-rust")
            );
            assert_eq!(v.get("model").and_then(|x| x.as_str()), Some("Qwen3.8-27B"));
            assert_eq!(v.get("method").and_then(|x| x.as_str()), Some("K=0 BF16"));
            assert_eq!(v.get("phase").and_then(|x| x.as_str()), Some("idle"));
            assert_eq!(v.get("prompt_tokens").and_then(|x| x.as_u64()), Some(39));
            assert_eq!(
                v.get("hbm_detail")
                    .and_then(|d| d.get("other_gb"))
                    .and_then(|o| o.get("workspace"))
                    .and_then(|x| x.as_f64()),
                Some(0.256)
            );
            let kinds = v
                .get("hbm_kinds")
                .and_then(|d| d.get("weights_gb"))
                .and_then(|o| o.get("target"))
                .and_then(|a| a.as_array())
                .expect("hbm_kinds is written beside hbm_detail");
            assert_eq!(kinds[0].as_array().unwrap()[0].as_str(), Some("W_up"));
            assert_eq!(v.get("gen_tokens").and_then(|x| x.as_u64()), Some(2));
            assert_eq!(v.get("context_pos").and_then(|x| x.as_u64()), Some(41));
            let hbm = v.get("hbm").expect("hbm object present");
            assert!((hbm.get("weights_gb").unwrap().as_f64().unwrap() - 50.0).abs() < 1e-3);
            assert!((hbm.get("kv_gb").unwrap().as_f64().unwrap() - 0.5).abs() < 1e-3);

            // the job's own record gets the engine's note; the tool's keys stay as they were
            let holder_txt = fs::read_to_string(&holder_path).unwrap();
            assert!(holder_txt.contains(&format!("owner={OWNER}\n")));
            assert!(holder_txt.contains("note=Qwen3.8-27B"), "{holder_txt}");
            assert!(holder_txt.contains("since=1\nlease_until=2\n"), "{holder_txt}");
        }

        assert!(
            !record_path.exists(),
            "live status file must be unlinked on drop"
        );
        // the lock is the tool's: an engine that ends leaves the record, the stamp and the log alone
        assert!(holder_path.exists(), "the holder record stays when the engine ends");
        assert!(!last_release_path.exists());
        assert!(!log_path.exists(), "an engine writes no lock log line");
        let _ = fs::remove_dir_all(&root);
    }

    fn read_record(path: &Path) -> json::JsonValue {
        json::parse_json(&fs::read_to_string(path).unwrap()).expect("valid JSON record")
    }

    #[test]
    fn model_load_reuses_the_opening_writer_through_device_release() {
        use crate::synapse::device::tests::{mock_api, mock_device};
        let dir = env::temp_dir().join(format!("gaudium_open_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let mut dev = mock_device(mock_api(), 0);
        dev.live = Arc::new(LiveReporter::in_dir(&dir, "gaudium-rust", "test", "engine", false));
        dev.live.set_phase("loading", "opening device");
        let path = dev.live.path().unwrap().to_owned();
        let record = read_record(&path);
        assert_eq!(record.get("notes").unwrap().as_str(), Some("opening device"));
        let model = LiveReporter::for_device(Some(&dev), Path::new("models/example"));
        assert!(Arc::ptr_eq(&dev.live, &model));
        assert_eq!(read_record(&path).get("model").unwrap().as_str(), Some("example"));
        drop(model);
        assert!(path.is_file());
        drop(dev);
        assert!(!path.exists());
        fs::remove_dir(dir).unwrap();
    }

    /// (other tests of this process may hold some too)
    #[test]
    fn the_record_names_what_pictures_take_of_the_hosts_memory() {
        let dir = env::temp_dir().join(format!("gaudium_media_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let live = LiveReporter::in_dir(&dir, "gaudium-rust", "test", "engine", false);
        let mut held = crate::hostmem::MediaHeld::default();
        held.set(1 << 20);
        held.set(3_000_000_000);
        assert!(crate::hostmem::media_held() >= 3_000_000_000);
        live.set_phase("loading", "a picture");
        flush(live.shared.as_ref().unwrap(), true, false);
        let r = read_record(live.path().unwrap());
        let part = r.get("host_ram").unwrap().get("parts").unwrap().get("pictures and clips of the requests").unwrap();
        assert!(part.get("gb").unwrap().as_f64().unwrap() >= 3.0);
        drop((held, live));
        fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn device_owner_reports_completed_weight_chunks_and_retires_its_record() {
        let dir = env::temp_dir().join(format!("gaudium_upload_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let live = LiveReporter::in_dir(&dir, "gaudium-rust", "test", "engine", false);
        let path = live.path().unwrap().to_owned();
        live.set_phase("loading", "opening Direct-SCAL");
        let mut progress = live.weight_upload();
        progress.completed(0);
        progress.completed((1 << 30) - 1);
        let r = read_record(&path);
        assert_eq!(r.get("source").unwrap().as_str(), Some("engine"));
        assert_eq!(r.get("pid").unwrap().as_f64(), Some(std::process::id() as f64));
        assert_eq!(r.get("notes").unwrap().as_str(), Some("opening Direct-SCAL"));
        progress.completed(1);
        let r = read_record(&path);
        assert_eq!(r.get("phase").unwrap().as_str(), Some("loading"));
        assert_eq!(r.get("notes").unwrap().as_str(), Some("uploaded 1 GiB of weights"));
        progress.completed_through((1 << 30) - 1);
        assert_eq!(progress.confirmed_bytes(), 1 << 30);
        progress.completed(2 << 30);
        let r = read_record(&path);
        assert_eq!(r.get("notes").unwrap().as_str(), Some("uploaded 3 GiB of weights"));
        drop(live);
        assert!(!path.exists());
        fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn record_carries_progress_and_the_oldest_running_operation() {
        let root = env::temp_dir().join(format!("gaudium_live_progress_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let dir = root.join("live");
        fs::create_dir_all(&dir).unwrap();
        let rep = LiveReporter::in_dir(&dir, "gaudium-rust", "v0.1", "engine", false);
        let path = rep.path().unwrap().to_path_buf();
        let f = |v: &json::JsonValue, k: &str| v.get(k).and_then(|x| x.as_f64());
        let st = |v: &json::JsonValue, k: &str| {
            v.get(k).and_then(|x| x.as_str()).map(str::to_string)
        };

        // a new reporter's first record already has the field
        let p0 = f(&read_record(&path), "progress_at").expect("progress_at from the start");
        let now = wall_now_s();
        assert!(p0 <= now + 1.0 && p0 > now - 60.0, "progress_at {p0} is wall-clock seconds");

        // a status change moves it forward
        thread::sleep(Duration::from_millis(20));
        rep.set_phase("loading", "compiling recipes");
        let p1 = f(&read_record(&path), "progress_at").unwrap();
        assert!(p1 > p0, "a phase change is progress ({p1} > {p0})");

        // while operations run, the record names the oldest one; its end is progress
        let hook_hits = Arc::new(AtomicU64::new(0));
        let hook_hits_c = Arc::clone(&hook_hits);
        set_busy_on_change(Some(Arc::new(move || {
            hook_hits_c.fetch_add(1, Ordering::Relaxed);
        })));
        let outer = busy("compile recipe g_live_test_outer");
        assert_eq!(current_busy().map(|(_, w)| w).as_deref(), Some("compile recipe g_live_test_outer"));
        thread::sleep(Duration::from_millis(20));
        let inner = busy("compile recipe g_live_test_inner");
        rep.set_notes("x"); // no write of its own: the next forced write shows the busy fields
        rep.set_model("m");
        let v = read_record(&path);
        let since = f(&v, "busy_since").expect("busy_since while an operation runs");
        assert_eq!(
            st(&v, "busy").as_deref(),
            Some("compile recipe g_live_test_outer"),
            "the oldest operation is shown"
        );
        drop(outer);
        assert_eq!(current_busy().map(|(_, w)| w).as_deref(), Some("compile recipe g_live_test_inner"));
        rep.set_model("m");
        let v = read_record(&path);
        assert_eq!(st(&v, "busy").as_deref(), Some("compile recipe g_live_test_inner"));
        assert!(f(&v, "busy_since").unwrap() > since);
        let before_end = f(&v, "progress_at").unwrap();
        thread::sleep(Duration::from_millis(20));
        drop(inner);
        assert!(current_busy().is_none());
        set_busy_on_change(None);
        assert!(hook_hits.load(Ordering::Relaxed) >= 4, "busy hook fires on start and drop");
        rep.set_model("m");
        let v = read_record(&path);
        assert!(v.get("busy_since").is_none() && v.get("busy").is_none(), "nothing runs");
        assert!(f(&v, "progress_at").unwrap() > before_end, "an operation's end is progress");

        // every decode launch is progress, also when no record write is due
        thread::sleep(Duration::from_millis(20));
        let t_step = wall_now_s() - 0.002;
        rep.step(1, 0, 0);
        assert!(progress_at_s().unwrap() >= t_step, "a decode launch is progress");
        let _ = fs::remove_dir_all(&root);
    }

    /// The owner the tests' reporters are given (passed explicitly: the tests read no
    /// GAUDI_CARD_OWNER or GAUDI_CARDLOCK_DIR, so they never touch a real card lock).
    const OWNER: &str = "dev/test";

    /// The lock tool's files as its grant leaves them: the meta lock file and a holder record.
    fn hold(root: &Path, owner: &str) {
        fs::write(root.join(".meta"), "").unwrap();
        fs::write(
            root.join("holder"),
            format!("owner={owner}\nwhere=host\npid=1\nsince=1\nlease_until=2\nnote=granted\nlane=normal\n"),
        )
        .unwrap();
    }

    fn lock_root(name: &str) -> (PathBuf, PathBuf) {
        let root = env::temp_dir().join(format!("gaudium_live_{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let dir = root.join("live");
        fs::create_dir_all(&dir).unwrap();
        (root, dir)
    }

    // the card lock held by another job: a second engine's reporter (another owner) neither
    // notes in its record nor removes it, writes no lock log line, and its engine may not open
    // the device; the job's own engine may
    #[test]
    fn a_holder_record_of_another_owner_is_left_alone_and_refuses_the_device() {
        let (root, dir) = lock_root("foreign");
        hold(&root, "dev/first");
        let before = fs::read_to_string(root.join("holder")).unwrap();
        {
            let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), true);
            rep.set_model("Qwen3.8-27B");
            rep.set_phase("loading", "opening device");
            assert_eq!(fs::read_to_string(root.join("holder")).unwrap(), before);
            let why = lock_refusal_in(&root, Some(OWNER)).expect("another owner holds the card");
            assert!(why.contains("dev/first"), "{why}");
            assert_eq!(lock_refusal_in(&root, Some("dev/first")), None);
        }
        assert_eq!(fs::read_to_string(root.join("holder")).unwrap(), before);
        assert!(!root.join("log").exists() && !root.join("last_release").exists());
        let _ = fs::remove_dir_all(&root);
    }

    // two reporters of one owner: the first to end leaves the record for the other
    #[test]
    fn an_engine_that_ends_leaves_the_record_to_the_lock() {
        let (root, dir) = lock_root("two");
        hold(&root, OWNER);
        let a = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), false);
        {
            let b = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), false);
            b.set_model("Qwen3-8B");
        }
        assert!(root.join("holder").exists());
        a.set_model("Qwen3.8-27B");
        assert!(fs::read_to_string(root.join("holder")).unwrap().contains("note=Qwen3.8-27B"));
        drop(a);
        assert!(root.join("holder").exists());
        let _ = fs::remove_dir_all(&root);
    }

    // no record: the reporter never creates one, and the device may open (the tool logs an
    // unlocked open); a STUCK record of its own owner is the tool's alone
    #[test]
    fn a_missing_or_stuck_record_is_never_written() {
        let (root, dir) = lock_root("stuck");
        fs::write(root.join(".meta"), "").unwrap();
        {
            let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), false);
            rep.set_model("Qwen3.8-27B");
        }
        assert!(!root.join("holder").exists());
        assert_eq!(lock_refusal_in(&root, Some(OWNER)), None);
        hold(&root, OWNER);
        let stuck = format!("{}stuck=1\nprogress=STUCK: a person decides\n", fs::read_to_string(root.join("holder")).unwrap());
        fs::write(root.join("holder"), &stuck).unwrap();
        {
            let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), false);
            rep.set_model("Qwen3.8-27B");
        }
        assert_eq!(fs::read_to_string(root.join("holder")).unwrap(), stuck);
        let _ = fs::remove_dir_all(&root);
    }

    // a record that exists but is not valid text (the tool cuts a STUCK reason's command lines at
    // 160 bytes, which can split a character) is nobody's own: the open is refused whoever the
    // owner is, and it is never rewritten
    #[test]
    fn a_damaged_record_refuses_the_open_and_is_never_noted() {
        let (root, dir) = lock_root("damaged");
        hold(&root, OWNER);
        let mut bytes = fs::read(root.join("holder")).unwrap();
        bytes.extend_from_slice(b"stuck_reason=pid 7: gaudium \xe2\x82\n");
        fs::write(root.join("holder"), &bytes).unwrap();
        assert!(lock_refusal_in(&root, Some(OWNER)).unwrap().contains("cannot be read cleanly"));
        assert!(lock_refusal_in(&root, Some("dev/other")).is_some());
        {
            let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), false);
            rep.set_model("Qwen3.8-27B");
        }
        assert_eq!(fs::read(root.join("holder")).unwrap(), bytes);
        let _ = fs::remove_dir_all(&root);
    }

    // the engine's own record marked STUCK: the device stays closed until a person has looked
    #[test]
    fn an_own_stuck_record_refuses_the_open() {
        let (root, _dir) = lock_root("ownstuck");
        hold(&root, OWNER);
        assert_eq!(lock_refusal_in(&root, Some(OWNER)), None);
        let mut h = fs::read_to_string(root.join("holder")).unwrap();
        h.push_str("stuck=1\n");
        fs::write(root.join("holder"), h).unwrap();
        assert!(lock_refusal_in(&root, Some(OWNER)).unwrap().contains("STUCK"));
        let _ = fs::remove_dir_all(&root);
    }

    // a process that was given no owner name matches no record, not even one under the default
    // name the live record shows: it never notes, and any record refuses its open
    #[test]
    fn a_process_without_an_owner_owns_no_record() {
        let (root, dir) = lock_root("noowner");
        fs::write(root.join(".meta"), "").unwrap();
        assert_eq!(lock_refusal_in(&root, None), None, "no record: nothing to refuse");
        hold(&root, OWNER);
        let before = fs::read_to_string(root.join("holder")).unwrap();
        assert!(lock_refusal_in(&root, None).is_some());
        {
            let rep = LiveReporter::in_dir_as(&dir, &root, None, false);
            rep.set_model("Qwen3.8-27B");
        }
        assert_eq!(fs::read_to_string(root.join("holder")).unwrap(), before);
        let _ = fs::remove_dir_all(&root);
    }

    // turning the live records off (GAUDI_LIVE=0, or a GAUDI_LIVE_DIR that does not exist) turns
    // the reporter off, never the device-open check: the lock directory is still found from the
    // named live directory, and another owner's record still refuses the open
    #[test]
    fn records_off_still_check_the_card_lock() {
        let (root, dir) = lock_root("recoff");
        hold(&root, "dev/first");
        let live = dir.clone().into_os_string();
        let env_of = |live_off: bool, owner: &'static str| {
            let live = live.clone();
            move |k: &str| match k {
                "GAUDI_LIVE" if live_off => Some(OsString::from("0")),
                "GAUDI_LIVE_DIR" => Some(live.clone()),
                "GAUDI_CARD_OWNER" => Some(OsString::from(owner)),
                _ => None,
            }
        };

        // GAUDI_LIVE=0: no records, the lock still checked
        let off = env_of(true, "dev/second");
        assert_eq!(live_dir_in(&off), None, "GAUDI_LIVE=0 turns the records off");
        assert_eq!(card_lock_dir_in(&off), Some(root.clone()));
        let why = card_lock_refusal_in(&off).expect("another owner's record refuses the open");
        assert!(why.contains("dev/first"), "{why}");
        assert_eq!(card_lock_refusal_in(&env_of(true, "dev/first")), None, "the record's owner opens");

        // a live directory that does not exist: no records, the lock still checked
        fs::remove_dir_all(&dir).unwrap();
        let gone = env_of(false, "dev/second");
        assert_eq!(live_dir_in(&gone), None, "a missing live directory turns the records off");
        assert_eq!(card_lock_dir_in(&gone), Some(root.clone()));
        assert!(card_lock_refusal_in(&gone).is_some());
        assert_eq!(card_lock_refusal_in(&env_of(false, "dev/first")), None);

        // no lock directory named at all: nothing to check
        assert_eq!(card_lock_refusal_in(&|_: &str| None), None);
        let _ = fs::remove_dir_all(&root);
    }

    // every line the note does not own stays as written, a line without '=' too
    #[test]
    fn the_note_keeps_every_other_line() {
        let (root, dir) = lock_root("lines");
        hold(&root, OWNER);
        let mut h = fs::read_to_string(root.join("holder")).unwrap();
        h.push_str("a continued value\nbeat=17\n");
        fs::write(root.join("holder"), &h).unwrap();
        {
            let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), false);
            rep.set_model("Qwen3.8-27B");
        }
        let after = fs::read_to_string(root.join("holder")).unwrap();
        let kept = |t: &str| t.lines().filter(|l| !l.starts_with("note=") && !l.starts_with("progress=")).map(str::to_string).collect::<Vec<_>>();
        assert_eq!(kept(&after), kept(&h));
        assert!(after.contains("note=Qwen3.8-27B"));
        let _ = fs::remove_dir_all(&root);
    }

    // the note waits for the tool's meta lock and is never written without it (or without the
    // tool's files: no meta lock file, no note)
    #[test]
    fn the_note_is_written_only_under_the_tools_meta_lock() {
        let (root, dir) = lock_root("meta");
        hold(&root, OWNER);
        let before = fs::read_to_string(root.join("holder")).unwrap();
        let meta = fs::OpenOptions::new().write(true).open(root.join(".meta")).unwrap();
        meta.lock().unwrap();
        {
            let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), false);
            rep.set_model("Qwen3.8-27B");
            assert_eq!(fs::read_to_string(root.join("holder")).unwrap(), before);
            meta.unlock().unwrap();
            rep.set_model("Qwen3-8B");
            assert!(fs::read_to_string(root.join("holder")).unwrap().contains("note=Qwen3-8B"));
        }
        fs::remove_file(root.join(".meta")).unwrap();
        hold(&root, OWNER);
        fs::remove_file(root.join(".meta")).unwrap();
        let before = fs::read_to_string(root.join("holder")).unwrap();
        {
            let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), false);
            rep.set_model("Qwen3.8-27B");
        }
        assert_eq!(fs::read_to_string(root.join("holder")).unwrap(), before);
        let _ = fs::remove_dir_all(&root);
    }

    fn holder_progress(root: &Path) -> String {
        fs::read_to_string(root.join("holder"))
            .unwrap()
            .lines()
            .find_map(|l| l.strip_prefix("progress=").map(str::to_string))
            .unwrap_or_default()
    }

    fn tiny_traffic(bytes: f64) -> Traffic {
        let mut tr = Traffic::default();
        tr.bytes[0][0] = bytes * 0.75;
        tr.bytes[2][0] = bytes * 0.25;
        tr.read = bytes;
        tr.flops[0] = 1e9;
        tr.nodes = 2;
        tr
    }

    /// Rewinds the once-per-second write gate so the next non-forced write goes out.
    fn open_write_gate(rep: &LiveReporter) {
        let mut st = rep.shared.as_ref().unwrap().state.lock().unwrap();
        st.last_write_s = -1e9;
        st.timeline.invalidate();
    }

    #[test]
    fn device_destination_survives_job_overrides_and_missing_environment() {
        // Isolate real environment changes from all other tests. Neither directory
        // is the system link, even on a configured test host.
        let root = env::temp_dir().join(format!("gaudium_dest_{}", std::process::id()));
        let site = root.join("site");
        let job = root.join("job");
        fs::create_dir_all(&site).unwrap();
        fs::create_dir_all(&job).unwrap();
        for (live, tag) in [("1", "override"), ("0", ".hidden"), ("", "")] {
            let mut cmd = std::process::Command::new(env::current_exe().unwrap());
            cmd.args(["--ignored", "--exact", "live_report::tests::device_child"])
                .current_dir(&root).env_remove("GAUDIUM_LIVE_ROOT")
                .env_remove("GAUDI_LIVE").env_remove("GAUDI_LIVE_DIR").env_remove("GAUDI_LIVE_TAG");
            if !live.is_empty() {
                cmd.env("GAUDI_LIVE_DIR", &job).env("GAUDI_LIVE", live).env("GAUDI_LIVE_TAG", tag);
            }
            let output = cmd.output().unwrap();
            assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stdout));
            assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
            assert_eq!(fs::read_dir(&site).unwrap().count(), 0);
            assert_eq!(fs::read_dir(&job).unwrap().count(), 0);
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    #[ignore = "invoked in a subprocess with private destination directories"]
    fn device_child() {
        if !Path::new("site").is_dir() || !Path::new("job").is_dir() { return; }
        assert!(!LiveReporter::for_device(None, Path::new("test")).is_enabled());
        let rep = LiveReporter::device_in(Path::new("site"), live_dir_from_env(), false);
        rep.set_model("example");
        let path = rep.path().unwrap();
        assert!(!path.file_name().unwrap().to_string_lossy().starts_with('.'));
        assert_eq!(read_record(path).get("model").unwrap().as_str(), Some("example"));
        let copy = Path::new("job").join(path.file_name().unwrap());
        assert_eq!(copy.exists(), env::var("GAUDI_LIVE").as_deref() == Ok("1"));
        if copy.exists() { assert_eq!(fs::read(path).unwrap(), fs::read(copy).unwrap()); }
    }

    #[test]
    fn joining_lanes_keep_decode_samples_count_all_first_tokens_and_model_the_batch() {
        use crate::engine::LaneView;
        let root = env::temp_dir().join(format!("gaudium_lanes_{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let rep = LiveReporter::in_dir(&root, "engine", "test", "engine", false);
        let mut view = vec![LaneView::default(); 4];
        for i in 0..4 {
            view[i] = LaneView { state: "prefill", busy: true, prompt_tokens: 32, ..Default::default() };
            rep.lane_view(&view);
            rep.begin_lane(i, 32, "draft K=3", i == 0);
            thread::sleep(Duration::from_millis(2));
            rep.prefill_tile(32, 1, 9, || tiny_traffic(1e6));
            rep.lane_first(5.0);
            view[i].state = "decode";
            view[i].generated = 1;
            rep.lane_view(&view);
            thread::sleep(Duration::from_millis(2));
            let n = (i + 1) as u64;
            rep.step_with(2*n, 3*n, n, lane_key(&n), || tiny_traffic(2e6));
            for v in &mut view[..=i] { v.generated += 2; }
            rep.lane_view(&view);
        }
        flush(rep.shared.as_ref().unwrap(), true, false);
        let v = read_record(rep.path().unwrap());
        let val = |k: &str| v.get(k).and_then(|x| x.as_u64()).unwrap();
        assert_eq!((val("requests_running"), val("gen_tokens"), val("context_pos")), (4, 24, 41));
        assert_eq!(v.get("tok_per_launch").unwrap().as_f64(), Some(5.0));
        assert_eq!(v.get("accept_rate").unwrap().as_f64(), Some(0.333));
        let pr = v.get("profile").unwrap();
        assert!(pr.get("hbm").unwrap().get("gbps").unwrap().as_f64().unwrap() > 0.0);
        assert_eq!(pr.get("prefill").unwrap().get("launches").unwrap().as_u64(), Some(1));
        drop(rep);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn interleaved_prompt_cursors_charge_each_lane_once() {
        let rep = LiveReporter::in_memory("engine", "test", "engine");
        rep.begin_lane(0, 32, "greedy", true);
        rep.prefill_progress(8);
        rep.begin_lane(1, 16, "greedy", false);
        rep.prefill_progress(8);
        rep.select_prefill_lane(0);
        rep.prefill_progress(24);
        rep.prefill_progress(24);
        assert_eq!(rep.shared.as_ref().unwrap().state.lock().unwrap().prefill_done, 32);
        rep.select_prefill_lane(1);
        rep.prefill_progress(16);
        rep.lane_first(7.0);
        rep.select_prefill_lane(0);
        rep.prefill_progress(32);
        rep.lane_first(9.0);
        let st = rep.shared.as_ref().unwrap().state.lock().unwrap();
        assert_eq!((st.prompt_tokens, st.prefill_done), (Some(48), 48));
        assert_eq!((st.gen_tokens, st.first_n, st.ttft_ms), (2, 2, Some(9.0)));
    }

    #[test]
    fn request_lifecycle_reports_prefill_progress_decode_rates_and_idle() {
        let root = env::temp_dir().join(format!("gaudium_live_lifecycle_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let dir = root.join("live");
        fs::create_dir_all(&dir).unwrap();
        hold(&root, OWNER);
        let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), false);
        let path = rep.path().unwrap().to_path_buf();
        let u = |v: &json::JsonValue, k: &str| v.get(k).and_then(|x| x.as_u64());
        let f = |v: &json::JsonValue, k: &str| v.get(k).and_then(|x| x.as_f64());
        let st =
            |v: &json::JsonValue, k: &str| v.get(k).and_then(|x| x.as_str()).map(str::to_string);

        // ---- load -> idle
        rep.set_model("Qwen3-8B");
        rep.set_phase("loading", "uploading weights to HBM");
        assert_eq!(st(&read_record(&path), "phase").as_deref(), Some("loading"));
        rep.set_phase("idle", "ready");
        let v = read_record(&path);
        assert_eq!(st(&v, "phase").as_deref(), Some("idle"));
        assert_eq!(u(&v, "requests_running"), Some(0));
        assert_eq!(u(&v, "request_seq"), Some(0));
        assert!(
            v.get("prefill_pos").is_none(),
            "no prefill fields before a request"
        );

        // ---- request 1: prefill of 1000 tokens in tiles of 256
        rep.begin_request(1000, "K=0 BF16 greedy", "");
        let v = read_record(&path);
        assert_eq!(st(&v, "phase").as_deref(), Some("prefill"));
        assert_eq!(u(&v, "request_seq"), Some(1));
        assert_eq!(u(&v, "gen_tokens"), Some(0));
        assert_eq!(
            st(&v, "notes").as_deref(),
            Some(""),
            "the load status note is not the request's note"
        );
        assert!(v.get("profile").is_none());

        let mut builds = 0u32;
        for done in [256u64, 512, 768, 1000] {
            thread::sleep(Duration::from_millis(4));
            open_write_gate(&rep);
            rep.prefill_tile(done, 37, (256 << 16) | 1, || {
                builds += 1;
                tiny_traffic(1e9)
            });
            let v = read_record(&path);
            assert_eq!(st(&v, "phase").as_deref(), Some("prefill"));
            assert_eq!(u(&v, "prefill_pos"), Some(done));
            assert_eq!(
                u(&v, "context_pos"),
                Some(done),
                "context follows the prefill cursor"
            );
            assert_eq!(u(&v, "prompt_tokens"), Some(1000));
            let run = f(&v, "prefill_tok_s_run").expect("running prefill rate");
            let win = f(&v, "prefill_tok_s").expect("windowed prefill rate");
            assert!(run > 0.0 && win > 0.0);
            assert!(v.get("decode_tok_s").unwrap().as_f64().is_none());
            assert!(v.get("ttft_ms").unwrap().as_f64().is_none());
            if done < 1000 {
                assert!(f(&v, "prefill_eta_s").is_some(), "an ETA while prefilling");
            }
            let pf = v
                .get("profile")
                .and_then(|p| p.get("prefill"))
                .expect("running entry");
            assert!(f(pf, "gb").unwrap() >= 1.0 && f(pf, "gbps").unwrap() > 0.0);
            let win = pf.get("hbm").expect("the prefill window from the first tile on");
            assert!(f(win, "gbps").unwrap() > 0.0 && f(win, "window_ms").unwrap() > 0.0);
            assert!(f(win, "peak_gbps").is_some());
            assert!(v.get("profile").unwrap().get("busy_pct").is_none());
        }
        assert_eq!(builds, 1, "the tile byte model is built once per key");
        let p = holder_progress(&root);
        assert!(
            p.starts_with("prefill 1000/1000 tok (100.0%)"),
            "progress line: {p}"
        );

        // ---- first token: prefill -> decode
        rep.first_token(Some(500.0), 1);
        let v = read_record(&path);
        assert_eq!(st(&v, "phase").as_deref(), Some("decode"));
        assert_eq!(f(&v, "ttft_ms"), Some(500.0));
        assert_eq!(u(&v, "gen_tokens"), Some(1));
        assert_eq!(u(&v, "context_pos"), Some(1001));
        assert_eq!(
            f(&v, "prefill_tok_s_run"),
            Some(2000.0),
            "1000 tokens / 0.5 s"
        );
        assert!(v.get("prefill_eta_s").unwrap().as_f64().is_none());
        let pf = v
            .get("profile")
            .and_then(|p| p.get("prefill"))
            .expect("prefill entry");
        assert_eq!(u(pf, "launches"), Some(4 * 37));
        assert_eq!(f(pf, "gb"), Some(4.0));
        assert_eq!(f(pf, "gbps"), Some(8.0));

        // ---- decode: 40 greedy launches
        let mut step_builds = 0u32;
        for _ in 0..40 {
            rep.launch_begin_with(1, || {
                step_builds += 1;
                tiny_traffic(2e9)
            });
            thread::sleep(Duration::from_micros(200));
            rep.launch_submitted();
            thread::sleep(Duration::from_millis(2));
            rep.step(1, 0, 0);
            thread::sleep(Duration::from_micros(300));
        }
        assert_eq!(step_builds, 1, "the step byte model is built once per key");
        open_write_gate(&rep);
        rep.launch_begin_with(1, || tiny_traffic(2e9));
        rep.launch_submitted();
        thread::sleep(Duration::from_millis(2));
        rep.step(1, 0, 0);
        let v = read_record(&path);
        assert_eq!(st(&v, "phase").as_deref(), Some("decode"));
        assert_eq!(u(&v, "gen_tokens"), Some(42));
        assert_eq!(u(&v, "context_pos"), Some(1042));
        let rate = f(&v, "decode_tok_s").unwrap();
        let rate_run = f(&v, "decode_tok_s_run").unwrap();
        assert!(rate > 50.0 && rate < 500.0, "decode rate {rate}");
        assert!(
            (rate - rate_run).abs() / rate < 0.01,
            "a young request: window = whole run"
        );
        assert_eq!(f(&v, "tok_per_launch"), Some(1.0));
        let ms = f(&v, "ms_per_launch").unwrap();
        assert!(
            (ms * rate / 1000.0 - 1.0).abs() < 0.01,
            "ms/launch x tok/s = tok/launch"
        );
        assert!(
            v.get("accept_rate").unwrap().as_f64().is_none(),
            "greedy: no acceptance"
        );
        let pr = v.get("profile").expect("profile block");
        let step_ms = f(pr, "step_ms").unwrap();
        let dev_ms = f(pr, "dev_ms").unwrap();
        assert!(
            dev_ms > 2.0 && dev_ms <= step_ms,
            "dev {dev_ms} step {step_ms}"
        );
        let busy = f(pr, "busy_pct").unwrap();
        assert!((busy + f(pr, "idle_pct").unwrap() - 100.0).abs() < 0.02);
        assert!(f(pr, "gap_ms_mean").unwrap() >= 0.3);
        let host = pr.get("host").unwrap();
        assert!(f(host, "launch_us").unwrap() >= 200.0);
        assert!(f(host, "wait_ms").unwrap() >= 2.0);
        let hbm = pr.get("hbm").unwrap();
        assert_eq!(f(hbm, "gb_per_step"), Some(2.0));
        let gbps = f(hbm, "gbps").unwrap();
        assert!(
            (gbps * step_ms / 1000.0 - 2.0).abs() < 0.05,
            "GB/s x step = GB/step"
        );
        assert!((f(hbm, "weights_gbps").unwrap() - gbps).abs() < 0.11);
        let split = pr.get("split_ms").unwrap();
        assert!((f(split, "verify").unwrap() - 0.75 * dev_ms).abs() < 0.01);
        assert!((f(split, "readout").unwrap() - 0.25 * dev_ms).abs() < 0.01);
        assert_eq!(f(split, "drafts"), Some(0.0));
        assert!(
            pr.get("prefill").is_some(),
            "the prefill entry stays during decode"
        );
        assert!(holder_progress(&root).starts_with("decode 42 tok, "));

        // ---- end: decode -> idle, last numbers kept
        rep.end_request();
        let v = read_record(&path);
        assert_eq!(st(&v, "phase").as_deref(), Some("idle"));
        assert_eq!(u(&v, "requests_running"), Some(0));
        assert_eq!(st(&v, "outcome").as_deref(), Some("done"));
        assert_eq!(u(&v, "gen_tokens"), Some(42));
        assert!(f(&v, "decode_tok_s_run").is_some());
        assert!(holder_progress(&root).starts_with("idle, last request done: 42 tok at "));

        // ---- request 2: speculative steps, then cancelled
        rep.begin_request(10, "spec-chain K=4", "story");
        let v = read_record(&path);
        assert_eq!(st(&v, "phase").as_deref(), Some("prefill"));
        assert_eq!(u(&v, "request_seq"), Some(2));
        assert_eq!(u(&v, "context_pos"), Some(0), "nothing prefilled yet");
        assert!(v.get("outcome").is_none());
        assert!(
            v.get("profile").is_none(),
            "the previous request's profile is gone"
        );
        assert!(v.get("decode_tok_s").unwrap().as_f64().is_none());
        rep.prefill_progress(10);
        rep.first_token(None, 1);
        for accepted in [4u64, 0, 2, 2] {
            thread::sleep(Duration::from_millis(2));
            rep.launch_begin();
            rep.launch_submitted();
            rep.step(accepted + 1, 4, accepted);
        }
        rep.set_method("spec-chain K=2");
        rep.end_request_with("cancelled");
        let v = read_record(&path);
        assert_eq!(st(&v, "phase").as_deref(), Some("idle"));
        assert_eq!(st(&v, "outcome").as_deref(), Some("cancelled"));
        assert_eq!(st(&v, "method").as_deref(), Some("spec-chain K=2"));
        assert_eq!(st(&v, "notes").as_deref(), Some("story"));
        assert_eq!(u(&v, "gen_tokens"), Some(1 + 12));
        assert_eq!(f(&v, "tok_per_launch"), Some(3.0));
        assert_eq!(f(&v, "accept_rate"), Some(0.5), "8 accepted of 16 drafted");
        let pr = v.get("profile").expect("timing without a byte model");
        assert!(pr.get("busy_pct").is_some() && pr.get("hbm").is_none());

        // ---- request 3: cancelled during prefill, straight back to idle
        rep.begin_request(5000, "K=0 BF16 greedy", "");
        rep.prefill_progress(256);
        rep.end_request_with("cancelled");
        let v = read_record(&path);
        assert_eq!(st(&v, "phase").as_deref(), Some("idle"));
        assert_eq!(u(&v, "prefill_pos"), Some(256));
        assert_eq!(
            u(&v, "context_pos"),
            Some(5000),
            "idle: prompt + generated, as before"
        );
        assert_eq!(u(&v, "gen_tokens"), Some(0));
        assert!(v.get("ttft_ms").unwrap().as_f64().is_none());

        drop(rep);
        let _ = fs::remove_dir_all(&root);
    }

    struct FixedModel(f64);
    impl LaunchModel for FixedModel {
        fn key(&self, drafted: u64, pos: u64) -> Option<u64> {
            (drafted > 0).then_some((drafted << 16) | (pos / 4096))
        }
        fn build(&self, key: u64) -> Traffic {
            tiny_traffic(self.0 * (key >> 16) as f64)
        }
    }

    #[test]
    fn in_memory_reporter_feeds_launches_and_models_unmarked_steps_without_files() {
        let rep = LiveReporter::in_memory("gaudium-rust", "v0.1", "engine");
        assert!(!rep.is_enabled(), "an in-memory reporter writes no record");
        assert!(rep.path().is_none());
        let h = rep.profile_handle();
        assert!(h.is_live());
        let seen: Arc<Mutex<Vec<LaunchEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let seen2 = Arc::clone(&seen);
        h.set_launch_sink(Some(Box::new(move |ev| seen2.lock().unwrap().push(*ev))));
        rep.set_launch_model(Some(Box::new(FixedModel(1e9))));

        rep.begin_request(100, "dspine K=15,7 FP8 greedy", "");
        rep.prefill_progress(64);
        rep.first_token(Some(250.0), 1);
        // three speculative launches without launch marks: (emitted, drafted, accepted)
        for (e, d, a) in [(4u64, 7u64, 3u64), (1, 7, 0), (16, 15, 15)] {
            thread::sleep(Duration::from_millis(3));
            rep.step(e, d, a);
        }
        h.set_launch_sink(None);
        rep.step(2, 7, 1); // after the sink is cleared: logged, not delivered

        let evs = seen.lock().unwrap().clone();
        assert_eq!(evs[0].kind, LaunchKind::Prefill);
        assert_eq!((evs[0].prefill_pos, evs[0].gen_tokens), (64, 0));
        let evs = evs[1..].to_vec();
        assert_eq!(evs.len(), 4);
        assert_eq!(
            evs[0].prefill_pos, 100,
            "the whole prompt is in context at the first token"
        );
        assert_eq!(evs[0].kind, LaunchKind::First);
        assert_eq!((evs[0].gen_tokens, evs[0].launches), (1, 0));
        assert!((evs[0].ttft_ms - 250.0).abs() < 1e-9);
        assert_eq!(evs[1].kind, LaunchKind::Step);
        assert_eq!((evs[1].gen_tokens, evs[1].launches), (5, 1));
        assert_eq!((evs[1].launch_emitted, evs[1].launch_accepted), (4, 3));
        assert_eq!((evs[3].gen_tokens, evs[3].launches), (22, 3));
        assert_eq!((evs[3].drafted, evs[3].accepted), (29, 18));
        assert!(evs[3].decode_ms > evs[1].decode_ms && evs[1].decode_ms > 0.0);

        let sum = h.request_summary().unwrap();
        assert_eq!(sum.gen_tokens, 24);
        assert_eq!(sum.launches, 4);
        assert_eq!(
            sum.log.iter().map(|l| l.emitted).collect::<Vec<_>>(),
            vec![4, 1, 16, 2]
        );
        assert_eq!(
            sum.log.iter().map(|l| l.accepted).collect::<Vec<_>>(),
            vec![3, 0, 15, 1]
        );
        assert_eq!(sum.ttft_ms, Some(250.0));
        assert!(sum.accept_rate.is_some() && sum.tok_per_launch.is_some());

        // the unmarked launches still give an HBM flow and a split over the step time
        let prof = json::parse_json(&h.final_snapshot().unwrap()).unwrap();
        assert_eq!(prof.get("window_steps").and_then(|x| x.as_u64()), Some(4));
        assert!(prof.get("dev_ms").is_none() && prof.get("busy_pct").is_none());
        let hbm = prof.get("hbm").expect("modelled HBM flow");
        let gb = hbm.get("gb_per_step").and_then(|x| x.as_f64()).unwrap();
        // launches of 7, 7, 15 and 7 drafts at 1 GB per draft
        assert!((gb - 9.0).abs() < 1e-6, "gb_per_step {gb}");
        assert!(prof.get("split_ms").is_some());

        // a new request starts an empty log
        rep.end_request();
        rep.begin_request(10, "K=0 BF16 greedy", "");
        assert!(h.request_summary().unwrap().log.is_empty());
    }

    #[test]
    fn marked_launches_ignore_the_launch_model() {
        let rep = LiveReporter::in_memory("gaudium-rust", "v0.1", "engine");
        let h = rep.profile_handle();
        rep.set_launch_model(Some(Box::new(FixedModel(1e9))));
        rep.begin_request(10, "K=0 BF16 greedy", "");
        rep.first_token(Some(20.0), 1);
        for _ in 0..3 {
            rep.launch_begin_with(1, || tiny_traffic(5e9));
            rep.launch_submitted();
            thread::sleep(Duration::from_millis(2));
            rep.step(1, 0, 0);
        }
        let prof = json::parse_json(&h.final_snapshot().unwrap()).unwrap();
        assert!(prof.get("dev_ms").is_some() && prof.get("busy_pct").is_some());
        let gb = prof
            .get("hbm")
            .and_then(|x| x.get("gb_per_step"))
            .and_then(|x| x.as_f64())
            .unwrap();
        assert!((gb - 5.0).abs() < 1e-6);
    }

    #[test]
    fn lane_steps_carry_their_own_byte_model_and_override_a_stale_mark() {
        let rep = LiveReporter::in_memory("gaudium-rust", "v0.1", "engine");
        let h = rep.profile_handle();
        // a model left armed by a single-stream request must not charge the lane launches
        rep.set_launch_model(Some(Box::new(FixedModel(1e12))));
        rep.begin_request(10, "lanes", "");
        rep.first_token(Some(20.0), 1);
        let (two, one) = (lane_key(&("k0", vec![1u64, 1], 1u64)), lane_key(&("k0", vec![1u64], 1u64)));
        assert_ne!(two, one);
        assert!(two & LANE_KEY_BIT != 0 && two & (MODEL_KEY_BIT | PREFILL_KEY_BIT) == 0);
        // a launch mark nobody consumed (an errored launch) is not this launch's
        rep.launch_begin_with(7, || tiny_traffic(1e12));
        thread::sleep(Duration::from_millis(2));
        // two lanes' launches: 3 GB each, then one lane alone at 2 GB
        for _ in 0..2 {
            thread::sleep(Duration::from_millis(2));
            rep.step_with(2, 0, 0, two, || tiny_traffic(3e9));
        }
        thread::sleep(Duration::from_millis(2));
        rep.step_with(1, 0, 0, one, || tiny_traffic(2e9));
        // the cached model is reused for the key, whatever the second builder says
        thread::sleep(Duration::from_millis(2));
        rep.step_with(2, 0, 0, two, || tiny_traffic(9e12));
        let prof = json::parse_json(&h.final_snapshot().unwrap()).unwrap();
        assert_eq!(prof.get("window_steps").and_then(|x| x.as_u64()), Some(4));
        assert!(prof.get("dev_ms").is_none(), "lane launches are not marked");
        let gb = prof
            .get("hbm")
            .and_then(|x| x.get("gb_per_step"))
            .and_then(|x| x.as_f64())
            .unwrap();
        assert!((gb - 11.0 / 4.0).abs() < 1e-6, "gb_per_step {gb}");
        assert_eq!(h.request_summary().unwrap().gen_tokens, 8);
    }

    /// The process's one slot for the block that crosses to its server, empty, for one test at a time.
    fn slot() -> std::sync::MutexGuard<'static, ()> {
        static SLOT: Mutex<()> = Mutex::new(());
        let slot = SLOT.lock().unwrap_or_else(|e| e.into_inner());
        forward_profile();
        slot
    }

    #[test]
    fn a_reporter_that_opened_its_card_forwards_a_block_with_what_it_measured_or_why_not() {
        let _slot = slot();
        let rep = LiveReporter::in_memory("gaudium-rust", "v0.1", "engine");
        rep.begin_request(5, "drafting", "");
        rep.first_token(Some(1.0), 1);
        rep.step(1, 0, 0);
        rep.end_request();
        assert_eq!((forward_profile(), rep.profile_snapshot()), (None, None), "this one did not open a card");
        // (nor did this one, on a test host: its card's place says so)
        rep.count_with(Meter::of_this_card());
        for _ in 0..2 {
            rep.begin_request(5, "drafting", "");
            assert_eq!(forward_profile().as_deref(), Some(""), "the block of the request before is gone");
            rep.prefill_progress(5);
            rep.first_token(Some(1.0), 1);
            live_profile::part(live_profile::Phase::Verify);
            std::thread::sleep(Duration::from_millis(2));
            live_profile::part(live_profile::Phase::Other);
            rep.step(3, 7, 2);
            rep.end_request();
            let block = forward_profile().unwrap();
            assert_eq!((forward_profile(), rep.profile_snapshot().as_ref()), (None, Some(&block)));
            let v = json::parse_json(&block).unwrap();
            assert!(v.get("hbm_why").and_then(|x| x.as_str()).unwrap().contains("one card"));
            let ms = |k: &str| v.get("split_ms").unwrap().get(k).and_then(|x| x.as_f64()).unwrap();
            assert!(ms("verify") >= 2.0 && ms("drafts") == 0.0);
            assert_eq!(v.get("window_steps").and_then(|x| x.as_u64()), Some(1));
        }
    }

    #[test]
    fn a_lane_that_joins_ends_no_step_of_the_others() {
        use live_profile::{part, Phase};
        let _slot = slot();
        let rep = LiveReporter::in_memory("gaudium-rust", "v0.1", "engine");
        rep.count_with(Meter::of_this_card());
        // (a busy machine sleeps longer than it is told to)
        let run = |ms| {
            let began = Instant::now();
            part(Phase::Verify);
            thread::sleep(Duration::from_millis(ms));
            part(Phase::Other);
            began.elapsed().as_secs_f64() * 1e3
        };
        let steps = || {
            let v = json::parse_json(&rep.profile_handle().final_snapshot().unwrap()).unwrap();
            let ms = |v: &json::JsonValue, k: &str| v.get(k).and_then(|x| x.as_f64()).unwrap();
            (ms(&v, "window_steps"), ms(&v, "step_ms"), ms(v.get("split_ms").unwrap(), "verify"))
        };
        rep.begin_lane(0, 8, "draft", true);
        run(1);
        rep.prefill_progress(8);
        rep.lane_first(1.0);
        rep.no_step();
        // the second lane's prompt is read, and its first token made, in a step of the first
        rep.begin_lane(1, 4, "draft", false);
        let first = run(20);
        rep.prefill_progress(4);
        rep.lane_first(20.0);
        rep.step(1, 0, 0);
        let (n, step, verify) = steps();
        assert!(n == 1.0 && verify >= 20.0 && step > 0.99 * verify, "{step} {verify}");
        // the first lane has ended: the rows of a third one's prompt are no decode step
        let prompt = run(200);
        rep.no_step();
        let second = run(20);
        rep.step(1, 0, 0);
        let (n, step, verify) = steps();
        let most = (first + second + 0.75 * prompt) / 2.0;
        assert!(n == 2.0 && step < most && verify < most && step > 0.99 * verify, "{step} {verify}: runs of {first}, {prompt}, {second}");
    }

    #[test]
    fn a_reporter_without_a_directory_is_a_no_op_unless_in_memory_is_enabled() {
        let rep = LiveReporter::disabled();
        assert!(!rep.profile_handle().is_live());
        rep.begin_request(1, "x", "");
        rep.first_token(None, 1);
        rep.step(1, 0, 0);
        assert!(rep.profile_handle().request_summary().is_none());
        assert!(rep.profile_handle().final_snapshot().is_none());
    }

    #[test]
    fn engines_without_progress_reports_keep_the_base_protocol_fields() {
        let root = env::temp_dir().join(format!("gaudium_live_legacy_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let dir = root.join("live");
        fs::create_dir_all(&dir).unwrap();
        let rep = LiveReporter::in_dir(&dir, "gaudium-rust", "v0.1", "engine", false);
        let path = rep.path().unwrap().to_path_buf();
        rep.begin_request(300, "greedy", "explain");
        let v = read_record(&path);
        assert_eq!(v.get("context_pos").and_then(|x| x.as_u64()), Some(300));
        assert!(v.get("prefill_pos").is_none());
        rep.first_token(Some(100.0), 1);
        rep.step(1, 0, 0);
        rep.end_request();
        let v = read_record(&path);
        assert_eq!(v.get("context_pos").and_then(|x| x.as_u64()), Some(302));
        assert!(
            v.get("profile").is_none(),
            "no launch marks, no profile block"
        );
        assert!(rep.profile_snapshot().is_none());
        drop(rep);
        let _ = fs::remove_dir_all(&root);
    }

    /// Polls `cond` for up to 5 s: the writer thread writes shortly after it is woken.
    fn wait_for(mut cond: impl FnMut() -> bool) -> bool {
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(5) {
            if cond() {
                return true;
            }
            thread::sleep(Duration::from_millis(2));
        }
        cond()
    }

    #[test]
    fn status_writes_go_to_the_writer_thread_when_there_is_one() {
        // today's routing (the laws only bound it)
        assert!(matches!(live_write_route(true, true), LiveWrite::LwWake));
        assert!(matches!(live_write_route(true, false), LiveWrite::LwDefer));
        assert!(matches!(
            live_write_route(false, true),
            LiveWrite::LwInline
        ));
        assert!(matches!(
            live_write_route(false, false),
            LiveWrite::LwInline
        ));
    }

    #[test]
    fn a_reporter_with_a_writer_thread_never_writes_on_the_reporting_thread() {
        let root = env::temp_dir().join(format!("gaudium_live_writer_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let dir = root.join("live");
        fs::create_dir_all(&dir).unwrap();
        let me = thread::current().id();
        hold(&root, OWNER);

        let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), true);
        let path = rep.path().unwrap().to_path_buf();
        let shared = Arc::clone(rep.shared.as_ref().unwrap());
        // the first record and the holder note are written before the constructor returns
        assert!(path.exists());
        assert!(fs::read_to_string(root.join("holder")).unwrap().contains("note=gaudium-rust"));
        assert_eq!(*shared.last_writer.lock().unwrap(), Some(me));
        assert!(shared.has_writer.load(Ordering::Acquire));

        // one whole request, every call of it on this thread
        rep.set_model("Qwen3.8-27B");
        rep.begin_request(39, "K=0 BF16", "");
        rep.prefill_progress(0);
        rep.prefill_progress(39);
        rep.first_token(Some(35.2), 1);
        rep.step(1, 0, 0);
        rep.end_request();

        // the newest state reaches the file, and it was not this thread that wrote it
        let newest = || {
            let Ok(raw) = fs::read_to_string(&path) else {
                return false;
            };
            let Ok(v) = json::parse_json(&raw) else {
                return false;
            };
            v.get("model").and_then(|x| x.as_str()) == Some("Qwen3.8-27B")
                && v.get("phase").and_then(|x| x.as_str()) == Some("idle")
                && v.get("request_seq").and_then(|x| x.as_u64()) == Some(1)
                && v.get("outcome").and_then(|x| x.as_str()) == Some("done")
        };
        assert!(wait_for(newest), "the writer thread writes the newest state");
        let writer = shared.last_writer.lock().unwrap().expect("a write");
        assert_ne!(writer, me, "a request's thread does no file write");

        drop(rep);
        assert!(!path.exists(), "the record is removed on drop");
        assert!(!shared.has_writer.load(Ordering::Acquire));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_reporter_without_a_writer_thread_writes_on_the_reporting_thread() {
        let root = env::temp_dir().join(format!("gaudium_live_inline_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let dir = root.join("live");
        fs::create_dir_all(&dir).unwrap();
        let rep = LiveReporter::in_dir(&dir, "gaudium-rust", "v0.1", "engine", false);
        let path = rep.path().unwrap().to_path_buf();
        let shared = Arc::clone(rep.shared.as_ref().unwrap());
        assert!(!shared.has_writer.load(Ordering::Acquire));
        rep.set_phase("load", "weights");
        // written before the call returned
        let v = read_record(&path);
        assert_eq!(v.get("phase").and_then(|x| x.as_str()), Some("load"));
        assert_eq!(
            *shared.last_writer.lock().unwrap(),
            Some(thread::current().id())
        );
        drop(rep);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_forced_write_still_waiting_at_drop_is_written_first() {
        let root = env::temp_dir().join(format!("gaudium_live_drop_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let dir = root.join("live");
        fs::create_dir_all(&dir).unwrap();
        for _ in 0..20 {
            hold(&root, OWNER);
            {
                let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), true);
                // a forced write: the holder note names the model once the reporter has ended
                rep.set_model("Qwen3.8-27B");
            }
            let h = fs::read_to_string(root.join("holder")).unwrap();
            assert!(h.contains("note=Qwen3.8-27B"), "{h}");
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn step_timed_with_records_busy_pct_and_clamps_queue_ahead() {
        let root = env::temp_dir().join(format!("gaudium_live_timed_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let dir = root.join("live");
        fs::create_dir_all(&dir).unwrap();
        let rep = LiveReporter::in_dir(&dir, "gaudium-rust", "v0.1", "engine", false);
        let path = rep.path().unwrap().to_path_buf();
        rep.begin_request(16, "dflash2 K=1,3,7 FP8 greedy", "");
        rep.first_token(Some(10.0), 1);

        let mk_tr = || {
            let mut tr = Traffic::default();
            tr.read = 6_000_000_000.0;
            tr.bytes[0][0] = 6_000_000_000.0;
            tr
        };

        // Step 1: non-overlapped launch (host gap before begin).
        thread::sleep(Duration::from_millis(5));
        let t0_a = Instant::now();
        let sub_a = Instant::now();
        thread::sleep(Duration::from_millis(10));
        // Pretend Step 2 was queued ahead while Step 1 was still running.
        let t0_b = Instant::now();
        let sub_b = Instant::now();
        thread::sleep(Duration::from_millis(5));
        rep.step_timed_with(2, 1, 1, t0_a, sub_a, lane_key(&1u64), mk_tr);

        // Step 2 lands after Step 1 even though t0_b < prev.
        thread::sleep(Duration::from_millis(10));
        rep.step_timed_with(2, 1, 1, t0_b, sub_b, lane_key(&1u64), mk_tr);
        rep.end_request();

        let v = read_record(&path);
        let prof = v.get("profile").expect("profile block present");
        let step_ms = prof.get("step_ms").and_then(|x| x.as_f64()).expect("step_ms");
        let dev_ms = prof.get("dev_ms").and_then(|x| x.as_f64()).expect("dev_ms");
        let busy_pct = prof
            .get("busy_pct")
            .and_then(|x| x.as_f64())
            .expect("busy_pct");
        assert!(dev_ms > 0.0 && dev_ms <= step_ms + 0.05, "dev_ms={dev_ms} step_ms={step_ms}");
        assert!(busy_pct > 0.0 && busy_pct <= 100.0, "busy_pct={busy_pct}");
        drop(rep);
        let _ = fs::remove_dir_all(&root);
    }
}
