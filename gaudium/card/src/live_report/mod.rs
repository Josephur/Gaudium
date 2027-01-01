//! Live telemetry reporter for the Gaudi card status dashboard (`schema: 1` live-stats protocol).
//!
//! Writes an atomic JSON status file (`<dir>/<tag>.<pid>.json`) refreshed on every phase
//! transition, at most once per second during decode, and on a 1-second background heartbeat so
//! long recipe compiles or weight uploads stay live.
//!
//! The first publication, subsequent writes and file cleanup run on the writer thread.
//! The mailbox keeps one pending publication of the newest state. A slow destination does
//! not hold the state or mailbox lock, and the engine gives teardown a bounded grace period.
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
//! is its own and not STUCK (`live_holder_may_note`). [`lock_refusal_in`] keeps an engine off the
//! device while a record exists that is not its own or is STUCK (`live_lock_may_open`). The lock
//! directory ([`card_lock_dir_in`]) is found from the named live directory even when the records
//! are off. A card-queue member leaves the lock's files alone.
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
//! - `published`: the phases this process has already published, each with the `ts`, `request_seq`
//!   and `gen_tokens` of its newest record: `{"decode":{"ts":...,"request_seq":4,"gen_tokens":256}}`.
//!   `phase` is only the state of this moment, so a reader that looks every few seconds never sees
//!   a decode that starts and ends between two looks. It finds that decode here. An entry is made
//!   after the record's file was replaced, never for a write that failed.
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

/// The link an administrator installs for the live records of a machine with a card queue.
pub const SITE: &str = "/etc/gaudium-live";

/// Environment variable that asks for a Direct engine trace (excludes card counters).
pub const DIRECT_ENGINE_TRACE_ENV: &str = "GAUDIUM_DIRECT_ENGINE_TRACE";

/// One lane as `/slots` shows it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LaneView {
    /// `free`, `prefill`, `decode` or `done` (`core::lanes::LaneTable::state_name`).
    pub state: &'static str,
    /// Id of the request in the lane (`LaneJob::id`).
    pub job: Option<u64>,
    pub prompt_tokens: u64,
    pub generated: u64,
    /// Prompt rows the lane's request took over from what the lane held.
    pub reused: u64,
    /// The lane holds a request (`core::lanes::LaneTable::is_busy`).
    pub busy: bool,
}

impl LaneView {
    pub fn free() -> Self {
        Self {
            state: "free",
            ..Self::default()
        }
    }
}

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::env;
use std::ffi::OsString;
#[cfg(test)]
use std::fs;
#[cfg(test)]
use std::path::Path;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
#[cfg(test)]
use std::thread;
use gaudium_base::threads::{self, JoinHandle};
#[cfg(test)]
use std::time::Duration;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::card_meter::{Counted, Meter};
#[cfg(test)]
use crate::live_profile;
use crate::live_profile::{StepTimeline, Traffic};

mod lifecycle;
mod lock;
mod request;
mod state;
mod timing;
mod writer;

#[cfg(test)]
mod tests;

pub use lock::lock_refusal_in;
pub use request::ProfileHandle;

#[cfg(test)]
use lock::{card_lock_dir_in, live_dir_from_env, live_dir_in, owner_in};
#[cfg(test)]
use state::PREFILL_KEY_BIT;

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

/// What one card of a model on several counted since it was last asked, for the process that runs the
/// requests.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CardCounts {
    /// Of the prompt, of the reply.
    pub of: [Option<Counted>; 2],
    /// Set when it changed: why the card does not count (`None`: it does).
    pub refused: Option<Option<String>>,
}

/// The newest profile block of the card this process opened, until its parent took it. Empty: the
/// request it was about is over.
static FORWARD: Mutex<Option<String>> = Mutex::new(None);

/// The block a worker sends its parent, if there is a newer one than it sent last.
pub fn forward_profile() -> Option<String> {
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
    /// Planned SRAM footprint in MiB: `[used, capacity]`, stamped from the
    /// session's prepared programs (G2CFirm `prepared_sram_peak`). `None`
    /// when no program was prepared in the session, so the dashboard says
    /// "not reported" instead of showing a zero that looks measured.
    sram_mib: Option<[f64; 2]>,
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
    /// What the card counted since [`LiveReporter::take_counts`] was last asked.
    untold: CardCounts,
    told_refused: Option<String>,
    profile_auto: bool,
    launch_log: Vec<LaunchRec>,
}

struct Shared {
    state: Arc<Mutex<State>>,
    writer: Option<Arc<writer::Writer>>,
    sink: Mutex<Option<LaunchSink>>,
    model: Mutex<Option<Box<dyn LaunchModel>>>,
    /// Counts what the card does, where this process opened it. Taken before `state`.
    meter: Mutex<Option<Meter>>,
}

/// Thread-safe live telemetry. The background writer removes its records when retired.
pub struct LiveReporter {
    shared: Option<Arc<Shared>>,
    worker: Option<JoinHandle<()>>,
}

/// Report completed copies to the stall monitor, and update the visible
/// total once per GiB. A heartbeat alone never advances this counter.
pub struct WeightUpload<'a> {
    live: &'a LiveReporter,
    bytes: u64,
}

impl WeightUpload<'_> {
    pub fn completed(&mut self, len: usize) {
        self.completed_through(self.bytes.saturating_add(len as u64));
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn confirmed_bytes(&self) -> u64 {
        self.bytes
    }

    /// A synchronized stream marker covers the bytes submitted before it.
    /// Seeing the same marker twice is not new work.
    pub fn completed_through(&mut self, bytes: u64) {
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

/// The name this process's job gave its live records (`GAUDI_LIVE_TAG`), or `fallback` when there is
/// none. A process that starts card workers builds their record names from it, so whoever watches
/// the job finds every record of it.
// TODO(proof #1217): a nonempty job tag is never replaced by a tool's own name.
pub fn job_tag(fallback: &str) -> String {
    job_tag_in(&|k| env::var_os(k), fallback)
}

/// [`job_tag`] in the environment `get` reads.
pub fn job_tag_in(get: &dyn Fn(&str) -> Option<OsString>, fallback: &str) -> String {
    get("GAUDI_LIVE_TAG")
        .and_then(|t| t.into_string().ok())
        .filter(|t| !t.is_empty())
        .unwrap_or_else(|| fallback.to_owned())
}
