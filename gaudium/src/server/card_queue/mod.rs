//! The server as an ordinary member of the card queue (`--card-queue`, `docs/card-sharing.md`).
//!
//! The queue is a site tool outside this repository: a state directory with a `holder` record,
//! one ticket per waiter in `queue/`, the run order in `order` and an accounting file `acct`,
//! and a command (`<tool> lock | renew | unlock | version`) that changes it. The server never
//! writes those files; it runs the command and reads the files.
//!
//! Every decision is the verified core's ([`CardMember`], `verified/card_share.bend`): when to
//! start or stop the waiter, when the device may be opened, when the lock goes back, and the idle
//! rules. This module is the shell around it: the waiter child process, the renewals, the device
//! check through the control node, and the waiting position and estimate shown to clients.
//!
//! The waiter is a child of one long-lived thread with a parent-death signal: the kernel stops it
//! (and it removes its ticket) when the server dies, and the signal follows the thread that made
//! the child, so a short-lived request thread must never make it.

use std::fs;
use std::path::{Path, PathBuf};
use gaudium_base::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use crate::core::card_share::{CardMember, Closing, IdleLimits};
#[cfg(test)]
use crate::verified::CsEvent;
use crate::verified::CsState;

mod client;
mod policy;
#[cfg(test)]
pub(super) mod tests;

#[allow(unused_imports)]
pub use client::{device_state, wait_device_free, DevState};
#[allow(unused_imports)]
pub use policy::{estimate, Eta, History, Holder, QueueStatus, QueueView, Ticket};

#[cfg(test)]
use client::scan_holders;
use policy::now_unix;

/// The queue lane a chat's ticket goes in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CardLane {
    /// The user lane (`--priority`): sorts before every other ticket, never interrupts the holder.
    User,
    /// The express lane (`--express`).
    Express,
    /// The normal lane.
    Normal,
}

impl CardLane {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "user" => Ok(Self::User),
            "express" => Ok(Self::Express),
            "normal" => Ok(Self::Normal),
            _ => Err(format!(
                "invalid --card-lane '{s}' (expected user, express or normal)"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Express => "express",
            Self::Normal => "normal",
        }
    }
}

/// How the device is asked whether a compute context exists.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Control {
    /// `HL_INFO_OPEN_STATS` on the control node of this process's card
    /// ([`crate::media::probe::control_node`]; works from any namespace).
    Card,
    /// Look for processes that hold this file open (tests and a fake device).
    Scan(PathBuf),
}

impl Control {
    /// `GAUDIUM_CARD_CONTROL`: a control node path, or `scan:<file>`; default the machine's only card.
    pub fn from_env() -> Self {
        match std::env::var("GAUDIUM_CARD_CONTROL") {
            Ok(v) if v.starts_with("scan:") => Self::Scan(PathBuf::from(&v[5..])),
            _ => Self::Card,
        }
    }
}

/// The card queue settings of the command line.
#[derive(Debug, Clone)]
pub struct CardQueueConfig {
    /// The queue tool (`--card-queue`).
    pub tool: PathBuf,
    /// Its state directory (`--card-queue-dir`; default `GAUDI_CARDLOCK_DIR`, else the tool's
    /// grandparent, as the tool itself finds it).
    pub dir: PathBuf,
    /// Owner name in the queue (`--card-owner`).
    pub owner: String,
    /// Minutes each renewal asks for (`--card-lease`).
    pub lease_min: u64,
    /// The chat lane (`--card-lane`).
    pub lane: CardLane,
    /// The idle rules' limits (`--idle-yield`, `--card-fair-pause`, `--card-fair-wait`,
    /// `--idle-release`).
    pub limits: IdleLimits,
    pub control: Control,
    /// Seconds between renewals (each one also a heartbeat).
    pub beat_s: u64,
    /// Seconds a release waits for the device to be free before the server counts as stuck.
    pub release_wait_s: u64,
    /// Seconds between two device checks of a stuck server.
    pub recheck_s: u64,
}

impl CardQueueConfig {
    fn command(&self) -> Command {
        gaudium_base::environment::child(Command::new(&self.tool))
    }

    pub const DEFAULT_LEASE_MIN: u64 = 10;
    /// What the queue's short lanes take per renewal.
    pub const SHORT_LANE_LEASE_MIN: u64 = 10;
    pub const DEFAULT_YIELD_S: u64 = 60;
    pub const DEFAULT_RELEASE_S: u64 = 1800;
    pub const DEFAULT_FAIR_WAIT_S: u64 = 600;
    pub const DEFAULT_FAIR_PAUSE_S: u64 = 10;
    /// Off: a job may wait as long as the chats leave no pause (`docs/card-sharing.md` 7).
    pub const DEFAULT_MAX_WAIT_S: u64 = 0;

    /// The state directory of `tool` when none is given: `GAUDI_CARDLOCK_DIR`, else the parent
    /// of the directory the tool lives in (a bare name found on `PATH`, links resolved).
    pub fn default_dir(tool: &Path) -> Result<PathBuf, String> {
        if let Some(d) = std::env::var_os("GAUDI_CARDLOCK_DIR").filter(|d| !d.is_empty()) {
            return Ok(PathBuf::from(d));
        }
        let path = std::env::var_os("PATH").unwrap_or_default();
        Self::dir_of_tool(tool, &path)
    }

    fn dir_of_tool(tool: &Path, path: &std::ffi::OsStr) -> Result<PathBuf, String> {
        use std::os::unix::fs::PermissionsExt;
        // as the process start finds it: a name without a directory is looked up on PATH only,
        // where a file that cannot be executed is passed over
        let executable = |p: &PathBuf| {
            fs::metadata(p).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        };
        let found = if tool.components().count() == 1 && tool.file_name() == Some(tool.as_os_str())
        {
            std::env::split_paths(path)
                .map(|d| d.join(tool))
                .find(executable)
        } else {
            Some(tool.to_path_buf())
        };
        found
            .and_then(|p| fs::canonicalize(p).ok())
            .and_then(|real| Some(real.parent()?.parent()?.to_path_buf()))
            .ok_or_else(|| {
                format!(
                    "--card-queue {}: no such tool; give its path, or its state directory with --card-queue-dir",
                    tool.display()
                )
            })
    }
}

// ---------------------------------------------------------------------------------------------
// The member
// ---------------------------------------------------------------------------------------------

struct Inner {
    member: CardMember,
    /// Requests waiting for the card.
    wanted: u64,
    waiter: Option<Child>,
    /// A waiter told to leave the queue that has not ended yet (it may have been granted the
    /// card just before).
    leaving: Option<client::Leaving>,
    /// Why the last attempt failed (shown to the requests that waited).
    error: Option<String>,
    /// Bumped at every refusal: a request that waited across one fails with `error`.
    refusals: u64,
    /// After a refusal, no new ticket for this long: the requests that met it fail first.
    blocked_until: Option<Instant>,
    /// The queue says another owner, or nobody, has the lock this server was granted (a person
    /// broke it): the engine goes as soon as no request runs.
    lost: bool,
    /// An explicit park: nothing is queued and waiting requests fail.
    parked: bool,
    /// A load is running (an `Opening` without one is given back).
    loading: bool,
    opening_since: Option<Instant>,
    queued_since: Option<Instant>,
    last_beat: Option<Instant>,
    last_recheck: Option<Instant>,
    stuck_reason: Option<String>,
    /// Set when device teardown failed to confirm clean release (`ikl_queue_unlock_ok`),
    /// refusing automatic queue unlock until operator intervention.
    teardown_failed: Option<String>,
    view: QueueView,
    view_at: Option<Instant>,
    history: History,
    /// The queue tool knows the yielding holder (`version` >= 2).
    tool_v2: bool,
}

impl Inner {
    /// Why the server may take the card no more (`lost` beside what the last beat found).
    fn closing(&self, stopping: bool, lost: bool) -> Closing {
        Closing {
            parked: self.parked,
            stopping,
            lost: lost || self.lost,
        }
    }

    fn refuse(&mut self, why: String) {
        self.error = Some(why);
        self.refusals += 1;
        self.blocked_until = Some(Instant::now() + REFUSAL_PAUSE);
    }
}

/// How long a refusal keeps the server from queueing again: longer than the waiting requests'
/// poll, so each of them fails with the refusal's reason first.
const REFUSAL_PAUSE: Duration = Duration::from_secs(1);

/// How long a grant may stay unused before it goes back.
const OPEN_GRACE_S: u64 = 5;

/// The server's membership in the card queue.
pub struct CardQueue {
    cfg: CardQueueConfig,
    inner: Mutex<Inner>,
    cv: Condvar,
    shutdown: AtomicBool,
    /// Called after every visible change (the engine event stream).
    on_change: Mutex<Option<Box<dyn Fn() + Send>>>,
}

/// One request waiting for the card; dropping it stops the count.
pub struct Want<'a> {
    q: &'a CardQueue,
}

impl Drop for Want<'_> {
    fn drop(&mut self) {
        let mut g = self.q.lock();
        g.wanted = g.wanted.saturating_sub(1);
        drop(g);
        self.q.cv.notify_all();
    }
}

impl CardQueue {
    pub fn new(cfg: CardQueueConfig) -> Arc<Self> {
        let tool_v2 = cfg.command()
            .arg("version")
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.split_whitespace().nth(1)?.parse::<u32>().ok())
            .is_some_and(|v| v >= 2);
        Arc::new(Self {
            cfg,
            inner: Mutex::new(Inner {
                member: CardMember::new(),
                wanted: 0,
                waiter: None,
                leaving: None,
                error: None,
                refusals: 0,
                blocked_until: None,
                lost: false,
                parked: false,
                loading: false,
                opening_since: None,
                queued_since: None,
                last_beat: None,
                last_recheck: None,
                stuck_reason: None,
                teardown_failed: None,
                view: QueueView::default(),
                view_at: None,
                history: History::default(),
                tool_v2,
            }),
            cv: Condvar::new(),
            shutdown: AtomicBool::new(false),
            on_change: Mutex::new(None),
        })
    }

    pub fn config(&self) -> &CardQueueConfig {
        &self.cfg
    }

    /// The lane chats actually use: the user lane needs a queue tool that lets a yielding holder
    /// renew past the short lanes' cap; with an older tool chats go in the normal lane.
    pub fn effective_lane(&self) -> CardLane {
        let v2 = self.lock().tool_v2;
        self.lane_with(v2)
    }

    fn lane_with(&self, tool_v2: bool) -> CardLane {
        match self.cfg.lane {
            CardLane::User if !tool_v2 => CardLane::Normal,
            l => l,
        }
    }

    pub fn set_on_change(&self, f: Box<dyn Fn() + Send>) {
        *self.on_change.lock().unwrap() = Some(f);
    }

    fn changed(&self) {
        self.cv.notify_all();
        if let Some(f) = self.on_change.lock().unwrap().as_ref() {
            f();
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap()
    }

    pub fn state(&self) -> CsState {
        self.lock().member.state()
    }

    /// Starts the member's thread (the waiter's parent for the server's whole life).
    pub fn start(self: &Arc<Self>) {
        let me = Arc::clone(self);
        let lane = self.effective_lane();
        if lane != self.cfg.lane {
            eprintln!(
                "[card] the queue tool {} has no yielding holder (version < 2): chats queue in the normal lane",
                self.cfg.tool.display()
            );
        }
        thread::Builder::new()
            .name("gaudium-card".into())
            .spawn(move || me.run())
            .expect("spawn card-queue thread");
    }

    /// A request needs the card: counted until the guard is dropped.
    pub fn want(&self) -> Want<'_> {
        self.lock().wanted += 1;
        self.changed();
        Want { q: self }
    }

    /// Waits until this server holds the card (the engine may load, or is loaded). `Err`: the
    /// queue refused, the card is stuck, the server was parked, or `cancelled` said so.
    pub fn wait_turn(&self, cancelled: &dyn Fn() -> bool) -> Result<(), String> {
        let mut g = self.lock();
        let refusals = g.refusals;
        loop {
            if g.member.has_turn() {
                return Ok(());
            }
            if g.member.state() == CsState::CsStuck {
                return Err(format!(
                    "the card is stuck: {}",
                    g.stuck_reason.clone().unwrap_or_default()
                ));
            }
            if g.refusals != refusals {
                return Err(g
                    .error
                    .clone()
                    .unwrap_or_else(|| "the card queue refused the ticket".into()));
            }
            if g.parked {
                return Err("engine is parked (card released); click Start or POST /gaudium/engine {\"action\":\"start\"} to resume".into());
            }
            g = self
                .cv
                .wait_timeout(g, Duration::from_millis(250))
                .unwrap()
                .0;
            // (outside the lock: the caller's check may ask this queue where it stands)
            drop(g);
            if self.stopping() {
                return Err("the server stopped while the request waited for the card".into());
            }
            if cancelled() {
                return Err("cancelled while waiting for the card".into());
            }
            g = self.lock();
        }
    }

    /// The verified turn: the engine may load, or is loaded.
    pub fn has_turn(&self) -> bool {
        self.lock().member.has_turn()
    }

    /// Ownership and external waiters in one queue snapshot for recipe preparation.
    pub(super) fn recipe_facts(&self) -> (bool, bool) {
        {
            let g = self.lock();
            if !g.member.has_turn() || g.lost {
                return (false, false);
            }
        }
        // Read only the queue view. History is used for ETA and can grow indefinitely.
        let view = QueueView::read(&self.cfg.dir);
        let waiting = view.others(&self.cfg.owner, std::process::id(), now_unix()).0 > 0;
        let g = self.lock();
        (g.member.has_turn() && !g.lost, waiting)
    }

    /// An explicit park: no ticket while it lasts; waiting requests fail.
    /// Once `teardown_failed` is set, parking cannot be cleared until operator intervention.
    pub fn set_parked(&self, parked: bool) {
        {
            let mut g = self.lock();
            g.parked = parked || g.teardown_failed.is_some();
        }
        self.changed();
    }

    /// The server stops: no new ticket, the waiter leaves, a grant that no load uses goes back,
    /// and no load starts.
    pub fn stop(&self) {
        self.shutdown.store(true, Ordering::Relaxed);
        self.cv.notify_all();
    }

    fn stopping(&self) -> bool {
        self.shutdown.load(Ordering::Relaxed)
    }

    /// [`Self::stop`], and waits until the server is out of the queue.
    pub fn shutdown(&self) {
        self.stop();
        let t0 = Instant::now();
        let waits = || {
            let g = self.lock();
            g.waiter.is_some()
                || g.leaving.is_some()
                || matches!(g.member.state(), CsState::CsYielding | CsState::CsOpening)
        };
        while waits() && t0.elapsed() < Duration::from_secs(8) {
            thread::sleep(Duration::from_millis(50));
        }
    }

    /// What a request that waits for the card is told, while it does, with the place in line.
    pub fn waiting_text(&self, start_s: Option<f64>) -> Option<(Option<usize>, String)> {
        let st = self.status(start_s);
        st.show.map(|(_, d)| (st.position, d))
    }
}
