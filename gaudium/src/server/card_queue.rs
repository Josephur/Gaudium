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

use std::collections::HashMap;
use std::fs;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::core::card_share::{
    abandons_open, device_free, granted, idle_releases, lock_lost, max_wait_due, release_done, state_name,
    wants_ticket, CardMember, Closing, IdleFacts, IdleLimits,
};
use crate::verified::{CsEvent, CsState};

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
// Device check
// ---------------------------------------------------------------------------------------------

/// What the device says about compute contexts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DevState {
    pub active: bool,
    pub in_release: bool,
    /// Successful opens of the compute node so far (the control node only).
    pub opens: Option<u64>,
}

impl DevState {
    pub fn free(&self) -> bool {
        device_free(self.active, self.in_release)
    }

    pub fn describe(&self) -> &'static str {
        if self.active {
            "a compute context is active"
        } else if self.in_release {
            "a compute context is being released"
        } else {
            "no compute context"
        }
    }
}

#[repr(C)]
struct HlInfoArgs {
    return_pointer: u64,
    return_size: u32,
    op: u32,
    arg: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Default)]
struct HlOpenStats {
    open_counter: u64,
    last_open_period_ms: u64,
    is_compute_ctx_active: u8,
    compute_ctx_in_release: u8,
    pad: [u8; 6],
}

/// `HL_INFO_OPEN_STATS` (driver uapi `habanalabs_accel.h`).
const HL_INFO_OPEN_STATS: u32 = 18;
/// `DRM_IOCTL_HL_INFO` = `DRM_IOWR(DRM_COMMAND_BASE + HL_IOCTL_INFO, struct hl_info_args)`.
const DRM_IOCTL_HL_INFO: u64 = 0xc018_6440;

extern "C" {
    fn ioctl(fd: i32, request: u64, ...) -> i32;
}

#[allow(unsafe_code)]
fn open_stats(node: &Path) -> Result<DevState, String> {
    use std::os::fd::AsRawFd;
    let f = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(node)
        .map_err(|e| format!("cannot open the control node {}: {e}", node.display()))?;
    let mut out = HlOpenStats::default();
    let mut args = HlInfoArgs {
        return_pointer: std::ptr::addr_of_mut!(out) as u64,
        return_size: std::mem::size_of::<HlOpenStats>() as u32,
        op: HL_INFO_OPEN_STATS,
        arg: 0,
        pad: 0,
    };
    // SAFETY: `args` points at `out`, which lives across the call and is `return_size` bytes;
    // the information ioctl writes at most that many bytes there and reads only `args`.
    let rc = unsafe {
        ioctl(
            f.as_raw_fd(),
            DRM_IOCTL_HL_INFO,
            std::ptr::addr_of_mut!(args),
        )
    };
    if rc != 0 {
        return Err(format!(
            "the control node {} refused the open-stats query: {}",
            node.display(),
            std::io::Error::last_os_error()
        ));
    }
    Ok(DevState {
        active: out.is_compute_ctx_active != 0,
        in_release: out.compute_ctx_in_release != 0,
        opens: Some(out.open_counter),
    })
}

/// Processes (this one included) that hold `file` open.
fn scan_holders(file: &Path) -> Vec<u32> {
    let want = fs::canonicalize(file).unwrap_or_else(|_| file.to_path_buf());
    let mut out = Vec::new();
    let Ok(procs) = fs::read_dir("/proc") else {
        return out;
    };
    for p in procs.flatten() {
        let Some(pid) = p.file_name().to_str().and_then(|s| s.parse::<u32>().ok()) else {
            continue;
        };
        let Ok(fds) = fs::read_dir(p.path().join("fd")) else {
            continue;
        };
        if fds
            .flatten()
            .any(|fd| fs::read_link(fd.path()).is_ok_and(|l| l == want))
        {
            out.push(pid);
        }
    }
    out
}

pub fn device_state(c: &Control) -> Result<DevState, String> {
    match c {
        Control::Card => open_stats(&crate::media::probe::control_node()?.ok_or("no card's control node is on this machine")?),
        Control::Scan(f) => Ok(DevState {
            active: !scan_holders(f).is_empty(),
            in_release: false,
            opens: None,
        }),
    }
}

/// Waits up to `wait` for the device to show no compute context. `Err` carries what it shows.
pub fn wait_device_free(c: &Control, wait: Duration) -> Result<DevState, String> {
    let t0 = Instant::now();
    loop {
        let st = device_state(c)?;
        if st.free() {
            return Ok(st);
        }
        if t0.elapsed() >= wait {
            return Err(format!(
                "the device still shows {} after {} s",
                st.describe(),
                wait.as_secs()
            ));
        }
        thread::sleep(Duration::from_millis(250));
    }
}

// ---------------------------------------------------------------------------------------------
// The queue's files (read-only)
// ---------------------------------------------------------------------------------------------

fn kv(text: &str) -> HashMap<String, String> {
    text.lines()
        .filter_map(|l| l.split_once('='))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn num(m: &HashMap<String, String>, k: &str) -> Option<u64> {
    m.get(k).and_then(|v| v.trim().parse().ok())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Holder {
    pub owner: String,
    pub note: String,
    pub since: u64,
    pub lease_until: u64,
    pub lane: String,
    pub stuck: bool,
    pub yields: bool,
    pub progress: String,
    pub pid: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ticket {
    pub name: String,
    pub owner: String,
    pub note: String,
    pub lane: String,
    pub enqueued: u64,
    pub lease_min: u64,
    pub pid: u32,
}

/// The queue as its files say, the tickets in the order they get the card.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QueueView {
    pub holder: Option<Holder>,
    pub tickets: Vec<Ticket>,
}

impl QueueView {
    pub fn read(dir: &Path) -> Self {
        let holder = fs::read_to_string(dir.join("holder")).ok().map(|t| {
            let m = kv(&t);
            Holder {
                owner: m.get("owner").cloned().unwrap_or_default(),
                note: m.get("note").cloned().unwrap_or_default(),
                since: num(&m, "since").unwrap_or(0),
                lease_until: num(&m, "lease_until").unwrap_or(0),
                lane: m.get("lane").cloned().unwrap_or_else(|| "normal".into()),
                stuck: m.get("stuck").is_some_and(|v| !v.is_empty()),
                yields: m.get("yields").is_some_and(|v| v == "1"),
                progress: m.get("progress").cloned().unwrap_or_default(),
                pid: num(&m, "pid").unwrap_or(0) as u32,
            }
        });
        let mut tickets: Vec<Ticket> = fs::read_dir(dir.join("queue"))
            .map(|rd| {
                rd.flatten()
                    .filter_map(|e| {
                        let name = e.file_name().to_str()?.to_string();
                        let m = kv(&fs::read_to_string(e.path()).ok()?);
                        Some(Ticket {
                            owner: m.get("owner").cloned().unwrap_or_default(),
                            note: m.get("note").cloned().unwrap_or_default(),
                            lane: m.get("lane").cloned().unwrap_or_else(|| "normal".into()),
                            // (a ticket without its time has just been queued: it shortens no pause)
                            enqueued: num(&m, "enqueued").unwrap_or_else(now_unix),
                            lease_min: num(&m, "lease").unwrap_or(30),
                            pid: num(&m, "pid").unwrap_or(0) as u32,
                            name,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        // bytewise ticket order, then the queue's own run order where it wrote one
        tickets.sort_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));
        if let Ok(order) = fs::read_to_string(dir.join("order")) {
            let rank: HashMap<&str, usize> =
                order.lines().enumerate().map(|(i, n)| (n, i)).collect();
            tickets.sort_by_key(|t| rank.get(t.name.as_str()).copied().unwrap_or(usize::MAX));
        }
        Self { holder, tickets }
    }

    /// The holder record is this server's.
    fn held_by(&self, owner: &str, pid: u32) -> bool {
        self.holder
            .as_ref()
            .is_some_and(|h| h.owner == owner && h.pid == pid)
    }

    /// Index of this server's ticket (its waiter's parent is this process).
    pub fn position_of(&self, owner: &str, pid: u32) -> Option<usize> {
        self.tickets
            .iter()
            .position(|t| t.owner == owner && t.pid == pid)
    }

    /// Tickets of others, and how long the oldest of them has waited (seconds).
    pub fn others(&self, owner: &str, pid: u32, now: u64) -> (u64, u64) {
        let mut n = 0;
        let mut oldest = 0;
        for t in &self.tickets {
            if t.owner == owner && t.pid == pid {
                continue;
            }
            n += 1;
            oldest = oldest.max(now.saturating_sub(t.enqueued));
        }
        (n, oldest)
    }
}

/// Past holds per owner (`acct`: `end=.. owner=.. held_s=..` lines).
#[derive(Debug, Clone, Default)]
pub struct History {
    held: HashMap<String, Vec<u64>>,
}

impl History {
    pub fn read(dir: &Path) -> Self {
        let mut held: HashMap<String, Vec<u64>> = HashMap::new();
        if let Ok(t) = fs::read_to_string(dir.join("acct")) {
            for line in t.lines() {
                let m: HashMap<&str, &str> =
                    line.split(' ').filter_map(|f| f.split_once('=')).collect();
                if m.get("how").is_some_and(|h| *h == "unlocked-open") {
                    continue;
                }
                if let (Some(o), Some(h)) =
                    (m.get("owner"), m.get("held_s").and_then(|v| v.parse().ok()))
                {
                    held.entry((*o).to_string()).or_default().push(h);
                }
            }
        }
        Self { held }
    }

    /// The median of the owner's last eight holds (else of its agent's, the part before `/`).
    pub fn expected(&self, owner: &str) -> Option<u64> {
        let pick = |v: &Vec<u64>| -> u64 {
            let mut last: Vec<u64> = v.iter().rev().take(8).copied().collect();
            last.sort_unstable();
            last[last.len() / 2]
        };
        if let Some(v) = self.held.get(owner).filter(|v| !v.is_empty()) {
            return Some(pick(v));
        }
        let agent = owner.split('/').next().unwrap_or(owner);
        let all: Vec<u64> = self
            .held
            .iter()
            .filter(|(o, _)| o.split('/').next() == Some(agent))
            .flat_map(|(_, v)| v.iter().rev().take(8).copied())
            .collect();
        (!all.is_empty()).then(|| pick(&all))
    }
}

/// An estimate of when this server starts serving: seconds, and whether every part of it came
/// from past jobs (`history`) or at least one part from a lease (`lease`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Eta {
    pub secs: u64,
    pub from_history: bool,
}

/// The start time an estimate assumes before this process measured one.
const ASSUMED_START_S: u64 = 30;

/// The wait for the card: the holder's expected remaining time, every job ahead of `mine`, and
/// the server's own start (`start_s`: the last one measured). `None` while the card is STUCK.
pub fn estimate(
    view: &QueueView,
    hist: &History,
    mine: Option<usize>,
    now: u64,
    start_s: Option<f64>,
) -> Option<Eta> {
    let mut secs = start_s.map_or(ASSUMED_START_S, |s| s.max(0.0).round() as u64);
    let mut from_history = start_s.is_some();
    if let Some(h) = &view.holder {
        if h.stuck {
            return None;
        }
        let elapsed = now.saturating_sub(h.since);
        let lease_left = h.lease_until.saturating_sub(now);
        let short = (h.lane == "express" || h.lane == "priority") && !h.yields;
        let left = match hist.expected(&h.owner) {
            // a short lane is hard-capped at its lease
            Some(e) if short => e.saturating_sub(elapsed).min(lease_left),
            Some(e) => e.saturating_sub(elapsed),
            None if short => lease_left,
            None => {
                from_history = false;
                lease_left
            }
        };
        secs += left;
    }
    let ahead = mine.unwrap_or(view.tickets.len());
    for t in view.tickets.iter().take(ahead) {
        match hist.expected(&t.owner) {
            Some(e) => secs += e,
            None => {
                from_history = false;
                secs += t.lease_min * 60;
            }
        }
    }
    Some(Eta { secs, from_history })
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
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
    leaving: Option<Child>,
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

/// [`CardQueue::status`].
pub struct QueueStatus {
    /// The `card_queue` object of the engine endpoint.
    pub json: String,
    /// The state and the detail to show instead of the engine's own.
    pub show: Option<(&'static str, String)>,
    /// The queue's holder when it is not this server.
    pub other_holder: Option<String>,
    /// The place of this server's ticket in the line (1: next).
    pub position: Option<usize>,
    /// This server has the queue's lock.
    pub holds: bool,
    /// Other tickets in the queue.
    pub waiters: u64,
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

fn closing_text(c: Closing) -> &'static str {
    if c.lost {
        "the card queue no longer lists this server as the holder"
    } else if c.stopping {
        "the server stops"
    } else {
        "the engine is parked"
    }
}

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

const PR_SET_PDEATHSIG: i32 = 1;
const ESRCH: i32 = 3;
const SIGTERM: i32 = 15;

extern "C" {
    fn prctl(option: i32, ...) -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
    fn getppid() -> i32;
}

impl CardQueue {
    pub fn new(cfg: CardQueueConfig) -> Arc<Self> {
        let tool_v2 = Command::new(&cfg.tool)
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

    /// The engine is about to load: only where the state machine allows the device to be opened,
    /// and only onto a free device (never beside a context).
    pub fn begin_load(&self) -> Result<(), String> {
        {
            let mut g = self.lock();
            if let Some(err) = &g.teardown_failed {
                return Err(err.clone());
            }
            if !g.member.may_open() {
                return Err(format!(
                    "not opening the device: the server does not have the card's turn (card queue state: {})",
                    g.member.name()
                ));
            }
            g.loading = true;
        }
        let dev = wait_device_free(
            &self.cfg.control,
            Duration::from_secs(self.cfg.release_wait_s),
        )
        .map_err(|e| {
            format!("not opening the device: {e} (another process holds it outside the queue?)")
        })?;
        let lost = !self.holder_is_this_server();
        let g = self.lock();
        let c = g.closing(self.stopping(), lost);
        if !g.member.may_load(c, dev.active, dev.in_release) {
            return Err(format!("not opening the device: {}", closing_text(c)));
        }
        Ok(())
    }

    /// The load finished: held, or (failed) released through the device check.
    pub fn end_load(&self, ok: bool) {
        let mut g = self.lock();
        g.loading = false;
        g.opening_since = None;
        if g.member.state() != CsState::CsOpening {
            return;
        }
        if !ok && g.teardown_failed.is_some() {
            g.parked = true;
            g.stuck_reason = g.teardown_failed.clone();
            g.last_recheck = Some(Instant::now());
            g.member.apply(CsEvent::CsEvLoadFailed);
            g.member.apply(CsEvent::CsEvReleaseStuck);
            drop(g);
            self.changed();
            return;
        }
        if ok {
            g.member.apply(CsEvent::CsEvLoaded);
            drop(g);
            self.changed();
        } else {
            g.member.apply(CsEvent::CsEvLoadFailed);
            drop(g);
            self.finish_release("the engine did not load");
        }
    }

    /// A server that holds the card with no engine on it (the old engine of a model switch is
    /// dropped): reopen for the next model if the device is free and the lock still this
    /// server's (it is kept), else release. Nothing to do when the queue has just granted the card.
    pub fn reopen_if_held(&self) -> Result<(), String> {
        let latched = self.lock().teardown_failed.clone();
        if let Some(err) = latched {
            return Err(err);
        }
        if self.state() != CsState::CsHeld {
            return Ok(());
        }
        let dev = wait_device_free(
            &self.cfg.control,
            Duration::from_secs(self.cfg.release_wait_s),
        );
        let lost = !self.holder_is_this_server();
        let mut g = self.lock();
        let c = g.closing(self.stopping(), lost);
        let why = match &dev {
            Ok(d) if g.member.may_reopen(c, d.active, d.in_release) => {
                g.member.apply(CsEvent::CsEvReopen);
                g.opening_since = Some(Instant::now());
                drop(g);
                self.changed();
                return Ok(());
            }
            Ok(_) => closing_text(c).to_string(),
            Err(e) => format!("the previous model did not release the device: {e}"),
        };
        g.member.apply(CsEvent::CsEvYield);
        drop(g);
        self.finish_release("model switch");
        Err(why)
    }

    /// Records an unconfirmed device teardown, keeps the queue lock (`CsStuck`), and blocks
    /// automatic unlock or re-queueing until operator intervention.
    pub fn teardown_failed(&self, why: &str) {
        {
            let mut g = self.lock();
            g.parked = true;
            g.loading = false;
            g.opening_since = None;
            g.teardown_failed = Some(why.to_string());
            g.stuck_reason = Some(why.to_string());
            g.last_recheck = Some(Instant::now());
            match g.member.state() {
                CsState::CsOpening => {
                    g.member.apply(CsEvent::CsEvLoadFailed);
                    g.member.apply(CsEvent::CsEvReleaseStuck);
                }
                CsState::CsHeld => {
                    g.member.apply(CsEvent::CsEvYield);
                    g.member.apply(CsEvent::CsEvReleaseStuck);
                }
                CsState::CsYielding => {
                    g.member.apply(CsEvent::CsEvReleaseStuck);
                }
                _ => {}
            }
        }
        self.changed();
    }

    /// The engine was dropped (a yield, a park, the stop): give the card back through the device
    /// check.
    pub fn released_engine(&self, why: &str) {
        let latched = self.lock().teardown_failed.clone();
        if let Some(err) = latched {
            self.teardown_failed(&err);
            return;
        }
        let mut g = self.lock();
        g.member.apply(CsEvent::CsEvYield);
        let yielding = g.member.state() == CsState::CsYielding;
        drop(g);
        if yielding {
            self.finish_release(why);
        }
    }

    /// In `CsYielding`: wait for the device to be free, then give the lock back. While the queue
    /// lists this server as the holder (the device is busy, or the queue did not take the lock
    /// back) the server is stuck: the lock is kept (and renewed) and the release tried again.
    fn finish_release(&self, why: &str) {
        let wait = Duration::from_secs(self.cfg.release_wait_s);
        let dev = wait_device_free(&self.cfg.control, wait);
        let free = dev.as_ref().is_ok_and(DevState::free);
        let tf = self.lock().teardown_failed.is_some();
        let unlock_ok = crate::verified::ikl_queue_unlock_ok(free, tf);
        if self.lock().member.may_unlock(unlock_ok) {
            self.run_tool(&["unlock", "--owner", &self.cfg.owner], &[]);
        }
        let done = release_done(unlock_ok, self.holder_may_be_this_server());
        let released = match dev {
            _ if tf && !done => Err(self
                .lock()
                .teardown_failed
                .clone()
                .unwrap_or_else(|| "device teardown failed".into())),
            _ if done => Ok(()),
            Err(e) => Err(e),
            Ok(_) => Err("the queue did not take the lock back".to_string()),
        };
        let mut g = self.lock();
        match released {
            Ok(()) => {
                g.stuck_reason = None;
                if g.member.apply(CsEvent::CsEvReleased).unlock {
                    eprintln!("[card] gave the card back ({why})");
                }
            }
            Err(e) => {
                if g.stuck_reason.is_none() {
                    eprintln!("[card] STUCK after {why}: {e}; the lock is kept and the release tried again");
                }
                g.stuck_reason = Some(e);
                g.last_recheck = Some(Instant::now());
                g.member.apply(CsEvent::CsEvReleaseStuck);
            }
        }
        drop(g);
        self.changed();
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

    /// What the idle rules see: `active` requests run, `queued` wait for their turn.
    fn idle_facts(&self, g: &mut Inner, active: u64, queued: u64, hold: bool, idle_s: u64) -> IdleFacts {
        self.refresh_view(g, Duration::from_secs(2));
        let (waiters, waited_s) = g
            .view
            .others(&self.cfg.owner, std::process::id(), now_unix());
        IdleFacts {
            // a load that has begun or waits (a model switch from the engine endpoint included)
            // counts like a request
            active: active.saturating_add(g.wanted),
            queued,
            hold,
            // a lock that was broken from outside goes like an explicit park
            park: g.lost,
            waiters,
            idle_s,
            waited_s,
        }
    }

    /// The oldest waiting job has waited `--card-fair-max-wait`: no request may start until
    /// the card has gone back ([`max_wait_due`]).
    pub fn max_wait_due(&self, hold: bool) -> bool {
        let mut g = self.lock();
        let facts = self.idle_facts(&mut g, 0, 0, hold, 0);
        max_wait_due(g.member.state(), &facts, &self.cfg.limits)
    }

    /// What the idle rules see now, and their verdict: `active` requests run, `queued` wait for
    /// their turn.
    pub fn idle_verdict(&self, active: u64, queued: u64, hold: bool, idle_s: u64) -> Option<String> {
        let mut g = self.lock();
        let facts = self.idle_facts(&mut g, active, queued, hold, idle_s);
        if !idle_releases(g.member.state(), &facts, &self.cfg.limits) {
            return None;
        }
        let between = max_wait_due(g.member.state(), &facts, &self.cfg.limits);
        let (waiters, waited_s) = (facts.waiters, facts.waited_s);
        if g.lost {
            return Some("the queue no longer lists this server as the holder".into());
        }
        Some(
            match g.view.tickets.iter().find(|t| t.owner != self.cfg.owner) {
                Some(t) if waiters > 0 && between => format!(
                    "yielded the card to {} between two requests: it had waited {} s, the most --card-fair-max-wait allows",
                    t.owner, waited_s
                ),
                Some(t) if waiters > 0 => format!(
                    "yielded the card to {} (waiting {} s) after {idle_s} s idle",
                    t.owner, waited_s
                ),
                _ => format!("idle release after {idle_s} s with nobody waiting"),
            },
        )
    }

    fn refresh_view(&self, g: &mut Inner, max_age: Duration) {
        if g.view_at.is_some_and(|t| t.elapsed() < max_age) {
            return;
        }
        g.view = QueueView::read(&self.cfg.dir);
        g.history = History::read(&self.cfg.dir);
        g.view_at = Some(Instant::now());
    }

    /// Where the server stands, for the engine endpoint and the clients that wait.
    pub fn status(&self, start_s: Option<f64>) -> QueueStatus {
        let mut g = self.lock();
        self.refresh_view(&mut g, Duration::from_secs(1));
        let pid = std::process::id();
        let now = now_unix();
        let mine = g.view.position_of(&self.cfg.owner, pid);
        let st = g.member.state();
        let eta = estimate(&g.view, &g.history, mine, now, start_s);
        let (waiters, waited) = g.view.others(&self.cfg.owner, pid, now);
        let holder = g.view.holder.as_ref().filter(|h| h.owner != self.cfg.owner);
        let jq = crate::json::quote_json;
        let mut out = format!(
            "{{\"enabled\":true,\"member\":{},\"owner\":{},\"lane\":{},\"waiters\":{waiters},\"oldest_wait_s\":{waited}",
            jq(state_name(st)),
            jq(&self.cfg.owner),
            jq(self.lane_with(g.tool_v2).name()),
        );
        out.push_str(&format!(
            ",\"position\":{},\"eta_s\":{},\"eta_basis\":{}",
            mine.map_or("null".into(), |p| (p + 1).to_string()),
            eta.map_or("null".into(), |e| e.secs.to_string()),
            eta.map_or("null".into(), |e| jq(if e.from_history {
                "history"
            } else {
                "lease"
            })),
        ));
        match holder {
            Some(h) => out.push_str(&format!(
                ",\"holder\":{{\"owner\":{},\"note\":{},\"for_s\":{},\"lease_left_s\":{},\"lane\":{},\"stuck\":{},\"progress\":{}}}",
                jq(&h.owner),
                jq(&h.note),
                now.saturating_sub(h.since),
                h.lease_until.saturating_sub(now),
                jq(&h.lane),
                h.stuck,
                jq(&h.progress)
            )),
            None => out.push_str(",\"holder\":null"),
        }
        out.push_str(&format!(
            ",\"limits\":{{\"idle_yield_s\":{},\"fair_wait_s\":{},\"fair_pause_s\":{},\"idle_release_s\":{},\"fair_max_wait_s\":{}}}",
            self.cfg.limits.yield_s,
            self.cfg.limits.fair_s,
            self.cfg.limits.pause_s,
            self.cfg.limits.release_s,
            self.cfg.limits.max_wait_s
        ));
        if let Some(e) = &g.error {
            out.push_str(&format!(",\"last_error\":{}", jq(e)));
        }
        if let Some(r) = &g.stuck_reason {
            out.push_str(&format!(",\"stuck\":{}", jq(r)));
        }
        out.push('}');
        let show = match st {
            CsState::CsQueued => {
                let pos = mine.map_or("in the queue".to_string(), |p| {
                    format!("position {}", p + 1)
                });
                let about = match eta {
                    Some(e) if e.from_history => format!(", about {} s", e.secs),
                    Some(e) => format!(", at most about {} s (from leases)", e.secs),
                    None => String::from(", the card is STUCK: a person decides"),
                };
                let who = holder.map_or(String::new(), |h| format!("; {} has it", h.owner));
                Some(("queued", format!("waiting for the card, {pos}{about}{who}")))
            }
            CsState::CsStuck => Some((
                "stuck",
                format!(
                    "the engine was dropped but {}; the lock is kept and the release tried again",
                    g.stuck_reason.clone().unwrap_or_default()
                ),
            )),
            _ => None,
        };
        QueueStatus {
            json: out,
            show,
            other_holder: holder.map(|h| h.owner.clone()),
            position: mine.map(|p| p + 1),
            holds: g.member.holds_lock(),
            waiters,
        }
    }

    /// The queue's tool, on the state directory this server reads.
    fn tool(&self) -> Command {
        let mut c = Command::new(&self.cfg.tool);
        c.env("GAUDI_CARDLOCK_DIR", &self.cfg.dir);
        c
    }

    fn run_tool(&self, args: &[&str], env: &[(&str, &str)]) -> bool {
        let mut c = self.tool();
        c.args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        for (k, v) in env {
            c.env(k, v);
        }
        match c.output() {
            Ok(o) if o.status.success() => true,
            Ok(o) => {
                eprintln!(
                    "[card] {} {} failed ({}): {}",
                    self.cfg.tool.display(),
                    args.first().copied().unwrap_or(""),
                    o.status,
                    String::from_utf8_lossy(&o.stderr).trim()
                );
                false
            }
            Err(e) => {
                eprintln!("[card] cannot run {}: {e}", self.cfg.tool.display());
                false
            }
        }
    }

    /// The holder record names this process: the grant reached it (a waiter stopped between the
    /// grant and its exit included).
    fn holder_is_this_server(&self) -> bool {
        QueueView::read(&self.cfg.dir).held_by(&self.cfg.owner, std::process::id())
    }

    /// The holder record may name this process: it does, or it cannot be read. What ends the
    /// server's claim on the lock asks this; what opens the device asks
    /// [`Self::holder_is_this_server`].
    fn holder_may_be_this_server(&self) -> bool {
        match fs::read_to_string(self.cfg.dir.join("holder")) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            // (a record without an owner is not a holder the queue wrote whole)
            Ok(t) if kv(&t).get("owner").is_some_and(|o| !o.is_empty()) => {
                self.holder_is_this_server()
            }
            _ => true,
        }
    }

    /// What a client is shown of the line: the position, the tickets and the holder.
    fn line_of(&self, g: &Inner) -> (Option<usize>, usize, Option<String>) {
        (
            g.view.position_of(&self.cfg.owner, std::process::id()),
            g.view.tickets.len(),
            g.view.holder.as_ref().map(|h| h.owner.clone()),
        )
    }

    /// What a request that waits for the card is told, while it does, with the place in line.
    pub fn waiting_text(&self, start_s: Option<f64>) -> Option<(Option<usize>, String)> {
        let st = self.status(start_s);
        st.show.map(|(_, d)| (st.position, d))
    }

    #[allow(unsafe_code)]
    fn spawn_waiter(&self, tool_v2: bool) -> Result<Child, String> {
        let lease = self.cfg.lease_min.to_string();
        let mut c = self.tool();
        c.args([
            "lock",
            "--owner",
            &self.cfg.owner,
            "--lease",
            &lease,
            "--note",
            // The queue tool keeps this note on the holder through loading,
            // generation and idle periods. Its ticket already shows who waits.
            "inference server",
        ]);
        // the grant itself is the first heartbeat: a server that dies before it renews is seen
        c.env("GAUDI_CARD_BEAT", "1");
        match self.lane_with(tool_v2) {
            CardLane::User => {
                c.arg("--priority").env("GAUDI_CARD_YIELDS", "1");
            }
            CardLane::Express => {
                c.arg("--express");
            }
            CardLane::Normal => {}
        }
        c.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let server = std::process::id() as i32;
        // SAFETY: `prctl(PR_SET_PDEATHSIG)` and `getppid` are async-signal-safe and touch only the
        // child.
        unsafe {
            c.pre_exec(move || {
                prctl(PR_SET_PDEATHSIG, SIGTERM as u64, 0, 0, 0);
                // (a server that died before the call above sends no signal)
                if getppid() != server {
                    return Err(std::io::Error::from_raw_os_error(ESRCH));
                }
                Ok(())
            });
        }
        c.spawn().map_err(|e| {
            format!(
                "cannot start the card queue's waiter ({}): {e}",
                self.cfg.tool.display()
            )
        })
    }

    fn run(self: Arc<Self>) {
        loop {
            self.tick();
            if self.stopping() {
                let g = self.lock();
                let opening = g.member.state() == CsState::CsOpening;
                if g.waiter.is_none() && g.leaving.is_none() && !g.member.has_ticket() && !opening {
                    break;
                }
            }
            let g = self.lock();
            let _ = self.cv.wait_timeout(g, Duration::from_millis(250)).unwrap();
        }
    }

    #[allow(unsafe_code)]
    fn tick(&self) {
        let stopping = self.stopping();
        let mut g = self.lock();
        let mut changed = false;
        let mut late_grant = false;
        // a waiter that was told to leave: granted after all, or gone
        let left = g.leaving.as_mut().and_then(|c| c.try_wait().ok().flatten());
        if let Some(status) = left {
            g.leaving = None;
            if granted(status.success(), self.holder_is_this_server()) {
                // the grant came first: give the card back without opening
                g.member.apply(CsEvent::CsEvGranted);
                late_grant = true;
            }
            eprintln!("[card] left the queue (no request waits for the card)");
            changed = true;
        }
        let wants = wants_ticket(
            g.wanted,
            g.blocked_until.is_some_and(|t| Instant::now() < t),
            g.leaving.is_some(),
            g.parked,
            stopping,
        );
        match g.member.state() {
            CsState::CsOff if wants => {
                if g.member.apply(CsEvent::CsEvWant).join_queue {
                    match self.spawn_waiter(g.tool_v2) {
                        Ok(c) => {
                            g.waiter = Some(c);
                            g.queued_since = Some(Instant::now());
                            g.view_at = None;
                            eprintln!(
                                "[card] queued for the card ({} lane)",
                                self.lane_with(g.tool_v2).name()
                            );
                        }
                        Err(e) => {
                            g.member.apply(CsEvent::CsEvRefused);
                            g.refuse(e);
                        }
                    }
                }
                changed = true;
            }
            CsState::CsQueued => {
                let done = g.waiter.as_mut().and_then(|c| c.try_wait().ok().flatten());
                if let Some(status) = done {
                    g.waiter = None;
                    if granted(status.success(), self.holder_is_this_server()) {
                        if g.member.apply(CsEvent::CsEvGranted).open {
                            g.opening_since = Some(Instant::now());
                            g.last_beat = None;
                            g.error = None;
                            g.lost = false;
                            eprintln!(
                                "[card] the queue granted the card after {:.1} s",
                                g.queued_since.map_or(0.0, |t| t.elapsed().as_secs_f64())
                            );
                        }
                    } else {
                        g.member.apply(CsEvent::CsEvRefused);
                        g.refuse(match status.code() {
                            Some(9) => "the card is STUCK in the card queue: a person decides (see the queue's status)".into(),
                            Some(c) => format!("the card queue refused the ticket (exit {c})"),
                            None => "the card queue's waiter was stopped by a signal".into(),
                        });
                    }
                    changed = true;
                } else if !wants {
                    if g.member.apply(CsEvent::CsEvCancel).leave_queue {
                        if let Some(c) = g.waiter.take() {
                            // SAFETY: `kill` signals our own child, whose pid is still ours to
                            // wait on.
                            unsafe {
                                kill(c.id() as i32, SIGTERM);
                            }
                            g.leaving = Some(c);
                        }
                    }
                    changed = true;
                }
            }
            CsState::CsOpening => {
                // a grant that no request uses (all cancelled meanwhile, the server stops) is given
                // back
                let since = g.opening_since.map_or(0, |t| t.elapsed().as_secs());
                let c = g.closing(stopping, false);
                if abandons_open(g.loading, g.wanted, since, OPEN_GRACE_S, c) {
                    g.member.apply(CsEvent::CsEvLoadFailed);
                    late_grant = true;
                }
            }
            CsState::CsStuck => {
                if g.last_recheck.map_or(true, |t| {
                    t.elapsed() >= Duration::from_secs(self.cfg.recheck_s)
                }) {
                    g.last_recheck = Some(Instant::now());
                    // (a lock broken meanwhile is released whatever the next job has on the
                    // device; a recorded teardown failure keeps the lock unless externally broken)
                    let free = device_state(&self.cfg.control).is_ok_and(|d| d.free());
                    let unlock_ok =
                        crate::verified::ikl_queue_unlock_ok(free, g.teardown_failed.is_some());
                    if unlock_ok || release_done(unlock_ok, self.holder_may_be_this_server()) {
                        g.member.apply(CsEvent::CsEvRecheck);
                        late_grant = true;
                    }
                }
            }
            _ => {}
        }
        let beat = g.member.holds_lock()
            && g.last_beat.map_or(true, |t| {
                t.elapsed() >= Duration::from_secs(self.cfg.beat_s)
            });
        if beat {
            g.last_beat = Some(Instant::now());
        }
        if g.member.has_ticket() {
            let before = self.line_of(&g);
            self.refresh_view(&mut g, Duration::from_secs(1));
            changed |= before != self.line_of(&g);
        }
        drop(g);
        if late_grant {
            self.finish_release("a grant nobody needed any more");
        }
        if beat {
            let lease = self.cfg.lease_min.to_string();
            let renewed = self.run_tool(
                &["renew", "--owner", &self.cfg.owner, "--lease", &lease],
                &[("GAUDI_CARD_BEAT", "1")],
            );
            if lock_lost(renewed, self.holder_may_be_this_server()) {
                let mut g = self.lock();
                if g.member.holds_lock() && !g.lost {
                    g.lost = true;
                    eprintln!("[card] the queue no longer lists this server as the holder (broken from outside?): the engine is released as soon as no request runs");
                }
            }
        }
        if changed {
            self.changed();
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("gaudium-cardq-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(d.join("queue")).unwrap();
        d
    }

    #[test]
    fn the_view_follows_the_queues_run_order_and_finds_this_server() {
        let d = dir("view");
        let me = std::process::id();
        fs::write(
            d.join("holder"),
            "owner=dev/a\nnote=sweep\nsince=1000\nlease_until=2800\nlane=normal\n",
        )
        .unwrap();
        fs::write(
            d.join("queue/1100.5.1"),
            "owner=dev/b\nlease=20\nlane=normal\nenqueued=1100\npid=5\n",
        )
        .unwrap();
        fs::write(
            d.join(format!("queue/0.0.1200.{me}.7")),
            format!("owner=server/g\nlease=10\nlane=priority\nenqueued=1200\npid={me}\n"),
        )
        .unwrap();
        let v = QueueView::read(&d);
        assert_eq!(
            v.tickets[0].owner, "server/g",
            "bytewise: the user lane sorts first"
        );
        assert_eq!(v.position_of("server/g", me), Some(0));
        assert_eq!(v.others("server/g", me, 1300), (1, 200));
        fs::write(d.join("order"), format!("1100.5.1\n0.0.1200.{me}.7\n")).unwrap();
        let v = QueueView::read(&d);
        assert_eq!(
            v.position_of("server/g", me),
            Some(1),
            "the queue's own order wins"
        );
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn the_state_directory_follows_the_tool() {
        let d = dir("tooldir");
        fs::create_dir_all(d.join("bin")).unwrap();
        fs::create_dir_all(d.join("links")).unwrap();
        fs::write(d.join("bin/queue-tool"), "").unwrap();
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(d.join("bin/queue-tool"), fs::Permissions::from_mode(0o755)).unwrap();
        // earlier on PATH, but not executable: passed over
        fs::create_dir_all(d.join("plain/bin")).unwrap();
        fs::write(d.join("plain/bin/queue-tool"), "").unwrap();
        std::os::unix::fs::symlink(d.join("bin/queue-tool"), d.join("links/queue-tool")).unwrap();
        let want = fs::canonicalize(&d).unwrap();
        let path = std::ffi::OsString::from(format!(
            "/nonexistent:{}:{}",
            d.join("plain/bin").display(),
            d.join("links").display()
        ));
        let of = |t: &Path| CardQueueConfig::dir_of_tool(t, &path);
        assert_eq!(
            of(Path::new("queue-tool")).unwrap(),
            want,
            "a bare name is found on PATH"
        );
        assert_eq!(of(&d.join("links/queue-tool")).unwrap(), want);
        assert!(
            of(Path::new("no-such-tool")).is_err(),
            "never the working directory"
        );
        assert!(of(Path::new("./queue-tool")).is_err());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn the_estimate_uses_past_jobs_else_leases() {
        let d = dir("eta");
        fs::write(
            d.join("holder"),
            "owner=dev/a\nsince=1000\nlease_until=2800\nlane=normal\n",
        )
        .unwrap();
        fs::write(
            d.join("queue/1100.5.1"),
            "owner=joe/b\nlease=20\nlane=normal\nenqueued=1100\npid=5\n",
        )
        .unwrap();
        fs::write(
            d.join("queue/1200.6.1"),
            "owner=server/g\nlease=10\nlane=normal\nenqueued=1200\npid=6\n",
        )
        .unwrap();
        let v = QueueView::read(&d);
        let none = History::default();
        // no history: the holder's lease left (1800 - 300) + joe/b's lease 20 min + start 30
        let e = estimate(&v, &none, Some(1), 1300, Some(30.0)).unwrap();
        assert_eq!(
            e,
            Eta {
                secs: 1500 + 1200 + 30,
                from_history: false
            }
        );
        fs::write(
            d.join("acct"),
            "end=1 owner=dev/a lane=normal held_s=400 waited_s=0 opens=1 how=unlock group=\n\
             end=2 owner=dev/a lane=normal held_s=600 waited_s=0 opens=1 how=unlock group=\n\
             end=3 owner=dev/a lane=normal held_s=500 waited_s=0 opens=1 how=unlock group=\n\
             end=4 owner=joe/b2 lane=normal held_s=90 waited_s=0 opens=1 how=unlock group=\n",
        )
        .unwrap();
        let h = History::read(&d);
        assert_eq!(h.expected("dev/a"), Some(500));
        assert_eq!(
            h.expected("joe/b"),
            Some(90),
            "an owner without history: its agent's"
        );
        let e = estimate(&v, &h, Some(1), 1300, Some(30.0)).unwrap();
        assert_eq!(
            e,
            Eta {
                secs: 200 + 90 + 30,
                from_history: true
            }
        );
        fs::write(
            d.join("holder"),
            "owner=dev/a\nsince=1000\nlease_until=2800\nstuck=1700\n",
        )
        .unwrap();
        assert_eq!(
            estimate(&QueueView::read(&d), &h, Some(1), 1300, Some(30.0)),
            None
        );
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_short_lane_holder_is_capped_at_its_lease() {
        let v = QueueView {
            holder: Some(Holder {
                owner: "dev/x".into(),
                note: String::new(),
                since: 1000,
                lease_until: 1300,
                lane: "express".into(),
                stuck: false,
                yields: false,
                progress: String::new(),
                pid: 7,
            }),
            tickets: vec![],
        };
        let e = estimate(&v, &History::default(), None, 1100, Some(0.0)).unwrap();
        assert_eq!(
            e,
            Eta {
                secs: 200,
                from_history: true
            }
        );
    }

    #[test]
    fn the_scan_check_sees_a_process_holding_a_fake_device() {
        let d = dir("scan");
        let dev = d.join("accel0");
        fs::write(&dev, "").unwrap();
        let c = Control::Scan(dev.clone());
        assert!(device_state(&c).unwrap().free());
        let held = Holding::open(&dev);
        assert!(!device_state(&c).unwrap().free());
        assert!(wait_device_free(&c, Duration::from_millis(100)).is_err());
        drop(held);
        assert!(wait_device_free(&c, Duration::from_secs(2)).is_ok());
        let _ = fs::remove_dir_all(&d);
    }

    /// A queue tool for the tests: `lock` waits for `grant` in its directory and writes the holder
    /// record, as the real one does; `deaf` makes it ignore TERM, `refuse` exits 9.
    pub(crate) fn fake_tool(d: &Path) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let tool = d.join("tool");
        fs::write(
            &tool,
            format!(
                r#"#!/bin/bash
D='{}'
case "$1" in
version) echo "gaudi-card 2 (test)" ;;
lock)
    echo "lock $* [$GAUDI_CARDLOCK_DIR]" >> "$D/calls"
    T="$D/queue/0.0.1.$$.1"
    # (before the ticket: a caller that sees it may send TERM at once)
    if [ -e "$D/deaf" ]; then trap '' TERM; else trap 'rm -f "$T"; exit 143' TERM; fi
    printf 'owner=%s\npid=%s\nlane=priority\nlease=10\nenqueued=1\n' "$3" "$PPID" > "$T"
    while [ ! -e "$D/grant" ]; do [ -e "$D/refuse" ] && {{ rm -f "$T"; exit 9; }}; sleep 0.05; done
    rm -f "$D/grant" "$T"
    printf 'owner=%s\npid=%s\nsince=1\nlease_until=9999999999\nlane=priority\nyields=1\n' "$3" "$PPID" > "$D/holder" ;;
renew) grep -q "^owner=$3$" "$D/holder" 2>/dev/null || exit 2 ;;
unlock) [ -e "$D/nounlock" ] && exit 2; echo unlock >> "$D/calls"; rm -f "$D/holder" ;;
esac
"#,
                d.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&tool, fs::Permissions::from_mode(0o755)).unwrap();
        // a child another test forked meanwhile may still hold the file open for writing, and
        // then it cannot be run yet
        until("the tool runs", || {
            Command::new(&tool).arg("version").output().is_ok()
        });
        tool
    }

    pub(crate) fn test_config(d: &Path) -> CardQueueConfig {
        fs::write(d.join("accel0"), "").unwrap();
        CardQueueConfig {
            tool: fake_tool(d),
            dir: d.to_path_buf(),
            owner: "server/test".into(),
            lease_min: 10,
            lane: CardLane::User,
            limits: IdleLimits {
                yield_s: 60,
                pause_s: 10,
                fair_s: 600,
                release_s: 0,
                max_wait_s: 0,
            },
            control: Control::Scan(d.join("accel0")),
            beat_s: 1,
            release_wait_s: 1,
            recheck_s: 1,
        }
    }

    pub(crate) fn grant_test_turn(q: &CardQueue) {
        let mut g = q.lock();
        g.member.apply(CsEvent::CsEvWant);
        g.member.apply(CsEvent::CsEvGranted);
        g.member.apply(CsEvent::CsEvLoaded);
    }

    pub(crate) fn lose_test_turn(q: &CardQueue) {
        q.lock().lost = true;
    }

    fn queue(name: &str) -> (PathBuf, Arc<CardQueue>) {
        let d = dir(name);
        let q = CardQueue::new(test_config(&d));
        q.start();
        (d, q)
    }

    fn until(what: &str, f: impl Fn() -> bool) {
        // Ends as soon as `f` holds: the limit only has to outlast a loaded host.
        let t0 = Instant::now();
        while !f() {
            assert!(t0.elapsed() < Duration::from_secs(60), "{what}");
            thread::sleep(Duration::from_millis(20));
        }
    }

    fn calls(d: &Path) -> String {
        fs::read_to_string(d.join("calls")).unwrap_or_default()
    }

    /// A process that holds the fake device until it is dropped.
    struct Holding(Child);
    impl Holding {
        fn open(dev: &Path) -> Self {
            let c = Command::new("bash")
                .arg("-c")
                .arg(format!("exec 3<'{}'; exec sleep 60", dev.display()))
                .spawn()
                .unwrap();
            until("the fake device is held", || !scan_holders(dev).is_empty());
            Self(c)
        }
    }
    impl Drop for Holding {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    #[test]
    fn a_request_waits_for_the_grant_loads_and_the_lock_goes_back_after_the_device_check() {
        let (d, q) = queue("grant");
        assert!(q
            .begin_load()
            .unwrap_err()
            .contains("does not have the card's turn"));
        let w = q.want();
        until("queued", || q.state() == CsState::CsQueued);
        until("a ticket", || {
            fs::read_dir(d.join("queue")).unwrap().count() == 1
        });
        assert!(calls(&d).contains("--priority"), "{}", calls(&d));
        assert!(calls(&d).contains("--note inference server "));
        // the tool works on the directory the server reads, whatever the environment says
        assert!(
            calls(&d).contains(&format!("[{}]", d.display())),
            "{}",
            calls(&d)
        );
        let st = q.status(None);
        assert_eq!(st.show.as_ref().unwrap().0, "queued", "{:?}", st.show);
        fs::write(d.join("grant"), "").unwrap();
        q.wait_turn(&|| false).unwrap();
        q.begin_load().unwrap();
        q.end_load(true);
        drop(w);
        assert!(q.status(None).holds && q.state() == CsState::CsHeld);
        assert!(!calls(&d).contains("unlock"));
        // the engine is dropped but something still holds the device: the lock is kept
        let held = Holding::open(&d.join("accel0"));
        q.released_engine("test");
        assert_eq!(q.state(), CsState::CsStuck);
        assert!(!calls(&d).contains("unlock") && d.join("holder").exists());
        assert!(q.wait_turn(&|| false).unwrap_err().contains("stuck"));
        drop(held);
        until("the recheck gives the lock back", || {
            q.state() == CsState::CsOff
        });
        until("unlocked", || calls(&d).contains("unlock"));
        q.shutdown();
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn an_unlock_that_fails_is_tried_again_with_the_lock_kept() {
        let (d, q) = queue("nounlock");
        fs::write(d.join("nounlock"), "").unwrap();
        let w = q.want();
        fs::write(d.join("grant"), "").unwrap();
        q.wait_turn(&|| false).unwrap();
        q.begin_load().unwrap();
        q.end_load(true);
        drop(w);
        q.released_engine("test");
        assert_eq!(q.state(), CsState::CsStuck);
        assert!(d.join("holder").exists());
        // no second ticket behind this server's own lock
        let w = q.want();
        assert!(q
            .wait_turn(&|| false)
            .unwrap_err()
            .contains("did not take the lock back"));
        drop(w);
        fs::remove_file(d.join("nounlock")).unwrap();
        until("unlocked", || {
            q.state() == CsState::CsOff && !d.join("holder").exists()
        });
        q.shutdown();
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_busy_device_is_never_opened_even_with_the_grant() {
        let (d, q) = queue("busy");
        let w = q.want();
        fs::write(d.join("grant"), "").unwrap();
        q.wait_turn(&|| false).unwrap();
        let held = Holding::open(&d.join("accel0"));
        assert!(q
            .begin_load()
            .unwrap_err()
            .contains("not opening the device"));
        q.end_load(false);
        assert_eq!(
            q.state(),
            CsState::CsStuck,
            "the failed load keeps the lock on a busy device"
        );
        drop(held);
        drop(w);
        until("given back", || q.state() == CsState::CsOff);
        q.shutdown();
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_cancelled_wait_leaves_the_queue() {
        let (d, q) = queue("cancel");
        let w = q.want();
        until("a ticket", || {
            fs::read_dir(d.join("queue")).unwrap().count() == 1
        });
        assert!(q.wait_turn(&|| true).unwrap_err().contains("cancelled"));
        drop(w);
        until("the ticket is gone", || {
            fs::read_dir(d.join("queue")).unwrap().count() == 0
        });
        assert_eq!(q.state(), CsState::CsOff);
        // and the next request queues again
        let w = q.want();
        until("queued again", || {
            calls(&d).matches("lock --owner").count() == 2
        });
        drop(w);
        q.shutdown();
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_grant_that_comes_after_the_cancel_is_given_back_unopened() {
        let (d, q) = queue("late");
        fs::write(d.join("deaf"), "").unwrap();
        let w = q.want();
        until("a ticket", || {
            fs::read_dir(d.join("queue")).unwrap().count() == 1
        });
        drop(w);
        until("cancelled", || q.state() == CsState::CsOff);
        // no second waiter while the first one still has its ticket
        let w = q.want();
        thread::sleep(Duration::from_millis(600));
        assert_eq!(calls(&d).matches("lock --owner").count(), 1);
        drop(w);
        fs::write(d.join("grant"), "").unwrap();
        until("given back", || calls(&d).contains("unlock"));
        // (the state leaves CsYielding once the unlock has returned)
        until("off again", || q.state() == CsState::CsOff);
        assert!(!d.join("holder").exists());
        q.shutdown();
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn an_unused_grant_goes_back() {
        let (d, q) = queue("unused");
        fs::write(d.join("grant"), "").unwrap();
        let w = q.want();
        until("granted", || q.state() == CsState::CsOpening);
        drop(w);
        until("given back", || {
            q.state() == CsState::CsOff && calls(&d).contains("unlock")
        });
        q.shutdown();
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_stopping_server_gives_an_unused_grant_back_and_loads_nothing() {
        let (d, q) = queue("stop");
        fs::write(d.join("grant"), "").unwrap();
        let w = q.want();
        q.wait_turn(&|| false).unwrap();
        // a request still waits, and the load has not begun
        q.shutdown();
        assert_eq!(q.state(), CsState::CsOff);
        assert!(calls(&d).contains("unlock") && !d.join("holder").exists());
        assert!(q.begin_load().is_err());
        drop(w);
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_load_that_waits_for_the_device_while_the_server_stops_opens_nothing() {
        let (d, q) = queue("stopload");
        fs::write(d.join("grant"), "").unwrap();
        let w = q.want();
        q.wait_turn(&|| false).unwrap();
        let held = Holding::open(&d.join("accel0"));
        thread::scope(|s| {
            let load = s.spawn(|| {
                let r = q.begin_load();
                q.end_load(false);
                r
            });
            until("the load has begun", || q.lock().loading);
            q.stop();
            drop(held);
            assert!(load.join().unwrap().unwrap_err().contains("server stops"));
        });
        q.shutdown();
        assert!(q.state() == CsState::CsOff && !d.join("holder").exists());
        drop(w);
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_parked_server_gives_its_grant_back_and_opens_nothing() {
        let (d, q) = queue("parkgrant");
        fs::write(d.join("grant"), "").unwrap();
        let w = q.want();
        q.wait_turn(&|| false).unwrap();
        q.set_parked(true);
        until("given back", || {
            q.state() == CsState::CsOff && calls(&d).contains("unlock")
        });
        assert!(q.begin_load().is_err());
        drop(w);
        q.shutdown();
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_lock_broken_while_held_is_released_under_the_next_job() {
        let (d, q) = queue("brokenbusy");
        let w = q.want();
        fs::write(d.join("grant"), "").unwrap();
        q.wait_turn(&|| false).unwrap();
        q.begin_load().unwrap();
        q.end_load(true);
        drop(w);
        // the next job has the lock and is on the device
        fs::write(
            d.join("holder"),
            "owner=dev/other\npid=1\nsince=1\nlease_until=2\n",
        )
        .unwrap();
        let held = Holding::open(&d.join("accel0"));
        q.released_engine("test");
        assert_eq!(q.state(), CsState::CsOff, "not stuck behind another's job");
        assert!(!calls(&d).contains("unlock") && d.join("holder").exists());
        drop(held);
        q.shutdown();
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_holder_record_that_cannot_be_read_keeps_the_lock() {
        let (d, q) = queue("unreadable");
        let w = q.want();
        fs::write(d.join("grant"), "").unwrap();
        q.wait_turn(&|| false).unwrap();
        q.begin_load().unwrap();
        q.end_load(true);
        drop(w);
        let record = fs::read_to_string(d.join("holder")).unwrap();
        fs::write(d.join("holder"), "").unwrap();
        let held = Holding::open(&d.join("accel0"));
        q.released_engine("test");
        assert_eq!(q.state(), CsState::CsStuck);
        fs::write(d.join("holder"), record).unwrap();
        drop(held);
        until("given back", || {
            q.state() == CsState::CsOff && !d.join("holder").exists()
        });
        q.shutdown();
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_stuck_server_whose_lock_is_broken_is_free_under_the_next_job() {
        let (d, q) = queue("stuckbroken");
        let w = q.want();
        fs::write(d.join("grant"), "").unwrap();
        q.wait_turn(&|| false).unwrap();
        q.begin_load().unwrap();
        q.end_load(true);
        drop(w);
        let held = Holding::open(&d.join("accel0"));
        q.released_engine("test");
        assert_eq!(q.state(), CsState::CsStuck);
        fs::write(
            d.join("holder"),
            "owner=dev/other\npid=1\nsince=1\nlease_until=2\n",
        )
        .unwrap();
        until("not stuck", || q.state() == CsState::CsOff);
        assert!(!calls(&d).contains("unlock") && d.join("holder").exists());
        drop(held);
        q.shutdown();
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_refusal_fails_the_waiting_request_with_the_reason_and_the_next_one_queues() {
        let (d, q) = queue("refuse");
        fs::write(d.join("refuse"), "").unwrap();
        let w = q.want();
        let e = q.wait_turn(&|| false).unwrap_err();
        assert!(e.contains("STUCK"), "{e}");
        fs::remove_file(d.join("refuse")).unwrap();
        // also while the first request still counts (overlapping requests never block the queue)
        let w2 = q.want();
        fs::write(d.join("grant"), "").unwrap();
        q.wait_turn(&|| false).unwrap();
        drop((w, w2));
        q.shutdown();
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_parked_server_neither_queues_nor_keeps_its_ticket() {
        let (d, q) = queue("parked");
        let w = q.want();
        until("a ticket", || {
            fs::read_dir(d.join("queue")).unwrap().count() == 1
        });
        q.set_parked(true);
        assert!(q.wait_turn(&|| false).unwrap_err().contains("parked"));
        until("the ticket is gone", || {
            fs::read_dir(d.join("queue")).unwrap().count() == 0
        });
        thread::sleep(Duration::from_millis(400));
        assert_eq!(calls(&d).matches("lock --owner").count(), 1);
        q.set_parked(false);
        until("queued again", || {
            calls(&d).matches("lock --owner").count() == 2
        });
        drop(w);
        q.shutdown();
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_broken_lock_reopens_nothing() {
        let (d, q) = queue("reopen");
        let w = q.want();
        fs::write(d.join("grant"), "").unwrap();
        q.wait_turn(&|| false).unwrap();
        q.begin_load().unwrap();
        q.end_load(true);
        drop(w); // (a waiting request would queue again at once)
        fs::remove_file(d.join("holder")).unwrap();
        let e = q.reopen_if_held().unwrap_err();
        assert!(e.contains("no longer lists this server"), "{e}");
        assert_eq!(q.state(), CsState::CsOff);
        assert!(!q.has_turn());
        // nor is a lock broken between the grant and the load loaded on
        let w = q.want();
        fs::write(d.join("grant"), "").unwrap();
        q.wait_turn(&|| false).unwrap();
        fs::remove_file(d.join("holder")).unwrap();
        assert!(q
            .begin_load()
            .unwrap_err()
            .contains("no longer lists this server"));
        drop(w);
        q.end_load(false);
        assert_eq!(q.state(), CsState::CsOff);
        q.shutdown();
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_lock_broken_from_outside_releases_the_engine_at_the_first_idle_moment() {
        let (d, q) = queue("broken");
        let w = q.want();
        fs::write(d.join("grant"), "").unwrap();
        q.wait_turn(&|| false).unwrap();
        q.begin_load().unwrap();
        q.end_load(true);
        drop(w);
        assert_eq!(q.idle_verdict(0, 0, true, 0), None);
        fs::write(
            d.join("holder"),
            "owner=dev/other\npid=1\nsince=1\nlease_until=2\n",
        )
        .unwrap();
        until("noticed", || q.idle_verdict(0, 0, true, 0).is_some());
        assert_eq!(
            q.idle_verdict(1, 0, true, 0),
            None,
            "never while a request runs"
        );
        q.shutdown();
        let _ = fs::remove_dir_all(&d);
    }

    // #263: with a max wait set, chats that leave no pause still let a job in, between two of them
    #[test]
    fn past_the_max_wait_the_card_goes_back_between_two_requests() {
        let d = dir("maxwait");
        let mut cfg = test_config(&d);
        cfg.limits.max_wait_s = 1800;
        let q = CardQueue::new(cfg);
        q.start();
        let w = q.want();
        fs::write(d.join("grant"), "").unwrap();
        q.wait_turn(&|| false).unwrap();
        q.begin_load().unwrap();
        q.end_load(true);
        drop(w);
        let job = |waited: u64| {
            fs::write(
                d.join("queue/5.5.5"),
                format!("owner=dev/a\npid=5\nlane=normal\nlease=30\nenqueued={}\n", now_unix() - waited),
            )
            .unwrap();
            q.lock().view_at = None;
        };
        // a chat runs or waits for its turn at every look: no pause ever comes
        job(1799);
        assert!(!q.max_wait_due(false));
        assert_eq!(q.idle_verdict(0, 1, false, 0), None, "the fair pause never comes");
        job(1800);
        assert!(q.max_wait_due(false));
        assert!(!q.max_wait_due(true), "hold beats it");
        assert_eq!(q.idle_verdict(1, 1, false, 0), None, "never while a request runs");
        let why = q.idle_verdict(0, 1, false, 0).unwrap();
        assert!(why.contains("dev/a") && why.contains("between two requests"), "{why}");
        q.shutdown();
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_waiting_job_gets_the_card_after_the_yield_time_and_hold_keeps_it() {
        let (d, q) = queue("yield");
        let w = q.want();
        fs::write(d.join("grant"), "").unwrap();
        q.wait_turn(&|| false).unwrap();
        q.begin_load().unwrap();
        q.end_load(true);
        drop(w);
        assert_eq!(q.idle_verdict(0, 0, false, 99_999), None, "nobody waits");
        let now = now_unix();
        fs::write(
            d.join("queue/5.5.5"),
            format!("owner=dev/a\npid=5\nlane=normal\nlease=30\nenqueued={now}\n"),
        )
        .unwrap();
        q.lock().view_at = None;
        assert_eq!(q.idle_verdict(0, 0, false, 59), None);
        let why = q.idle_verdict(0, 0, false, 60).unwrap();
        assert!(why.contains("dev/a"), "{why}");
        assert_eq!(q.idle_verdict(0, 0, true, 99_999), None, "hold");
        let w = q.want();
        assert_eq!(q.idle_verdict(0, 0, false, 60), None, "a load wants the card");
        drop(w);
        q.shutdown();
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_teardown_failure_keeps_the_lock_without_unlocking_even_when_device_is_free() {
        for from_opening in [false, true] {
            let suffix = if from_opening { "td_open" } else { "td_held" };
            let (d, q) = queue(suffix);
            let w = q.want();
            fs::write(d.join("grant"), "").unwrap();
            q.wait_turn(&|| false).unwrap();
            q.begin_load().unwrap();
            if !from_opening {
                q.end_load(true);
            }
            drop(w);
            assert!(device_state(&q.cfg.control).unwrap().free());
            assert!(d.join("holder").exists());

            q.teardown_failed("injected synDestroy failure");
            assert_eq!(q.state(), CsState::CsStuck);
            assert!(d.join("holder").exists(), "lock must remain held");
            assert!(!calls(&d).contains("unlock"), "must never unlock: {}", calls(&d));

            // Defensive `released_engine` after `teardown_failed` is already latched must not deadlock.
            q.released_engine("defensive release while latched");
            assert_eq!(q.state(), CsState::CsStuck);
            assert!(d.join("holder").exists(), "lock must remain held");

            // Clearing park or waiting across recheck ticks must not unlock or allow opening.
            q.set_parked(false);
            assert!(q.lock().parked);
            thread::sleep(Duration::from_millis(1200));
            assert_eq!(q.state(), CsState::CsStuck);
            assert!(d.join("holder").exists());
            assert!(!calls(&d).contains("unlock"), "recheck unlocked: {}", calls(&d));
            assert!(q.reopen_if_held().unwrap_err().contains("injected synDestroy failure"));
            assert!(q.begin_load().unwrap_err().contains("injected synDestroy failure"));
            if from_opening {
                q.end_load(false);
                assert_eq!(q.state(), CsState::CsStuck);
            }
            assert!(q.wait_turn(&|| false).unwrap_err().contains("injected synDestroy failure"));

            q.shutdown();
            let _ = fs::remove_dir_all(&d);
        }
    }

    #[test]
    fn lanes_parse() {
        assert_eq!(CardLane::parse("user").unwrap(), CardLane::User);
        assert!(CardLane::parse("vip").is_err());
    }
}
