//! Device open-stats check, queue tool invocation, waiter subprocess lifecycle, and background
//! tick loop for [`CardQueue`].

#[cfg(not(feature = "openrattle-native"))]
use gaudium_base::process::QueueWaiter;
use gaudium_base::process::{Child, Command, ExitStatus, Stdio};
use std::fs;
use std::io;
use std::path::Path;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use crate::core::card_share::{
    abandons_open, device_free, granted, lock_lost, release_done, wants_ticket,
};
use crate::verified::{CsEvent, CsState};

use super::policy::{closing_text, kv, QueueView};
use super::{CardLane, CardQueue, Control, OPEN_GRACE_S};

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

unsafe extern "C" {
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
pub(super) fn scan_holders(file: &Path) -> Vec<u32> {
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
// Waiter process and queue tool lifecycle
// ---------------------------------------------------------------------------------------------

/// A waiter told to leave the queue that has not ended yet.
pub(super) struct Leaving {
    waiter: Child,
    /// It got the signal. Without that it would stay in the queue for as long as the server does.
    asked: bool,
}

impl Leaving {
    pub(super) fn new(waiter: Child) -> Self {
        Self { waiter, asked: false }
    }

    /// Sends the waiter the signal, unless it has got it.
    fn ask(&mut self, terminate: impl Fn(&mut Child) -> bool) {
        self.asked = self.asked || terminate(&mut self.waiter);
    }

    /// How it ended, once it has. A waiter that could not be sent the signal is asked again here: there may have been no
    /// free descriptor for it.
    // TODO(rusty-bends-overhaul): a waiter that leaves has got its signal, or is asked again at every tick.
    fn look(&mut self, terminate: impl Fn(&mut Child) -> bool) -> Option<io::Result<ExitStatus>> {
        self.ask(terminate);
        ended(&mut self.waiter)
    }
}

#[test]
fn a_waiter_that_could_not_be_told_to_leave_is_told_again() {
    use std::cell::Cell;
    let mut leaving = Leaving::new(Command::new("sleep").arg("60").spawn().unwrap());
    let asked = Cell::new(0);
    // the first two times nothing can be sent
    let terminate = |waiter: &mut Child| {
        asked.set(asked.get() + 1);
        asked.get() > 2 && crate::signals::terminate_child(waiter)
    };
    for _ in 0..2 {
        assert!(leaving.look(terminate).is_none());
    }
    let status = loop {
        if let Some(status) = leaving.look(terminate) {
            break status.unwrap();
        }
        thread::sleep(Duration::from_millis(1));
    };
    assert_eq!((asked.get(), status.code()), (3, None), "told again behind the signal, or not by it");
}

/// A reaped waiter can no longer be polled. Its exit code is unknown, so
/// only the holder record can confirm a grant. Retry transient wait errors.
// TODO(rusty-bends-overhaul): a lost child is terminal and never implies a grant.
fn waiter_outcome(poll: io::Result<Option<ExitStatus>>) -> Option<io::Result<ExitStatus>> {
    const ECHILD: i32 = 10;
    match poll {
        Ok(status) => status.map(Ok),
        Err(e) if e.raw_os_error() == Some(ECHILD) => Some(Err(e)),
        Err(_) => None,
    }
}

fn ended(waiter: &mut Child) -> Option<io::Result<ExitStatus>> {
    let status = waiter_outcome(waiter.try_wait());
    #[cfg(all(any(feature = "rattle", feature = "openrattle-native"), target_os = "linux", target_arch = "x86_64"))]
    if status.is_some() {
        crate::panic_guard::ended(waiter.id());
    }
    status
}

#[test]
fn an_already_reaped_waiter_ends_without_claiming_a_grant() {
    assert!(waiter_outcome(Ok(None)).is_none());
    assert!(waiter_outcome(Err(io::ErrorKind::Interrupted.into())).is_none());
    let lost = waiter_outcome(Err(io::Error::from_raw_os_error(10))).unwrap();
    assert_eq!(lost.as_ref().unwrap_err().raw_os_error(), Some(10));
    let success = lost.as_ref().is_ok_and(ExitStatus::success);
    assert!(!granted(success, false));
    assert!(granted(success, true));
}

impl CardQueue {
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
                    crate::log_behind!("[card] gave the card back ({why})");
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
        c.queue_waiter();
        let waiter = c.spawn().map_err(|e| {
            format!(
                "cannot start the card queue's waiter ({}): {e}",
                self.cfg.tool.display()
            )
        })?;
        // (it ends with this server, so a server that ends behind a panic must not wait for it)
        #[cfg(all(any(feature = "rattle", feature = "openrattle-native"), target_os = "linux", target_arch = "x86_64"))]
        crate::panic_guard::started_a_helper(waiter.id());
        Ok(waiter)
    }

    pub(super) fn run(self: Arc<Self>) {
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

    fn tick(&self) {
        let stopping = self.stopping();
        let mut g = self.lock();
        let mut changed = false;
        let mut late_grant = false;
        // a waiter that was told to leave: granted after all, or gone
        let left = g.leaving.as_mut().and_then(|l| l.look(crate::signals::terminate_child));
        if let Some(status) = left {
            g.leaving = None;
            if granted(status.as_ref().is_ok_and(ExitStatus::success), self.holder_is_this_server()) {
                // the grant came first: give the card back without opening
                g.member.apply(CsEvent::CsEvGranted);
                late_grant = true;
            }
            crate::log_behind!("[card] left the queue (no request waits for the card)");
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
                            crate::log_behind!(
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
                let done = g.waiter.as_mut().and_then(ended);
                if let Some(status) = done {
                    g.waiter = None;
                    if granted(status.as_ref().is_ok_and(ExitStatus::success), self.holder_is_this_server()) {
                        if g.member.apply(CsEvent::CsEvGranted).open {
                            g.opening_since = Some(Instant::now());
                            g.last_beat = None;
                            g.error = None;
                            g.lost = false;
                            crate::log_behind!(
                                "[card] the queue granted the card after {:.1} s",
                                g.queued_since.map_or(0.0, |t| t.elapsed().as_secs_f64())
                            );
                        }
                    } else {
                        g.member.apply(CsEvent::CsEvRefused);
                        g.refuse(match status {
                            Err(e) => format!("lost the card queue's waiter: {e}"),
                            Ok(exit) => match exit.code() {
                                Some(9) => "the card is STUCK in the card queue: a person decides (see the queue's status)".into(),
                                Some(c) => format!("the card queue refused the ticket (exit {c})"),
                                None => "the card queue's waiter was stopped by a signal".into(),
                            },
                        });
                    }
                    changed = true;
                } else if !wants {
                    if g.member.apply(CsEvent::CsEvCancel).leave_queue {
                        g.leaving = g.waiter.take().map(Leaving::new);
                        if let Some(l) = &mut g.leaving {
                            l.ask(crate::signals::terminate_child);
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
