//! How the server sees a worker of a Direct model leave, and what it does with one that stays.
//!
//! A worker that ends with an error may still hold the card, and its exit may take the driver long, or
//! forever. So it says first that it ends that way, by the name of its process, which any process may
//! read as long as this one exists. The server then closes the card for good at once, and looks after
//! the worker from a thread of its own. It never kills one: that could end work the card still has.
//!
//! Nor may anybody else, and a service manager does: some as soon as the server itself has ended, others
//! after a time of their own. So a server that is asked to stop outlives its worker ([`outlive`]), for
//! at most [`STOP`] or `--stop-limit`, which has to be shorter than the manager's time.
use std::os::fd::BorrowedFd;
use std::path::PathBuf;
use gaudium_base::process::{Child, ExitStatus};
use gaudium_base::presence::Presence;
use std::io;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

/// The process name of a worker that ends with an error (Linux keeps 15 bytes).
const FAULT: &str = "gaudium-fault";
/// How long the server waits for a worker that told no error. Longer than [`LEAVES`]: a healthy one still
/// finishes the step under way, drains the card, closes it and gives its memory back, and a wrong verdict
/// keeps the card closed until the server starts again.
const CLOSES: Duration = Duration::from_secs(300);
/// How long the server looks after one that did, before it says that the worker stays. It looks on then.
const LEAVES: Duration = Duration::from_secs(30);
/// How long a stop of the server waits for its worker, all in all (`--stop-limit`). Longer than [`CLOSES`].
// TODO(rusty-bends-overhaul): the packaged service gives a stop at least 30 s more than this.
pub const STOP: Duration = Duration::from_secs(320);
/// How much longer than the stop itself the guard of a panic in Rattle waits for the way out behind it.
#[cfg(all(any(feature = "rattle", feature = "openrattle-native"), target_os = "linux", target_arch = "x86_64"))]
pub(crate) const BEHIND_STOP: Duration = Duration::from_secs(30);
/// The seconds `--stop-limit` takes.
pub const STOP_RANGE: std::ops::RangeInclusive<u64> = 5..=86_400;

/// Writes a line to the log. Where nobody reads the log any more `eprintln!` panics, which would end a stop,
/// or the close of a worker, before its time.
// TODO(rusty-bends-overhaul): no message on the way of a stop can end it.
pub fn tell(words: std::fmt::Arguments) {
    let _ = std::io::Write::write_fmt(&mut std::io::stderr(), format_args!("{words}\n"));
}

static LIMIT: OnceLock<Duration> = OnceLock::new();
/// When the stop of this server gives up waiting, and the stop signals until it began. Unset until then.
static STOPS_BY: OnceLock<(Instant, usize)> = OnceLock::new();

/// `--stop-limit`, before the server starts.
// TODO(rusty-bends-overhaul): the guard of a panic never ends a server before the server's own stop is over.
pub fn set_stop_limit(longest: Duration) {
    #[cfg(all(any(feature = "rattle", feature = "openrattle-native"), target_os = "linux", target_arch = "x86_64"))]
    crate::panic_guard::set_limit(longest + BEHIND_STOP);
    let _ = LIMIT.set(longest);
}

pub(crate) fn stop_limit() -> Duration {
    LIMIT.get().copied().unwrap_or(STOP)
}

/// The server stops since `since`: every wait for a worker ends within the limit from here on.
pub(crate) fn stops(since: Instant) {
    let _ = STOPS_BY.set((since + stop_limit(), crate::signals::stops_asked()));
}

/// Whether the stop of this server has used up its limit.
pub(crate) fn stop_is_over() -> bool {
    STOPS_BY.get().is_some_and(|&(end, _)| Instant::now() >= end)
}

/// The longest wait for a worker `asked` to close that told no error.
pub(super) fn closes(asked: Instant) -> Duration {
    closes_by(asked, STOPS_BY.get().map(|&(end, _)| end))
}

// TODO(rusty-bends-overhaul): no wait for a worker goes on past the end of the server's stop.
fn closes_by(asked: Instant, stop: Option<Instant>) -> Duration {
    stop.map_or(CLOSES, |end| CLOSES.min(end.saturating_duration_since(asked)))
}

/// Whether a child has ended for certain: its owner has its status, or the kernel knows no such child of this
/// process. Any other error tells nothing.
// TODO(rusty-bends-overhaul): an error of a wait other than ECHILD never counts as the end of a worker.
pub(super) fn gone(seen: &io::Result<Option<ExitStatus>>) -> bool {
    const ECHILD: i32 = 10;
    match seen {
        Ok(status) => status.is_some(),
        Err(e) => e.raw_os_error() == Some(ECHILD),
    }
}

/// The one [`Child`] of a worker. Whoever has it alone may wait for the worker.
struct Held {
    child: Child,
    /// `std::process::Child` does not remember `ECHILD`. Once the kernel says no such child exists,
    /// remembering it avoids waiting a second time on a PID that may have been reused for another child.
    reaped_elsewhere: bool,
    #[cfg(all(any(feature = "rattle", feature = "openrattle-native"), target_os = "linux", target_arch = "x86_64"))]
    note: Option<crate::panic_guard::Note>,
    /// The error that every wait ends with, 0 for none.
    #[cfg(test)]
    refuses: std::sync::Arc<std::sync::atomic::AtomicI32>,
    /// Counts actual calls to `self.child.try_wait()`.
    #[cfg(test)]
    waits: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl Held {
    // TODO(rusty-bends-overhaul): once `try_wait` observes ECHILD, `self.child.try_wait()` is never called again.
    fn try_wait(&mut self) -> io::Result<Option<ExitStatus>> {
        const ECHILD: i32 = 10;
        if self.reaped_elsewhere {
            return Err(io::Error::from_raw_os_error(ECHILD));
        }
        #[cfg(test)]
        match self.refuses.load(Ordering::SeqCst) {
            0 => {}
            code => {
                if code == ECHILD {
                    self.reaped_elsewhere = true;
                }
                return Err(io::Error::from_raw_os_error(code));
            }
        }
        #[cfg(test)]
        self.waits.fetch_add(1, Ordering::SeqCst);
        let res = self.child.try_wait();
        if res.as_ref().is_err_and(|e| e.raw_os_error() == Some(ECHILD)) {
            self.reaped_elsewhere = true;
        }
        res
    }

    fn unnote(&mut self) {
        #[cfg(all(any(feature = "rattle", feature = "openrattle-native"), target_os = "linux", target_arch = "x86_64"))]
        if let Some(note) = self.note.take() {
            crate::panic_guard::worker_ended(note);
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        self.unnote();
    }
}

/// A worker that this server started, for its owner. An owner that lets go of one that has not ended for certain
/// leaves it to this module, which collects it once it has.
// TODO(rusty-bends-overhaul): every worker is collected exactly once, by its owner or behind it.
pub struct Launched {
    /// This start alone, unlike the number of the process, which is used again.
    id: u64,
    held: Option<Held>,
}

impl Launched {
    fn new(child: Child) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let held = Held {
            child,
            reaped_elsewhere: false,
            #[cfg(all(any(feature = "rattle", feature = "openrattle-native"), target_os = "linux", target_arch = "x86_64"))]
            note: None,
            #[cfg(test)]
            refuses: Default::default(),
            #[cfg(test)]
            waits: Default::default(),
        };
        Self { id: NEXT.fetch_add(1, Ordering::Relaxed), held: Some(held) }
    }

    /// A process that no server of this test lists.
    #[cfg(test)]
    pub(crate) fn for_test(child: Child) -> Self {
        Self::new(child)
    }

    // (only `drop` takes it out)
    fn held(&mut self) -> &mut Held {
        self.held.as_mut().expect("a worker belongs to its owner")
    }

    /// Notes for the guard of a panic that the worker ends when `connection` does.
    fn note(&mut self, connection: BorrowedFd<'_>) {
        #[cfg(all(any(feature = "rattle", feature = "openrattle-native"), target_os = "linux", target_arch = "x86_64"))]
        {
            let pid = self.id();
            let held = self.held();
            held.unnote();
            held.note = crate::panic_guard::started_a_worker(pid, connection);
        }
        let _ = connection;
    }
}

impl Deref for Launched {
    type Target = Child;
    fn deref(&self) -> &Child {
        &self.held.as_ref().expect("a worker belongs to its owner").child
    }
}

impl DerefMut for Launched {
    fn deref_mut(&mut self) -> &mut Child {
        &mut self.held().child
    }
}

impl Drop for Launched {
    fn drop(&mut self) {
        let Some(mut held) = self.held.take() else { return };
        if gone(&held.try_wait()) {
            return unlist(self.id);
        }
        // (its pipes end with its owner, as those of any child do)
        let child = &mut held.child;
        drop((child.stdin.take(), child.stdout.take(), child.stderr.take()));
        let id = self.id;
        let watched = {
            let mut all = listed();
            let worker = entry(&mut all, id, &held.child);
            worker.held = Some(held);
            std::mem::replace(&mut worker.watched, true)
        };
        if !watched {
            collect_later(id, move || while is_here(id) { std::thread::sleep(Duration::from_millis(250)) });
        }
    }
}

/// A worker of this server that has not left.
struct Worker {
    id: u64,
    pid: u32,
    /// The server looks after it, or has given up waiting for it.
    failed: bool,
    /// A thread looks until it has left.
    watched: bool,
    presence: Presence,
    /// What its owner left behind. Until then the owner collects it.
    held: Option<Held>,
}

impl Worker {
    /// Collects a worker without an owner that has ended.
    fn there(&mut self) -> bool {
        match &mut self.held {
            Some(held) => !gone(&held.try_wait()),
            None => self.presence.there(),
        }
    }
}

static WORKERS: Mutex<Vec<Worker>> = Mutex::new(Vec::new());
/// The closes under way ([`Closing`]).
static CLOSING: AtomicUsize = AtomicUsize::new(0);

// TODO(rusty-bends-overhaul): a worker leaves this list only once the kernel says that it has ended or was collected.
// What cannot be found out keeps it there.
fn workers() -> MutexGuard<'static, Vec<Worker>> {
    let mut all = listed();
    all.retain_mut(Worker::there);
    all
}

fn listed() -> MutexGuard<'static, Vec<Worker>> {
    WORKERS.lock().unwrap_or_else(|p| p.into_inner())
}

/// The worker of the start `id`, listed anew if it is not (it was seen to have ended a moment ago).
fn entry<'a>(all: &'a mut Vec<Worker>, id: u64, child: &Child) -> &'a mut Worker {
    let at = all.iter().position(|w| w.id == id).unwrap_or_else(|| {
        all.push(Worker { id, pid: child.id(), failed: false, watched: false, presence: Presence::of(child), held: None });
        all.len() - 1
    });
    &mut all[at]
}

fn unlist(id: u64) {
    listed().retain(|w| w.id != id);
}

fn is_here(id: u64) -> bool {
    workers().iter().any(|w| w.id == id)
}

/// Runs `look` for the worker `id` in a thread of its own. Without one, the next look at the list collects it.
fn collect_later(id: u64, look: impl FnOnce() + Send + 'static) {
    if let Err(e) = std::thread::Builder::new().name("direct-left".into()).spawn(look) {
        if let Some(w) = listed().iter_mut().find(|w| w.id == id) {
            w.watched = false;
            tell(format_args!("[gaudium] Direct worker {} is not looked after: {e}", w.pid));
        }
    }
}

/// A worker that may open the card has started. It closes the card and ends once `connection` does.
// TODO(rusty-bends-overhaul): every process that may open the card is in this list until it has left.
pub(crate) fn started(child: Child, connection: BorrowedFd<'_>) -> Launched {
    let mut worker = Launched::new(child);
    worker.note(connection);
    entry(&mut workers(), worker.id, &worker);
    worker
}

/// A worker that was [`started`] with the listener it finds this process by has connected.
pub(crate) fn connected(worker: &mut Launched, connection: BorrowedFd<'_>) {
    worker.note(connection);
}

/// Whether a worker that failed is still there. The server must not leave before it: the next one would
/// find the card taken, or a service manager would kill the worker.
pub(crate) fn stays() -> bool {
    workers().iter().any(|w| w.failed)
}

/// The workers that are still there, failed or not.
fn here() -> Vec<u32> {
    workers().iter().map(|w| w.pid).collect()
}

/// The workers that are still there, as the log names them (`None`: there is none).
pub(crate) fn who_is_here() -> Option<String> {
    let pids = here();
    (!pids.is_empty()).then(|| named(&pids))
}

fn named(pids: &[u32]) -> String {
    pids.iter().map(|&p| format!("worker {p} (state {})", state(p))).collect::<Vec<_>>().join(", ")
}

/// A worker is being closed, until dropped.
pub(super) struct Closing(());

pub(super) fn closes_now() -> Closing {
    CLOSING.fetch_add(1, Ordering::AcqRel);
    Closing(())
}

impl Drop for Closing {
    fn drop(&mut self) {
        CLOSING.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Whether the server waits for a worker to close the card, or for one that failed to leave.
pub(crate) fn closing() -> bool {
    CLOSING.load(Ordering::Acquire) > 0 || stays()
}

/// In a worker, before it leaves with an error.
pub fn tell_fault() {
    let _ = std::fs::write("/proc/self/comm", FAULT);
}

fn of(pid: u32, file: &str) -> Option<String> {
    std::fs::read_to_string(PathBuf::from(format!("/proc/{pid}/{file}"))).ok()
}

/// Whether the worker `pid` has said that it ends with an error.
fn told(pid: u32) -> bool {
    of(pid, "comm").is_some_and(|c| c.trim_end() == FAULT)
}

/// The state of process `pid` in the kernel's words, for the log only: it cannot always be read, and a process
/// whose first thread has ended shows `Z` while another thread of it may hold the card. [`Presence`] says whether
/// a worker is there.
fn state(pid: u32) -> String {
    let status = of(pid, "status").unwrap_or_default();
    status.lines().find_map(|l| l.strip_prefix("State:")).map_or("unknown", str::trim).to_string()
}

/// Waits until `worker`, `asked` to close, has left cleanly. Otherwise why the card must stay closed: it
/// left with an error, it told one, nothing can be found out about it, or it is still there after the longest wait.
/// Never kills it.
// TODO(rusty-bends-overhaul): only the clean exit of the worker itself gives the card to the next one, and
// the server waits for that exit for a limited time.
pub(super) fn wait(worker: &mut Launched, asked: Instant) -> Result<(), String> {
    let _closing = closes_now();
    let left = wait_within(worker, asked, closes, LEAVES);
    let (id, held) = (worker.id, worker.held());
    if gone(&held.try_wait()) {
        // (its number may be another worker's by now)
        unlist(id);
    }
    held.unnote();
    #[cfg(all(any(feature = "rattle", feature = "openrattle-native"), target_os = "linux", target_arch = "x86_64"))]
    if left.is_err() {
        crate::panic_guard::close_failed();
    }
    left
}

fn wait_within(worker: &mut Launched, asked: Instant, closes: impl Fn(Instant) -> Duration, leaves: Duration) -> Result<(), String> {
    let (pid, mut quiet) = (worker.id(), true);
    loop {
        // (asked each time: a stop may come meanwhile)
        let closes = closes(asked);
        // (asked first: a worker that has left tells its exit code)
        match worker.held().try_wait() {
            Ok(Some(status)) if status.success() => return Ok(()),
            Ok(None) => {}
            left => {
                if !gone(&left) {
                    look_after(worker, leaves);
                }
                return Err(format!("exit={left:?}"));
            }
        }
        let told = told(pid);
        if quiet && asked.elapsed() >= leaves {
            quiet = false;
            tell(format_args!("[gaudium] Direct worker {pid} is still closing after {} s; the server waits for it up to {} s", leaves.as_secs(), closes.as_secs()));
        }
        if told || asked.elapsed() >= closes {
            look_after(worker, leaves);
            return Err(if told { format!("worker {pid} ended with an error") } else { format!("worker {pid} has not left within {} s", closes.as_secs()) });
        }
        std::thread::sleep(Duration::from_millis(if asked.elapsed().as_millis() < 100 { 1 } else { 20 }));
    }
}

/// The server meets the fault that `worker` tells.
#[cfg(test)]
pub(crate) fn fault_for_test(worker: &mut Launched) {
    assert!(wait(worker, Instant::now()).unwrap_err().contains("ended with an error"));
}

/// The server closes `worker`.
#[cfg(test)]
pub(crate) fn wait_for_test(worker: &mut Launched) -> Result<(), String> {
    wait(worker, Instant::now())
}

/// Whether [`wait`] would end now, for a server that reads the worker's last word meanwhile.
pub(super) fn left_or_told(child: &mut Child) -> bool {
    !matches!(child.try_wait(), Ok(None)) || told(child.id())
}

/// Tells in the log when `worker` has left, or that it stays. The card is closed for good by now, so
/// this server starts no other one, whichever it is.
fn look_after(worker: &Launched, longest: Duration) {
    let (id, pid) = (worker.id, worker.id());
    let watched = {
        let mut all = workers();
        let worker = entry(&mut all, id, worker);
        worker.failed = true;
        std::mem::replace(&mut worker.watched, true)
    };
    if !watched {
        collect_later(id, move || watch(pid, || is_here(id), longest, |said| tell(format_args!("[gaudium] Direct {said}"))));
    }
}

/// Looks until the worker `pid` has left, however long that takes, and says so then. Once it is there for
/// `longest`, it says that too.
fn watch(pid: u32, mut there: impl FnMut() -> bool, longest: Duration, mut say: impl FnMut(String)) {
    let (start, mut waits) = (Instant::now(), true);
    while there() {
        if waits && start.elapsed() >= longest {
            waits = false;
            let s = state(pid);
            say(format!("worker {pid} is still there after {} s, in state {s}. It may hold the card and is left alone. This server does not leave by itself before it, and a stop waits for it for up to {} s: do not kill it, a kill with work under way can reset the card", longest.as_secs(), stop_limit().as_secs()));
        }
        std::thread::sleep(Duration::from_millis(if waits { 50 } else { 250 }));
    }
    say(format!("worker {pid} has left, {:.1} s after the card was closed", start.elapsed().as_secs_f64()));
}

/// The last wait of a server that was asked to stop: until its workers have left, or until the limit of the
/// stop. Whether they have. It waits for every one: a healthy one may still be closed by another thread. A further stop signal does not shorten it, only SIGKILL ends the server sooner.
pub(crate) fn outlive() -> bool {
    let (end, seen) = STOPS_BY.get().copied().unwrap_or_else(|| (Instant::now(), 0));
    outlive_until(here, end, LEAVES, (seen, crate::signals::stops_asked), |said| tell(format_args!("[server] {said}")))
}

// TODO(rusty-bends-overhaul): a server that was asked to stop ends before its worker only at its limit.
fn outlive_until(mut here: impl FnMut() -> Vec<u32>, end: Instant, again: Duration, (mut seen, asked): (usize, impl Fn() -> usize), mut say: impl FnMut(String)) -> bool {
    let start = Instant::now();
    let mut told: Option<Instant> = None;
    loop {
        let pids = here();
        if pids.is_empty() {
            if told.is_some() {
                say(format!("the worker has left after {:.1} s: the server ends now", start.elapsed().as_secs_f64()));
            }
            return true;
        }
        let there = named(&pids);
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            say(format!("{there} still holds the card at the end of the longest stop (--stop-limit): the server ends now, without it. Do not kill it, a kill with work under way can reset the card"));
            return false;
        }
        let more = asked() != seen;
        if more || told.is_none_or(|t| t.elapsed() >= again) {
            (seen, told) = (asked(), Some(Instant::now()));
            let first = if more { "asked to stop again, that changes nothing: " } else { "" };
            say(format!("{first}the server stops once Direct {there} has closed the card, or after {} s more (--stop-limit)", left.as_secs_f64().ceil()));
        }
        std::thread::sleep(left.min(Duration::from_millis(50)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::AsFd;
    use std::process::Command;

    const SHORT: Duration = Duration::from_millis(100);
    const LONG: Duration = Duration::from_secs(60);

    fn worker(script: &str) -> Launched {
        Launched::for_test(Command::new("bash").args(["-c", script]).spawn().unwrap())
    }

    /// A listed worker that ends with `code` once its input does, which is with its owner at the latest.
    fn waits_for_its_owner(code: i32) -> Launched {
        let child = Command::new("bash").args(["-c", &format!("read -r _; exit {code}")]).stdin(std::process::Stdio::piped()).spawn().unwrap();
        let (line, _far) = std::os::unix::net::UnixStream::pair().unwrap();
        started(child, line.as_fd())
    }

    /// Waits for what must come in the end, however long it takes, and fails where it never does.
    fn comes(what: &str, mut is: impl FnMut() -> bool) {
        let start = Instant::now();
        while !is() {
            assert!(start.elapsed() < LONG, "{what}");
            std::thread::yield_now();
        }
    }

    /// Whether this process still has the child `pid`, ended or not. Looks past the list, which would collect it.
    fn uncollected(pid: u32) -> bool {
        of(pid, "stat").is_some_and(|s| s.rsplit(')').next().unwrap().split_whitespace().nth(1) == Some(&std::process::id().to_string()))
    }

    fn failed(id: u64) -> Option<bool> {
        listed().iter().find(|w| w.id == id).map(|w| w.failed)
    }

    #[test]
    fn only_a_status_or_an_unknown_child_is_an_end() {
        let error = |code| Err(io::Error::from_raw_os_error(code));
        // ECHILD; EINTR, EIO, ENOMEM, EINVAL, EMFILE, and an error without a number
        assert!(gone(&error(10)));
        assert!([4, 5, 12, 22, 24].into_iter().all(|code| !gone(&error(code))));
        assert!(!gone(&Err(io::Error::other("no word"))) && !gone(&Ok(None)));
        assert!(gone(&worker("exit 3").wait().map(Some)));
    }

    /// Once something else has reaped a worker (returning ECHILD), `wait` and `Launched::drop`
    /// never invoke `try_wait` on the underlying `Child` a second time.
    #[test]
    fn a_worker_reaped_elsewhere_is_never_waited_on_twice() {
        unsafe extern "C" {
            fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
        }
        let mut w = waits_for_its_owner(0);
        let (id, pid, waits) = (w.id, w.id(), std::sync::Arc::clone(&w.held().waits));
        drop(w.stdin.take());
        let mut status = 0;
        // SAFETY: `pid` is our own unreaped child; `status` is a valid out pointer.
        assert_eq!(unsafe { waitpid(pid as i32, &mut status, 0) }, pid as i32);
        let err = wait(&mut w, Instant::now()).unwrap_err();
        assert!(err.contains("exit=Err"), "{err}");
        assert_eq!(waits.load(Ordering::SeqCst), 1, "wait called try_wait more than once after ECHILD");
        drop(w);
        assert_eq!(waits.load(Ordering::SeqCst), 1, "drop called try_wait again after ECHILD");
        assert_eq!(failed(id), None);

        // Also verify injected ECHILD caches without ever calling `self.child.try_wait()`.
        const ECHILD: i32 = 10;
        let mut w2 = waits_for_its_owner(0);
        let (refuses2, waits2) = (
            std::sync::Arc::clone(&w2.held().refuses),
            std::sync::Arc::clone(&w2.held().waits),
        );
        refuses2.store(ECHILD, Ordering::SeqCst);
        assert!(wait(&mut w2, Instant::now()).unwrap_err().contains("exit=Err"));
        refuses2.store(0, Ordering::SeqCst);
        assert_eq!(w2.held().try_wait().unwrap_err().raw_os_error(), Some(ECHILD));
        // Clean up the real child process directly before dropping the cached handle.
        drop(w2.stdin.take());
        let _ = w2.wait();
        drop(w2);
        assert_eq!(waits2.load(Ordering::SeqCst), 0);
    }

    /// Its owner gives it up and lets go of it. It is kept while the kernel says nothing about it, and collected by
    /// nobody but this module once it does.
    #[test]
    fn a_worker_that_cannot_be_looked_at_is_kept_until_its_end_is_certain() {
        const EIO: i32 = 5;
        let mut w = waits_for_its_owner(0);
        let (id, pid, refuses) = (w.id, w.id(), std::sync::Arc::clone(&w.held().refuses));
        refuses.store(EIO, Ordering::SeqCst);
        assert!(wait(&mut w, Instant::now()).unwrap_err().contains("exit=Err"));
        assert_eq!(failed(id), Some(true), "an error took a worker that is there off the list");
        let presence = Presence::of(&w);
        assert!(presence.there(), "the worker was ended");
        drop(w);
        comes("the worker ends with its input", || !presence.there());
        // (it has ended, but that is not known: the server stays)
        assert!(is_here(id) && stays() && uncollected(pid));
        refuses.store(0, Ordering::SeqCst);
        comes("the worker is collected", || !uncollected(pid));
        comes("the list ends with it", || failed(id).is_none());
    }

    /// The thread that looks after it does it, whether the owner waited in vain or not at all. Nothing here looks at
    /// the list before that, which would do the same.
    #[test]
    fn a_worker_that_ends_behind_its_owner_is_collected() {
        for (code, waited) in [(0, true), (3, true), (0, false)] {
            let mut w = waits_for_its_owner(code);
            let (id, pid) = (w.id, w.id());
            if waited {
                assert!(wait_within(&mut w, Instant::now(), |_| Duration::ZERO, LONG).unwrap_err().contains("has not left"));
            }
            assert!(uncollected(pid) && failed(id) == Some(waited));
            drop(w);
            comes("the worker is collected", || !uncollected(pid));
            comes("the list ends with it", || failed(id).is_none());
        }
        // one that its owner saw end leaves with it
        let mut w = waits_for_its_owner(0);
        let id = w.id;
        w.wait().unwrap();
        drop(w);
        assert_eq!(failed(id), None);
    }

    /// The kernel gives a number again as soon as the worker that had it is collected.
    #[test]
    fn the_end_of_a_worker_leaves_another_one_of_its_number_listed() {
        let (mut old, mut again, new) = (waits_for_its_owner(0), waits_for_its_owner(0), waits_for_its_owner(0));
        let number = new.id();
        for w in [&mut old, &mut again] {
            let id = w.id;
            listed().iter_mut().find(|w| w.id == id).unwrap().pid = number;
            drop(w.stdin.take());
        }
        assert_eq!(wait(&mut old, Instant::now()), Ok(()));
        again.wait().unwrap();
        let ids = (old.id, again.id);
        drop((old, again));
        assert_eq!((failed(ids.0), failed(ids.1), failed(new.id)), (None, None, Some(false)));
        assert!(here().contains(&number));
    }

    /// Otherwise systemd kills a worker that is still closing the card.
    #[test]
    fn the_packaged_service_outwaits_a_worker_that_closes() {
        let unit = include_str!("../../../packaging/linux/gaudium.service");
        let set: Vec<_> = unit.lines().filter_map(|l| l.trim().split_once('=')).filter(|(k, _)| matches!(k.trim(), "TimeoutStopSec" | "TimeoutSec")).collect();
        let [("TimeoutStopSec", secs)] = set[..] else { panic!("one stop limit is expected: {set:?}") };
        let stop = Duration::from_secs(secs.trim().parse().expect("whole seconds"));
        assert!(stop >= STOP + Duration::from_secs(30), "the service stops within {stop:?}, the server within {STOP:?}");
        assert!(STOP > CLOSES && STOP_RANGE.contains(&STOP.as_secs()));
    }

    #[test]
    fn a_stop_shortens_every_wait_for_a_worker_to_its_own_limit() {
        let asked = Instant::now();
        let by = |s| closes_by(asked, Some(asked + Duration::from_secs(s)));
        assert_eq!((closes_by(asked, None), by(1000), by(20), by(0)), (CLOSES, CLOSES, Duration::from_secs(20), Duration::ZERO));
        assert_eq!(closes_by(asked + Duration::from_secs(9), Some(asked)), Duration::ZERO);
    }

    /// In time, late (behind the word that it is still there), never, and with a second stop signal.
    #[test]
    fn a_server_that_stops_outlives_its_worker_for_a_limited_time() {
        for (lasts, limit, signals, left) in [("0.3", LONG, 1, true), ("1", LONG, 1, true), ("1", LONG, 2, true), ("60", SHORT * 5, 2, false)] {
            let mut w = worker(&format!("sleep {lasts}; :"));
            let (start, mut said, (pid, presence)) = (Instant::now(), Vec::new(), (w.id(), Presence::of(&w)));
            let asked = || if start.elapsed() < SHORT { 1 } else { signals };
            let here = || presence.there().then_some(pid).into_iter().collect();
            assert_eq!(outlive_until(here, start + limit, SHORT * 4, (1, asked), |s| said.push(s)), left, "{said:?}");
            assert_eq!(!presence.there(), left, "the server ended first, or ended the worker");
            assert!(start.elapsed() < Duration::from_secs(20));
            assert!(said[0].starts_with(&format!("the server stops once Direct worker {}", w.id())), "{said:?}");
            assert_eq!(said.iter().filter(|s| s.contains("asked to stop again")).count(), signals - 1, "{said:?}");
            assert!(said.last().unwrap().contains(if left { "has left" } else { "still holds the card" }), "{said:?}");
            assert!(lasts != "1" || said.len() > signals + 1, "a long wait is told again: {said:?}");
            // (only this test ends it: it holds no card)
            let _ = w.kill();
            w.wait().unwrap();
        }
        // without a worker nothing is said and nothing is waited for
        assert!(outlive_until(Vec::new, Instant::now(), SHORT, (0, || 0), |s| panic!("{s}")));
    }

    /// Its leaving is told however late it comes.
    #[test]
    fn a_worker_that_leaves_late_is_told_twice() {
        for (lasts, words) in [("0.05", &["has left"][..]), ("0.6", &["is still there", "has left"])] {
            let (mut w, mut said) = (worker(&format!("sleep {lasts}; :")), Vec::new());
            let presence = Presence::of(&w);
            watch(w.id(), || presence.there(), SHORT * 3, |s| said.push(s));
            assert!(said.len() == words.len() && said.iter().zip(words).all(|(s, w)| s.contains(w)), "{said:?}");
            w.wait().unwrap();
        }
    }

    /// A server without a free descriptor cannot read what the kernel writes about a worker. The worker holds the
    /// card all the same, whether the descriptors ran out before it started or later.
    #[test]
    fn a_worker_stays_listed_while_no_descriptor_is_free() {
        const PEER: &str = "DIRECT_LEFT_CROWDED";
        unsafe extern "C" {
            fn setrlimit(resource: i32, limit: *const [u64; 2]) -> i32;
        }
        if std::env::var_os(PEER).is_none() {
            let name = concat!(module_path!(), "::a_worker_stays_listed_while_no_descriptor_is_free").strip_prefix("gaudium::").unwrap();
            let peer = Command::new(std::env::current_exe().unwrap()).args(["--exact", name]).env(PEER, "1").output().unwrap();
            assert!(peer.status.success() && String::from_utf8_lossy(&peer.stdout).contains("1 passed"), "{peer:?}");
            return;
        }
        let (line, _far) = std::os::unix::net::UnixStream::pair().unwrap();
        let sleeps = || Command::new("bash").args(["-c", "exec sleep 60"]).spawn().unwrap();
        let (early, late) = (sleeps(), sleeps());
        let mut early = started(early, line.as_fd());
        const RLIMIT_NOFILE: i32 = 7;
        // SAFETY: the limit of this process alone, which only this test runs in.
        assert_eq!(unsafe { setrlimit(RLIMIT_NOFILE, &[64, 64]) }, 0);
        let mut fill = Vec::new();
        while let Ok(file) = std::fs::File::open("/dev/null") {
            fill.push(file);
        }
        let mut late = started(late, line.as_fd());
        assert_eq!((of(early.id(), "status"), told(early.id())), (None, false), "a descriptor was free");
        let both = vec![early.id(), late.id()];
        assert_eq!(here(), both);
        assert!(!outlive(), "the server ended beside its workers");
        assert_eq!(who_is_here().unwrap(), format!("worker {} (state unknown), worker {} (state unknown)", both[0], both[1]));
        // (given up: it is still the same worker, and the server does not leave before it)
        assert!(wait_within(&mut early, Instant::now(), |_| SHORT, SHORT).unwrap_err().contains("has not left"));
        assert!(stays() && here().len() == 2);
        for w in [&mut early, &mut late] {
            assert!(matches!(w.try_wait(), Ok(None)), "the worker was ended");
            w.kill().unwrap();
        }
        // (nobody has waited for them: their end alone takes them off the list)
        let (end, asked) = (Instant::now() + LONG, || 0);
        assert!(outlive_until(here, end, LONG, (0, asked), drop) && who_is_here().is_none() && !stays());
        for w in [&mut early, &mut late] {
            w.wait().unwrap();
        }
    }

    /// A stop waits for a healthy worker too, which nobody has given up yet.
    #[test]
    fn a_worker_is_listed_from_its_start_until_it_has_left() {
        let mut w = waits_for_its_owner(0);
        let id = w.id();
        assert!(here().contains(&id) && who_is_here().unwrap().contains(&format!("worker {id} (state ")));
        assert!(!workers().iter().any(|w| w.pid == id && w.failed), "it has not failed");
        w.kill().unwrap();
        assert_eq!(wait_within(&mut w, Instant::now(), |_| LONG, SHORT).map_err(|e| e.contains("exit=")), Err(true));
        assert!(!here().contains(&id));
    }

    #[test]
    fn a_worker_that_leaves_tells_how() {
        assert_eq!(wait_within(&mut worker("sleep 0.05"), Instant::now(), |_| LONG, SHORT), Ok(()));
        assert!(wait_within(&mut worker("exit 2"), Instant::now(), |_| LONG, SHORT).unwrap_err().contains("exit="));
    }

    /// The server knows of the fault long before the process ends, and does nothing to it.
    #[test]
    fn a_worker_that_never_exits_closes_the_card_and_is_left_alone() {
        let tells = format!("printf {FAULT} > /proc/$$/comm; sleep 60; :");
        for (script, closes, why) in [(tells.as_str(), LONG, "ended with an error"), ("sleep 60; :", SHORT, "has not left")] {
            let mut w = worker(script);
            let t = Instant::now();
            let e = wait_within(&mut w, t, |_| closes, SHORT).unwrap_err();
            assert!(e.contains(why) && e.contains(&w.id().to_string()), "{e}");
            assert!(t.elapsed() < Duration::from_secs(20), "the server waited for the exit");
            assert_eq!(left_or_told(&mut w), closes == LONG);
            assert!(matches!(w.try_wait(), Ok(None)), "the worker was ended");
            assert!(workers().iter().any(|l| l.pid == w.id() && l.failed));
            // (only this test ends it: it holds no card)
            w.kill().unwrap();
            let (id, presence, mut said) = (w.id(), Presence::of(&w), Vec::new());
            watch(id, || presence.there(), LONG, |s| said.push(s));
            assert!(said.len() == 1 && said[0].contains("has left"), "a worker that nobody asked for its code has left too: {said:?}");
            assert!(!here().contains(&id));
            w.wait().unwrap();
        }
    }
}
