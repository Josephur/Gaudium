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
use gaudium_base::process::Child;
use std::sync::atomic::{AtomicUsize, Ordering};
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
#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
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
    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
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

/// Every worker of this server that has not left, and whether it failed: the server looks after that one,
/// or has given up waiting for it.
static WORKERS: Mutex<Vec<(u32, bool)>> = Mutex::new(Vec::new());
/// The closes under way ([`Closing`]).
static CLOSING: AtomicUsize = AtomicUsize::new(0);

fn workers() -> MutexGuard<'static, Vec<(u32, bool)>> {
    let mut all = WORKERS.lock().unwrap_or_else(|p| p.into_inner());
    all.retain(|&(pid, _)| is_ours(pid));
    all
}

/// A worker that may open the card has started. It closes the card and ends once `connection` does.
// TODO(rusty-bends-overhaul): every process that may open the card is in this list until it has left.
pub(crate) fn started(pid: u32, connection: BorrowedFd<'_>) {
    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    crate::panic_guard::started_a_worker(pid, connection);
    let _ = connection;
    workers().push((pid, false));
}

/// The worker `pid` that was [`started`] with the listener it finds this process by has connected.
pub(crate) fn connected(pid: u32, connection: BorrowedFd<'_>) {
    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    crate::panic_guard::connected(pid, connection);
    let _ = (pid, connection);
}

/// Whether a worker that failed is still there. The server must not leave before it: the next one would
/// find the card taken, or a service manager would kill the worker.
pub(crate) fn stays() -> bool {
    workers().iter().any(|&(_, failed)| failed)
}

/// The workers that are still there, failed or not.
fn here() -> Vec<u32> {
    workers().iter().map(|&(pid, _)| pid).collect()
}

/// The workers that are still there, as the log names them (`None`: there is none).
pub(crate) fn who_is_here() -> Option<String> {
    let pids = here();
    (!pids.is_empty()).then(|| named(&pids))
}

fn named(pids: &[u32]) -> String {
    pids.iter().map(|&p| format!("worker {p} (state {})", state(p).unwrap_or_else(|| "ended".into()))).collect::<Vec<_>>().join(", ")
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

/// The state of process `pid` as the kernel names it (`None`: it has ended).
fn state(pid: u32) -> Option<String> {
    state_in(&of(pid, "status")?)
}

/// A process whose first thread has ended shows `Z` too, while another thread of it may hold the card.
// TODO(rusty-bends-overhaul): a process counts as ended only once its last thread has.
fn state_in(status: &str) -> Option<String> {
    let field = |name| status.lines().find_map(|l| l.strip_prefix(name)).map(str::trim);
    let state = field("State:")?;
    let threads = field("Threads:").and_then(|n| n.parse().ok()).unwrap_or(1);
    let ended = state.starts_with('X') || state.starts_with('Z') && threads <= 1;
    (!ended).then(|| state.to_string())
}

/// Whether `pid` is still there and a child of this server. A collected one's number may be used again.
fn is_ours(pid: u32) -> bool {
    let Some(status) = of(pid, "status") else { return false };
    let parent = status.lines().find_map(|l| l.strip_prefix("PPid:")).and_then(|n| n.trim().parse().ok());
    parent == Some(std::process::id()) && state_in(&status).is_some()
}

/// Waits until `child`, `asked` to close, has left cleanly. Otherwise why the card must stay closed: it
/// left with an error, it told one, or it is still there after the longest wait. Never kills it.
// TODO(rusty-bends-overhaul): only the clean exit of the worker itself gives the card to the next one, and
// the server waits for that exit for a limited time.
pub(super) fn wait(child: &mut Child, asked: Instant) -> Result<(), String> {
    let _closing = closes_now();
    let left = wait_within(child, asked, closes, LEAVES);
    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    crate::panic_guard::ended(child.id());
    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    if left.is_err() {
        crate::panic_guard::close_failed();
    }
    left
}

fn wait_within(child: &mut Child, asked: Instant, closes: impl Fn(Instant) -> Duration, leaves: Duration) -> Result<(), String> {
    let (pid, mut quiet) = (child.id(), true);
    loop {
        // (asked each time: a stop may come meanwhile)
        let closes = closes(asked);
        // (asked first: a worker that has left tells its exit code)
        match child.try_wait() {
            Ok(Some(status)) if status.success() => return Ok(()),
            Ok(None) => {}
            left => return Err(format!("exit={left:?}")),
        }
        let told = told(pid);
        if quiet && asked.elapsed() >= leaves {
            quiet = false;
            tell(format_args!("[gaudium] Direct worker {pid} is still closing after {} s; the server waits for it up to {} s", leaves.as_secs(), closes.as_secs()));
        }
        if told || asked.elapsed() >= closes {
            look_after(pid, leaves);
            return Err(if told { format!("worker {pid} ended with an error") } else { format!("worker {pid} has not left within {} s", closes.as_secs()) });
        }
        std::thread::sleep(Duration::from_millis(if asked.elapsed().as_millis() < 100 { 1 } else { 20 }));
    }
}

/// The server meets the fault that `child` tells.
#[cfg(test)]
pub(crate) fn fault_for_test(child: &mut Child) {
    assert!(wait(child, Instant::now()).unwrap_err().contains("ended with an error"));
}

/// The server closes `child`.
#[cfg(test)]
pub(crate) fn wait_for_test(child: &mut Child) -> Result<(), String> {
    wait(child, Instant::now())
}

/// Whether [`wait`] would end now, for a server that reads the worker's last word meanwhile.
pub(super) fn left_or_told(child: &mut Child) -> bool {
    !matches!(child.try_wait(), Ok(None)) || told(child.id())
}

/// Tells in the log when the worker `pid` has left, or that it stays. The card is closed for good by now, so
/// this server starts no other one, whichever it is.
fn look_after(pid: u32, longest: Duration) {
    {
        let mut all = workers();
        all.retain(|&(p, _)| p != pid);
        all.push((pid, true));
    }
    let look = move || watch(pid, longest, |said| tell(format_args!("[gaudium] Direct {said}")));
    if let Err(e) = std::thread::Builder::new().name("direct-left".into()).spawn(look) {
        tell(format_args!("[gaudium] Direct worker {pid} is not looked after: {e}"));
    }
}

/// Looks until the worker `pid` has left, however long that takes, and says so then. Once it is there for
/// `longest`, it says that too.
fn watch(pid: u32, longest: Duration, mut say: impl FnMut(String)) {
    let (start, mut waits) = (Instant::now(), true);
    while let Some(s) = state(pid) {
        if waits && start.elapsed() >= longest {
            waits = false;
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

    fn worker(script: &str) -> Child {
        Command::new("bash").args(["-c", script]).spawn().unwrap()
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
            let (start, mut said, mut pids) = (Instant::now(), Vec::new(), vec![w.id()]);
            let asked = || if start.elapsed() < SHORT { 1 } else { signals };
            let here = || { pids.retain(|&p| is_ours(p)); pids.clone() };
            assert_eq!(outlive_until(here, start + limit, SHORT * 4, (1, asked), |s| said.push(s)), left, "{said:?}");
            assert_eq!(state(w.id()).is_none(), left, "the server ended first, or ended the worker");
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
            watch(w.id(), SHORT * 3, |s| said.push(s));
            assert!(said.len() == words.len() && said.iter().zip(words).all(|(s, w)| s.contains(w)), "{said:?}");
            w.wait().unwrap();
        }
    }

    #[test]
    fn a_worker_whose_first_thread_ended_is_still_there() {
        let status = |state, threads| format!("Name:\tgaudium-fault\nState:\t{state}\nPPid:\t1\nThreads:\t{threads}\n");
        for (state, threads, there) in [("S (sleeping)", 9, true), ("Z (zombie)", 2, true), ("Z (zombie)", 1, false), ("X (dead)", 1, false)] {
            assert_eq!(state_in(&status(state, threads)), there.then(|| state.to_string()));
        }
        assert_eq!(state_in(""), None);
    }

    /// A stop waits for a healthy worker too, which nobody has given up yet.
    #[test]
    fn a_worker_is_listed_from_its_start_until_it_has_left() {
        let mut w = worker("sleep 60; :");
        let id = w.id();
        let (line, _far) = std::os::unix::net::UnixStream::pair().unwrap();
        started(id, line.as_fd());
        assert!(here().contains(&id) && who_is_here().unwrap().contains(&format!("worker {id} (state ")));
        assert!(!workers().contains(&(id, true)), "it has not failed");
        // (a process of somebody else is none of this server's, whatever its number was before)
        started(1, line.as_fd());
        assert!(!here().contains(&1));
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
            let listed = || workers().iter().find(|&&(p, _)| p == w.id()).copied();
            assert_eq!(listed(), Some((w.id(), true)));
            // (only this test ends it: it holds no card)
            w.kill().unwrap();
            let (id, mut said) = (w.id(), Vec::new());
            watch(id, LONG, |s| said.push(s));
            assert!(said.len() == 1 && said[0].contains("has left"), "a worker that nobody asked for its code has left too: {said:?}");
            assert!(!here().contains(&id));
            w.wait().unwrap();
        }
    }
}
