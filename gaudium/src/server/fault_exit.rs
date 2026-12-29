//! `--exit-on-card-fault <dir>`: a server whose card is closed for good ends its process, so that
//! a service manager starts a new one. The driver tears the old process down completely.
//!
//! Off by default: the card then stays closed until a person restarts the server. Any fault that
//! closes the card counts as the same reason, because the text of a reason is no sign of its kind.
//! It leaves only once the worker that failed has: until then the worker may hold the card, and a
//! service manager would start a second opener beside it, or kill it. After [`TIMES`] within
//! [`WINDOW`] the server stays, closed, with its message. A model loaded again behind a failed
//! request counts as such an exit does.
use super::*;
use crate::engine::direct_left::{self, tell};
use crate::engine::direct_restarts::{self, Restarts, TIMES, WINDOW};

/// The process exit code (sysexits' "temporary failure, try again").
pub const EXIT_CODE: i32 = 75;
/// How long the replies under way may take behind a stop, or behind the reason to leave.
const REPLIES: Duration = Duration::from_secs(10);
/// After this the process ends behind a card fault, however far the ordinary shutdown came.
const LIMIT: Duration = Duration::from_secs(60);
/// What a shutdown that had to wait for the worker past [`LIMIT`] has for the rest.
const REST: Duration = Duration::from_secs(10);
/// What every stop has beyond its limit once no worker is left to wait for: it leaves the queue of the card
/// and sends the last replies. The service manager gives at least 30 s.
pub(super) const TAIL: Duration = Duration::from_secs(20);
/// What the ordinary way has beyond the limit, to save what it keeps and to say itself that the worker is
/// still there.
const SLACK: Duration = Duration::from_secs(5);

/// How long the replies that run when the server is asked to stop may go on. Shorter where the limit of the
/// stop is: a third of it.
const FINISH: Duration = Duration::from_secs(15);
/// What a request gets that a stopping server does not serve.
pub(super) const STOPS: &str = "the server is stopping";

/// The server has shut down behind a card fault.
static LEFT: AtomicBool = AtomicBool::new(false);

/// The exit code of a server that ends now, `failed` or not: [`EXIT_CODE`] behind a card fault, to be started
/// again. 0 while a worker is left: it may hold the card, and any other code makes some service managers
/// start the next server beside it.
// TODO(rusty-bends-overhaul): no exit code asks for a new server beside a living worker.
pub fn end_code(failed: bool) -> i32 {
    #[cfg(all(any(feature = "rattle", feature = "openrattle-native"), target_os = "linux", target_arch = "x86_64"))]
    if crate::panic_guard::hit().is_some() {
        behind_a_panic(Restarts::across_starts());
    }
    let code = code_of(direct_left::who_is_here().is_some(), LEFT.load(Ordering::Acquire), failed);
    #[cfg(all(not(any(feature = "rattle", feature = "openrattle-native")), target_os = "linux", target_arch = "x86_64"))]
    if code == 0 {
        return behind_a_fault_signal().unwrap_or(0);
    }
    code
}

/// The exit code of a process that is about to end without an error, if a fault signal from outside stopped it. None
/// while a worker is left, as in [`end_code`].
// TODO(rusty-bends-overhaul): as `end_code`: no exit code asks for a new server beside a living worker.
#[cfg(all(not(any(feature = "rattle", feature = "openrattle-native")), target_os = "linux", target_arch = "x86_64"))]
pub fn behind_a_fault_signal() -> Option<i32> {
    (crate::signals::fault_signal_asked() && direct_left::who_is_here().is_none()).then_some(crate::signals::FAULT_EXIT)
}

/// A panic in Rattle ends this server. A service manager may start it again as long as that is counted together with
/// the card faults: the input that caused the panic may come again with the next start.
// TODO(rusty-bends-overhaul): behind a panic no code asks for a new server that is not noted on disk, and none past
// TIMES within WINDOW.
#[cfg(all(any(feature = "rattle", feature = "openrattle-native"), target_os = "linux", target_arch = "x86_64"))]
fn behind_a_panic(kept: Option<Restarts>) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| match kept.map(|k| k.note()) {
        Some(Ok(n)) => tell(format_args!("[server] a panic in Rattle ends this server; it may be started again (reload or restart {n} of at most {TIMES} within {} minutes)", WINDOW.as_secs() / 60)),
        no => {
            let why = no.and_then(Result::err).unwrap_or_else(|| "nothing counts how often (--exit-on-card-fault is not set)".into());
            tell(format_args!("[server] a panic in Rattle ends this server; it must not be started again by itself: {why}"));
            crate::panic_guard::stay_down();
        }
    });
}

fn code_of(worker: bool, behind_a_fault: bool, failed: bool) -> i32 {
    match (worker, behind_a_fault) {
        (true, _) => 0,
        (false, true) => EXIT_CODE,
        (false, false) => failed.into(),
    }
}

/// The last words of the process. A log whose reader hangs takes none, and does not hold the end up.
fn last_words(words: String) {
    let (said, is) = std::sync::mpsc::channel();
    let says = thread::Builder::new().spawn(move || {
        tell(format_args!("{words}"));
        let _ = said.send(());
    });
    if says.is_ok() {
        let _ = is.recv_timeout(Duration::from_secs(1));
    }
}

/// Whether and since when this server leaves, and the requests it is still answering.
#[derive(Default)]
pub(super) struct FaultExit {
    since: std::sync::OnceLock<Instant>,
    /// Since when it stops, whoever asked.
    stopped: std::sync::OnceLock<Instant>,
    answering: AtomicU64,
}

/// A request being answered, until dropped.
pub(super) struct Answering<'a>(&'a AtomicU64);

impl Drop for Answering<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl FaultExit {
    /// The server stops from here on: it takes no request any more, only says how it is.
    pub(super) fn stop(&self) -> Instant {
        let since = *self.stopped.get_or_init(Instant::now);
        direct_left::stops(since);
        since
    }

    /// As [`Self::stop`], for this server alone: the limit counts for the whole process.
    #[cfg(test)]
    pub(super) fn stopped_for_test(&self) {
        let _ = self.stopped.set(Instant::now());
    }

    pub(super) fn stopping(&self) -> Option<Instant> {
        self.stopped.get().copied()
    }

    pub(super) fn answering(&self) -> Answering<'_> {
        self.answering.fetch_add(1, Ordering::AcqRel);
        Answering(&self.answering)
    }

    /// The card is closed for good (`why`): decides whether this process leaves.
    pub(super) fn card_closed(&self, cfg: &ServerConfig, why: &str) {
        let Some(dir) = cfg.exit_on_card_fault.as_deref() else { return };
        // (a stop that was asked for ends the process already)
        if crate::signals::term_requested() || self.since.get().is_some() {
            return;
        }
        match Restarts::File(direct_restarts::file(dir, cfg.port)).note() {
            Ok(n) => {
                tell(format_args!("[server] card fault: this server exits with code {EXIT_CODE}, once its worker has left, to be started again (reload or restart {n} of at most {TIMES} within {} minutes): {why}", WINDOW.as_secs() / 60));
                let _ = self.since.set(Instant::now());
            }
            Err(stays) => tell(format_args!("[server] card fault: this server does not exit, {stays}; the card stays closed: {why}")),
        }
    }

    /// Whether the server stops accepting now: it leaves, and every request has its answer or had
    /// the time for it.
    pub(super) fn due(&self) -> bool {
        self.due_beside(direct_left::stays())
    }

    /// The same, where `stays` says whether a worker that failed is still there.
    // TODO(rusty-bends-overhaul): a server never leaves by itself while a worker of it may hold the card.
    pub(super) fn due_beside(&self, stays: bool) -> bool {
        !stays && self.since.get().is_some_and(|t| t.elapsed() >= REPLIES || self.answering.load(Ordering::Acquire) == 0)
    }

    /// Waits until every reply under way is sent, or had the time for it behind `stopped`. One that is cut
    /// off then is shorter than its `Content-Length` says. How many are.
    // TODO(rusty-bends-overhaul): the process ends behind no reply that is still being sent, except one that
    // had REPLIES for it.
    pub(super) fn answered(&self, stopped: Instant) -> u64 {
        let since = self.since.get().copied().unwrap_or(stopped);
        loop {
            let left = self.answering.load(Ordering::Acquire);
            if left == 0 || since.elapsed() >= REPLIES {
                return left;
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    /// The accept loop has ended. A server that leaves asks its threads to stop as a signal would,
    /// and its shutdown gets a limit.
    pub(super) fn begin(&self) {
        if self.since.get().is_none() {
            return;
        }
        crate::signals::term_flag().store(true, Ordering::Release);
        LEFT.store(true, Ordering::Release);
        thread::spawn(|| {
            thread::sleep(LIMIT);
            // (a stop signal ends the wait of `due`, the worker may still be there)
            if direct_left::stays() {
                while direct_left::stays() && !direct_left::stop_is_over() {
                    thread::sleep(Duration::from_millis(200));
                }
                thread::sleep(REST);
            }
            last_words(format!("[server] the shutdown behind the card fault took longer than {} s: the process ends now", LIMIT.as_secs()));
            end_now(end_code(false));
        });
    }
}

/// What a stop waits for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Waits {
    /// A worker closes the card, or one that failed has not left.
    Close,
    Load,
    /// A request, or other work, has the card.
    Request,
    Rest,
}

impl Waits {
    /// The reason in `/health`, and the words for it.
    pub(super) fn told(self) -> (&'static str, &'static str) {
        match self {
            Self::Close => ("card_closing", "waits until its worker has closed the card"),
            Self::Load => ("load_ending", "waits until its worker has ended the load of a model and closed the card"),
            Self::Request => ("request_ending", "waits until its worker has ended the work under way and closed the card"),
            Self::Rest => ("stopping", "ends"),
        }
    }
}

impl AppState {
    /// The lock `m`. While the server stops, also one that a panic left behind: a worker may still hold the
    /// card, and the stop goes on for it. Before that, a panic keeps its lock closed.
    // TODO(rusty-bends-overhaul): no earlier panic ends a stop before the workers have left or its limit.
    pub(super) fn held<'a, T>(&self, m: &'a Mutex<T>) -> std::sync::MutexGuard<'a, T> {
        m.lock().unwrap_or_else(|p| {
            assert!(self.fault_exit.stopping().is_some(), "a panic left this lock behind");
            m.clear_poison();
            p.into_inner()
        })
    }

    /// What a stop waits for. It waits for no lock: whoever has one may be what hangs.
    pub(super) fn waits(&self) -> Waits {
        use std::sync::TryLockError::{Poisoned, WouldBlock};
        if direct_left::closing() {
            return Waits::Close;
        }
        let of = |s: &EngineSlot| match s.lifecycle {
            Lifecycle::Stopping => Some(Waits::Close),
            Lifecycle::Loading(_) => Some(Waits::Load),
            _ => (s.active_requests > 0).then_some(Waits::Request),
        };
        for _ in 0..20 {
            let seen = match self.slot.try_lock() {
                Ok(s) => of(&s),
                Err(Poisoned(p)) => of(&p.into_inner()),
                Err(WouldBlock) => {
                    thread::sleep(Duration::from_millis(5));
                    continue;
                }
            };
            let busy = matches!(self.card_op.try_lock(), Err(WouldBlock));
            return seen.unwrap_or(if busy { Waits::Request } else { Waits::Rest });
        }
        Waits::Request
    }
}

/// Ends the replies of a server that stops since `stopped`, until it `ends`: a request that still waits for
/// the card at once, one that runs after [`FINISH`], at its next step. Otherwise a long reply uses up the
/// limit of the stop, and a service manager kills the worker in the middle of its work.
// TODO(rusty-bends-overhaul): behind FINISH no request of a stopping server holds the card for longer than
// a cancelled one does.
pub(super) fn end_replies(state: &AppState, stopped: Instant, ends: &AtomicBool) {
    let grace = FINISH.min(direct_left::stop_limit() / 3);
    while !ends.load(Ordering::Acquire) {
        let late = stopped.elapsed() >= grace;
        // (asked again and again: a request may have come in just before the stop)
        let all: Vec<_> = state.cancels.lock().unwrap_or_else(|p| p.into_inner()).iter().map(|(id, e)| (id.clone(), Arc::clone(e))).collect();
        let (mut waited, mut ran) = (0, Vec::new());
        for (id, e) in &all {
            match e.end_by_stop(late) {
                Some(true) => ran.push(id.as_str()),
                Some(false) => waited += 1,
                None => {}
            }
        }
        if waited + ran.len() > 0 {
            state.turns.wake();
            tell(format_args!("[server] the server stops: {waited} waiting requests are refused, {} running replies are cut now, {:.0} s after the stop: [{}]", ran.len(), stopped.elapsed().as_secs_f64(), ran.join(", ")));
        }
        thread::sleep(Duration::from_millis(20));
    }
}

/// Ends the process at the limit of the stop, whatever hangs, until dropped.
pub(super) struct Deadline(Arc<AtomicU8>);

const WAITING: u8 = 0;
const ENDING: u8 = 1;
const ENDED: u8 = 2;

impl Deadline {
    /// The stop of `state` since `stopped`. It never ends a worker, and says which one it leaves.
    // TODO(rusty-bends-overhaul): a stop ends within its limit and TAIL, whichever lock or worker hangs.
    pub(super) fn new(state: &Arc<AppState>, stopped: Instant) -> Self {
        let (phase, limit) = (Arc::new(AtomicU8::new(WAITING)), direct_left::stop_limit());
        let (at, state) = (Arc::clone(&phase), Arc::clone(state));
        let watch = move || {
            loop {
                let more = match at.load(Ordering::Acquire) {
                    WAITING => SLACK,
                    ENDING => TAIL,
                    _ => return,
                };
                let left = (stopped + limit + more).saturating_duration_since(Instant::now());
                if left.is_zero() {
                    break;
                }
                thread::sleep(left.min(Duration::from_millis(100)));
            }
            // (whatever fails in the message, the process ends)
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let why = state.waits().told();
                let there = match direct_left::who_is_here() {
                    Some(who) => format!("{who} may still hold the card and is left alone. Do not kill it, a kill with work under way can reset the card"),
                    None => "No worker is left; a model that runs without one may have been on the card in this process".into(),
                };
                last_words(format!("[server] the stop took longer than {} s (--stop-limit): the server ends now. It still {} ({}). {there}", limit.as_secs(), why.1, why.0));
            }));
            end_now(end_code(false));
        };
        if let Err(e) = crate::threads::spawn_os(thread::Builder::new().name("gaudium-stop".into()), watch) {
            tell(format_args!("[server] nothing ends a stop that hangs: {e}"));
        }
        Self(phase)
    }

    /// No worker is waited for any more.
    pub(super) fn waited(&self) {
        self.0.store(ENDING, Ordering::Release);
    }
}

impl Drop for Deadline {
    fn drop(&mut self) {
        self.0.store(ENDED, Ordering::Release);
    }
}

/// Ends the process without exit handlers, which may be what hangs.
#[allow(unsafe_code)]
fn end_now(code: i32) -> ! {
    unsafe extern "C" {
        fn _exit(code: i32) -> !;
    }
    #[cfg(all(any(feature = "rattle", feature = "openrattle-native"), target_os = "linux", target_arch = "x86_64"))]
    let code = crate::panic_guard::before_the_end(code);
    // SAFETY: `_exit` takes a plain number and never returns.
    unsafe { _exit(code) }
}

/// Checks at the start that the notes can be written, before the card is touched.
pub(super) fn check(cfg: &ServerConfig) -> Result<(), String> {
    let Some(dir) = cfg.exit_on_card_fault.as_deref() else { return Ok(()) };
    let bad = |e: String| format!("--exit-on-card-fault {}: {e}", dir.display());
    if !dir.is_absolute() || !dir.is_dir() {
        return Err(bad("give an existing directory by its absolute path".into()));
    }
    let probe = direct_restarts::file(dir, cfg.port).with_extension("new");
    std::fs::File::create(&probe).and_then(|_| std::fs::remove_file(&probe)).map_err(|e| bad(format!("cannot write there: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A service manager gives a stop at least 30 s more than its limit.
    #[test]
    fn a_stop_ends_before_the_service_manager_does() {
        assert!(SLACK < TAIL && TAIL <= Duration::from_secs(20) && REST < TAIL);
    }

    #[test]
    fn a_server_asks_for_a_new_one_only_once_no_worker_is_left() {
        for fault in [false, true] {
            assert_eq!([false, true].map(|failed| code_of(true, fault, failed)), [0, 0]);
        }
        assert_eq!([false, true].map(|failed| code_of(false, true, failed)), [EXIT_CODE; 2]);
        assert_eq!([false, true].map(|failed| code_of(false, false, failed)), [0, 1]);
    }

    #[test]
    fn a_server_leaves_once_its_requests_are_answered() {
        let exit = FaultExit::default();
        assert!(!exit.due_beside(false));
        let one = exit.answering();
        exit.since.set(Instant::now()).unwrap();
        assert!(!exit.due_beside(false));
        drop(one);
        assert!(!exit.due_beside(true), "it left while its worker may hold the card");
        assert!(exit.due_beside(false));
    }

    #[test]
    fn a_reply_under_way_holds_the_process_for_a_limited_time() {
        let exit = FaultExit::default();
        assert_eq!(exit.answered(Instant::now()), 0);
        let one = exit.answering();
        assert_eq!(exit.answered(Instant::now().checked_sub(REPLIES).unwrap()), 1);
        thread::scope(|s| {
            s.spawn(|| {
                thread::sleep(Duration::from_millis(50));
                drop(one);
            });
            assert_eq!(exit.answered(Instant::now()), 0);
        });
        // (one that leaves behind a fault counts from there)
        let exit = FaultExit::default();
        let _one = exit.answering();
        exit.since.set(Instant::now().checked_sub(REPLIES).unwrap()).unwrap();
        assert_eq!(exit.answered(Instant::now()), 1);
    }
}
