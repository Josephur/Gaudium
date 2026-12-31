//! Process-wide signal dispositions: SIGINT, SIGTERM, SIGHUP and SIGQUIT for clean shutdown between
//! synced launches, and SIGPIPE ignored.
//!
//! Loading SCAL directly or through SynapseAI can replace the process signal dispositions:
//! the runtime's logger installs one crash handler for SIGINT, SIGTERM, SIGPIPE and most other
//! signals. That handler formats and opens log files inside the signal, on the small alternate
//! signal stack each Rust thread has, and overflows it; the resulting SIGSEGV re-enters the
//! handler, which then either ends the process or waits forever on a lock its first call holds.
//! A client that closes its connection while the server writes to it raises SIGPIPE, so a
//! closed browser tab could crash or hang the server. [`reassert`] puts the engine's dispositions
//! back after each such step: SIGPIPE ignored again in every mode (a write to a closed socket then
//! returns an error, which the server handles, as Rust programs expect), and, once [`install`]
//! was called, the engine's stop-request handler for SIGINT, SIGTERM, SIGHUP and SIGQUIT.
//!
//! SIGHUP (the terminal is gone) and SIGQUIT (Ctrl-\\) end a process at once by default, with work on
//! the card still under way. Whoever starts a program with one of them ignored, as `nohup` and shells
//! do for a program in the background, wants it to go on: such a signal stays ignored.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::panic_guard::{sigaction, Action};

#[cfg(not(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64")))]
static TERM_FLAG: AtomicBool = AtomicBool::new(false);
static WANTED: AtomicBool = AtomicBool::new(false);
#[cfg(not(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64")))]
static STOPS: AtomicUsize = AtomicUsize::new(0);

#[cfg(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64"))]
#[repr(C)]
struct SignalState {
    term_flag: AtomicBool,
    stops: AtomicUsize,
    from_outside: AtomicUsize,
}

#[cfg(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64"))]
// TODO(proof #1217): SignalState size, alignment and field offsets match panic_park_x86_64.S.
const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<SignalState>() == 24);
    assert!(align_of::<SignalState>() == 8);
    assert!(offset_of!(SignalState, term_flag) == 0);
    assert!(offset_of!(SignalState, stops) == 8);
    assert!(offset_of!(SignalState, from_outside) == 16);
};

#[cfg(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn signal_state_abi() -> (usize, usize, usize, usize) {
    use std::mem::{offset_of, size_of};
    (
        offset_of!(SignalState, term_flag),
        offset_of!(SignalState, stops),
        offset_of!(SignalState, from_outside),
        size_of::<SignalState>(),
    )
}

#[cfg(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64"))]
#[allow(unsafe_code)]
pub(crate) fn arm_state() {
    // SAFETY: `SIGNAL_STATE` is `'static` with interior-mutable atomics.
    unsafe {
        let _ = gaudium_signal_arm((&SIGNAL_STATE as *const SignalState).cast_mut());
    }
}

#[cfg(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64"))]
static SIGNAL_STATE: SignalState = SignalState {
    term_flag: AtomicBool::new(false),
    stops: AtomicUsize::new(0),
    from_outside: AtomicUsize::new(0),
};

#[cfg(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64"))]
unsafe extern "C" {
    fn gaudium_signal_arm(state: *mut SignalState) -> usize;
}

#[cfg(not(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64")))]
extern "C" fn on_term_signal(_sig: i32) {
    TERM_FLAG.store(true, Ordering::Relaxed);
    STOPS.fetch_add(1, Ordering::Relaxed);
}

/// The stop signals that did not come from this process itself.
#[cfg(all(not(feature = "openrattle-native"), target_os = "linux", target_arch = "x86_64"))]
static FROM_OUTSIDE: AtomicUsize = AtomicUsize::new(0);

#[cfg(all(not(feature = "openrattle-native"), target_os = "linux", target_arch = "x86_64"))]
extern "C" fn on_term_from(signal: i32, info: *const crate::panic_guard::Info, _: *mut std::ffi::c_void) {
    if !crate::panic_guard::is_own(info) {
        FROM_OUTSIDE.fetch_add(1, Ordering::Relaxed);
    }
    on_term_signal(signal);
}

/// Of [`stops_asked`], those that somebody else sent: not the panic guard's own. The kernel keeps only one of two
/// that wait at the same time.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn stops_from_outside() -> usize {
    #[cfg(feature = "openrattle-native")]
    return SIGNAL_STATE.from_outside.load(Ordering::Relaxed);
    #[cfg(not(feature = "openrattle-native"))]
    FROM_OUTSIDE.load(Ordering::Relaxed)
}

/// The stop signals this process got.
pub fn stops_asked() -> usize {
    #[cfg(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64"))]
    return SIGNAL_STATE.stops.load(Ordering::Relaxed);
    #[cfg(not(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64")))]
    STOPS.load(Ordering::Relaxed)
}

const SIGHUP: i32 = 1;
const SIGINT: i32 = 2;
const SIGQUIT: i32 = 3;
const SIGPIPE: i32 = 13;
const SIGTERM: i32 = 15;
/// `SIG_IGN` as `signal` takes it.
const SIG_IGN: usize = 1;

unsafe extern "C" {
    /// `signal(2)`; the handler is a function address or `SIG_IGN` / `SIG_DFL`.
    fn signal(sig: i32, handler: usize) -> usize;
}

/// Take ownership of child exits before the executable starts its first
/// thread. An ignored SIGCHLD survives exec and makes the kernel discard
/// exit statuses, releasing the child number before its owner can wait.
/// Library users that spawn workers must likewise retain exclusive waits.
/// TODO(proof #1217): a child retains its number until its own wait.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[allow(unsafe_code)]
pub fn claim_child_exits() -> std::io::Result<()> {
    const SIGCHLD: i32 = 17;
    const SIG_DFL: usize = 0;
    // SAFETY: use the default disposition, never a Rust function pointer.
    if unsafe { signal(SIGCHLD, SIG_DFL) } == usize::MAX {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// The signals of [`left_alone`].
const UNLESS_IGNORED: [i32; 2] = [SIGHUP, SIGQUIT];

/// Which of [`UNLESS_IGNORED`] were ignored when this process began. Asked for the first time ahead of the runtime's
/// logger, which takes both of them.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[allow(unsafe_code)]
pub(crate) fn left_alone() -> [bool; 2] {
    static AT_THE_START: std::sync::OnceLock<[bool; 2]> = std::sync::OnceLock::new();
    *AT_THE_START.get_or_init(|| UNLESS_IGNORED.map(|signal| {
        let mut action = Action { handler: 0, mask: [0; 16], flags: 0, restorer: 0 };
        // SAFETY: only reads the action, into room for a whole one.
        unsafe { sigaction(signal, std::ptr::null(), &mut action) == 0 && action.handler == SIG_IGN }
    }))
}

/// Puts back what whoever started this process ignored. The others of [`UNLESS_IGNORED`], for a handler.
// TODO(proof #1217): a SIGHUP or SIGQUIT that was ignored at the start never asks for a stop.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[allow(unsafe_code)]
fn ignore_again() -> impl Iterator<Item = i32> {
    UNLESS_IGNORED.into_iter().zip(left_alone()).filter_map(|(sig, ignored)| {
        if ignored {
            // SAFETY: `SIG_IGN` installs no code; it only changes the disposition.
            unsafe { signal(sig, SIG_IGN) };
        }
        (!ignored).then_some(sig)
    })
}

#[allow(unsafe_code)]
fn set_handlers() {
    #[cfg(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64"))]
    {
        // SAFETY: `SIGNAL_STATE` is `'static` with interior-mutable atomics; returns raw asm handler address.
        let handler = unsafe { gaudium_signal_arm((&SIGNAL_STATE as *const SignalState).cast_mut()) };
        [SIGINT, SIGTERM].into_iter().chain(ignore_again()).for_each(|signal| crate::panic_guard::set_raw_stop_handler(signal, handler));
    }
    #[cfg(all(not(feature = "openrattle-native"), target_os = "linux", target_arch = "x86_64"))]
    [SIGINT, SIGTERM].into_iter().chain(ignore_again()).for_each(|signal| crate::panic_guard::set_stop_handler(signal, on_term_from));
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    // SAFETY: the handler only performs async-signal-safe atomic operations.
    unsafe {
        // The signal ABI takes either a C function address or a sentinel word.
        // The transmute checks the word and C function pointer sizes at compile time.
        let handler = std::mem::transmute::<extern "C" fn(i32), usize>(on_term_signal);
        signal(SIGINT, handler);
        signal(SIGTERM, handler);
        for sig in UNLESS_IGNORED {
            if signal(sig, handler) == SIG_IGN {
                signal(sig, SIG_IGN);
            }
        }
    }
}

/// Runs `look` and then puts back what this process did on every signal that the runtime's logger takes. For a
/// process that loads the runtime library only to look at it, and may not have called [`install`] yet: Ctrl-C and
/// SIGTERM end it afterwards as they did before.
// TODO(proof #1217): behind `look` every signal of `TAKEN` has the action it had ahead of it.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[allow(unsafe_code)]
pub fn kept<T>(look: impl FnOnce() -> T) -> T {
    /// SIGHUP, SIGINT, SIGQUIT, SIGILL, SIGABRT, SIGBUS, SIGFPE, SIGSEGV, SIGPIPE and SIGTERM.
    const TAKEN: [i32; 10] = [1, 2, 3, 4, 6, 7, 8, 11, 13, 15];
    let before = TAKEN.map(|signal| {
        let mut action = Action { handler: 0, mask: [0; 16], flags: 0, restorer: 0 };
        // SAFETY: only reads the action, into room for a whole one.
        (unsafe { sigaction(signal, std::ptr::null(), &mut action) } == 0).then_some((signal, action))
    });
    let seen = look();
    for (signal, action) in before.into_iter().flatten() {
        // SAFETY: the action that this process had a moment ago.
        unsafe { sigaction(signal, &action, std::ptr::null_mut()) };
    }
    seen
}

#[allow(unsafe_code)]
fn ignore_broken_pipe() {
    // SAFETY: `SIG_IGN` installs no code; it only changes the disposition.
    unsafe {
        signal(SIGPIPE, SIG_IGN);
    }
}

/// Installs the stop-request handler for SIGINT and SIGTERM, and for SIGHUP and SIGQUIT unless they were ignored when
/// the process began. Clears any earlier request.
pub fn install() {
    term_flag().store(false, Ordering::Relaxed);
    WANTED.store(true, Ordering::Relaxed);
    set_handlers();
}

/// Puts the engine's dispositions back: SIGPIPE ignored always, SIGHUP and SIGQUIT if they were ignored at the start,
/// and the stop-request handler if `install` was called earlier. Call after any step that may have changed signal dispositions:
/// loading the runtime library, `synInitialize`, opening or closing SCAL and `synDestroy`.
pub fn reassert() {
    ignore_broken_pipe();
    if WANTED.load(Ordering::Relaxed) {
        set_handlers();
    } else {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        ignore_again().for_each(drop);
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    crate::panic_guard::reassert();
}

/// Asks this process to stop as SIGTERM from outside does. Takes no lock and no memory.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn ask_for_stop() {
    if WANTED.load(Ordering::Relaxed) {
        crate::panic_guard::terminate_self();
    } else {
        term_flag().store(true, Ordering::Relaxed);
    }
}

/// True once a stop signal has been received since the last `install`.
pub fn term_requested() -> bool {
    term_flag().load(Ordering::Relaxed)
}

/// The stop-request flag itself, for APIs that take a cancellation `AtomicBool`.
pub fn term_flag() -> &'static AtomicBool {
    #[cfg(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64"))]
    return &SIGNAL_STATE.term_flag;
    #[cfg(not(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64")))]
    &TERM_FLAG
}

/// Asks the load of an engine to end. A load in a worker process gets the request as SIGTERM, so
/// an unload, a model switch and a stop of the server all take the worker's one stop path.
#[derive(Clone, Debug, Default)]
pub struct LoadStop {
    /// This load only, for good.
    this: Arc<AtomicBool>,
    /// Whatever load runs, while a [`LoadStopClaim`] is alive.
    any: Arc<AtomicUsize>,
}

/// Ends every load that shares a [`LoadStop`]'s claims, until it is dropped.
pub struct LoadStopClaim(Arc<AtomicUsize>);

impl LoadStop {
    // TODO(proof #1217): a stop is asked iff this load was stopped, a claim is alive or
    // the process is stopping.
    pub fn asked(&self) -> bool {
        self.this.load(Ordering::SeqCst) || self.any.load(Ordering::SeqCst) > 0 || term_requested()
    }

    /// The stop of the next load: under the same claims, and not stopped itself.
    pub fn next(&self) -> Self {
        Self { this: Arc::default(), any: Arc::clone(&self.any) }
    }

    pub fn stop(&self) {
        self.this.store(true, Ordering::SeqCst);
    }

    pub fn claim(&self) -> LoadStopClaim {
        self.any.fetch_add(1, Ordering::SeqCst);
        LoadStopClaim(Arc::clone(&self.any))
    }
}

impl Drop for LoadStopClaim {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Sends SIGTERM to `child` once it catches the signal, and returns whether it was sent. Before
/// that the signal would end it without the clean way out its handler leads to. A status that cannot
/// be read (for example, when no free descriptor is available) is no word on the handler: nothing is
/// sent, and the caller asks again or learns from the child itself that it is ready.
// TODO(proof #1217): only an unreaped child of this process is ever signalled.
pub fn stop_child(child: &mut crate::process::Child) -> bool {
    let status = std::fs::read_to_string(format!("/proc/{}/status", child.id())).unwrap_or_default();
    catches(&status, SIGTERM) && terminate_child(child)
}

/// Sends SIGTERM to `child` whether or not it handles it, and returns whether it was sent. False: it
/// has ended, or the signal could not be sent now. An owner that still has the child asks again.
/// The queue and the vision runner use it, and owners of a worker that said it has its handler.
/// Use [`stop_child`] for a worker that has not.
// TODO(proof #1217): the signal reaches the original child or nobody, whoever else collects children.
pub fn terminate_child(child: &mut crate::process::Child) -> bool {
    #[cfg(feature = "openrattle-native")]
    {
        // The launch handle stays bound to this child even if the kernel
        // reaps it between a status check and this signal.
        child.terminate().is_ok()
    }
    // Also check the cached status. A second call after wait must not
    // use the number again, even if another process has acquired it.
    #[cfg(all(not(feature = "openrattle-native"), target_os = "linux", target_arch = "x86_64"))]
    {
        // (behind a panic the guard collects children too)
        crate::panic_guard::terminate(child.id(), || matches!(child.try_wait(), Ok(None)))
    }
    #[cfg(not(any(
        feature = "openrattle-native",
        all(target_os = "linux", target_arch = "x86_64")
    )))]
    #[allow(unsafe_code)]
    {
        unsafe extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        if !matches!(child.try_wait(), Ok(None)) {
            return false;
        }
        // SAFETY: kill takes two integers. We own the wait exclusively and
        // claimed child exits before spawning. Even a simultaneous exit
        // leaves the number assigned until we wait.
        unsafe { kill(child.id() as i32, SIGTERM) == 0 }
    }
}

/// Whether a process with this `/proc/<pid>/status` has a handler of its own for `sig`.
fn catches(status: &str, sig: i32) -> bool {
    status
        .lines()
        .find_map(|l| l.strip_prefix("SigCgt:"))
        .and_then(|m| u64::from_str_radix(m.trim(), 16).ok())
        .is_some_and(|m| m >> (sig - 1) & 1 == 1)
}

/// Waits until `fd` is readable (a listening socket: a connection is waiting), `timeout_ms`
/// passed or a signal reached this thread, and returns whether `fd` is readable. A loop that
/// must also notice a stop request waits here instead of sleeping between polls, so what it
/// waits for is handled when it arrives; it checks [`term_requested`] after every return.
#[allow(unsafe_code)]
pub fn wait_readable(fd: i32, timeout_ms: i32) -> bool {
    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }
    unsafe extern "C" {
        fn poll(fds: *mut PollFd, nfds: std::ffi::c_ulong, timeout: i32) -> i32;
    }
    const POLLIN: i16 = 0x001;
    let mut p = PollFd {
        fd,
        events: POLLIN,
        revents: 0,
    };
    // SAFETY: `p` is one valid `pollfd` for the duration of the call.
    let n = unsafe { poll(&mut p, 1, timeout_ms) };
    if n < 0 && std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
        // the wait itself failed: a caller that loops on it must not spin
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    n > 0 && (p.revents & POLLIN) != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stop_flag_engines_watch_is_the_one_the_handler_sets() {
        // `main` hands `term_flag()` to cancellable generation, `on_term_signal` writes
        // `TERM_FLAG` and `term_requested` reads it: all three must be the same atomic (the test
        // never sets it, other tests in this process read it)
        #[cfg(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64"))]
        assert!(std::ptr::eq(term_flag(), &SIGNAL_STATE.term_flag));
        #[cfg(not(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64")))]
        assert!(std::ptr::eq(term_flag(), &TERM_FLAG));
    }

    #[test]
    fn a_claim_ends_every_load_while_it_lasts_and_a_stop_ends_one() {
        let first = LoadStop::default();
        let (seen, second) = (first.clone(), first.next());
        assert!(!seen.asked() && !second.asked());
        let (a, b) = (first.claim(), second.claim());
        drop(a);
        assert!(seen.asked() && second.asked());
        drop(b);
        assert!(!seen.asked() && !second.asked());
        first.stop();
        assert!(seen.asked() && !second.asked() && !first.next().asked());
    }

    #[test]
    fn a_process_catches_a_signal_only_by_a_handler_of_its_own() {
        let status = "SigIgn:\t0000000000004000\nSigCgt:\t0000000000000002\n";
        assert!(catches(status, SIGINT));
        assert!(!catches(status, SIGTERM));
        assert!(catches("SigCgt:\t0000000000004000\n", SIGTERM));
        assert!(!catches("", SIGTERM));
    }

    extern "C" fn foreign_handler(_sig: i32) {}

    /// The actions of the logger's signals, as numbers.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[allow(unsafe_code)]
    fn actions() -> Vec<(usize, i32)> {
        (1..=15).filter(|n| ![9, 10, 12, 14].contains(n)).map(|signal| {
            let mut action = Action { handler: 0, mask: [0; 16], flags: 0, restorer: 0 };
            // SAFETY: only reads the action.
            assert_eq!(unsafe { sigaction(signal, std::ptr::null(), &mut action) }, 0);
            // (glibc adds SA_RESTORER, 0x400_0000, to each action it sets)
            (action.handler, action.flags & !0x400_0000)
        }).collect()
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    #[allow(unsafe_code)]
    fn a_look_at_the_runtime_leaves_every_signal_as_it_was() {
        const ALONE: &str = "TEST_KEPT_SIGNALS";
        if std::env::var_os(ALONE).is_none() {
            // (the actions hold for the whole process)
            let run = crate::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap()])
                .env(ALONE, "1")
                .output()
                .unwrap();
            assert!(run.status.success() && String::from_utf8_lossy(&run.stdout).contains("1 passed"), "{run:?}");
            return;
        }
        // before `install` and after it
        for installed in [false, true] {
            if installed {
                install();
            }
            let before = actions();
            let changed = kept(|| {
                for signal_number in [1, 2, 3, 4, 6, 7, 8, 11, 13, 15] {
                    // SAFETY: the handler does nothing.
                    unsafe { signal(signal_number, foreign_handler as extern "C" fn(i32) as usize) };
                }
                // (the SDK's hook, which leaves SIGINT and SIGTERM to the logger ahead of `install`)
                reassert();
                actions()
            });
            assert_ne!(changed, before);
            assert_eq!(actions(), before, "installed: {installed}");
        }
    }

    #[test]
    #[allow(unsafe_code)]
    fn reassert_takes_sigpipe_back_from_a_foreign_handler() {
        // what the runtime's logger does when it loads
        // SAFETY: the handler does nothing; the disposition is restored below.
        unsafe { signal(SIGPIPE, foreign_handler as extern "C" fn(i32) as usize) };
        reassert();
        // SAFETY: setting `SIG_IGN` again returns the disposition `reassert` left
        let left = unsafe { signal(SIGPIPE, SIG_IGN) };
        assert_eq!(left, SIG_IGN, "SIGPIPE must be ignored after reassert");

        // a write to a socket whose peer is gone now fails instead of raising the signal
        use std::io::Write;
        use std::os::fd::{AsRawFd, FromRawFd};
        let (a, b) = std::os::unix::net::UnixStream::pair().unwrap();
        // (a process that another test starts just now holds a copy of `b` until it runs its own program: a drop alone
        // leaves that copy open, and the write goes through)
        b.shutdown(std::net::Shutdown::Both).unwrap();
        drop(b);
        // a plain `write(2)`, as OpenSSL's socket writes are (no MSG_NOSIGNAL)
        // SAFETY: `dup` of a live descriptor; the File owns the copy
        let mut f = unsafe { std::fs::File::from_raw_fd(libc_dup(a.as_raw_fd())) };
        let e = f.write(b"x").unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::BrokenPipe);
    }

    #[allow(unsafe_code)]
    fn libc_dup(fd: i32) -> i32 {
        unsafe extern "C" {
            fn dup(fd: i32) -> i32;
        }
        // SAFETY: `dup` on a descriptor the caller keeps open
        let d = unsafe { dup(fd) };
        assert!(d >= 0);
        d
    }

    #[test]
    fn wait_readable_ends_when_a_connection_arrives_not_at_the_timeout() {
        use std::net::{TcpListener, TcpStream};
        use std::os::fd::AsRawFd;
        use std::time::{Duration, Instant};

        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        l.set_nonblocking(true).unwrap();
        let addr = l.local_addr().unwrap();

        // nothing to accept: the wait runs to its timeout
        let t0 = Instant::now();
        assert!(!wait_readable(l.as_raw_fd(), 40));
        assert!(t0.elapsed() >= Duration::from_millis(30));

        // a connection made during the wait ends it at once. (The quickest of five: a busy machine
        // wakes a thread later, never earlier. 55 ms: a wait that looks every 25, 40 or 50 ms wakes
        // 18 ms late or more each time.)
        let late = || {
            let client = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(55));
                let t_connect = Instant::now();
                (TcpStream::connect(addr).unwrap(), t_connect)
            });
            assert!(wait_readable(l.as_raw_fd(), 10_000));
            let t_woke = Instant::now();
            assert!(l.accept().is_ok());
            let (_stream, t_connect) = client.join().unwrap();
            t_woke.saturating_duration_since(t_connect)
        };
        let all: Vec<Duration> = (0..5).map(|_| late()).collect();
        assert!(all.iter().any(|late| *late < Duration::from_millis(10)), "woke {all:?} after the connects");

        // an invalid descriptor is not readable, and the wait does not spin on it
        assert!(!wait_readable(-1, 0));
    }
}
