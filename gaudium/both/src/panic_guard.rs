//! What ends the process in order when code written in Rattle panics (feature `rattle`).
//!
//! A panic there does not unwind: it raises a signal on its thread, SIGILL for a panic, a bad index, an
//! overflow or a division by zero, SIGTRAP for a full stack, SIGABRT for a panic of Rust code below it. By
//! default the process then dies at once, with work on the card still running. Here the handler parks that
//! thread for good, so what it has lent out stays valid, and an ordinary thread asks the process to stop as
//! SIGTERM does: the owner of the card finishes its step, drains and closes.
//!
//! The process then ends with [`EXIT_CODE`] if all of that went well, and with [`EXIT_NOT_IN_ORDER`] if anything
//! did not: the way out failed or took longer than [`LIMIT`], or a card's close failed or was not confirmed. It never
//! ends while it may still have a card ([`may_have_a_card`]), however long that takes: it stays, and says why.
//!
//! The parked thread may have a lock that the way out needs. Then nobody asks a worker to close its card any more, and
//! the worker would wait for this process as this process waits for it. So before the guard waits it lets go of what
//! this process started ([`let_go`]): a worker whose server is gone drains its card, closes it and ends.
//!
//! [`EXIT_CODE`] may be started again by a service manager, [`EXIT_NOT_IN_ORDER`] must not: a person looks first.
//!
//! The runtime's loader sets its own handlers for these signals; [`crate::signals::reassert`] puts these back.
use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicU8, AtomicUsize, Ordering::SeqCst};
use std::sync::OnceLock;
use std::time::Duration;

/// The process exit code behind a panic (sysexits' "internal software error") whose way out went well: the program
/// ended without an error, every card is closed and no close failed.
pub const EXIT_CODE: i32 = 70;
/// The code behind a panic where that is not so. The cards are closed here too.
pub const EXIT_NOT_IN_ORDER: i32 = 71;
/// How long the way out may take where nobody says otherwise ([`set_limit`]). Longer than what a server gives its own
/// stop, which waits for its worker. Behind it the guard ends the process itself, once no card can be open.
pub const LIMIT: Duration = Duration::from_secs(350);

const SIGILL: i32 = 4;
const SIGTRAP: i32 = 5;
const SIGABRT: i32 = 6;
const SIGTERM: i32 = 15;
const SIGNALS: [i32; 3] = [SIGILL, SIGTRAP, SIGABRT];
const SA_SIGINFO: i32 = 4;
const SA_RESTART: i32 = 0x1000_0000;
/// A full stack has no room for the handler.
const SA_ONSTACK: i32 = 0x0800_0000;

/// The first signal and its thread. `HIT` is written last.
static HIT: AtomicI32 = AtomicI32::new(0);
static TAKEN: AtomicBool = AtomicBool::new(false);
static THREAD: AtomicI32 = AtomicI32::new(0);
static OWN: AtomicBool = AtomicBool::new(false);
/// The guard has asked for the stop.
static ASKED: AtomicBool = AtomicBool::new(false);
/// The write end of the pipe the guard's thread waits on, once it does.
static BELL: AtomicI32 = AtomicI32::new(-1);
/// The cards that were [`opening`] and have no confirmed close.
static OPEN: AtomicUsize = AtomicUsize::new(0);
/// How the way out went. It is settled once: the watcher and the end of the program cannot both have their way.
static OUTCOME: AtomicU8 = AtomicU8::new(UNSETTLED);
const UNSETTLED: u8 = 0;
const WELL: u8 = 1;
const NOT_IN_ORDER: u8 = 2;
/// A stop that somebody else sent spoils the way out.
static ALONE: AtomicBool = AtomicBool::new(false);
static LIMIT_MS: AtomicU64 = AtomicU64::new(LIMIT.as_millis() as u64);
/// This process is a worker: whoever started it waits for its end and has nothing else from it.
static WORKER: AtomicBool = AtomicBool::new(false);
/// A new start of this program would come too often, or nobody counts it.
static STAYS_DOWN: AtomicBool = AtomicBool::new(false);
/// What [`let_go`] lets go: the process, and a descriptor of its own. For a worker that is this end of the connection,
/// for a helper the process itself. 0: free.
static STARTED: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];
const HELPER: u64 = 1 << 63;
const PIDFD_SEND_SIGNAL: std::ffi::c_long = 424;
const PIDFD_OPEN: std::ffi::c_long = 434;

/// glibc's `struct sigaction` on x86-64.
#[repr(C)]
struct Action {
    handler: usize,
    mask: [u64; 16],
    flags: i32,
    restorer: usize,
}

#[repr(C)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

extern "C" {
    fn sigaction(signal: i32, new: *const Action, old: *mut Action) -> i32;
    fn pause() -> i32;
    fn gettid() -> i32;
    fn getpid() -> i32;
    fn kill(pid: i32, signal: i32) -> i32;
    fn pipe2(ends: *mut i32, flags: i32) -> i32;
    fn read(fd: i32, to: *mut c_void, n: usize) -> isize;
    fn write(fd: i32, from: *const c_void, n: usize) -> isize;
    fn poll(fds: *mut PollFd, n: std::ffi::c_ulong, timeout: i32) -> i32;
    fn on_exit(call: extern "C" fn(i32, *mut c_void), arg: *mut c_void) -> i32;
    fn _exit(code: i32) -> !;
    fn open(path: *const c_char, flags: i32, ...) -> i32;
    fn close(fd: i32) -> i32;
    fn syscall(number: std::ffi::c_long, ...) -> std::ffi::c_long;
    fn readlinkat(dir: i32, path: *const c_char, to: *mut u8, n: usize) -> isize;
    fn waitid(which: i32, id: u32, info: *mut [u64; 16], options: i32) -> i32;
    fn shutdown(fd: i32, how: i32) -> i32;
    fn __errno_location() -> *mut i32;
}

/// The beginning of the kernel's `siginfo_t` on x86-64.
#[repr(C)]
pub(crate) struct Info {
    signal: i32,
    errno: i32,
    code: i32,
    _pad: i32,
    /// Of the sender, when a process sent it.
    pid: i32,
}

/// Whether this process sent the signal to itself.
// TODO(rusty-bends-overhaul): a signal from another process or from the terminal never counts as the guard's own.
#[allow(unsafe_code)]
pub(crate) fn is_own(info: *const Info) -> bool {
    // SAFETY: the kernel gives every handler with SA_SIGINFO a whole `siginfo_t`. `getpid` may be called there.
    !info.is_null() && unsafe { (*info).code <= 0 && (*info).pid == getpid() }
}

// TODO(rusty-bends-overhaul): a thread that enters never leaves, and only the first one is reported.
#[allow(unsafe_code)]
extern "C" fn park(signal: i32, info: *const Info, _: *mut c_void) {
    // SAFETY: atomics and async-signal-safe calls only. `info`: as in `is_own`.
    unsafe {
        if !TAKEN.swap(true, SeqCst) {
            THREAD.store(gettid(), SeqCst);
            // a code above zero is a fault that the kernel found in what the thread itself did
            OWN.store(is_own(info) || (!info.is_null() && (*info).code > 0), SeqCst);
            HIT.store(signal, SeqCst);
            write(BELL.load(SeqCst), [1u8].as_ptr().cast(), 1);
        }
        loop {
            pause();
        }
    }
}

/// Starts the guard's thread once and sets the handlers. Call before any code written in Rattle runs.
#[allow(unsafe_code)]
pub fn install() -> Result<(), String> {
    static STARTED: OnceLock<Result<(), String>> = OnceLock::new();
    STARTED
        .get_or_init(|| {
            let mut ends = [0i32; 2];
            // SAFETY: `ends` has room for two descriptors; `leave` is a function of the program.
            if unsafe { pipe2(ends.as_mut_ptr(), O_CLOEXEC) } != 0 || unsafe { on_exit(leave, std::ptr::null_mut()) } != 0 {
                return Err(format!("panic guard: {}", std::io::Error::last_os_error()));
            }
            let bell = ends[0];
            std::thread::Builder::new().name("panic-guard".into()).spawn(move || watch(bell)).map_err(|e| format!("panic guard: {e}"))?;
            BELL.store(ends[1], SeqCst);
            Ok(())
        })
        .clone()?;
    set_handlers();
    Ok(())
}

/// Puts the handlers back once [`install`] was called.
pub(crate) fn reassert() {
    if BELL.load(SeqCst) >= 0 {
        set_handlers();
    }
}

#[allow(unsafe_code)]
fn set_handlers() {
    // every signal stays blocked in a parked thread, so a stop request goes to a thread that can act on it
    set(SIGNALS, park, Action { handler: 0, mask: [!0; 16], flags: SA_ONSTACK | SA_SIGINFO, restorer: 0 });
}

type Handler = extern "C" fn(i32, *const Info, *mut c_void);

/// As `signal` sets a handler, but this one learns who sent the signal.
pub(crate) fn set_stop_handlers(signals: [i32; 2], handler: Handler) {
    set(signals, handler, Action { handler: 0, mask: [0; 16], flags: SA_RESTART | SA_SIGINFO, restorer: 0 });
}

#[allow(unsafe_code)]
fn set<const N: usize>(signals: [i32; N], handler: Handler, how: Action) {
    let new = Action { handler: handler as usize, ..how };
    for signal in signals {
        // SAFETY: `new` outlives the call, and a `Handler` takes what SA_SIGINFO, which is in its flags, gives it.
        let set = unsafe { sigaction(signal, &new, std::ptr::null_mut()) };
        debug_assert_eq!(set, 0);
    }
}

/// The signal of the panic that ends this process, if one does.
pub fn hit() -> Option<i32> {
    Some(HIT.load(SeqCst)).filter(|&s| s != 0)
}

/// The panic that ends this process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hit {
    pub signal: i32,
    /// The kernel's number of the thread.
    pub thread: i32,
    /// What the thread did raised it, not a signal that somebody sent.
    pub own: bool,
}

pub fn first_hit() -> Option<Hit> {
    hit().map(|signal| Hit { signal, thread: THREAD.load(SeqCst), own: OWN.load(SeqCst) })
}

/// Whether the guard has asked this process to stop.
pub fn asked_to_stop() -> bool {
    ASKED.load(SeqCst)
}

/// Call in a process that somebody started for one card and waits for. Its standard input is the connection to them.
pub fn this_is_a_worker() {
    WORKER.store(true, SeqCst);
}

/// The process must not be started again by itself, however well its way out goes.
pub fn stay_down() {
    STAYS_DOWN.store(true, SeqCst);
    went_wrong();
}

/// Notes a process under `pid` with a descriptor of its own. The note names this start alone while it stands: no
/// other one can have its descriptor.
fn note(pid: u32, fd: std::os::fd::OwnedFd, kind: u64) -> Option<u64> {
    use std::os::fd::IntoRawFd;
    let word = kind | (fd.into_raw_fd() as u64) << 32 | u64::from(pid);
    if word == 0 || !STARTED.iter().any(|s| s.compare_exchange(0, word, SeqCst, SeqCst).is_ok()) {
        // (it is only not let go then: the process stays for it and says so)
        forget(word);
        return None;
    }
    Some(word)
}

/// The note of a worker, for whoever started it. Dropping it releases the guard's copy of the
/// connection descriptor if `let_go` has not already done so.
// TODO(rusty-bends-overhaul): a dropped worker Note releases its own STARTED slot and descriptor at most once.
#[derive(Debug)]
pub struct Note(u64);

impl Drop for Note {
    fn drop(&mut self) {
        let word = std::mem::replace(&mut self.0, 0);
        if word != 0 && STARTED.iter().any(|s| s.compare_exchange(word, 0, SeqCst, SeqCst).is_ok()) {
            forget(word);
        }
    }
}

fn descriptor(word: u64) -> i32 {
    (word >> 32 & 0x7fff_ffff) as i32
}

#[allow(unsafe_code)]
fn forget(word: u64) {
    // SAFETY: whoever takes a word out of its place owns the descriptor in it.
    unsafe { close(descriptor(word)) };
}

/// This process started the worker `pid`, which closes its card and ends when `connection` does.
pub fn started_a_worker(pid: u32, connection: std::os::fd::BorrowedFd<'_>) -> Option<Note> {
    note(pid, connection.try_clone_to_owned().ok()?, 0).map(Note)
}

/// This process looks after the end of the worker itself, or has seen it. Its number may be another one's by now.
// TODO(rusty-bends-overhaul): the end of one worker never takes the note of another one, whatever its number.
pub fn worker_ended(note: Note) {
    drop(note);
}

/// This process started `pid`, not waited for yet, which never has a card and can be ended at any time.
#[allow(unsafe_code)]
pub fn started_a_helper(pid: u32) {
    use std::os::fd::FromRawFd;
    // SAFETY: two integers. The result is a new descriptor (closed on exec), or no descriptor.
    unsafe {
        let fd = syscall(PIDFD_OPEN, pid as i32, 0i32);
        if fd >= 0 {
            note(pid, std::os::fd::OwnedFd::from_raw_fd(fd as i32), HELPER);
        }
    }
}

/// This process has seen the end of the helper `pid`.
pub fn ended(pid: u32) {
    for s in &STARTED {
        let word = s.load(SeqCst);
        if word & HELPER != 0 && word as u32 == pid && s.compare_exchange(word, 0, SeqCst, SeqCst).is_ok() {
            forget(word);
        }
    }
}

/// The connection to the server in a worker: its standard input.
const CONNECTION: i32 = 0;

#[allow(unsafe_code)]
fn shutdown_of(socket: i32, how: i32) {
    // SAFETY: two integers. A descriptor that is no socket stays as it is.
    unsafe { shutdown(socket, how) };
}

/// Lets go of every process that this one started and still has: ends the connection to a worker, which then drains and
/// closes its card as if this process had ended, and ends a helper.
// TODO(rusty-bends-overhaul): no worker is ever sent a signal from here, and each word is used by one thread alone.
#[allow(unsafe_code)]
fn let_go() {
    const BOTH: i32 = 2;
    for s in &STARTED {
        let word = s.swap(0, SeqCst);
        if word == 0 {
            continue;
        }
        // SAFETY: a descriptor that only this thread has now. The second names a process that was started as a helper,
        // and no other one even if its number is used again.
        unsafe {
            if word & HELPER == 0 {
                shutdown_of(descriptor(word), BOTH);
            } else {
                syscall(PIDFD_SEND_SIGNAL, descriptor(word), SIGTERM, std::ptr::null::<c_void>(), 0i32);
            }
        }
        forget(word);
    }
}

/// The guard has begun to collect children. A number may then belong to another process, although nobody but the guard
/// has waited for the child that had it.
static COLLECTS: AtomicBool = AtomicBool::new(false);

/// Sends SIGTERM to the child `pid` if `unreaped`: its owner, who alone waits for it otherwise, has not collected it.
/// False: it has ended, no descriptor is free, or the guard collects children. Then the guard has already let go of
/// them all.
// TODO(rusty-bends-overhaul): the descriptor names the child, because nobody had collected it after the descriptor was
// opened. The signal goes through the descriptor, so a collection that comes later cannot redirect it.
#[cfg_attr(feature = "openrattle-native", allow(dead_code))]
#[allow(unsafe_code)]
pub(crate) fn terminate(pid: u32, unreaped: impl FnOnce() -> bool) -> bool {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    // SAFETY: two integers. The result is a new descriptor (closed on exec), or no descriptor.
    let handle = unsafe {
        let fd = syscall(PIDFD_OPEN, pid as i32, 0i32);
        if fd < 0 {
            return false;
        }
        OwnedFd::from_raw_fd(fd as i32)
    };
    // SAFETY: a descriptor of this function, a signal number, no `siginfo_t` and no flags.
    unreaped() && !COLLECTS.load(SeqCst) && unsafe { syscall(PIDFD_SEND_SIGNAL, handle.as_raw_fd(), SIGTERM, std::ptr::null::<c_void>(), 0i32) == 0 }
}

/// Collects the children that have ended: the thread that would do so may be the parked one.
#[allow(unsafe_code)]
fn collect() {
    // (ahead of the first one, see `terminate`)
    COLLECTS.store(true, SeqCst);
    // WNOHANG | WEXITED | __WALL
    const TAKE: i32 = 1 | 4 | 0x4000_0000;
    let mut info = [0u64; 16];
    // SAFETY: `info` has the 128 bytes of a `siginfo_t`. Its fifth integer, at byte 16, is the child, 0 for none.
    while unsafe { waitid(0, 0, &mut info, TAKE) } == 0 && info[2] as u32 != 0 {
        info = [0; 16];
    }
}

/// Settles that the way out is not in order. False: it was already settled that it went well, and the process ends.
// TODO(rusty-bends-overhaul): OUTCOME changes once at most, so the process never says both and its code fits what it said.
fn went_wrong() -> bool {
    OUTCOME.compare_exchange(UNSETTLED, NOT_IN_ORDER, SeqCst, SeqCst).map_or_else(|now| now == NOT_IN_ORDER, |_| true)
}

/// For a check of the guard itself: from now on [`EXIT_CODE`] also says that nobody but the guard asked for a stop, up
/// to the moment where the way out is settled. A server may well be stopped from outside at the same time.
pub fn only_the_guard_may_stop() {
    ALONE.store(true, SeqCst);
}

/// Another limit than [`LIMIT`], before anything can panic.
pub fn set_limit(limit: Duration) {
    LIMIT_MS.store(limit.as_millis() as u64, SeqCst);
}

pub fn limit() -> Duration {
    Duration::from_millis(LIMIT_MS.load(SeqCst))
}

/// A card that this process opens, until its close is confirmed.
#[must_use = "say how the close went"]
pub struct Opened(());

/// Call before a card is opened. Behind a panic none is opened any more.
pub fn opening() -> Result<Opened, &'static str> {
    OPEN.fetch_add(1, SeqCst);
    let opened = Opened(());
    if hit().is_some() {
        opened.closed(true);
        return Err("a panic ends this process: it opens no card");
    }
    Ok(opened)
}

impl Opened {
    /// The owner has drained and closed the card, or never got it. `well`: without any error.
    // TODO(rusty-bends-overhaul): only this call takes a card off the count. One that is dropped stays on it.
    pub fn closed(self, well: bool) {
        if !well {
            went_wrong();
        }
        OPEN.fetch_sub(1, SeqCst);
        std::mem::forget(self);
    }
}

/// A card was not closed as it should be, here or in a worker.
pub fn close_failed() {
    went_wrong();
}

/// Why this process, or a child of it, may still have a card. Takes no lock and no memory.
// TODO(rusty-bends-overhaul): whatever cannot be found out counts as a card that is open.
pub fn may_have_a_card() -> Option<&'static str> {
    if OPEN.load(SeqCst) > 0 {
        Some("the close of a card that this process opened is not confirmed")
    } else if device_is_open() {
        Some("this process still has the device of a card open")
    } else if device_is_mapped() {
        Some("this process still has memory of a card mapped")
    } else if child_is_left() {
        Some("a child process is still there and may have a card")
    } else {
        None
    }
}

/// `.../accel/accel<N>`, the device of a card. Its control device can hold no work.
fn names_a_card(path: &[u8]) -> bool {
    const NAME: &[u8] = b"/accel/accel";
    path.windows(NAME.len() + 1).any(|w| w.starts_with(NAME) && w[NAME.len()].is_ascii_digit())
}

const O_RDONLY: i32 = 0;
const O_CLOEXEC: i32 = 0o2_000_000;

#[allow(unsafe_code)]
fn device_is_open() -> bool {
    const O_DIRECTORY: i32 = 0o200_000;
    const GETDENTS64: std::ffi::c_long = 217;
    let mut found = false;
    let mut entries = [0u64; 512];
    // SAFETY: the kernel writes at most the size of each buffer. Every entry begins with its length at byte 16 and
    // has its name, which ends in a zero, from byte 19 on.
    unsafe {
        let dir = open(c"/proc/self/fd".as_ptr(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if dir < 0 {
            return true;
        }
        loop {
            let n = syscall(GETDENTS64, dir, entries.as_mut_ptr(), std::mem::size_of_val(&entries));
            if n <= 0 {
                found |= n < 0;
                break;
            }
            let bytes = std::slice::from_raw_parts(entries.as_ptr().cast::<u8>(), n as usize);
            let mut at = 0;
            while at + 19 < bytes.len() {
                let len = u16::from_ne_bytes([bytes[at + 16], bytes[at + 17]]) as usize;
                let Ok(name) = CStr::from_bytes_until_nul(&bytes[at + 19..]) else {
                    found = true;
                    break;
                };
                let mut path = [0u8; 4096];
                let got = readlinkat(dir, name.as_ptr(), path.as_mut_ptr(), path.len());
                // (`.` and `..` are no links, and a file may have been closed meanwhile)
                found |= got > 0 && names_a_card(&path[..got as usize]);
                at += len.max(1);
            }
        }
        close(dir);
    }
    found
}

/// The driver keeps a card for a mapping too, when its file is closed.
#[allow(unsafe_code)]
fn device_is_mapped() -> bool {
    let mut b = [0u8; 8192];
    // what may be the beginning of a name at the end of a piece
    const KEEP: usize = 16;
    let mut kept = 0;
    // SAFETY: reads into the rest of the buffer.
    unsafe {
        let maps = open(c"/proc/self/maps".as_ptr(), O_RDONLY | O_CLOEXEC);
        if maps < 0 {
            return true;
        }
        let found = loop {
            let n = read(maps, b.as_mut_ptr().add(kept).cast(), b.len() - kept);
            if n <= 0 {
                break n < 0;
            }
            let end = kept + n as usize;
            if names_a_card(&b[..end]) {
                break true;
            }
            let from = end.saturating_sub(KEEP);
            b.copy_within(from..end, 0);
            kept = end - from;
        };
        close(maps);
        found
    }
}

/// Also one that has ended and whose parent has not asked how: nobody knows yet whether it closed its card.
#[allow(unsafe_code)]
fn child_is_left() -> bool {
    const P_ALL: i32 = 0;
    // WNOHANG | WEXITED | WNOWAIT | __WALL: looks, and leaves the child to its parent
    const LOOK: i32 = 1 | 4 | 0x0100_0000 | 0x4000_0000;
    const ECHILD: i32 = 10;
    let mut info = [0u64; 16];
    // SAFETY: `info` has the 128 bytes of a `siginfo_t`; the address of `errno` is valid in every thread.
    unsafe { !(waitid(P_ALL, 0, &mut info, LOOK) == -1 && *__errno_location() == ECHILD) }
}

/// Returns once this process cannot have a card any more. Having to wait here is not the way out in order. It has no
/// limit on purpose: whether a process that keeps a card may be killed is for a person to say.
// TODO(rusty-bends-overhaul): the process waits here for no child that waits for this process.
pub fn hold_the_process() {
    let mut turns = 0u32;
    while let Some(why) = may_have_a_card() {
        went_wrong();
        let_go();
        collect();
        // now and then a line, since it may take for ever
        if turns.is_multiple_of(600) {
            Line::default().text("gaudium: NOT IN ORDER: ").text(why).text(". The process stays until that has ended. Do not kill it: with work under way that can reset the card\n").say();
        }
        turns = turns.wrapping_add(1);
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// The code for a process that is about to end at once with `code`, past its exit handlers. Behind a panic it
/// returns only once no card can be open, and the way out has failed then.
pub fn before_the_end(code: i32) -> i32 {
    if hit().is_none() {
        return code;
    }
    went_wrong();
    hold_the_process();
    EXIT_NOT_IN_ORDER
}

/// Whatever way the process ends behind a panic, its code says how that went.
// TODO(rusty-bends-overhaul): EXIT_CODE needs a program without an error, a confirmed close of every card that was
// opened, no close that failed, and no wait here.
#[allow(unsafe_code)]
extern "C" fn leave(code: i32, _: *mut c_void) {
    if hit().is_none() {
        return;
    }
    if code != 0 {
        went_wrong();
    }
    hold_the_process();
    // the last thing before it is settled: a stop can come as late as during the close of the card
    // TODO(rusty-bends-overhaul): with `only_the_guard_may_stop`, no stop from outside that came before this ends with EXIT_CODE.
    if ALONE.load(SeqCst) && crate::signals::stops_from_outside() > 0 {
        went_wrong();
    }
    let well = OUTCOME.compare_exchange(UNSETTLED, WELL, SeqCst, SeqCst).is_ok();
    Line::default().text(match (well, STAYS_DOWN.load(SeqCst)) {
        (true, _) => "gaudium: the way out behind the panic went well: no card is open\n",
        (_, true) => "gaudium: NOT TO BE STARTED AGAIN by itself behind the panic; no card is open\n",
        _ => "gaudium: NOT IN ORDER: the way out behind the panic failed; no card is open now\n",
    }).say();
    // SAFETY: ends the process. The standard library flushed its output before the exit handlers.
    unsafe { _exit(if well { EXIT_CODE } else { EXIT_NOT_IN_ORDER }) }
}

/// Why waiting for the program's own way out is for nothing. Only in a process that has taken no card, and takes none any
/// more: `both::close_for_a_card` refuses behind a panic.
// TODO(rusty-bends-overhaul): Some only where no thread of this process has a card or is about to open one.
#[allow(unsafe_code)]
fn no_way_out() -> Option<&'static str> {
    if crate::both::closed() || OPEN.load(SeqCst) > 0 {
        return None;
    }
    if WORKER.load(SeqCst) {
        return Some("a worker that has taken no card ends at once");
    }
    // SAFETY: no arguments.
    (THREAD.load(SeqCst) == unsafe { getpid() }).then_some("the parked thread is the program's first, which nobody else can end in order")
}

/// The guard's thread. Behind the panic it takes no lock and no memory, since the parked thread may hold either.
// TODO(rusty-bends-overhaul): it ends the process only when no card can be open, and never with EXIT_CODE.
#[allow(unsafe_code)]
fn watch(bell: i32) {
    let mut byte = [0u8; 1];
    // SAFETY: one byte into a buffer of one.
    while unsafe { read(bell, byte.as_mut_ptr().cast(), 1) } != 1 {}
    ASKED.store(true, SeqCst);
    crate::signals::ask_for_stop();
    if WORKER.load(SeqCst) {
        // the owner of the card may wait for the next request, which no signal ends. As if the server had gone it
        // drains and closes now; what it still has to say reaches the server.
        // TODO(rusty-bends-overhaul): behind a panic a worker reads no request any more.
        const READING: i32 = 0;
        shutdown_of(CONNECTION, READING);
    }
    let mut line = Line::default();
    line.text("\ngaudium: a panic (").text(match HIT.load(SeqCst) {
        SIGILL => "SIGILL: panic, index, overflow or division",
        SIGTRAP => "SIGTRAP: the stack is full",
        _ => "SIGABRT: abort",
    });
    line.text(") on thread ").number(THREAD.load(SeqCst) as usize).text(". That thread stays parked; the process stops in order.\n").say();
    let why = no_way_out();
    if why.is_none() {
        std::thread::sleep(limit());
    }
    if !went_wrong() {
        return;
    }
    Line::default().text("gaudium: NOT IN ORDER: ").text(why.unwrap_or("the way out behind the panic did not end in time")).text("\n").say();
    hold_the_process();
    // SAFETY: ends the process without the exit handlers, which may wait for the parked thread. No card is open.
    unsafe { _exit(EXIT_NOT_IN_ORDER) }
}

/// A line put together without memory from the heap.
struct Line([u8; 320], usize);

impl Default for Line {
    fn default() -> Self {
        Self([0; 320], 0)
    }
}

impl Line {
    fn text(&mut self, t: &str) -> &mut Self {
        for &b in t.as_bytes().iter().take(self.0.len() - self.1) {
            self.0[self.1] = b;
            self.1 += 1;
        }
        self
    }

    fn number(&mut self, mut v: usize) -> &mut Self {
        let (mut out, mut at) = ([0u8; 20], 20);
        loop {
            at -= 1;
            out[at] = b'0' + (v % 10) as u8;
            v /= 10;
            if v == 0 {
                break;
            }
        }
        self.text(std::str::from_utf8(&out[at..]).unwrap_or("?"))
    }

    /// To standard error, unless its reader hangs.
    #[allow(unsafe_code)]
    fn say(&self) {
        const POLLOUT: i16 = 4;
        let mut p = PollFd { fd: 2, events: POLLOUT, revents: 0 };
        // SAFETY: one valid `pollfd`, and the written part of the buffer. A pipe that is ready takes this much.
        unsafe {
            if poll(&mut p, 1, 1000) == 1 && p.revents & POLLOUT != 0 {
                write(2, self.0.as_ptr().cast(), self.1);
            }
        }
    }
}

/// As SIGTERM from outside, to the whole process.
#[allow(unsafe_code)]
pub(crate) fn terminate_self() {
    // SAFETY: two integers; the caller has a handler for SIGTERM.
    unsafe { kill(getpid(), SIGTERM) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_device_of_a_card_is_one() {
        for card in ["/dev/accel/accel0", "/dev/accel/accel17", "7f00-7f01 rw-s 0 00:06 9 /dev/accel/accel3\nnext"] {
            assert!(names_a_card(card.as_bytes()), "{card}");
        }
        for other in ["", "/dev/accel/accel", "/dev/accel/accel_controlD0", "/dev/null", "/sys/class/accel/x"] {
            assert!(!names_a_card(other.as_bytes()), "{other}");
        }
    }

    fn sleeper() -> std::process::Child {
        std::process::Command::new("sleep").arg("60").spawn().unwrap()
    }

    /// The child ends and is collected just behind the owner's look. Its number is free from then on.
    #[test]
    fn a_signal_never_goes_to_the_number_of_a_collected_child() {
        let mut child = sleeper();
        assert!(!terminate(child.id(), || {
            child.kill().unwrap();
            child.wait().is_ok()
        }));
        let mut child = sleeper();
        assert!(!terminate(child.id(), || false));
        assert!(matches!(child.try_wait(), Ok(None)), "the owner had collected it, yet it was signalled");
        assert!(terminate(child.id(), || matches!(child.try_wait(), Ok(None))));
        assert_eq!(std::os::unix::process::ExitStatusExt::signal(&child.wait().unwrap()), Some(SIGTERM));
    }

    /// In a process of its own, since the guard collects every child there is.
    #[test]
    fn behind_the_guards_first_collection_no_owner_signals_by_number() {
        const PEER: &str = "PANIC_GUARD_COLLECTS";
        if std::env::var_os(PEER).is_none() {
            let name = "panic_guard::tests::behind_the_guards_first_collection_no_owner_signals_by_number";
            let peer = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", name]).env(PEER, "1").output().unwrap();
            assert!(peer.status.success() && String::from_utf8_lossy(&peer.stdout).contains("1 passed"), "{peer:?}");
            return;
        }
        let (mut ends, mut stays) = (sleeper(), sleeper());
        ends.kill().unwrap();
        let left = crate::presence::Presence::of(&ends);
        while left.there() {
            std::thread::yield_now();
        }
        collect();
        assert_eq!(ends.try_wait().unwrap_err().raw_os_error(), Some(10), "the guard did not collect it");
        for child in [&mut ends, &mut stays] {
            assert!(!crate::signals::terminate_child(child));
        }
        assert!(matches!(stays.try_wait(), Ok(None)));
        stays.kill().unwrap();
        stays.wait().unwrap();
    }

    #[test]
    fn a_line_holds_what_fits_and_no_more() {
        let mut l = Line::default();
        l.text("thread ").number(0).text(" ").number(1207);
        assert_eq!(&l.0[..l.1], b"thread 0 1207");
        l.text(&"x".repeat(999)).number(usize::MAX);
        assert_eq!(l.1, 320);
        let mut l = Line::default();
        l.number(usize::MAX);
        assert_eq!(&l.0[..l.1], usize::MAX.to_string().as_bytes());
    }

    #[test]
    fn worker_note_release_and_drop_close_duplicate_descriptor() {
        use std::io::{ErrorKind, Read};
        use std::os::fd::AsFd;
        use std::os::unix::net::{UnixListener, UnixStream};

        let (line, mut peer) = UnixStream::pair().unwrap();
        peer.set_nonblocking(true).unwrap();
        let note = started_a_worker(10_001, line.as_fd()).expect("note registered");
        drop(line);
        // While the note stands, the guard still holds its duplicate of the stream.
        assert_eq!(peer.read(&mut [0u8; 1]).unwrap_err().kind(), ErrorKind::WouldBlock);
        worker_ended(note);
        assert_eq!(peer.read(&mut [0u8; 1]).unwrap(), 0);

        let dir = std::env::temp_dir().join(format!("gaudium-pg-note-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("w.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let note = started_a_worker(10_002, listener.as_fd()).expect("listener note registered");
        let mut client = UnixStream::connect(&path).unwrap();
        client.set_nonblocking(true).unwrap();
        drop(listener);
        // While the note stands, the duplicate keeps the listening socket open.
        assert_eq!(client.read(&mut [0u8; 1]).unwrap_err().kind(), ErrorKind::WouldBlock);
        // Dropping `Note` directly also releases the slot and closes the duplicate listener fd.
        drop(note);
        match client.read(&mut [0u8; 1]) {
            Ok(0) => {}
            Err(e) if e.kind() == ErrorKind::ConnectionReset => {}
            other => panic!("expected listener teardown on client, got {other:?}"),
        }
        assert!(UnixStream::connect(&path).is_err(), "listener stayed reachable after Note drop");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn worker_note_pid_reuse_does_not_clear_another_workers_note() {
        use std::io::{ErrorKind, Read};
        use std::os::fd::AsFd;
        use std::os::unix::net::UnixStream;

        let (line1, mut peer1) = UnixStream::pair().unwrap();
        let (line2, mut peer2) = UnixStream::pair().unwrap();
        peer1.set_nonblocking(true).unwrap();
        peer2.set_nonblocking(true).unwrap();
        // Same PID simulates PID reuse across two worker starts.
        let note1 = started_a_worker(4242, line1.as_fd()).expect("first note");
        let note2 = started_a_worker(4242, line2.as_fd()).expect("second note");
        drop((line1, line2));

        worker_ended(note1);
        assert_eq!(peer1.read(&mut [0u8; 1]).unwrap(), 0);
        assert_eq!(peer2.read(&mut [0u8; 1]).unwrap_err().kind(), ErrorKind::WouldBlock);

        worker_ended(note2);
        assert_eq!(peer2.read(&mut [0u8; 1]).unwrap(), 0);
    }

    /// Runs in a subprocess so filling `STARTED` and calling `let_go` stay isolated from other tests.
    #[test]
    fn worker_note_table_full_and_let_go_do_not_leak_descriptors() {
        use std::io::{ErrorKind, Read};
        use std::os::fd::AsFd;
        use std::os::unix::net::UnixStream;

        const PEER: &str = "PANIC_GUARD_NOTES";
        if std::env::var_os(PEER).is_none() {
            let name = "panic_guard::tests::worker_note_table_full_and_let_go_do_not_leak_descriptors";
            let peer = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", name])
                .env(PEER, "1")
                .output()
                .unwrap();
            assert!(
                peer.status.success() && String::from_utf8_lossy(&peer.stdout).contains("1 passed"),
                "{peer:?}"
            );
            return;
        }

        let (shared, _far) = UnixStream::pair().unwrap();
        let mut notes = Vec::with_capacity(STARTED.len());
        for i in 0..STARTED.len() {
            notes.push(started_a_worker(20_000 + i as u32, shared.as_fd()).expect("slot available"));
        }

        // 65th note fails at construction and must not leak its duplicate descriptor.
        let (extra, mut extra_peer) = UnixStream::pair().unwrap();
        extra_peer.set_nonblocking(true).unwrap();
        assert!(started_a_worker(99_999, extra.as_fd()).is_none());
        drop(extra);
        assert_eq!(extra_peer.read(&mut [0u8; 1]).unwrap(), 0);

        // Releasing one note frees its slot for a subsequent start.
        drop(notes.pop().unwrap());
        let reused = started_a_worker(30_000, shared.as_fd()).expect("freed slot reusable");
        drop(reused);
        drop(notes);
        assert!(STARTED.iter().all(|s| s.load(SeqCst) == 0), "leaked STARTED slot after dropping all notes");

        // Owned worker still gets shut down by `let_go` while its owner holds the socket, and
        // dropping the `Note` afterward is a safe no-op.
        let (owned, mut owned_peer) = UnixStream::pair().unwrap();
        owned_peer.set_nonblocking(true).unwrap();
        let owned_note = started_a_worker(40_000, owned.as_fd()).expect("owned note");
        assert_eq!(owned_peer.read(&mut [0u8; 1]).unwrap_err().kind(), ErrorKind::WouldBlock);
        let_go();
        assert_eq!(owned_peer.read(&mut [0u8; 1]).unwrap(), 0);
        drop(owned_note);
        drop(owned);
        assert!(STARTED.iter().all(|s| s.load(SeqCst) == 0));
    }
}
