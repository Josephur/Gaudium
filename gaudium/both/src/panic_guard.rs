//! What ends the process in order when a fault signal reaches it, in every build for Linux on x86-64.
//!
//! A panic of code compiled with OpenRattle (`rattle` or `openrattle-native`) does not unwind: it raises a signal on
//! its thread, SIGILL for a panic, a bad index, an overflow or a division by zero, SIGTRAP for a full stack or OOM,
//! SIGABRT for a panic or abort of C/Rust code below it. In a build of Rust alone the same signals come from
//! `abort()`, from an instruction that this processor does not have, or from outside. In every build code below Rust
//! can divide by zero (SIGFPE), a mapped file can become shorter than what is read of it (SIGBUS), and any unsafe code can
//! touch memory that is not there or fill its stack (SIGSEGV). All of them are called a panic here. By default the process then dies at once, with work on the card still running. Here the handler parks that
//! thread for good, so what it has lent out stays valid, and an ordinary thread asks the process to stop as SIGTERM
//! does: the owner of the card finishes its step, drains and closes.
//!
//! The process then ends with [`EXIT_CODE`] if all of that went well, and with [`EXIT_NOT_IN_ORDER`] if anything
//! did not: the way out failed or took longer than [`LIMIT`], or a card's close failed or was not confirmed. It never
//! ends while it may still have a card ([`may_have_a_card`]), however long that takes: it stays, and says why.
//! A genuine second panic inside the guard watcher or exit handler ends the process immediately with
//! [`EXIT_NOT_IN_ORDER`] only when no card or child can be open; otherwise it parks and holds the process so
//! live card work is never killed.
//!
//! Behind SIGSEGV, SIGBUS and SIGFPE the memory of the process may be damaged. There is one way out and no second one:
//! when another thread faults before the end, that thread parks too, and the way out is not in order.
//!
//! The parked thread may have a lock that the way out needs. Then nobody asks a worker to close its card any more, and
//! the worker would wait for this process as this process waits for it. So before the guard waits it lets go of what
//! this process started ([`let_go`]): a worker whose server is gone drains its card, closes it and ends.
//!
//! [`EXIT_CODE`] may be started again by a service manager, [`EXIT_NOT_IN_ORDER`] must not: a person looks first.
//!
//! The runtime's loader sets its own handlers for these signals; [`crate::signals::reassert`] puts these back.
use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering::SeqCst};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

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
const SIGBUS: i32 = 7;
const SIGFPE: i32 = 8;
const SIGSEGV: i32 = 11;
const SIGTERM: i32 = 15;
const SIGNALS: [i32; 6] = [SIGILL, SIGTRAP, SIGABRT, SIGBUS, SIGFPE, SIGSEGV];
/// Those that no panic of Rattle code raises, as bits: behind them nothing in memory is certain.
const FAULTS: i32 = 1 << SIGBUS | 1 << SIGFPE | 1 << SIGSEGV;
const SA_SIGINFO: i32 = 4;
const SA_RESTART: i32 = 0x1000_0000;
/// A full stack has no room for the handler. The other stack is of [`own_stack`] or of the standard library.
const SA_ONSTACK: i32 = 0x0800_0000;

/// Shared state between the signal handler (`park` / `gaudium_panic_park`) and the guard thread.
/// `hit` is written last on the first panic. Layout is verified against `gaudium_panic_abi()` in
/// `panic_park_x86_64.S` before any handler is armed.
const PARKED_TIDS_CAP: usize = 64;
const ACTIVE_PAGE_CAP: usize = 64;
const STATE_RUNNING: i32 = 0;
const STATE_DONE: i32 = 1;
const STATE_PARKED: i32 = 2;
/// Slot reserved by `ParkTracker::spawn`, before the child thread stores its kernel tid and
/// transitions `STATE_STARTING -> STATE_RUNNING`. Behind a panic, one that stays here for
/// [`STARTUP_GRACE`] is given up: `look` atomically cancels `STATE_STARTING -> STATE_PARKED` and
/// drops the unstarted task synchronously.
const STATE_STARTING: i32 = 3;

const SYS_RT_SIGPROCMASK: std::ffi::c_long = 14;
const SYS_FUTEX: std::ffi::c_long = 202;
const FUTEX_WAIT_PRIVATE: i32 = 128;
const FUTEX_WAKE_PRIVATE: i32 = 129;

#[repr(C)]
struct ActiveEntry {
    tid: AtomicI32,
    state: AtomicI32,
    wake: AtomicPtr<AtomicU32>,
    refs: AtomicU32,
    _pad: u32,
}

#[repr(C)]
struct ActivePage {
    next: AtomicPtr<ActivePage>,
    entries: [ActiveEntry; ACTIVE_PAGE_CAP],
}

impl ActivePage {
    fn new() -> Self {
        Self {
            next: AtomicPtr::new(std::ptr::null_mut()),
            entries: [const {
                ActiveEntry {
                    tid: AtomicI32::new(0),
                    state: AtomicI32::new(STATE_DONE),
                    wake: AtomicPtr::new(std::ptr::null_mut()),
                    refs: AtomicU32::new(0),
                    _pad: 0,
                }
            }; ACTIVE_PAGE_CAP],
        }
    }
}

#[repr(C)]
struct ParkState {
    taken: AtomicI32,
    thread: AtomicI32,
    own: AtomicI32,
    hit: AtomicI32,
    bell: AtomicI32,
    watcher_tid: AtomicI32,
    leaving_tid: AtomicI32,
    /// Cards opened via [`opening`] whose close is not yet confirmed.
    open_cards: AtomicI32,
    /// Set to `1` ONLY after `hold_the_process()` confirms `may_have_a_card() == None`;
    /// cleared to `0` whenever a card or child is taken or `hold_the_process()` begins.
    safe_to_exit: AtomicI32,
    /// Set to `1` if a genuine second panic occurred inside `watch` or `leave`.
    guard_failed: AtomicI32,
    /// Monotonic counter bumped + futex-woken whenever any thread parks.
    park_seq: AtomicU32,
    parked_len: AtomicI32,
    /// Unbounded lock-free linked list of `ActivePage` slabs for tracked threads.
    active_pages: AtomicPtr<ActivePage>,
    /// Fixed fast array for untracked `is_parked(tid)` callers.
    parked_tids: [AtomicI32; PARKED_TIDS_CAP],
    /// Of the first panic: the address that the kernel gives with a fault, valid as [`fault_address`] says.
    address: AtomicU64,
    /// Of the first panic: the kernel's `si_code`.
    code: AtomicI32,
    /// Signals, as bits, with which a thread parked behind the first panic.
    later: AtomicI32,
}

// TODO(rusty-bends-overhaul): ParkState, ActiveEntry and ActivePage layouts are verified at runtime
// against the `.equ` table exported by `panic_park_x86_64.S` (`verify_asm_abi`) before arming any handler.
const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(align_of::<ActiveEntry>() == 8);
    assert!(size_of::<ActiveEntry>() == 24);
    assert!(offset_of!(ActiveEntry, tid) == 0);
    assert!(offset_of!(ActiveEntry, state) == 4);
    assert!(offset_of!(ActiveEntry, wake) == 8);
    assert!(offset_of!(ActiveEntry, refs) == 16);
    assert!(align_of::<ActivePage>() == 8);
    assert!(offset_of!(ActivePage, next) == 0);
    assert!(offset_of!(ActivePage, entries) == 8);
    assert!(size_of::<ActivePage>() == 8 + ACTIVE_PAGE_CAP * size_of::<ActiveEntry>());
    assert!(align_of::<ParkState>() == 8);
    assert!(offset_of!(ParkState, taken) == 0);
    assert!(offset_of!(ParkState, thread) == 4);
    assert!(offset_of!(ParkState, own) == 8);
    assert!(offset_of!(ParkState, hit) == 12);
    assert!(offset_of!(ParkState, bell) == 16);
    assert!(offset_of!(ParkState, watcher_tid) == 20);
    assert!(offset_of!(ParkState, leaving_tid) == 24);
    assert!(offset_of!(ParkState, open_cards) == 28);
    assert!(offset_of!(ParkState, safe_to_exit) == 32);
    assert!(offset_of!(ParkState, guard_failed) == 36);
    assert!(offset_of!(ParkState, park_seq) == 40);
    assert!(offset_of!(ParkState, parked_len) == 44);
    assert!(offset_of!(ParkState, active_pages) == 48);
    assert!(offset_of!(ParkState, parked_tids) == 56);
    assert!(offset_of!(ParkState, address) == 56 + PARKED_TIDS_CAP * 4);
    assert!(offset_of!(ParkState, code) == 64 + PARKED_TIDS_CAP * 4);
    assert!(offset_of!(ParkState, later) == 68 + PARKED_TIDS_CAP * 4);
    assert!(size_of::<ParkState>() == 72 + PARKED_TIDS_CAP * 4);
    assert!(EXIT_NOT_IN_ORDER == 71);
};

static STATE: ParkState = ParkState {
    taken: AtomicI32::new(0),
    thread: AtomicI32::new(0),
    own: AtomicI32::new(0),
    hit: AtomicI32::new(0),
    bell: AtomicI32::new(-1),
    watcher_tid: AtomicI32::new(0),
    leaving_tid: AtomicI32::new(0),
    open_cards: AtomicI32::new(0),
    safe_to_exit: AtomicI32::new(0),
    guard_failed: AtomicI32::new(0),
    park_seq: AtomicU32::new(0),
    parked_len: AtomicI32::new(0),
    active_pages: AtomicPtr::new(std::ptr::null_mut()),
    parked_tids: [const { AtomicI32::new(0) }; PARKED_TIDS_CAP],
    address: AtomicU64::new(0),
    code: AtomicI32::new(0),
    later: AtomicI32::new(0),
};

/// The guard has asked for the stop.
static ASKED: AtomicBool = AtomicBool::new(false);
/// Processes that reached [`before_a_card`] in native builds (where `both::closed()` is absent).
static CARD_TAKEN: AtomicUsize = AtomicUsize::new(0);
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
/// The connection descriptor to the parent in a worker (defaults to stdin fd 0).
static WORKER_FD: AtomicI32 = AtomicI32::new(CONNECTION);
/// A new start of this program would come too often, or nobody counts it.
static STAYS_DOWN: AtomicBool = AtomicBool::new(false);
/// What [`let_go`] lets go: the process, and a descriptor of its own. For a worker that is this end of the connection,
/// for a helper the process itself. 0: free.
static STARTED: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];
const HELPER: u64 = 1 << 63;
const PIDFD_SEND_SIGNAL: std::ffi::c_long = 424;
const PIDFD_OPEN: std::ffi::c_long = 434;

/// Test-only fault injection for exercising a second panic inside `watch` or `leave`
/// either while a card/child may still be open or after `hold_the_process()` confirms none is open.
#[cfg(any(test, feature = "test-support"))]
static INJECT_HANDLER_PANIC: AtomicU8 = AtomicU8::new(0);
#[cfg(any(test, feature = "test-support"))]
const INJECT_WATCH_OPEN: u8 = 1;
#[cfg(any(test, feature = "test-support"))]
const INJECT_WATCH_SAFE: u8 = 2;
#[cfg(any(test, feature = "test-support"))]
const INJECT_LEAVE_OPEN: u8 = 3;
#[cfg(any(test, feature = "test-support"))]
const INJECT_LEAVE_SAFE: u8 = 4;
#[cfg(any(test, feature = "test-support"))]
const INJECT_WATCH_LATE: u8 = 5;

/// ABI layout table exported by `gaudium_panic_abi()` in `panic_park_x86_64.S`.
#[cfg(feature = "openrattle-native")]
#[repr(C)]
struct AsmAbiLayout {
    field_count: u32,
    off_taken: u32,
    off_thread: u32,
    off_own: u32,
    off_hit: u32,
    off_bell: u32,
    off_watcher_tid: u32,
    off_leaving_tid: u32,
    off_open_cards: u32,
    off_safe_to_exit: u32,
    off_guard_failed: u32,
    off_park_seq: u32,
    off_parked_len: u32,
    off_active_pages: u32,
    off_parked_tids: u32,
    parked_tids_cap: u32,
    size_park_state: u32,
    entry_tid: u32,
    entry_state: u32,
    entry_wake: u32,
    entry_refs: u32,
    size_active_entry: u32,
    active_page_cap: u32,
    page_next: u32,
    page_entries: u32,
    size_active_page: u32,
    state_running: u32,
    state_done: u32,
    state_parked: u32,
    off_sig_term: u32,
    off_sig_stops: u32,
    off_sig_outside: u32,
    size_signal_state: u32,
    exit_not_in_order: u32,
    off_address: u32,
    off_code: u32,
    off_later: u32,
}

/// glibc's `struct sigaction` on x86-64.
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct Action {
    pub(crate) handler: usize,
    pub(crate) mask: [u64; 16],
    pub(crate) flags: i32,
    pub(crate) restorer: usize,
}

#[repr(C)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

#[cfg(feature = "openrattle-native")]
unsafe extern "C" {
    fn gaudium_panic_abi() -> *const AsmAbiLayout;
    fn gaudium_panic_arm(state: *mut ParkState) -> usize;
}

/// Verifies that every struct offset, size, capacity, state code and exit code compiled into
/// `panic_park_x86_64.S` matches Rust's exact definitions. Fails closed on any mismatch.
// TODO(rusty-bends-overhaul): no assembly signal handler is armed unless every shared layout
// constant exported by `gaudium_panic_abi()` equals the corresponding Rust offset, size or limit.
#[cfg(feature = "openrattle-native")]
#[allow(unsafe_code)]
pub fn verify_asm_abi() -> Result<(), String> {
    use std::mem::{offset_of, size_of};
    // SAFETY: `gaudium_panic_abi` returns a `'static` read-only table in `.rodata`.
    let asm = unsafe { &*gaudium_panic_abi() };
    let (sig_term, sig_stops, sig_outside, sig_size) = crate::signals::signal_state_abi();
    let checks: [(&str, u32, usize); 37] = [
        ("field_count", asm.field_count, 36),
        ("off_taken", asm.off_taken, offset_of!(ParkState, taken)),
        ("off_thread", asm.off_thread, offset_of!(ParkState, thread)),
        ("off_own", asm.off_own, offset_of!(ParkState, own)),
        ("off_hit", asm.off_hit, offset_of!(ParkState, hit)),
        ("off_bell", asm.off_bell, offset_of!(ParkState, bell)),
        ("off_watcher_tid", asm.off_watcher_tid, offset_of!(ParkState, watcher_tid)),
        ("off_leaving_tid", asm.off_leaving_tid, offset_of!(ParkState, leaving_tid)),
        ("off_open_cards", asm.off_open_cards, offset_of!(ParkState, open_cards)),
        ("off_safe_to_exit", asm.off_safe_to_exit, offset_of!(ParkState, safe_to_exit)),
        ("off_guard_failed", asm.off_guard_failed, offset_of!(ParkState, guard_failed)),
        ("off_park_seq", asm.off_park_seq, offset_of!(ParkState, park_seq)),
        ("off_parked_len", asm.off_parked_len, offset_of!(ParkState, parked_len)),
        ("off_active_pages", asm.off_active_pages, offset_of!(ParkState, active_pages)),
        ("off_parked_tids", asm.off_parked_tids, offset_of!(ParkState, parked_tids)),
        ("parked_tids_cap", asm.parked_tids_cap, PARKED_TIDS_CAP),
        ("size_park_state", asm.size_park_state, size_of::<ParkState>()),
        ("entry_tid", asm.entry_tid, offset_of!(ActiveEntry, tid)),
        ("entry_state", asm.entry_state, offset_of!(ActiveEntry, state)),
        ("entry_wake", asm.entry_wake, offset_of!(ActiveEntry, wake)),
        ("entry_refs", asm.entry_refs, offset_of!(ActiveEntry, refs)),
        ("size_active_entry", asm.size_active_entry, size_of::<ActiveEntry>()),
        ("active_page_cap", asm.active_page_cap, ACTIVE_PAGE_CAP),
        ("page_next", asm.page_next, offset_of!(ActivePage, next)),
        ("page_entries", asm.page_entries, offset_of!(ActivePage, entries)),
        ("size_active_page", asm.size_active_page, size_of::<ActivePage>()),
        ("state_running", asm.state_running, STATE_RUNNING as usize),
        ("state_done", asm.state_done, STATE_DONE as usize),
        ("state_parked", asm.state_parked, STATE_PARKED as usize),
        ("off_sig_term", asm.off_sig_term, sig_term),
        ("off_sig_stops", asm.off_sig_stops, sig_stops),
        ("off_sig_outside", asm.off_sig_outside, sig_outside),
        ("size_signal_state", asm.size_signal_state, sig_size),
        ("exit_not_in_order", asm.exit_not_in_order, EXIT_NOT_IN_ORDER as usize),
        ("off_address", asm.off_address, offset_of!(ParkState, address)),
        ("off_code", asm.off_code, offset_of!(ParkState, code)),
        ("off_later", asm.off_later, offset_of!(ParkState, later)),
    ];
    for (name, got, want) in checks {
        if got as usize != want {
            return Err(format!("panic_park_x86_64.S ABI mismatch on {name}: asm={got} rust={want}"));
        }
    }
    Ok(())
}

unsafe extern "C" {
    pub(crate) fn sigaction(signal: i32, new: *const Action, old: *mut Action) -> i32;
    #[cfg(not(feature = "openrattle-native"))]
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
#[cfg(not(feature = "openrattle-native"))]
#[repr(C)]
pub(crate) struct Info {
    signal: i32,
    errno: i32,
    code: i32,
    _pad: i32,
    /// The sender's number, when a process sent it. When the kernel found a fault, the whole word is its address.
    pid: i32,
    uid: i32,
}

/// Whether this process sent the signal to itself.
// TODO(rusty-bends-overhaul): a signal from another process or from the terminal never counts as the guard's own.
#[cfg(not(feature = "openrattle-native"))]
#[allow(unsafe_code)]
pub(crate) fn is_own(info: *const Info) -> bool {
    // SAFETY: the kernel gives every handler with SA_SIGINFO a whole `siginfo_t`. `getpid` may be called there.
    !info.is_null() && unsafe { (*info).code <= 0 && (*info).pid == getpid() }
}

// TODO(rusty-bends-overhaul): a genuine synchronous fault or in-process signal (`si_code > 0`,
// NULL info, or `si_pid == getpid()`) parks the faulting thread forever; an asynchronous signal
// from outside this process (`si_code <= 0 && si_pid != getpid()`) records the first hit, rings
// the bell, and returns cleanly without parking (with SA_RESTART so blocked syscalls restart);
// a genuine second panic in the guard exits immediately only when `safe_to_exit == 1`,
// `open_cards == 0`, and `waitid` confirms no child exists, otherwise it parks and holds the process.
#[cfg(not(feature = "openrattle-native"))]
#[allow(unsafe_code)]
extern "C" fn park(signal: i32, info: *const Info, _: *mut c_void) {
    // SAFETY: atomics and async-signal-safe calls only. `info`: as in `is_own`.
    unsafe {
        let tid = gettid();
        let is_outside = !info.is_null() && (*info).code <= 0 && (*info).pid != getpid();
        if is_outside {
            if STATE.taken.swap(1, SeqCst) == 0 {
                STATE.thread.store(tid, SeqCst);
                STATE.own.store(0, SeqCst);
                STATE.hit.store(signal, SeqCst);
                let bell = STATE.bell.load(SeqCst);
                if bell >= 0 {
                    let _ = write(bell, [1u8].as_ptr().cast(), 1);
                }
            }
            return;
        }
        let watcher = STATE.watcher_tid.load(SeqCst);
        let leaving = STATE.leaving_tid.load(SeqCst);
        if (watcher > 0 && tid == watcher) || (leaving > 0 && tid == leaving) {
            STATE.guard_failed.store(1, SeqCst);
            const P_ALL: i32 = 0;
            const WAITID_LOOK: i32 = 1 | 4 | 0x0100_0000 | 0x4000_0000;
            const ECHILD: i32 = 10;
            let mut winfo = [0u64; 16];
            let no_children = waitid(P_ALL, 0, &mut winfo, WAITID_LOOK) == -1 && *__errno_location() == ECHILD;
            if STATE.safe_to_exit.load(SeqCst) == 1 && STATE.open_cards.load(SeqCst) == 0 && no_children {
                const MSG: &[u8] = b"\ngaudium: NOT IN ORDER: a second panic inside the panic guard ends this process\n";
                const POLLOUT: i16 = 4;
                let mut p = PollFd { fd: 2, events: POLLOUT, revents: 0 };
                if poll(&mut p, 1, 200) == 1 && p.revents & POLLOUT != 0 {
                    write(2, MSG.as_ptr().cast(), MSG.len());
                }
                _exit(EXIT_NOT_IN_ORDER);
            }
            crate::signals::term_flag().store(true, std::sync::atomic::Ordering::Relaxed);
            const HOLD: &[u8] = b"\ngaudium: NOT IN ORDER: a second panic inside the panic guard while a card may be open; holding this process\n";
            const POLLOUT: i16 = 4;
            let mut p = PollFd { fd: 2, events: POLLOUT, revents: 0 };
            if poll(&mut p, 1, 200) == 1 && p.revents & POLLOUT != 0 {
                write(2, HOLD.as_ptr().cast(), HOLD.len());
            }
            loop {
                pause();
            }
        }
        if STATE.taken.swap(1, SeqCst) == 0 {
            STATE.thread.store(tid, SeqCst);
            // a code above zero is a fault that the kernel found in what the thread itself did
            let own = is_own(info) || (!info.is_null() && (*info).code > 0);
            STATE.own.store(i32::from(own), SeqCst);
            if !info.is_null() {
                STATE.address.store((&raw const (*info).pid).cast::<u64>().read(), SeqCst);
                STATE.code.store((*info).code, SeqCst);
            }
            STATE.hit.store(signal, SeqCst);
            let bell = STATE.bell.load(SeqCst);
            if bell >= 0 {
                write(bell, [1u8].as_ptr().cast(), 1);
            }
        } else {
            STATE.later.fetch_or(1 << signal, SeqCst);
        }
        let idx = STATE.parked_len.fetch_add(1, SeqCst);
        if (0..PARKED_TIDS_CAP as i32).contains(&idx) {
            STATE.parked_tids[idx as usize].store(tid, SeqCst);
        }
        let mut page = STATE.active_pages.load(SeqCst);
        while !page.is_null() {
            let p = &*page;
            for entry in &p.entries {
                if entry.tid.load(SeqCst) == tid {
                    let _ = entry.state.compare_exchange(STATE_RUNNING, STATE_PARKED, SeqCst, SeqCst);
                    let wake = entry.wake.load(SeqCst);
                    if !wake.is_null() {
                        (*wake).fetch_add(1, SeqCst);
                        syscall(SYS_FUTEX, wake, FUTEX_WAKE_PRIVATE, i32::MAX, std::ptr::null::<c_void>(), std::ptr::null::<c_void>(), 0i32);
                    }
                }
            }
            page = p.next.load(SeqCst);
        }
        STATE.park_seq.fetch_add(1, SeqCst);
        syscall(SYS_FUTEX, &STATE.park_seq as *const AtomicU32, FUTEX_WAKE_PRIVATE, i32::MAX, std::ptr::null::<c_void>(), std::ptr::null::<c_void>(), 0i32);
        loop {
            pause();
        }
    }
}

/// Starts the guard's thread once and sets the handlers. Call before any code compiled with OpenRattle runs.
// TODO(rusty-bends-overhaul): `verify_asm_abi`, `watcher_tid` and `bell` complete before signal handlers are installed.
#[allow(unsafe_code)]
pub fn install() -> Result<(), String> {
    static STARTED: OnceLock<Result<(), String>> = OnceLock::new();
    STARTED
        .get_or_init(|| {
            crate::signals::left_alone();
            if !own_stack() {
                return Err("panic guard: no memory for its stack".into());
            }
            #[cfg(feature = "openrattle-native")]
            {
                verify_asm_abi()?;
                crate::signals::arm_state();
            }
            let mut ends = [0i32; 2];
            // SAFETY: `ends` has room for two descriptors; `leave` is a function of the program.
            if unsafe { pipe2(ends.as_mut_ptr(), O_CLOEXEC) } != 0 || unsafe { on_exit(leave, std::ptr::null_mut()) } != 0 {
                return Err(format!("panic guard: {}", crate::c_error::last()));
            }
            let bell = ends[0];
            crate::threads::spawn_os(std::thread::Builder::new().name("panic-guard".into()), move || watch(bell)).map_err(|e| format!("panic guard: {e}"))?;
            while STATE.watcher_tid.load(SeqCst) == 0 {
                std::thread::yield_now();
            }
            STATE.bell.store(ends[1], SeqCst);
            Ok(())
        })
        .clone()?;
    set_handlers();
    Ok(())
}

/// The kernel's `stack_t`.
#[repr(C)]
struct Stack {
    start: *mut c_void,
    flags: i32,
    size: usize,
}

const STACK_DISABLED: i32 = 2;
const NO_STACK: Stack = Stack { start: std::ptr::null_mut(), flags: STACK_DISABLED, size: 0 };
/// Ahead of the stack, never readable: whatever runs over its end does not write into something else.
const STACK_END: usize = 4096;
/// The kernel's frame, with every register of the processor, takes up to 12 KiB of it.
const STACK_SIZE: usize = 64 << 10;

unsafe extern "C" {
    fn sigaltstack(new: *const Stack, old: *mut Stack) -> i32;
    fn mmap(at: *mut c_void, n: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
    fn mprotect(at: *mut c_void, n: usize, prot: i32) -> i32;
    fn munmap(at: *mut c_void, n: usize) -> i32;
}

/// What [`own_stack`] mapped for a thread. 0: nothing.
struct OwnStack(std::cell::Cell<usize>);

thread_local! {
    static OWN_STACK: OwnStack = const { OwnStack(std::cell::Cell::new(0)) };
}

impl Drop for OwnStack {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        // SAFETY: this thread ends and has no handler under way. The first one keeps its stack for the end of the
        // process. What is unmapped was mapped in `own_stack`, and the kernel has forgotten it just before.
        unsafe {
            if self.0.get() != 0 && gettid() != getpid() && sigaltstack(&NO_STACK, std::ptr::null_mut()) == 0 {
                munmap(self.0.get() as *mut c_void, STACK_END + STACK_SIZE);
            }
        }
    }
}

/// Gives the calling thread another stack for the handlers, unless it has one: with its own stack full no handler
/// could run, and the process would die with work on the card. The standard library of a Cargo build does this for its
/// threads, that of OpenRattle does not. False: there is no memory for it.
///
/// Every thread that opens a card comes here ([`crate::before_a_card`], [`opening`]), and in a native build every one
/// that [`crate::threads`] starts. A thread of the vendor's runtime does not.
// TODO(rusty-bends-overhaul): a thread that has opened a card, or is about to, has another stack for the handler.
#[allow(unsafe_code)]
pub(crate) fn own_stack() -> bool {
    let mut now = NO_STACK;
    // SAFETY: only asks. Then a new mapping, which nobody else has, and which stays until the thread ends.
    unsafe {
        if sigaltstack(std::ptr::null(), &mut now) == 0 && now.flags & STACK_DISABLED == 0 {
            return true;
        }
        // PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS
        let at = mmap(std::ptr::null_mut(), STACK_END + STACK_SIZE, 1 | 2, 0x02 | 0x20, -1, 0);
        if at as usize == usize::MAX {
            return false;
        }
        let stack = Stack { start: at.byte_add(STACK_END), flags: 0, size: STACK_SIZE };
        if mprotect(at, STACK_END, 0) != 0 || sigaltstack(&stack, std::ptr::null_mut()) != 0 {
            munmap(at, STACK_END + STACK_SIZE);
            return false;
        }
        OWN_STACK.with(|mapped| mapped.0.set(at as usize));
    }
    true
}

/// Puts the handlers back once [`install`] was called.
pub(crate) fn reassert() {
    if STATE.bell.load(SeqCst) >= 0 {
        set_handlers();
    }
}

#[allow(unsafe_code)]
fn set_handlers() {
    #[cfg(feature = "openrattle-native")]
    let handler = {
        // SAFETY: `STATE` is `'static` with interior-mutable atomics; returns raw asm handler address.
        unsafe { gaudium_panic_arm((&STATE as *const ParkState).cast_mut()) }
    };
    #[cfg(not(feature = "openrattle-native"))]
    let handler = park as Handler as usize;
    // every signal stays blocked in a parked thread, so a stop request goes to a thread that can act on it.
    // SA_RESTART ensures an outside signal whose handler returns cleanly does not fail a blocked read/ioctl with EINTR.
    set_raw(SIGNALS, handler, Action { handler: 0, mask: [!0; 16], flags: SA_ONSTACK | SA_RESTART | SA_SIGINFO, restorer: 0 });
}

#[cfg(not(feature = "openrattle-native"))]
type Handler = extern "C" fn(i32, *const Info, *mut c_void);

/// As `signal` sets a handler, but this one learns who sent the signal.
#[cfg(not(feature = "openrattle-native"))]
pub(crate) fn set_stop_handler(signal: i32, handler: Handler) {
    set_raw([signal], handler as usize, Action { handler: 0, mask: [0; 16], flags: SA_RESTART | SA_SIGINFO, restorer: 0 });
}

/// Sets a raw C/assembly SA_SIGINFO handler address for a stop signal.
#[cfg(feature = "openrattle-native")]
pub(crate) fn set_raw_stop_handler(signal: i32, handler: usize) {
    set_raw([signal], handler, Action { handler: 0, mask: [0; 16], flags: SA_RESTART | SA_SIGINFO, restorer: 0 });
}

#[allow(unsafe_code)]
fn set_raw<const N: usize>(signals: [i32; N], handler: usize, how: Action) {
    let new = Action { handler, ..how };
    for signal in signals {
        // SAFETY: `new` outlives the call, and `handler` takes what SA_SIGINFO, which is in its flags, gives it.
        let set = unsafe { sigaction(signal, &new, std::ptr::null_mut()) };
        debug_assert_eq!(set, 0);
    }
}

/// The signal of the panic that ends this process, if one does.
pub fn hit() -> Option<i32> {
    Some(STATE.hit.load(SeqCst)).filter(|&s| s != 0)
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
    hit().map(|signal| Hit { signal, thread: STATE.thread.load(SeqCst), own: STATE.own.load(SeqCst) != 0 })
}

/// The address that a fault of the first panic is about: of the instruction for SIGILL and SIGFPE, of the memory for
/// SIGBUS and SIGSEGV. `None`: the kernel gave none, or a program sent the signal.
// TODO(rusty-bends-overhaul): a sender's number is never shown as an address.
pub fn fault_address() -> Option<u64> {
    /// The kernel raised it itself and knows no more.
    const SI_KERNEL: i32 = 0x80;
    let fault = hit().is_some_and(|signal| ![SIGTRAP, SIGABRT].contains(&signal));
    (fault && (1..SI_KERNEL).contains(&STATE.code.load(SeqCst))).then(|| STATE.address.load(SeqCst))
}

/// Whether the guard has asked this process to stop.
pub fn asked_to_stop() -> bool {
    ASKED.load(SeqCst)
}

/// Kernel thread ID of the calling thread.
#[allow(unsafe_code)]
pub fn current_tid() -> i32 {
    // SAFETY: `gettid` takes no arguments and is always valid on Linux.
    unsafe { gettid() }
}

/// Whether kernel thread `tid` is permanently parked inside the panic signal handler.
// TODO(rusty-bends-overhaul): returns true only after `tid` has entered the signal handler's
// permanent pause loop with all signals blocked and can no longer access any program memory.
#[allow(unsafe_code)]
pub fn is_parked(tid: i32) -> bool {
    if tid <= 0 {
        return false;
    }
    let mut page = STATE.active_pages.load(SeqCst);
    while !page.is_null() {
        // SAFETY: pages prepended to `STATE.active_pages` live for the entire process lifetime.
        let p = unsafe { &*page };
        for entry in &p.entries {
            if entry.tid.load(SeqCst) == tid && entry.state.load(SeqCst) == STATE_PARKED {
                return true;
            }
        }
        page = p.next.load(SeqCst);
    }
    let n = (STATE.parked_len.load(SeqCst).max(0) as usize).min(PARKED_TIDS_CAP);
    STATE.parked_tids[..n].iter().any(|slot| slot.load(SeqCst) == tid)
}

#[repr(C)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

#[allow(unsafe_code)]
fn futex_wait(word: &AtomicU32, expected: u32) {
    // SAFETY: `word` is an aligned 32-bit atomic in this process; NULL timeout waits until
    // `word != expected`, a wake arrives, or a signal interrupts (`EINTR`).
    unsafe {
        syscall(
            SYS_FUTEX,
            word as *const AtomicU32,
            FUTEX_WAIT_PRIVATE,
            expected,
            std::ptr::null::<c_void>(),
            std::ptr::null::<c_void>(),
            0i32,
        );
    }
}

#[allow(unsafe_code)]
fn futex_wait_timeout(word: &AtomicU32, expected: u32, timeout_ns: i64) {
    let ts = Timespec {
        tv_sec: timeout_ns / 1_000_000_000,
        tv_nsec: timeout_ns % 1_000_000_000,
    };
    // SAFETY: `word` is an aligned 32-bit atomic and `ts` is a valid relative `struct timespec`
    // for the duration of this `FUTEX_WAIT_PRIVATE` syscall.
    unsafe {
        syscall(
            SYS_FUTEX,
            word as *const AtomicU32,
            FUTEX_WAIT_PRIVATE,
            expected,
            (&ts as *const Timespec).cast::<c_void>(),
            std::ptr::null::<c_void>(),
            0i32,
        );
    }
}

#[allow(unsafe_code)]
fn futex_wake_all(word: &AtomicU32) {
    // SAFETY: `word` is an aligned 32-bit atomic in this process.
    unsafe {
        syscall(
            SYS_FUTEX,
            word as *const AtomicU32,
            FUTEX_WAKE_PRIVATE,
            i32::MAX,
            std::ptr::null::<c_void>(),
            std::ptr::null::<c_void>(),
            0i32,
        );
    }
}

/// Acquires a reusable `ActiveEntry` from the unbounded lock-free `STATE.active_pages` slab.
/// Returned entry has `tid == -1`, `state == STATE_STARTING`, `wake == wake`, and `refs == 2`
/// (one reference for the spawned thread and one for the `ParkTracker` slot).
// TODO(rusty-bends-overhaul): `ActivePage` nodes are only prepended and never freed, so the signal
// handler can traverse `STATE.active_pages` lock-free; an entry returns to `tid == 0` only after
// both references drop (worker already set `tid = -1` and waiter already finished inspecting `state`).
#[allow(unsafe_code)]
fn acquire_entry(wake: *mut AtomicU32) -> *mut ActiveEntry {
    let mut page = STATE.active_pages.load(SeqCst);
    while !page.is_null() {
        // SAFETY: pages in `STATE.active_pages` live for the entire process lifetime.
        let p = unsafe { &*page };
        for entry in &p.entries {
            if entry.tid.compare_exchange(0, -1, SeqCst, SeqCst).is_ok() {
                entry.wake.store(wake, SeqCst);
                entry.refs.store(2, SeqCst);
                entry.state.store(STATE_STARTING, SeqCst);
                return (entry as *const ActiveEntry).cast_mut();
            }
        }
        page = p.next.load(SeqCst);
    }
    let new_page = Box::into_raw(Box::new(ActivePage::new()));
    // SAFETY: `new_page` is exclusively owned until published via CAS below.
    let first = unsafe {
        let p = &*new_page;
        let e = &p.entries[0];
        e.tid.store(-1, SeqCst);
        e.wake.store(wake, SeqCst);
        e.refs.store(2, SeqCst);
        e.state.store(STATE_STARTING, SeqCst);
        (e as *const ActiveEntry).cast_mut()
    };
    loop {
        let head = STATE.active_pages.load(SeqCst);
        // SAFETY: `new_page` is valid and not yet published.
        unsafe { (*new_page).next.store(head, SeqCst) };
        if STATE.active_pages.compare_exchange(head, new_page, SeqCst, SeqCst).is_ok() {
            break;
        }
    }
    first
}

/// Drops one reference to `entry`, recycling it (`tid = 0`) only when both worker and waiter have finished.
#[allow(unsafe_code)]
fn release_entry(entry: *mut ActiveEntry) {
    // SAFETY: `entry` points into a process-lifetime `ActivePage`.
    let e = unsafe { &*entry };
    if e.refs.fetch_sub(1, SeqCst) == 1 {
        e.wake.store(std::ptr::null_mut(), SeqCst);
        e.state.store(STATE_DONE, SeqCst);
        e.tid.store(0, SeqCst);
    }
}

struct EntryHandle(*mut ActiveEntry);

// SAFETY: `ActiveEntry` contains only atomics and lives for the process lifetime.
unsafe impl Send for EntryHandle {}

/// One slot in a [`ParkTracker`], holding the process-lifetime `ActiveEntry` pointer alongside
/// the unstarted `ErasedTask` pointer until either the child thread transitions
/// `STATE_STARTING -> STATE_RUNNING` or `look` cancels it during panic teardown.
struct TrackerSlot {
    entry: AtomicPtr<ActiveEntry>,
    task: AtomicPtr<ErasedTask>,
    /// Held while somebody reads `*entry` and may let go of it, see [`Self::claim`].
    looking: AtomicBool,
    /// [`guard_clock_ms`] of the first look behind a panic that found this start unfinished (0: none).
    late_since: AtomicU64,
}

/// The right to read a slot's entry, and to release the slot's reference to it.
struct Looking<'a>(&'a TrackerSlot);

impl Drop for Looking<'_> {
    fn drop(&mut self) {
        self.0.looking.store(false, SeqCst);
    }
}

/// How far the thread of a slot has come.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Progress {
    /// No thread, or one whose work has returned.
    Ended,
    /// It never does anything more.
    Parked,
    /// It has not begun its work. Nothing tells of a fault here, so whoever waits looks again.
    Starting,
    Running,
}

/// How long behind a panic a thread may still take to begin. The kernel can be late with a healthy
/// one, whose work then still runs. One that faulted before it stored its tid never begins, and
/// nothing else tells them apart.
const STARTUP_GRACE: Duration = Duration::from_millis(100);
static STARTUP_GRACE_MS: AtomicU64 = AtomicU64::new(STARTUP_GRACE.as_millis() as u64);

/// Milliseconds on a clock of this process, never 0.
fn guard_clock_ms() -> u64 {
    static BEGAN: OnceLock<Instant> = OnceLock::new();
    BEGAN.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

impl TrackerSlot {
    const fn new() -> Self {
        Self {
            entry: AtomicPtr::new(std::ptr::null_mut()),
            task: AtomicPtr::new(std::ptr::null_mut()),
            looking: AtomicBool::new(false),
            late_since: AtomicU64::new(0),
        }
    }

    /// The slot's reference keeps its entry from being used for another thread. Two waiters of one
    /// tracker could otherwise both load the pointer, and the slower one would read, or cancel, the
    /// thread the entry belongs to by then. Held over atomics alone, so nobody parks with it.
    // TODO(rusty-bends-overhaul): an entry is read, cancelled and released only while its slot is claimed and still names it.
    fn claim(&self) -> Option<Looking<'_>> {
        (!self.looking.swap(true, SeqCst)).then(|| Looking(self))
    }
}

/// Lock-free, unbounded, futex-backed scoped-thread tracker shared by plain Cargo and native
/// OpenRattle builds on Linux x86-64: behaves like `std::thread::scope`, except that any number of
/// spawned threads permanently parked by the panic guard (`park` / `gaudium_panic_park`) count as
/// quiescent once `entry.state == STATE_PARKED`, waking waiters immediately via futex so the owning
/// thread finishes draining and closing its card without deadlocking on `join`, without fixed
/// thread-count caps, and without 1 ms polling overhead.
// TODO(rusty-bends-overhaul): `wait_slots` and `wait_all` return only once every tracked thread
// (including any spawned concurrently into new or reused slots before the last producer ended or
// parked) has finished its closure, entered the park handler (`STATE_PARKED`), or been
// atomically cancelled before running (`STATE_STARTING -> STATE_PARKED` with task dropped on the
// waiter thread).
pub struct ParkTracker {
    inline: [TrackerSlot; TRACKER_INLINE],
    buckets: [AtomicPtr<Vec<TrackerSlot>>; TRACKER_BUCKETS],
    used_len: AtomicUsize,
    spawn_seq: AtomicUsize,
    wake_seq: AtomicU32,
    waiters: AtomicU32,
    #[cfg(any(test, feature = "test-support"))]
    futex_wakes: AtomicU32,
}

const TRACKER_INLINE: usize = 64;
/// Exponential overflow buckets: bucket `b` holds `TRACKER_INLINE << b` slots (indices
/// `(64 << b)..(64 << (b + 1))`), giving >67M concurrent slots without locks or fixed small limits.
const TRACKER_BUCKETS: usize = 20;
/// Non-null, unaligned sentinel stored in a tracker slot after a parked thread has been observed,
/// so both `wait_slots` and a later `wait_all` observe `any_parked == true` without double-releasing.
const SLOT_PARKED_SENTINEL: *mut ActiveEntry = 1 as *mut ActiveEntry;
/// Transient sentinel held while `claim_slot` installs `slot.task` and `slot.entry` (never panics).
const SLOT_RESERVING_SENTINEL: *mut ActiveEntry = 2 as *mut ActiveEntry;

#[cfg(any(test, feature = "test-support"))]
static INJECT_PRE_TID_FAULT: AtomicBool = AtomicBool::new(false);
#[cfg(any(test, feature = "test-support"))]
static BEFORE_TID_ARMED: AtomicBool = AtomicBool::new(false);
#[cfg(any(test, feature = "test-support"))]
static BEFORE_TID_HOOK: std::sync::Mutex<Option<fn()>> = std::sync::Mutex::new(None);
#[cfg(any(test, feature = "test-support"))]
static COMES_TO: AtomicU8 = AtomicU8::new(0);
#[cfg(any(test, feature = "test-support"))]
static COMES_TO_HOOK: std::sync::Mutex<Option<fn()>> = std::sync::Mutex::new(None);
#[cfg(any(test, feature = "test-support"))]
static WAIT_ALL_AFTER_LIMIT_ARMED: AtomicBool = AtomicBool::new(false);
#[cfg(any(test, feature = "test-support"))]
static WAIT_ALL_AFTER_LIMIT_HOOK: std::sync::Mutex<Option<fn()>> = std::sync::Mutex::new(None);
#[cfg(any(test, feature = "test-support"))]
static WAIT_ALL_AFTER_SLOT0_ARMED: AtomicBool = AtomicBool::new(false);
#[cfg(any(test, feature = "test-support"))]
static WAIT_ALL_AFTER_SLOT0_HOOK: std::sync::Mutex<Option<fn()>> = std::sync::Mutex::new(None);

/// For host tests only: forces the next `ParkTracker::spawn` child thread to panic synchronously
/// before storing its kernel tid into `ActiveEntry`.
#[cfg(any(test, feature = "test-support"))]
pub fn inject_pre_tid_fault_for_test() {
    INJECT_PRE_TID_FAULT.store(true, SeqCst);
}

/// For host tests only: the next tracked thread calls `hook` before it stores its kernel tid, as one
/// the kernel is late with.
#[cfg(any(test, feature = "test-support"))]
pub fn set_before_tid_hook_for_test(hook: fn()) {
    *BEFORE_TID_HOOK.lock().unwrap() = Some(hook);
    BEFORE_TID_ARMED.store(true, SeqCst);
}

/// For host tests only: the next thread that comes to `at` calls `hook`. A `threads::send_to` that is
/// about to sleep has seen its queue full at 1, and has also looked at its worker at 2. At 3 a waiter
/// has loaded the pointer to a slot's entry and not read the entry yet.
#[cfg(any(test, feature = "test-support"))]
pub fn set_hook_at_for_test(at: u8, hook: fn()) {
    *COMES_TO_HOOK.lock().unwrap() = Some(hook);
    COMES_TO.store(at, SeqCst);
}

#[cfg(any(test, feature = "test-support"))]
pub(crate) fn comes_to(at: u8) {
    if COMES_TO.compare_exchange(at, 0, SeqCst, SeqCst).is_ok() {
        let hook = COMES_TO_HOOK.lock().unwrap().take();
        if let Some(hook) = hook {
            hook();
        }
    }
}

/// For host tests only: another [`STARTUP_GRACE`].
#[cfg(any(test, feature = "test-support"))]
pub fn set_startup_grace_for_test(grace: Duration) {
    STARTUP_GRACE_MS.store(grace.as_millis() as u64, SeqCst);
}

/// For host tests only: installs a one-shot callback invoked inside `ParkTracker::wait_all`
/// immediately after reading `used_len`, forcing a concurrent producer spawn + panic order.
#[cfg(any(test, feature = "test-support"))]
pub fn set_wait_all_after_limit_hook_for_test(hook: Option<fn()>) {
    *WAIT_ALL_AFTER_LIMIT_HOOK.lock().unwrap() = hook;
    WAIT_ALL_AFTER_LIMIT_ARMED.store(hook.is_some(), SeqCst);
}

/// For host tests only: installs a one-shot callback invoked inside `ParkTracker::wait_all`
/// immediately after scanning slot 0, forcing a concurrent producer reuse of slot 0 + panic order.
#[cfg(any(test, feature = "test-support"))]
pub fn set_wait_all_after_slot0_hook_for_test(hook: Option<fn()>) {
    *WAIT_ALL_AFTER_SLOT0_HOOK.lock().unwrap() = hook;
    WAIT_ALL_AFTER_SLOT0_ARMED.store(hook.is_some(), SeqCst);
}

struct ErasedTask {
    data: *mut c_void,
    call: unsafe fn(*mut c_void),
    drop_fn: unsafe fn(*mut c_void),
}

// SAFETY: `ErasedTask` is constructed only from `F: FnOnce() + Send`.
unsafe impl Send for ErasedTask {}

impl ErasedTask {
    #[allow(unsafe_code)]
    fn run(mut self) {
        let data = self.data;
        self.data = std::ptr::null_mut();
        if !data.is_null() {
            // SAFETY: `self.call` matches the concrete `F` boxed in `data` and runs at most once.
            unsafe { (self.call)(data) };
        }
    }
}

impl Drop for ErasedTask {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        if !self.data.is_null() {
            let data = self.data;
            self.data = std::ptr::null_mut();
            // SAFETY: `run` did not execute (e.g. spawn failed or slot was cancelled before start),
            // so reclaim `Box<F>` once.
            unsafe { (self.drop_fn)(data) };
        }
    }
}

impl Drop for ParkTracker {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        let drop_slot = |slot: &TrackerSlot| {
            let raw = slot.task.swap(std::ptr::null_mut(), SeqCst);
            if !raw.is_null() {
                // SAFETY: `ParkTracker` is exclusively owned in `Drop`, so no child can claim `raw`.
                unsafe { drop(Box::from_raw(raw)) };
            }
            let p = slot.entry.swap(std::ptr::null_mut(), SeqCst);
            if !p.is_null() && p != SLOT_PARKED_SENTINEL && p != SLOT_RESERVING_SENTINEL {
                release_entry(p);
            }
        };
        for slot in &self.inline {
            drop_slot(slot);
        }
        for bucket in &self.buckets {
            let raw = bucket.swap(std::ptr::null_mut(), SeqCst);
            if raw.is_null() {
                continue;
            }
            // SAFETY: `raw` was produced by `Box::into_raw(Box::new(slots))` in `ensure_bucket`.
            let slots = unsafe { Box::from_raw(raw) };
            for slot in slots.iter() {
                drop_slot(slot);
            }
        }
    }
}

impl ParkTracker {
    pub fn new() -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            inline: [const { TrackerSlot::new() }; TRACKER_INLINE],
            buckets: [const { AtomicPtr::new(std::ptr::null_mut()) }; TRACKER_BUCKETS],
            used_len: AtomicUsize::new(0),
            spawn_seq: AtomicUsize::new(0),
            wake_seq: AtomicU32::new(0),
            waiters: AtomicU32::new(0),
            #[cfg(any(test, feature = "test-support"))]
            futex_wakes: AtomicU32::new(0),
        })
    }

    /// For host tests only: current number of threads blocked in `wait_until_changed*`.
    #[cfg(any(test, feature = "test-support"))]
    pub fn waiters_for_test(&self) -> u32 {
        self.waiters.load(SeqCst)
    }

    /// For host tests only: total futex wakes issued by `notify_change`.
    #[cfg(any(test, feature = "test-support"))]
    pub fn futex_wakes_for_test(&self) -> u32 {
        self.futex_wakes.load(SeqCst)
    }

    pub(crate) fn notify_change(&self) {
        self.wake_seq.fetch_add(1, SeqCst);
        if self.waiters.load(SeqCst) > 0 {
            #[cfg(any(test, feature = "test-support"))]
            self.futex_wakes.fetch_add(1, SeqCst);
            futex_wake_all(&self.wake_seq);
        }
    }

    #[allow(unsafe_code)]
    fn slot_at(&self, idx: usize) -> Option<&TrackerSlot> {
        if idx < TRACKER_INLINE {
            return Some(&self.inline[idx]);
        }
        let shifted = idx >> 6;
        let b = (usize::BITS - 1 - shifted.leading_zeros()) as usize;
        if b >= TRACKER_BUCKETS {
            return None;
        }
        let raw = self.buckets[b].load(SeqCst);
        if raw.is_null() {
            return None;
        }
        let off = idx - (TRACKER_INLINE << b);
        // SAFETY: `raw` points to a live immutable `Vec` of length `TRACKER_INLINE << b` owned by `self`.
        unsafe { (&*raw).get(off) }
    }

    #[allow(unsafe_code)]
    fn ensure_bucket(&self, b: usize) -> Option<*const Vec<TrackerSlot>> {
        if b >= TRACKER_BUCKETS {
            return None;
        }
        let cur = self.buckets[b].load(SeqCst);
        if !cur.is_null() {
            return Some(cur);
        }
        let len = TRACKER_INLINE << b;
        let mut slots = Vec::with_capacity(len);
        for _ in 0..len {
            slots.push(TrackerSlot::new());
        }
        let raw = Box::into_raw(Box::new(slots));
        match self.buckets[b].compare_exchange(std::ptr::null_mut(), raw, SeqCst, SeqCst) {
            Ok(_) => Some(raw),
            Err(existing) => {
                // SAFETY: `raw` was never published; reclaim it immediately.
                unsafe { drop(Box::from_raw(raw)) };
                Some(existing)
            }
        }
    }

    #[allow(unsafe_code)]
    fn claim_slot(&self, entry: *mut ActiveEntry, raw_task: *mut ErasedTask) -> std::io::Result<usize> {
        let publish = |slot: &TrackerSlot, idx: usize| {
            self.used_len.fetch_max(idx + 1, SeqCst);
            self.spawn_seq.fetch_add(1, SeqCst);
            slot.task.store(raw_task, SeqCst);
            slot.late_since.store(0, SeqCst);
            slot.entry.store(entry, SeqCst);
        };
        for (idx, slot) in self.inline.iter().enumerate() {
            if slot
                .entry
                .compare_exchange(std::ptr::null_mut(), SLOT_RESERVING_SENTINEL, SeqCst, SeqCst)
                .is_ok()
            {
                publish(slot, idx);
                return Ok(idx);
            }
        }
        for b in 0..TRACKER_BUCKETS {
            let base = TRACKER_INLINE << b;
            let raw = self
                .ensure_bucket(b)
                .ok_or_else(|| std::io::Error::other("panic-guard park tracker buckets exhausted"))?;
            // SAFETY: `raw` points to a live immutable `Vec` owned by `self`.
            let slots = unsafe { &*raw };
            for (off, slot) in slots.iter().enumerate() {
                if slot
                    .entry
                    .compare_exchange(std::ptr::null_mut(), SLOT_RESERVING_SENTINEL, SeqCst, SeqCst)
                    .is_ok()
                {
                    let idx = base + off;
                    publish(slot, idx);
                    return Ok(idx);
                }
            }
        }
        Err(std::io::Error::other("panic-guard park tracker slots exhausted"))
    }

    fn take_task(&self, idx: usize) -> Option<*mut ErasedTask> {
        let raw = self.slot_at(idx)?.task.swap(std::ptr::null_mut(), SeqCst);
        (!raw.is_null()).then_some(raw)
    }

    /// How far the thread of `slot` has come: the one decision behind every wait and
    /// [`Self::handle_finished`]. Behind a panic it gives up a thread that does not begin. `collect`
    /// frees the place of one that ended and marks that of a parked one, which only whoever waits for
    /// the slot may do: a handle that merely asks still has to wait.
    // TODO(rusty-bends-overhaul): behind a panic, a thread that never stores its tid is Parked within the grace of the
    // first look, and one that has begun its work is never cancelled.
    #[allow(unsafe_code)]
    fn look(slot: &TrackerSlot, collect: bool) -> Progress {
        // (somebody else is looking, and is done in a moment)
        let Some(held) = slot.claim() else { return Progress::Starting };
        let p = slot.entry.load(SeqCst);
        if p.is_null() {
            return Progress::Ended;
        }
        if p == SLOT_PARKED_SENTINEL {
            return Progress::Parked;
        }
        if p == SLOT_RESERVING_SENTINEL {
            return Progress::Starting;
        }
        #[cfg(any(test, feature = "test-support"))]
        comes_to(3);
        // SAFETY: `p` points to a process-lifetime `ActiveEntry` pinned by this claimed slot's reference.
        let state = unsafe { &(*p).state };
        let mut unstarted = std::ptr::null_mut();
        let progress = match state.load(SeqCst) {
            STATE_DONE => Progress::Ended,
            STATE_PARKED => Progress::Parked,
            STATE_STARTING => {
                // a late thread's own `STATE_STARTING -> STATE_RUNNING` then fails, so it returns
                // without touching any borrowed `'env` reference
                if Self::start_is_lost(slot) && state.compare_exchange(STATE_STARTING, STATE_PARKED, SeqCst, SeqCst).is_ok() {
                    unstarted = slot.task.swap(std::ptr::null_mut(), SeqCst);
                    Progress::Parked
                } else {
                    Progress::Starting
                }
            }
            _ => Progress::Running,
        };
        if collect && matches!(progress, Progress::Ended | Progress::Parked) {
            let left = if progress == Progress::Parked { SLOT_PARKED_SENTINEL } else { std::ptr::null_mut() };
            slot.entry.store(left, SeqCst);
            release_entry(p);
        }
        // before the task goes: its drop is the caller's code, which may take long or panic
        drop(held);
        if !unstarted.is_null() {
            // SAFETY: `STATE_STARTING -> STATE_PARKED` won exclusively against the child.
            unsafe { drop(Box::from_raw(unstarted)) };
        }
        progress
    }

    /// Whether a panic is under way and this start has had its [`STARTUP_GRACE`] since a look first
    /// found it late.
    fn start_is_lost(slot: &TrackerSlot) -> bool {
        if hit().is_none() {
            return false;
        }
        let now = guard_clock_ms();
        let since = match slot.late_since.compare_exchange(0, now, SeqCst, SeqCst) {
            Ok(_) => now,
            Err(since) => since,
        };
        now.saturating_sub(since) >= STARTUP_GRACE_MS.load(SeqCst)
    }

    fn wait_until_changed(&self, observed_seq: u32) {
        self.waiters.fetch_add(1, SeqCst);
        if self.wake_seq.load(SeqCst) == observed_seq {
            futex_wait(&self.wake_seq, observed_seq);
        }
        self.waiters.fetch_sub(1, SeqCst);
    }

    fn wait_until_changed_timeout(&self, observed_seq: u32, timeout_ns: i64) {
        self.waiters.fetch_add(1, SeqCst);
        if self.wake_seq.load(SeqCst) == observed_seq {
            futex_wait_timeout(&self.wake_seq, observed_seq, timeout_ns);
        }
        self.waiters.fetch_sub(1, SeqCst);
    }

    /// Spawns a scoped closure `f` tracked in a lock-free slot of `self`.
    ///
    /// # Safety
    /// The caller must ensure `wait_slots` (covering the returned slot index) or `wait_all`
    /// completes before any reference borrowed by `'env` becomes invalid.
    #[allow(unsafe_code)]
    pub unsafe fn spawn<'env, F>(self: &std::sync::Arc<Self>, f: F) -> std::io::Result<usize>
    where
        F: FnOnce() + Send + 'env,
    {
        // SAFETY: the caller takes responsibility for the same wait as `start` requires.
        unsafe { self.start(std::thread::Builder::new(), f) }.map(|(i, _)| i)
    }

    /// Starts tracked work with custom thread options. The OS handle supplies its thread identity;
    /// the tracker, rather than that handle, establishes when the work may no longer use borrows.
    ///
    /// # Safety
    /// The same wait requirement as [`Self::spawn`].
    #[allow(unsafe_code)]
    pub(crate) unsafe fn start<'env, F>(
        self: &std::sync::Arc<Self>, builder: std::thread::Builder, f: F,
    ) -> std::io::Result<(usize, std::thread::JoinHandle<()>)>
    where
        F: FnOnce() + Send + 'env,
    {
        unsafe fn run<F: FnOnce()>(ptr: *mut c_void) {
            // SAFETY: `ptr` came from `Box::into_raw(Box::new(f))` in `spawn`.
            let task = unsafe { Box::from_raw(ptr.cast::<F>()) };
            task();
        }
        unsafe fn drop_only<F>(ptr: *mut c_void) {
            // SAFETY: `ptr` came from `Box::into_raw(Box::new(f))` in `spawn`.
            let _ = unsafe { Box::from_raw(ptr.cast::<F>()) };
        }
        let raw_task = Box::into_raw(Box::new(ErasedTask {
            data: Box::into_raw(Box::new(f)).cast::<c_void>(),
            call: run::<F>,
            drop_fn: drop_only::<F>,
        }));
        let wake_ptr = (&self.wake_seq as *const AtomicU32).cast_mut();
        let entry = acquire_entry(wake_ptr);
        let idx = match self.claim_slot(entry, raw_task) {
            Ok(i) => i,
            Err(e) => {
                // SAFETY: `raw_task` was never published to a slot.
                unsafe { drop(Box::from_raw(raw_task)) };
                release_entry(entry);
                release_entry(entry);
                return Err(e);
            }
        };
        let tracker = std::sync::Arc::clone(self);
        let handle = EntryHandle(entry);
        match crate::threads::spawn_os(builder, move || {
            // Guarantees `STATE_DONE`, futex notification, `tid = -1`, and entry release even if
            // the worker unwinds in a plain Cargo build; a thread permanently parked by a fault
            // signal never unwinds and is marked `STATE_PARKED` by the signal handler instead.
            // TODO(rusty-bends-overhaul): every non-parked worker exit transitions its entry to
            // STATE_DONE and wakes waiters before dropping its reference.
            struct Finish<'a> {
                entry: *mut ActiveEntry,
                tracker: &'a ParkTracker,
                idx: usize,
                started: bool,
            }
            impl Drop for Finish<'_> {
                #[allow(unsafe_code)]
                fn drop(&mut self) {
                    // SAFETY: `self.entry` is owned by this thread (1 ref) inside a process-lifetime `ActivePage`.
                    let e = unsafe { &*self.entry };
                    if self.started {
                        e.state.store(STATE_DONE, SeqCst);
                        self.tracker.notify_change();
                    } else if e.state.compare_exchange(STATE_STARTING, STATE_DONE, SeqCst, SeqCst).is_ok() {
                        if let Some(raw) = self.tracker.take_task(self.idx) {
                            // SAFETY: `STATE_STARTING -> STATE_DONE` won exclusively against `look`.
                            unsafe { drop(Box::from_raw(raw)) };
                        }
                        self.tracker.notify_change();
                    }
                    e.tid.store(-1, SeqCst);
                    release_entry(self.entry);
                }
            }
            let handle = handle;
            let entry_ptr = handle.0;
            let mut finish = Finish { entry: entry_ptr, tracker: &tracker, idx, started: false };
            // SAFETY: `entry_ptr` is owned by this thread (1 ref) inside a process-lifetime `ActivePage`.
            let e = unsafe { &*entry_ptr };
            #[cfg(any(test, feature = "test-support"))]
            if INJECT_PRE_TID_FAULT.swap(false, SeqCst) {
                #[cfg(feature = "openrattle-native")]
                panic!("injected pre-tid synchronous fault");
                #[cfg(not(feature = "openrattle-native"))]
                std::process::abort();
            }
            #[cfg(any(test, feature = "test-support"))]
            if BEFORE_TID_ARMED.swap(false, SeqCst) {
                let hook = BEFORE_TID_HOOK.lock().unwrap().take();
                if let Some(hook) = hook {
                    hook();
                }
            }
            e.tid.store(current_tid(), SeqCst);
            if e.state.compare_exchange(STATE_STARTING, STATE_RUNNING, SeqCst, SeqCst).is_ok() {
                finish.started = true;
                if let Some(raw) = tracker.take_task(idx) {
                    // SAFETY: `STATE_STARTING -> STATE_RUNNING` won exclusively against `look`.
                    unsafe { Box::from_raw(raw) }.run();
                }
            }
        }) {
            Ok(thread) => Ok((idx, thread)),
            Err(e) => {
                // SAFETY: `entry` is alive (we hold the child's ref).
                let e_ref = unsafe { &*entry };
                if e_ref.state.compare_exchange(STATE_STARTING, STATE_DONE, SeqCst, SeqCst).is_ok() {
                    if let Some(raw) = self.take_task(idx) {
                        // SAFETY: child never started and we won `STATE_STARTING -> STATE_DONE`.
                        unsafe { drop(Box::from_raw(raw)) };
                    }
                }
                if let Some(slot) = self.slot_at(idx) {
                    // (a look is over in a moment)
                    let _held = loop {
                        match slot.claim() {
                            Some(held) => break held,
                            None => std::thread::yield_now(),
                        }
                    };
                    if slot.entry.compare_exchange(entry, std::ptr::null_mut(), SeqCst, SeqCst).is_ok() {
                        release_entry(entry);
                    }
                }
                release_entry(entry);
                self.notify_change();
                Err(e)
            }
        }
    }

    /// Waits until every slot in `indices` has either exited cleanly (releasing the slot)
    /// or is confirmed permanently parked (`STATE_PARKED`). Returns `true` if any slot parked.
    pub fn wait_slots(&self, indices: &[usize]) -> bool {
        let mut any_parked = false;
        loop {
            let seq = self.wake_seq.load(SeqCst);
            let mut pending = false;
            let mut any_starting = false;
            for &idx in indices {
                if let Some(slot) = self.slot_at(idx) {
                    let progress = Self::look(slot, true);
                    pending |= matches!(progress, Progress::Starting | Progress::Running);
                    any_parked |= progress == Progress::Parked;
                    any_starting |= progress == Progress::Starting;
                }
            }
            if !pending {
                return any_parked;
            }
            if any_starting {
                self.wait_until_changed_timeout(seq, 1_000_000);
            } else {
                self.wait_until_changed(seq);
            }
        }
    }

    /// Whether the thread of the slot does nothing more: its work has returned, or it parked, also
    /// before it began. The slot stays for its handle's wait.
    pub(crate) fn handle_finished(&self, idx: usize) -> bool {
        self.slot_at(idx).is_none_or(|slot| matches!(Self::look(slot, false), Progress::Ended | Progress::Parked))
    }

    /// How often something happened to this tracker's threads, or somebody told of a change.
    pub(crate) fn changes(&self) -> u32 {
        self.wake_seq.load(SeqCst)
    }

    /// Sleeps until [`Self::changes`] is no longer `seen`, but not beside a thread that does nothing
    /// more, which it says with `false`. The caller read `seen` before it looked at what it waits for.
    pub(crate) fn sleep_while_it_works(&self, idx: usize, seen: u32) -> bool {
        let progress = self.slot_at(idx).map_or(Progress::Ended, |slot| Self::look(slot, false));
        #[cfg(any(test, feature = "test-support"))]
        comes_to(2);
        match progress {
            Progress::Ended | Progress::Parked => return false,
            // (as in `wait_slots`: a fault before the start tells nobody)
            Progress::Starting => self.wait_until_changed_timeout(seen, 1_000_000),
            Progress::Running => self.wait_until_changed(seen),
        }
        true
    }

    /// The one handle for a scoped or owned helper accounts for its own panic.
    pub(crate) fn wait_handle(&self, idx: usize) -> bool {
        let parked = self.wait_slots(&[idx]);
        if parked {
            if let Some(slot) = self.slot_at(idx) {
                let _ = slot.entry.compare_exchange(SLOT_PARKED_SENTINEL, std::ptr::null_mut(), SeqCst, SeqCst);
            }
        }
        parked
    }

    /// Waits until every slot ever started on this tracker has either exited cleanly or is
    /// confirmed permanently parked (`STATE_PARKED`), re-checking `used_len` and `spawn_seq`
    /// before returning so workers spawned by a producer into new or reused slots right before
    /// the producer exits or panics are never missed. Returns `true` if any thread was parked.
    pub fn wait_all(&self) -> bool {
        let mut any_parked = false;
        loop {
            let spawns_before = self.spawn_seq.load(SeqCst);
            let seq = self.wake_seq.load(SeqCst);
            let limit = self.used_len.load(SeqCst);
            #[cfg(any(test, feature = "test-support"))]
            if WAIT_ALL_AFTER_LIMIT_ARMED.swap(false, SeqCst) {
                if let Some(f) = WAIT_ALL_AFTER_LIMIT_HOOK.lock().unwrap().take() {
                    f();
                }
            }
            let mut pending = false;
            let mut any_starting = false;
            let inline_end = limit.min(TRACKER_INLINE);
            for (_idx, slot) in self.inline[..inline_end].iter().enumerate() {
                let progress = Self::look(slot, true);
                pending |= matches!(progress, Progress::Starting | Progress::Running);
                any_parked |= progress == Progress::Parked;
                any_starting |= progress == Progress::Starting;
                #[cfg(any(test, feature = "test-support"))]
                if _idx == 0 && WAIT_ALL_AFTER_SLOT0_ARMED.swap(false, SeqCst) {
                    if let Some(f) = WAIT_ALL_AFTER_SLOT0_HOOK.lock().unwrap().take() {
                        f();
                    }
                }
            }
            if limit > TRACKER_INLINE {
                for idx in TRACKER_INLINE..limit {
                    if let Some(slot) = self.slot_at(idx) {
                        let progress = Self::look(slot, true);
                        pending |= matches!(progress, Progress::Starting | Progress::Running);
                        any_parked |= progress == Progress::Parked;
                        any_starting |= progress == Progress::Starting;
                    }
                }
            }
            if !pending {
                if self.used_len.load(SeqCst) != limit || self.spawn_seq.load(SeqCst) != spawns_before {
                    continue;
                }
                return any_parked;
            }
            if any_starting {
                self.wait_until_changed_timeout(seq, 1_000_000);
            } else {
                self.wait_until_changed(seq);
            }
        }
    }
}

/// Call in a process that somebody started for one card and waits for. Its standard input is the connection to them.
pub fn this_is_a_worker() {
    WORKER.store(true, SeqCst);
}

/// Call in a worker process whose connection to its parent is `connection` rather than stdin.
// TODO(rusty-bends-overhaul): the duplicated descriptor keeps naming the parent socket until replaced,
// and never shuts down an unrelated fd reused after `connection` closes.
#[allow(unsafe_code)]
pub fn this_is_a_worker_on(connection: std::os::fd::BorrowedFd<'_>) {
    use std::os::fd::IntoRawFd;
    if let Ok(copy) = connection.try_clone_to_owned() {
        let prev = WORKER_FD.swap(copy.into_raw_fd(), SeqCst);
        if prev != CONNECTION && prev >= 0 {
            // SAFETY: previous descriptor was owned exclusively by `WORKER_FD`.
            unsafe { close(prev) };
        }
    }
    WORKER.store(true, SeqCst);
}

/// Call before taking a card in native builds where `both::close_for_a_card` is not compiled in.
// TODO(rusty-bends-overhaul): no card is taken behind a panic, and once taken `no_way_out`
// waits for the owner's drain and close rather than ending at once.
#[cfg(not(feature = "rattle"))]
pub(crate) fn before_a_card() -> Result<(), String> {
    STATE.safe_to_exit.store(0, SeqCst);
    CARD_TAKEN.fetch_add(1, SeqCst);
    if hit().is_some() {
        CARD_TAKEN.fetch_sub(1, SeqCst);
        return Err("a panic ends this process: it takes no card".into());
    }
    Ok(())
}

/// For host tests only: the guard's thread asks for the stop and then gets no processor for a while.
#[cfg(any(test, feature = "test-support"))]
pub fn watch_is_late_for_test() {
    INJECT_HANDLER_PANIC.store(INJECT_WATCH_LATE, SeqCst);
}

/// For host tests only: forces a second panic inside `watch` right after waking (while a card/child may be open).
#[cfg(any(test, feature = "test-support"))]
pub fn panic_in_watch_while_open_for_test() {
    INJECT_HANDLER_PANIC.store(INJECT_WATCH_OPEN, SeqCst);
}

/// For host tests only: forces a second panic inside `watch` after `hold_the_process()` confirms no card is open.
#[cfg(any(test, feature = "test-support"))]
pub fn panic_in_watch_when_safe_for_test() {
    INJECT_HANDLER_PANIC.store(INJECT_WATCH_SAFE, SeqCst);
}

/// For host tests only: forces a second panic inside `leave` before `hold_the_process()` (while a card may be open).
#[cfg(any(test, feature = "test-support"))]
pub fn panic_in_leave_while_open_for_test() {
    INJECT_HANDLER_PANIC.store(INJECT_LEAVE_OPEN, SeqCst);
}

/// For host tests only: forces a second panic inside `leave` after `hold_the_process()` confirms no card is open.
#[cfg(any(test, feature = "test-support"))]
pub fn panic_in_leave_when_safe_for_test() {
    INJECT_HANDLER_PANIC.store(INJECT_LEAVE_SAFE, SeqCst);
}

/// Compatibility alias for test harnesses injecting a second panic in `watch` while a card is open.
#[cfg(any(test, feature = "test-support"))]
pub fn panic_in_handler_for_test() {
    panic_in_watch_while_open_for_test();
}

/// Compatibility alias for test harnesses injecting a second panic in `leave` once no card is open.
#[cfg(any(test, feature = "test-support"))]
pub fn panic_in_leave_for_test() {
    panic_in_leave_when_safe_for_test();
}

#[cfg(any(test, feature = "test-support"))]
fn trigger_injected_handler_panic(where_at: &str) -> ! {
    #[cfg(feature = "openrattle-native")]
    panic!("injected second panic inside {where_at}");
    #[cfg(not(feature = "openrattle-native"))]
    {
        let _ = where_at;
        std::process::abort()
    }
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
    STATE.safe_to_exit.store(0, SeqCst);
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
    STATE.safe_to_exit.store(0, SeqCst);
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
#[cfg(not(feature = "openrattle-native"))]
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
    if !own_stack() {
        return Err("no memory for the stack of the panic guard: this process opens no card");
    }
    STATE.safe_to_exit.store(0, SeqCst);
    STATE.open_cards.fetch_add(1, SeqCst);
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
        STATE.open_cards.fetch_sub(1, SeqCst);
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
    if STATE.open_cards.load(SeqCst) > 0 {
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

/// The cards whose device this process has had open behind a panic, one bit for each number.
static CARDS_SEEN: AtomicU64 = AtomicU64::new(0);

/// Writes which cards those are.
fn cards_seen(line: &mut Line) {
    let seen = CARDS_SEEN.load(SeqCst);
    if seen == 0 {
        line.text("a card through a child process, or one whose number is not known");
    }
    for (i, n) in (0..64).filter(|n| seen >> n & 1 != 0).enumerate() {
        line.text(if i == 0 { "card " } else { ", card " }).text("/dev/accel/accel").number(n);
    }
}

/// The number of the card whose device `path` is (`None`: none, or one that has no bit in [`CARDS_SEEN`]).
fn number_of_a_card(path: &[u8]) -> Option<u32> {
    let digits = path.rsplit(|&b| b == b'/').next()?.strip_prefix(b"accel")?;
    std::str::from_utf8(digits).ok()?.parse().ok().filter(|&n| n < 64)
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
                if got > 0 && names_a_card(&path[..got as usize]) {
                    found = true;
                    if let Some(n) = number_of_a_card(&path[..got as usize]) {
                        CARDS_SEEN.fetch_or(1 << n, SeqCst);
                    }
                }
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

/// Blocks purely asynchronous signals on the current guard thread so stop requests and external
/// async signals route to engine threads instead of interrupting the guard. Synchronous trap
/// signals ([`SIGNALS`]) remain unblocked so a real fault in the guard enters
/// our handler rather than Linux forcing `SIG_DFL` and killing an open card.
#[allow(unsafe_code)]
fn block_async_signals() {
    const SIG_BLOCK: i32 = 0;
    const MASK: u64 = (1 << (1 - 1))  // SIGHUP
        | (1 << (2 - 1))              // SIGINT
        | (1 << (3 - 1))              // SIGQUIT
        | (1 << (10 - 1))             // SIGUSR1
        | (1 << (12 - 1))             // SIGUSR2
        | (1 << (13 - 1))             // SIGPIPE
        | (1 << (14 - 1))             // SIGALRM
        | (1 << (15 - 1));            // SIGTERM
    let set = MASK;
    // SAFETY: `set` is an 8-byte kernel `sigset_t` on Linux x86-64.
    unsafe {
        syscall(
            SYS_RT_SIGPROCMASK,
            SIG_BLOCK,
            &set as *const u64,
            std::ptr::null_mut::<u64>(),
            8usize,
        );
    }
}

/// Sleeps for at least `dur` even if signals interrupt individual sleep calls.
fn sleep_full(dur: Duration) {
    let deadline = Instant::now() + dur;
    loop {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        std::thread::sleep(deadline - now);
    }
}

/// Returns once this process cannot have a card any more. Having to wait here is not the way out in order. It has no
/// limit on purpose: whether a process that keeps a card may be killed is for a person to say.
// TODO(rusty-bends-overhaul): the process waits here for no child that waits for this process;
// `safe_to_exit` becomes `1` only after `may_have_a_card()` returns `None`.
pub fn hold_the_process() {
    STATE.safe_to_exit.store(0, SeqCst);
    let mut turns = 0u32;
    while let Some(why) = may_have_a_card() {
        // Signal the parent server that this worker's panic guard has exhausted its drain path and
        // is now holding the process indefinitely so teardown waits need not sit out their 300 s
        // close window.
        // TODO(rusty-bends-overhaul): STUCK is written only once a worker enters the hold loop
        // with a card still open, never while a clean drain can still complete.
        if turns == 0 && WORKER.load(SeqCst) {
            tell_name(STUCK);
        }
        went_wrong();
        let_go();
        collect();
        // now and then a line, since it may take for ever
        if turns.is_multiple_of(600) {
            // (another line, so that what a person has to know is not cut)
            Line::default().text("gaudium: NOT IN ORDER: ").text(why).text(". The process stays until that has ended. Do not kill it: with work under way that can reset the card\n").say();
            // SAFETY: no arguments.
            let (pid, mut line) = (unsafe { getpid() }, Line::default());
            line.text("gaudium: process ").number(pid as usize).text(" may still hold ");
            cards_seen(&mut line);
            line.text(". Let nothing else open it. If it does not end by itself, see \"When a process keeps the card\" in docs/server.md\n").say();
        }
        turns = turns.wrapping_add(1);
        std::thread::sleep(Duration::from_millis(100));
    }
    STATE.safe_to_exit.store(1, SeqCst);
}

/// The code for a process that is about to end at once with `code`, past its exit handlers. Behind a panic it
/// returns only once no card can be open, and the way out has failed then.
#[allow(unsafe_code)]
pub fn before_the_end(code: i32) -> i32 {
    if hit().is_none() {
        return code;
    }
    block_async_signals();
    // SAFETY: `gettid` takes no arguments; marks this thread so a second panic inside teardown is handled safely.
    STATE.leaving_tid.store(unsafe { gettid() }, SeqCst);
    tell_of_the_panic();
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
    block_async_signals();
    // SAFETY: `gettid` takes no arguments; marks this thread so a second panic inside `leave` is handled safely.
    STATE.leaving_tid.store(unsafe { gettid() }, SeqCst);
    #[cfg(any(test, feature = "test-support"))]
    if INJECT_HANDLER_PANIC.load(SeqCst) == INJECT_LEAVE_OPEN {
        trigger_injected_handler_panic("panic_guard::leave (card open)");
    }
    tell_of_the_panic();
    if code != 0 || STATE.guard_failed.load(SeqCst) != 0 {
        went_wrong();
    }
    hold_the_process();
    #[cfg(any(test, feature = "test-support"))]
    if INJECT_HANDLER_PANIC.load(SeqCst) == INJECT_LEAVE_SAFE {
        trigger_injected_handler_panic("panic_guard::leave (no card)");
    }
    // the last thing before it is settled: a stop can come as late as during the close of the card
    // TODO(rusty-bends-overhaul): with `only_the_guard_may_stop`, no stop from outside that came before this ends with EXIT_CODE.
    if ALONE.load(SeqCst) && crate::signals::stops_from_outside() > 0 {
        went_wrong();
    }
    if faulted_again() {
        went_wrong();
        Line::default().text("gaudium: another thread faulted during the way out behind the panic\n").say();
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

/// Whether a thread parked behind the first panic, and one of the two was a fault of memory or arithmetic. Several
/// panics of Rattle code, as of the helpers of one step, are no such thing.
// TODO(rusty-bends-overhaul): behind a second fault that came before this, the process never ends with EXIT_CODE.
fn faulted_again() -> bool {
    let (later, first) = (STATE.later.load(SeqCst), first_hit().map_or(0, |h| i32::from(h.own) << h.signal));
    later != 0 && (later | first) & FAULTS != 0
}

/// Whether this process itself caused a fault of memory or arithmetic: whatever it still holds in memory may be wrong,
/// and must not go where a later start reads it.
// TODO(rusty-bends-overhaul): nothing gets a lasting name behind such a fault.
pub fn memory_is_in_doubt() -> bool {
    let first = first_hit().map_or(0, |h| i32::from(h.own) << h.signal);
    (first | STATE.later.load(SeqCst)) & FAULTS != 0
}

fn card_taken() -> bool {
    #[cfg(feature = "rattle")]
    if crate::both::closed() {
        return true;
    }
    CARD_TAKEN.load(SeqCst) > 0 || STATE.open_cards.load(SeqCst) > 0
}

/// Why waiting for the program's own way out is for nothing. Only in a process that has taken no card, and takes none any
/// more: `before_a_card` refuses behind a panic.
// TODO(rusty-bends-overhaul): Some only where no thread of this process has a card or is about to open one,
// and for the first thread only when that thread is actually parked (`own != 0`).
#[allow(unsafe_code)]
fn no_way_out() -> Option<&'static str> {
    if card_taken() {
        return None;
    }
    if WORKER.load(SeqCst) {
        return Some("a worker that has taken no card ends at once");
    }
    // SAFETY: no arguments.
    (STATE.own.load(SeqCst) != 0 && STATE.thread.load(SeqCst) == unsafe { getpid() })
        .then_some("the parked thread is the program's first, which nobody else can end in order")
}

/// The name of a worker's process behind a panic while draining, by which its server sees that it is not well (Linux keeps 15 bytes).
pub const NAME: &str = "gaudium-panic";
/// The name of a worker's process once its panic guard has given up on closing the card and is
/// holding the process indefinitely so nothing else opens the card (Linux keeps 15 bytes).
pub const STUCK: &str = "gaudium-stuck";

/// Takes no lock and no memory.
#[allow(unsafe_code)]
fn tell_name(name: &str) {
    const O_WRONLY: i32 = 1;
    // SAFETY: a path that ends in a zero, and the bytes of a constant.
    unsafe {
        let fd = open(c"/proc/self/comm".as_ptr(), O_WRONLY | O_CLOEXEC);
        if fd >= 0 {
            write(fd, name.as_ptr().cast(), name.len());
            close(fd);
        }
    }
}

/// Takes no lock and no memory.
#[allow(unsafe_code)]
fn tell_by_name() {
    tell_name(NAME);
}

/// Whether the line that names the panic is written: 0 no, 1 somebody writes it, 2 yes.
static TOLD: AtomicU8 = AtomicU8::new(0);

/// Writes what happened, once. The guard asks for the stop ahead of this, since standard error may hang; so the end of a
/// program that needs no time may come here first, or while the guard still writes. Then it waits, for a second at most.
// TODO(rusty-bends-overhaul): no process ends in order behind a panic without the line that names it.
fn tell_of_the_panic() {
    if TOLD.compare_exchange(0, 1, SeqCst, SeqCst).is_err() {
        let start = Instant::now();
        while TOLD.load(SeqCst) != 2 && start.elapsed() < Duration::from_secs(1) {
            std::thread::sleep(Duration::from_millis(1));
        }
        return;
    }
    let mut line = Line::default();
    line.text("\ngaudium: a panic (").text(match STATE.hit.load(SeqCst) {
        SIGILL => "SIGILL: panic, index, overflow or division",
        SIGTRAP => "SIGTRAP: the stack is full",
        SIGBUS => "SIGBUS: memory that cannot be read or written, as behind the end of a mapped file that became shorter",
        SIGSEGV => "SIGSEGV: memory that this program does not have, or a full stack",
        SIGFPE => "SIGFPE: arithmetic, as a division by zero in code below Rust",
        _ => "SIGABRT: abort",
    });
    if let Some(address) = fault_address() {
        line.text(", at address ").address(address);
    }
    line.text(") on thread ").number(STATE.thread.load(SeqCst) as usize).text(
        if STATE.own.load(SeqCst) != 0 {
            ". That thread stays parked; the process stops in order.\n"
        } else {
            " (from outside). The process stops in order.\n"
        },
    ).say();
    TOLD.store(2, SeqCst);
}

/// The guard's thread. Behind the panic it takes no lock and no memory, since the parked thread may hold either.
// TODO(rusty-bends-overhaul): it ends the process only when no card can be open, and never with EXIT_CODE.
#[allow(unsafe_code)]
fn watch(bell: i32) {
    block_async_signals();
    // SAFETY: `gettid` takes no arguments; recorded before waiting on `bell` so `install` sees it.
    STATE.watcher_tid.store(unsafe { gettid() }, SeqCst);
    let mut byte = [0u8; 1];
    // SAFETY: one byte into a buffer of one.
    while unsafe { read(bell, byte.as_mut_ptr().cast(), 1) } != 1 {}
    #[cfg(any(test, feature = "test-support"))]
    if INJECT_HANDLER_PANIC.load(SeqCst) == INJECT_WATCH_OPEN {
        trigger_injected_handler_panic("panic_guard::watch (card open)");
    }
    ASKED.store(true, SeqCst);
    crate::signals::ask_for_stop();
    #[cfg(any(test, feature = "test-support"))]
    if INJECT_HANDLER_PANIC.load(SeqCst) == INJECT_WATCH_LATE {
        std::thread::sleep(Duration::from_millis(300));
    }
    // (its number is for a person, and by the time that is needed only a mapping of it may be left)
    device_is_open();
    if WORKER.load(SeqCst) {
        tell_by_name();
        // the owner of the card may wait for the next request, which no signal ends. As if the server had gone it
        // drains and closes now; what it still has to say reaches the server.
        // TODO(rusty-bends-overhaul): behind a panic a worker reads no request any more.
        const READING: i32 = 0;
        let fd = WORKER_FD.load(SeqCst);
        if fd >= 0 {
            shutdown_of(fd, READING);
        }
    }
    tell_of_the_panic();
    let why = no_way_out();
    if why.is_none() {
        sleep_full(limit());
    }
    if !went_wrong() {
        return;
    }
    Line::default().text("gaudium: NOT IN ORDER: ").text(why.unwrap_or("the way out behind the panic did not end in time")).text("\n").say();
    hold_the_process();
    #[cfg(any(test, feature = "test-support"))]
    if INJECT_HANDLER_PANIC.load(SeqCst) == INJECT_WATCH_SAFE {
        trigger_injected_handler_panic("panic_guard::watch (no card)");
    }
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

    fn address(&mut self, v: u64) -> &mut Self {
        let mut out = *b"0x0000000000000000";
        for (i, digit) in out[2..].iter_mut().enumerate() {
            *digit = b"0123456789abcdef"[(v >> (60 - 4 * i) & 15) as usize];
        }
        self.text(std::str::from_utf8(&out).unwrap_or("?"))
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
        assert_eq!(["/dev/accel/accel0", "/dev/accel/accel17", "/dev/accel/accel64", "/dev/accel/accel_controlD0", "/dev/accel/accel", "/dev/null"].map(|p| number_of_a_card(p.as_bytes())), [Some(0), Some(17), None, None, None, None]);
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
        for v in [0, 0x1000, 0x7f12_3456_789a, u64::MAX] {
            let mut l = Line::default();
            l.address(v);
            assert_eq!(&l.0[..l.1], format!("{v:#018x}").as_bytes());
        }
    }

    /// Wait briefly for a peer `UnixStream` to observe EOF (or `ConnectionReset` when `allow_reset`
    /// is true) after closing our end and releasing the guard's duplicate descriptor. Sibling tests
    /// in this binary spawn child processes (`Command::new`); during the brief window between `fork`
    /// and `execve`, the child transiently holds `CLOEXEC` descriptors open and a single nonblocking
    /// `read` can observe `WouldBlock` (#1028).
    fn wait_for_peer_close(stream: &mut std::os::unix::net::UnixStream, allow_reset: bool) {
        use std::io::{ErrorKind, Read};
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        let mut buf = [0u8; 1];
        loop {
            match stream.read(&mut buf) {
                Ok(0) => return,
                Err(e) if allow_reset && e.kind() == ErrorKind::ConnectionReset => return,
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "peer did not observe descriptor close within deadline: {e:?}"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                other => panic!("expected peer teardown after worker note release, got {other:?}"),
            }
        }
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
        wait_for_peer_close(&mut peer, false);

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
        wait_for_peer_close(&mut client, true);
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
        wait_for_peer_close(&mut peer1, false);
        assert_eq!(peer2.read(&mut [0u8; 1]).unwrap_err().kind(), ErrorKind::WouldBlock);

        worker_ended(note2);
        wait_for_peer_close(&mut peer2, false);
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
