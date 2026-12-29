//! What ends the process in order when code compiled with OpenRattle panics (`rattle` or `openrattle-native`).
//!
//! A panic there does not unwind: it raises a signal on its thread, SIGILL for a panic, a bad index, an
//! overflow or a division by zero, SIGTRAP for a full stack or OOM, SIGABRT for a panic or abort of C/Rust
//! code below it. By default the process then dies at once, with work on the card still running. Here the
//! handler parks that thread for good, so what it has lent out stays valid, and an ordinary thread asks the
//! process to stop as SIGTERM does: the owner of the card finishes its step, drains and closes.
//!
//! The process then ends with [`EXIT_CODE`] if all of that went well, and with [`EXIT_NOT_IN_ORDER`] if anything
//! did not: the way out failed or took longer than [`LIMIT`], or a card's close failed or was not confirmed. It never
//! ends while it may still have a card ([`may_have_a_card`]), however long that takes: it stays, and says why.
//! A second panic inside the guard watcher or exit handler itself ends the process immediately with
//! [`EXIT_NOT_IN_ORDER`] instead of parking or looping forever.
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

/// Shared state between the signal handler (`park` / `gaudium_panic_park`) and the guard thread.
/// `hit` is written last on the first panic. Layout matches `panic_park_x86_64.S`.
const MAX_PARKED: usize = 64;

#[repr(C)]
struct ParkState {
    taken: AtomicI32,
    thread: AtomicI32,
    own: AtomicI32,
    hit: AtomicI32,
    bell: AtomicI32,
    watcher_tid: AtomicI32,
    leaving_tid: AtomicI32,
    parked_len: AtomicI32,
    parked_tids: [AtomicI32; MAX_PARKED],
}

// TODO(rusty-bends-overhaul): ParkState size, alignment and field offsets match panic_park_x86_64.S.
const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<ParkState>() == 32 + MAX_PARKED * 4);
    assert!(align_of::<ParkState>() == 4);
    assert!(offset_of!(ParkState, taken) == 0);
    assert!(offset_of!(ParkState, thread) == 4);
    assert!(offset_of!(ParkState, own) == 8);
    assert!(offset_of!(ParkState, hit) == 12);
    assert!(offset_of!(ParkState, bell) == 16);
    assert!(offset_of!(ParkState, watcher_tid) == 20);
    assert!(offset_of!(ParkState, leaving_tid) == 24);
    assert!(offset_of!(ParkState, parked_len) == 28);
    assert!(offset_of!(ParkState, parked_tids) == 32);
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
    parked_len: AtomicI32::new(0),
    parked_tids: [const { AtomicI32::new(0) }; MAX_PARKED],
};

/// The guard has asked for the stop.
static ASKED: AtomicBool = AtomicBool::new(false);
/// The cards that were [`opening`] and have no confirmed close.
static OPEN: AtomicUsize = AtomicUsize::new(0);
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

/// Test-only fault injection for exercising a second panic inside `watch` (1) or `leave` (2).
#[cfg(any(test, feature = "test-support"))]
static INJECT_HANDLER_PANIC: AtomicU8 = AtomicU8::new(0);
#[cfg(any(test, feature = "test-support"))]
const INJECT_WATCH: u8 = 1;
#[cfg(any(test, feature = "test-support"))]
const INJECT_LEAVE: u8 = 2;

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

#[cfg(feature = "openrattle-native")]
unsafe extern "C" {
    fn gaudium_panic_arm(state: *mut ParkState) -> usize;
}

unsafe extern "C" {
    fn sigaction(signal: i32, new: *const Action, old: *mut Action) -> i32;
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
    /// Of the sender, when a process sent it.
    pid: i32,
}

/// Whether this process sent the signal to itself.
// TODO(rusty-bends-overhaul): a signal from another process or from the terminal never counts as the guard's own.
#[cfg(not(feature = "openrattle-native"))]
#[allow(unsafe_code)]
pub(crate) fn is_own(info: *const Info) -> bool {
    // SAFETY: the kernel gives every handler with SA_SIGINFO a whole `siginfo_t`. `getpid` may be called there.
    !info.is_null() && unsafe { (*info).code <= 0 && (*info).pid == getpid() }
}

// TODO(rusty-bends-overhaul): a thread that enters never leaves, only the first one is reported,
// and a second panic inside the guard watcher or exit handler terminates immediately with EXIT_NOT_IN_ORDER.
#[cfg(not(feature = "openrattle-native"))]
#[allow(unsafe_code)]
extern "C" fn park(signal: i32, info: *const Info, _: *mut c_void) {
    // SAFETY: atomics and async-signal-safe calls only. `info`: as in `is_own`.
    unsafe {
        let tid = gettid();
        let watcher = STATE.watcher_tid.load(SeqCst);
        let leaving = STATE.leaving_tid.load(SeqCst);
        if (watcher > 0 && tid == watcher) || (leaving > 0 && tid == leaving) {
            const MSG: &[u8] = b"\ngaudium: NOT IN ORDER: a second panic inside the panic guard ends this process\n";
            const POLLOUT: i16 = 4;
            let mut p = PollFd { fd: 2, events: POLLOUT, revents: 0 };
            if poll(&mut p, 1, 200) == 1 && p.revents & POLLOUT != 0 {
                write(2, MSG.as_ptr().cast(), MSG.len());
            }
            _exit(EXIT_NOT_IN_ORDER);
        }
        if STATE.taken.swap(1, SeqCst) == 0 {
            STATE.thread.store(tid, SeqCst);
            // a code above zero is a fault that the kernel found in what the thread itself did
            let own = is_own(info) || (!info.is_null() && (*info).code > 0);
            STATE.own.store(i32::from(own), SeqCst);
            STATE.hit.store(signal, SeqCst);
            let bell = STATE.bell.load(SeqCst);
            if bell >= 0 {
                write(bell, [1u8].as_ptr().cast(), 1);
            }
        }
        let idx = STATE.parked_len.fetch_add(1, SeqCst);
        if (0..MAX_PARKED as i32).contains(&idx) {
            STATE.parked_tids[idx as usize].store(tid, SeqCst);
        }
        loop {
            pause();
        }
    }
}

/// Starts the guard's thread once and sets the handlers. Call before any code compiled with OpenRattle runs.
// TODO(rusty-bends-overhaul): `watcher_tid` and `bell` are published before signal handlers are installed.
#[allow(unsafe_code)]
pub fn install() -> Result<(), String> {
    static STARTED: OnceLock<Result<(), String>> = OnceLock::new();
    STARTED
        .get_or_init(|| {
            let mut ends = [0i32; 2];
            // SAFETY: `ends` has room for two descriptors; `leave` is a function of the program.
            if unsafe { pipe2(ends.as_mut_ptr(), O_CLOEXEC) } != 0 || unsafe { on_exit(leave, std::ptr::null_mut()) } != 0 {
                return Err(format!("panic guard: {}", crate::c_error::last()));
            }
            let bell = ends[0];
            std::thread::Builder::new().name("panic-guard".into()).spawn(move || watch(bell)).map_err(|e| format!("panic guard: {e}"))?;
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
    // every signal stays blocked in a parked thread, so a stop request goes to a thread that can act on it
    set_raw(SIGNALS, handler, Action { handler: 0, mask: [!0; 16], flags: SA_ONSTACK | SA_SIGINFO, restorer: 0 });
}

#[cfg(not(feature = "openrattle-native"))]
type Handler = extern "C" fn(i32, *const Info, *mut c_void);

/// As `signal` sets a handler, but this one learns who sent the signal.
#[cfg(not(feature = "openrattle-native"))]
pub(crate) fn set_stop_handlers(signals: [i32; 2], handler: Handler) {
    set_raw(signals, handler as usize, Action { handler: 0, mask: [0; 16], flags: SA_RESTART | SA_SIGINFO, restorer: 0 });
}

/// Sets a raw C/assembly SA_SIGINFO handler address for the stop signals.
#[cfg(feature = "openrattle-native")]
pub(crate) fn set_raw_stop_handlers(signals: [i32; 2], handler: usize) {
    set_raw(signals, handler, Action { handler: 0, mask: [0; 16], flags: SA_RESTART | SA_SIGINFO, restorer: 0 });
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
pub fn is_parked(tid: i32) -> bool {
    if tid <= 0 {
        return false;
    }
    let n = (STATE.parked_len.load(SeqCst).max(0) as usize).min(MAX_PARKED);
    STATE.parked_tids[..n].iter().any(|slot| slot.load(SeqCst) == tid)
}

/// Lock-free scoped-thread tracker for native OpenRattle: behaves like `std::thread::scope`,
/// except that a spawned thread permanently parked by `gaudium_panic_park` counts as quiescent
/// once `is_parked(tid)` is true, so the owning thread can finish draining and closing its card
/// without deadlocking on `join` and without freeing borrowed state while any live thread runs.
// TODO(rusty-bends-overhaul): `wait_slots` and `wait_all` return only once every tracked thread
// has either finished its closure (dropping all borrowed references) or entered `gaudium_panic_park`
// with all signals blocked (`is_parked(tid) == true`).
#[cfg(feature = "openrattle-native")]
pub struct ParkTracker {
    slots: [ParkSlot; PARK_TRACKER_CAP],
}

#[cfg(feature = "openrattle-native")]
const PARK_TRACKER_CAP: usize = 320;
#[cfg(feature = "openrattle-native")]
const SLOT_FREE: u8 = 0;
#[cfg(feature = "openrattle-native")]
const SLOT_STARTING: u8 = 1;
#[cfg(feature = "openrattle-native")]
const SLOT_RUNNING: u8 = 2;
#[cfg(feature = "openrattle-native")]
const SLOT_DONE: u8 = 3;
#[cfg(feature = "openrattle-native")]
const SLOT_PARKED: u8 = 4;

#[cfg(feature = "openrattle-native")]
struct ParkSlot {
    state: AtomicU8,
    tid: AtomicI32,
}

#[cfg(feature = "openrattle-native")]
struct ErasedTask {
    data: *mut c_void,
    call: unsafe fn(*mut c_void),
    drop_fn: unsafe fn(*mut c_void),
}

// SAFETY: `ErasedTask` is constructed only from `F: FnOnce() + Send`.
#[cfg(feature = "openrattle-native")]
unsafe impl Send for ErasedTask {}

#[cfg(feature = "openrattle-native")]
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

#[cfg(feature = "openrattle-native")]
impl Drop for ErasedTask {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        if !self.data.is_null() {
            let data = self.data;
            self.data = std::ptr::null_mut();
            // SAFETY: `run` did not execute (e.g. thread spawn failed), so reclaim `Box<F>` once.
            unsafe { (self.drop_fn)(data) };
        }
    }
}

#[cfg(feature = "openrattle-native")]
impl ParkTracker {
    pub fn new() -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            slots: [const { ParkSlot { state: AtomicU8::new(SLOT_FREE), tid: AtomicI32::new(0) } }; PARK_TRACKER_CAP],
        })
    }

    /// Spawns a scoped closure `f` tracked in a free slot of `self`.
    ///
    /// # Safety
    /// The caller must ensure `wait_slots` (covering the returned slot index) or `wait_all`
    /// completes before any reference borrowed by `'env` becomes invalid.
    #[allow(unsafe_code)]
    pub unsafe fn spawn<'env, F>(self: &std::sync::Arc<Self>, f: F) -> std::io::Result<usize>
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
        let idx = self
            .slots
            .iter()
            .position(|s| s.state.compare_exchange(SLOT_FREE, SLOT_STARTING, SeqCst, SeqCst).is_ok())
            .ok_or_else(|| std::io::Error::other("panic-guard park tracker slots exhausted"))?;
        self.slots[idx].tid.store(0, SeqCst);
        let erased = ErasedTask {
            data: Box::into_raw(Box::new(f)).cast::<c_void>(),
            call: run::<F>,
            drop_fn: drop_only::<F>,
        };
        let tracker = std::sync::Arc::clone(self);
        match std::thread::Builder::new().spawn(move || {
            let slot = &tracker.slots[idx];
            slot.tid.store(current_tid(), SeqCst);
            slot.state.store(SLOT_RUNNING, SeqCst);
            erased.run();
            slot.state.store(SLOT_DONE, SeqCst);
        }) {
            Ok(_) => Ok(idx),
            Err(e) => {
                self.slots[idx].state.store(SLOT_FREE, SeqCst);
                Err(e)
            }
        }
    }

    /// Waits until every slot in `indices` has either exited cleanly (`SLOT_DONE`, releasing the
    /// slot back to `SLOT_FREE`) or is confirmed permanently parked (`is_parked(tid)`).
    /// Returns `true` if any slot in `indices` was parked by a panic.
    pub fn wait_slots(&self, indices: &[usize]) -> bool {
        let mut any_parked = false;
        loop {
            let mut pending = false;
            for &idx in indices {
                let slot = &self.slots[idx];
                match slot.state.load(SeqCst) {
                    SLOT_FREE => {}
                    SLOT_PARKED => any_parked = true,
                    SLOT_DONE => {
                        slot.tid.store(0, SeqCst);
                        slot.state.store(SLOT_FREE, SeqCst);
                    }
                    SLOT_RUNNING => {
                        let tid = slot.tid.load(SeqCst);
                        if is_parked(tid) {
                            slot.state.store(SLOT_PARKED, SeqCst);
                            any_parked = true;
                        } else {
                            pending = true;
                        }
                    }
                    _ => pending = true,
                }
            }
            if !pending {
                return any_parked;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Waits until every slot ever started on this tracker has either exited cleanly or is
    /// confirmed permanently parked (`is_parked(tid)`). Returns `true` if any thread was parked.
    pub fn wait_all(&self) -> bool {
        let mut any_parked = false;
        loop {
            let mut pending = false;
            for slot in &self.slots {
                match slot.state.load(SeqCst) {
                    SLOT_FREE => {}
                    SLOT_PARKED => any_parked = true,
                    SLOT_DONE => {
                        slot.tid.store(0, SeqCst);
                        slot.state.store(SLOT_FREE, SeqCst);
                    }
                    SLOT_RUNNING => {
                        let tid = slot.tid.load(SeqCst);
                        if is_parked(tid) {
                            slot.state.store(SLOT_PARKED, SeqCst);
                            any_parked = true;
                        } else {
                            pending = true;
                        }
                    }
                    _ => pending = true,
                }
            }
            if !pending {
                return any_parked;
            }
            std::thread::sleep(Duration::from_millis(1));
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
#[cfg(all(feature = "openrattle-native", not(feature = "rattle")))]
pub(crate) fn before_a_card() -> Result<(), String> {
    CARD_TAKEN.fetch_add(1, SeqCst);
    if hit().is_some() {
        CARD_TAKEN.fetch_sub(1, SeqCst);
        return Err("a panic ends this process: it takes no card".into());
    }
    Ok(())
}

/// For host tests only: forces a second panic inside the panic-guard watcher thread once a first panic arrives.
#[cfg(any(test, feature = "test-support"))]
pub fn panic_in_handler_for_test() {
    INJECT_HANDLER_PANIC.store(INJECT_WATCH, SeqCst);
}

/// For host tests only: forces a second panic inside the `on_exit` (`leave`) handler behind a panic.
#[cfg(any(test, feature = "test-support"))]
pub fn panic_in_leave_for_test() {
    INJECT_HANDLER_PANIC.store(INJECT_LEAVE, SeqCst);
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
#[allow(unsafe_code)]
pub fn before_the_end(code: i32) -> i32 {
    if hit().is_none() {
        return code;
    }
    // SAFETY: `gettid` takes no arguments; marks this thread so a second panic inside teardown terminates.
    STATE.leaving_tid.store(unsafe { gettid() }, SeqCst);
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
    // SAFETY: `gettid` takes no arguments; marks this thread so a second panic inside `leave` terminates.
    STATE.leaving_tid.store(unsafe { gettid() }, SeqCst);
    #[cfg(any(test, feature = "test-support"))]
    if INJECT_HANDLER_PANIC.load(SeqCst) == INJECT_LEAVE {
        trigger_injected_handler_panic("panic_guard::leave");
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

fn card_taken() -> bool {
    #[cfg(feature = "rattle")]
    if crate::both::closed() {
        return true;
    }
    CARD_TAKEN.load(SeqCst) > 0 || OPEN.load(SeqCst) > 0
}

/// Why waiting for the program's own way out is for nothing. Only in a process that has taken no card, and takes none any
/// more: `before_a_card` refuses behind a panic.
// TODO(rusty-bends-overhaul): Some only where no thread of this process has a card or is about to open one.
#[allow(unsafe_code)]
fn no_way_out() -> Option<&'static str> {
    if card_taken() {
        return None;
    }
    if WORKER.load(SeqCst) {
        return Some("a worker that has taken no card ends at once");
    }
    // SAFETY: no arguments.
    (STATE.thread.load(SeqCst) == unsafe { getpid() }).then_some("the parked thread is the program's first, which nobody else can end in order")
}

/// The guard's thread. Behind the panic it takes no lock and no memory, since the parked thread may hold either.
// TODO(rusty-bends-overhaul): it ends the process only when no card can be open, and never with EXIT_CODE.
#[allow(unsafe_code)]
fn watch(bell: i32) {
    // SAFETY: `gettid` takes no arguments; recorded before waiting on `bell` so `install` sees it.
    STATE.watcher_tid.store(unsafe { gettid() }, SeqCst);
    let mut byte = [0u8; 1];
    // SAFETY: one byte into a buffer of one.
    while unsafe { read(bell, byte.as_mut_ptr().cast(), 1) } != 1 {}
    #[cfg(any(test, feature = "test-support"))]
    if INJECT_HANDLER_PANIC.load(SeqCst) == INJECT_WATCH {
        trigger_injected_handler_panic("panic_guard::watch");
    }
    ASKED.store(true, SeqCst);
    crate::signals::ask_for_stop();
    if WORKER.load(SeqCst) {
        // the owner of the card may wait for the next request, which no signal ends. As if the server had gone it
        // drains and closes now; what it still has to say reaches the server.
        // TODO(rusty-bends-overhaul): behind a panic a worker reads no request any more.
        const READING: i32 = 0;
        let fd = WORKER_FD.load(SeqCst);
        if fd >= 0 {
            shutdown_of(fd, READING);
        }
    }
    let mut line = Line::default();
    line.text("\ngaudium: a panic (").text(match STATE.hit.load(SeqCst) {
        SIGILL => "SIGILL: panic, index, overflow or division",
        SIGTRAP => "SIGTRAP: the stack is full",
        _ => "SIGABRT: abort",
    });
    line.text(") on thread ").number(STATE.thread.load(SeqCst) as usize).text(". That thread stays parked; the process stops in order.\n").say();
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
