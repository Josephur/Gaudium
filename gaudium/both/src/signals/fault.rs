//! SIGILL and SIGABRT in a Cargo build, which has no panic guard.
//!
//! The runtime's logger takes both. On a thread of Rust its handler never returns: it waits for a lock that its own
//! first call holds. A program that aborts then stays, and one that somebody else signalled cannot join that thread
//! when it stops. Here a signal from outside asks for the same stop as SIGTERM, and the process ends with
//! [`FAULT_EXIT`]. What a thread did itself ends the process by that signal, as without the logger.
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

/// The exit code of a process that a fault signal from outside stopped. As `EXIT_CODE` of the panic guard.
pub const FAULT_EXIT: i32 = 70;

const SIGNALS: [i32; 2] = [4, 6];
const SIG_DFL: usize = 0;
const SA_SIGINFO: i32 = 0x4;
const SA_ONSTACK: i32 = 0x0800_0000;
const SA_RESTART: i32 = 0x1000_0000;

static ASKED: AtomicBool = AtomicBool::new(false);

/// The beginning of the kernel's `siginfo_t` on x86-64.
#[repr(C)]
struct Info {
    signal: i32,
    errno: i32,
    code: i32,
    _pad: i32,
    /// Of the sender, when a process sent it.
    pid: i32,
}

/// glibc's `struct sigaction` on x86-64.
#[repr(C)]
struct Action {
    handler: usize,
    mask: [u64; 16],
    flags: i32,
    restorer: usize,
}

unsafe extern "C" {
    fn sigaction(signal: i32, new: *const Action, old: *mut Action) -> i32;
    fn raise(signal: i32) -> i32;
    fn getpid() -> i32;
}

/// Whether a fault signal from outside asked this process to stop since the last `install`.
pub fn asked() -> bool {
    ASKED.load(Ordering::Relaxed)
}

pub(super) fn start() {
    ASKED.store(false, Ordering::Relaxed);
    take_back(true);
}

/// Takes the signals from whoever has them. Without `stops`, nobody in this process looks for a stop request, and
/// they end it as they do by default.
pub(super) fn take_back(stops: bool) {
    let handler = if stops { on_fault as extern "C" fn(i32, *const Info, *mut c_void) as usize } else { SIG_DFL };
    SIGNALS.into_iter().for_each(|signal| set(signal, handler));
}

#[allow(unsafe_code)]
fn set(signal: i32, handler: usize) {
    let flags = if handler == SIG_DFL { 0 } else { SA_SIGINFO | SA_ONSTACK | SA_RESTART };
    let new = Action { handler, mask: [0; 16], flags, restorer: 0 };
    // SAFETY: `new` outlives the call. The handler is the default or takes what SA_SIGINFO gives it. May be called
    // in a signal handler.
    unsafe { sigaction(signal, &new, std::ptr::null_mut()) };
}

// TODO(rusty-bends-overhaul): only a signal from another process is taken for a stop request. No thread goes on
// behind a fault or an abort of its own, and none waits here.
#[allow(unsafe_code)]
extern "C" fn on_fault(signal: i32, info: *const Info, _: *mut c_void) {
    // SAFETY: the kernel gives a handler with SA_SIGINFO a whole `siginfo_t`. `getpid` and `raise` may be called
    // in a signal handler.
    unsafe {
        let sent = (*info).code <= 0;
        if sent && (*info).pid != getpid() {
            ASKED.store(true, Ordering::Relaxed);
            super::on_term_signal(signal);
            return;
        }
        // behind the return a fault comes again, and what was raised is delivered
        set(signal, SIG_DFL);
        if sent {
            raise(signal);
        }
    }
}
