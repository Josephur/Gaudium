//! The start of a waiter in the card's queue under the Rust library's `Command`. The native backend has the same
//! method with the same rules.
use crate::c_error::last;
use std::io::Error;
use std::os::unix::process::CommandExt;
use std::process::Command;

const SIGTERM: i32 = 15;

unsafe extern "C" {
    fn signal(sig: i32, handler: usize) -> usize;
    fn pthread_sigmask(how: i32, set: *const [u64; 16], old: *mut [u64; 16]) -> i32;
    fn prctl(option: i32, ...) -> i32;
    fn getppid() -> i32;
}

pub trait QueueWaiter {
    /// The child ends by SIGTERM, from its owner or from the kernel once the thread that starts it has died.
    fn queue_waiter(&mut self);
}

impl QueueWaiter for Command {
    fn queue_waiter(&mut self) {
        let owner = std::process::id() as i32;
        // SAFETY: `arm` only makes system calls that may be made between fork and exec, and touches only the child.
        unsafe { self.pre_exec(move || arm(owner)) };
    }
}

/// An ignored disposition and a blocked signal both outlive exec, and would keep the waiter in the queue for good.
/// Every other blocked signal stays as the starting thread has it.
// TODO(rusty-bends-overhaul): no waiter starts that SIGTERM does not end, or whose owner is already gone.
fn arm(owner: i32) -> Result<(), Error> {
    const SIG_DFL: usize = 0;
    const SIG_ERR: usize = usize::MAX;
    const SIG_UNBLOCK: i32 = 1;
    const PR_SET_PDEATHSIG: i32 = 1;
    const ESRCH: i32 = 3;
    let mut stop = [0u64; 16];
    stop[0] = 1 << (SIGTERM - 1);
    // SAFETY: integers, and a signal set of the C library's size. The default action comes first: this copy of the
    // owner still has its handler, which would take a signal that waits behind the mask.
    unsafe {
        if signal(SIGTERM, SIG_DFL) == SIG_ERR {
            return Err(last());
        }
        match pthread_sigmask(SIG_UNBLOCK, &stop, std::ptr::null_mut()) {
            0 => {}
            code => return Err(Error::from_raw_os_error(code)),
        }
        if prctl(PR_SET_PDEATHSIG, SIGTERM as usize, 0usize, 0usize, 0usize) != 0 {
            return Err(last());
        }
        // (an owner that died before the call above sends no signal)
        if getppid() != owner {
            return Err(Error::from_raw_os_error(ESRCH));
        }
    }
    Ok(())
}
