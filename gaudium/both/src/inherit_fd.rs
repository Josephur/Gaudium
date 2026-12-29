//! A descriptor that one started program keeps, under the Rust library's `Command`. The native backend has the same
//! method with the same rules.
use crate::c_error::last;
use std::os::unix::process::CommandExt;
use std::process::Command;

const F_SETFD: i32 = 2;

unsafe extern "C" {
    fn fcntl(fd: i32, cmd: i32, arg: i32) -> i32;
}

pub trait InheritFd {
    /// The next program started keeps `fd` under its number. No other program gets it.
    ///
    /// # Safety
    /// The descriptor must name the same open file until the start returns.
    // TODO(rusty-bends-overhaul): no program starts without a descriptor it was to keep.
    unsafe fn inherit_fd(&mut self, fd: i32);
}

impl InheritFd for Command {
    unsafe fn inherit_fd(&mut self, fd: i32) {
        // SAFETY: `fcntl` may be called between fork and exec, and changes the child's descriptor alone.
        unsafe {
            self.pre_exec(move || if fcntl(fd, F_SETFD, 0) < 0 { Err(last()) } else { Ok(()) });
        }
    }
}
