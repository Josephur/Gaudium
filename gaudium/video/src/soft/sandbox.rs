//! What a decoder process gives up before it reads its first byte of a file (Linux, x86-64).

use std::ffi::{c_int, c_long, c_ulong};
use std::io;
use std::os::fd::{AsRawFd, OwnedFd};

#[repr(C)]
struct Limit {
    now: u64,
    most: u64,
}

/// One instruction of a system call filter, and a whole one.
#[repr(C)]
struct Step {
    code: u16,
    yes: u8,
    no: u8,
    k: u32,
}
#[repr(C)]
struct Filter {
    len: u16,
    steps: *const Step,
}

unsafe extern "C" {
    fn syscall(number: c_long, ...) -> c_long;
    fn setrlimit(resource: c_int, limit: *const Limit) -> c_int;
    fn prctl(option: c_int, ...) -> c_int;
    fn getpriority(which: c_int, who: u32) -> c_int;
    fn setpriority(which: c_int, who: u32, priority: c_int) -> c_int;
    #[cfg(test)]
    fn fcntl(fd: c_int, command: c_int, ...) -> c_int;
}

fn done(r: i64) -> io::Result<()> {
    if r < 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
}

/// Closes every handle but the standard ones and `keep`.
pub(super) fn close_all_but(keep: &OwnedFd) -> io::Result<()> {
    const CLOSE_RANGE: c_long = 436;
    let keep = keep.as_raw_fd() as u32;
    for (from, to) in [(3, keep.wrapping_sub(1)), (keep + 1, u32::MAX)] {
        if from <= to {
            // SAFETY: nothing in this process, which has just started, uses another handle.
            done(unsafe { syscall(CLOSE_RANGE, from, to, 0u32) })?;
        }
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn keep_on_exec(f: &std::fs::File) -> io::Result<()> {
    // SAFETY: F_SETFD without FD_CLOEXEC on an open handle.
    done(unsafe { fcntl(f.as_raw_fd(), 2, 0) }.into())
}

/// The system calls that a decoder needs to compute, take memory, talk over its socket and end.
const ALLOWED: [u32; 17] = [
    0,   // read
    1,   // write
    11,  // munmap
    12,  // brk
    15,  // rt_sigreturn
    19,  // readv
    20,  // writev
    24,  // sched_yield
    25,  // mremap
    28,  // madvise
    44,  // sendto
    45,  // recvfrom
    60,  // exit
    202, // futex
    228, // clock_gettime
    231, // exit_group
    318, // getrandom
];
/// Allowed unless the memory shall hold program text.
const MEMORY: [u32; 2] = [9, 10]; // mmap, mprotect

// TODO(rusty-bends-overhaul): the filter ends in "allow" only for the calls named here.
fn filter() -> Vec<Step> {
    const LOAD: u16 = 0x20;
    const SAME: u16 = 0x15;
    const ANY_BIT: u16 = 0x45;
    const END: u16 = 0x06;
    const ALLOW: u32 = 0x7fff_0000;
    const KILL: u32 = 0x8000_0000;
    const X86_64: u32 = 0xc000_003e;
    let step = |code, k, yes, no| Step { code, yes, no, k };
    let mut f = vec![step(LOAD, 4, 0, 0), step(SAME, X86_64, 1, 0), step(END, KILL, 0, 0), step(LOAD, 0, 0, 0)];
    for n in ALLOWED {
        f.extend([step(SAME, n, 0, 1), step(END, ALLOW, 0, 0)]);
    }
    for n in MEMORY {
        // The third argument is the protection; 4 is "may be executed".
        f.extend([step(SAME, n, 0, 4), step(LOAD, 32, 0, 0), step(ANY_BIT, 4, 1, 0), step(END, ALLOW, 0, 0), step(END, KILL, 0, 0)]);
    }
    f.push(step(END, KILL, 0, 0));
    f
}

/// Gives up everything but `memory` bytes and a share of the processor. Fails closed: whoever gets an
/// error here must not go on.
pub(super) fn enter(memory: u64) -> io::Result<()> {
    // Numbers of the resources: processor seconds, file size, data, core file, open files.
    const LIMITS: [(c_int, u64); 5] = [(0, 150), (1, 0), (2, 0), (4, 0), (7, 0)];
    const SET_PDEATHSIG: c_int = 1;
    const SET_DUMPABLE: c_int = 4;
    const SET_SECCOMP: c_int = 22;
    const SET_NO_NEW_PRIVS: c_int = 38;
    let zero: c_ulong = 0;
    for (resource, most) in LIMITS {
        let most = if resource == 2 { memory } else { most };
        // SAFETY: the struct has the layout the call reads, and lives through it.
        done(unsafe { setrlimit(resource, &Limit { now: most, most }) }.into())?;
    }
    let steps = filter();
    let program = Filter { len: steps.len() as u16, steps: steps.as_ptr() };
    // SAFETY: plain numbers; the filter's memory lives through the call, and the kernel copies it.
    unsafe {
        // (a server that is lower already stays so: nobody may raise it)
        done(setpriority(0, 0, getpriority(0, 0).max(10)).into())?;
        done(prctl(SET_PDEATHSIG, 9 as c_ulong, zero, zero, zero).into())?;
        done(prctl(SET_DUMPABLE, zero, zero, zero, zero).into())?;
        done(prctl(SET_NO_NEW_PRIVS, 1 as c_ulong, zero, zero, zero).into())?;
        done(prctl(SET_SECCOMP, 2 as c_ulong, &program as *const Filter, zero, zero).into())
    }
}
