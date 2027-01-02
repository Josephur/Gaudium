//! Asks for the full clock of the cores this process runs on.
//!
//! Beside a card the host works in short pieces: some tens of microseconds, then a wait of
//! milliseconds for the next step. A clock governor that follows the load (`schedutil`) takes such
//! a core for idle and lowers its clock, and the next piece takes two to three times as long. A
//! utilisation clamp (Linux 5.3) says that these threads want the full clock whenever they run. It
//! needs no rights, and it touches neither the machine's settings nor other processes. A kernel
//! without it refuses the call, and the engine runs as before.

/// Asks for this thread and for every thread and process it starts from now on. Returns whether
/// the kernel agreed.
pub fn ask() -> bool {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    return clamp::ask();
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    false
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod clamp {
    use std::ffi::c_long;

    const SYS_SCHED_SETATTR: c_long = 314;
    /// Keep the policy, keep its parameters, set the lower clamp.
    const ONLY_THE_CLAMP: u64 = 0x08 | 0x10 | 0x20;
    /// The top of the kernel's scale of a core's use.
    const FULL: u32 = 1024;

    unsafe extern "C" {
        fn syscall(number: c_long, ...) -> c_long;
    }

    /// `struct sched_attr` with the clamps (`linux/sched/types.h`).
    #[repr(C)]
    #[derive(Debug, Default, Clone, Copy, PartialEq)]
    struct SchedAttr {
        size: u32,
        policy: u32,
        flags: u64,
        nice: i32,
        priority: u32,
        runtime: u64,
        deadline: u64,
        period: u64,
        util_min: u32,
        util_max: u32,
    }

    const SIZE: u32 = std::mem::size_of::<SchedAttr>() as u32;

    // TODO(proof #1217): the call changes the lower clamp of the calling thread and nothing
    // else: not its policy, not its priority, not another process.
    #[allow(unsafe_code)]
    pub(super) fn ask() -> bool {
        let attr = SchedAttr { size: SIZE, flags: ONLY_THE_CLAMP, util_min: FULL, ..Default::default() };
        // SAFETY: `attr` is a whole `sched_attr` of the size it names, and the kernel only reads it.
        unsafe { syscall(SYS_SCHED_SETATTR, 0 as c_long, &attr as *const SchedAttr, 0 as c_long) == 0 }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::thread;

        #[allow(unsafe_code)]
        fn read() -> Option<SchedAttr> {
            const SYS_SCHED_GETATTR: c_long = 315;
            let mut attr = SchedAttr::default();
            // SAFETY: the kernel writes at most the `SIZE` bytes it is given.
            let got = unsafe { syscall(SYS_SCHED_GETATTR, 0 as c_long, &mut attr as *mut SchedAttr, SIZE as c_long, 0 as c_long) };
            (got == 0).then_some(attr)
        }

        #[test]
        fn a_later_thread_has_the_clamp_and_all_else_stays() {
            assert_eq!(SIZE, 56);
            // (a thread of its own: the clamp stays with the thread that asked)
            let (before, agreed, later) = thread::spawn(|| (read(), ask(), thread::spawn(read).join().unwrap())).join().unwrap();
            if let (Some(before), true, Some(later)) = (before, agreed, later) {
                assert_eq!(later, SchedAttr { util_min: FULL, ..before });
            }
        }
    }
}

/// Calling thread's CPU time in nanoseconds (`CLOCK_THREAD_CPUTIME_ID`), or 0 on error.
pub fn thread_cpu_ns() -> u64 {
    clock_ns(3) // CLOCK_THREAD_CPUTIME_ID
}

/// Nanoseconds on the host's monotonic clock, shared by processes on this host. Zero on error.
pub fn monotonic_ns() -> u64 {
    clock_ns(1) // CLOCK_MONOTONIC
}

#[allow(unsafe_code)]
fn clock_ns(clock: std::ffi::c_int) -> u64 {
    unsafe extern "C" {
        fn clock_gettime(clk: std::ffi::c_int, ts: *mut std::ffi::c_void) -> std::ffi::c_int;
    }
    let mut ts = [0i64; 2];
    // SAFETY: a timespec-sized output for the requested clock.
    if unsafe { clock_gettime(clock, ts.as_mut_ptr() as *mut std::ffi::c_void) } != 0 {
        return 0;
    }
    ts[0] as u64 * 1_000_000_000 + ts[1] as u64
}
