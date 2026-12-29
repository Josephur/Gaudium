//! The Linux x86-64 process boundary. Launches go directly through `clone3`
//! (`CLONE_VM | CLONE_VFORK | CLONE_PIDFD | CLONE_CLEAR_SIGHAND`), with an
//! atomic fallback to legacy `clone` (`CLONE_VM | CLONE_VFORK | CLONE_PIDFD |
//! SIGCHLD`) plus child-side caught-handler reset when `clone3` returns
//! `ENOSYS`, `EINVAL` (Linux 5.4), or `EPERM`. Both paths return the child PID
//! and its `O_CLOEXEC` process descriptor atomically without glibc `pidfd_spawn`
//! descriptor leaks on failed execve.
use super::bad_input;
use crate::c_error::last as errno;
use std::ffi::{c_char, CString};
use std::fs::File;
use std::io;
use std::mem::MaybeUninit;
use std::os::fd::{AsRawFd, FromRawFd};
use std::ptr;

const FLAG_SEARCH: u32 = 1;
const FLAG_WAITER: u32 = 2;

/// Layout shared with `gaudium_linux_spawn` in `spawn_x86_64.S`.
#[repr(C)]
struct SpawnPlan {
    candidates: *const *const c_char,
    candidate_count: usize,
    argv: *const *const c_char,
    envp: *const *const c_char,
    pass: *const i32,
    pass_len: usize,
    stack: *mut u8,
    stack_size: usize,
    dev_null: *const c_char,
    stdio: [i32; 3],
    cloexec: [i32; 3],
    flags: u32,
    pidfd: i32,
    child_err: i32,
    _pad: i32,
}

// TODO(rusty-bends-overhaul): SpawnPlan size, alignment and field offsets match spawn_x86_64.S.
const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<SpawnPlan>() == 112);
    assert!(align_of::<SpawnPlan>() == 8);
    assert!(offset_of!(SpawnPlan, candidates) == 0);
    assert!(offset_of!(SpawnPlan, candidate_count) == 8);
    assert!(offset_of!(SpawnPlan, argv) == 16);
    assert!(offset_of!(SpawnPlan, envp) == 24);
    assert!(offset_of!(SpawnPlan, pass) == 32);
    assert!(offset_of!(SpawnPlan, pass_len) == 40);
    assert!(offset_of!(SpawnPlan, stack) == 48);
    assert!(offset_of!(SpawnPlan, stack_size) == 56);
    assert!(offset_of!(SpawnPlan, dev_null) == 64);
    assert!(offset_of!(SpawnPlan, stdio) == 72);
    assert!(offset_of!(SpawnPlan, cloexec) == 84);
    assert!(offset_of!(SpawnPlan, flags) == 96);
    assert!(offset_of!(SpawnPlan, pidfd) == 100);
    assert!(offset_of!(SpawnPlan, child_err) == 104);
    assert!(offset_of!(SpawnPlan, _pad) == 108);
};

#[repr(C, align(16))]
struct ChildStack(MaybeUninit<[u8; 4096]>);

unsafe extern "C" {
    fn gaudium_linux_spawn(plan: *mut SpawnPlan) -> i64;
    fn syscall(number: i64, ...) -> i64;
    fn fcntl(fd: i32, command: i32, ...) -> i32;
    fn write(fd: i32, bytes: *const u8, len: usize) -> isize;
    fn waitid(kind: i32, id: u32, info: *mut [i32; 32], flags: i32) -> i32;
    fn poll(fds: *mut PollFd, count: usize, timeout: i32) -> i32;
    fn getppid() -> i32;
    fn prctl(option: i32, ...) -> i32;
    fn execvp(path: *const c_char, argv: *const *const c_char) -> i32;
}

fn pointers(words: &[CString]) -> Vec<*const c_char> {
    let mut result = Vec::with_capacity(words.len() + 1);
    for word in words {
        result.push(word.as_ptr());
    }
    result.push(ptr::null());
    result
}

/// The source of a descriptor action must survive earlier actions on
/// stdin, stdout and stderr even if those slots started out vacant.
pub(super) fn above_stdio(fd: i32) -> io::Result<File> {
    const F_DUPFD_CLOEXEC: i32 = 1030;
    // SAFETY: fcntl creates a new close-on-exec descriptor, owned here.
    let copy = unsafe { fcntl(fd, F_DUPFD_CLOEXEC, 3i32) };
    if copy < 0 {
        return Err(errno());
    }
    Ok(unsafe { File::from_raw_fd(copy) })
}

fn candidate_paths(
    args: &[CString],
    vars: &[CString],
    waiter: bool,
) -> io::Result<(Vec<CString>, bool)> {
    if waiter {
        return Ok((vec![CString::new("/proc/self/exe").unwrap()], false));
    }
    let file = args[0].as_bytes();
    if file.is_empty() || file.contains(&b'/') {
        return Ok((vec![args[0].clone()], false));
    }
    // Search the child's PATH, never the parent's, and avoid any racy access() pre-check.
    let path = vars
        .iter()
        .find_map(|v| v.as_bytes().strip_prefix(b"PATH="))
        .unwrap_or(b"/bin:/usr/bin");
    let mut candidates = Vec::new();
    for dir in path.split(|&b| b == b':') {
        let mut target = Vec::with_capacity(dir.len() + 1 + file.len());
        target.extend_from_slice(dir);
        if !dir.is_empty() {
            target.push(b'/');
        }
        target.extend_from_slice(file);
        candidates.push(CString::new(target).map_err(|_| bad_input())?);
    }
    Ok((candidates, true))
}

// TODO(rusty-bends-overhaul): every descriptor action and candidate path is validated before clone3,
// every pidfd installed by clone3 is owned and closed on failure, and no failed child remains unreaped.
pub(super) fn start(
    args: &[CString],
    vars: &[CString],
    stdio: &[i32; 3],
    pass: &[i32],
    waiter: bool,
) -> io::Result<(File, i32)> {
    if args.is_empty() {
        return Err(bad_input());
    }
    // Validate every stdio and pass entry before creating any descriptor copies or child process.
    // TODO(rusty-bends-overhaul): descriptor remapping is child-only and no source aliases a target.
    for &fd in stdio {
        if fd < -2 {
            return Err(bad_input());
        }
    }
    for &fd in pass {
        if fd < 0 || (fd < 3 && stdio[fd as usize] != -1) {
            return Err(bad_input());
        }
    }
    let orig_stdio = *stdio;
    // Mark every original owned stdio source FD_CLOEXEC in the child unless
    // that descriptor slot is itself a redirected stdio target (0..3). Runs
    // before `pass` so an explicit `inherit_fd()` grant still survives exec.
    // TODO(rusty-bends-overhaul): no ungranted owned stdio source survives exec at its original fd.
    let mut cloexec = [-1i32; 3];
    for (i, &orig) in orig_stdio.iter().enumerate() {
        if orig >= 3 || ((0..3).contains(&orig) && orig_stdio[orig as usize] == -1) {
            cloexec[i] = orig;
        }
    }
    let mut stdio = orig_stdio;
    let mut copies = Vec::new();
    for source in &mut stdio {
        if (0..3).contains(source) {
            let file = above_stdio(*source)?;
            *source = file.as_raw_fd();
            copies.push(file);
        }
    }
    let (candidate_strings, search) = candidate_paths(args, vars, waiter)?;
    let candidate_ptrs: Vec<*const c_char> = candidate_strings.iter().map(|s| s.as_ptr()).collect();
    let argv = pointers(args);
    let env = pointers(vars);
    let mut stack = ChildStack(MaybeUninit::uninit());
    let mut flags = 0u32;
    if search {
        flags |= FLAG_SEARCH;
    }
    if waiter {
        flags |= FLAG_WAITER;
    }
    let mut plan = SpawnPlan {
        candidates: candidate_ptrs.as_ptr(),
        candidate_count: candidate_ptrs.len(),
        argv: argv.as_ptr(),
        envp: env.as_ptr(),
        pass: pass.as_ptr(),
        pass_len: pass.len(),
        stack: stack.0.as_mut_ptr() as *mut u8,
        stack_size: std::mem::size_of::<ChildStack>(),
        dev_null: c"/dev/null".as_ptr(),
        stdio,
        cloexec,
        flags,
        pidfd: -1,
        child_err: 0,
        _pad: 0,
    };
    // SAFETY: all slices, strings, descriptor copies and child stack stay live
    // and pinned on this thread while CLONE_VFORK suspends it.
    let pid = unsafe { gaudium_linux_spawn(&mut plan) };
    drop(copies);
    if pid < 0 {
        return Err(io::Error::from_raw_os_error((-pid) as i32));
    }
    if pid == 0 || pid > i32::MAX as i64 || plan.pidfd < 0 {
        if plan.pidfd >= 0 {
            // SAFETY: clone3 succeeded and installed this close-on-exec pidfd.
            let handle = unsafe { File::from_raw_fd(plan.pidfd) };
            let _ = reap(&handle, true);
        }
        return Err(io::Error::from_raw_os_error(5));
    }
    // SAFETY: a successful clone3 with CLONE_PIDFD stores one new close-on-exec
    // descriptor in plan.pidfd. Take ownership immediately so no exit leaks it.
    let handle = unsafe { File::from_raw_fd(plan.pidfd) };
    if plan.child_err != 0 {
        // The failed child exited with 127. Reap it by pidfd before closing the
        // handle so no zombie and no descriptor remain. Ignore ECHILD if the
        // parent has SIGCHLD ignored and the kernel already auto-reaped it.
        let _ = reap(&handle, true);
        return Err(io::Error::from_raw_os_error(plan.child_err));
    }
    Ok((handle, pid as i32))
}

pub(super) const ESRCH: i32 = 3;
pub(super) const ECHILD: i32 = 10;
pub(super) const SIGKILL: i32 = 9;
pub(super) const SIGTERM: i32 = 15;

/// A signal through the handle reaches the child of this launch or nobody.
/// A recycled numeric PID cannot redirect it to a new owner. ESRCH: the
/// child has been reaped.
pub(super) fn signal(handle: &File, signal: i32) -> io::Result<()> {
    const PIDFD_SEND_SIGNAL: i64 = 424;
    // SAFETY: an owned pidfd, a signal number, no siginfo and no flags.
    if unsafe { syscall(PIDFD_SEND_SIGNAL, handle.as_raw_fd(), signal, 0usize, 0u32) } == 0 {
        Ok(())
    } else {
        Err(errno())
    }
}

/// The wait status of the child behind the handle, in the form of waitpid.
/// ECHILD: it is no child of this process any more.
pub(super) fn reap(handle: &File, block: bool) -> io::Result<Option<i32>> {
    const P_PIDFD: i32 = 3;
    const WNOHANG: i32 = 1;
    const WEXITED: i32 = 4;
    loop {
        // siginfo_t: si_code is word 2, si_pid word 4 and si_status word 6.
        let mut info = [0i32; 32];
        let flags = if block { WEXITED } else { WEXITED | WNOHANG };
        // SAFETY: an owned pidfd and writable storage of siginfo_t's size.
        if unsafe { waitid(P_PIDFD, handle.as_raw_fd() as u32, &mut info, flags) } == 0 {
            let status = info[6];
            return match (info[4], info[2]) {
                (0, _) => Ok(None),
                (_, 1) => Ok(Some((status & 255) << 8)), // CLD_EXITED
                (_, 2) => Ok(Some(status & 127)),        // CLD_KILLED
                (_, 3) => Ok(Some(status & 127 | 128)),  // CLD_DUMPED
                _ => Err(io::Error::from_raw_os_error(5)),
            };
        }
        let e = errno();
        if e.raw_os_error() != Some(4) {
            return Err(e);
        }
    }
}

#[repr(C)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

/// Drain both streams concurrently. Closing a full stderr pipe while waiting
/// on stdout could prevent the child from ever writing its result.
pub(super) fn capture(mut pipes: [Option<io::PipeReader>; 2]) -> io::Result<[Vec<u8>; 2]> {
    use std::io::Read;

    // TODO(rusty-bends-overhaul): each helper report is bounded independently.
    const MAX_BYTES: usize = 16 * 1024 * 1024;
    let mut results = [Vec::new(), Vec::new()];
    let poll_fd = |pipe: &Option<io::PipeReader>| PollFd {
        fd: pipe.as_ref().map_or(-1, |p| p.as_raw_fd()),
        events: 1,
        revents: 0,
    };
    let mut ready = [poll_fd(&pipes[0]), poll_fd(&pipes[1])];
    let mut buf = [0u8; 8192];
    while ready[0].fd >= 0 || ready[1].fd >= 0 {
        // SAFETY: both entries are initialized and backed by owned pipes or disabled.
        if unsafe { poll(ready.as_mut_ptr(), 2, -1) } < 0 {
            let e = errno();
            if e.raw_os_error() == Some(4) {
                continue;
            }
            return Err(e);
        }
        for i in 0..2 {
            if ready[i].revents == 0 {
                continue;
            }
            let reader = pipes[i].as_mut().ok_or_else(bad_input)?;
            let n = match reader.read(&mut buf) {
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            };
            if n == 0 {
                ready[i].fd = -1;
                drop(pipes[i].take());
            } else {
                if n > MAX_BYTES - results[i].len() {
                    return Err(io::Error::from_raw_os_error(27));
                }
                results[i].extend_from_slice(&buf[..n]);
            }
        }
    }
    Ok(results)
}

/// Write one status word to the launching thread. A successful exec
/// closes this pipe. Any returning exec instead sends a second word.
fn report(fd: i32, code: i32) -> bool {
    let bytes = code.to_le_bytes();
    loop {
        // SAFETY: the four bytes are live. The kernel validates the fd.
        let n = unsafe { write(fd, bytes.as_ptr(), bytes.len()) };
        if n >= 0 || errno().raw_os_error() != Some(4) {
            return n == 4;
        }
    }
}

pub(super) fn exec_waiter(parent: i32, fd: i32, args: &[CString]) {
    const PR_SET_PDEATHSIG: i32 = 1;
    const SIGTERM: usize = 15;
    const F_SETFD: i32 = 2;
    const FD_CLOEXEC: i32 = 1;
    let argv = pointers(args);
    // TODO(rusty-bends-overhaul): the starter waits until the stop is armed and the exec closes the pipe.
    // SAFETY: Linux scalar arguments. The explicit parent check covers
    // process death before prctl. The pipe keeps the initiating thread
    // alive through the handoff even if other threads outlive that one.
    unsafe {
        if fcntl(fd, F_SETFD, FD_CLOEXEC) != 0
            || prctl(PR_SET_PDEATHSIG, SIGTERM, 0usize, 0usize, 0usize) != 0
        {
            report(fd, errno().raw_os_error().unwrap_or(5));
        } else if getppid() != parent {
            report(fd, 3);
        } else if report(fd, 0) {
            execvp(args[0].as_ptr(), argv.as_ptr());
            report(fd, errno().raw_os_error().unwrap_or(5));
        }
    }
}
