//! The Linux x86-64 libc boundary. The spawn functions return errors directly,
//! while syscall, waitid and the signal-set functions use libc's thread-local
//! errno.
use super::bad_input;
use crate::c_error::last as errno;
use std::ffi::{c_char, CString};
use std::fs::File;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd};
use std::ptr;

// The native build checks size and alignment against the host's spawn.h and
// signal.h. The contents are opaque and only libc reads or writes them.
#[repr(C)]
struct Storage([u64; 64]);

unsafe extern "C" {
    fn posix_spawn_file_actions_init(p: *mut Storage) -> i32;
    fn posix_spawn_file_actions_destroy(p: *mut Storage) -> i32;
    fn posix_spawn_file_actions_adddup2(p: *mut Storage, from: i32, to: i32) -> i32;
    fn posix_spawn_file_actions_addopen(
        p: *mut Storage,
        to: i32,
        path: *const c_char,
        flags: i32,
        mode: u32,
    ) -> i32;
    fn posix_spawnattr_init(p: *mut Storage) -> i32;
    fn posix_spawnattr_destroy(p: *mut Storage) -> i32;
    fn posix_spawnattr_setsigmask(p: *mut Storage, set: *const Storage) -> i32;
    fn posix_spawnattr_setsigdefault(p: *mut Storage, set: *const Storage) -> i32;
    fn posix_spawnattr_setflags(p: *mut Storage, flags: i16) -> i32;
    fn sigemptyset(set: *mut Storage) -> i32;
    fn sigaddset(set: *mut Storage, sig: i32) -> i32;
    // The kernel creates the child and its handle in one step: no child
    // exists without a handle, and the handle never names another process.
    fn pidfd_spawn(
        handle: *mut i32,
        name: *const c_char,
        actions: *const Storage,
        attr: *const Storage,
        argv: *const *const c_char,
        env: *const *const c_char,
    ) -> i32;
    fn syscall(number: i64, ...) -> i64;
    fn fcntl(fd: i32, command: i32, ...) -> i32;
    fn write(fd: i32, bytes: *const u8, len: usize) -> isize;
    fn waitid(kind: i32, id: u32, info: *mut [i32; 32], flags: i32) -> i32;
    fn ioctl(fd: i32, request: u64, ...) -> i32;
}

fn check(code: i32) -> io::Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(io::Error::from_raw_os_error(code))
    }
}

struct Actions(Storage);
struct Attributes(Storage);

impl Drop for Actions {
    fn drop(&mut self) {
        // SAFETY: constructed after init succeeded and destroyed exactly once.
        unsafe { posix_spawn_file_actions_destroy(&mut self.0) };
    }
}

impl Drop for Attributes {
    fn drop(&mut self) {
        // SAFETY: constructed after init succeeded and destroyed exactly once.
        unsafe { posix_spawnattr_destroy(&mut self.0) };
    }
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

pub(super) fn start(
    args: &[CString],
    vars: &[CString],
    stdio: &[i32; 3],
    pass: &[i32],
    waiter: bool,
) -> io::Result<File> {
    const SETSIGDEF: i16 = 4;
    const SETSIGMASK: i16 = 8;
    const SIGPIPE: i32 = 13;
    const SIGTERM: i32 = 15;
    if args.is_empty() {
        return Err(bad_input());
    }
    let mut stdio = *stdio;
    let mut copies = Vec::new();
    for source in &mut stdio {
        if (0..3).contains(source) {
            let file = above_stdio(*source)?;
            *source = file.as_raw_fd();
            copies.push(file);
        }
    }
    let argv = pointers(args);
    let env = pointers(vars);
    let mut handle = -1;
    let mut actions = Storage([0; 64]);
    let mut attr = Storage([0; 64]);
    let mut signals = Storage([0; 64]);
    // SAFETY: all pointers remain live until spawn returns. Only successful
    // init creates a guard. Each call copies the signal set into its storage.
    unsafe {
        check(posix_spawn_file_actions_init(&mut actions))?;
        let mut actions = Actions(actions);
        check(posix_spawnattr_init(&mut attr))?;
        let mut attr = Attributes(attr);
        if sigemptyset(&mut signals) != 0 {
            return Err(errno());
        }
        check(posix_spawnattr_setsigmask(&mut attr.0, &signals))?;
        if sigaddset(&mut signals, SIGPIPE) != 0 {
            return Err(errno());
        }
        // An ignored disposition survives exec. Never allow the parent's
        // SIGTERM policy to defeat the queue waiter's parent-death signal.
        if waiter && sigaddset(&mut signals, SIGTERM) != 0 {
            return Err(errno());
        }
        check(posix_spawnattr_setsigdefault(&mut attr.0, &signals))?;
        check(posix_spawnattr_setflags(
            &mut attr.0,
            SETSIGDEF | SETSIGMASK,
        ))?;
        // TODO(rusty-bends-overhaul): descriptor remapping is child-only and no source aliases a target.
        for (i, &fd) in stdio.iter().enumerate() {
            let target = i as i32;
            match fd {
                -1 => {}
                -2 => check(posix_spawn_file_actions_addopen(
                    &mut actions.0,
                    target,
                    c"/dev/null".as_ptr(),
                    i32::from(i != 0),
                    0,
                ))?,
                3.. => check(posix_spawn_file_actions_adddup2(&mut actions.0, fd, target))?,
                _ => return Err(bad_input()),
            }
        }
        for &fd in pass {
            if fd < 0 || (fd < 3 && stdio[fd as usize] != -1) {
                return Err(bad_input());
            }
            // A spawn dup action with equal descriptors clears CLOEXEC only
            // in this child. No parent descriptor ever becomes inheritable.
            check(posix_spawn_file_actions_adddup2(&mut actions.0, fd, fd))?;
        }
        // The searching spawn functions use the calling process's PATH, even
        // with a different envp. Search the environment actually given to the child.
        // Try to spawn directly without a racy access() pre-check.
        let mut spawn = |path| {
            pidfd_spawn(
                &mut handle,
                path,
                &actions.0,
                &attr.0,
                argv.as_ptr(),
                env.as_ptr(),
            )
        };
        if waiter {
            check(spawn(c"/proc/self/exe".as_ptr()))?;
        } else {
            let file = args[0].as_bytes();
            if file.is_empty() || file.contains(&b'/') {
                check(spawn(args[0].as_ptr()))?;
            } else {
                let path = vars
                    .iter()
                    .find_map(|v| v.as_bytes().strip_prefix(b"PATH="))
                    .unwrap_or(b"/bin:/usr/bin");
                let mut result = 2; // ENOENT
                for dir in path.split(|&b| b == b':') {
                    let mut target = dir.to_vec();
                    if !dir.is_empty() {
                        target.push(b'/');
                    }
                    target.extend_from_slice(file);
                    let candidate = CString::new(target).map_err(|_| bad_input())?;
                    match spawn(candidate.as_ptr()) {
                        0 => {
                            result = 0;
                            break;
                        }
                        e @ (2 | 20) => {
                            // Preserve ENOTDIR or ENOENT from the final attempt
                            // unless an earlier candidate denied access.
                            if result != 13 {
                                result = e;
                            }
                        }
                        13 => result = 13, // remember EACCES if no later match
                        error => return Err(io::Error::from_raw_os_error(error)),
                    }
                }
                check(result)?;
            }
        }
    }
    if handle < 0 {
        return Err(bad_input());
    }
    // SAFETY: a successful spawn stores one new close-on-exec descriptor.
    Ok(unsafe { File::from_raw_fd(handle) })
}

pub(super) const ESRCH: i32 = 3;
pub(super) const ECHILD: i32 = 10;
pub(super) const SIGKILL: i32 = 9;
pub(super) const SIGTERM: i32 = 15;

/// The number of the child behind the handle of a launch, or `None` once
/// somebody else has reaped it: no number names that process any more.
pub(super) fn identify(handle: &File) -> io::Result<Option<i32>> {
    // PIDFD_GET_INFO with the first, 64-byte layout: the mask in word 0 and
    // the process number in the low half of word 2. Linux 6.13 and later.
    const GET_INFO: u64 = 0xC040_FF0B;
    const INFO_PID: u64 = 1;
    // The kernel's own entry for the descriptor: the number, or -1 once the
    // process is reaped. Reading it takes a descriptor for a moment. Like
    // every reader of /proc/<number> above this module, it counts on a
    // procfs of this process's own PID namespace.
    let entry = std::fs::read_to_string(format!("/proc/self/fdinfo/{}", handle.as_raw_fd()));
    let first = match entry {
        Ok(text) => {
            let number = text.lines().find_map(|line| line.strip_prefix("Pid:"));
            return match number.and_then(|n| n.trim().parse::<i32>().ok()) {
                Some(-1) => Ok(None),
                Some(pid) if pid > 0 => Ok(Some(pid)),
                _ => Err(bad_input()),
            };
        }
        Err(error) => error,
    };
    // A full descriptor table or no procfs: ask the handle itself.
    let mut info = [0u64; 8];
    info[0] = INFO_PID;
    // SAFETY: the request carries the size of `info`, which the kernel fills.
    if unsafe { ioctl(handle.as_raw_fd(), GET_INFO, info.as_mut_ptr()) } != 0 {
        // A kernel that does not know the request leaves the first error.
        return if errno().raw_os_error() == Some(ESRCH) {
            Ok(None)
        } else {
            Err(first)
        };
    }
    let pid = info[2] as u32 as i32;
    if info[0] & INFO_PID != 0 && pid > 0 {
        Ok(Some(pid))
    } else {
        Err(first)
    }
}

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

unsafe extern "C" {
    fn poll(fds: *mut PollFd, count: usize, timeout: i32) -> i32;
}

/// Drain both streams concurrently. Closing a full stderr pipe while waiting
/// on stdout could prevent the child from ever writing its result.
pub(super) fn capture(mut pipes: [Option<io::PipeReader>; 2]) -> io::Result<[Vec<u8>; 2]> {
    use std::io::Read;
    use std::os::fd::AsRawFd;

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

unsafe extern "C" {
    fn getppid() -> i32;
    fn prctl(option: i32, ...) -> i32;
    fn execvp(path: *const c_char, argv: *const *const c_char) -> i32;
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
