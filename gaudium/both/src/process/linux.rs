//! The Linux x86-64 libc boundary. posix_spawn returns errors directly, while
//! kill, waitpid and the signal-set functions use libc's thread-local errno.
use super::bad_input;
use crate::c_error::last as errno;
use std::ffi::{c_char, CString};
use std::io;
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
    fn posix_spawn(
        pid: *mut i32,
        name: *const c_char,
        actions: *const Storage,
        attr: *const Storage,
        argv: *const *const c_char,
        env: *const *const c_char,
    ) -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
    fn waitpid(pid: i32, word: *mut i32, flags: i32) -> i32;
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

pub(super) fn start(
    args: &[CString],
    vars: &[CString],
    stdio: &[i32; 3],
    pass: &[i32],
    waiter: bool,
) -> io::Result<i32> {
    const SETSIGDEF: i16 = 4;
    const SETSIGMASK: i16 = 8;
    const SIGPIPE: i32 = 13;
    const SIGTERM: i32 = 15;
    if args.is_empty() {
        return Err(bad_input());
    }
    let argv = pointers(args);
    let env = pointers(vars);
    let mut pid = 0;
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
            if fd < 3 {
                return Err(bad_input());
            }
            // A spawn dup action with equal descriptors clears CLOEXEC only
            // in this child. No parent descriptor ever becomes inheritable.
            check(posix_spawn_file_actions_adddup2(&mut actions.0, fd, fd))?;
        }
        // posix_spawnp uses the calling process's PATH, even with a
        // different envp. Search the environment actually given to the child.
        // Try to spawn directly without a racy access() pre-check.
        let mut spawn = |path| {
            posix_spawn(
                &mut pid,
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
    if pid <= 0 {
        return Err(bad_input());
    }
    Ok(pid)
}

pub(super) fn stop(pid: i32) -> io::Result<()> {
    // SAFETY: this positive PID belongs to a child we have not reaped.
    if unsafe { kill(pid, 9) } == 0 {
        Ok(())
    } else {
        Err(errno())
    }
}

pub(super) fn reap(pid: i32, block: bool) -> io::Result<Option<i32>> {
    let mut word = 0;
    loop {
        // SAFETY: a positive PID and a writable wait-status word. WNOHANG is 1.
        let found = unsafe { waitpid(pid, &mut word, i32::from(!block)) };
        if found == pid {
            return Ok(Some(word));
        }
        if found == 0 {
            return Ok(None);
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

pub(super) fn exec_waiter(parent: i32, args: &[CString]) {
    const PR_SET_PDEATHSIG: i32 = 1;
    const SIGTERM: usize = 15;
    let argv = pointers(args);
    // TODO(rusty-bends-overhaul): no queue lock starts without the expected parent and an armed stop.
    // SAFETY: Linux scalar arguments. Checking the original parent after
    // arming closes the race where it died before we could receive SIGTERM.
    unsafe {
        if prctl(PR_SET_PDEATHSIG, SIGTERM, 0usize, 0usize, 0usize) == 0 && getppid() == parent {
            // The arguments and their trailing null stay live until exec.
            execvp(args[0].as_ptr(), argv.as_ptr());
        }
    }
}
