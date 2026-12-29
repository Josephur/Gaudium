//! Process behavior shared by the native and Cargo host builds. CPU-only.
use gaudium_both::process::{Child, Command, Stdio};
use gaudium_both::signals::{stop_child, terminate_child};
use std::io::{Read, Write};
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::time::Duration;

#[cfg_attr(test, test)]
fn process_contract() {
    let (mut parent, worker) = UnixStream::pair().unwrap();
    parent
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut command = Command::new("/bin/sh");
    command
        .args([
            "-c",
            "read word && printf '%s/%s/%s' \"$word\" \"$VALUE\" \"${DROP-no}\" >&0",
        ])
        .env_clear()
        .env("VALUE", "old")
        .env("VALUE", "ok")
        .env("DROP", "yes")
        .env_remove("DROP")
        .stdin(Stdio::from(OwnedFd::from(worker)))
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let mut child = command.spawn().unwrap();
    drop(command);
    assert!(child.id() > 0);
    assert!(child.try_wait().unwrap().is_none());
    parent.write_all(b"hello\n").unwrap();
    let mut reply = Vec::new();
    parent.read_to_end(&mut reply).unwrap();
    assert_eq!(reply.as_slice(), b"hello/ok/no");
    assert!(child.wait().unwrap().success());
    assert_eq!(child.try_wait().unwrap().unwrap().code(), Some(0));
    child.kill().unwrap();

    // Both streams exceed pipe capacity. Waiting before draining or reading
    // stdout to EOF before stderr would deadlock here.
    let output = Command::new("/bin/sh")
        .args([
            "-c",
            "head -c 262144 /dev/zero >&2 && head -c 196608 /dev/zero",
        ])
        .output()
        .unwrap();
    assert!(output.status.success());
    assert_eq!(output.stderr.len(), 262144);
    assert_eq!(output.stdout.len(), 196608);
    assert!(output
        .stderr
        .iter()
        .chain(output.stdout.iter())
        .all(|&b| b == 0));
    let output = Command::new("/bin/sh")
        .args(["-c", "echo discard && echo grant >&2 && exit 17"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(17));
    assert!(output.stdout.is_empty());
    assert_eq!(output.stderr.as_slice(), b"grant\n");

    // Search uses the child's path, never a similarly named host program.
    assert_eq!(
        Command::new("true")
            .env("PATH", "/dev/null")
            .status()
            .err()
            .unwrap()
            .raw_os_error(),
        Some(20)
    );
    assert!(Command::new("true")
        .env_clear()
        .env("PATH", "/dev/null:/bin")
        .status()
        .unwrap()
        .success());
    assert!(Command::new("true").env_clear().status().unwrap().success());
    let mut row = Command::new("/bin/sleep").arg("30").spawn().unwrap();
    assert!(terminate_child(&mut row));
    assert_eq!(row.wait().unwrap().code(), None);
    assert!(!terminate_child(&mut row));

    let mut sleeper = Command::new("/bin/sleep").arg("30").spawn().unwrap();
    sleeper.kill().unwrap();
    assert_eq!(sleeper.wait().unwrap().code(), None);
    assert!(!sleeper.wait().unwrap().success());
    assert_eq!(Command::new("/bin/false").status().unwrap().code(), Some(1));
    assert!(Command::new("/dev/null/missing").spawn().is_err());
    assert!(Command::new("/bin/true").arg("bad\0arg").spawn().is_err());

    // A stop is asked only of a child that handles it. Until then the
    // child keeps running, and afterwards it ends by its own handler.
    let mut plain = Command::new("/bin/sleep").arg("30").spawn().unwrap();
    assert!(!stop_child(&mut plain));
    assert!(plain.try_wait().unwrap().is_none());
    plain.kill().unwrap();
    assert_eq!(plain.wait().unwrap().code(), None);
    let mut ready = handles_a_stop();
    assert!(stop_child(&mut ready));
    assert_eq!(ready.wait().unwrap().code(), Some(7));
}

/// A child that has said that its handler for the stop signal is in place.
fn handles_a_stop() -> Child {
    let mut child = Command::new("/bin/sh")
        .args([
            "-c",
            "trap 'exit 7' TERM; echo ready; while :; do sleep 0.05; done",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut line = [0u8; 6];
    child
        .stdout
        .as_mut()
        .unwrap()
        .read_exact(&mut line)
        .unwrap();
    assert_eq!(&line, b"ready\n");
    child
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn reclaim_child_exits() {
    gaudium_both::signals::claim_child_exits().unwrap();
    let mut child = handles_a_stop();
    assert!(child.try_wait().unwrap().is_none());
    assert!(stop_child(&mut child));
    assert_eq!(child.wait().unwrap().code(), Some(7));
    assert!(!terminate_child(&mut child));
    assert_eq!(Command::new("/bin/true").status().unwrap().code(), Some(0));
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[test]
fn ignored_child_exits_are_reclaimed_at_startup() {
    use std::os::unix::process::CommandExt;
    const FIXTURE: &str = "PROCESS_CONTRACT_IGNORED_SIGCHLD";
    if std::env::var_os(FIXTURE).is_some() {
        // First prove that this launcher really does discard child statuses.
        assert_eq!(Command::new("/bin/true").status().unwrap_err().raw_os_error(), Some(10));
        reclaim_child_exits();
        return;
    }
    let mut launch = Command::new(std::env::current_exe().unwrap());
    launch.args(["--exact", "ignored_child_exits_are_reclaimed_at_startup"]).env(FIXTURE, "1");
    // SAFETY: only the isolated test child changes its disposition after
    // fork, using the async-signal-safe signal function before exec.
    unsafe {
        launch.pre_exec(|| {
            unsafe extern "C" {
                fn signal(sig: i32, handler: usize) -> usize;
            }
            if signal(17, 1) == usize::MAX {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    assert!(launch.status().unwrap().success());
}

#[cfg(not(test))]
fn main() {
    gaudium_both::process::run_queue_waiter();
    let arg = std::env::args().nth(1);
    if arg.as_deref() == Some("fixture-closed") {
        // SAFETY: this isolated fixture owns the standard streams and exits
        // without using them again. Its Unix socket pair must land at 0, 1.
        for fd in [0, 1] {
            // Either descriptor can already be closed by the test runner.
            let _ = unsafe { close(fd) };
        }
        process_contract();
        return;
    }
    if arg.as_deref() == Some("fixture-reaped") {
        // SIGCHLD ignored makes Linux reap the child automatically.
        assert_ne!(unsafe { signal(17, 1) }, usize::MAX);
        let mut child = Command::new("/bin/true").spawn().unwrap();
        assert_eq!(child.wait().unwrap_err().raw_os_error(), Some(10));
        child.kill().unwrap();
        assert_eq!(child.try_wait().unwrap_err().raw_os_error(), Some(10));
        // Nothing names the lost child any more, so nobody is signalled.
        assert_eq!(child.terminate().unwrap_err().raw_os_error(), Some(ESRCH));
        assert!(!stop_child(&mut child));
        // While it runs, a child that nobody will ever wait for is still
        // reached. Its end shows as the loss it is, never as a wait forever.
        let mut sleeper = Command::new("/bin/sleep").arg("30").spawn().unwrap();
        assert!(sleeper.try_wait().unwrap().is_none());
        sleeper.terminate().unwrap();
        assert_eq!(sleeper.wait().unwrap_err().raw_os_error(), Some(10));
        assert_eq!(sleeper.terminate().unwrap_err().raw_os_error(), Some(ESRCH));
        // The kernel reaps this one before any wait here has seen it.
        let mut gone = Command::new("/bin/sleep").arg("30").spawn().unwrap();
        gone.kill().unwrap();
        while let Ok(()) = gone.terminate() {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(gone.terminate().unwrap_err().raw_os_error(), Some(ESRCH));
        gone.kill().unwrap();
        assert_eq!(gone.try_wait().unwrap_err().raw_os_error(), Some(10));
        reclaim_child_exits();
        return;
    }
    if arg.as_deref() == Some("fixture-descriptors") {
        descriptors();
        return;
    }
    if arg.as_deref() == Some("fixture-path") {
        assert!(Command::new("true")
            .env("PATH", "/bin")
            .status()
            .unwrap()
            .success());
        return;
    }
    if arg.as_deref() == Some("fixture-parent") {
        // An inherited ignored SIGTERM must not outlive the queue owner.
        const SIG_IGN: usize = 1;
        assert_ne!(unsafe { signal(15, SIG_IGN) }, usize::MAX);
        let mut waiter = Command::new("/proc/self/exe");
        waiter.queue_waiter();
        let _ = waiter.args(["lock", "fixture-sleeper"]).status().unwrap();
        std::process::exit(92);
    }
    if arg.as_deref() == Some("lock") {
        assert_eq!(std::env::args().nth(2).as_deref(), Some("fixture-sleeper"));
        println!("{}", std::process::id());
        std::io::stdout().flush().unwrap();
        std::thread::sleep(Duration::from_secs(4));
        std::process::exit(93);
    }
    process_contract();
    assert!(Command::new("/proc/self/exe")
        .arg("fixture-path")
        .env("PATH", "/dev/null")
        .status()
        .unwrap()
        .success());
    for case in ["fixture-closed", "fixture-reaped", "fixture-descriptors"] {
        assert!(Command::new("/proc/self/exe")
            .arg(case)
            .status()
            .unwrap()
            .success());
    }
    graceful();
    parent_death();
    // The launching thread dies, without killing this process. Returning
    // from spawn before the waiter is armed would leave the sleeper alive.
    let mut orphan = std::thread::spawn(|| {
        let mut waiter = Command::new("/proc/self/exe");
        waiter.queue_waiter();
        waiter
            .args(["lock", "fixture-sleeper"])
            .stdout(Stdio::null())
            .spawn()
            .unwrap()
    })
    .join()
    .unwrap();
    assert_eq!(orphan.wait().unwrap().to_string(), "signal: 15");
    let overflow = Command::new("/usr/bin/head")
        .args(["-c", "16777217", "/dev/zero"])
        .output();
    assert_eq!(overflow.err().unwrap().raw_os_error(), Some(27));
    // No zombie or live child after the output limit was exceeded.
    let mut status = 0;
    assert_eq!(unsafe { waitpid(-1, &mut status, 1) }, -1);

    use std::os::fd::AsRawFd;
    let file = std::fs::File::open("/proc/self/exe").unwrap();
    let fd = file.as_raw_fd();
    let name = format!("/proc/self/fd/{fd}");
    let check = || {
        let mut cmd = Command::new("/bin/test");
        cmd.arg("-e").arg(&name);
        cmd
    };
    assert!(!check().status().unwrap().success());
    let mut one = check();
    // SAFETY: file stays live through the launch.
    unsafe { one.inherit_fd(fd) };
    assert!(one.status().unwrap().success());
    // A second launch without an explicit grant must not inherit the file.
    assert!(!one.status().unwrap().success());
    let mut retry = check();
    // SAFETY: the file remains open until after both attempts.
    unsafe { retry.inherit_fd(fd) };
    retry.env("VALUE", "invalid\0value");
    assert!(retry.spawn().is_err());
    retry.env_remove("VALUE");
    assert!(!retry.status().unwrap().success());
    assert!(!check().status().unwrap().success());
    drop(file);

    // A local echo stands in for a queue tool. No device or queue access.
    let mut waiter = Command::new("/bin/echo");
    waiter.queue_waiter();
    let out = waiter.arg("lock").arg("fixture").output().unwrap();
    assert!(out.status.success());
    assert_eq!(&out.stdout[..], b"lock fixture\n");
    let mut refused = Command::new("/bin/true");
    refused.queue_waiter();
    assert_eq!(
        refused.arg("version").spawn().err().unwrap().raw_os_error(),
        Some(22)
    );
    let mut missing = Command::new("/dev/null/missing");
    missing.queue_waiter();
    assert_eq!(
        missing.arg("lock").spawn().err().unwrap().raw_os_error(),
        Some(20)
    );
    assert_eq!(unsafe { waitpid(-1, &mut status, 1) }, -1);

    println!("subprocess checks passed");
}

#[cfg(not(test))]
unsafe extern "C" {
    fn prctl(option: i32, ...) -> i32;
    fn close(fd: i32) -> i32;
    fn signal(sig: i32, handler: usize) -> usize;
    fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
    fn waitid(kind: i32, id: u32, info: *mut [i32; 32], options: i32) -> i32;
    fn getrlimit(resource: i32, limit: *mut [u64; 2]) -> i32;
    fn setrlimit(resource: i32, limit: *const [u64; 2]) -> i32;
    fn alarm(seconds: u32) -> u32;
    fn getpid() -> i32;
    fn syscall(number: i64, ...) -> i64;
    fn ioctl(fd: i32, request: u64, ...) -> i32;
}

/// Whether this kernel tells the number of a process from its handle alone,
/// as Linux 6.13 and later do. Before that only procfs tells it, and
/// reading procfs takes a descriptor.
#[cfg(not(test))]
fn handle_tells_number() -> bool {
    const PIDFD_OPEN: i64 = 434;
    const GET_INFO: u64 = 0xC040_FF0B;
    // SAFETY: a handle of this process, the request's own 64 bytes, and the
    // handle is closed again.
    unsafe {
        let handle = syscall(PIDFD_OPEN, getpid(), 0u32) as i32;
        assert!(handle >= 0);
        let mut info = [1u64, 0, 0, 0, 0, 0, 0, 0];
        let told = ioctl(handle, GET_INFO, info.as_mut_ptr()) == 0;
        assert_eq!(close(handle), 0);
        told
    }
}

#[cfg(not(test))]
const ESRCH: i32 = 3;

/// Waits until this child of the process has exited and leaves it unreaped.
#[cfg(not(test))]
fn exited_unreaped(child: &Child) {
    const P_PID: i32 = 1;
    const WEXITED: i32 = 4;
    const WNOWAIT: i32 = 0x0100_0000;
    let mut info = [0i32; 32];
    // SAFETY: storage of siginfo_t's size, which only the kernel writes.
    assert_eq!(
        unsafe { waitid(P_PID, child.id(), &mut info, WEXITED | WNOWAIT) },
        0
    );
    assert_eq!(info[4] as u32, child.id());
}

/// The stop signal through the handle of the launch: sent whether or not
/// the child handles it, and to nobody once the child is reaped.
#[cfg(not(test))]
fn graceful() {
    let mut plain = Command::new("/bin/sleep").arg("30").spawn().unwrap();
    plain.terminate().unwrap();
    assert_eq!(plain.wait().unwrap().to_string(), "signal: 15");
    assert_eq!(plain.terminate().unwrap_err().raw_os_error(), Some(ESRCH));
    assert!(!stop_child(&mut plain));
    plain.kill().unwrap();
    assert_eq!(plain.try_wait().unwrap().unwrap().to_string(), "signal: 15");

    let mut ready = handles_a_stop();
    ready.terminate().unwrap();
    assert_eq!(ready.wait().unwrap().code(), Some(7));
    assert!(!stop_child(&mut ready));

    // Exited and not reaped: the child still owns its number. The signal
    // has nothing left to do, and the wait returns the status at once.
    let mut done = Command::new("/bin/sh")
        .args(["-c", "exit 5"])
        .spawn()
        .unwrap();
    exited_unreaped(&done);
    done.terminate().unwrap();
    done.kill().unwrap();
    assert_eq!(done.wait().unwrap().code(), Some(5));
    assert_eq!(done.terminate().unwrap_err().raw_os_error(), Some(ESRCH));
}

/// A process at its descriptor limit can still end and reap every child it
/// has, and a launch there fails before any child exists.
#[cfg(not(test))]
fn descriptors() {
    use std::fs::File;
    const RLIMIT_NOFILE: i32 = 7;
    const EMFILE: i32 = 24;
    // The fault this guards against is a wait that never returns.
    unsafe { alarm(30) };
    // This worker ends only when its socket closes, which this process
    // keeps open, or when it is signalled.
    let (parent, worker) = UnixStream::pair().unwrap();
    let mut held = Command::new("/bin/sh")
        .args(["-c", "read word"])
        .stdin(Stdio::from(OwnedFd::from(worker)))
        .spawn()
        .unwrap();
    let mut plain = Command::new("/bin/sleep").arg("30").spawn().unwrap();
    let told = handle_tells_number();

    let mut limit = [0u64; 2];
    assert_eq!(unsafe { getrlimit(RLIMIT_NOFILE, &mut limit) }, 0);
    limit[0] = limit[1].min(64);
    assert_eq!(unsafe { setrlimit(RLIMIT_NOFILE, &limit) }, 0);
    let mut fill = Vec::new();
    let full = |fill: &mut Vec<File>| loop {
        match File::open("/dev/null") {
            Ok(file) => fill.push(file),
            Err(e) => return assert_eq!(e.raw_os_error(), Some(EMFILE)),
        }
    };
    full(&mut fill);

    // No launch can get its handle: it fails and leaves no process.
    let refused = |mut command: Command| command.spawn().err().unwrap().raw_os_error();
    assert_eq!(refused(Command::new("/bin/true")), Some(EMFILE));
    assert_eq!(refused(Command::new("true")), Some(EMFILE));
    assert_eq!(
        Command::new("/bin/true")
            .output()
            .err()
            .unwrap()
            .raw_os_error(),
        Some(EMFILE)
    );
    let mut waiter = Command::new("/bin/echo");
    waiter.queue_waiter();
    waiter.arg("lock");
    assert_eq!(refused(waiter), Some(EMFILE));

    // Both children are ended and reaped with no descriptor to spare.
    // Each reaped child gives exactly its handle back.
    let filled = fill.len();
    assert!(held.try_wait().unwrap().is_none());
    held.kill().unwrap();
    assert_eq!(held.wait().unwrap().to_string(), "signal: 9");
    full(&mut fill);
    assert_eq!(fill.len(), filled + 1);
    plain.terminate().unwrap();
    assert_eq!(plain.wait().unwrap().to_string(), "signal: 15");
    full(&mut fill);
    assert_eq!(fill.len(), filled + 2);

    let mut status = 0;
    let free = |fill: &mut Vec<File>, count: usize| fill.truncate(fill.len() - count);
    if !told {
        // With one free descriptor this kernel creates the child and cannot
        // tell its number. The launch ends that child, reaps it and fails:
        // no child is left, running or exited, and the descriptor is back.
        for program in ["/bin/sleep", "/bin/true"] {
            free(&mut fill, 1);
            let mut unnamed = Command::new(program);
            unnamed.arg("30");
            assert_eq!(refused(unnamed), Some(EMFILE));
            assert_eq!(unsafe { waitpid(-1, &mut status, 1) }, -1);
            full(&mut fill);
            assert_eq!(fill.len(), filled + 2);
        }
    }
    // A launch takes one descriptor, the handle of its child. Where only
    // procfs tells the child's number, it needs a second one for a moment.
    let spare = if told { 1 } else { 2 };
    free(&mut fill, spare);
    let mut last = Command::new("/bin/sh")
        .args(["-c", "exit 3"])
        .spawn()
        .unwrap();
    full(&mut fill);
    assert_eq!(fill.len(), filled + 1);
    exited_unreaped(&last);
    assert_eq!(last.wait().unwrap().code(), Some(3));
    full(&mut fill);
    assert_eq!(fill.len(), filled + 2);
    // A launch that fails in the child returns its descriptor as well.
    free(&mut fill, spare);
    assert_eq!(refused(Command::new("/dev/null/missing")), Some(20));
    full(&mut fill);
    assert_eq!(fill.len(), filled + 2);
    free(&mut fill, spare);
    let mut ended = Command::new("/bin/sleep").arg("30").spawn().unwrap();
    full(&mut fill);
    assert_eq!(fill.len(), filled + 1);
    ended.terminate().unwrap();
    assert_eq!(ended.wait().unwrap().to_string(), "signal: 15");
    full(&mut fill);
    assert_eq!(fill.len(), filled + 2);

    // No zombie and no live child is left behind.
    assert_eq!(unsafe { waitpid(-1, &mut status, 1) }, -1);
    drop(parent);
}

#[cfg(not(test))]
fn parent_death() {
    use std::io::{BufRead, BufReader};

    // Adopt the orphan so we can check its actual cause of death without
    // inferring it from timing or a disappearing procfs entry.
    const PR_SET_CHILD_SUBREAPER: i32 = 36;
    assert_eq!(
        unsafe { prctl(PR_SET_CHILD_SUBREAPER, 1usize, 0usize, 0usize, 0usize) },
        0
    );
    let mut parent = Command::new("/proc/self/exe")
        .arg("fixture-parent")
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut out = BufReader::new(parent.stdout.take().unwrap());
    let mut line = String::new();
    out.read_line(&mut line).unwrap();
    let orphan: i32 = line.trim().parse().unwrap();
    assert!(orphan > 0);
    parent.kill().unwrap();
    assert!(parent.wait().unwrap().code().is_none());
    let mut status = 0;
    assert_eq!(unsafe { waitpid(orphan, &mut status, 0) }, orphan);
    assert_eq!(status & 127, 15);
}
