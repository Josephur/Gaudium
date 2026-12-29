//! Process behavior shared by the native and Cargo host builds. CPU-only.
use gaudium_both::presence::Presence;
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

    // A child starts with exactly the blocked signals of the thread that
    // launches it. SIGPIPE, which a Rust program ignores, has its default.
    let before = block(&[SIGUSR1]);
    let status = Command::new("/bin/cat").arg("/proc/self/status").output();
    restore(&before);
    let status = status.unwrap();
    assert!(status.status.success());
    assert_eq!(
        signal_set(&status.stdout, "SigBlk:"),
        before[0] | bit(SIGUSR1)
    );
    assert!(!has(signal_set(&status.stdout, "SigIgn:"), SIGPIPE));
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

    // A child is there until it has ended, not until somebody waits for it,
    // and looking leaves its status to its owner.
    let mut seen = Command::new("/bin/sleep").arg("30").spawn().unwrap();
    let presence = Presence::of(&seen);
    assert!(presence.there());
    assert!(terminate_child(&mut seen));
    gone(&presence);
    assert_eq!(seen.wait().unwrap().code(), None);
    assert!(!presence.there());
}

/// Waits until a child that was told to end has ended.
fn gone(presence: &Presence) {
    let start = std::time::Instant::now();
    while presence.there() {
        assert!(start.elapsed() < Duration::from_secs(20));
        std::thread::sleep(Duration::from_millis(1));
    }
}

unsafe extern "C" {
    fn pthread_sigmask(how: i32, set: *const [u64; 16], old: *mut [u64; 16]) -> i32;
}

const SIGUSR1: u32 = 10;
const SIGPIPE: u32 = 13;
const SIGTERM: u32 = 15;

fn bit(signal: u32) -> u64 {
    1 << (signal - 1)
}

fn has(set: u64, signal: u32) -> bool {
    set & bit(signal) != 0
}

/// Blocks these signals in this thread and returns the mask it had.
fn block(signals: &[u32]) -> [u64; 16] {
    const SIG_BLOCK: i32 = 0;
    let (mut set, mut old) = ([0u64; 16], [0u64; 16]);
    set[0] = signals.iter().fold(0, |set, &signal| set | bit(signal));
    // SAFETY: two signal sets of the C library's size.
    assert_eq!(unsafe { pthread_sigmask(SIG_BLOCK, &set, &mut old) }, 0);
    old
}

fn restore(mask: &[u64; 16]) {
    const SIG_SETMASK: i32 = 2;
    // SAFETY: a signal set of the C library's size and no place for the old one.
    assert_eq!(
        unsafe { pthread_sigmask(SIG_SETMASK, mask, std::ptr::null_mut()) },
        0
    );
}

/// One signal set from the text of a process's status in procfs.
fn signal_set(status: &[u8], name: &str) -> u64 {
    let text = String::from_utf8_lossy(status);
    let set = text.lines().find_map(|line| line.strip_prefix(name));
    u64::from_str_radix(set.unwrap().trim(), 16).unwrap()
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
        assert_eq!(
            Command::new("/bin/true")
                .status()
                .unwrap_err()
                .raw_os_error(),
            Some(10)
        );
        reclaim_child_exits();
        return;
    }
    let mut launch = Command::new(std::env::current_exe().unwrap());
    launch
        .args(["--exact", "ignored_child_exits_are_reclaimed_at_startup"])
        .env(FIXTURE, "1");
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

/// The native backend's fixtures check the same of its queue waiter.
#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[test]
fn a_queue_waiter_ends_by_a_stop_that_its_owner_blocks_and_ignores() {
    use gaudium_both::process::QueueWaiter;
    use std::os::unix::process::ExitStatusExt;
    const FIXTURE: &str = "PROCESS_CONTRACT_QUEUE_WAITER";
    unsafe extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
    }
    if std::env::var_os(FIXTURE).is_none() {
        let launch = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "a_queue_waiter_ends_by_a_stop_that_its_owner_blocks_and_ignores",
            ])
            .env(FIXTURE, "1")
            .output()
            .unwrap();
        assert!(launch.status.success(), "{launch:?}");
        assert!(String::from_utf8_lossy(&launch.stdout).contains("1 passed"));
        return;
    }
    // SAFETY: the dispositions of this process, in which only this test runs.
    assert_ne!(unsafe { signal(SIGTERM as i32, 1) }, usize::MAX);
    let mine = block(&[SIGUSR1, SIGTERM])[0] | bit(SIGUSR1) | bit(SIGTERM);
    let mut status = Command::new("/bin/cat");
    status.arg("/proc/self/status").queue_waiter();
    let status = status.output().unwrap().stdout;
    assert_eq!(signal_set(&status, "SigBlk:"), mine & !bit(SIGTERM));
    assert!(!has(signal_set(&status, "SigIgn:"), SIGTERM));

    let waiter = || {
        let mut command = Command::new("/bin/sleep");
        command.arg("30").queue_waiter();
        command.spawn().unwrap()
    };
    let mut told = waiter();
    assert!(terminate_child(&mut told));
    assert_eq!(told.wait().unwrap().signal(), Some(SIGTERM as i32));
    // The thread that started it ends, and nobody else tells the waiter.
    let mut orphan = std::thread::spawn(waiter).join().unwrap();
    assert_eq!(orphan.wait().unwrap().signal(), Some(SIGTERM as i32));
}

#[cfg(not(test))]
fn main() {
    gaudium_both::process::run_queue_waiter();
    let arg = std::env::args().nth(1);
    if arg.as_deref() == Some("fixture-mark") {
        // The first thing this target does is to show that it runs.
        std::fs::File::create(std::env::args_os().nth(2).unwrap()).unwrap();
        return;
    }
    if arg.as_deref() == Some("fixture-late-thread") {
        late_thread();
    }
    if arg.as_deref() == Some("fixture-first") {
        first_launch();
        return;
    }
    if arg.as_deref() == Some("fixture-unnamed") {
        unnamed();
        return;
    }
    if arg.as_deref() == Some("fixture-old") {
        // Everything again as a kernel before Linux 6.13 answers, where
        // only procfs tells the number of a new child.
        forget_handle_numbers();
        process_contract();
        graceful();
        descriptors();
        for case in [
            "fixture-closed",
            "fixture-reaped",
            "fixture-first",
            "fixture-signals",
            "fixture-unnamed",
        ] {
            assert!(Command::new("/proc/self/exe")
                .arg(case)
                .status()
                .unwrap()
                .success());
        }
        return;
    }
    if arg.as_deref() == Some("fixture-signals") {
        signals_of_children();
        return;
    }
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
    if let Some(case @ ("fixture-parent" | "fixture-parent-blocked")) = arg.as_deref() {
        // Neither an ignored nor a blocked SIGTERM of the queue owner may
        // keep its waiter alive after it.
        if case == "fixture-parent" {
            assert_ne!(unsafe { signal(SIGTERM as i32, SIG_IGN) }, usize::MAX);
        } else {
            block(&[SIGTERM]);
        }
        let mut waiter = Command::new("/proc/self/exe");
        waiter.queue_waiter();
        let _ = waiter.args(["lock", "fixture-sleeper"]).status().unwrap();
        std::process::exit(92);
    }
    if arg.as_deref() == Some("lock") {
        if std::env::args().nth(2).as_deref() == Some("fixture-signals") {
            // What this program was started with.
            print!("{}", std::fs::read_to_string("/proc/self/status").unwrap());
            return;
        }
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
    for case in [
        "fixture-closed",
        "fixture-reaped",
        "fixture-descriptors",
        "fixture-first",
        "fixture-signals",
        "fixture-old",
    ] {
        assert!(Command::new("/proc/self/exe")
            .arg(case)
            .status()
            .unwrap()
            .success());
    }
    graceful();
    first_thread_ends();
    parent_death("fixture-parent");
    parent_death("fixture-parent-blocked");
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
    fn getrusage(who: i32, usage: *mut [i64; 18]) -> i32;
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
#[cfg(not(test))]
const SIG_IGN: usize = 1;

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

/// Makes this process and its children see a kernel that does not know the
/// request by which a handle tells its number, as before Linux 6.13.
#[cfg(not(test))]
fn forget_handle_numbers() {
    const IOCTL: u32 = 16;
    const GET_INFO: u32 = 0xC040_FF0B;
    const ENOTTY: u32 = 25;
    refuse(IOCTL, Some(GET_INFO), ENOTTY);
    assert!(!handle_tells_number());
}

/// Makes one system call fail with this error for this process and its
/// children, or only the calls that have `second` as their second argument.
#[cfg(not(test))]
fn refuse(call: u32, second: Option<u32>, error: u32) {
    #[repr(C)]
    struct Step {
        code: u16,
        yes: u8,
        no: u8,
        value: u32,
    }
    #[repr(C)]
    struct Program {
        len: u16,
        steps: *const Step,
    }
    const LOAD: u16 = 0x20;
    const EQUAL: u16 = 0x15;
    const RETURN: u16 = 0x06;
    const X86_64: u32 = 0xC000_003E;
    const ERROR: u32 = 0x0005_0000;
    const ALLOW: u32 = 0x7FFF_0000;
    const PR_SET_SECCOMP: i32 = 22;
    const PR_SET_NO_NEW_PRIVS: i32 = 38;
    const FILTER: usize = 2;
    let step = |code, yes, no, value| Step {
        code,
        yes,
        no,
        value,
    };
    // The system call's architecture is at offset 4 of what the filter
    // sees, its number at 0 and the low half of its second argument at 24.
    // A comparison that fails skips to the last step.
    let more = if second.is_some() { 2 } else { 0 };
    let mut steps = vec![
        step(LOAD, 0, 0, 4),
        step(EQUAL, 0, 3 + more, X86_64),
        step(LOAD, 0, 0, 0),
        step(EQUAL, 0, 1 + more, call),
    ];
    if let Some(second) = second {
        steps.push(step(LOAD, 0, 0, 24));
        steps.push(step(EQUAL, 0, 1, second));
    }
    steps.push(step(RETURN, 0, 0, ERROR | error));
    steps.push(step(RETURN, 0, 0, ALLOW));
    let program = Program {
        len: steps.len() as u16,
        steps: steps.as_ptr(),
    };
    // SAFETY: a complete filter that only this call reads. It refuses one
    // request and changes nothing else.
    unsafe {
        assert_eq!(
            prctl(PR_SET_NO_NEW_PRIVS, 1usize, 0usize, 0usize, 0usize),
            0
        );
        assert_eq!(prctl(PR_SET_SECCOMP, FILTER, &program as *const Program), 0);
    }
}

/// A worker whose first thread has ended while another one still runs, until
/// its standard input ends. The kernel shows such a process as a zombie.
#[cfg(not(test))]
fn late_thread() -> ! {
    const EXIT: i64 = 60;
    std::thread::spawn(|| {
        let _ = std::io::stdin().read(&mut [0u8; 1]);
        std::process::exit(4);
    });
    // SAFETY: ends this thread alone. Nothing it owns is used by the other.
    unsafe { syscall(EXIT, 0i32) };
    unreachable!()
}

#[cfg(not(test))]
fn first_thread_ends() {
    let (held, theirs) = UnixStream::pair().unwrap();
    let mut worker = Command::new("/proc/self/exe")
        .arg("fixture-late-thread")
        .stdin(Stdio::from(OwnedFd::from(theirs)))
        .spawn()
        .unwrap();
    let status = format!("/proc/{}/status", worker.id());
    let zombie = || {
        let text = std::fs::read_to_string(&status).unwrap();
        let state = text.lines().find_map(|line| line.strip_prefix("State:"));
        state.unwrap().trim().starts_with('Z')
    };
    while !zombie() {
        std::thread::sleep(Duration::from_millis(1));
    }
    let presence = Presence::of(&worker);
    assert!(presence.there());
    assert!(worker.try_wait().unwrap().is_none());
    drop(held);
    gone(&presence);
    assert_eq!(worker.wait().unwrap().code(), Some(4));
}

/// A launch where only procfs could tell the number of its child and does
/// not. Found out before the launch, no target starts. A failure after it
/// cannot take back the start, so the child stays its owner's to end.
#[cfg(not(test))]
fn unnamed() {
    const PREAD: u32 = 17;
    const DUP3: u32 = 292;
    const EIO: u32 = 5;
    unsafe { alarm(30) };
    assert!(!handle_tells_number());
    let mark = Mark::new();
    mark.starts();

    refuse(DUP3, None, EIO);
    let mut child = handles_a_stop();
    let mut other = Command::new("/bin/sleep").arg("30").spawn().unwrap();
    // Above every number of the kernel, and never the same twice.
    assert!(child.id() > 1 << 22 && other.id() > 1 << 22);
    assert_ne!(child.id(), other.id());
    // Nothing is known of its handler. The child is there all the same, and
    // an owner that knows of the handler otherwise can stop it.
    let (here, there) = (Presence::of(&child), Presence::of(&other));
    assert!(!stop_child(&mut child));
    assert!(child.try_wait().unwrap().is_none());
    assert!(here.there() && there.there());
    assert!(terminate_child(&mut child));
    gone(&here);
    assert_eq!(child.wait().unwrap().code(), Some(7));
    assert!(!here.there() && there.there());
    // The end of its owner's interest does not end the child, or hide it.
    drop(other.kill());
    drop(other);
    gone(&there);
    let mut status = 0;
    assert!(unsafe { waitpid(-1, &mut status, 0) } > 0);

    refuse(PREAD, None, EIO);
    let used = children_used();
    let mut lock = Command::new("/proc/self/exe");
    lock.queue_waiter();
    lock.args(["lock", "fixture-sleeper"]);
    for mut command in [mark.target(), lock] {
        let error = command.spawn().err().unwrap();
        assert_eq!(error.raw_os_error(), Some(EIO as i32));
    }
    assert_eq!(unsafe { waitpid(-1, &mut status, 1) }, -1);
    assert_eq!(children_used(), used);
    assert!(!mark.started());
}

/// What all children that this process has waited for have used. Any child
/// that existed and was reaped, however briefly it ran, changes it.
#[cfg(not(test))]
fn children_used() -> [i64; 18] {
    const RUSAGE_CHILDREN: i32 = -1;
    let mut usage = [0i64; 18];
    // SAFETY: storage of the size of the C library's `struct rusage`.
    assert_eq!(unsafe { getrusage(RUSAGE_CHILDREN, &mut usage) }, 0);
    usage
}

/// A target that shows in the file system that it has started to run.
#[cfg(not(test))]
struct Mark(std::path::PathBuf);

#[cfg(not(test))]
impl Mark {
    fn new() -> Self {
        let name = format!("gaudium-process-check-{}.mark", unsafe { getpid() });
        let mark = Self(std::env::temp_dir().join(name));
        let _ = std::fs::remove_file(&mark.0);
        mark
    }

    fn target(&self) -> Command {
        let mut command = Command::new("/proc/self/exe");
        command.arg("fixture-mark").arg(&self.0);
        command
    }

    /// Whether a target has run. This takes no descriptor.
    fn started(&self) -> bool {
        std::fs::metadata(&self.0).is_ok()
    }

    /// A launch with enough descriptors does start the same target.
    fn starts(&self) {
        assert!(self.target().status().unwrap().success());
        assert!(self.started());
        std::fs::remove_file(&self.0).unwrap();
    }
}

/// Lowers the descriptor limit and takes every descriptor that is left.
#[cfg(not(test))]
fn fill_table() -> Vec<std::fs::File> {
    const RLIMIT_NOFILE: i32 = 7;
    let mut limit = [0u64; 2];
    assert_eq!(unsafe { getrlimit(RLIMIT_NOFILE, &mut limit) }, 0);
    limit[0] = limit[1].min(64);
    assert_eq!(unsafe { setrlimit(RLIMIT_NOFILE, &limit) }, 0);
    let mut fill = Vec::new();
    full(&mut fill);
    fill
}

/// Takes every free descriptor.
#[cfg(not(test))]
fn full(fill: &mut Vec<std::fs::File>) {
    loop {
        match std::fs::File::open("/dev/null") {
            Ok(file) => fill.push(file),
            Err(e) => return assert_eq!(e.raw_os_error(), Some(EMFILE)),
        }
    }
}

#[cfg(not(test))]
const EMFILE: i32 = 24;

/// The descriptors a launch needs: the handle of its child and, where only
/// procfs tells the child's number, two more until the child has it.
#[cfg(not(test))]
fn launch_takes() -> usize {
    if handle_tells_number() {
        1
    } else {
        3
    }
}

/// The first launch of a process finds out how the kernel numbers a child.
/// With too few descriptors it fails like any other, and no target starts.
#[cfg(not(test))]
fn first_launch() {
    unsafe { alarm(30) };
    let (mark, takes) = (Mark::new(), launch_takes());
    let mut fill = fill_table();
    let mut status = 0;
    let none = children_used();
    for free in 0..takes {
        fill.truncate(fill.len() - free);
        let error = mark.target().spawn().err().unwrap();
        assert_eq!(error.raw_os_error(), Some(EMFILE));
        assert_eq!(unsafe { waitpid(-1, &mut status, 1) }, -1);
        assert!(!mark.started());
        // No child was created and ended either: none has used anything.
        assert_eq!(children_used(), none);
        full(&mut fill);
    }
    fill.truncate(fill.len() - takes);
    mark.starts();
    assert_eq!(unsafe { waitpid(-1, &mut status, 1) }, -1);
}

/// What children get from a thread that blocks SIGUSR1 and SIGTERM and
/// ignores SIGTERM. A worker gets all of it, as from the Rust library. A
/// queue waiter gets it without what would keep SIGTERM from ending it.
#[cfg(not(test))]
fn signals_of_children() {
    unsafe { alarm(30) };
    assert_ne!(unsafe { signal(SIGTERM as i32, SIG_IGN) }, usize::MAX);
    let mine = block(&[SIGUSR1, SIGTERM])[0] | bit(SIGUSR1) | bit(SIGTERM);
    let report = |waiter: bool| {
        let mut command = Command::new("/proc/self/exe");
        if waiter {
            command.queue_waiter();
        }
        let output = command.args(["lock", "fixture-signals"]).output().unwrap();
        assert!(output.status.success());
        (
            signal_set(&output.stdout, "SigBlk:"),
            signal_set(&output.stdout, "SigIgn:"),
        )
    };
    let (blocked, ignored) = report(false);
    assert_eq!(blocked, mine);
    assert!(has(ignored, SIGTERM));
    let (blocked, ignored) = report(true);
    assert_eq!(blocked, mine & !bit(SIGTERM));
    assert!(!has(ignored, SIGTERM));

    // So the owner's stop ends a waiter at once, while the same signal
    // stays pending for a worker until the worker opens its mask.
    let sleeper = |waiter: bool| {
        let mut command = Command::new("/proc/self/exe");
        if waiter {
            command.queue_waiter();
        }
        command
            .args(["lock", "fixture-sleeper"])
            .stdout(Stdio::null())
            .spawn()
            .unwrap()
    };
    let mut waiter = sleeper(true);
    waiter.terminate().unwrap();
    assert_eq!(waiter.wait().unwrap().to_string(), "signal: 15");
    let mut worker = sleeper(false);
    worker.terminate().unwrap();
    std::thread::sleep(Duration::from_millis(50));
    assert!(worker.try_wait().unwrap().is_none());
    worker.kill().unwrap();
    assert_eq!(worker.wait().unwrap().to_string(), "signal: 9");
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
/// has. A launch there fails while no child exists, so its target never runs.
#[cfg(not(test))]
fn descriptors() {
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
    let (mark, takes) = (Mark::new(), launch_takes());
    let mut fill = fill_table();

    // No launch can get its handle: it fails and leaves no process.
    let refused = |mut command: Command| command.spawn().err().unwrap().raw_os_error();
    assert_eq!(refused(Command::new("/bin/true")), Some(EMFILE));
    assert_eq!(refused(Command::new("true")), Some(EMFILE));
    assert_eq!(refused(mark.target()), Some(EMFILE));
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
    assert!(!mark.started());

    // Both children are ended and reaped with no descriptor to spare.
    // Each reaped child gives exactly its handle back. Looking whether they
    // are there takes no descriptor either.
    let filled = fill.len();
    let seen = Presence::of(&plain);
    assert!(seen.there());
    drop(seen);
    assert!(held.try_wait().unwrap().is_none());
    held.kill().unwrap();
    assert_eq!(held.wait().unwrap().to_string(), "signal: 9");
    full(&mut fill);
    assert_eq!(fill.len(), filled + 1);
    plain.terminate().unwrap();
    assert_eq!(plain.wait().unwrap().to_string(), "signal: 15");
    full(&mut fill);
    assert_eq!(fill.len(), filled + 2);

    // With fewer descriptors than a launch takes, it fails while its child
    // does not exist: nothing is there to wait for, the target has not
    // started and every descriptor is back.
    let mut status = 0;
    let free = |fill: &mut Vec<std::fs::File>, count: usize| fill.truncate(fill.len() - count);
    let used = children_used();
    for short in 1..takes {
        free(&mut fill, short);
        assert_eq!(refused(mark.target()), Some(EMFILE));
        assert_eq!(unsafe { waitpid(-1, &mut status, 1) }, -1);
        assert!(!mark.started());
        // No child was created and ended either: none has used anything more.
        assert_eq!(children_used(), used);
        full(&mut fill);
        assert_eq!(fill.len(), filled + 2);
    }
    // With exactly as many, the same target starts.
    free(&mut fill, takes);
    mark.starts();
    full(&mut fill);
    assert_eq!(fill.len(), filled + 2);

    // The child keeps one descriptor, its handle, and is known by its own
    // number.
    free(&mut fill, takes);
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
    // A launch that fails in the child returns its descriptors as well.
    free(&mut fill, takes);
    assert_eq!(refused(Command::new("/dev/null/missing")), Some(20));
    full(&mut fill);
    assert_eq!(fill.len(), filled + 2);
    free(&mut fill, takes);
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
fn parent_death(case: &str) {
    use std::io::{BufRead, BufReader};

    // Adopt the orphan so we can check its actual cause of death without
    // inferring it from timing or a disappearing procfs entry.
    const PR_SET_CHILD_SUBREAPER: i32 = 36;
    assert_eq!(
        unsafe { prctl(PR_SET_CHILD_SUBREAPER, 1usize, 0usize, 0usize, 0usize) },
        0
    );
    let mut parent = Command::new("/proc/self/exe")
        .arg(case)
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
