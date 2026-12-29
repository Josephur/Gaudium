//! Process behavior shared by the native and Cargo host builds. CPU-only.
use gaudium_both::process::{Command, Stdio};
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
    let mut sleeper = Command::new("/bin/sleep").arg("30").spawn().unwrap();
    sleeper.kill().unwrap();
    assert_eq!(sleeper.wait().unwrap().code(), None);
    assert!(!sleeper.wait().unwrap().success());
    assert_eq!(Command::new("/bin/false").status().unwrap().code(), Some(1));
    assert!(Command::new("/dev/null/missing").spawn().is_err());
    assert!(Command::new("/bin/true").arg("bad\0arg").spawn().is_err());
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
    for case in ["fixture-closed", "fixture-reaped"] {
        assert!(Command::new("/proc/self/exe")
            .arg(case)
            .status()
            .unwrap()
            .success());
    }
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
