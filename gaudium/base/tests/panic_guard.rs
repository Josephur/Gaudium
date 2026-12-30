//! Every way in which Rattle code ends its thread leaves the process a way out in order, and the process never ends
//! while it may have a card. Each case runs in a process of its own: this test program again, with the case in its
//! environment.
// (not `required-features`: a runner that asks for every test program by name would then fail without the feature)
#![cfg(all(any(feature = "rattle-trial", not(feature = "openrattle-native")), target_os = "linux", target_arch = "x86_64"))]
use gaudium_both::{panic_guard, signals};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering::SeqCst};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const CASE: &str = "GAUDIUM_TEST_PANIC_CASE";
/// The limit of the way out in the cases that use it up.
const SHORT: Duration = Duration::from_millis(500);

extern "C" fn foreign(_: i32) {}

/// A file, for a run by hand: the runtime's own logger, whose loader takes the handlers in place of the stand-in here.
const LOGGER: &str = "GAUDIUM_TEST_LOGGER_LIBRARY";

/// What the loader of the card's runtime does to the handlers.
#[allow(unsafe_code)]
fn take_the_handlers() {
    extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
        fn dlopen(file: *const std::ffi::c_char, flags: i32) -> *mut std::ffi::c_void;
    }
    if let Ok(file) = std::env::var(LOGGER) {
        let file = std::ffi::CString::new(file).unwrap();
        // SAFETY: a library whose constructor may run in this process of a case.
        assert!(!unsafe { dlopen(file.as_ptr(), 0x102) }.is_null());
        return;
    }
    for sig in [1, 3, 4, 5, 6, 7, 8, 11, 15] {
        // SAFETY: the handler does nothing.
        unsafe { signal(sig, foreign as extern "C" fn(i32) as usize) };
    }
}

/// `file` mapped and closed, as the runtime leaves a device whose memory is still in use.
#[allow(unsafe_code)]
fn map(file: &Path) -> impl FnOnce() {
    use std::os::fd::AsRawFd;
    extern "C" {
        fn mmap(at: *mut std::ffi::c_void, n: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut std::ffi::c_void;
        fn munmap(at: *mut std::ffi::c_void, n: usize) -> i32;
    }
    let f = std::fs::File::open(file).unwrap();
    // SAFETY: a private read-only mapping of a file of one page.
    let at = unsafe { mmap(std::ptr::null_mut(), 4096, 1, 2, f.as_raw_fd(), 0) };
    let at = at as usize;
    assert_ne!(at, usize::MAX);
    // SAFETY: the mapping made above, which nobody else has.
    move || assert_eq!(unsafe { munmap(at as *mut _, 4096) }, 0)
}

#[inline(never)]
fn deeper(n: u64) -> u64 {
    if n == u64::MAX {
        return n;
    }
    let here = std::hint::black_box([n; 128]);
    deeper(n + 1) + here[n as usize % 128]
}

/// The kernel's `stack_t`.
#[repr(C)]
struct Stack(*mut std::ffi::c_void, i32, usize);

extern "C" {
    fn sigaltstack(new: *const Stack, old: *mut Stack) -> i32;
}

/// How large this thread's other stack for signals is, 0 for none.
#[allow(unsafe_code)]
fn other_stack() -> usize {
    let mut now = Stack(std::ptr::null_mut(), 0, 0);
    // SAFETY: only asks.
    assert_eq!(unsafe { sigaltstack(std::ptr::null(), &mut now) }, 0);
    if now.1 & 2 == 0 { now.2 } else { 0 }
}

#[allow(unsafe_code)]
fn without_other_stack() {
    // SAFETY: takes the stack away; no handler runs on it. (2: SS_DISABLE)
    assert_eq!(unsafe { sigaltstack(&Stack(std::ptr::null_mut(), 2, 0), std::ptr::null_mut()) }, 0);
}

/// A fault of code below Rust. Says where, if that is known ahead of it.
#[allow(unsafe_code)]
fn fault(what: &str, dir: &Path) {
    match what {
        "divide" => {
            // SAFETY: divides by zero, which raises SIGFPE.
            unsafe { std::arch::asm!("div {0:e}", in(reg) 0u32, inout("eax") 1u32 => _, inout("edx") 0u32 => _) }
        }
        "cut" => {
            use std::os::fd::AsRawFd;
            extern "C" {
                fn mmap(at: *mut std::ffi::c_void, n: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut std::ffi::c_void;
            }
            let file = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(dir.join("cut")).unwrap();
            file.set_len(4096).unwrap();
            // SAFETY: a shared read-only mapping of a file of one page, which is still mapped when it is read.
            let at = unsafe { mmap(std::ptr::null_mut(), 4096, 1, 1, file.as_raw_fd(), 0) } as *const u8;
            file.set_len(0).unwrap();
            println!("the fault is at {:#018x}", at as usize + 100);
            // SAFETY: raises SIGBUS, since the page is no longer in the file.
            unsafe { at.add(100).read_volatile() };
        }
        // SAFETY: raises SIGILL and touches nothing.
        "ill" => unsafe { std::arch::asm!("ud2") },
        "null" => {
            println!("the fault is at {:#018x}", 0);
            // SAFETY: raises SIGSEGV, since nothing is mapped there.
            unsafe { std::hint::black_box(std::ptr::null::<u8>()).read_volatile() };
        }
        // (the processor takes no such address, and the kernel does not say which it was)
        // SAFETY: raises SIGSEGV.
        "wild" => unsafe {
            std::hint::black_box((1usize << 63) as *const u8).read_volatile();
        },
        "stack" => {
            assert_ne!(other_stack(), 0, "the standard library gave this thread no stack for the handler");
            println!("{}", deeper(1));
        }
        // a thread that the standard library did not start, or not with a stack for the handler
        "own-stack" => {
            without_other_stack();
            panic_guard::opening().unwrap().closed(true);
            assert_eq!(other_stack(), 64 << 10);
            println!("{}", deeper(1));
        }
        _ => unreachable!("{what}"),
    }
}

fn this_thread() -> u32 {
    std::fs::read_link("/proc/thread-self").unwrap().file_name().unwrap().to_str().unwrap().parse().unwrap()
}

/// Waits for a file with content: the other process creates it a moment before it writes the text.
fn until(file: &Path) {
    while !file.metadata().is_ok_and(|m| m.len() > 0) {
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Not a test of its own: does nothing without a case. The case is what is wrong, the kind of the panic, and a folder.
#[test]
#[allow(unsafe_code)]
fn child() {
    static QUEUED: AtomicU32 = AtomicU32::new(0);
    static PANICS: AtomicU32 = AtomicU32::new(0);
    static HELD: Mutex<()> = Mutex::new(());
    let Ok(case) = std::env::var(CASE) else { return };
    let [how, kind, dir] = case.splitn(3, ' ').collect::<Vec<_>>()[..] else { panic!("{case}") };
    let (kind, dir, hangs): (u32, _, _) = (kind.parse().unwrap(), PathBuf::from(dir), how.starts_with("hangs"));
    signals::install();
    panic_guard::install().unwrap();
    take_the_handlers();
    signals::reassert();
    // (in the case `race` the kind is the limit)
    let limit = if hangs || how.starts_with("sent") || ["second-watch-safe", "owner-faults"].contains(&how) { SHORT } else { Duration::from_secs(20) };
    let (kind, limit) = if how == "race" { (0, Duration::from_micros(200 * kind as u64)) } else { (kind, limit) };
    panic_guard::set_limit(limit);
    // (a server is not alone: there a stop from outside may come too)
    if !how.contains("server") {
        panic_guard::only_the_guard_may_stop();
    }
    match how {
        "late-line" | "late-before-end" => panic_guard::watch_is_late_for_test(),
        "second-watch-open" => panic_guard::panic_in_watch_while_open_for_test(),
        "second-watch-safe" => panic_guard::panic_in_watch_when_safe_for_test(),
        "second-leave-open" => panic_guard::panic_in_leave_while_open_for_test(),
        "second-leave-safe" => panic_guard::panic_in_leave_when_safe_for_test(),
        _ => {}
    }
    if how == "parent-child-ext-main" || how == "parent-child-own-main" {
        use std::io::{Read, Write};
        use std::os::fd::{AsFd, OwnedFd};
        use std::os::unix::net::UnixStream;
        // Parent holds no in-process card (`card_taken() == false`); a child worker holds it.
        let (mut ours, theirs) = UnixStream::pair().unwrap();
        let mut worker = Command::new("sh")
            .args(["-c", "printf R; cat >/dev/null"])
            .stdin(Stdio::from(OwnedFd::from(theirs)))
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let note = panic_guard::started_a_worker(worker.id(), ours.as_fd());
        let mut ready = [0u8; 1];
        worker.stdout.as_mut().unwrap().read_exact(&mut ready).unwrap();
        assert_eq!(&ready, b"R");
        if how == "parent-child-own-main" {
            // Note: Rust's `#[test]` harness runs `child()` on a worker thread, while the real
            // process main thread (`tid == getpid()`) waits in the harness. Deliver an own-process
            // SIGILL (`si_pid == getpid()`) directly to `tid == getpid()` so `no_way_out()` sees
            // `STATE.own == 1 && STATE.thread == getpid()` and parks the real main thread.
            extern "C" {
                fn getpid() -> i32;
                fn syscall(number: std::ffi::c_long, ...) -> std::ffi::c_long;
            }
            const SYS_TGKILL: std::ffi::c_long = 234;
            // SAFETY: delivers in-process SIGILL to our own main thread (`tid == pid`).
            let pid = unsafe { getpid() };
            assert_eq!(unsafe { syscall(SYS_TGKILL, pid, pid, 4i32) }, 0);
            // Keep the child worker open so only the guard's `no_way_out()` + `let_go()` can release it.
            std::thread::sleep(Duration::from_secs(15));
            return;
        }
        let _ = std::fs::write(dir.join("ready"), "1");
        while !signals::term_requested() {
            std::thread::sleep(Duration::from_millis(5));
        }
        let _ = ours.write_all(b"");
        let _ = ours.shutdown(std::net::Shutdown::Both);
        if let Some(n) = note {
            panic_guard::worker_ended(n);
        }
        assert!(worker.wait().unwrap().success());
        let hit = panic_guard::first_hit().map(|h| (h.signal, h.own, h.thread));
        println!("hit: {hit:?} asked: {}", panic_guard::asked_to_stop());
        return;
    }
    let card = panic_guard::opening().unwrap();
    let start = Instant::now();
    // the cases where somebody else sends a signal
    let how_waits = how.starts_with("sent");
    let mut restart_pipe: Option<(i32, i32, std::sync::Arc<std::sync::atomic::AtomicBool>, std::thread::JoinHandle<(isize, u8)>)> = None;
    if how == "sent-ill-restart" || how == "sent-trap-restart" {
        extern "C" {
            fn pipe2(fds: *mut i32, flags: i32) -> i32;
            fn read(fd: i32, buf: *mut std::ffi::c_void, n: usize) -> isize;
        }
        let mut fds = [0i32; 2];
        // SAFETY: `fds` has room for 2 file descriptors.
        assert_eq!(unsafe { pipe2(fds.as_mut_ptr(), 0o2_000_000) }, 0);
        let (rd, wr) = (fds[0], fds[1]);
        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let done_r = std::sync::Arc::clone(&done);
        let ready = dir.join("ready");
        let handle = std::thread::spawn(move || {
            std::fs::write(ready, this_thread().to_string()).unwrap();
            let mut byte = 0u8;
            // SAFETY: raw `read(2)` on our own pipe; without SA_RESTART an outside signal breaks it with EINTR.
            let n = unsafe { read(rd, (&mut byte as *mut u8).cast(), 1) };
            done_r.store(true, SeqCst);
            (n, byte)
        });
        restart_pipe = Some((rd, wr, done, handle));
    } else if how_waits {
        std::fs::write(dir.join("ready"), "1").unwrap();
    }
    let ran_after_raise = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let ran_after_raise_w = std::sync::Arc::clone(&ran_after_raise);
    let raise_sig: Option<i32> = match how {
        "raise-ill" => Some(4),
        "raise-trap" => Some(5),
        "raise-bus" | "late-before-end" => Some(7),
        "raise-fpe" => Some(8),
        "raise-segv" => Some(11),
        _ => None,
    };
    // "twice-<first>-<second>", "owner-faults": the owner of the card
    let twice = how.strip_prefix("twice-").and_then(|t| t.split_once('-'));
    let own_fault = how.strip_prefix("fault-").or(twice.map(|(first, _)| first)).map(|what| (what.to_string(), dir.clone()));
    std::thread::spawn(move || {
        let _held = hangs.then(|| HELD.lock().unwrap());
        PANICS.store(this_thread(), SeqCst);
        while QUEUED.load(SeqCst) == 0 || how_waits {
            std::thread::yield_now();
        }
        if let Some(sig) = raise_sig {
            extern "C" {
                fn raise(sig: i32) -> i32;
            }
            // SAFETY: intentionally exercises in-process `raise(SIGILL|SIGTRAP)`.
            unsafe { raise(sig) };
            ran_after_raise_w.store(true, SeqCst);
            return;
        }
        match own_fault {
            Some((what, dir)) => fault(&what, &dir),
            None => {
                gaudium_both::trial_panic(kind);
            }
        }
        println!("no panic");
        std::process::abort();
    });
    // the owner of a card: work queued all the time, until a stop is asked
    while !signals::term_requested() {
        QUEUED.store(5, SeqCst);
        std::thread::sleep(Duration::from_millis(1));
        assert!(start.elapsed() < Duration::from_secs(20), "no stop was asked");
    }
    if let Some((rd, wr, done, handle)) = restart_pipe {
        extern "C" {
            fn write(fd: i32, buf: *const std::ffi::c_void, n: usize) -> isize;
            fn close(fd: i32) -> i32;
        }
        std::thread::sleep(Duration::from_millis(100));
        assert!(!done.load(SeqCst), "{how}: blocked read(2) broke out after outside signal");
        let b = b'K';
        // SAFETY: valid pipe write fd and 1-byte buffer.
        assert_eq!(unsafe { write(wr, (&b as *const u8).cast(), 1) }, 1);
        assert_eq!(handle.join().unwrap(), (1, b'K'));
        // SAFETY: closes our own pipe fds.
        unsafe {
            close(rd);
            close(wr);
        }
    }
    if raise_sig.is_some() && how != "late-before-end" {
        let tid = PANICS.load(SeqCst) as i32;
        while !panic_guard::is_parked(tid) {
            assert!(start.elapsed() < Duration::from_secs(10), "{how}: thread never parked");
            std::thread::sleep(Duration::from_millis(2));
        }
        std::thread::sleep(Duration::from_millis(30));
        assert!(!ran_after_raise.load(SeqCst), "{how}: thread continued past raise");
    }
    let hit = panic_guard::first_hit();
    println!("hit: {}", hit.map_or("none".into(), |h| format!("{} own {} there {}", h.signal, h.own, h.thread == PANICS.load(SeqCst) as i32)));
    println!("stops: guard {} outside {}", panic_guard::asked_to_stop(), signals::stops_from_outside());
    assert_eq!(panic_guard::opening().map(|c| c.closed(true)).is_err(), hit.is_some(), "a card was opened behind a panic");
    // the way out is under way, and the card is still open
    if let Some(second) = twice.map(|(_, second)| second).or((how == "sent-then-null").then_some("null")) {
        let (at, second, dir) = (std::sync::Arc::new(AtomicU32::new(0)), second.to_string(), dir.clone());
        let its = std::sync::Arc::clone(&at);
        std::thread::spawn(move || {
            its.store(this_thread(), SeqCst);
            fault(&second, &dir);
        });
        while !panic_guard::is_parked(at.load(SeqCst) as i32) {
            assert!(start.elapsed() < Duration::from_secs(10), "{how}: the second thread never parked");
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    if how == "owner-faults" {
        fault("null", &dir);
    }
    let (device, freed) = (dir.join("accel/accel0"), dir.join("freed"));
    // what still has the card when the owner is through, or hangs, and gives it back once the test says so
    let mut card = Some(card);
    match how.trim_start_matches("hangs") {
        "+open" | "open" => {
            let card = card.take().unwrap();
            std::thread::spawn(move || (until(&freed), card.closed(true)));
        }
        // the owner looked at the stops and closes its card now. A stop from outside comes before that is through
        "late-term" | "late-term-server" => {
            assert_eq!(signals::stops_from_outside(), 0);
            std::fs::write(dir.join("ready"), "1").unwrap();
            while signals::stops_from_outside() == 0 {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        "dropped" | "second-leave-open" => drop(card.take()),
        "second-watch-safe" => {
            // Close the card, then hang past `SHORT` so `watch` reaches `hold_the_process()` with no card open.
            card.take().unwrap().closed(true);
            let _wait = HELD.lock().unwrap();
            loop {
                std::thread::sleep(Duration::from_secs(60));
            }
        }
        // a worker's card, say: this process closes its own as it should
        "close-failed" => panic_guard::close_failed(),
        "+device" | "device" => {
            let f = std::fs::File::open(&device).unwrap();
            std::thread::spawn(move || (until(&freed), drop(f)));
        }
        "+mapped" | "mapped" => {
            let free = map(&device);
            std::thread::spawn(move || (until(&freed), free()));
        }
        "+child" | "child" => {
            let mut worker = Command::new("sh").args(["-c", "until [ -e \"$0\" ]; do sleep 0.01; done"]).arg(&freed).spawn().unwrap();
            std::thread::spawn(move || worker.wait());
        }
        _ => {}
    }
    if let Some(card) = card {
        card.closed(how != "failed");
    }
    if how == "late-before-end" {
        extern "C" {
            fn _exit(code: i32) -> !;
        }
        // SAFETY: exercises the forced-exit path (`server/fault_exit.rs`) with a late watcher (#1158).
        unsafe { _exit(panic_guard::before_the_end(75)) }
    }
    let _wait = HELD.lock().unwrap();
    while QUEUED.load(SeqCst) > 0 {
        std::thread::sleep(Duration::from_millis(1));
        QUEUED.fetch_sub(1, SeqCst);
    }
    println!("the owner is through");
    assert_ne!(how, "error", "the program ends with an error");
}

/// A case under way, and the files that what it writes goes to.
struct Case {
    child: Child,
    dir: PathBuf,
    start: Instant,
}

impl Case {
    #[allow(unsafe_code)]
    fn new(how: &str, kind: usize) -> Self {
        use std::os::unix::process::CommandExt;
        extern "C" {
            fn signal(sig: i32, handler: usize) -> usize;
        }
        let mut run = Command::new(std::env::current_exe().unwrap());
        // Reset inherited SIGHUP/SIGQUIT ignores so positive tests do not depend on the caller's shell (#1168).
        // SAFETY: async-signal-safe reset of SIGHUP (1) and SIGQUIT (3) to SIG_DFL (0) before exec.
        unsafe {
            run.pre_exec(|| {
                signal(1, 0);
                signal(3, 0);
                Ok(())
            });
        }
        Self::by(run, how, kind)
    }

    /// `run`: what starts the case.
    fn by(mut run: Command, how: &str, kind: usize) -> Self {
        let dir = std::env::temp_dir().join(format!("gaudium-panic-guard-{}-{how}-{kind}", std::process::id()));
        std::fs::create_dir_all(dir.join("accel")).unwrap();
        std::fs::write(dir.join("accel/accel0"), [0; 4096]).unwrap();
        let file = |name| Stdio::from(std::fs::File::create(dir.join(name)).unwrap());
        // (ahead of the start: on a busy machine the child has run for a while when `spawn` returns)
        let start = Instant::now();
        let child = run
            .args(["--exact", "child", "--nocapture", "--test-threads=1"])
            .env(CASE, format!("{how} {kind} {}", dir.display()))
            .stdout(file("out"))
            .stderr(file("err"))
            .spawn()
            .unwrap();
        Self { child, dir, start }
    }

    fn read(&self, name: &str) -> String {
        std::fs::read_to_string(self.dir.join(name)).unwrap()
    }

    /// Its exit code, standard error and output, and how long it took.
    fn end(mut self) -> (Option<i32>, String, String, Duration) {
        while self.child.try_wait().unwrap().is_none() {
            if self.start.elapsed() > Duration::from_secs(30) {
                self.child.kill().unwrap();
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        let took = self.start.elapsed();
        let all = (self.child.wait().unwrap().code(), self.read("err"), self.read("out"), took);
        std::fs::remove_dir_all(&self.dir).unwrap();
        all
    }
}

#[test]
fn every_kind_of_panic_ends_in_order() {
    let runs: Vec<_> = (0..gaudium_both::TRIAL_PANICS.len()).map(|k| Case::new("ordered", k)).collect();
    let signal = ["SIGILL", "SIGILL", "SIGTRAP", "SIGILL", "SIGILL", "SIGABRT"];
    for (k, r) in runs.into_iter().enumerate() {
        let (code, err, out, took) = r.end();
        let name = gaudium_both::TRIAL_PANICS[k];
        println!("{name}: {code:?} after {took:?}: {}", err.lines().find(|l| l.contains("gaudium: a panic")).unwrap_or("-"));
        assert_eq!(code, Some(panic_guard::EXIT_CODE), "{name}: {err}{out}");
        assert!(out.contains("the owner is through") && !out.contains("no panic"), "{name}: {out}");
        let number = [4, 4, 5, 4, 4, 6][k];
        assert!(out.contains(&format!("hit: {number} own true there true")) && out.contains("stops: guard true outside 0"), "{name}: {out}");
        assert!(err.contains(&format!("gaudium: a panic ({}", signal[k])) && err.contains("went well") && !err.contains("NOT IN ORDER"), "{name}: {err}");
        assert!(took < Duration::from_secs(10), "{name}: {took:?}");
    }
}

/// The program is through before the guard's thread has written a word: the panic is still named, once.
#[test]
fn a_quick_end_still_names_the_panic() {
    let (code, err, out, _) = Case::new("late-line", 0).end();
    assert_eq!(code, Some(panic_guard::EXIT_CODE), "{err}{out}");
    assert_eq!(err.matches("gaudium: a panic (SIGILL").count(), 1, "{err}");
    assert!(err.find("a panic (SIGILL") < err.find("went well"), "{err}");

    let (code, err, out, _) = Case::new("late-before-end", 0).end();
    assert_eq!(code, Some(panic_guard::EXIT_NOT_IN_ORDER), "{err}{out}");
    assert_eq!(err.matches("gaudium: a panic (SIGBUS").count(), 1, "{err}");
}

/// Neither the limit nor the end of the program ends the process while something in it may have a card.
#[test]
fn the_process_stays_while_it_may_have_a_card() {
    let whys = [("open", "is not confirmed"), ("device", "device of a card open"), ("mapped", "memory of a card mapped"), ("child", "a child process is still there")];
    let cases = whys.iter().flat_map(|&(how, why)| [(how.to_string(), why, false), (format!("hangs+{how}"), why, true)]);
    let mut runs: Vec<_> = cases.map(|(how, why, hangs)| (Case::new(&how, 0), how, why, hangs)).collect();
    // each says that it stays, and does
    for (run, how, ..) in &mut runs {
        while !run.read("err").contains("The process stays") {
            assert!(run.child.try_wait().unwrap().is_none() && run.start.elapsed() < Duration::from_secs(20), "{how}: {}", run.read("err"));
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    std::thread::sleep(3 * SHORT);
    for (run, how, ..) in &mut runs {
        assert!(run.child.try_wait().unwrap().is_none(), "{how}: ended with a card: {}", run.read("err"));
        std::fs::write(run.dir.join("freed"), "1").unwrap();
    }
    for (run, how, why, hangs) in runs {
        let (code, err, out, _) = run.end();
        assert_eq!(code, Some(panic_guard::EXIT_NOT_IN_ORDER), "{how}: {err}{out}");
        assert!(err.contains(why) && !err.contains("went well"), "{how}: {err}");
        assert_eq!((err.contains("did not end in time"), out.contains("the owner is through")), (hangs, !hangs), "{how}: {err}{out}");
    }
}

#[test]
fn a_way_out_that_goes_wrong_has_a_code_of_its_own() {
    let runs = ["hangs", "failed", "close-failed", "error"].map(|how| (how, Case::new(how, 0)));
    for (how, run) in runs {
        let (code, err, out, took) = run.end();
        assert_eq!(code, Some(panic_guard::EXIT_NOT_IN_ORDER), "{how}: {err}{out}");
        assert!(err.contains("NOT IN ORDER") && !err.contains("went well"), "{how}: {err}");
        assert_eq!((err.contains("did not end in time"), took >= SHORT && how == "hangs"), (how == "hangs", how == "hangs"), "{how}: {took:?} {err}");
    }
}

/// A panic and a stop that somebody else sent can be told from the guard's.
#[test]
fn signals_from_outside_are_not_the_guards() {
    for (how, signal, hit, stops, code) in [
        // external SIGILL records the hit, rings the bell, and returns without parking the owner
        ("sent-ill", "ILL", "hit: 4 own false", "guard true outside 0", panic_guard::EXIT_CODE),
        ("sent-bus", "BUS", "hit: 7 own false", "guard true outside 0", panic_guard::EXIT_CODE),
        ("sent-fpe", "FPE", "hit: 8 own false", "guard true outside 0", panic_guard::EXIT_CODE),
        ("sent-segv", "SEGV", "hit: 11 own false", "guard true outside 0", panic_guard::EXIT_CODE),
        // a thread's own fault behind it
        ("sent-then-null", "ILL", "hit: 4 own false", "guard true outside 0", panic_guard::EXIT_NOT_IN_ORDER),
        ("sent-term", "TERM", "hit: none", "guard false outside 1", 0),
        ("sent-hup", "HUP", "hit: none", "guard false outside 1", 0),
        ("sent-quit", "QUIT", "hit: none", "guard false outside 1", 0),
        // behind every look at the stops, while the card closes
        ("late-term", "TERM", "hit: 4 own true", "guard true outside 0", panic_guard::EXIT_NOT_IN_ORDER),
        ("late-term-server", "TERM", "hit: 4 own true", "guard true outside 0", panic_guard::EXIT_CODE),
    ] {
        let run = Case::new(how, 0);
        until(&run.dir.join("ready"));
        assert!(Command::new("sh").args(["-c", &format!("kill -{signal} {}", run.child.id())]).status().unwrap().success());
        let (ended, err, out, _) = run.end();
        assert_eq!(ended, Some(code), "{how}: {err}{out}");
        assert!(out.contains(hit) && out.contains(stops), "{how}: {err}{out}");
        if ["ILL", "BUS", "FPE", "SEGV"].contains(&signal) {
            assert!(err.contains(&format!("a panic (SIG{signal}: ")) && !err.contains(", at address"), "{how}: {err}");
            assert!(err.contains("(from outside)") && !err.contains("That thread stays parked"), "{how}: {err}");
        }
    }
}

/// `nohup` and a shell's background start: SIGHUP and SIGQUIT stay ignored, also behind the runtime's loader.
#[test]
fn a_signal_ignored_at_the_start_asks_for_nothing() {
    let mut run = Command::new("sh");
    run.args(["-c", "trap '' HUP QUIT; exec \"$0\" \"$@\""]).arg(std::env::current_exe().unwrap());
    let mut run = Case::by(run, "sent-ignored", 0);
    until(&run.dir.join("ready"));
    let send = |signal: &str, to: u32| assert!(Command::new("sh").args(["-c", &format!("kill -{signal} {to}")]).status().unwrap().success());
    send("HUP", run.child.id());
    send("QUIT", run.child.id());
    std::thread::sleep(Duration::from_millis(300));
    assert!(run.child.try_wait().unwrap().is_none() && !run.read("out").contains("hit:"), "{}{}", run.read("err"), run.read("out"));
    send("TERM", run.child.id());
    let (ended, err, out, _) = run.end();
    assert!(ended == Some(0) && out.contains("hit: none") && out.contains("guard false outside 1"), "{ended:?} {err}{out}");
}

/// An outside SIGILL or SIGTRAP restarts a blocked raw read(2) via SA_RESTART while still draining.
#[test]
#[allow(unsafe_code)]
fn outside_panic_signals_restart_blocked_syscalls() {
    extern "C" {
        fn syscall(number: std::ffi::c_long, ...) -> std::ffi::c_long;
    }
    const SYS_TGKILL: std::ffi::c_long = 234;
    for (how, sig) in [("sent-ill-restart", 4), ("sent-trap-restart", 5)] {
        let run = Case::new(how, 0);
        until(&run.dir.join("ready"));
        let tid: i32 = std::fs::read_to_string(run.dir.join("ready")).unwrap().trim().parse().unwrap();
        std::thread::sleep(Duration::from_millis(40));
        // SAFETY: sends outside SIGILL/SIGTRAP directly to child's blocked reader thread.
        assert_eq!(unsafe { syscall(SYS_TGKILL, run.child.id() as i32, tid, sig) }, 0);
        let (ended, err, out, _) = run.end();
        assert_eq!(ended, Some(panic_guard::EXIT_CODE), "{how}: {err}{out}");
        assert!(out.contains(&format!("hit: {sig} own false")) && out.contains("the owner is through"), "{how}: {out}");
        assert!(err.contains("(from outside)") && !err.contains("That thread stays parked"), "{how}: {err}");
    }
}

/// In-process `raise(SIGILL)` and `raise(SIGTRAP)` park the calling thread and drain in order.
#[test]
fn in_process_raise_parks_for_all_panic_signals() {
    for (how, sig) in [("raise-ill", 4), ("raise-trap", 5), ("raise-bus", 7), ("raise-fpe", 8), ("raise-segv", 11)] {
        let (ended, err, out, _) = Case::new(how, 0).end();
        assert_eq!(ended, Some(panic_guard::EXIT_CODE), "{how}: {err}{out}");
        assert!(out.contains(&format!("hit: {sig} own true there true")) && out.contains("the owner is through"), "{how}: {out}");
        assert!(err.contains("That thread stays parked") && err.contains("went well"), "{how}: {err}");
        assert!(!err.contains(", at address"), "{how}: the sender is no address: {err}");
    }
}

/// Faults that the processor raises in code below Rust. The line names the signal and the address.
#[test]
fn a_fault_below_rust_ends_in_order_and_names_its_address() {
    let cases = [("fault-divide", 8, "SIGFPE: "), ("fault-cut", 7, "SIGBUS: "), ("fault-null", 11, "SIGSEGV: "), ("fault-wild", 11, "SIGSEGV: "),
        ("fault-stack", 11, "SIGSEGV: "), ("fault-own-stack", 11, "SIGSEGV: ")];
    for (how, sig, word) in cases {
        let (ended, err, out, _) = Case::new(how, 0).end();
        assert_eq!(ended, Some(panic_guard::EXIT_CODE), "{how}: {err}{out}");
        assert!(out.contains(&format!("hit: {sig} own true there true")) && out.contains("the owner is through"), "{how}: {err}{out}");
        assert!(err.contains(&format!("gaudium: a panic ({word}")) && err.contains(", at address 0x") == (how != "fault-wild") && err.contains("went well"), "{how}: {err}");
        if let Some(at) = out.lines().find_map(|l| l.strip_prefix("the fault is at ")) {
            assert!(err.contains(&format!(", at address {at})")), "{how}: {at}: {err}");
        }
    }
}

/// Behind a fault of memory or arithmetic another thread's fault leaves nothing certain: the owner still closes the card,
/// once, and the way out is not in order. Panics alone, as of several helpers of one step, are no such thing.
#[test]
fn a_second_fault_during_the_way_out_is_never_in_order() {
    for (how, code) in [("twice-null-ill", 71), ("twice-ill-null", 71), ("twice-null-null", 71), ("twice-ill-divide", 71), ("twice-cut-ill", 71), ("twice-ill-stack", 71), ("twice-ill-ill", 70)] {
        let (ended, err, out, took) = Case::new(how, 0).end();
        assert!(ended == Some(code) && out.contains("the owner is through") && took < Duration::from_secs(10), "{how}: {ended:?} {err}{out}");
        assert_eq!((err.contains("another thread faulted"), err.contains("NOT IN ORDER"), err.contains("went well")), (code == 71, code == 71, code == 70), "{how}: {err}");
        assert_eq!(err.matches("gaudium: a panic (").count(), 1, "{how}: {err}");
    }
}

/// The thread that would close the card is the one that faults: nobody can close it, and the process stays.
#[test]
fn a_second_fault_of_the_cards_owner_keeps_the_process() {
    let mut run = Case::new("owner-faults", 0);
    while !run.read("err").contains("The process stays") {
        assert!(run.child.try_wait().unwrap().is_none() && run.start.elapsed() < Duration::from_secs(20), "{}", run.read("err"));
        std::thread::sleep(Duration::from_millis(5));
    }
    std::thread::sleep(3 * SHORT);
    assert!(run.child.try_wait().unwrap().is_none(), "ended with a card: {}", run.read("err"));
    assert!(run.read("err").contains("did not end in time") && !run.read("err").contains("went well"));
    // (no card is there: the test ends its own process)
    run.child.kill().unwrap();
    assert_eq!(run.end().0, None);
}

/// Each thread's own stack for the handler goes with it.
#[test]
#[allow(unsafe_code)]
fn the_stack_for_the_handler_goes_with_its_thread() {
    let maps = || std::fs::read_to_string("/proc/self/maps").unwrap().lines().count();
    let threads = |n: usize| (0..n).for_each(|_| {
        std::thread::spawn(|| {
            let before = other_stack();
            without_other_stack();
            panic_guard::opening().unwrap().closed(true);
            assert!(before != 64 << 10 && other_stack() == 64 << 10);
        }).join().unwrap();
    });
    threads(5);
    let before = maps();
    threads(200);
    assert!(maps() < before + 100, "{before} mappings became {}", maps());
}

/// Regression for #1099: in a parent process whose child worker holds the card (`card_taken() == false`),
/// an outside SIGILL on the main thread (`own == 0`) lets the unparked main thread drain the child and
/// exit `EXIT_CODE` (70) without `NOT IN ORDER` / `Do not kill it`, whereas an own-process SIGILL
/// (`own == 1`) parks the main thread, lets the guard release the child, and exits `EXIT_NOT_IN_ORDER` (71).
#[test]
#[allow(unsafe_code)]
fn outside_sigill_on_parent_main_thread_with_child_worker_exits_cleanly() {
    extern "C" {
        fn syscall(number: std::ffi::c_long, ...) -> std::ffi::c_long;
    }
    const SYS_TGKILL: std::ffi::c_long = 234;
    // 1. Outside SIGILL (`own == 0`) on the real main thread (`tid == pid`) -> not parked -> clean exit 70.
    let run = Case::new("parent-child-ext-main", 0);
    until(&run.dir.join("ready"));
    let pid = run.child.id() as i32;
    std::thread::sleep(Duration::from_millis(20));
    // SAFETY: sends outside SIGILL directly to the child's real main thread (`tid == pid`).
    assert_eq!(unsafe { syscall(SYS_TGKILL, pid, pid, 4i32) }, 0);
    let (ended, err, out, _) = run.end();
    assert_eq!(ended, Some(panic_guard::EXIT_CODE), "parent-child-ext-main: {err}{out}");
    assert!(
        err.contains("(from outside)")
            && err.contains("went well: no card is open")
            && !err.contains("NOT IN ORDER")
            && !err.contains("Do not kill it")
            && !err.contains("That thread stays parked"),
        "parent-child-ext-main stderr:\n{err}"
    );
    assert!(
        out.contains(&format!("hit: Some((4, false, {pid})) asked: true")),
        "parent-child-ext-main stdout:\n{out}"
    );

    // 2. Own-process SIGILL (`own == 1`) -> main thread IS parked -> immediate NOT IN ORDER + exit 71
    // (must NOT wait the full 20 s limit before calling `let_go()`).
    let (ended, err, out, took) = Case::new("parent-child-own-main", 0).end();
    assert_eq!(ended, Some(panic_guard::EXIT_NOT_IN_ORDER), "parent-child-own-main: {err}{out}");
    assert!(took < Duration::from_secs(5), "parent-child-own-main waited too long: {took:?}\n{err}");
    assert!(
        err.contains("That thread stays parked")
            && err.contains("NOT IN ORDER: the parked thread is the program's first"),
        "parent-child-own-main stderr:\n{err}"
    );
}

/// The limit is over at about the time the program ends: one of the two settles how it went, never both.
#[test]
fn the_limit_and_the_end_never_both_have_their_way() {
    let (mut well, mut late) = (0, 0);
    for round in 0..10 {
        let runs: Vec<_> = (0..12).map(|i| Case::new("race", 2 * i + round * 7 % 60)).collect();
        for run in runs {
            let (code, err, out, _) = run.end();
            let (said_well, said_not) = (err.contains("went well"), err.contains("NOT IN ORDER"));
            assert!(said_well != said_not, "{err}{out}");
            assert_eq!(code, Some(if said_well { panic_guard::EXIT_CODE } else { panic_guard::EXIT_NOT_IN_ORDER }), "{err}{out}");
            if said_well { well += 1 } else { late += 1 }
        }
    }
    println!("{well} went well, {late} were late");
    assert!(well > 0 && late > 0, "{well} went well, {late} were late: no race");
}

/// A card whose owner was lost without a word is never given up.
#[test]
fn a_card_that_nobody_closed_keeps_the_process() {
    let mut run = Case::new("dropped", 0);
    while !run.read("err").contains("The process stays") {
        assert!(run.start.elapsed() < Duration::from_secs(20));
        std::thread::sleep(Duration::from_millis(5));
    }
    std::thread::sleep(3 * SHORT);
    assert!(run.child.try_wait().unwrap().is_none());
    // (no card is there: the test ends its own process)
    run.child.kill().unwrap();
    assert_eq!(run.end().0, None);
}

/// A second panic inside the panic guard watcher or `leave` exit handler ends the process immediately
/// with `EXIT_NOT_IN_ORDER` ONLY when no card can be open; while a card is still open it holds the
/// process instead of killing it.
#[test]
fn a_second_panic_in_the_handler_ends_the_process() {
    // 1. Safe cases: no card is open (`hold_the_process()` confirmed) -> immediate EXIT_NOT_IN_ORDER.
    for how in ["second-watch-safe", "second-leave-safe"] {
        let (code, err, out, took) = Case::new(how, 0).end();
        assert_eq!(code, Some(panic_guard::EXIT_NOT_IN_ORDER), "{how}: {err}{out}");
        assert!(
            err.contains("a second panic inside the panic guard ends this process"),
            "{how}: {err}{out}"
        );
        assert!(took < Duration::from_secs(10), "{how}: {took:?}");
    }

    // 2. Second panic in `watch` while card is still open: must NOT kill early; card owner finishes
    //    and closes the card, and `leave()` then exits with EXIT_NOT_IN_ORDER.
    let (code, err, out, took) = Case::new("second-watch-open", 0).end();
    assert_eq!(code, Some(panic_guard::EXIT_NOT_IN_ORDER), "second-watch-open: {err}{out}");
    assert!(out.contains("the owner is through"), "second-watch-open killed before close: {err}{out}");
    assert!(
        err.contains("while a card may be open; holding this process"),
        "second-watch-open: {err}{out}"
    );
    assert!(took < Duration::from_secs(10), "second-watch-open: {took:?}");

    // 3. Second panic in `leave` while card is unconfirmed (`dropped`): must hold the process.
    let mut run = Case::new("second-leave-open", 0);
    while !run.read("err").contains("while a card may be open; holding this process") {
        assert!(
            run.child.try_wait().unwrap().is_none() && run.start.elapsed() < Duration::from_secs(20),
            "second-leave-open ended early or timed out: {}",
            run.read("err")
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    std::thread::sleep(3 * SHORT);
    assert!(run.child.try_wait().unwrap().is_none(), "second-leave-open exited with an open card");
    run.child.kill().unwrap();
    assert_eq!(run.end().0, None);
}
