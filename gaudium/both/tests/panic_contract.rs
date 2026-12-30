//! Native OpenRattle panic-guard contract with a mock card (`tools/rattle/native panic-check`).
//!
//! Exercises real native OpenRattle panics (`panic!`, bounds check, arithmetic overflow, stack
//! overflow, C `abort()`), verifying that in every case:
//! - no new work is submitted after the panic,
//! - in-flight compute, H2D and D2H drain within a bounded time,
//! - host DMA mappings are released strictly AFTER drain completes,
//! - the mock card device (`accel/accel0`) is closed strictly AFTER DMA release,
//! - the panic message and guard diagnostic reach stderr,
//! - the process ends with the guard's failure exit code (`EXIT_CODE` or `EXIT_NOT_IN_ORDER`),
//! - an unconfirmed drain follows the engine's hold-process rule until the card is released, and
//! - a second panic inside the guard (`watch` or `leave`) ends the process immediately without looping.
#![cfg(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64"))]

use gaudium_both::before_a_card;
use gaudium_both::panic_guard::{self, EXIT_CODE, EXIT_NOT_IN_ORDER};
use gaudium_both::process::{Child, Command, Stdio};
use gaudium_both::{signals, threads};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicUsize, Ordering::{Relaxed, SeqCst}};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const ROLE_ENV: &str = "GAUDIUM_NATIVE_PANIC_ROLE";
const DIR_ENV: &str = "GAUDIUM_NATIVE_PANIC_DIR";
const KIND_ENV: &str = "GAUDIUM_NATIVE_PANIC_KIND";
const SHORT: Duration = Duration::from_millis(400);

unsafe extern "C" {
    fn mmap(
        at: *mut std::ffi::c_void,
        n: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut std::ffi::c_void;
    fn munmap(at: *mut std::ffi::c_void, n: usize) -> i32;
    fn abort() -> !;
    fn _exit(code: i32) -> !;
    fn raise(sig: i32) -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
    fn getpid() -> i32;
    fn syscall(number: std::ffi::c_long, ...) -> std::ffi::c_long;
    fn signal(sig: i32, handler: usize) -> usize;
    fn gettid() -> i32;
    fn pipe2(fds: *mut i32, flags: i32) -> i32;
    fn read(fd: i32, buf: *mut std::ffi::c_void, n: usize) -> isize;
    fn write(fd: i32, buf: *const std::ffi::c_void, n: usize) -> isize;
    fn close(fd: i32) -> i32;
    fn pthread_create(
        thread: *mut u64,
        attr: *const std::ffi::c_void,
        start: extern "C" fn(*mut std::ffi::c_void) -> *mut std::ffi::c_void,
        arg: *mut std::ffi::c_void,
    ) -> i32;
    fn pause() -> i32;
    /// C's `div_t`, whose two integers come back in one register.
    fn div(number: i32, by: i32) -> u64;
    fn mprotect(at: *mut std::ffi::c_void, n: usize, prot: i32) -> i32;
    fn getcontext(to: *mut Context) -> i32;
    fn makecontext(of: *mut Context, run: unsafe extern "C" fn() -> i32, arguments: i32, ...);
    fn setcontext(to: *const Context) -> i32;
}

/// Room for glibc's `ucontext_t` (968 bytes). Its stack begins at byte 16 and has its size at byte 32.
#[repr(C, align(16))]
struct Context([usize; 128]);

/// Goes on in C code whose stack is full: Rattle's own check of the stack never sees it. The first push faults, with
/// the stack pointer where the handler could not run either.
fn full_c_stack() -> ! {
    let mut there = Box::new(Context([0; 128]));
    // SAFETY: a new mapping as the stack of a context that runs `pause`. `makecontext` writes to it, then it is closed.
    unsafe {
        let stack = mmap(std::ptr::null_mut(), 1 << 16, 3, 0x22, -1, 0);
        assert_ne!(stack as usize, usize::MAX);
        assert_eq!(getcontext(&mut *there), 0);
        (there.0[1], there.0[2], there.0[4]) = (0, stack as usize, 1 << 16);
        makecontext(&mut *there, pause, 0);
        assert_eq!(mprotect(stack, 1 << 16, 0), 0);
        setcontext(&*there);
    }
    unreachable!()
}

fn read_nothing() -> ! {
    // SAFETY: raises SIGSEGV, since nothing is mapped there.
    unsafe { std::hint::black_box(std::ptr::null::<u8>()).read_volatile() };
    unreachable!()
}

const SYS_TGKILL: std::ffi::c_long = 234;

extern "C" fn foreign_sleep_thread(_: *mut std::ffi::c_void) -> *mut std::ffi::c_void {
    loop {
        // SAFETY: `pause` takes no arguments.
        unsafe { pause() };
    }
}

fn process_tids() -> Vec<(i32, String)> {
    let mut out = Vec::new();
    for entry in fs::read_dir("/proc/self/task").unwrap() {
        let entry = entry.unwrap();
        let Ok(tid) = entry.file_name().to_str().unwrap_or("").parse::<i32>() else {
            continue;
        };
        let comm = fs::read_to_string(entry.path().join("comm"))
            .unwrap_or_default()
            .trim()
            .to_owned();
        out.push((tid, comm));
    }
    out
}

fn send_tgkill(tid: i32, sig: i32) {
    // SAFETY: sends `sig` to thread `tid` in this process.
    unsafe {
        assert_eq!(syscall(SYS_TGKILL, getpid(), tid, sig), 0);
    }
}

extern "C" fn foreign_handler(_: i32) {}

fn take_the_handlers() {
    for sig in [1, 3, 4, 5, 6, 7, 8, 11, 15] {
        // SAFETY: test-only no-op handler, immediately replaced by `signals::reassert`.
        unsafe {
            let handler = std::mem::transmute::<extern "C" fn(i32), usize>(foreign_handler);
            signal(sig, handler);
        }
    }
}

fn append_trace(dir: &Path, event: &str) {
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("trace"))
        .unwrap();
    writeln!(f, "{event}").unwrap();
    let _ = f.flush();
}

fn read_trace(dir: &Path) -> Vec<String> {
    fs::read_to_string(dir.join("trace"))
        .unwrap_or_default()
        .lines()
        .map(str::to_owned)
        .collect()
}

/// Mock Gaudi 2 card device (`<dir>/accel/accel0`) with a live host DMA mapping (`mmap`),
/// tracked `panic_guard::Opened` token, and active compute/H2D/D2H queues.
struct MockCard {
    dir: PathBuf,
    fd: Option<File>,
    dma_ptr: usize,
    opened: Option<panic_guard::Opened>,
    in_flight: bool,
}

impl MockCard {
    fn open(dir: &Path) -> Self {
        before_a_card().unwrap();
        let opened = panic_guard::opening().unwrap();
        let device_path = dir.join("accel/accel0");
        let file = File::open(&device_path).unwrap();
        // SAFETY: private read-only 4 KiB mapping of the mock device file (simulates pinned DMA).
        let ptr = unsafe { mmap(std::ptr::null_mut(), 4096, 1, 2, file.as_raw_fd(), 0) } as usize;
        assert_ne!(ptr, usize::MAX);
        append_trace(dir, "OPEN");
        Self {
            dir: dir.to_path_buf(),
            fd: Some(file),
            dma_ptr: ptr,
            opened: Some(opened),
            in_flight: false,
        }
    }

    fn submit(&mut self) {
        if signals::term_requested() {
            append_trace(&self.dir, "SUBMIT_AFTER_STOP");
            return;
        }
        if !self.in_flight {
            append_trace(&self.dir, "SUBMIT");
            self.in_flight = true;
        }
    }

    /// Strict AGENTS.md §6 rule 6 teardown order:
    /// 1. Drain compute, H2D, D2H
    /// 2. Release DMA mapping strictly AFTER drain
    /// 3. Release card fd and confirm close strictly AFTER DMA unmap
    fn drain_unmap_close(mut self, drain_delay: Duration) {
        std::thread::sleep(drain_delay);
        append_trace(&self.dir, "DRAIN_COMPUTE");
        append_trace(&self.dir, "DRAIN_H2D");
        append_trace(&self.dir, "DRAIN_D2H");
        self.in_flight = false;
        // SAFETY: valid mapping created in `MockCard::open`.
        assert_eq!(unsafe { munmap(self.dma_ptr as *mut _, 4096) }, 0);
        self.dma_ptr = 0;
        append_trace(&self.dir, "UNMAP_DMA");
        drop(self.fd.take());
        append_trace(&self.dir, "CLOSE_CARD");
        if let Some(opened) = self.opened.take() {
            opened.closed(true);
        }
    }
}

fn assert_clean_card_trace(label: &str, dir: &Path) {
    let events = read_trace(dir);
    assert!(
        !events.iter().any(|e| e == "SUBMIT_AFTER_STOP"),
        "{label}: submitted work after stop: {events:?}"
    );
    let expected = [
        "OPEN",
        "SUBMIT",
        "DRAIN_COMPUTE",
        "DRAIN_H2D",
        "DRAIN_D2H",
        "UNMAP_DMA",
        "CLOSE_CARD",
    ];
    let mut pos = 0usize;
    for want in expected {
        let found = events[pos..]
            .iter()
            .position(|e| e == want)
            .unwrap_or_else(|| panic!("{label}: missing {want} in order: {events:?}"));
        pos += found + 1;
    }
}

#[inline(never)]
fn overflow_stack(n: u64) -> u64 {
    let buf = [n as u8; 4096];
    let next = overflow_stack(n.wrapping_add(1));
    next.wrapping_add(buf[(n as usize) & 4095] as u64)
}

fn trigger_panic(kind: &str) -> ! {
    match kind {
        "panic-msg" => panic!("mock worker panic message"),
        "bounds" => {
            let v = vec![1u32, 2, 3];
            let idx = std::hint::black_box(9usize);
            let _ = v[idx];
            unreachable!()
        }
        "overflow" => {
            let a = std::hint::black_box(u32::MAX);
            let b = std::hint::black_box(1u32);
            let _ = a + b;
            unreachable!()
        }
        "stack" => {
            let _ = overflow_stack(std::hint::black_box(1));
            unreachable!()
        }
        "abort" => {
            // SAFETY: intentionally exercises C `abort()` -> SIGABRT.
            unsafe { abort() }
        }
        "divide" => {
            // SAFETY: raises SIGFPE in the C library.
            std::hint::black_box(unsafe { div(std::hint::black_box(7), std::hint::black_box(0)) });
            unreachable!()
        }
        "null" => read_nothing(),
        "full-c-stack" => full_c_stack(),
        "cut-file" => {
            let path = std::env::temp_dir().join(format!("gaudium-cut-{}", std::process::id()));
            let file = OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&path).unwrap();
            fs::remove_file(&path).unwrap();
            file.set_len(4096).unwrap();
            // SAFETY: a shared read-only mapping of a file of one page, which is still mapped when it is read.
            let at = unsafe { mmap(std::ptr::null_mut(), 4096, 1, 1, file.as_raw_fd(), 0) } as *const u8;
            file.set_len(0).unwrap();
            eprintln!("the fault is at {:#018x}", at as usize + 100);
            // SAFETY: raises SIGBUS, since the page is no longer in the file.
            unsafe { at.add(100).read_volatile() };
            unreachable!()
        }
        other => panic!("unknown panic kind: {other}"),
    }
}

/// Waits for a file with content: the other process creates it a moment before it writes the text.
fn until(path: &Path, timeout: Duration) {
    let start = Instant::now();
    while !path.metadata().is_ok_and(|m| m.len() > 0) {
        assert!(start.elapsed() < timeout, "timed out waiting for {}", path.display());
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Child role: owns a mock card directly on the main thread; a worker thread triggers `kind`.
fn role_direct_owner(dir: &Path, kind: &str) {
    signals::install();
    panic_guard::install().unwrap();
    // Simulate runtime loader clobbering signal handlers, then reasserting.
    take_the_handlers();
    signals::reassert();
    panic_guard::only_the_guard_may_stop();
    match kind {
        "late-line" | "late-before-end" => panic_guard::watch_is_late_for_test(),
        "watch-second-open" => panic_guard::panic_in_watch_while_open_for_test(),
        "watch-second-safe" => {
            panic_guard::set_limit(SHORT);
            panic_guard::panic_in_watch_when_safe_for_test();
        }
        "leave-second-open" => panic_guard::panic_in_leave_while_open_for_test(),
        "leave-second-safe" => panic_guard::panic_in_leave_when_safe_for_test(),
        _ => {}
    }
    let mut card = MockCard::open(dir);
    let queued = Arc::new(AtomicBool::new(false));
    let worker_tid = Arc::new(AtomicU32::new(0));
    let q_clone = Arc::clone(&queued);
    let tid_clone = Arc::clone(&worker_tid);
    let panic_kind = if kind.contains("-second-") || kind == "late-line" {
        "panic-msg".to_owned()
    } else if kind == "late-before-end" {
        "cut-file".to_owned()
    } else {
        kind.to_owned()
    };
    // (as the engine starts its threads)
    let _worker = threads::spawn_os(std::thread::Builder::new(), move || {
        // SAFETY: `gettid` takes no arguments.
        tid_clone.store(unsafe { gettid() } as u32, SeqCst);
        while !q_clone.load(SeqCst) {
            std::thread::yield_now();
        }
        trigger_panic(&panic_kind);
    }).unwrap();
    let start = Instant::now();
    while !signals::term_requested() {
        card.submit();
        queued.store(true, SeqCst);
        std::thread::sleep(Duration::from_millis(2));
        assert!(start.elapsed() < Duration::from_secs(15), "stop never arrived");
    }
    // Behind a panic, no new card may be opened.
    assert!(before_a_card().is_err());
    assert!(panic_guard::opening().is_err());
    if let Some(hit) = panic_guard::first_hit() {
        assert!(hit.own);
        assert_eq!(hit.thread, worker_tid.load(SeqCst) as i32);
    } else {
        panic!("expected panic_guard::first_hit()");
    }
    if kind == "leave-second-open" {
        // Leave card unconfirmed so `leave()` enters with a live open card before `hold_the_process()`.
        std::mem::forget(card);
        std::process::exit(1);
    }
    card.drain_unmap_close(Duration::from_millis(40));
    if kind == "late-before-end" {
        // SAFETY: exercises the forced-exit path (`server/fault_exit.rs`) with a late watcher (#1158).
        unsafe { _exit(panic_guard::before_the_end(75)) }
    }
    if kind == "watch-second-safe" {
        // Keep main alive past `SHORT` with no card open so `watch` runs `hold_the_process()`
        // and then triggers its injected second panic with `safe_to_exit == 1`.
        loop {
            std::thread::sleep(Duration::from_secs(60));
        }
    }
}

/// Child role: mock card child worker connected to its parent on fd 0 (stdin).
/// When `kind == "worker-panic"`, spawns a helper thread that panics while this worker blocks on stdin.
fn role_card_worker(dir: &Path, kind: &str) {
    signals::install();
    panic_guard::install().unwrap();
    // SAFETY: parent attached one end of a UnixStream pair to fd 0.
    let raw0 = UnixStream::from(unsafe { OwnedFd::from_raw_fd(0) });
    let mut sock = if kind == "worker-panic-sock" {
        let moved = raw0.try_clone().unwrap();
        drop(raw0);
        assert_ne!(moved.as_raw_fd(), 0);
        panic_guard::this_is_a_worker_on(moved.as_fd());
        moved
    } else {
        panic_guard::this_is_a_worker();
        raw0
    };
    let mut card = MockCard::open(dir);
    card.submit();
    sock.write_all(b"R").unwrap();
    if kind == "worker-panic" || kind == "worker-panic-sock" {
        std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(40));
            panic!("mock child worker panic");
        });
    }
    // Wait until parent shuts down the socket (EOF) or local panic guard shuts down fd 0 read side.
    let mut buf = [0u8; 1];
    loop {
        match sock.read(&mut buf) {
            Ok(0) => break,
            Ok(_) => {
                if signals::term_requested() {
                    break;
                }
                card.submit();
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {
                if signals::term_requested() {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    card.drain_unmap_close(Duration::from_millis(40));
}

/// Spawns `role_card_worker`, waits for its `R` readiness byte, and registers it with `panic_guard`.
fn spawn_mock_worker(dir: &Path, worker_kind: &str) -> (Child, UnixStream, Option<panic_guard::Note>) {
    let (mut ours, theirs) = UnixStream::pair().unwrap();
    let child = Command::new("/proc/self/exe")
        .env(ROLE_ENV, "card-worker")
        .env(DIR_ENV, dir)
        .env(KIND_ENV, worker_kind)
        .stdin(Stdio::from(OwnedFd::from(theirs)))
        .stdout(Stdio::null())
        .stderr(Stdio::from(
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(dir.join("worker.err"))
                .unwrap(),
        ))
        .spawn()
        .unwrap();
    let note = panic_guard::started_a_worker(child.id(), ours.as_fd());
    let mut ready = [0u8; 1];
    ours.read_exact(&mut ready).unwrap();
    assert_eq!(&ready, b"R");
    (child, ours, note)
}

/// Parent role for main-thread panic, lock-held panic, second-panic-in-watch, or outside SIGILL
/// on the main thread while a child worker holds the card (`card_taken() == false`, as in the server).
fn role_parent_with_worker(dir: &Path, kind: &str) {
    signals::install();
    panic_guard::install().unwrap();
    if kind == "ext-main-with-child" {
        panic_guard::only_the_guard_may_stop();
        panic_guard::set_limit(Duration::from_secs(5));
    } else {
        panic_guard::set_limit(SHORT);
    }
    let (mut worker, sock, note) = spawn_mock_worker(dir, "normal");
    match kind {
        "ext-main-with-child" => {
            fs::write(dir.join("ready"), panic_guard::current_tid().to_string()).unwrap();
            while !signals::term_requested() {
                std::thread::sleep(Duration::from_millis(5));
            }
            let _ = sock.shutdown(std::net::Shutdown::Both);
            if let Some(n) = note {
                panic_guard::worker_ended(n);
            }
            let st = worker.wait().unwrap();
            assert!(st.success(), "mock worker exited abnormally: {st}");
            let hit = panic_guard::first_hit().map(|h| (h.signal, h.own));
            fs::write(
                dir.join("status"),
                format!("hit={hit:?} asked={}", panic_guard::asked_to_stop()),
            )
            .unwrap();
        }
        "main-panic" => {
            let _ = (worker, sock, note);
            panic!("mock main thread panic");
        }
        "main-full-c-stack" => {
            let _ = (worker, sock, note);
            full_c_stack();
        }
        "watch-second-open-child" => {
            let _ = (worker, sock, note);
            panic_guard::panic_in_watch_while_open_for_test();
            panic!("first panic before handler panic");
        }
        "lock-held" => {
            let _ = (worker, sock, note);
            let lock = Arc::new(Mutex::new(()));
            let held = Arc::clone(&lock);
            let ready = Arc::new(AtomicBool::new(false));
            let r2 = Arc::clone(&ready);
            std::thread::spawn(move || {
                let g = held.lock().unwrap();
                r2.store(true, SeqCst);
                // Keep the guard live on the parked thread's stack while panicking.
                std::mem::forget(g);
                panic!("panicked while holding shutdown lock");
            });
            while !ready.load(SeqCst) {
                std::thread::yield_now();
            }
            // Wait for stop, then block on the lock the panicking thread holds.
            while !signals::term_requested() {
                std::thread::sleep(Duration::from_millis(5));
            }
            let _blocked = lock.lock().unwrap();
        }
        other => panic!("unknown parent kind: {other}"),
    }
}

/// Child role: unconfirmed drain — holds mock card open past `limit()` until `freed` marker appears.
fn role_unconfirmed_hold(dir: &Path) {
    signals::install();
    panic_guard::install().unwrap();
    panic_guard::set_limit(SHORT);
    let mut card = MockCard::open(dir);
    card.submit();
    std::thread::spawn(|| {
        std::thread::sleep(Duration::from_millis(20));
        panic!("panic with unconfirmed drain");
    });
    let freed = dir.join("freed");
    until(&freed, Duration::from_secs(20));
    card.drain_unmap_close(Duration::from_millis(20));
}

/// The owner takes the same exit after a failed wait as after returning from the work it started.
fn role_waiting_owner(dir: &Path, kind: &str) {
    struct PanicOnDrop;
    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            panic!("mock helper panicked in drop");
        }
    }

    signals::install();
    panic_guard::install().unwrap();
    panic_guard::only_the_guard_may_stop();
    let mut card = MockCard::open(dir);
    card.submit();

    match kind {
        "load" => {
            let mut borrowed = [0u8; 64];
            let result = threads::scope(|scope| {
                // An implicit wait still has to keep this load buffer alive.
                scope.spawn(|| {
                    borrowed[0] = 7;
                    panic!("mock helper panicked during load");
                });
            });
            assert_eq!(result, Err(threads::Parked));
            assert_eq!(borrowed[0], 7);
        }
        "serve" => {
            let (commands, queue) = threads::sync_channel(1);
            commands.try_send(1u32).unwrap();
            let parked = threads::spawn(move || -> u32 {
                let _queue = queue;
                panic!("mock helper panicked while serving")
            });
            assert!(threads::send_to(&parked, &commands, 2).is_err());
            assert_eq!(threads::wait(parked), Err(threads::Parked));
        }
        "reader" => {
            let (sender, commands) = std::sync::mpsc::channel();
            let (mut control, mut socket) = UnixStream::pair().unwrap();
            // The inbox reader is detached. Its sender stays alive on the parked stack,
            // and the coordinator keeps the other end of the control socket open.
            std::thread::spawn(move || {
                let mut op = [0];
                socket.read_exact(&mut op).unwrap();
                assert_eq!(op, [0], "mock card inbox reader panicked");
                sender.send(op).unwrap();
            });
            control.write_all(&[1]).unwrap();
            assert_eq!(threads::recv(&commands), Err(std::sync::mpsc::RecvError));
            assert_eq!(commands.try_recv(), Err(std::sync::mpsc::TryRecvError::Empty));
        }
        "drop" => {
            let result = threads::scope_result(|scope| -> Result<(), String> {
                let job = scope.spawn(|| {
                    let _local = PanicOnDrop;
                });
                threads::wait(job).map_err(|_| "the helper's drop panicked".to_owned())
            });
            assert_eq!(result, Err("the helper's drop panicked".into()));
        }
        other => panic!("unknown helper panic case: {other}"),
    }
    card.drain_unmap_close(Duration::ZERO);
}

/// The kernel says this thread of ours sleeps, or is no more.
fn rests(tid: i32) -> bool {
    fs::read_to_string(format!("/proc/self/task/{tid}/stat"))
        .map_or(true, |stat| stat.rsplit(") ").next().unwrap().starts_with('S'))
}

fn spin_until(what: &str, mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < Duration::from_secs(5), "waited for {what} in vain");
        std::thread::yield_now();
    }
}

/// Another thread of this process panics, and is parked behind it.
fn park_a_stranger() {
    static TID: AtomicI32 = AtomicI32::new(0);
    std::thread::spawn(|| {
        // SAFETY: `gettid` takes no arguments.
        TID.store(unsafe { gettid() }, SeqCst);
        panic!("mock stranger panicked");
    });
    spin_until("the stranger's park", || panic_guard::is_parked(TID.load(SeqCst)));
}

/// Child role: a thread that is late, or never begins, behind a panic.
fn role_startup(dir: &Path, kind: &str) {
    static LATE: AtomicBool = AtomicBool::new(false);
    static GO: AtomicBool = AtomicBool::new(false);
    fn late() {
        LATE.store(true, SeqCst);
        spin_until("the word to begin", || GO.load(SeqCst));
    }

    signals::install();
    panic_guard::install().unwrap();
    panic_guard::only_the_guard_may_stop();
    let mut card = MockCard::open(dir);
    card.submit();
    match kind {
        // It faults before it stores its tid, so its park reaches no tracker. Whoever only asks the handle
        // hears of the end, a full queue is given up, and the wait still names the park.
        "fault-is-finished" | "fault-full-queue" => {
            let (commands, queue) = threads::sync_channel(1);
            commands.try_send(1u32).unwrap();
            panic_guard::inject_pre_tid_fault_for_test();
            let worker = threads::spawn(move || queue.iter().sum::<u32>());
            if kind == "fault-is-finished" {
                spin_until("the end of a thread that never began", || worker.is_finished());
            } else {
                assert!(threads::send_to(&worker, &commands, 2).is_err());
            }
            assert!(worker.is_finished(), "an end stays an end");
            assert_eq!(threads::wait(worker), Err(threads::Parked));
        }
        // The kernel is late with a healthy one while another thread panics: its work still runs.
        "late-runs" => {
            panic_guard::set_startup_grace_for_test(Duration::from_secs(60));
            panic_guard::set_before_tid_hook_for_test(late);
            let mut lent = [0u32; 4];
            let result = threads::scope(|scope| {
                let worker = scope.spawn(|| lent.fill(7));
                spin_until("a late thread", || LATE.load(SeqCst));
                park_a_stranger();
                for _ in 0..1000 {
                    assert!(!worker.is_finished(), "a late thread counts as ended");
                }
                // (it begins only while its owner already waits for it)
                // SAFETY: `gettid` takes no arguments.
                let owner = unsafe { gettid() };
                std::thread::spawn(move || {
                    spin_until("the owner's wait", || rests(owner));
                    GO.store(true, SeqCst);
                });
                threads::wait(worker)
            });
            assert_eq!(result, Ok(Ok(())));
            assert_eq!(lent, [7; 4]);
        }
        // Behind the grace it is given up for good: it may not touch what it was lent when it comes after all.
        "late-is-given-up" => {
            static RAN: AtomicBool = AtomicBool::new(false);
            panic_guard::set_startup_grace_for_test(Duration::from_millis(20));
            panic_guard::set_before_tid_hook_for_test(late);
            let worker = threads::spawn(|| RAN.store(true, SeqCst));
            spin_until("a late thread", || LATE.load(SeqCst));
            assert!(!worker.is_finished(), "nobody is given up without a panic");
            park_a_stranger();
            let start = Instant::now();
            assert_eq!(threads::wait(worker), Err(threads::Parked));
            assert!(start.elapsed() >= Duration::from_millis(20), "given up before its grace");
            GO.store(true, SeqCst);
            std::thread::sleep(Duration::from_millis(50));
            assert!(!RAN.load(SeqCst), "it ran behind its owner's wait");
        }
        // Two threads wait for one tracker. The first has loaded the pointer to an entry when the second wants
        // to free that entry and use it again: the first may not take the new, late thread for a lost one.
        "stale-look" => {
            static LOADED: AtomicBool = AtomicBool::new(false);
            static USED_AGAIN: AtomicBool = AtomicBool::new(false);
            static OLD: AtomicI32 = AtomicI32::new(0);
            fn loaded() {
                LOADED.store(true, SeqCst);
                let start = Instant::now();
                while !USED_AGAIN.load(SeqCst) && start.elapsed() < Duration::from_millis(100) {
                    std::thread::yield_now();
                }
            }
            park_a_stranger();
            let tracker = panic_guard::ParkTracker::new();
            let ran = Arc::new(AtomicBool::new(false));
            let (other, ran_c) = (Arc::clone(&tracker), Arc::clone(&ran));
            let second = threads::spawn(move || {
                spin_until("the first waiter", || LOADED.load(SeqCst));
                other.wait_all();
                panic_guard::set_before_tid_hook_for_test(late);
                // SAFETY: this work borrows nothing.
                unsafe { other.spawn(move || ran_c.store(true, SeqCst)) }.unwrap();
                spin_until("a late thread", || LATE.load(SeqCst));
                USED_AGAIN.store(true, SeqCst);
            });
            // SAFETY: this work borrows nothing.
            let slot = unsafe { tracker.spawn(|| OLD.store(gettid(), SeqCst)) }.unwrap();
            spin_until("the old thread's end", || {
                let old = OLD.load(SeqCst);
                old != 0 && !Path::new(&format!("/proc/self/task/{old}")).exists()
            });
            panic_guard::set_startup_grace_for_test(Duration::ZERO);
            panic_guard::set_hook_at_for_test(3, loaded);
            assert!(!tracker.wait_slots(&[slot]), "the old thread ended well");
            spin_until("the entry's new use", || USED_AGAIN.load(SeqCst));
            GO.store(true, SeqCst);
            spin_until("the new thread's work", || ran.load(SeqCst));
            assert_eq!(threads::wait(second), Ok(()));
        }
        other => panic!("unknown startup case: {other}"),
    }
    card.drain_unmap_close(Duration::ZERO);
}

/// Child role: `threads::send_to` before a full queue. What ends its wait comes once it has seen the queue full
/// (`-looked`), once it has also seen its worker run (`-between`), or while it sleeps (`-asleep`). Beside a
/// running worker its sleep has no time limit, so a lost wake-up hangs and the case fails.
fn role_sender(dir: &Path, kind: &str) {
    static OWNER: AtomicI32 = AtomicI32::new(0);
    static WORKER: AtomicI32 = AtomicI32::new(0);
    static LOOKED: AtomicBool = AtomicBool::new(false);
    static HAPPENED: AtomicBool = AtomicBool::new(false);
    static KEPT: Mutex<Option<threads::Receiver<u32>>> = Mutex::new(None);
    fn between() {
        LOOKED.store(true, SeqCst);
        spin_until("the change", || HAPPENED.load(SeqCst));
        // (what happened is a park, an end or a sleep: nothing of it is still under way)
        let worker = WORKER.load(SeqCst);
        spin_until("the worker's rest", || rests(worker));
    }
    fn asleep() {
        LOOKED.store(true, SeqCst);
    }

    signals::install();
    panic_guard::install().unwrap();
    panic_guard::only_the_guard_may_stop();
    let mut card = MockCard::open(dir);
    card.submit();
    // SAFETY: `gettid` takes no arguments.
    OWNER.store(unsafe { gettid() }, SeqCst);
    let (what, when) = kind.split_once('-').unwrap();
    let asleep_first = when == "asleep";
    match when {
        "looked" => panic_guard::set_hook_at_for_test(1, between),
        "between" => panic_guard::set_hook_at_for_test(2, between),
        _ => panic_guard::set_hook_at_for_test(2, asleep),
    }

    let (commands, queue) = threads::sync_channel(1);
    commands.try_send(1u32).unwrap();
    // The worker reads nothing before the owner's hook ran, then does its part.
    let begin = move || {
        // SAFETY: `gettid` takes no arguments.
        WORKER.store(unsafe { gettid() }, SeqCst);
        spin_until("the owner's look", || LOOKED.load(SeqCst));
        if asleep_first {
            spin_until("the owner's sleep", || rests(OWNER.load(SeqCst)));
        }
    };
    let what_c = what.to_owned();
    let worker = threads::spawn(move || {
        begin();
        match what_c.as_str() {
            "parks" => {
                HAPPENED.store(true, SeqCst);
                panic!("mock worker panicked before a full queue");
            }
            "ends" => {
                drop(queue);
                HAPPENED.store(true, SeqCst);
                return 0;
            }
            // Its thread ends, but somebody else keeps the queue: only the end can tell the owner.
            "returns" => {
                *KEPT.lock().unwrap() = Some(queue);
                HAPPENED.store(true, SeqCst);
                return 0;
            }
            // The queue goes, but its thread works on until the owner has heard of it.
            "leaves" => {
                drop(queue);
                HAPPENED.store(true, SeqCst);
                std::thread::park_timeout(Duration::from_secs(10));
                return 0;
            }
            // A stop, or a panic elsewhere, does not lose a message: this worker still reads.
            "stop" => {
                // SAFETY: sends SIGTERM, which `signals::install` handles, to this process.
                assert_eq!(unsafe { kill(getpid(), 15) }, 0);
                spin_until("the stop", signals::term_requested);
            }
            "stranger" => park_a_stranger(),
            "room" => {}
            other => panic!("unknown sender case: {other}"),
        }
        let first = queue.recv().unwrap();
        HAPPENED.store(true, SeqCst);
        if !asleep_first {
            std::thread::park_timeout(Duration::from_millis(100));
        }
        first + queue.iter().sum::<u32>()
    });
    // (beside one that still starts, the owner looks again by itself)
    spin_until("the worker's start", || WORKER.load(SeqCst) != 0);
    let sent = threads::send_to(&worker, &commands, 2);
    assert!(LOOKED.load(SeqCst), "the owner never came to sleep");
    match what {
        "parks" => {
            assert_eq!(sent, Err(std::sync::mpsc::SendError(2)));
            assert_eq!(threads::wait(worker), Err(threads::Parked));
        }
        "ends" | "returns" | "leaves" => {
            assert_eq!(sent, Err(std::sync::mpsc::SendError(2)));
            assert!(what != "leaves" || !worker.is_finished(), "only the worker's end woke its owner");
            worker.thread().unpark();
            assert_eq!(threads::wait(worker), Ok(0));
        }
        _ => {
            assert_eq!(sent, Ok(()));
            drop(commands);
            assert_eq!(threads::wait(worker), Ok(3));
        }
    }
    card.drain_unmap_close(Duration::ZERO);
}

/// Child role: simulates `packing.rs` weight upload on an open `MockCard` using `ParkTracker`
/// and slot-owned mock `UploadBuffer`s (`live_buffers` mirrors G2CFirm's `Lent.live`).
fn role_packing_owner(dir: &Path, kind: &str) {
    struct MockUploadBuf {
        data: Vec<u8>,
        live: Arc<AtomicU32>,
    }
    impl Drop for MockUploadBuf {
        fn drop(&mut self) {
            self.live.fetch_sub(1, SeqCst);
        }
    }
    struct SlotRef {
        ptr: *mut u8,
        len: usize,
    }
    // SAFETY: each slot is owned exclusively by one thread at a time while `slots` lives.
    unsafe impl Send for SlotRef {}

    signals::install();
    panic_guard::install().unwrap();
    panic_guard::only_the_guard_may_stop();
    let mut card = MockCard::open(dir);
    card.submit();

    let live_buffers = Arc::new(AtomicU32::new(4));
    let mut slots: Vec<MockUploadBuf> = (0..4)
        .map(|_| MockUploadBuf {
            data: vec![0u8; 4096],
            live: Arc::clone(&live_buffers),
        })
        .collect();
    let borrowed_weights = vec![0xA5u8; 4096];
    let weights_ref: &[u8] = &borrowed_weights;
    let non_panicking_exited = Arc::new(AtomicU32::new(0));
    let tracker = panic_guard::ParkTracker::new();
    let (done_tx, done_rx) = std::sync::mpsc::channel::<usize>();

    let t_prod = Arc::clone(&tracker);
    let exited_prod = Arc::clone(&non_panicking_exited);
    let kind_owned = kind.to_owned();
    let slot0 = SlotRef { ptr: slots[0].data.as_mut_ptr(), len: slots[0].data.len() };
    let slot1 = SlotRef { ptr: slots[1].data.as_mut_ptr(), len: slots[1].data.len() };
    let slot2 = SlotRef { ptr: slots[2].data.as_mut_ptr(), len: slots[2].data.len() };
    // SAFETY: `tracker.wait_all()` completes below before `borrowed_weights` or `slots` drop.
    unsafe {
        tracker
            .spawn(move || {
                let mut workers = Vec::new();
                for (idx, sref) in [(0usize, slot0), (1, slot1), (2, slot2)] {
                    let tx = done_tx.clone();
                    let ex = Arc::clone(&exited_prod);
                    let panic_here = kind_owned == "pack-worker" && idx == 1;
                    // SAFETY: `wait_slots` or outer `wait_all` waits for all workers.
                    let w = t_prod
                        .spawn(move || {
                            let sref = sref;
                            let dst = std::slice::from_raw_parts_mut(sref.ptr, sref.len);
                            dst[..64].copy_from_slice(&weights_ref[..64]);
                            if panic_here {
                                std::thread::sleep(Duration::from_millis(20));
                                panic!("mock packing worker panic");
                            }
                            while !signals::term_requested() && panic_guard::hit().is_none() {
                                std::thread::sleep(Duration::from_millis(5));
                            }
                            ex.fetch_add(1, SeqCst);
                            let _ = tx.send(idx);
                        })
                        .unwrap();
                    workers.push(w);
                }
                if kind_owned == "pack-producer" {
                    std::thread::sleep(Duration::from_millis(20));
                    panic!("mock packing producer panic");
                }
                assert!(t_prod.wait_slots(&workers));
                exited_prod.fetch_add(1, SeqCst);
            })
            .unwrap();
    }

    let start = Instant::now();
    while !signals::term_requested() && panic_guard::hit().is_none() {
        let _ = done_rx.try_recv();
        std::thread::sleep(Duration::from_millis(5));
        assert!(start.elapsed() < Duration::from_secs(15), "packing stop never arrived");
    }
    assert!(tracker.wait_all(), "expected at least one parked packing thread");
    // All non-panicking threads exited cleanly before we drop borrowed data and upload buffers.
    assert_eq!(non_panicking_exited.load(SeqCst), 3);
    drop(borrowed_weights);
    drop(slots);
    assert_eq!(live_buffers.load(SeqCst), 0, "pinned upload buffers leaked on parked worker");
    card.drain_unmap_close(Duration::from_millis(30));
}

/// Child role: external SIGILL / SIGTERM check.
fn role_external_signal(dir: &Path, kind: &str) {
    if !kind.starts_with("ext-ignored") {
        // Reset inherited SIGHUP/SIGQUIT ignores so positive tests do not depend on the caller's shell (#1168).
        // SAFETY: sets SIGHUP (1) and SIGQUIT (3) to SIG_DFL (0) before signals::install().
        unsafe {
            signal(1, 0);
            signal(3, 0);
        }
    }
    signals::install();
    panic_guard::install().unwrap();
    take_the_handlers();
    signals::reassert();
    panic_guard::set_limit(SHORT);
    panic_guard::only_the_guard_may_stop();
    let card = panic_guard::opening().unwrap();
    if kind == "ext-ill" {
        let ready_path = dir.join("ready");
        std::thread::spawn(move || {
            // SAFETY: `gettid` takes no arguments.
            let tid = unsafe { gettid() };
            fs::write(ready_path, format!("{tid}")).unwrap();
            loop {
                std::thread::sleep(Duration::from_secs(60));
            }
        });
    } else {
        fs::write(dir.join("ready"), "0").unwrap();
    }
    let start = Instant::now();
    while !signals::term_requested() {
        std::thread::sleep(Duration::from_millis(2));
        assert!(start.elapsed() < Duration::from_secs(15));
    }
    if kind == "ext-term-during-panic" {
        // Trigger a panic after external SIGTERM was already counted; `only_the_guard_may_stop`
        // must downgrade the exit code from EXIT_CODE to EXIT_NOT_IN_ORDER.
        let done = Arc::new(AtomicBool::new(false));
        let done2 = Arc::clone(&done);
        std::thread::spawn(move || {
            done2.store(true, SeqCst);
            panic!("panic after external stop");
        });
        while panic_guard::hit().is_none() {
            assert!(start.elapsed() < Duration::from_secs(15));
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    let hit = panic_guard::first_hit();
    let out = format!(
        "hit={:?} outside={} asked={}",
        hit.map(|h| (h.signal, h.own)),
        signals::stops_from_outside(),
        panic_guard::asked_to_stop()
    );
    fs::write(dir.join("status"), out).unwrap();
    card.closed(true);
}

/// Child role: guard-thread signal resilience, >64 panicked threads, foreign pthreads,
/// SIGTERM storm and futex wake latency checks.
fn role_resilience(dir: &Path, kind: &str) {
    signals::install();
    panic_guard::install().unwrap();
    panic_guard::set_limit(Duration::from_secs(3));
    match kind {
        "watcher-first" | "watcher-later" => {
            let mut card = MockCard::open(dir);
            card.submit();
            let all = process_tids();
            let watcher = all
                .iter()
                .find(|t| t.1.starts_with("panic-guard"))
                .map(|t| t.0)
                .unwrap_or_else(|| {
                    // SAFETY: `getpid` takes no arguments.
                    let pid = unsafe { getpid() };
                    all.iter().map(|t| t.0).filter(|&t| t != pid).min().unwrap()
                });
            if kind == "watcher-later" {
                std::thread::spawn(|| panic!("first panic before watcher signal"));
                while !signals::term_requested() {
                    std::thread::sleep(Duration::from_millis(1));
                }
                std::thread::sleep(Duration::from_millis(80));
            }
            fs::write(dir.join("ready"), format!("{watcher}")).unwrap();
            until(&dir.join("sent"), Duration::from_secs(10));
            while !signals::term_requested() {
                std::thread::sleep(Duration::from_millis(1));
            }
            std::thread::sleep(Duration::from_millis(300));
            card.drain_unmap_close(Duration::from_millis(10));
        }
        "leave-hold" => {
            let mut card = MockCard::open(dir);
            card.submit();
            std::thread::spawn(|| panic!("first panic before leave-hold"));
            while !signals::term_requested() {
                std::thread::sleep(Duration::from_millis(1));
            }
            // SAFETY: `gettid` takes no arguments.
            let me = unsafe { gettid() };
            fs::write(dir.join("ready"), format!("{me}")).unwrap();
            std::mem::forget(card);
            std::process::exit(1);
        }
        "process-twice" => {
            let d = dir.to_path_buf();
            let owner = std::thread::spawn(move || {
                let mut card = MockCard::open(&d);
                card.submit();
                fs::write(d.join("ready"), "0").unwrap();
                while !signals::term_requested() {
                    std::thread::sleep(Duration::from_millis(1));
                }
                std::thread::sleep(Duration::from_millis(500));
                card.drain_unmap_close(Duration::from_millis(10));
            });
            let _ = owner.join();
            std::process::exit(0);
        }
        "sa-restart-ill" | "sa-restart-trap" => {
            let want_sig = if kind == "sa-restart-ill" { 4 } else { 5 };
            let mut card = MockCard::open(dir);
            card.submit();
            let mut fds = [0i32; 2];
            // SAFETY: `fds` has room for 2 file descriptors.
            assert_eq!(unsafe { pipe2(fds.as_mut_ptr(), 0o2_000_000) }, 0);
            let (rd, wr) = (fds[0], fds[1]);
            let read_done = Arc::new(AtomicBool::new(false));
            let read_done_r = Arc::clone(&read_done);
            let ready_path = dir.join("ready");
            let reader = std::thread::spawn(move || {
                // SAFETY: `gettid` takes no arguments.
                let tid = unsafe { gettid() };
                fs::write(ready_path, format!("{tid}")).unwrap();
                let mut byte = 0u8;
                // Raw `read(2)` syscall (no Rust retry loop): without SA_RESTART an outside
                // signal that returns cleanly interrupts this call with -1 / EINTR.
                // SAFETY: valid pipe read fd and 1-byte buffer.
                let n = unsafe { read(rd, (&mut byte as *mut u8).cast(), 1) };
                read_done_r.store(true, SeqCst);
                (n, byte)
            });
            let start = Instant::now();
            while !signals::term_requested() {
                std::thread::sleep(Duration::from_millis(2));
                assert!(start.elapsed() < Duration::from_secs(15), "{kind}: stop never arrived");
            }
            let hit = panic_guard::first_hit().expect("expected outside signal hit");
            assert_eq!((hit.signal, hit.own), (want_sig, false));
            // Give the signal handler return plenty of time to surface EINTR if SA_RESTART were missing.
            std::thread::sleep(Duration::from_millis(100));
            assert!(
                !read_done.load(SeqCst),
                "{kind}: blocked read(2) broke out (likely EINTR; SA_RESTART missing)"
            );
            let payload = b'K';
            // SAFETY: valid pipe write fd and 1-byte buffer.
            assert_eq!(unsafe { write(wr, (&payload as *const u8).cast(), 1) }, 1);
            let (n, got) = reader.join().unwrap();
            assert_eq!((n, got), (1, b'K'), "{kind}: raw read returned ({n}, {got})");
            // SAFETY: closes our own pipe fds.
            unsafe {
                close(rd);
                close(wr);
            }
            card.drain_unmap_close(Duration::from_millis(10));
        }
        "raise-ill" | "raise-trap" | "raise-segv" => {
            let sig = match kind { "raise-ill" => 4, "raise-trap" => 5, _ => 11 };
            let mut card = MockCard::open(dir);
            card.submit();
            let ran_after = Arc::new(AtomicBool::new(false));
            let ran_after_w = Arc::clone(&ran_after);
            let worker_tid = Arc::new(AtomicU32::new(0));
            let tid_w = Arc::clone(&worker_tid);
            std::thread::spawn(move || {
                // SAFETY: `gettid` takes no arguments.
                tid_w.store(unsafe { gettid() } as u32, SeqCst);
                // SAFETY: intentionally exercises in-process `raise(SIGILL|SIGTRAP)`.
                unsafe {
                    raise(sig);
                }
                ran_after_w.store(true, SeqCst);
            });
            let start = Instant::now();
            while !signals::term_requested() {
                std::thread::sleep(Duration::from_millis(2));
                assert!(start.elapsed() < Duration::from_secs(15), "{kind}: stop never arrived");
            }
            let tid = worker_tid.load(SeqCst) as i32;
            while !panic_guard::is_parked(tid) {
                assert!(start.elapsed() < Duration::from_secs(10), "{kind}: raised thread never parked");
                std::thread::sleep(Duration::from_millis(2));
            }
            std::thread::sleep(Duration::from_millis(30));
            assert!(!ran_after.load(SeqCst), "{kind}: thread continued after in-process raise({sig})");
            let hit = panic_guard::first_hit().expect("expected hit for raise");
            assert_eq!((hit.signal, hit.thread, hit.own), (sig, tid, true));
            card.drain_unmap_close(Duration::from_millis(10));
        }
        "twice-null-panic" | "twice-panic-null" | "twice-panic-panic" => {
            let mut card = MockCard::open(dir);
            card.submit();
            let start = Instant::now();
            for what in kind.split('-').skip(1) {
                let what = if what == "panic" { "panic-msg" } else { "null" };
                let tid = Arc::new(AtomicU32::new(0));
                let its = Arc::clone(&tid);
                std::thread::spawn(move || {
                    its.store(panic_guard::current_tid() as u32, SeqCst);
                    trigger_panic(what);
                });
                while !panic_guard::is_parked(tid.load(SeqCst) as i32) {
                    assert!(start.elapsed() < Duration::from_secs(10));
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            card.drain_unmap_close(Duration::from_millis(10));
        }
        // the stack of the handler goes with its thread
        "own-stacks" => {
            let maps = || fs::read_to_string("/proc/self/maps").unwrap().lines().count();
            let threads = |n| (0..n).for_each(|_| {
                threads::spawn_os(std::thread::Builder::new(), || ()).unwrap().join().unwrap();
            });
            threads(5);
            let before = maps();
            threads(200);
            assert!(maps() < before + 100, "{before} mappings became {}", maps());
            let mut card = MockCard::open(dir);
            card.submit();
            card.drain_unmap_close(Duration::ZERO);
        }
        "many-80" => {
            let n = 80usize;
            let mut card = MockCard::open(dir);
            card.submit();
            let tracker = panic_guard::ParkTracker::new();
            let go = AtomicBool::new(false);
            let go_ref = &go;
            for _ in 0..n {
                // SAFETY: `tracker.wait_all()` finishes below before `go` drops.
                unsafe {
                    tracker
                        .spawn(move || {
                            while !go_ref.load(SeqCst) {
                                std::thread::sleep(Duration::from_millis(1));
                            }
                            panic!("bulk panic past 64");
                        })
                        .unwrap();
                }
            }
            go.store(true, SeqCst);
            assert!(tracker.wait_all(), "expected parked threads in many-80");
            card.drain_unmap_close(Duration::from_millis(10));
        }
        "foreign-ill" | "foreign-term" => {
            let mut card = MockCard::open(dir);
            card.submit();
            let before: Vec<i32> = process_tids().iter().map(|t| t.0).collect();
            let mut th = 0u64;
            // SAFETY: spawns a raw pthread without OpenRattle TLS.
            unsafe {
                assert_eq!(
                    pthread_create(&mut th, std::ptr::null(), foreign_sleep_thread, std::ptr::null_mut()),
                    0
                );
            }
            std::thread::sleep(Duration::from_millis(40));
            let foreign_tid = process_tids()
                .into_iter()
                .map(|t| t.0)
                .find(|t| !before.contains(t))
                .expect("foreign pthread tid");
            send_tgkill(foreign_tid, if kind == "foreign-ill" { 4 } else { 15 });
            let start = Instant::now();
            while !signals::term_requested() {
                std::thread::sleep(Duration::from_millis(1));
                assert!(start.elapsed() < Duration::from_secs(5), "{kind}: stop never arrived");
            }
            if kind == "foreign-ill" {
                let hit = panic_guard::first_hit().expect("first_hit for foreign-ill");
                assert_eq!(hit.thread, foreign_tid);
            }
            card.drain_unmap_close(Duration::from_millis(10));
        }
        // A stop signal between any two instructions leaves the computation as it is, and each one counts once.
        // The next is sent only when the last was taken and the computation went on since: signals sent without a
        // pause can follow each other so closely that this thread hardly runs an instruction of its own (#1429).
        // A short burst of those comes at the end.
        "storm" => {
            const SIGNALS: usize = 200_000;
            const LEAST: usize = 10; // (where the two threads share a CPU, each signal takes several turns)
            const BURST: usize = 1_000;
            fn mix(mut x: u64, n: u64, steps: &AtomicUsize) -> (u64, f64) {
                let mut f = 1.0f64;
                let mut y = [x; 8];
                for i in 0..n {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(i);
                    x ^= x >> 29;
                    for (k, v) in y.iter_mut().enumerate() {
                        *v = v.rotate_left(7) ^ x.wrapping_add(k as u64);
                    }
                    f = f * 1.0000001 + (x & 7) as f64 * 1e-9;
                    // (this thread alone writes it)
                    steps.store(steps.load(Relaxed).wrapping_add(1), Relaxed);
                }
                (y.iter().fold(x, |a, b| a ^ b), f)
            }
            let n = 20_000u64;
            let steps = Arc::new(AtomicUsize::new(0));
            let want = mix(7, n, &steps);
            let stop = Arc::new(AtomicBool::new(false));
            let before = signals::stops_asked();
            // SAFETY: `gettid` takes no arguments.
            let (s2, its, me) = (Arc::clone(&stop), Arc::clone(&steps), unsafe { gettid() });
            let sender = std::thread::spawn(move || {
                let until = |done: &dyn Fn() -> bool| {
                    let mut looks = 0u32;
                    while !done() && !s2.load(SeqCst) {
                        looks += 1;
                        if looks % 1024 == 0 { std::thread::yield_now() } else { std::hint::spin_loop() }
                    }
                };
                let mut sent = 0;
                while !s2.load(SeqCst) {
                    send_tgkill(me, 15);
                    sent += 1;
                    until(&|| signals::stops_asked() - before >= sent);
                    let at = its.load(Relaxed);
                    until(&|| its.load(Relaxed) != at);
                }
                sent
            });
            let start = Instant::now();
            while signals::stops_asked() - before < SIGNALS && start.elapsed() < Duration::from_secs(5) {
                assert_eq!(mix(7, n, &steps), want, "SIGTERM storm corrupted registers/computation");
            }
            stop.store(true, SeqCst);
            let sent = sender.join().unwrap();
            assert_eq!(signals::stops_asked() - before, sent, "a stop signal was lost or counted twice");
            assert!(sent >= LEAST, "only {sent} stop signals in {:?}", start.elapsed());
            // (two signals that wait together become one: only the computation tells)
            let burst = std::thread::spawn(move || (0..BURST).for_each(|_| send_tgkill(me, 15)));
            while !burst.is_finished() {
                assert_eq!(mix(7, n, &steps), want, "a burst of SIGTERM corrupted registers/computation");
            }
            burst.join().unwrap();
            assert!(signals::stops_asked() - before > sent, "no signal of the burst arrived");
            assert_eq!(signals::stops_from_outside(), 0);
        }
        "tracker-fast-wake" => {
            // 1. Deterministic state/count check: prove `wait_all()` actually blocks in
            //    `FUTEX_WAIT_PRIVATE` (`waiters_for_test() > 0`) and wakes via `FUTEX_WAKE_PRIVATE`
            //    (`futex_wakes_for_test() >= 1`), rather than polling with sleep.
            let det = panic_guard::ParkTracker::new();
            let det_w = Arc::clone(&det);
            let woke_from_wait = Arc::new(AtomicBool::new(false));
            let woke_w = Arc::clone(&woke_from_wait);
            // SAFETY: `det.wait_all()` completes below before any captured value drops.
            unsafe {
                det.spawn(move || {
                    let start = Instant::now();
                    while det_w.waiters_for_test() == 0 && start.elapsed() < Duration::from_secs(2) {
                        std::thread::yield_now();
                    }
                    woke_w.store(det_w.waiters_for_test() > 0, SeqCst);
                })
                .unwrap();
            }
            assert!(!det.wait_all());
            assert!(woke_from_wait.load(SeqCst), "wait_all never entered futex wait");
            assert!(det.futex_wakes_for_test() >= 1, "expected at least one futex wake");

            // 2. Generous timing sanity check across 8 lanes (no tight 500 us margin that can
            //    flake on a busy VM).
            let lanes = 8usize;
            let rounds = 100usize;
            let t_scope = Instant::now();
            for _ in 0..rounds {
                let done = AtomicU32::new(0);
                std::thread::scope(|s| {
                    for _ in 1..lanes {
                        s.spawn(|| {
                            done.fetch_add(1, SeqCst);
                        });
                    }
                });
                assert_eq!(done.load(SeqCst), (lanes - 1) as u32);
            }
            let scope_us = t_scope.elapsed().as_micros() as u64 / rounds as u64;

            let t0 = Instant::now();
            for _ in 0..rounds {
                let tracker = panic_guard::ParkTracker::new();
                let done = AtomicU32::new(0);
                let done_ref = &done;
                for _ in 1..lanes {
                    // SAFETY: `tracker.wait_all()` completes before `done` drops.
                    unsafe {
                        tracker
                            .spawn(move || {
                                done_ref.fetch_add(1, SeqCst);
                            })
                            .unwrap();
                    }
                }
                assert!(!tracker.wait_all());
                assert_eq!(done.load(SeqCst), (lanes - 1) as u32);
            }
            let tracker_us = t0.elapsed().as_micros() as u64 / rounds as u64;
            let ceiling = scope_us.saturating_mul(5).max(5_000);
            assert!(
                tracker_us < ceiling,
                "ParkTracker average round took {tracker_us} us vs scope {scope_us} us (ceiling {ceiling} us)"
            );
            append_trace(
                dir,
                &format!(
                    "FUTEX_WAKES {} SCOPE_US {scope_us} TRACKER_US {tracker_us}",
                    det.futex_wakes_for_test()
                ),
            );
        }
        "birth-sigill-race" => {
            // Finding A (outside SIGILL at thread birth): parent process hammers newly spawned
            // ParkTracker threads from outside while spawning; an outside SIGILL must record the
            // hit and return cleanly rather than parking a newborn thread before tid publication.
            let mut card = MockCard::open(dir);
            card.submit();
            let tracker = panic_guard::ParkTracker::new();
            let done = AtomicU32::new(0);
            let done_ref = &done;
            fs::write(dir.join("ready"), "0").unwrap();
            let started_path = dir.join("hammer-started");
            let wait_start = Instant::now();
            while !started_path.exists() {
                assert!(wait_start.elapsed() < Duration::from_secs(10), "hammer never started");
                std::thread::yield_now();
            }
            for _ in 0..32 {
                // SAFETY: `tracker.wait_all()` finishes before `done` drops.
                unsafe {
                    tracker
                        .spawn(move || {
                            done_ref.fetch_add(1, SeqCst);
                        })
                        .unwrap();
                }
            }
            let _ = tracker.wait_all();
            let hstart = Instant::now();
            while panic_guard::hit().is_none() && hstart.elapsed() < Duration::from_secs(5) {
                std::thread::yield_now();
            }
            fs::write(dir.join("stop-hammer"), "1").unwrap();
            let stopped_path = dir.join("hammer-stopped");
            while !stopped_path.exists() && hstart.elapsed() < Duration::from_secs(10) {
                std::thread::yield_now();
            }
            assert!(panic_guard::hit().is_some(), "expected outside SIGILL hit");
            card.drain_unmap_close(Duration::from_millis(10));
        }
        "pre-tid-sync-fault" => {
            // Finding A (genuine synchronous fault before tid is stored in ActiveEntry):
            // inject a real `panic!` before `e.tid.store(current_tid())` and confirm `wait_all()`
            // cancels `STATE_STARTING -> STATE_PARKED`, drops the unstarted task synchronously,
            // and lets the owner drain and close the card without hanging.
            struct DropMark(Arc<AtomicBool>);
            impl Drop for DropMark {
                fn drop(&mut self) {
                    self.0.store(true, SeqCst);
                }
            }
            let mut card = MockCard::open(dir);
            card.submit();
            let tracker = panic_guard::ParkTracker::new();
            let dropped = Arc::new(AtomicBool::new(false));
            let ran = Arc::new(AtomicBool::new(false));
            let mark = DropMark(Arc::clone(&dropped));
            let ran_c = Arc::clone(&ran);
            panic_guard::inject_pre_tid_fault_for_test();
            // SAFETY: `tracker.wait_all()` finishes below before any borrowed state drops.
            unsafe {
                tracker
                    .spawn(move || {
                        let _keep = mark;
                        ran_c.store(true, SeqCst);
                    })
                    .unwrap();
            }
            assert!(tracker.wait_all(), "expected pre-tid faulted thread to count as parked");
            assert!(!ran.load(SeqCst), "unstarted task must not run after pre-tid fault");
            assert!(dropped.load(SeqCst), "unstarted task must be dropped before wait_all returns");
            card.drain_unmap_close(Duration::from_millis(10));
        }
        "wait-all-grew-used-len" => {
            // Finding B: force the exact interleaving where `wait_all()` reads `used_len == 1`,
            // then producer (slot 0) spawns a delayed buffer-writing worker into slot 1 and
            // panics. `wait_all()` must re-read `used_len`, loop around, and wait for slot 1 to
            // finish writing BEFORE returning and freeing the owner's buffer.
            static READ_LIMIT: AtomicBool = AtomicBool::new(false);
            static PRODUCER_SPAWNED: AtomicBool = AtomicBool::new(false);
            fn after_limit_hook() {
                READ_LIMIT.store(true, SeqCst);
                let start = Instant::now();
                while !PRODUCER_SPAWNED.load(SeqCst) && start.elapsed() < Duration::from_secs(5) {
                    std::thread::yield_now();
                }
                // Give the producer a brief moment to hit `panic!` and park at slot 0 so slot 0
                // reads `STATE_PARKED` on the very first scan with `limit == 1`.
                let pstart = Instant::now();
                while panic_guard::hit().is_none() && pstart.elapsed() < Duration::from_secs(5) {
                    std::thread::yield_now();
                }
            }

            let mut card = MockCard::open(dir);
            card.submit();
            let tracker = panic_guard::ParkTracker::new();
            let t_prod = Arc::clone(&tracker);
            let buf_alive = Arc::new(AtomicBool::new(true));
            let worker_started = Arc::new(AtomicBool::new(false));
            let worker_wrote = Arc::new(AtomicBool::new(false));
            let saw_freed = Arc::new(AtomicBool::new(false));
            let alive_w = Arc::clone(&buf_alive);
            let started_w = Arc::clone(&worker_started);
            let started_p = Arc::clone(&worker_started);
            let wrote_w = Arc::clone(&worker_wrote);
            let freed_w = Arc::clone(&saw_freed);
            // SAFETY: `tracker.wait_all()` finishes below before owner marks `buf_alive = false`.
            unsafe {
                let s0 = tracker
                    .spawn(move || {
                        while !READ_LIMIT.load(SeqCst) {
                            std::thread::yield_now();
                        }
                        let s1 = t_prod
                            .spawn(move || {
                                started_w.store(true, SeqCst);
                                std::thread::sleep(Duration::from_millis(60));
                                if !alive_w.load(SeqCst) {
                                    freed_w.store(true, SeqCst);
                                }
                                wrote_w.store(true, SeqCst);
                            })
                            .unwrap();
                        assert!(s1 >= 1, "expected worker in slot >= 1, got {s1}");
                        while !started_p.load(SeqCst) {
                            std::thread::yield_now();
                        }
                        PRODUCER_SPAWNED.store(true, SeqCst);
                        panic!("producer panic after wait_all read used_len");
                    })
                    .unwrap();
                assert_eq!(s0, 0);
            }
            panic_guard::set_wait_all_after_limit_hook_for_test(Some(after_limit_hook));
            assert!(tracker.wait_all(), "expected parked producer in wait-all-grew-used-len");
            buf_alive.store(false, SeqCst);
            assert!(worker_wrote.load(SeqCst), "wait_all returned before slot-1 worker finished");
            assert!(!saw_freed.load(SeqCst), "slot-1 worker observed freed buffer (UAF)");
            card.drain_unmap_close(Duration::from_millis(10));
        }
        "wait-all-reused-slot" => {
            // Finding B (reused lower slot): slot 0 finishes and clears to null while producer sits
            // in slot 1 (`used_len == 2`). `wait_all()` scans slot 0 (null), then producer spawns a
            // delayed worker into reused slot 0 (`used_len` stays 2, `spawn_seq` grows!) and panics.
            // `wait_all()` must re-read `spawn_seq` and wait for the reused slot-0 worker.
            static SCANNED_SLOT0: AtomicBool = AtomicBool::new(false);
            static REUSE_SPAWNED: AtomicBool = AtomicBool::new(false);
            fn after_slot0_hook() {
                SCANNED_SLOT0.store(true, SeqCst);
                let start = Instant::now();
                while !REUSE_SPAWNED.load(SeqCst) && start.elapsed() < Duration::from_secs(5) {
                    std::thread::yield_now();
                }
                let pstart = Instant::now();
                while panic_guard::hit().is_none() && pstart.elapsed() < Duration::from_secs(5) {
                    std::thread::yield_now();
                }
            }

            let mut card = MockCard::open(dir);
            card.submit();
            let tracker = panic_guard::ParkTracker::new();
            // Fill slot 0 and finish it cleanly so slot 0 returns to null (`used_len == 1`).
            // SAFETY: `wait_slots(&[s0])` completes immediately below.
            let s0 = unsafe { tracker.spawn(|| {}).unwrap() };
            assert_eq!(s0, 0);
            assert!(!tracker.wait_slots(&[s0]));

            // Put producer in slot 1 (`used_len == 2`) by temporarily holding slot 0, then freeing it.
            let hold = Arc::new(AtomicBool::new(false));
            let hold_c = Arc::clone(&hold);
            // SAFETY: waited on below before `hold` drops.
            let s0_temp = unsafe {
                tracker
                    .spawn(move || {
                        while !hold_c.load(SeqCst) {
                            std::thread::yield_now();
                        }
                    })
                    .unwrap()
            };
            assert_eq!(s0_temp, 0);

            let t_prod = Arc::clone(&tracker);
            let buf_alive = Arc::new(AtomicBool::new(true));
            let worker_started = Arc::new(AtomicBool::new(false));
            let worker_wrote = Arc::new(AtomicBool::new(false));
            let saw_freed = Arc::new(AtomicBool::new(false));
            let alive_w = Arc::clone(&buf_alive);
            let started_w = Arc::clone(&worker_started);
            let started_p = Arc::clone(&worker_started);
            let wrote_w = Arc::clone(&worker_wrote);
            let freed_w = Arc::clone(&saw_freed);
            // SAFETY: `tracker.wait_all()` completes below before owner marks `buf_alive = false`.
            let s1 = unsafe {
                tracker
                    .spawn(move || {
                        while !SCANNED_SLOT0.load(SeqCst) {
                            std::thread::yield_now();
                        }
                        let reused = t_prod
                            .spawn(move || {
                                started_w.store(true, SeqCst);
                                std::thread::sleep(Duration::from_millis(60));
                                if !alive_w.load(SeqCst) {
                                    freed_w.store(true, SeqCst);
                                }
                                wrote_w.store(true, SeqCst);
                            })
                            .unwrap();
                        assert_eq!(reused, 0, "expected worker to reuse slot 0");
                        while !started_p.load(SeqCst) {
                            std::thread::yield_now();
                        }
                        REUSE_SPAWNED.store(true, SeqCst);
                        panic!("producer panic after wait_all scanned slot 0");
                    })
                    .unwrap()
            };
            assert_eq!(s1, 1);

            // Release temporary slot 0 holder so slot 0 is null while slot 1 holds the producer.
            hold.store(true, SeqCst);
            assert!(!tracker.wait_slots(&[s0_temp]));

            panic_guard::set_wait_all_after_slot0_hook_for_test(Some(after_slot0_hook));
            assert!(tracker.wait_all(), "expected parked producer in wait-all-reused-slot");
            buf_alive.store(false, SeqCst);
            assert!(worker_wrote.load(SeqCst), "wait_all returned before reused slot-0 worker finished");
            assert!(!saw_freed.load(SeqCst), "reused slot-0 worker observed freed buffer (UAF)");
            card.drain_unmap_close(Duration::from_millis(10));
        }
        other => panic!("unknown resilience kind: {other}"),
    }
}

struct CaseDir(PathBuf);

impl CaseDir {
    fn new(name: &str) -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gaudium-native-panic-{}-{}-{name}",
            std::process::id(),
            N.fetch_add(1, SeqCst)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("accel")).unwrap();
        fs::write(dir.join("accel/accel0"), [0u8; 4096]).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for CaseDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run_case(role: &str, kind: &str, dir: &Path) -> (Option<i32>, String, Duration) {
    let err_file = File::create(dir.join("err")).unwrap();
    let start = Instant::now();
    let mut child = Command::new("/proc/self/exe")
        .env(ROLE_ENV, role)
        .env(DIR_ENV, dir)
        .env(KIND_ENV, kind)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::from(err_file))
        .spawn()
        .unwrap();
    let status = loop {
        if let Some(st) = child.try_wait().unwrap() {
            break st;
        }
        if start.elapsed() > Duration::from_secs(15) {
            let _ = child.kill();
            let _ = child.wait();
            let err = fs::read_to_string(dir.join("err")).unwrap_or_default();
            panic!("case {role}/{kind} timed out (>15s); stderr:\n{err}");
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    let took = start.elapsed();
    let err = fs::read_to_string(dir.join("err")).unwrap_or_default();
    (status.code(), err, took)
}

fn test_worker_thread_panics() {
    for (kind, expect_msg, expect_sig) in [
        // the guard's thread is slower than the way out
        ("late-line", "mock worker panic message", "SIGILL"),
        ("panic-msg", "mock worker panic message", "SIGILL"),
        ("bounds", "index out of bounds", "SIGILL"),
        ("overflow", "overflow", "SIGILL"),
        ("stack", "SIGTRAP", "SIGTRAP"),
        ("abort", "SIGABRT", "SIGABRT"),
        ("divide", ", at address 0x", "SIGFPE"),
        ("cut-file", "SIGBUS: ", "SIGBUS"),
        ("null", ", at address 0x0000000000000000)", "SIGSEGV"),
        ("full-c-stack", ", at address 0x", "SIGSEGV"),
    ] {
        let dir = CaseDir::new(kind);
        let (code, err, took) = run_case("direct-owner", kind, dir.path());
        assert_eq!(code, Some(EXIT_CODE), "{kind}: code={code:?} took={took:?}\n{err}");
        assert!(err.contains(expect_msg), "{kind}: missing {expect_msg:?} in:\n{err}");
        assert!(err.contains(expect_sig), "{kind}: missing {expect_sig:?} in:\n{err}");
        assert!(err.contains("went well"), "{kind}: missing orderly verdict in:\n{err}");
        if let Some(at) = err.lines().find_map(|l| l.strip_prefix("the fault is at ")) {
            assert!(err.contains(&format!(", at address {at})")), "{kind}: {err}");
        }
        assert_clean_card_trace(kind, dir.path());
        println!("  ok worker-thread {kind} (code {EXIT_CODE}, {took:?})");
    }
    let dir = CaseDir::new("late-before-end");
    let (code, err, took) = run_case("direct-owner", "late-before-end", dir.path());
    assert_eq!(code, Some(EXIT_NOT_IN_ORDER), "late-before-end: code={code:?} took={took:?}\n{err}");
    assert!(err.contains("gaudium: a panic (SIGBUS: "), "late-before-end: missing panic line in:\n{err}");
    assert_clean_card_trace("late-before-end", dir.path());
    println!("  ok worker-thread late-before-end (code {EXIT_NOT_IN_ORDER}, {took:?})");
}

fn test_main_thread_panic() {
    for (kind, word) in [("main-panic", "mock main thread panic"), ("main-full-c-stack", "SIGSEGV: ")] {
        let dir = CaseDir::new(kind);
        let (code, err, took) = run_case("parent-worker", kind, dir.path());
        assert_eq!(code, Some(EXIT_NOT_IN_ORDER), "{kind}: code={code:?}\n{err}");
        assert!(err.contains(word), "{kind} stderr:\n{err}");
        assert!(
            err.contains("the parked thread is the program's first"),
            "{kind} stderr:\n{err}"
        );
        assert_clean_card_trace(kind, dir.path());
        println!("  ok {kind} drained child worker (code {EXIT_NOT_IN_ORDER}, {took:?})");
    }
}

fn test_child_worker_panic() {
    for kind in ["worker-panic", "worker-panic-sock"] {
        let dir = CaseDir::new(kind);
        let (mut child, _sock, _note) = spawn_mock_worker(dir.path(), kind);
        let start = Instant::now();
        let status = loop {
            if let Some(st) = child.try_wait().unwrap() {
                break st;
            }
            assert!(start.elapsed() < Duration::from_secs(15), "{kind} timed out");
            std::thread::sleep(Duration::from_millis(5));
        };
        let werr = fs::read_to_string(dir.path().join("worker.err")).unwrap_or_default();
        assert_eq!(status.code(), Some(EXIT_CODE), "{kind}: {status}\n{werr}");
        assert!(werr.contains("mock child worker panic"), "{kind} stderr:\n{werr}");
        assert!(werr.contains("went well"), "{kind} stderr:\n{werr}");
        assert_clean_card_trace(kind, dir.path());
        println!("  ok child-worker {kind} drained card (code {EXIT_CODE}, {:?})", start.elapsed());
    }
}

fn test_lock_held_bounded_drain() {
    let dir = CaseDir::new("lock-held");
    let (code, err, took) = run_case("parent-worker", "lock-held", dir.path());
    assert_eq!(code, Some(EXIT_NOT_IN_ORDER), "lock-held: code={code:?}\n{err}");
    assert!(err.contains("panicked while holding shutdown lock"), "lock-held stderr:\n{err}");
    assert!(err.contains("did not end in time"), "lock-held stderr:\n{err}");
    assert!(took >= SHORT && took < Duration::from_secs(10), "lock-held took={took:?}");
    assert_clean_card_trace("lock-held", dir.path());
    println!("  ok lock-held bounded drain (code {EXIT_NOT_IN_ORDER}, {took:?})");
}

fn test_unconfirmed_drain_holds_process() {
    let dir = CaseDir::new("unconfirmed");
    let err_file = File::create(dir.path().join("err")).unwrap();
    let start = Instant::now();
    let mut child = Command::new("/proc/self/exe")
        .env(ROLE_ENV, "unconfirmed-hold")
        .env(DIR_ENV, dir.path())
        .env(KIND_ENV, "hold")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::from(err_file))
        .spawn()
        .unwrap();
    // Wait until guard reports that it is holding the process for the open card.
    loop {
        let err = fs::read_to_string(dir.path().join("err")).unwrap_or_default();
        if err.contains("The process stays until that has ended") {
            break;
        }
        assert!(
            child.try_wait().unwrap().is_none() && start.elapsed() < Duration::from_secs(15),
            "unconfirmed-hold exited early or timed out:\n{err}"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    // Must stay alive while mock card remains open past another limit interval.
    std::thread::sleep(SHORT);
    assert!(
        child.try_wait().unwrap().is_none(),
        "process exited while mock card was still open"
    );
    // Release the mock card and verify the process exits promptly with EXIT_NOT_IN_ORDER.
    fs::write(dir.path().join("freed"), "1").unwrap();
    let status = loop {
        if let Some(st) = child.try_wait().unwrap() {
            break st;
        }
        assert!(start.elapsed() < Duration::from_secs(15), "did not exit after card release");
        std::thread::sleep(Duration::from_millis(5));
    };
    let err = fs::read_to_string(dir.path().join("err")).unwrap_or_default();
    assert_eq!(status.code(), Some(EXIT_NOT_IN_ORDER), "unconfirmed-hold:\n{err}");
    assert_clean_card_trace("unconfirmed-hold", dir.path());
    println!("  ok unconfirmed drain held process until release (code {EXIT_NOT_IN_ORDER})");
}

fn test_asm_abi_layout() {
    panic_guard::verify_asm_abi().unwrap();
    println!("  ok panic_park_x86_64.S ABI layout matches Rust definitions");
}

fn test_second_panic_in_handler() {
    // 1. Second panic in `watch` while a card is open in this process: must NOT kill early;
    //    card owner drains and closes cleanly, then `leave` exits EXIT_NOT_IN_ORDER.
    let dir = CaseDir::new("watch-second-open");
    let (code, err, took) = run_case("direct-owner", "watch-second-open", dir.path());
    assert_eq!(code, Some(EXIT_NOT_IN_ORDER), "watch-second-open: code={code:?}\n{err}");
    assert!(
        err.contains("while a card may be open; holding this process"),
        "watch-second-open stderr:\n{err}"
    );
    assert_clean_card_trace("watch-second-open", dir.path());
    println!("  ok second panic in watch with open card waited for CLOSE_CARD (code {EXIT_NOT_IN_ORDER}, {took:?})");

    // 2. Second panic in `watch` while a child worker still holds a card (main parked):
    //    parent MUST stay alive (hold the process) rather than exiting while child holds card.
    let dir = CaseDir::new("watch-second-open-child");
    let err_file = File::create(dir.path().join("err")).unwrap();
    let start = Instant::now();
    let mut child = Command::new("/proc/self/exe")
        .env(ROLE_ENV, "parent-worker")
        .env(DIR_ENV, dir.path())
        .env(KIND_ENV, "watch-second-open-child")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::from(err_file))
        .spawn()
        .unwrap();
    loop {
        let err = fs::read_to_string(dir.path().join("err")).unwrap_or_default();
        if err.contains("while a card may be open; holding this process") {
            break;
        }
        assert!(
            child.try_wait().unwrap().is_none() && start.elapsed() < Duration::from_secs(10),
            "watch-second-open-child exited early or timed out:\n{err}"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    std::thread::sleep(SHORT);
    assert!(
        child.try_wait().unwrap().is_none(),
        "watch-second-open-child exited while child worker still held card"
    );
    let _ = child.kill();
    let _ = child.wait();
    // Wait for mock child worker to notice EOF on parent socket and close its mock card cleanly.
    let wstart = Instant::now();
    while !read_trace(dir.path()).iter().any(|e| e == "CLOSE_CARD") {
        assert!(wstart.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(10));
    }
    println!("  ok second panic in watch with child worker held parent process");

    // 3. Second panic in `watch` AFTER `hold_the_process()` confirms no card/child is open:
    //    must end immediately with EXIT_NOT_IN_ORDER without looping.
    let dir = CaseDir::new("watch-second-safe");
    let (code, err, took) = run_case("direct-owner", "watch-second-safe", dir.path());
    assert_eq!(code, Some(EXIT_NOT_IN_ORDER), "watch-second-safe: code={code:?}\n{err}");
    assert!(
        err.contains("second panic inside the panic guard ends this process"),
        "watch-second-safe stderr:\n{err}"
    );
    assert!(took < Duration::from_secs(10), "watch-second-safe took {took:?}");
    assert_clean_card_trace("watch-second-safe", dir.path());
    println!("  ok second panic in watch with no card ended at once (code {EXIT_NOT_IN_ORDER}, {took:?})");

    // 4. Second panic in `leave` while a card is unconfirmed: must park and hold the process.
    let dir = CaseDir::new("leave-second-open");
    let err_file = File::create(dir.path().join("err")).unwrap();
    let start = Instant::now();
    let mut child = Command::new("/proc/self/exe")
        .env(ROLE_ENV, "direct-owner")
        .env(DIR_ENV, dir.path())
        .env(KIND_ENV, "leave-second-open")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::from(err_file))
        .spawn()
        .unwrap();
    loop {
        let err = fs::read_to_string(dir.path().join("err")).unwrap_or_default();
        if err.contains("while a card may be open; holding this process") {
            break;
        }
        assert!(
            child.try_wait().unwrap().is_none() && start.elapsed() < Duration::from_secs(10),
            "leave-second-open exited early or timed out:\n{err}"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    std::thread::sleep(SHORT);
    assert!(
        child.try_wait().unwrap().is_none(),
        "leave-second-open exited while card was unconfirmed"
    );
    let _ = child.kill();
    let _ = child.wait();
    println!("  ok second panic in leave with unconfirmed card held process");

    // 5. Second panic in `leave` AFTER `hold_the_process()` confirms no card is open:
    //    must end immediately with EXIT_NOT_IN_ORDER without looping.
    let dir = CaseDir::new("leave-second-safe");
    let (code, err, took) = run_case("direct-owner", "leave-second-safe", dir.path());
    assert_eq!(code, Some(EXIT_NOT_IN_ORDER), "leave-second-safe: code={code:?}\n{err}");
    assert!(err.contains("mock worker panic message"), "leave-second-safe stderr:\n{err}");
    assert!(
        err.contains("second panic inside the panic guard ends this process"),
        "leave-second-safe stderr:\n{err}"
    );
    assert!(took < Duration::from_secs(10), "leave-second-safe took {took:?}");
    assert_clean_card_trace("leave-second-safe", dir.path());
    println!("  ok second panic in leave with no card ended at once (code {EXIT_NOT_IN_ORDER}, {took:?})");
}

fn test_guard_resilience_and_scale() {
    for (kind, expect_code) in [
        ("many-80", EXIT_CODE),
        ("twice-null-panic", EXIT_NOT_IN_ORDER),
        ("twice-panic-null", EXIT_NOT_IN_ORDER),
        ("twice-panic-panic", EXIT_CODE),
        ("own-stacks", 0),
        ("foreign-ill", EXIT_CODE),
        ("foreign-term", 0),
        ("raise-ill", EXIT_CODE),
        ("raise-trap", EXIT_CODE),
        ("raise-segv", EXIT_CODE),
        ("pre-tid-sync-fault", EXIT_CODE),
        ("wait-all-grew-used-len", EXIT_CODE),
        ("wait-all-reused-slot", EXIT_CODE),
    ] {
        let dir = CaseDir::new(kind);
        let (code, err, took) = run_case("resilience", kind, dir.path());
        assert_eq!(code, Some(expect_code), "{kind}: code={code:?} took={took:?}\n{err}");
        if kind.starts_with("twice-") {
            assert_eq!(err.contains("another thread faulted"), expect_code == EXIT_NOT_IN_ORDER, "{kind}:\n{err}");
        }
        if kind.starts_with("raise-") {
            assert!(
                err.contains("That thread stays parked"),
                "{kind}: expected parked diagnostic in:\n{err}"
            );
        }
        assert_clean_card_trace(kind, dir.path());
        println!("  ok resilience {kind} (code {expect_code}, {took:?})");
    }

    // Outside-process signal resilience: watcher-first, watcher-later, process-twice,
    // sa-restart-ill, sa-restart-trap. Signals come from the parent process (different PID).
    for (kind, sig, mode) in [
        ("watcher-first", 4, "tgkill-once"),
        ("watcher-later", 4, "tgkill-once"),
        ("process-twice", 4, "kill-thrice"),
        ("sa-restart-ill", 4, "tgkill-reader"),
        ("sa-restart-trap", 5, "tgkill-reader"),
    ] {
        let dir = CaseDir::new(kind);
        let err_file = File::create(dir.path().join("err")).unwrap();
        let start = Instant::now();
        let mut child = Command::new("/proc/self/exe")
            .env(ROLE_ENV, "resilience")
            .env(DIR_ENV, dir.path())
            .env(KIND_ENV, kind)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::from(err_file))
            .spawn()
            .unwrap();
        until(&dir.path().join("ready"), Duration::from_secs(10));
        let cpid = child.id() as i32;
        match mode {
            "tgkill-once" => {
                let tid: i32 = fs::read_to_string(dir.path().join("ready"))
                    .unwrap()
                    .trim()
                    .parse()
                    .unwrap();
                // SAFETY: parent sends outside SIGILL to child's panic-guard watcher thread.
                assert_eq!(unsafe { syscall(SYS_TGKILL, cpid, tid, sig) }, 0);
                fs::write(dir.path().join("sent"), "1").unwrap();
            }
            "tgkill-reader" => {
                let tid: i32 = fs::read_to_string(dir.path().join("ready"))
                    .unwrap()
                    .trim()
                    .parse()
                    .unwrap();
                // Give the reader thread time to enter the kernel `read(2)` syscall.
                std::thread::sleep(Duration::from_millis(40));
                // SAFETY: parent sends outside SIGILL/SIGTRAP directly to blocked reader thread.
                assert_eq!(unsafe { syscall(SYS_TGKILL, cpid, tid, sig) }, 0);
            }
            "kill-thrice" => {
                for _ in 0..3 {
                    // SAFETY: parent sends outside `kill -ILL <pid>` repeatedly.
                    let _ = unsafe { kill(cpid, sig) };
                    std::thread::sleep(Duration::from_millis(80));
                }
            }
            _ => unreachable!(),
        }
        let status = loop {
            if let Some(st) = child.try_wait().unwrap() {
                break st;
            }
            if start.elapsed() > Duration::from_secs(20) {
                let _ = child.kill();
                let _ = child.wait();
                let err = fs::read_to_string(dir.path().join("err")).unwrap_or_default();
                panic!("{kind} timed out:\n{err}");
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        let took = start.elapsed();
        let err = fs::read_to_string(dir.path().join("err")).unwrap_or_default();
        assert_eq!(status.code(), Some(EXIT_CODE), "{kind}: status={status} took={took:?}\n{err}");
        if kind != "watcher-later" {
            assert!(
                err.contains("(from outside)") && !err.contains("That thread stays parked"),
                "{kind}: expected outside signal diagnostic without parked claim:\n{err}"
            );
        }
        assert_clean_card_trace(kind, dir.path());
        println!("  ok resilience {kind} (code {EXIT_CODE}, {took:?})");
    }

    // Run `birth-sigill-race` across 15 fresh processes with the hammer in the PARENT process
    // (outside PID!) so outside SIGILL races thread birth repeatedly.
    let birth_start = Instant::now();
    for round in 0..15 {
        let dir = CaseDir::new(&format!("birth-sigill-race-{round}"));
        let err_file = File::create(dir.path().join("err")).unwrap();
        let start = Instant::now();
        let mut child = Command::new("/proc/self/exe")
            .env(ROLE_ENV, "resilience")
            .env(DIR_ENV, dir.path())
            .env(KIND_ENV, "birth-sigill-race")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::from(err_file))
            .spawn()
            .unwrap();
        until(&dir.path().join("ready"), Duration::from_secs(10));
        let cpid = child.id() as i32;
        let stop_path = dir.path().join("stop-hammer");
        let stopped_path = dir.path().join("hammer-stopped");
        let started_path = dir.path().join("hammer-started");
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_h = Arc::clone(&stop_flag);
        let hammer = std::thread::spawn(move || {
            let task_dir = PathBuf::from(format!("/proc/{cpid}/task"));
            fs::write(started_path, "1").unwrap();
            while !stop_h.load(SeqCst) && !stop_path.exists() {
                // SAFETY: parent sends outside SIGILL to child process and its threads; ignore ESRCH.
                unsafe {
                    let _ = kill(cpid, 4);
                }
                if let Ok(entries) = fs::read_dir(&task_dir) {
                    for entry in entries.flatten() {
                        if let Ok(tid) = entry.file_name().to_str().unwrap_or("").parse::<i32>() {
                            unsafe {
                                let _ = syscall(SYS_TGKILL, cpid, tid, 4);
                            }
                        }
                    }
                }
                std::thread::yield_now();
            }
            let _ = fs::write(stopped_path, "1");
        });
        let status = loop {
            if let Some(st) = child.try_wait().unwrap() {
                break st;
            }
            if start.elapsed() > Duration::from_secs(20) {
                stop_flag.store(true, SeqCst);
                let _ = child.kill();
                let _ = child.wait();
                let _ = hammer.join();
                let err = fs::read_to_string(dir.path().join("err")).unwrap_or_default();
                panic!("birth-sigill-race round {round} timed out:\n{err}");
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        stop_flag.store(true, SeqCst);
        let _ = hammer.join();
        let err = fs::read_to_string(dir.path().join("err")).unwrap_or_default();
        assert_eq!(
            status.code(),
            Some(EXIT_CODE),
            "birth-sigill-race round {round}: status={status}\n{err}"
        );
        assert_clean_card_trace("birth-sigill-race", dir.path());
    }
    println!(
        "  ok resilience birth-sigill-race x15 (code {EXIT_CODE}, {:?})",
        birth_start.elapsed()
    );

    // `leave-hold`: outside tgkill(leaving, SIGILL) while card is unconfirmed must keep holding.
    let dir = CaseDir::new("leave-hold");
    let err_file = File::create(dir.path().join("err")).unwrap();
    let start = Instant::now();
    let mut child = Command::new("/proc/self/exe")
        .env(ROLE_ENV, "resilience")
        .env(DIR_ENV, dir.path())
        .env(KIND_ENV, "leave-hold")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::from(err_file))
        .spawn()
        .unwrap();
    until(&dir.path().join("ready"), Duration::from_secs(10));
    let leaving_tid: i32 = fs::read_to_string(dir.path().join("ready"))
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    loop {
        let err = fs::read_to_string(dir.path().join("err")).unwrap_or_default();
        if err.contains("The process stays until that has ended") {
            break;
        }
        assert!(
            child.try_wait().unwrap().is_none() && start.elapsed() < Duration::from_secs(10),
            "leave-hold exited early or timed out:\n{err}"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    // SAFETY: parent sends outside SIGILL to child's `leaving` thread while card is unconfirmed.
    assert_eq!(unsafe { syscall(SYS_TGKILL, child.id() as i32, leaving_tid, 4) }, 0);
    std::thread::sleep(Duration::from_millis(600));
    assert!(
        child.try_wait().unwrap().is_none(),
        "leave-hold exited when leaving thread received outside SIGILL"
    );
    let _ = child.kill();
    let _ = child.wait();
    println!("  ok resilience leave-hold stayed alive under outside tgkill(SIGILL)");

    for kind in ["storm", "tracker-fast-wake"] {
        let dir = CaseDir::new(kind);
        let (code, err, took) = run_case("resilience", kind, dir.path());
        assert_eq!(code, Some(0), "{kind}: code={code:?} took={took:?}\n{err}");
        println!("  ok resilience {kind} ({:?}, {took:?})", read_trace(dir.path()));
    }
}

fn test_parked_waits_let_card_owners_drain() {
    for (kind, expect) in [
        ("load", "mock helper panicked during load"),
        ("serve", "mock helper panicked while serving"),
        ("reader", "mock card inbox reader panicked"),
        ("drop", "mock helper panicked in drop"),
    ] {
        let dir = CaseDir::new(kind);
        let (code, err, took) = run_case("waiting-owner", kind, dir.path());
        assert_eq!(code, Some(EXIT_CODE), "{kind}: code={code:?} took={took:?}\n{err}");
        assert!(err.contains(expect), "{kind}: missing {expect:?} in:\n{err}");
        assert!(err.contains("went well"), "{kind}: missing orderly verdict in:\n{err}");
        assert_clean_card_trace(kind, dir.path());
        println!("  ok parked helper {kind} drained card (code {EXIT_CODE}, {took:?})");
    }
}

fn test_threads_that_begin_late_or_never() {
    for kind in ["fault-is-finished", "fault-full-queue", "late-runs", "late-is-given-up", "stale-look"] {
        let dir = CaseDir::new(kind);
        let (code, err, took) = run_case("startup", kind, dir.path());
        assert_eq!(code, Some(EXIT_CODE), "{kind}: code={code:?} took={took:?}\n{err}");
        assert!(err.contains("went well"), "{kind}: missing orderly verdict in:\n{err}");
        assert_clean_card_trace(kind, dir.path());
        println!("  ok startup {kind} (code {EXIT_CODE}, {took:?})");
    }
}

fn test_a_full_queue_loses_no_wake() {
    for (what, expect) in [("room", 0), ("stop", 0), ("stranger", EXIT_CODE), ("ends", 0), ("returns", 0), ("leaves", 0), ("parks", EXIT_CODE)] {
        for when in ["looked", "between", "asleep"] {
            let kind = format!("{what}-{when}");
            let dir = CaseDir::new(&kind);
            let (code, err, took) = run_case("sender", &kind, dir.path());
            assert_eq!(code, Some(expect), "{kind}: code={code:?} took={took:?}\n{err}");
            assert_clean_card_trace(&kind, dir.path());
            println!("  ok full queue {kind} (code {expect}, {took:?})");
        }
    }
}

fn test_packing_thread_panics() {
    for (kind, expect_msg) in [
        ("pack-worker", "mock packing worker panic"),
        ("pack-producer", "mock packing producer panic"),
    ] {
        let dir = CaseDir::new(kind);
        let (code, err, took) = run_case("packing-owner", kind, dir.path());
        assert_eq!(code, Some(EXIT_CODE), "{kind}: code={code:?} took={took:?}\n{err}");
        assert!(err.contains(expect_msg), "{kind}: missing {expect_msg:?} in:\n{err}");
        assert!(err.contains("went well"), "{kind}: missing orderly verdict in:\n{err}");
        assert_clean_card_trace(kind, dir.path());
        println!("  ok packing-thread {kind} drained card (code {EXIT_CODE}, {took:?})");
    }
}

fn test_external_signals() {
    const SYS_TGKILL: std::ffi::c_long = 234;
    for (kind, sig, expect_code, expect_status) in [
        ("ext-term", 15, 0, "hit=None outside=1 asked=false"),
        ("ext-hup", 1, 0, "hit=None outside=1 asked=false"),
        ("ext-quit", 3, 0, "hit=None outside=1 asked=false"),
        // ignored at the start: only the SIGTERM behind them asks
        ("ext-ignored-hup", 1, 0, "hit=None outside=1 asked=false"),
        ("ext-ignored-quit", 3, 0, "hit=None outside=1 asked=false"),
        ("ext-ill", 4, EXIT_CODE, "hit=Some((4, false)) outside=0 asked=true"),
        ("ext-ill-pid", 4, EXIT_CODE, "hit=Some((4, false)) outside=0 asked=true"),
        ("ext-bus", 7, EXIT_CODE, "hit=Some((7, false)) outside=0 asked=true"),
        ("ext-fpe", 8, EXIT_CODE, "hit=Some((8, false)) outside=0 asked=true"),
        ("ext-segv", 11, EXIT_CODE, "hit=Some((11, false)) outside=0 asked=true"),
        ("ext-term-during-panic", 15, EXIT_NOT_IN_ORDER, "outside=1"),
    ] {
        let dir = CaseDir::new(kind);
        let err_file = File::create(dir.path().join("err")).unwrap();
        let ignored = kind.starts_with("ext-ignored");
        // (`exec` keeps the number of the process and what is ignored)
        let exe = fs::read_link("/proc/self/exe").unwrap();
        let mut start = Command::new(if ignored { Path::new("/bin/sh") } else { &exe });
        if ignored {
            start.args(["-c", "trap '' HUP QUIT; exec \"$0\""]).arg(&exe);
        }
        let mut child = start
            .env(ROLE_ENV, "external-signal")
            .env(DIR_ENV, dir.path())
            .env(KIND_ENV, kind)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::from(err_file))
            .spawn()
            .unwrap();
        until(&dir.path().join("ready"), Duration::from_secs(10));
        if kind == "ext-ill" {
            let tid: i32 = fs::read_to_string(dir.path().join("ready"))
                .unwrap()
                .trim()
                .parse()
                .unwrap();
            // SAFETY: sends SIGILL to the child's dedicated helper thread from outside.
            assert_eq!(unsafe { syscall(SYS_TGKILL, child.id() as i32, tid, sig) }, 0);
        } else {
            // SAFETY: sending signal to our own live child process.
            assert_eq!(unsafe { kill(child.id() as i32, sig) }, 0);
        }
        if ignored {
            std::thread::sleep(Duration::from_millis(200));
            assert!(child.try_wait().unwrap().is_none() && !dir.path().join("status").exists(), "{kind}: it stopped");
            // SAFETY: as above.
            assert_eq!(unsafe { kill(child.id() as i32, 15) }, 0);
        }
        let start = Instant::now();
        let status = loop {
            if let Some(st) = child.try_wait().unwrap() {
                break st;
            }
            if start.elapsed() > Duration::from_secs(15) {
                let _ = child.kill();
                let _ = child.wait();
                let err = fs::read_to_string(dir.path().join("err")).unwrap_or_default();
                panic!("{kind} timed out:\n{err}");
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        let err = fs::read_to_string(dir.path().join("err")).unwrap_or_default();
        assert_eq!(status.code(), Some(expect_code), "{kind}: {status}\n{err}");
        if expect_status.starts_with("hit=Some") {
            assert!(!err.contains(", at address"), "{kind}: the sender is no address:\n{err}");
            assert!(
                err.contains("(from outside)") && !err.contains("That thread stays parked"),
                "{kind}: expected outside signal diagnostic without parked claim:\n{err}"
            );
        }
        let got = fs::read_to_string(dir.path().join("status")).unwrap_or_default();
        if kind == "ext-term-during-panic" {
            assert!(got.contains(expect_status), "{kind}: {got}\n{err}");
        } else {
            assert_eq!(got, expect_status, "{kind}: {got}\n{err}");
        }
        println!("  ok external signal {kind} (code {expect_code})");
    }
}

/// Native OpenRattle thread naming contract (#1092): verifies that the shared thread-start helper
/// sets `/proc/self/task/<tid>/comm` via `prctl(PR_SET_NAME)` for `panic-guard`, `spawn_os`,
/// `spawn_scoped_os`, `spawn_on`, and `spawn_scoped_on`, while leaving unnamed threads' inherited
/// comm intact.
fn test_native_thread_names_set_proc_comm() {
    let dir = CaseDir::new("thread-names");
    let (code, err, _) = run_case("thread-names", "all", dir.path());
    assert_eq!(code, Some(0), "thread-names failed: code={code:?}\n{err}");
    println!("  ok native thread names set /proc/self/task/<tid>/comm");
}

fn role_thread_names() {
    fn read_comm(tid: i32) -> String {
        fs::read_to_string(format!("/proc/self/task/{tid}/comm"))
            .unwrap()
            .trim_end_matches('\n')
            .to_string()
    }
    fn read_self_comm() -> String {
        // SAFETY: `gettid` takes no arguments and returns the calling thread's kernel tid.
        read_comm(unsafe { gettid() })
    }
    signals::install();
    panic_guard::install().unwrap();
    // 1. `panic-guard` watcher thread itself has its kernel comm set.
    let mut found_guard = false;
    for entry in fs::read_dir("/proc/self/task").unwrap() {
        let tid: i32 = entry.unwrap().file_name().to_str().unwrap().parse().unwrap();
        if read_comm(tid) == "panic-guard" {
            found_guard = true;
            break;
        }
    }
    assert!(found_guard, "panic-guard thread comm was not set in /proc/self/task/*/comm");

    // 2. `threads::spawn_os` truncates names > 15 bytes cleanly.
    let got = threads::spawn_os(
        std::thread::Builder::new().name("gaudium-idle-park".into()),
        read_self_comm,
    )
    .unwrap()
    .join()
    .unwrap();
    assert_eq!(got, "gaudium-idle-pa");

    // 3. `threads::spawn_on` (tracked via `ParkTracker::start`) sets comm.
    let got = threads::wait(
        threads::spawn_on(
            std::thread::Builder::new().name("gaudium-live-hb".into()),
            read_self_comm,
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(got, "gaudium-live-hb");

    // 4. `threads::spawn_scoped_on` (tracked scoped) sets comm.
    let got = threads::scope(|s| {
        threads::wait(
            threads::spawn_scoped_on(
                std::thread::Builder::new().name("direct-readouts".into()),
                s,
                read_self_comm,
            )
            .unwrap(),
        )
        .unwrap()
    })
    .unwrap();
    assert_eq!(got, "direct-readouts");

    // 5. `threads::spawn_scoped_os` (`std::thread::Scope`) sets comm.
    let got = std::thread::scope(|s| {
        threads::spawn_scoped_os(
            std::thread::Builder::new().name("image-group".into()),
            s,
            read_self_comm,
        )
        .unwrap()
        .join()
        .unwrap()
    });
    assert_eq!(got, "image-group");

    // 6. Unnamed thread keeps inherited comm (non-empty, matches main thread's comm).
    let main_comm = read_self_comm();
    let got = threads::spawn_os(std::thread::Builder::new(), read_self_comm)
        .unwrap()
        .join()
        .unwrap();
    assert_eq!(got, main_comm);
}

/// Regression for #1099: a parent process whose child worker holds the card (`card_taken() == false`,
/// matching the real server) receives an external `tgkill(pid, pid, SIGILL)` on its main thread.
/// Because `own == 0`, the main thread is NOT parked: `no_way_out()` must return `None` so the parent
/// drains and closes its child worker cleanly and exits `EXIT_CODE` (70) without `NOT IN ORDER` or
/// `Do not kill it`.
fn test_external_main_with_child_worker() {
    const SYS_TGKILL: std::ffi::c_long = 234;
    let dir = CaseDir::new("ext-main-with-child");
    let err_file = File::create(dir.path().join("err")).unwrap();
    let mut child = Command::new("/proc/self/exe")
        .env(ROLE_ENV, "parent-worker")
        .env(DIR_ENV, dir.path())
        .env(KIND_ENV, "ext-main-with-child")
        .stderr(Stdio::from(err_file))
        .spawn()
        .unwrap();
    until(&dir.path().join("ready"), Duration::from_secs(10));
    let main_tid: i32 = fs::read_to_string(dir.path().join("ready")).unwrap().trim().parse().unwrap();
    assert_eq!(main_tid, child.id() as i32, "expected parent main thread tid == pid");
    std::thread::sleep(Duration::from_millis(20));
    // SAFETY: sends outside SIGILL directly to the child's main thread.
    assert_eq!(unsafe { syscall(SYS_TGKILL, child.id() as i32, main_tid, 4i32) }, 0);
    let start = Instant::now();
    let status = loop {
        if let Some(st) = child.try_wait().unwrap() {
            break st;
        }
        if start.elapsed() > Duration::from_secs(15) {
            let _ = child.kill();
            let _ = child.wait();
            let err = fs::read_to_string(dir.path().join("err")).unwrap_or_default();
            panic!("ext-main-with-child timed out:\n{err}");
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    let err = fs::read_to_string(dir.path().join("err")).unwrap_or_default();
    assert_eq!(status.code(), Some(EXIT_CODE), "ext-main-with-child: {status}\n{err}");
    assert!(
        err.contains("(from outside)")
            && err.contains("went well: no card is open")
            && !err.contains("NOT IN ORDER")
            && !err.contains("Do not kill it")
            && !err.contains("That thread stays parked"),
        "ext-main-with-child unexpected stderr:\n{err}"
    );
    let got = fs::read_to_string(dir.path().join("status")).unwrap_or_default();
    assert_eq!(got, "hit=Some((4, false)) asked=true", "ext-main-with-child status: {got}\n{err}");
    assert_clean_card_trace("ext-main-with-child", dir.path());
    println!("  ok external SIGILL on server main thread with child worker -> exit {EXIT_CODE} (#1099)");
}

fn main() {
    if let Ok(role) = std::env::var(ROLE_ENV) {
        let dir = PathBuf::from(std::env::var(DIR_ENV).unwrap());
        let kind = std::env::var(KIND_ENV).unwrap_or_default();
        match role.as_str() {
            "direct-owner" => role_direct_owner(&dir, &kind),
            "card-worker" => role_card_worker(&dir, &kind),
            "parent-worker" => role_parent_with_worker(&dir, &kind),
            "unconfirmed-hold" => role_unconfirmed_hold(&dir),
            "packing-owner" => role_packing_owner(&dir, &kind),
            "waiting-owner" => role_waiting_owner(&dir, &kind),
            "startup" => role_startup(&dir, &kind),
            "sender" => role_sender(&dir, &kind),
            "external-signal" => role_external_signal(&dir, &kind),
            "resilience" => role_resilience(&dir, &kind),
            "thread-names" => role_thread_names(),
            other => panic!("unknown role: {other}"),
        }
        return;
    }

    println!("Running native OpenRattle panic-guard mock-card contract...");
    test_asm_abi_layout();
    test_native_thread_names_set_proc_comm();
    test_worker_thread_panics();
    test_main_thread_panic();
    test_child_worker_panic();
    test_lock_held_bounded_drain();
    test_unconfirmed_drain_holds_process();
    test_packing_thread_panics();
    test_parked_waits_let_card_owners_drain();
    test_threads_that_begin_late_or_never();
    test_a_full_queue_loses_no_wake();
    test_second_panic_in_handler();
    test_guard_resilience_and_scale();
    test_external_signals();
    test_external_main_with_child_worker();
    println!("native panic-guard checks passed");
}
