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
use gaudium_both::signals;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::SeqCst};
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
    fn kill(pid: i32, sig: i32) -> i32;
    fn syscall(number: std::ffi::c_long, ...) -> std::ffi::c_long;
    fn signal(sig: i32, handler: usize) -> usize;
    fn gettid() -> i32;
}

extern "C" fn foreign_handler(_: i32) {}

fn take_the_handlers() {
    for sig in [4, 5, 6, 15] {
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
        other => panic!("unknown panic kind: {other}"),
    }
}

fn until(path: &Path, timeout: Duration) {
    let start = Instant::now();
    while !path.exists() {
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
    if kind == "leave-second" {
        panic_guard::panic_in_leave_for_test();
    }
    let mut card = MockCard::open(dir);
    let queued = Arc::new(AtomicBool::new(false));
    let worker_tid = Arc::new(AtomicU32::new(0));
    let q_clone = Arc::clone(&queued);
    let tid_clone = Arc::clone(&worker_tid);
    let panic_kind = if kind == "leave-second" {
        "panic-msg".to_owned()
    } else {
        kind.to_owned()
    };
    std::thread::spawn(move || {
        // SAFETY: `gettid` takes no arguments.
        tid_clone.store(unsafe { gettid() } as u32, SeqCst);
        while !q_clone.load(SeqCst) {
            std::thread::yield_now();
        }
        trigger_panic(&panic_kind);
    });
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
    card.drain_unmap_close(Duration::from_millis(40));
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

/// Parent role for main-thread panic, lock-held panic, or second-panic-in-watch with a child worker.
fn role_parent_with_worker(dir: &Path, kind: &str) {
    signals::install();
    panic_guard::install().unwrap();
    panic_guard::set_limit(SHORT);
    let (_worker, _sock, _note) = spawn_mock_worker(dir, "normal");
    match kind {
        "main-panic" => {
            panic!("mock main thread panic");
        }
        "watch-second" => {
            panic_guard::panic_in_handler_for_test();
            panic!("first panic before handler panic");
        }
        "lock-held" => {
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
    signals::install();
    panic_guard::install().unwrap();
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
        ("panic-msg", "mock worker panic message", "SIGILL"),
        ("bounds", "index out of bounds", "SIGILL"),
        ("overflow", "overflow", "SIGILL"),
        ("stack", "SIGTRAP", "SIGTRAP"),
        ("abort", "SIGABRT", "SIGABRT"),
    ] {
        let dir = CaseDir::new(kind);
        let (code, err, took) = run_case("direct-owner", kind, dir.path());
        assert_eq!(code, Some(EXIT_CODE), "{kind}: code={code:?} took={took:?}\n{err}");
        assert!(err.contains(expect_msg), "{kind}: missing {expect_msg:?} in:\n{err}");
        assert!(err.contains(expect_sig), "{kind}: missing {expect_sig:?} in:\n{err}");
        assert!(err.contains("went well"), "{kind}: missing orderly verdict in:\n{err}");
        assert_clean_card_trace(kind, dir.path());
        println!("  ok worker-thread {kind} (code {EXIT_CODE}, {took:?})");
    }
}

fn test_main_thread_panic() {
    let dir = CaseDir::new("main-panic");
    let (code, err, took) = run_case("parent-worker", "main-panic", dir.path());
    assert_eq!(code, Some(EXIT_NOT_IN_ORDER), "main-panic: code={code:?}\n{err}");
    assert!(err.contains("mock main thread panic"), "main-panic stderr:\n{err}");
    assert!(
        err.contains("the parked thread is the program's first"),
        "main-panic stderr:\n{err}"
    );
    assert_clean_card_trace("main-panic", dir.path());
    println!("  ok main-thread panic drained child worker (code {EXIT_NOT_IN_ORDER}, {took:?})");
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
    fs::write(dir.path().join("freed"), "").unwrap();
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

fn test_second_panic_in_handler() {
    // 1. Second panic inside panic_guard::watch (with child worker attached).
    let dir = CaseDir::new("watch-second");
    let (code, err, took) = run_case("parent-worker", "watch-second", dir.path());
    assert_eq!(code, Some(EXIT_NOT_IN_ORDER), "watch-second: code={code:?}\n{err}");
    assert!(err.contains("first panic before handler panic"), "watch-second stderr:\n{err}");
    assert!(
        err.contains("second panic inside the panic guard ends this process"),
        "watch-second stderr:\n{err}"
    );
    assert!(took < Duration::from_secs(10), "watch-second took {took:?}");
    // Wait briefly for the detached child worker to finish draining after parent exit closed its socket.
    let wait_start = Instant::now();
    while !read_trace(dir.path()).iter().any(|e| e == "CLOSE_CARD") {
        assert!(
            wait_start.elapsed() < Duration::from_secs(10),
            "child worker did not close after parent second-panic exit: {:?}",
            read_trace(dir.path())
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_clean_card_trace("watch-second-child", dir.path());
    println!("  ok second panic in watch ended without looping (code {EXIT_NOT_IN_ORDER}, {took:?})");

    // 2. Second panic inside panic_guard::leave (on_exit).
    let dir = CaseDir::new("leave-second");
    let (code, err, took) = run_case("direct-owner", "leave-second", dir.path());
    assert_eq!(code, Some(EXIT_NOT_IN_ORDER), "leave-second: code={code:?}\n{err}");
    assert!(err.contains("mock worker panic message"), "leave-second stderr:\n{err}");
    assert!(
        err.contains("second panic inside the panic guard ends this process"),
        "leave-second stderr:\n{err}"
    );
    assert!(took < Duration::from_secs(10), "leave-second took {took:?}");
    assert_clean_card_trace("leave-second", dir.path());
    println!("  ok second panic in leave ended without looping (code {EXIT_NOT_IN_ORDER}, {took:?})");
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
        ("ext-ill", 4, EXIT_CODE, "hit=Some((4, false)) outside=0 asked=true"),
        ("ext-term-during-panic", 15, EXIT_NOT_IN_ORDER, "outside=1"),
    ] {
        let dir = CaseDir::new(kind);
        let err_file = File::create(dir.path().join("err")).unwrap();
        let mut child = Command::new("/proc/self/exe")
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
        let got = fs::read_to_string(dir.path().join("status")).unwrap_or_default();
        if kind == "ext-term-during-panic" {
            assert!(got.contains(expect_status), "{kind}: {got}\n{err}");
        } else {
            assert_eq!(got, expect_status, "{kind}: {got}\n{err}");
        }
        println!("  ok external signal {kind} (code {expect_code})");
    }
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
            "external-signal" => role_external_signal(&dir, &kind),
            other => panic!("unknown role: {other}"),
        }
        return;
    }

    println!("Running native OpenRattle panic-guard mock-card contract...");
    test_worker_thread_panics();
    test_main_thread_panic();
    test_child_worker_panic();
    test_lock_held_bounded_drain();
    test_unconfirmed_drain_holds_process();
    test_packing_thread_panics();
    test_second_panic_in_handler();
    test_external_signals();
    println!("native panic-guard checks passed");
}
