//! Plain Cargo host tests for `#1131` Part 1: card-owner waits in `threads` and `ParkTracker`
//! end promptly when a helper thread is parked by a fault signal (`SIGILL`/`SIGTRAP`/`SIGABRT`),
//! letting the owner drain and close its mock card cleanly (exit 70), while ordinary waits wake
//! immediately via futex and ordinary Rust unwinds keep their payloads and propagation.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use gaudium_both::{panic_guard, signals, threads, trial_panic};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use gaudium_base::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const ROLE_ENV: &str = "GAUDIUM_OWNER_WAITS_ROLE";
const DIR_ENV: &str = "GAUDIUM_OWNER_WAITS_DIR";

fn run_role(role: &str) -> (Option<i32>, String, String, Duration) {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "gaudium-owner-waits-{}-{}-{role}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("accel")).unwrap();
    fs::write(dir.join("accel/accel0"), "").unwrap();

    let start = Instant::now();
    let out = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "owner_waits_child_entry", "--nocapture"])
        .env(ROLE_ENV, role)
        .env(DIR_ENV, &dir)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let elapsed = start.elapsed();
    let trace = fs::read_to_string(dir.join("trace")).unwrap_or_default();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    let _ = fs::remove_dir_all(&dir);
    (out.status.code(), trace, stderr, elapsed)
}

fn mock_card(dir: &Path) -> (File, panic_guard::Opened) {
    let opened = panic_guard::opening().expect("opening mock card");
    let file = File::open(dir.join("accel/accel0")).expect("open mock accel0");
    (file, opened)
}

fn drain_and_close(dir: &Path, card: (File, panic_guard::Opened), tag: &str) {
    let (file, opened) = card;
    drop(file);
    opened.closed(true);
    fs::write(dir.join("trace"), format!("DRAINED:{tag}\n")).unwrap();
}

#[test]
fn owner_waits_child_entry() {
    let Ok(role) = std::env::var(ROLE_ENV) else {
        return;
    };
    let dir = PathBuf::from(std::env::var(DIR_ENV).unwrap());
    signals::install();
    panic_guard::install().unwrap();
    panic_guard::set_limit(Duration::from_secs(10));
    panic_guard::only_the_guard_may_stop();

    match role.as_str() {
        "wait-owned" => {
            let card = mock_card(&dir);
            let h = threads::spawn(|| -> u32 {
                trial_panic(5); // SIGABRT
                0
            });
            let err = threads::wait(h).expect_err("parked owned worker must fail wait");
            assert!(err.is::<threads::Parked>(), "expected Parked payload");
            drain_and_close(&dir, card, "wait-owned");
            std::process::exit(0);
        }
        "wait-or-unwind" => {
            let card = mock_card(&dir);
            let h = threads::spawn(|| -> u32 {
                trial_panic(0); // SIGILL (ud2)
                0
            });
            let err = threads::wait_or_unwind(h).expect_err("parked worker must return Err(Parked)");
            assert_eq!(err, threads::Parked);
            drain_and_close(&dir, card, "wait-or-unwind");
            std::process::exit(0);
        }
        "scope-unjoined" => {
            let card = mock_card(&dir);
            let mut local = 41u32;
            let res = threads::scope(|s| {
                let slot = &mut local;
                s.spawn(move || {
                    *slot += 1;
                    trial_panic(2); // SIGTRAP (int3)
                });
            });
            assert_eq!(res, Err(threads::Parked));
            assert_eq!(local, 42);
            drain_and_close(&dir, card, "scope-unjoined");
            std::process::exit(0);
        }
        "scope-result" => {
            let card = mock_card(&dir);
            let res: Result<(), String> = threads::scope_result(|s| {
                s.spawn(|| {
                    trial_panic(0);
                });
                Ok(())
            });
            assert!(res.unwrap_err().contains("panicked"));
            drain_and_close(&dir, card, "scope-result");
            std::process::exit(0);
        }
        "send-to-full" => {
            let card = mock_card(&dir);
            let (tx, rx) = threads::sync_channel::<u32>(1);
            tx.try_send(1).unwrap();
            let started = Arc::new(AtomicBool::new(false));
            let s2 = Arc::clone(&started);
            let worker = threads::spawn(move || -> u32 {
                let _keep = rx;
                s2.store(true, Ordering::Release);
                std::thread::sleep(Duration::from_millis(20));
                trial_panic(0);
                0
            });
            while !started.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            assert!(threads::send_to(&worker, &tx, 2).is_err());
            let err = threads::wait(worker).expect_err("parked queue worker");
            assert!(err.is::<threads::Parked>());
            drain_and_close(&dir, card, "send-to-full");
            std::process::exit(0);
        }
        "recv" => {
            let card = mock_card(&dir);
            let (tx, rx) = std::sync::mpsc::channel::<u32>();
            let _h = threads::spawn(move || {
                let _keep = tx;
                std::thread::sleep(Duration::from_millis(20));
                trial_panic(5);
            });
            assert!(threads::recv(&rx).is_err());
            drain_and_close(&dir, card, "recv");
            std::process::exit(0);
        }
        "wait-for-signal" => {
            let card = mock_card(&dir);
            let pair = Arc::new((Mutex::new(false), Condvar::new()));
            let p2 = Arc::clone(&pair);
            let _h = threads::spawn(move || {
                let _keep = p2;
                std::thread::sleep(Duration::from_millis(20));
                trial_panic(0);
            });
            let mut guard = pair.0.lock().unwrap();
            while !*guard {
                match threads::wait_for_signal(&pair.1, guard) {
                    Some(g) => guard = g,
                    None => break,
                }
            }
            drain_and_close(&dir, card, "wait-for-signal");
            std::process::exit(0);
        }
        "many-80" => {
            let card = mock_card(&dir);
            let res = threads::scope(|s| {
                for _ in 0..80 {
                    s.spawn(|| {
                        trial_panic(0);
                    });
                }
            });
            assert_eq!(res, Err(threads::Parked));
            drain_and_close(&dir, card, "many-80");
            std::process::exit(0);
        }
        "park-tracker-direct" => {
            let card = mock_card(&dir);
            let tracker = panic_guard::ParkTracker::new();
            for _ in 0..4 {
                // SAFETY: `tracker.wait_all()` runs below before leaving scope.
                unsafe {
                    tracker
                        .spawn(|| {
                            trial_panic(0);
                        })
                        .unwrap();
                }
            }
            assert!(tracker.wait_all());
            drain_and_close(&dir, card, "park-tracker-direct");
            std::process::exit(0);
        }
        other => panic!("unknown role: {other}"),
    }
}

#[test]
fn card_owner_waits_end_and_drain_mock_card_when_helper_parks_in_plain_cargo() {
    for role in [
        "wait-owned",
        "wait-or-unwind",
        "scope-unjoined",
        "scope-result",
        "send-to-full",
        "recv",
        "wait-for-signal",
        "many-80",
        "park-tracker-direct",
    ] {
        let (code, trace, stderr, elapsed) = run_role(role);
        assert_eq!(
            code,
            Some(panic_guard::EXIT_CODE),
            "{role}: expected exit {}, got {code:?} in {elapsed:?}\ntrace={trace:?}\nstderr={stderr}",
            panic_guard::EXIT_CODE
        );
        assert_eq!(
            trace.trim(),
            format!("DRAINED:{role}"),
            "{role}: mock card drain trace missing\nstderr={stderr}"
        );
        assert!(
            elapsed < Duration::from_secs(10),
            "{role}: waited too long ({elapsed:?})\nstderr={stderr}"
        );
    }
}

#[test]
fn ordinary_park_tracker_and_threads_waits_wake_via_futex_without_polling() {
    let tracker = panic_guard::ParkTracker::new();
    let gate = Arc::new(AtomicBool::new(false));
    let g2 = Arc::clone(&gate);
    // SAFETY: `wait_all` runs before returning.
    unsafe {
        tracker
            .spawn(move || {
                while !g2.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
            })
            .unwrap();
    }
    let waiter = {
        let t = Arc::clone(&tracker);
        std::thread::spawn(move || {
            let parked = t.wait_all();
            assert!(!parked);
        })
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    while tracker.waiters_for_test() == 0 {
        assert!(Instant::now() < deadline, "waiter never entered futex wait");
        std::thread::yield_now();
    }
    gate.store(true, Ordering::Release);
    waiter.join().unwrap();
    assert!(
        tracker.futex_wakes_for_test() >= 1,
        "expected direct futex wake, got {}",
        tracker.futex_wakes_for_test()
    );

    // Bounded sync_channel send_to wakes promptly as the receiver drains items.
    let (tx, rx) = threads::sync_channel::<usize>(2);
    let worker = threads::spawn(move || -> usize { rx.iter().sum() });
    let t0 = Instant::now();
    for i in 1..=200 {
        threads::send_to(&worker, &tx, i).unwrap();
    }
    drop(tx);
    assert_eq!(threads::wait(worker).unwrap(), 20_100);
    assert!(
        t0.elapsed() < Duration::from_secs(5),
        "send_to ordinary throughput stalled: {:?}",
        t0.elapsed()
    );
}

#[cfg(not(feature = "openrattle-native"))]
#[test]
fn ordinary_rust_unwinds_preserve_payloads_and_scoped_propagation() {
    assert_eq!(panic_guard::hit(), None);
    let err = threads::wait(threads::spawn(|| -> u32 { std::panic::panic_any(1234u32) }))
        .expect_err("expected unwind");
    assert_eq!(err.downcast_ref::<u32>(), Some(&1234));

    let unwound = std::panic::catch_unwind(|| {
        let h = threads::spawn(|| -> u32 { std::panic::panic_any("boom-unwind") });
        let _ = threads::wait_or_unwind(h);
    });
    assert_eq!(
        unwound.unwrap_err().downcast_ref::<&str>(),
        Some(&"boom-unwind")
    );

    let scoped = std::panic::catch_unwind(|| {
        let _ = threads::scope(|s| {
            s.spawn(|| std::panic::panic_any("unjoined-scoped"));
        });
    });
    assert_eq!(
        scoped.unwrap_err().downcast_ref::<&str>(),
        Some(&"unjoined-scoped")
    );
    assert_eq!(panic_guard::hit(), None);
}
