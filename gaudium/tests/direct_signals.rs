//! Exercise the SDK callback on a failed loader attempt in its own process.
//! No vendor installation, card or accelerator descriptors are required.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use gaudium::signals;
use std::{fs, process::Command, sync::atomic::Ordering};

#[test]
fn batch_teachers_set_up_shutdown_before_parsing_dfusion() {
    const CHILD: &str = "TEST_DFUSION_BATCH_SIGNAL_CHILD";
    let Ok(family) = std::env::var(CHILD) else {
        for family in ["q3", "q4", "mg"] {
            let child = Command::new(std::env::current_exe().unwrap())
                .env(CHILD, family)
                .args([
                    "--exact",
                    "batch_teachers_set_up_shutdown_before_parsing_dfusion",
                ])
                .output()
                .unwrap();
            assert!(child.status.success(), "{family}: {child:?}");
            assert!(String::from_utf8_lossy(&child.stdout).contains("1 passed"));
        }
        return;
    };
    let args = ["--dfusion-file".to_owned()];
    let error = match family.as_str() {
        "q3" => gaudium::engine::qwen3::direct::batch::run_cli(&args),
        "q4" => gaudium::engine::qwen4::direct::multi::batch::run_cli(&args),
        "mg" => signals::run_direct_command(|| {
            gaudium::engine::muse_glimmer::direct::batch::run_cli(&args).map_err(|e| e.to_string())
        }),
        _ => unreachable!(),
    }
    .unwrap_err();
    assert!(
        error.contains("missing value for --dfusion-file"),
        "{error}"
    );
    assert!(!signals::term_requested());
    unsafe extern "C" {
        fn raise(sig: i32) -> i32;
    }
    // SAFETY: synchronous SIGTERM to this isolated Linux test process,
    // after the CLI's handler was installed and before any device open.
    assert_eq!(unsafe { raise(15) }, 0);
    assert!(signals::term_requested());
}

#[test]
fn a_failed_load_preserves_the_pending_stop_and_pipe_policy() {
    const CHILD: &str = "TEST_DIRECT_SIGNAL_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let dir = std::env::temp_dir().join(format!("q4-signal-test-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let file = dir.join("libhl-thunk.so");
        fs::write(&file, b"invalid test library").unwrap();
        let output = Command::new(std::env::current_exe().unwrap())
            .env(CHILD, "1")
            .env("LD_LIBRARY_PATH", &dir)
            .arg("--exact")
            .arg("a_failed_load_preserves_the_pending_stop_and_pipe_policy")
            .output();
        fs::remove_file(file).unwrap();
        fs::remove_dir(dir).unwrap();
        let child = output.unwrap();
        assert!(child.status.success(), "{child:?}");
        assert!(String::from_utf8_lossy(&child.stdout).contains("1 passed"));
        return;
    }

    signals::register_direct().unwrap();
    signals::install();
    signals::term_flag().store(true, Ordering::Relaxed);
    for _ in 0..2 {
        signals::register_direct().unwrap();
        // Simulate a loader replacing the application's SIGPIPE disposition.
        const SIGPIPE: i32 = 13;
        const SIG_IGN: usize = 1;
        extern "C" {
            fn signal(sig: i32, handler: usize) -> usize;
        }
        extern "C" fn replaced(_: i32) {}
        // SAFETY: The test owns this child. Both dispositions are valid
        // and the replacement returns immediately without touching memory.
        unsafe { signal(SIGPIPE, replaced as extern "C" fn(i32) as usize) };
        assert!(g2cf_exec::scal::Api::load().is_err());
        g2cf_exec::runtime::signal_restore_status().unwrap();
        // SAFETY: A second ignore returns the disposition left by the SDK hook.
        assert_eq!(unsafe { signal(SIGPIPE, SIG_IGN) }, SIG_IGN);
        assert!(signals::term_requested());
    }

    let mut drained = false;
    let stopped = signals::run_direct_command(|| {
        assert!(!signals::term_requested());
        signals::term_flag().store(true, Ordering::Relaxed);
        assert!(g2cf_exec::scal::Api::load().is_err());
        assert!(signals::term_requested());
        drained = true;
        Ok(())
    });
    assert!(drained);
    assert!(stopped.unwrap_err().contains("stop requested"));
    let error = signals::run_direct_command(|| {
        signals::term_flag().store(true, Ordering::Relaxed);
        Err("failed probe".into())
    });
    assert_eq!(error.unwrap_err(), "failed probe");
}

// Use a private test process. No valid model or device ever reaches preflight.
#[test]
fn q4_batch_installs_standalone_stop_handling_before_parsing() {
    const CHILD: &str = "TEST_BATCH_SIGNAL_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = Command::new(std::env::current_exe().unwrap())
            .env(CHILD, "1")
            .arg("--exact")
            .arg("q4_batch_installs_standalone_stop_handling_before_parsing")
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
        return;
    }

    let err = gaudium::engine::qwen4::direct::multi::batch::run_cli(
        &["--invalid-batch-test-option".into()],
    ).unwrap_err();
    assert!(err.contains("unknown --q4-direct-batch option"));
    assert!(!signals::term_requested());
    let sent = Command::new("kill")
        .args(["-TERM", &std::process::id().to_string()])
        .status()
        .unwrap();
    assert!(sent.success());
    // `kill` returning does not mean the signal was handled yet: it is delivered to this process
    // asynchronously, to any of its threads. Wait for the handler (a process without one would
    // be ended by the signal instead).
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !signals::term_requested() {
        assert!(std::time::Instant::now() < deadline, "SIGTERM was not handled within 10 s");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// Without the panic guard: a thread that the runtime's logger gets hold of never comes back from its handler.
#[cfg(not(any(feature = "rattle", feature = "openrattle-native")))]
mod fault_signals {
    use super::*;
    use std::ffi::c_void;
    use std::os::unix::process::ExitStatusExt;
    use std::time::{Duration, Instant};

    extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
        fn raise(sig: i32) -> i32;
        fn dlopen(file: *const std::ffi::c_char, flags: i32) -> *mut c_void;
    }

    extern "C" fn never_returns(_: i32) {
        loop {
            std::thread::sleep(Duration::from_secs(60));
        }
    }

    const CHILD: &str = "TEST_FAULT_SIGNAL_CHILD";
    /// A file: the runtime's own logger, loaded instead of the stand-in above.
    const LOGGER: &str = "GAUDIUM_TEST_LOGGER_LIBRARY";

    #[test]
    fn fault_signal_peer() {
        let Ok(what) = std::env::var(CHILD) else { return };
        let (what, number) = what.split_once(' ').map(|(w, n)| (w.to_owned(), n.parse::<i32>().unwrap())).unwrap();
        signals::register_direct().unwrap();
        if what != "not-installed" {
            signals::install();
        }
        match std::env::var(LOGGER) {
            Ok(file) => {
                let file = std::ffi::CString::new(file).unwrap();
                // SAFETY: a library whose constructor may run in this process of the test's own.
                assert!(!unsafe { dlopen(file.as_ptr(), 0x102) }.is_null());
            }
            // SAFETY: a handler that touches nothing.
            Err(_) => [4, 6].into_iter().for_each(|n| {
                unsafe { signal(n, never_returns as extern "C" fn(i32) as usize) };
            }),
        }
        // (the SDK's hook, whether the library is there or not)
        drop(g2cf_exec::scal::Api::load());
        // on a thread of Rust, which has a small signal stack
        let hit = std::thread::spawn(move || match (&*what, number) {
            // SAFETY: an instruction that faults ends this process.
            ("own", 4) => unsafe { std::arch::asm!("ud2") },
            ("own", _) => std::process::abort(),
            // SAFETY: the signal ends this process.
            ("raise" | "not-installed", _) => unsafe {
                raise(number);
            },
            _ => {
                let sent = Command::new("kill").args([format!("-{number}"), std::process::id().to_string()]).status().unwrap();
                assert!(sent.success());
                let start = Instant::now();
                while !signals::term_requested() {
                    assert!(start.elapsed() < Duration::from_secs(10), "the signal asked for no stop");
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
        });
        // as a teardown does
        hit.join().unwrap();
        assert!(signals::fault_signal_asked());
        std::process::exit(gaudium::server::fault_exit::behind_a_fault_signal().unwrap());
    }

    #[test]
    fn one_from_outside_stops_in_order_and_one_of_its_own_ends_the_process() {
        for number in [4, 6] {
            for what in ["outside", "own", "raise", "not-installed"] {
                let mut child = Command::new(std::env::current_exe().unwrap())
                    .env(CHILD, format!("{what} {number}"))
                    .args(["--exact", "fault_signals::fault_signal_peer"])
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .spawn()
                    .unwrap();
                let start = Instant::now();
                let ended = loop {
                    if let Some(status) = child.try_wait().unwrap() {
                        break status;
                    }
                    if start.elapsed() > Duration::from_secs(20) {
                        child.kill().unwrap();
                        child.wait().unwrap();
                        panic!("{what} {number}: the process stays");
                    }
                    std::thread::sleep(Duration::from_millis(5));
                };
                let wanted = if what == "outside" { (Some(signals::FAULT_EXIT), None) } else { (None, Some(number)) };
                assert_eq!((ended.code(), ended.signal()), wanted, "{what} {number}: {ended}");
            }
        }
    }

    #[test]
    fn an_ordinary_stop_is_no_fault() {
        assert!(!signals::fault_signal_asked());
        assert_eq!(gaudium::server::fault_exit::behind_a_fault_signal(), None);
    }
}
