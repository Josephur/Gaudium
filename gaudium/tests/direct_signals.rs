//! Exercise the SDK callback on a failed loader attempt in its own process.
//! No vendor installation, card or accelerator descriptors are required.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use gaudium::signals;
use std::{fs, process::Command, sync::atomic::Ordering};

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
