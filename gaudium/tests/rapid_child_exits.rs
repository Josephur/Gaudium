//! Run the Rapid executables with inherited dispositions and no device grant.
#![cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    any(feature = "rapid-family", feature = "rapid-stage")
))]

use std::{fs, io, os::unix::process::CommandExt, path::PathBuf, process::Command};

const SIGCHLD: i32 = 17;

fn launch(binary: impl AsRef<std::ffi::OsStr>, ignored: bool) -> Command {
    let mut command = Command::new(binary);
    command
        .env_remove("GAUDI_CARD_OWNER")
        .env_remove("GAUDI_CARD_PCI");
    // SAFETY: Only the subprocess changes its disposition, using signal(2)
    // between fork and exec. The test harness can still reap the subprocess.
    unsafe {
        command.pre_exec(move || {
            unsafe extern "C" {
                fn signal(sig: i32, handler: usize) -> usize;
            }
            if signal(SIGCHLD, usize::from(ignored)) == usize::MAX {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
    command
}

struct Fixture(PathBuf);

impl Fixture {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("rapid-{name}-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn a_clean_worker_exit_remains_waitable() {
    const CASE: &str = "GAUDIUM_TEST_RAPID_SIGCHLD";
    if let Some(case) = std::env::var_os(CASE) {
        let exit = || gaudium_base::process::Command::new("/bin/true").status();
        if case == "ignored" {
            assert_eq!(exit().unwrap_err().raw_os_error(), Some(10)); // ECHILD
        } else {
            assert_eq!(exit().unwrap().code(), Some(0));
        }
        gaudium::signals::claim_child_exits().unwrap();
        assert_eq!(exit().unwrap().code(), Some(0));
        return;
    }

    for (case, ignored) in [("default", false), ("ignored", true)] {
        let out = launch(std::env::current_exe().unwrap(), ignored)
            .args(["--exact", "a_clean_worker_exit_remains_waitable"])
            .env(CASE, case)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{case}: {}",
            String::from_utf8_lossy(&out.stdout)
        );
    }
}

#[cfg(feature = "rapid-family")]
#[test]
fn rapid_family_reports_the_real_worker_exit_status() {
    let fixture = Fixture::new("family");
    fs::create_dir(fixture.0.join("files")).unwrap();
    fs::write(fixture.0.join("files/family"), "invalid-test-family\n").unwrap();
    for ignored in [false, true] {
        // The real coordinator launches its worker, which refuses the fixture's
        // family before it can read a checkpoint or try to open a card.
        let out = launch(env!("CARGO_BIN_EXE_rapid-family"), ignored)
            .current_dir(&fixture.0)
            .args(["run", ".", ".", ".", "prompt", "pci", "0", "queue", "h6"])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "ignored={ignored}: {stderr}");
        assert!(
            stderr.contains("unsupported Direct family"),
            "ignored={ignored}: {stderr}"
        );
        assert!(
            stderr.contains("Direct worker exited exit status: 2"),
            "ignored={ignored}: {stderr}"
        );
        assert!(
            out.stdout.is_empty(),
            "a refused run must not report a clean close"
        );
    }
}

#[cfg(feature = "rapid-stage")]
#[test]
fn rapid_stage_claims_child_exits_before_reading_the_checkpoint() {
    use std::{
        os::unix::fs::OpenOptionsExt,
        process::Stdio,
        thread,
        time::{Duration, Instant},
    };

    let fixture = Fixture::new("stage");
    let params = fixture.0.join("params.json");
    assert!(Command::new("mkfifo")
        .arg(&params)
        .status()
        .unwrap()
        .success());
    for ignored in [false, true] {
        let mut child = launch(env!("CARGO_BIN_EXE_rapid-stage"), ignored)
            .current_dir(&fixture.0)
            .args(["check", ".", ".", ".", "prompt"])
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        // Opening the FIFO for writing succeeds once the runner reaches the
        // checkpoint read. Keep it open while observing the real process.
        const O_NONBLOCK: i32 = 0x800;
        const ENXIO: i32 = 6;
        let deadline = Instant::now() + Duration::from_secs(10);
        let writer = loop {
            match fs::OpenOptions::new()
                .write(true)
                .custom_flags(O_NONBLOCK)
                .open(&params)
            {
                Ok(file) => break file,
                Err(error) if error.raw_os_error() == Some(ENXIO) && Instant::now() < deadline => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(error) => {
                    let _ = child.kill();
                    let out = child.wait_with_output().unwrap();
                    panic!("runner did not read params.json: {error}: {out:?}");
                }
            }
        };
        let status = fs::read_to_string(format!("/proc/{}/status", child.id()));
        drop(writer);
        let out = child.wait_with_output().unwrap();
        let status = status.unwrap();
        let mask = status
            .lines()
            .find_map(|line| line.strip_prefix("SigIgn:"))
            .unwrap();
        let mask = u64::from_str_radix(mask.trim(), 16).unwrap();
        assert_eq!(
            mask & (1 << (SIGCHLD - 1)),
            0,
            "ignored={ignored}: {status}"
        );
        assert_eq!(out.status.code(), Some(1), "ignored={ignored}: {out:?}");
        assert!(String::from_utf8_lossy(&out.stderr).contains("no safetensors index found"));
    }
}
