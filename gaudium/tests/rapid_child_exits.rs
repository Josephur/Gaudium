//! Run the Rapid executables with inherited dispositions and no device grant.
#![cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    any(feature = "rapid-family", feature = "rapid-stage")
))]

#[path = "support/bin_path.rs"]
mod bin_path;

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
        let out = launch(bin_path::rapid_family(), ignored)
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

#[cfg(feature = "rapid-family")]
#[test]
fn rapid_family_coordinator_forwards_parent_term_in_run_and_live() {
    use std::{
        process::Stdio,
        thread,
        time::{Duration, Instant},
    };
    unsafe extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    const SIGTERM: i32 = 15;

    for mode in ["run", "live"] {
        let fixture = Fixture::new(&format!("family-term-{mode}"));
        let bundle = fixture.0.join("bundle");
        let files = fixture.0.join("files");
        let model = fixture.0.join("model");
        fs::create_dir_all(&bundle).unwrap();
        fs::create_dir_all(&files).unwrap();
        fs::create_dir_all(&model).unwrap();
        fs::write(files.join("family"), "gemma4\n").unwrap();
        fs::write(
            model.join("tokenizer.json"),
            gaudium::tokenizer::test_tokenizer_json(&[]),
        )
        .unwrap();
        fs::write(fixture.0.join("prompt"), "hello world test prompt").unwrap();
        let rounds = if mode == "live" { 0 } else { 1 };
        fs::write(
            bundle.join("session"),
            format!("rapid2 {rounds} 2 60 0 4096 bf16 1\n"),
        )
        .unwrap();
        // Queue hook records the real --rapid-direct-worker PID, waits for bundle/STOP,
        // simulates a brief drain, and writes drained before returning cleanly.
        let worker_pid_file = fixture.0.join("worker.pid");
        let drained_file = fixture.0.join("drained");
        let queue_hook = fixture.0.join("queue.sh");
        fs::write(
            &queue_hook,
            format!(
                "#!/usr/bin/env bash\nset -eu\nprintf '%s\\n' \"$PPID\" > \"{0}.tmp\"\nmv -f \"{0}.tmp\" \"{0}\"\nfor _ in $(seq 1 200); do\n  if [[ -f \"{1}\" ]]; then\n    sleep 0.05\n    printf 'drained\\n' > \"{2}.tmp\"\n    mv -f \"{2}.tmp\" \"{2}\"\n    exit 0\n  fi\n  sleep 0.02\ndone\nexit 1\n",
                worker_pid_file.display(),
                bundle.join("STOP").display(),
                drained_file.display(),
            ),
        )
        .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&queue_hook, fs::Permissions::from_mode(0o755)).unwrap();
        }

        let mut cmd = Command::new(bin_path::rapid_family());
        cmd.current_dir(&fixture.0)
            .env("GAUDI_CARD_OWNER", "test-owner")
            .env("GAUDI_CARD_PCI", "test-pci")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if mode == "live" {
            cmd.args([
                "live",
                "bundle",
                model.to_str().unwrap(),
                "kernels",
                "prompt",
                "test-pci",
                fixture.0.join("live.sock").to_str().unwrap(),
                fixture.0.join("ledger.jsonl").to_str().unwrap(),
                queue_hook.to_str().unwrap(),
                "h6",
            ]);
        } else {
            cmd.args([
                "run",
                "bundle",
                model.to_str().unwrap(),
                "kernels",
                "prompt",
                "test-pci",
                "9999999999",
                queue_hook.to_str().unwrap(),
                "h6",
            ]);
        }

        let parent = cmd.spawn().unwrap();
        let wait_ready = Instant::now() + Duration::from_secs(10);
        let worker_pid = loop {
            if let Ok(raw) = fs::read_to_string(&worker_pid_file) {
                if raw.ends_with('\n') {
                    if let Ok(pid) = raw.trim().parse::<i32>() {
                        if pid > 0 {
                            break Ok(pid);
                        }
                    }
                }
            }
            if Instant::now() >= wait_ready {
                break Err(format!(
                    "{mode}: timed out waiting for complete worker PID in {}",
                    worker_pid_file.display()
                ));
            }
            thread::sleep(Duration::from_millis(10));
        };
        let worker_pid = match worker_pid {
            Ok(pid) => pid,
            Err(why) => {
                unsafe {
                    kill(parent.id() as i32, SIGTERM);
                }
                let out = parent.wait_with_output().unwrap();
                panic!(
                    "{why}\nstdout={}\nstderr={}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
            }
        };
        assert_ne!(worker_pid as u32, parent.id());

        // Send SIGTERM to the parent coordinator PID ONLY (not the process group or worker).
        let t0 = Instant::now();
        // SAFETY: sending SIGTERM to our live child process id.
        assert_eq!(unsafe { kill(parent.id() as i32, SIGTERM) }, 0);
        let out = parent.wait_with_output().unwrap();
        let elapsed = t0.elapsed();
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "{mode}: expected clean exit on parent-only TERM, got {:?}\nstdout={stdout}\nstderr={stderr}",
            out.status
        );
        assert!(
            elapsed < Duration::from_secs(5),
            "{mode}: coordinator exit took too long: {elapsed:?}"
        );
        assert!(bundle.join("STOP").is_file(), "{mode}: STOP file missing");
        assert!(drained_file.is_file(), "{mode}: worker did not drain before exit");
        assert!(
            stdout.contains("RAPID\tclosing\tstop"),
            "{mode}: missing closing stop event: {stdout}"
        );
        assert!(
            stdout.contains("RAPID\tclosed"),
            "{mode}: missing closed event: {stdout}"
        );
        assert!(
            !std::path::Path::new(&format!("/proc/{worker_pid}")).exists(),
            "{mode}: worker {worker_pid} was not reaped before parent exit"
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
        let mut child = launch(bin_path::rapid_stage(), ignored)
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
