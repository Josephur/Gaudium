//! The program this process starts for work it hands to a process of its own: the workers of the Direct
//! engines, the measuring of activation scales, the video decoder.
//!
//! `gaudium` is that program for itself. Its `main` runs every child entry, and says so with
//! [`serves_children`] before it does anything else. A program that only links this library is not: started
//! again with a worker's arguments it would run its own `main`, load the model once more and start itself
//! again. So it names the `gaudium` program of its build, with [`set`] or the variable [`ENV`]. A load that
//! needs a child and has none is refused before anything starts, and a named program is asked for the
//! contract ([`CONTRACT_FLAG`]) before its first use.
use std::path::{Path, PathBuf};
use crate::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The variable that names the `gaudium` program for a process that links the library ([`set`] wins).
pub const ENV: &str = "GAUDIUM_CHILD_PROGRAM";
/// What a named program is started with once, before its first use. It prints [`CONTRACT`] and ends.
pub const CONTRACT_FLAG: &str = "--child-contract";
/// The answer of a program that runs the child entries of this build.
pub const CONTRACT: &str = concat!("gaudium-child-contract 1 ", env!("CARGO_PKG_VERSION"));
/// Set for the process that is asked for the contract. A program that goes on to load a model with it set
/// is not one that answers, and is refused there instead of asking itself again.
const PROBE: &str = "GAUDIUM_CHILD_CONTRACT_PROBE";
/// How long a named program has for its answer.
const ANSWER_WITHIN: Duration = Duration::from_secs(10);
/// Linux `execve` error while a concurrent `fork` still holds an inherited `O_CLOEXEC` write descriptor
/// to a freshly written executable before its own `exec` completes.
const ETXTBSY: i32 = 26;

#[derive(Clone, Debug, PartialEq, Eq)]
enum Choice {
    /// This program runs the child entries itself.
    Own,
    /// A `gaudium` program that has answered the contract of this build.
    Named(PathBuf),
}

static CHOICE: Mutex<Option<Choice>> = Mutex::new(None);

fn choice() -> std::sync::MutexGuard<'static, Option<Choice>> {
    CHOICE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Says that this program's `main` runs every child entry of the engine: the worker flags, the
/// calibration and the decoder. Only Gaudium's own command line, and a test program whose children are
/// its own tests, call this. Everything else names a program with [`set`].
pub fn serves_children() {
    *choice() = Some(Choice::Own);
}

/// Prints the contract and says `true` where `args` ask for it. First in the `main` of a program that
/// [`serves_children`].
pub fn answered(args: &[String]) -> bool {
    let asked = matches!(args, [_, flag] if flag == CONTRACT_FLAG);
    if asked {
        println!("{CONTRACT}");
    }
    asked
}

/// Names the `gaudium` program this process starts for its children: an absolute path to the program of
/// the same build. The program is checked for the contract before it is stored, so a failed attempt
/// leaves recovery in the same process open. Once verified and stored, a second name, or a name for a
/// program that serves its own children, is refused.
// TODO(proof #1217): CHOICE stores Named(p) only after p answers CONTRACT; once stored, one
// process starts every child from that one program.
pub fn set(path: impl Into<PathBuf>) -> Result<(), String> {
    let path = usable(path.into())?;
    match &*choice() {
        None => {}
        Some(Choice::Named(named)) if *named == path => return Ok(()),
        Some(Choice::Named(named)) => {
            return Err(format!(
                "this process starts its workers from {}; it cannot also start them from {}",
                named.display(),
                path.display()
            ));
        }
        Some(Choice::Own) => {
            return Err(format!(
                "this program runs its own workers; it cannot also start them from {}",
                path.display()
            ));
        }
    }
    // Probe outside the lock and only store after the contract succeeds so a bad path never
    // poisons the process against later recovery.
    ask(&path)?;
    let mut chosen = choice();
    match &*chosen {
        None => {
            *chosen = Some(Choice::Named(path));
            Ok(())
        }
        Some(Choice::Named(named)) if *named == path => Ok(()),
        Some(Choice::Named(named)) => Err(format!(
            "this process starts its workers from {}; it cannot also start them from {}",
            named.display(),
            path.display()
        )),
        Some(Choice::Own) => Err(format!(
            "this program runs its own workers; it cannot also start them from {}",
            path.display()
        )),
    }
}

fn usable(path: PathBuf) -> Result<PathBuf, String> {
    if !path.is_absolute() || !path.is_file() {
        return Err(format!(
            "the program for Gaudium's workers must be an absolute path to the gaudium program: {}",
            path.display()
        ));
    }
    Ok(path)
}

/// Why a process without a program for its children starts none.
fn unnamed() -> String {
    format!(
        "this program links Gaudium and is not its command line, so it cannot start itself as a worker: name the gaudium program of the same build with {ENV}=<path> or gaudium::child_program::set(<path>)"
    )
}

/// The program of this process's children, asked for the contract if it comes from [`ENV`] and has
/// not been verified yet.
// TODO(proof #1217): a program that neither serves its children nor named a checked one starts no child.
fn resolved() -> Result<Option<PathBuf>, String> {
    match &*choice() {
        Some(Choice::Own) => return Ok(None),
        Some(Choice::Named(path)) => return Ok(Some(path.clone())),
        None => {}
    }
    let Some(raw) = std::env::var_os(ENV).filter(|p| !p.is_empty()) else {
        return Err(unnamed());
    };
    let path = usable(raw.into())?;
    ask(&path)?;
    let mut chosen = choice();
    match &*chosen {
        None => {
            *chosen = Some(Choice::Named(path.clone()));
            Ok(Some(path))
        }
        Some(Choice::Own) => Ok(None),
        Some(Choice::Named(named)) => Ok(Some(named.clone())),
    }
}

/// Refuses a named program that does not answer the contract of this build.
fn ask(path: &Path) -> Result<(), String> {
    ask_within(path, ANSWER_WITHIN)
}

fn ask_within(path: &Path, within: Duration) -> Result<(), String> {
    if std::env::var_os(PROBE).is_some() {
        return Err(format!(
            "this program was started to answer `{CONTRACT_FLAG}` and loads a model instead: it is not the gaudium program"
        ));
    }
    let no = |why: String| {
        format!(
            "{} is not the gaudium program of this build ({why}); name that one with {ENV} or gaudium::child_program::set",
            path.display()
        )
    };
    let until = Instant::now() + within;
    let mut child = loop {
        match Command::new(path)
            .arg(CONTRACT_FLAG)
            .env(PROBE, "1")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(child) => break child,
            Err(e) if e.raw_os_error() == Some(ETXTBSY) && Instant::now() < until => {
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(e) => return Err(no(format!("it does not start: {e}"))),
        }
    };
    let ended = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) if Instant::now() < until => std::thread::sleep(Duration::from_millis(5)),
            Ok(None) => break None,
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(no(format!("waiting for `{CONTRACT_FLAG}` failed: {e}")));
            }
        }
    };
    let Some(status) = ended else {
        let _ = child.kill();
        let _ = child.wait();
        let window = if within.as_secs() > 0 {
            format!("{} s", within.as_secs())
        } else {
            format!("{} ms", within.as_millis())
        };
        return Err(no(format!("no answer to `{CONTRACT_FLAG}` within {window}")));
    };
    let mut said = String::new();
    if let Some(mut out) = child.stdout.take() {
        use std::io::Read;
        // (an answer is one short line: more than that is not one)
        let _ = (&mut out).take(4096).read_to_string(&mut said);
    }
    if !status.success() {
        return Err(no(format!("`{CONTRACT_FLAG}` ended with {status}")));
    }
    if said.trim_end() != CONTRACT {
        return Err(no(format!("its answer to `{CONTRACT_FLAG}` is not \"{CONTRACT}\"")));
    }
    Ok(())
}

/// Refuses, before anything is started, a process that has no program for its children.
pub fn check() -> Result<(), String> {
    resolved().map(drop)
}

/// The program of this process's children, to give its arguments.
pub fn command() -> Result<Command, String> {
    Ok(match resolved()? {
        // (executing this inode keeps both ends on the same protocol version)
        None => Command::new("/proc/self/exe"),
        Some(path) => Command::new(path),
    })
}

/// The file of that program, for a launcher that takes it as an argument.
pub fn path() -> Result<PathBuf, String> {
    match resolved()? {
        Some(path) => Ok(path),
        None => {
            let own = std::env::current_exe().map_err(|e| format!("this program's file: {e}"))?;
            if !own.is_file() {
                return Err(format!("{} was replaced since the start; start it again", own.display()));
            }
            Ok(own)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// Tests that inspect or replace the process-wide [`CHOICE`] run one at a time while other crate
    /// tests remain free to run concurrently on neighboring threads.
    static CHOICE_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn program(dir: &Path, name: &str, script: &str) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, format!("#!/bin/sh\n{script}\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    #[test]
    fn a_child_starts_only_from_a_program_that_answers_the_contract() {
        let _guard = CHOICE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if std::env::var_os(ENV).is_some() || std::env::var_os(PROBE).is_some() {
            return; // (this machine names a program for every process)
        }
        let dir = std::env::temp_dir().join(format!("gaudium-child-program-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        *choice() = None;
        // No program: every way to a child says how to name one, and starts nothing.
        for refused in [check().unwrap_err(), command().map(drop).unwrap_err(), path().map(drop).unwrap_err()] {
            assert!(refused.contains(ENV) && refused.contains("child_program::set"), "{refused}");
        }
        // A name must be an absolute file.
        let refused = set("gaudium").unwrap_err();
        assert!(refused.contains("absolute path"), "{refused}");
        let refused = set(dir.join("absent")).unwrap_err();
        assert!(refused.contains("absolute path"), "{refused}");
        assert_eq!(*choice(), None);

        // A file that cannot be started, or stays open for writing, fails with the launch error
        // rather than a contract-answer mismatch and leaves CHOICE unset.
        let unstartable = dir.join("unstartable");
        std::fs::write(&unstartable, "#!/nonexistent/gaudium-missing-interpreter\n").unwrap();
        std::fs::set_permissions(&unstartable, std::fs::Permissions::from_mode(0o755)).unwrap();
        let refused = set(&unstartable).unwrap_err();
        assert!(refused.contains("it does not start:"), "{refused}");
        assert_eq!(*choice(), None);

        let busy = program(&dir, "busy", &format!("echo '{CONTRACT}'"));
        let writer = std::fs::OpenOptions::new().write(true).open(&busy).unwrap();
        let refused = ask_within(&busy, Duration::from_millis(25)).unwrap_err();
        drop(writer);
        assert!(refused.contains("it does not start:"), "{refused}");
        assert_eq!(*choice(), None);

        // A program that answers something else or exits nonzero is refused with its specific
        // reason without poisoning the process, so retrying with a valid program succeeds.
        let count = dir.join("asked");
        let wrong = program(&dir, "wrong", &format!("echo x >> {}\necho gaudium-child-contract 0", count.display()));
        for _ in 0..2 {
            let refused = set(&wrong).unwrap_err();
            assert!(
                refused.contains(&format!("its answer to `{CONTRACT_FLAG}` is not \"{CONTRACT}\"")),
                "{refused}"
            );
            assert_eq!(*choice(), None);
        }
        assert_eq!(std::fs::read_to_string(&count).unwrap().lines().count(), 2);
        let failing = program(&dir, "failing", &format!("echo '{CONTRACT}'\nexit 3"));
        let refused = set(&failing).unwrap_err();
        assert!(
            refused.contains(&format!("`{CONTRACT_FLAG}` ended with exit status: 3")),
            "{refused}"
        );
        assert!(!refused.contains("it does not start:"), "{refused}");
        assert_eq!(*choice(), None);
        let refused = check().unwrap_err();
        assert!(refused.contains(ENV), "{refused}");

        // Recovering in the same process (without resetting state) with a program that answers
        // stores it after a single contract probe; once stored, replacing it is refused.
        let seen = dir.join("seen");
        let good = program(&dir, "good", &format!("echo \"$# $1 ${PROBE}\" >> {}\necho '{CONTRACT}'", seen.display()));
        set(&good).unwrap();
        set(&good).unwrap();
        let other = program(&dir, "other", "true");
        let refused = set(&other).unwrap_err();
        assert!(refused.contains("cannot also start them"), "{refused}");
        for _ in 0..3 {
            assert_eq!(path().unwrap(), good);
            assert_eq!(command().unwrap().get_program(), good.as_os_str());
        }
        assert_eq!(std::fs::read_to_string(&seen).unwrap(), format!("1 {CONTRACT_FLAG} 1\n"));

        // A program that runs its own children starts itself, and takes no other name.
        *choice() = None;
        serves_children();
        assert_eq!(command().unwrap().get_program(), "/proc/self/exe");
        assert_eq!(path().unwrap(), std::env::current_exe().unwrap());
        let refused = set(&good).unwrap_err();
        assert!(refused.contains("runs its own workers"), "{refused}");
        *choice() = None;
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn concurrent_launches_do_not_turn_contract_probes_into_start_failures() {
        let _guard = CHOICE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if std::env::var_os(ENV).is_some() || std::env::var_os(PROBE).is_some() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("gaudium-child-program-load-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        *choice() = None;

        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    while !stop.load(Ordering::Relaxed) {
                        let _ = Command::new("/bin/true")
                            .stdin(Stdio::null())
                            .stdout(Stdio::null())
                            .stderr(Stdio::null())
                            .status();
                    }
                });
            }
            for round in 0..24 {
                let wrong = program(&dir, &format!("wrong-{round}"), "echo gaudium-child-contract 0");
                let refused = set(&wrong).unwrap_err();
                assert!(
                    refused.contains(&format!("its answer to `{CONTRACT_FLAG}` is not \"{CONTRACT}\"")),
                    "round {round}: {refused}"
                );
                assert_eq!(*choice(), None);

                let failing = program(&dir, &format!("failing-{round}"), &format!("echo '{CONTRACT}'\nexit 3"));
                let refused = set(&failing).unwrap_err();
                assert!(
                    refused.contains(&format!("`{CONTRACT_FLAG}` ended with exit status: 3")),
                    "round {round}: {refused}"
                );
                assert_eq!(*choice(), None);

                let good = program(&dir, &format!("good-{round}"), &format!("echo '{CONTRACT}'"));
                set(&good).unwrap_or_else(|e| panic!("round {round}: {e}"));
                assert_eq!(path().unwrap(), good);
                *choice() = None;
            }
            stop.store(true, Ordering::Relaxed);
        });

        *choice() = None;
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_contract_is_answered_for_its_flag_alone() {
        let args = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(!answered(&args(&["gaudium"])));
        assert!(!answered(&args(&["gaudium", "--generate", CONTRACT_FLAG])));
        assert!(!answered(&args(&["gaudium", CONTRACT_FLAG, "more"])));
        assert!(answered(&args(&["gaudium", CONTRACT_FLAG])));
        assert!(CONTRACT.starts_with("gaudium-child-contract 1 "));
    }
}
