//! `--exit-on-card-fault <dir>`: a server whose card is closed for good ends its process, so that
//! a service manager starts a new one. The driver tears the old process down completely.
//!
//! Off by default: the card then stays closed until a person restarts the server. Any fault that
//! closes the card counts as the same reason, because the text of a reason is no sign of its kind.
//! After [`EXITS`] such exits within [`WINDOW_S`] the server stays, closed, with its message.
use super::*;

/// The process exit code (sysexits' "temporary failure, try again").
pub const EXIT_CODE: i32 = 75;
const EXITS: usize = 2;
const WINDOW_S: u64 = 30 * 60;
/// How long the replies under way may take behind a stop, or behind the reason to leave.
const REPLIES: Duration = Duration::from_secs(10);
/// After this the process ends, however far the ordinary shutdown came.
const LIMIT: Duration = Duration::from_secs(60);

/// The server has shut down behind a card fault.
static LEFT: AtomicBool = AtomicBool::new(false);

/// The exit code of a server that ended behind a card fault.
pub fn exit_code() -> Option<i32> {
    LEFT.load(Ordering::Acquire).then_some(EXIT_CODE)
}

/// Whether and since when this server leaves, and the requests it is still answering.
#[derive(Default)]
pub(super) struct FaultExit {
    since: std::sync::OnceLock<Instant>,
    answering: AtomicU64,
}

/// A request being answered, until dropped.
pub(super) struct Answering<'a>(&'a AtomicU64);

impl Drop for Answering<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl FaultExit {
    pub(super) fn answering(&self) -> Answering<'_> {
        self.answering.fetch_add(1, Ordering::AcqRel);
        Answering(&self.answering)
    }

    /// The card is closed for good (`why`): decides whether this process leaves.
    pub(super) fn card_closed(&self, cfg: &ServerConfig, why: &str) {
        let Some(dir) = cfg.exit_on_card_fault.as_deref() else { return };
        // (a stop that was asked for ends the process already)
        if crate::signals::term_requested() || self.since.get().is_some() {
            return;
        }
        match note_exit(dir, cfg.port, unix_now()) {
            Ok(n) => {
                eprintln!("[server] card fault: this server exits with code {EXIT_CODE} to be started again (exit {n} of at most {EXITS} within {} minutes): {why}", WINDOW_S / 60);
                let _ = self.since.set(Instant::now());
            }
            Err(stays) => eprintln!("[server] card fault: this server does not exit, {stays}; the card stays closed: {why}"),
        }
    }

    /// Whether the server stops accepting now: it leaves, and every request has its answer or had
    /// the time for it.
    pub(super) fn due(&self) -> bool {
        self.since.get().is_some_and(|t| t.elapsed() >= REPLIES || self.answering.load(Ordering::Acquire) == 0)
    }

    /// Waits until every reply under way is sent, or had the time for it behind `stopped`. One that is cut
    /// off then is shorter than its `Content-Length` says. How many are.
    // TODO(rusty-bends-overhaul): the process ends behind no reply that is still being sent, except one that
    // had REPLIES for it.
    pub(super) fn answered(&self, stopped: Instant) -> u64 {
        let since = self.since.get().copied().unwrap_or(stopped);
        loop {
            let left = self.answering.load(Ordering::Acquire);
            if left == 0 || since.elapsed() >= REPLIES {
                return left;
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    /// The accept loop has ended. A server that leaves asks its threads to stop as a signal would,
    /// and its shutdown gets a limit.
    pub(super) fn begin(&self) {
        if self.since.get().is_none() {
            return;
        }
        crate::signals::term_flag().store(true, Ordering::Release);
        LEFT.store(true, Ordering::Release);
        thread::spawn(|| {
            thread::sleep(LIMIT);
            eprintln!("[server] the shutdown behind the card fault took over {} s: the process ends now", LIMIT.as_secs());
            end_now();
        });
    }
}

/// Ends the process without exit handlers, which may be what hangs.
#[allow(unsafe_code)]
fn end_now() -> ! {
    extern "C" {
        fn _exit(code: i32) -> !;
    }
    // SAFETY: `_exit` takes a plain number and never returns.
    unsafe { _exit(EXIT_CODE) }
}

fn unix_now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// The state file of the server at `port`: one line per exit, in seconds since 1970.
fn file(dir: &Path, port: u16) -> PathBuf {
    dir.join(format!("gaudium-card-faults-{port}"))
}

/// The exits `text` lists that count at `now`. A text that is no such list counts as none.
fn recent(text: &str, now: u64) -> Vec<u64> {
    let all: Result<Vec<u64>, _> = text.lines().map(str::parse).collect();
    let all = all.ok().filter(|all| all.iter().all(|&t| t <= now)).unwrap_or_default();
    all.into_iter().filter(|t| now - t < WINDOW_S).collect()
}

/// Notes an exit at `now` and returns its number within the window, or why the server must stay.
// TODO(rusty-bends-overhaul): a server exits behind a card fault only after that exit is on disk,
// and at most EXITS times within any WINDOW_S while the file is kept.
fn note_exit(dir: &Path, port: u16, now: u64) -> Result<usize, String> {
    let path = file(dir, port);
    let mut exits = recent(&std::fs::read_to_string(&path).unwrap_or_default(), now);
    if exits.len() >= EXITS {
        return Err(format!("it has already done so {} times within {} minutes", exits.len(), WINDOW_S / 60));
    }
    exits.push(now);
    let text: String = exits.iter().map(|t| format!("{t}\n")).collect();
    write(&path, &text).map_err(|e| format!("its note in {} failed ({e})", path.display()))?;
    Ok(exits.len())
}

fn write(path: &Path, text: &str) -> std::io::Result<()> {
    let new = path.with_extension("new");
    let mut f = std::fs::File::create(&new)?;
    f.write_all(text.as_bytes())?;
    f.sync_all()?;
    std::fs::rename(&new, path)?;
    std::fs::File::open(path.parent().unwrap_or(Path::new("/")))?.sync_all()
}

/// Checks at the start that the notes can be written, before the card is touched.
pub(super) fn check(cfg: &ServerConfig) -> Result<(), String> {
    let Some(dir) = cfg.exit_on_card_fault.as_deref() else { return Ok(()) };
    let bad = |e: String| format!("--exit-on-card-fault {}: {e}", dir.display());
    if !dir.is_absolute() || !dir.is_dir() {
        return Err(bad("give an existing directory by its absolute path".into()));
    }
    let probe = file(dir, cfg.port).with_extension("new");
    std::fs::File::create(&probe).and_then(|_| std::fs::remove_file(&probe)).map_err(|e| bad(format!("cannot write there: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Dir(PathBuf);
    impl Dir {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("gaudium-fault-exit-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_third_fault_within_the_window_keeps_the_server() {
        let d = Dir::new("window");
        let at = |now| note_exit(&d.0, 80, now);
        assert_eq!((at(10_000), at(10_600)), (Ok(1), Ok(2)));
        assert!(at(10_601).unwrap_err().contains("already done so 2 times"));
        assert!(at(10_000 + WINDOW_S - 1).is_err());
        // (one that kept the server is no exit; the window moves on)
        assert_eq!(at(10_000 + WINDOW_S), Ok(2));
        assert!(at(10_601 + WINDOW_S - 2).is_err());
        assert_eq!(at(99_999), Ok(1));
        // another port is another server
        assert_eq!(note_exit(&d.0, 81, 99_999), Ok(1));
    }

    #[test]
    fn a_file_that_is_missing_or_broken_counts_as_none() {
        for text in ["", "x\n", "9000\nx\n", "9000\n9001\n-1\n", "9000\n10001\n"] {
            assert_eq!(recent(text, 10_000), [0u64; 0], "{text:?}");
        }
        assert_eq!(recent("1\n9000\n10000\n", 10_000), [9000, 10_000]);
        let d = Dir::new("broken");
        std::fs::write(file(&d.0, 80), [0xff, 0xfe]).unwrap();
        assert_eq!((note_exit(&d.0, 80, 5), note_exit(&d.0, 80, 6)), (Ok(1), Ok(2)));
        assert!(note_exit(&d.0, 80, 7).is_err());
    }

    #[test]
    fn a_server_that_cannot_note_its_exit_stays() {
        let d = Dir::new("gone");
        assert!(note_exit(&d.0.join("gone"), 80, 5).unwrap_err().contains("failed"));
    }

    #[test]
    fn a_server_leaves_once_its_requests_are_answered() {
        let exit = FaultExit::default();
        assert!(!exit.due());
        let one = exit.answering();
        exit.since.set(Instant::now()).unwrap();
        assert!(!exit.due());
        drop(one);
        assert!(exit.due());
    }

    #[test]
    fn a_reply_under_way_holds_the_process_for_a_limited_time() {
        let exit = FaultExit::default();
        assert_eq!(exit.answered(Instant::now()), 0);
        let one = exit.answering();
        assert_eq!(exit.answered(Instant::now().checked_sub(REPLIES).unwrap()), 1);
        thread::scope(|s| {
            s.spawn(|| {
                thread::sleep(Duration::from_millis(50));
                drop(one);
            });
            assert_eq!(exit.answered(Instant::now()), 0);
        });
        // (one that leaves behind a fault counts from there)
        let exit = FaultExit::default();
        let _one = exit.answering();
        exit.since.set(Instant::now().checked_sub(REPLIES).unwrap()).unwrap();
        assert_eq!(exit.answered(Instant::now()), 1);
    }
}
