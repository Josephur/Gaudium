//! How often a server puts a model back on the card behind a failure: it loads the model again
//! (`direct_close.rs`), or its process ends to be started again (`server/fault_exit.rs`).
//!
//! Both count together. With `--exit-on-card-fault <dir>` the times are kept in a file there, so they also
//! count across the starts of the server. Without it only reloads happen, and the process counts them.
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// How many times within [`WINDOW`].
pub(crate) const TIMES: usize = 2;
pub(crate) const WINDOW: Duration = Duration::from_secs(30 * 60);

/// The times of one server.
pub(crate) enum Restarts {
    /// Seconds since 1970, one per line.
    File(PathBuf),
    /// Seconds since the first use.
    Process { since: Instant, times: Mutex<Vec<u64>> },
}

static FILE: OnceLock<PathBuf> = OnceLock::new();

impl Restarts {
    /// Those of this process's server.
    pub(crate) fn of_server() -> Arc<Self> {
        static OF_SERVER: OnceLock<Arc<Restarts>> = OnceLock::new();
        OF_SERVER.get_or_init(|| Arc::new(FILE.get().map_or_else(Self::of_process, |f| Self::File(f.clone())))).clone()
    }

    pub(crate) fn of_process() -> Self {
        Self::Process { since: Instant::now(), times: Mutex::default() }
    }

    /// Those kept in a file, which count across the starts of the server (`None`: nothing does).
    #[cfg(all(any(feature = "rattle", feature = "openrattle-native"), target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn across_starts() -> Option<Self> {
        FILE.get().map(|f| Self::File(f.clone()))
    }

    /// Notes one more now and returns its number within the window, or why there must be none.
    pub(crate) fn note(&self) -> Result<usize, String> {
        self.note_by(|| match self {
            Self::File(_) => std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()),
            Self::Process { since, .. } => since.elapsed().as_secs(),
        })
    }

    #[cfg(test)]
    fn note_at(&self, now: u64) -> Result<usize, String> {
        self.note_by(|| now)
    }

    // TODO(rusty-bends-overhaul): within any WINDOW at most TIMES reloads and restarts are allowed, and
    // where a file keeps them, each only after it is on disk.
    fn note_by(&self, clock: impl FnOnce() -> u64) -> Result<usize, String> {
        // (a reload and an exit may be decided at the same time: the later one notes the later time)
        static ONE: Mutex<()> = Mutex::new(());
        let _one = ONE.lock().unwrap_or_else(|p| p.into_inner());
        let now = clock();
        match self {
            Self::File(path) => {
                let all = one_more(recent(&std::fs::read_to_string(path).unwrap_or_default(), now), now)?;
                let text: String = all.iter().map(|t| format!("{t}\n")).collect();
                write(path, &text).map_err(|e| format!("its note in {} failed ({e})", path.display()))?;
                Ok(all.len())
            }
            Self::Process { times, .. } => {
                let mut times = times.lock().unwrap_or_else(|p| p.into_inner());
                *times = one_more(within(&times, now), now)?;
                Ok(times.len())
            }
        }
    }
}

/// The reloads of this process count in the file of `dir` too. Asked once, before any model is loaded.
pub(crate) fn keep_in(dir: &Path, port: u16) {
    let _ = FILE.set(file(dir, port));
}

/// The state file of the server at `port`.
pub(crate) fn file(dir: &Path, port: u16) -> PathBuf {
    dir.join(format!("gaudium-card-faults-{port}"))
}

fn one_more(mut times: Vec<u64>, now: u64) -> Result<Vec<u64>, String> {
    if times.len() >= TIMES {
        return Err(format!("a model has already been loaded again, or the server started again, {} times within {} minutes", times.len(), WINDOW.as_secs() / 60));
    }
    times.push(now);
    Ok(times)
}

fn within(times: &[u64], now: u64) -> Vec<u64> {
    times.iter().copied().filter(|&t| now.saturating_sub(t) < WINDOW.as_secs()).collect()
}

/// The times `text` lists that count at `now`. A text that is no such list counts as none.
fn recent(text: &str, now: u64) -> Vec<u64> {
    let all: Result<Vec<u64>, _> = text.lines().map(str::parse).collect();
    let all = all.ok().filter(|all| all.iter().all(|&t| t <= now)).unwrap_or_default();
    within(&all, now)
}

fn write(path: &Path, text: &str) -> std::io::Result<()> {
    let new = path.with_extension("new");
    let mut f = std::fs::File::create(&new)?;
    f.write_all(text.as_bytes())?;
    f.sync_all()?;
    std::fs::rename(&new, path)?;
    std::fs::File::open(path.parent().unwrap_or(Path::new("/")))?.sync_all()
}

#[cfg(test)]
mod tests {
    use super::*;

    const HALF_HOUR: u64 = WINDOW.as_secs();

    struct Dir(PathBuf);
    impl Dir {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("gaudium-restarts-{name}-{}", std::process::id()));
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
    fn a_third_within_the_window_is_refused() {
        let d = Dir::new("window");
        for of in [Restarts::File(file(&d.0, 80)), Restarts::of_process()] {
            let at = |now| of.note_at(now);
            assert_eq!((at(10_000), at(10_600)), (Ok(1), Ok(2)));
            assert!(at(10_601).unwrap_err().contains("2 times within 30 minutes"));
            assert!(at(10_000 + HALF_HOUR - 1).is_err());
            // (a refused one does not count; the window moves on)
            assert_eq!(at(10_000 + HALF_HOUR), Ok(2));
            assert!(at(10_601 + HALF_HOUR - 2).is_err());
            assert_eq!(at(99_999), Ok(1));
        }
        // another port is another server
        assert_eq!(Restarts::File(file(&d.0, 81)).note_at(99_999), Ok(1));
    }

    /// A server that starts again finds what the one before it noted.
    #[test]
    fn a_file_counts_across_processes() {
        let d = Dir::new("starts");
        let start = || Restarts::File(file(&d.0, 80));
        assert_eq!((start().note(), start().note()), (Ok(1), Ok(2)));
        assert!(start().note().is_err());
    }

    #[test]
    fn a_file_that_is_missing_or_broken_counts_as_none() {
        for text in ["", "x\n", "9000\nx\n", "9000\n9001\n-1\n", "9000\n10001\n"] {
            assert_eq!(recent(text, 10_000), [0u64; 0], "{text:?}");
        }
        assert_eq!(recent("1\n9000\n10000\n", 10_000), [9000, 10_000]);
        let d = Dir::new("broken");
        let of = Restarts::File(file(&d.0, 80));
        std::fs::write(file(&d.0, 80), [0xff, 0xfe]).unwrap();
        assert_eq!((of.note_at(5), of.note_at(6)), (Ok(1), Ok(2)));
        assert!(of.note_at(7).is_err());
    }

    #[test]
    fn what_cannot_be_noted_is_refused() {
        let d = Dir::new("gone");
        assert!(Restarts::File(file(&d.0.join("gone"), 80)).note_at(5).unwrap_err().contains("failed"));
    }
}
