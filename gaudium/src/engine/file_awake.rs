//! Keeps the drive of a table awake while requests look rows up in its files.
//!
//! A decode step reads a few rows every 7 to 15 ms and waits for them. A drive that slows down
//! between such reads can take tens of milliseconds over one of them: on the drive this was
//! measured on, 13 % of the reads after 30 ms without one took over 10 ms, and 0.3 % did with a
//! page read every 3 ms in between. So while rows are being looked up, a thread reads one page of
//! the files every [`EVERY`], past the page cache, and it sleeps once lookups stop, whatever
//! ended them. A table held in memory looks nothing up here and has no thread.

use std::fs::File;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use crate::threads::{self, JoinHandle};
use std::time::{Duration, Instant};

const EVERY: Duration = Duration::from_millis(3);
/// How long the reads go on after the last lookup: longer than any step between two lookups.
const HOLD: Duration = Duration::from_millis(250);
const PAGE: u64 = 4096;

#[cfg(target_os = "linux")]
const PAST_CACHE: i32 = if cfg!(any(target_arch = "aarch64", target_arch = "arm")) { 0o200000 } else { 0o40000 };
#[cfg(not(target_os = "linux"))]
const PAST_CACHE: i32 = 0;

#[repr(C, align(4096))]
struct Page([u8; PAGE as usize]);

struct Shared {
    start: Instant,
    /// Milliseconds after `start` until which the thread reads.
    until: AtomicU64,
    stop: AtomicBool,
    reads: AtomicU64,
}

impl Shared {
    fn active(&self) -> bool {
        (self.start.elapsed().as_millis() as u64) < self.until.load(Ordering::Relaxed)
    }
}

/// The reads of one table's files. The thread starts with the first lookup and ends with this.
/// The default has no files and never starts one.
#[derive(Default)]
pub(super) struct FileAwake {
    paths: Vec<PathBuf>,
    thread: OnceLock<Option<(Arc<Shared>, JoinHandle<()>)>>,
}

impl FileAwake {
    pub(super) fn new(paths: Vec<PathBuf>) -> Self {
        Self { paths, thread: OnceLock::new() }
    }

    /// Rows are about to be read from the files.
    pub(super) fn touch(&self) {
        let Some((shared, thread)) = self.thread.get_or_init(|| start(&self.paths)) else { return };
        let until = shared.start.elapsed() + HOLD;
        shared.until.store(until.as_millis() as u64, Ordering::Relaxed);
        thread.thread().unpark();
    }
}

impl Drop for FileAwake {
    fn drop(&mut self) {
        // TODO(rusty-bends-overhaul): the thread and its files end with the table.
        if let Some(Some((shared, thread))) = self.thread.take() {
            shared.stop.store(true, Ordering::Relaxed);
            thread.thread().unpark();
            let _ = threads::wait(thread);
        }
    }
}

/// `None` where the files cannot be read past the page cache: lookups then go on without this.
fn start(paths: &[PathBuf]) -> Option<(Arc<Shared>, JoinHandle<()>)> {
    let mut files = Vec::new();
    for path in paths {
        let file = File::options().read(true).custom_flags(PAST_CACHE).open(path).ok()?;
        let pages = file.metadata().ok()?.len() / PAGE;
        if pages > 0 {
            files.push((file, pages));
        }
    }
    if files.is_empty() {
        return None;
    }
    let shared = Arc::new(Shared {
        start: Instant::now(),
        until: AtomicU64::new(0),
        stop: AtomicBool::new(false),
        reads: AtomicU64::new(0),
    });
    let own = shared.clone();
    let builder = std::thread::Builder::new().name("file-awake".into());
    let thread = threads::spawn_on(builder, move || run(&files, &own)).ok()?;
    Some((shared, thread))
}

fn run(files: &[(File, u64)], shared: &Shared) {
    let mut page = Box::new(Page([0; PAGE as usize]));
    let mut n = 0u64;
    while !shared.stop.load(Ordering::Relaxed) {
        if !shared.active() {
            // `touch` moves `until` before it unparks, so a lookup between the check and here
            // still ends this wait.
            std::thread::park();
            continue;
        }
        let (file, at) = place(files, n);
        // A read that fails ends the thread; the lookup that needs the file reports the fault.
        if file.read_exact_at(&mut page.0, at).is_err() {
            return;
        }
        n += 1;
        shared.reads.store(n, Ordering::Relaxed);
        std::thread::sleep(EVERY);
    }
}

/// The `n`-th page to read, scattered over the files so that the drive's own cache does not
/// answer for it.
// TODO(rusty-bends-overhaul): the page is aligned and lies wholly inside its file.
fn place(files: &[(File, u64)], n: u64) -> (&File, u64) {
    let r = super::qwen4_ple::splitmix64(n);
    let (file, pages) = &files[(r % files.len() as u64) as usize];
    (file, (r >> 8) % pages * PAGE)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(name: &str, bytes: usize) -> PathBuf {
        let path = std::env::temp_dir().join(format!("file-awake-{name}-{}", std::process::id()));
        std::fs::write(&path, vec![7; bytes]).unwrap();
        path
    }

    #[test]
    fn every_page_lies_inside_its_file() {
        let paths = [table("a", 4096), table("b", 3 * 4096 + 5)];
        let files: Vec<_> = paths.iter().map(|p| File::open(p).unwrap()).zip([1, 3]).collect();
        let mut seen = std::collections::HashSet::new();
        for n in 0..1000 {
            let (file, at) = place(&files, n);
            assert!(at % PAGE == 0 && at + PAGE <= file.metadata().unwrap().len());
            seen.insert((file.metadata().unwrap().len(), at));
        }
        assert_eq!(seen.len(), 4);
        for p in paths {
            std::fs::remove_file(p).unwrap();
        }
    }

    #[test]
    fn it_reads_only_while_rows_are_looked_up() {
        let path = table("c", 8 * 4096);
        let awake = FileAwake::new(vec![path.clone()]);
        assert!(awake.thread.get().is_none());
        awake.touch();
        // a filesystem without direct reads has no thread to test
        if let Some(Some((shared, thread))) = awake.thread.get() {
            let reads = || shared.reads.load(Ordering::Relaxed);
            let after = |n: u64| {
                let t = Instant::now();
                while reads() <= n && !thread.is_finished() && t.elapsed() < Duration::from_secs(20) {
                    // (a thread that is held up longer than a lookup keeps it reading reads at the next one)
                    awake.touch();
                    std::thread::sleep(Duration::from_millis(1));
                }
                assert!(reads() > n);
            };
            after(2);
            while shared.active() {
                std::thread::sleep(Duration::from_millis(5));
            }
            // The read that had begun by then may still be counted, however long it takes, and no other.
            let last = reads() + 1;
            std::thread::sleep(40 * EVERY);
            assert!(reads() <= last);
            after(last);
        }
        drop(awake);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn a_table_without_files_starts_nothing() {
        let awake = FileAwake::default();
        awake.touch();
        assert!(awake.thread.get().unwrap().is_none());
    }
}
