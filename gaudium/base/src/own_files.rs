//! A folder that belongs to one process among several that work in the same place, and to a program it
//! starts for as long as that runs.
use std::fs::{self, File, TryLockError};
use std::io;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use crate::process::{Child, Command};
#[cfg(not(feature = "openrattle-native"))]
use crate::process::InheritFd;

/// The file in an [`OwnFolder`] that its process holds locked.
pub const LOCK: &str = "in-use";

/// A folder of this process, gone with this value. [`clear_left`] finds one whose process was stopped.
#[derive(Debug)]
pub struct OwnFolder {
    root: PathBuf,
    /// The folder is in use while the lock is held, here or by a program of [`Self::spawn`].
    lock: File,
    keep: bool,
}

impl OwnFolder {
    /// A new folder in `place` whose name starts with `prefix`. An error where files cannot be locked.
    // TODO(rusty-bends-overhaul): no two live values, of any processes, have one folder.
    pub fn new(place: &Path, prefix: &str) -> io::Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let place = std::path::absolute(place)?;
        loop {
            let root = place.join(format!("{prefix}{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
            match fs::create_dir(&root) {
                Ok(()) => {}
                // (a process with this number left it, or has it in another container)
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
            let lock = File::create_new(root.join(LOCK)).inspect_err(|_| drop(fs::remove_dir_all(&root)))?;
            match lock.try_lock() {
                // (between the two lines above another process took it for one that was left)
                Err(TryLockError::WouldBlock) => continue,
                Ok(()) if !root.join(LOCK).exists() => continue,
                Ok(()) => return Ok(Self { root, lock, keep: false }),
                Err(TryLockError::Error(e)) => {
                    let _ = fs::remove_dir_all(&root);
                    return Err(e);
                }
            }
        }
    }

    pub fn path(&self) -> &Path {
        &self.root
    }

    /// Leaves the files in place but releases the lock. The caller's cleanup policy must spare them.
    pub fn keep(mut self) {
        self.keep = true;
    }

    /// Starts `run`, which holds the folder too: if this process is stopped, [`clear_left`] spares the folder
    /// until that program has ended.
    // TODO(rusty-bends-overhaul): no folder is cleared up while a program started here can still write into it.
    pub fn spawn(&self, mut run: Command) -> io::Result<Child> {
        // SAFETY: the file is open here until the child runs its program.
        unsafe { run.inherit_fd(self.lock.as_raw_fd()) };
        run.spawn()
    }
}

impl Drop for OwnFolder {
    fn drop(&mut self) {
        if !self.keep {
            let _ = fs::remove_dir_all(&self.root);
        }
    }
}

/// Removes the folders in `place` whose name starts with `prefix` and whose process ended without doing so.
// TODO(rusty-bends-overhaul): a folder goes only while this process holds its lock.
pub fn clear_left(place: &Path, prefix: &str) {
    clear_left_if(place, prefix, |_| true);
}

/// Checks which unused folders may be removed while still holding their lock.
pub fn clear_left_if(place: &Path, prefix: &str, remove: impl Fn(&Path) -> bool) {
    let Ok(all) = fs::read_dir(place) else { return };
    for root in all.flatten().filter(|e| e.file_name().to_str().is_some_and(|n| n.starts_with(prefix))).map(|e| e.path()) {
        let lock = File::open(root.join(LOCK)).ok().filter(|f| f.try_lock().is_ok());
        if lock.is_some() && remove(&root) {
            let _ = fs::remove_dir_all(&root);
        }
    }
}

/// Verifies that `probe`'s folder supports hard links by linking `src` to `probe` and removing
/// `probe`. On failure, returns an error that names the folder.
// TODO(rusty-bends-overhaul): no probe link remains after success, and failure names the folder.
pub fn check_hard_links(src: &Path, probe: &Path) -> io::Result<()> {
    check_hard_links_with(src, probe, |from, to| fs::hard_link(from, to))
}

/// [`check_hard_links`] with an injected link operation for host tests.
pub fn check_hard_links_with(
    src: &Path,
    probe: &Path,
    link: impl FnOnce(&Path, &Path) -> io::Result<()>,
) -> io::Result<()> {
    link(src, probe).map_err(|e| {
        let dir = probe
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        io::Error::new(
            e.kind(),
            format!("folder {} does not support hard links: {e}", dir.display()),
        )
    })?;
    let _ = fs::remove_file(probe);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_hard_links_reports_folder_and_cleans_probe() {
        let place = std::env::temp_dir().join(format!("gaudium-hardlink-check-{}", std::process::id()));
        let _ = fs::remove_dir_all(&place);
        fs::create_dir_all(&place).unwrap();
        let src = place.join("src");
        let probe = place.join("probe");
        fs::write(&src, "ok").unwrap();

        check_hard_links(&src, &probe).unwrap();
        assert!(!probe.exists(), "probe link must be removed after check");

        let err = check_hard_links_with(&src, &probe, |_, _| {
            Err(io::Error::new(io::ErrorKind::Unsupported, "operation not supported"))
        })
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::Unsupported);
        assert!(err.to_string().contains(&place.display().to_string()), "{err}");
        assert!(err.to_string().contains("hard links"), "{err}");

        fs::remove_dir_all(&place).unwrap();
    }

    #[test]
    fn folders_made_while_others_clear_up_stay_until_they_are_dropped() {
        let place = std::env::temp_dir().join(format!("gaudium-own-folders-{}", std::process::id()));
        fs::create_dir_all(&place).unwrap();
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..200 {
                        clear_left(&place, "own-");
                        let own = OwnFolder::new(&place, "own-").unwrap();
                        fs::write(own.path().join("made"), "whole").unwrap();
                        assert_eq!(fs::read_to_string(own.path().join("made")).unwrap(), "whole");
                    }
                });
            }
        });
        assert_eq!(fs::read_dir(&place).unwrap().count(), 0);
        fs::remove_dir_all(&place).unwrap();
    }
}
