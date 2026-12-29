//! A folder that belongs to one process among several that work in the same place, and to a program it
//! starts for as long as that runs.
use std::fs::{self, File, TryLockError};
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::atomic::{AtomicU64, Ordering};

unsafe extern "C" {
    fn fcntl(fd: i32, cmd: i32, arg: i32) -> i32;
}
const F_SETFD: i32 = 2;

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
        let lock = self.lock.as_raw_fd();
        // SAFETY: `fcntl` is allowed between fork and exec, and changes the child's descriptor alone. The file is
        // open here until the child runs its program.
        unsafe {
            run.pre_exec(move || if fcntl(lock, F_SETFD, 0) < 0 { Err(io::Error::last_os_error()) } else { Ok(()) });
        }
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

#[cfg(test)]
mod tests {
    use super::*;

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
