//! A directory of this process alone in the place for temporary files, which goes with it. One that a dead process left
//! behind goes when the next one is made.
use std::{
    fs::File,
    path::{Path, PathBuf},
    time::{Duration, SystemTime},
};

const LOCK: &str = ".lock";
const LEGACY_MAX_AGE: Duration = Duration::from_secs(7 * 24 * 60 * 60);

#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "x86", target_arch = "riscv64")))]
const O_NOFOLLOW: i32 = 0o400000;
#[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
const O_NOFOLLOW: i32 = 0o100000;

/// Extracts the canonical positive decimal PID from a direct temp-dir entry named
/// `<prefix><pid>-<rest>`. Rejects zero, non-digit, leading-zero, and suffixless names.
// TODO(rusty-bends-overhaul): only direct children matching `<prefix><pid>-<rest>` with a
// canonical positive numeric PID are eligible for stale-directory cleanup.
fn parse_pid(prefix: &str, name: &std::ffi::OsStr) -> Option<u32> {
    let rest = name.to_str()?.strip_prefix(prefix)?;
    let (pid_str, suffix) = rest.split_once('-')?;
    if suffix.is_empty()
        || pid_str.is_empty()
        || pid_str.starts_with('0')
        || !pid_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    pid_str.parse::<u32>().ok().filter(|&pid| pid > 0)
}

/// Conservatively checks whether `pid` may still be alive using `proc_root`.
/// Treats `self_pid`, any present `proc_root/<pid>` entry (including zombies), any unreadable or
/// missing `proc_root/<self_pid>`, and any non-`NotFound` error as alive so a live process's
/// directory is never deleted.
// TODO(rusty-bends-overhaul): a PID is treated as dead only when `/proc/<self>` is confirmed
// readable as a directory and `/proc/<pid>` is definitively absent (`NotFound`).
fn pid_alive_in(proc_root: &Path, self_pid: u32, pid: u32) -> bool {
    if pid == self_pid {
        return true;
    }
    if !std::fs::metadata(proc_root.join(self_pid.to_string())).is_ok_and(|m| m.is_dir()) {
        return true;
    }
    match std::fs::symlink_metadata(proc_root.join(pid.to_string())) {
        Ok(_) => true,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
        Err(_) => true,
    }
}

fn pid_is_alive(pid: u32) -> bool {
    pid_alive_in(Path::new("/proc"), std::process::id(), pid)
}

/// Opens an existing regular lock file without following symlinks on Linux.
fn open_lock_nofollow(lock_path: &Path) -> std::io::Result<File> {
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true).write(true);
    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            target_arch = "x86",
            target_arch = "riscv64",
            target_arch = "aarch64",
            target_arch = "arm"
        )
    ))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(O_NOFOLLOW);
    }
    let file = opts.open(lock_path)?;
    if !file.metadata()?.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "lock path is not a regular file",
        ));
    }
    Ok(file)
}

/// Best-effort sweep of stale `<prefix><pid>-<rest>` directories left in `root` by dead
/// processes, safe even when multiple PID namespaces share the same temporary directory.
/// - Inspects only direct children via `symlink_metadata`, never following symlinks, and ignores
///   regular files and live PIDs.
/// - When `.lock` exists as a regular file, removes the directory only after acquiring a
///   non-blocking exclusive `flock` on `.lock` (held across `remove_dir_all`).
/// - When `.lock` is absent (`NotFound`, legacy pre-lock layout), removes the directory only if
///   its modification time is at least `legacy_max_age` (7 days) older than `now`.
/// - Conservatively preserves entries with unexpected `.lock` file types, future/missing mtimes,
///   held locks, or metadata/open errors, and ignores per-entry removal errors.
// TODO(rusty-bends-overhaul): stale-directory cleanup never follows symlinks, never deletes
// regular files or live-PID directories, removes a locked-layout directory only when its PID is
// dead and an exclusive flock on its regular `.lock` file is acquired across removal, removes a
// lockless legacy directory only when its PID is dead and its mtime is at least 7 days old, and
// never fails staging on individual entry errors.
fn sweep_stale_at(
    root: &Path,
    prefix: &str,
    now: SystemTime,
    legacy_max_age: Duration,
    mut is_alive: impl FnMut(u32) -> bool,
) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    let self_pid = std::process::id();
    for entry in entries.flatten() {
        let Some(pid) = parse_pid(prefix, &entry.file_name()) else {
            continue;
        };
        if pid == self_pid || is_alive(pid) {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        let ft = meta.file_type();
        if ft.is_symlink() || !ft.is_dir() {
            continue;
        }
        let lock_path = path.join(LOCK);
        match std::fs::symlink_metadata(&lock_path) {
            Ok(lock_meta) => {
                let lft = lock_meta.file_type();
                if lft.is_symlink() || !lft.is_file() {
                    continue;
                }
                let Ok(lock_file) = open_lock_nofollow(&lock_path) else {
                    continue;
                };
                if lock_file.try_lock().is_err() {
                    continue;
                }
                // Hold `lock_file` across removal so concurrent sweepers cannot race.
                let _ = std::fs::remove_dir_all(&path);
                drop(lock_file);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let Ok(modified) = meta.modified() else {
                    continue;
                };
                let Ok(age) = now.duration_since(modified) else {
                    continue;
                };
                if age < legacy_max_age {
                    continue;
                }
                let _ = std::fs::remove_dir_all(&path);
            }
            Err(_) => continue,
        }
    }
}

/// A new directory (`0o700`) named `<prefix><pid>-<rest>`, held by an exclusive `flock` on its `.lock`.
// TODO(rusty-bends-overhaul): the directory holds its flock from before anything is written into it until after `Drop`
// has removed it, and its removal takes links, never what they name.
pub(crate) struct PrivateDir {
    dir: PathBuf,
    _lock: File,
}

impl PrivateDir {
    pub(crate) fn new(prefix: &str) -> std::io::Result<Self> {
        let root = std::fs::canonicalize(std::env::temp_dir())?;
        sweep_stale_at(&root, prefix, SystemTime::now(), LEGACY_MAX_AGE, pid_is_alive);
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let now = std::time::UNIX_EPOCH.elapsed().map_err(std::io::Error::other)?.as_nanos();
        Self::create_locked(root.join(format!("{prefix}{}-{n}-{now:x}", std::process::id())))
    }

    /// Creates `dir` and locks it before anything else is written there. Cleans up `dir` if creating or locking `.lock`
    /// fails.
    pub(super) fn create_locked(dir: PathBuf) -> std::io::Result<Self> {
        use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
        // (the directory is new, so nothing of another process is removed if this fails)
        if dir.symlink_metadata().is_ok() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                format!("{} is there already", dir.display()),
            ));
        }
        std::fs::DirBuilder::new().mode(0o700).create(&dir)?;
        let lock_path = dir.join(LOCK);
        let locked = (|| -> std::io::Result<File> {
            let mut opts = std::fs::OpenOptions::new();
            opts.create_new(true).read(true).write(true).mode(0o600);
            #[cfg(all(
                target_os = "linux",
                any(
                    target_arch = "x86_64",
                    target_arch = "x86",
                    target_arch = "riscv64",
                    target_arch = "aarch64",
                    target_arch = "arm"
                )
            ))]
            opts.custom_flags(O_NOFOLLOW);
            let file = opts.open(&lock_path)?;
            file.try_lock().map_err(|e| {
                std::io::Error::other(format!("lock {}: {e}", lock_path.display()))
            })?;
            Ok(file)
        })();
        let lock = match locked {
            Ok(file) => file,
            Err(e) => {
                let _ = std::fs::remove_dir_all(&dir);
                return Err(e);
            }
        };
        Ok(Self { dir, _lock: lock })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.dir
    }
}

impl Drop for PrivateDir {
    fn drop(&mut self) {
        // (`_lock` goes after this returns, so the flock is held across the removal)
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[cfg(test)]
#[path = "private_dir_tests.rs"]
mod tests;
