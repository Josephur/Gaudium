//! Files that several processes may make at the same time: a folder that belongs to one of them, and a
//! name that the first of them gets.
use std::fs::{self, File, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// The file in an [`OwnFolder`] that its process holds locked.
pub const LOCK: &str = "in-use";

/// A folder of this process, gone with this value. [`clear_left`] finds one whose process was stopped.
#[derive(Debug)]
pub struct OwnFolder {
    root: PathBuf,
    /// The folder is this process's while the lock is held.
    _lock: File,
}

impl OwnFolder {
    /// A new folder in `place` whose name starts with `prefix`.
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
                // (where files cannot be locked, nobody clears up either)
                Ok(()) | Err(TryLockError::Error(_)) => return Ok(Self { root, _lock: lock }),
            }
        }
    }

    pub fn path(&self) -> &Path {
        &self.root
    }
}

impl Drop for OwnFolder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// Removes the folders in `place` whose name starts with `prefix` and whose process ended without doing so.
// TODO(rusty-bends-overhaul): a folder goes only while this process holds its lock.
pub fn clear_left(place: &Path, prefix: &str) {
    let Ok(all) = fs::read_dir(place) else { return };
    for root in all.flatten().filter(|e| e.file_name().to_str().is_some_and(|n| n.starts_with(prefix))).map(|e| e.path()) {
        let lock = File::open(root.join(LOCK)).ok().filter(|f| f.try_lock().is_ok());
        if lock.is_some() {
            let _ = fs::remove_dir_all(&root);
        }
    }
}

/// Gives the finished file `made` the name `path` on the same file system, unless something has that name:
/// then both stay as they are and the error is `AlreadyExists`.
// TODO(rusty-bends-overhaul): what has the name `path` is never replaced on a file system with hard links.
pub fn take_free_name(made: &Path, path: &Path) -> io::Result<()> {
    match fs::hard_link(made, path) {
        Ok(()) => fs::remove_file(made),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Err(e),
        // a file system without hard links: the name was free a moment ago
        Err(_) if fs::symlink_metadata(path).is_err() => fs::rename(made, path),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_goes_to_the_first_file_and_a_folder_to_one_owner() {
        let place = std::env::temp_dir().join(format!("gaudium-own-files-{}", std::process::id()));
        fs::create_dir_all(&place).unwrap();
        let (path, folders) = (place.join("table"), [0; 2].map(|_| OwnFolder::new(&place, "own-").unwrap()));
        assert_ne!(folders[0].path(), folders[1].path());
        let made = folders.each_ref().map(|f| f.path().join("made"));
        for (at, file) in made.iter().enumerate() {
            fs::write(file, at.to_string()).unwrap();
        }
        take_free_name(&made[0], &path).unwrap();
        assert_eq!(take_free_name(&made[1], &path).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        assert!(!made[0].exists() && made[1].exists());
        assert_eq!(fs::read_to_string(&path).unwrap(), "0");
        // a link that leads nowhere has the name too
        let link = place.join("link");
        std::os::unix::fs::symlink(place.join("absent"), &link).unwrap();
        assert_eq!(take_free_name(&made[1], &link).unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        clear_left(&place, "own-");
        assert!(folders.iter().all(|f| f.path().exists()), "both are in use");
        drop(folders);
        assert_eq!(fs::read_dir(&place).unwrap().count(), 2);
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
