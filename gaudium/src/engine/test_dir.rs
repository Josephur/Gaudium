//! Scope synthetic checkpoints to the test that owns them, including during unwinding.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) struct TestDir(PathBuf);

impl TestDir {
    pub(super) fn new(tag: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        loop {
            let path = std::env::temp_dir().join(format!(
                "gaudium_{tag}_{}_{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            // Only take ownership of a directory we created ourselves.
            match std::fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("creating {} failed: {e}", path.display()),
            }
        }
    }
}

impl std::ops::Deref for TestDir {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_dir_all(&self.0) {
            if !std::thread::panicking() {
                panic!("removing {} failed: {e}", self.0.display());
            }
        }
    }
}

#[test]
fn dropping_one_fixture_preserves_its_peer() {
    let peer = TestDir::new("peer");
    let dir = TestDir::new("peer");
    let path = dir.to_path_buf();
    std::fs::write(dir.join("model"), b"fixture").unwrap();
    drop(dir);
    assert!(!path.try_exists().unwrap());
    assert!(peer.is_dir());
}
