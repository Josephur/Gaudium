//! What this process holds for the pictures and clips of its requests.

use std::sync::atomic::{AtomicU64, Ordering};

static MEDIA: AtomicU64 = AtomicU64::new(0);

/// What this process holds for the pictures and clips of its requests, for the live record's list of the
/// parts of its host memory ([`media_held`]).
#[derive(Debug, Default)]
pub struct MediaHeld(u64);

impl MediaHeld {
    /// It holds `bytes` now.
    // TODO(rusty-bends-overhaul): the process total is the sum over the holders that live.
    pub fn set(&mut self, bytes: u64) {
        MEDIA.fetch_add(bytes.wrapping_sub(self.0), Ordering::Relaxed);
        self.0 = bytes;
    }

    pub fn bytes(&self) -> u64 {
        self.0
    }
}

impl Drop for MediaHeld {
    fn drop(&mut self) {
        self.set(0);
    }
}

/// The bytes of all [`MediaHeld`] of this process.
pub fn media_held() -> u64 {
    MEDIA.load(Ordering::Relaxed)
}
