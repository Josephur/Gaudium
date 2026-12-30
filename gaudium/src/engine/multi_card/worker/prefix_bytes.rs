//! The bytes of one frame of a kept prompt on their way to a card worker.
//!
//! A prefetched prefix frame is shared by the pump and its pending command.
//! The worker receives the same byte string as an ordinary write.
use crate::hostmem::AnonMap;
use std::sync::{mpsc, Arc};

#[derive(Debug)]
struct Window {
    map: Option<AnonMap>,
    len: usize,
    recycle: mpsc::Sender<Option<AnonMap>>,
}

impl Drop for Window {
    fn drop(&mut self) {
        // TODO(rusty-bends-overhaul): the producer regains exclusive write access only after the last reader drops.
        if let Some(map) = self.map.take() {
            let _ = self.recycle.send(Some(map));
        }
    }
}

#[derive(Clone, Debug)]
pub struct PrefixBytes(Storage);

#[derive(Clone, Debug)]
enum Storage {
    Owned(Vec<u8>),
    Shared(Arc<Window>),
}

impl PrefixBytes {
    pub(crate) fn staged(map: AnonMap, len: usize, recycle: mpsc::Sender<Option<AnonMap>>) -> Self {
        assert!(len <= map.len());
        Self(Storage::Shared(Arc::new(Window {
            map: Some(map),
            len,
            recycle,
        })))
    }

    pub(crate) fn into_received(self) -> Result<Vec<u8>, String> {
        match self.0 {
            Storage::Owned(bytes) => Ok(bytes),
            Storage::Shared(_) => Err("worker expected a received prefix frame".into()),
        }
    }
}

impl From<Vec<u8>> for PrefixBytes {
    fn from(bytes: Vec<u8>) -> Self {
        Self(Storage::Owned(bytes))
    }
}

impl std::ops::Deref for PrefixBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match &self.0 {
            Storage::Owned(bytes) => bytes,
            Storage::Shared(w) => &w.map.as_ref().unwrap().as_slice()[..w.len],
        }
    }
}

impl PartialEq for PrefixBytes {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}
impl Eq for PrefixBytes {}
