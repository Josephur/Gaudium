//! The counters of the kept prompts, for the server's status pages.
//!
//! An engine can be away from its server slot while running a lane feed.
//! Hand off a weak counter handle at load, keyed by the unique cluster
//! lifetime already exposed through GenEngine. No model names or addresses.
use super::*;
use crate::engine::direct_close::Teardown;
use std::sync::{Mutex, Weak};

#[derive(Clone)]
pub(crate) struct Monitor {
    lifetime: Weak<Mutex<Option<String>>>,
    stats: Weak<Mutex<PersistenceStats>>,
}

static LOADS: Mutex<Vec<Monitor>> = Mutex::new(Vec::new());

impl Monitor {
    pub(crate) fn register(owner: &Teardown, stats: &Arc<Mutex<PersistenceStats>>) {
        let mut loads = LOADS.lock().unwrap_or_else(|e| e.into_inner());
        loads.retain(|m| m.lifetime.strong_count() > 0 && m.stats.strong_count() > 0);
        loads.push(Self {
            lifetime: Arc::downgrade(owner),
            stats: Arc::downgrade(stats),
        });
    }

    pub(crate) fn for_load(owner: Teardown) -> Option<Self> {
        let key = Arc::downgrade(&owner);
        let mut loads = LOADS.lock().unwrap_or_else(|e| e.into_inner());
        let index = loads.iter().rposition(|m| m.lifetime.ptr_eq(&key))?;
        Some(loads.swap_remove(index))
    }

    pub(crate) fn snapshot(&self) -> Option<PersistenceStats> {
        let _owner = self.lifetime.upgrade()?;
        let stats = self.stats.upgrade()?;
        let snapshot = *stats.lock().unwrap_or_else(|e| e.into_inner());
        Some(snapshot)
    }
}

// Directory occupancy is sampled on load and after a flush. HTTP never
// waits for a filesystem operation, or takes the host mapping lock.
pub(super) fn disk_usage(files: &[((u64, String), std::path::PathBuf)]) -> (u64, u64) {
    files
        .iter()
        .filter_map(|(_, p)| p.symlink_metadata().ok().filter(|m| m.is_file()))
        .fold((0, 0), |(n, bytes), m| {
            (n + 1, bytes.saturating_add(m.len()))
        })
}
