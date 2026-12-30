//! Server-shared handle (`SharedCache`) and startup budget resolution (`resolve_budget`).

use std::sync::{Condvar, Mutex};

use crate::hostmem::Admitted;

use super::entry::CacheStats;
use super::HostCache;

/// Server-wide pipeline snapshot counters. A miss includes eligible lookups
/// where a local prefix or recomputation won. Cancelled imports are excluded.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SnapshotStats {
    pub hits: u64,
    pub prefetched_hits: u64,
    pub misses: u64,
    pub restored_tokens: u64,
    pub restore_bytes: u64,
    pub restore_ms: f64,
}

impl SnapshotStats {
    pub fn restore_gbps(&self) -> f64 {
        if self.restore_ms > 0.0 {
            self.restore_bytes as f64 / self.restore_ms / 1e6
        } else {
            0.0
        }
    }
}

/// The store as the server shares it: the store itself, held by the engine for the length of a
/// copy, and a copy of its counters that status readers take without waiting for one.
#[derive(Debug)]
pub struct SharedCache {
    pub inner: Mutex<HostCache>,
    snap: Mutex<CacheStats>,
    snapshots: Mutex<SnapshotStats>,
    /// Counts [`Self::publish`], for a thread that waits for the next one.
    changes: Mutex<u64>,
    changed: Condvar,
    /// Pinned host bytes an engine's transfer ring takes while it is loaded (planned at start).
    pub ring_bytes: u64,
}

impl SharedCache {
    /// `watch_host`: the store asks the host what it can give before it grows (a server's
    /// store does; a test's has no reason to depend on the machine it runs on).
    pub fn new(budget_bytes: u64, ring_bytes: u64, verbose: bool, watch_host: bool) -> Self {
        let cache = HostCache::new(budget_bytes, verbose);
        let cache = if watch_host {
            cache.watching_host()
        } else {
            cache
        };
        let snap = cache.stats();
        Self {
            inner: Mutex::new(cache),
            snap: Mutex::new(snap),
            snapshots: Mutex::default(),
            changes: Mutex::new(0),
            changed: Condvar::new(),
            ring_bytes,
        }
    }

    /// A store on a made-up host: `available` is asked with the bytes the store has mapped.
    #[cfg(test)]
    pub fn on_host(budget_bytes: u64, ring_bytes: u64, available: fn(u64) -> u64) -> Self {
        let mut cache = HostCache::new(budget_bytes, false);
        cache.set_host(available);
        let snap = cache.stats();
        Self {
            inner: Mutex::new(cache),
            snap: Mutex::new(snap),
            snapshots: Mutex::default(),
            changes: Mutex::new(0),
            changed: Condvar::new(),
            ring_bytes,
        }
    }

    /// [`HostCache::set_budget_named`] for a store that is being set up.
    pub fn budget_named(self, named: bool) -> Self {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set_budget_named(named);
        self
    }

    /// The user named the budget (`--cache-ram <GB>`): it is not made smaller for another use.
    pub fn is_budget_named(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_budget_named()
    }

    /// The counters as of the last finished save or restore.
    pub fn stats(&self) -> CacheStats {
        *self.snap.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn record_snapshot_miss(&self) {
        self.snapshots.lock().unwrap_or_else(|e| e.into_inner()).misses += 1;
    }

    pub(crate) fn record_snapshot_hit(&self, tokens: u64, bytes: u64, ms: f64, prefetched: bool) {
        let mut s = self.snapshots.lock().unwrap_or_else(|e| e.into_inner());
        s.hits += 1;
        s.prefetched_hits += u64::from(prefetched);
        s.restored_tokens += tokens;
        s.restore_bytes += bytes;
        s.restore_ms += ms;
    }

    pub fn snapshot_stats(&self) -> SnapshotStats {
        *self.snapshots.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Publishes the counters of `cache` (the engine calls it before it lets go of the store).
    pub fn publish(&self, cache: &HostCache) {
        *self.snap.lock().unwrap_or_else(|e| e.into_inner()) = cache.stats();
        *self.changes.lock().unwrap_or_else(|e| e.into_inner()) += 1;
        self.changed.notify_all();
    }

    /// Waits for a [`Self::publish`] after the one numbered `seen`, `most` at most; the number of the
    /// last one.
    pub fn wait_change(&self, seen: u64, most: std::time::Duration) -> u64 {
        let now = self.changes.lock().unwrap_or_else(|e| e.into_inner());
        *self
            .changed
            .wait_timeout_while(now, most, |n| *n == seen)
            .unwrap_or_else(|e| e.into_inner())
            .0
    }

    /// [`HostCache::admit_beside`] on the server's store: leave for `need` bytes an engine takes
    /// beside the store (`what`), the entries used least recently leaving first when the host
    /// is short of it.
    pub fn admit_beside(&self, what: &str, need: u64) -> Result<Admitted, String> {
        let mut store = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let leave = store.admit_beside(what, need);
        self.publish(&store);
        leave
    }
}

/// The budget a server runs with, from what the operator asked for (`None`: the default share)
/// and what the host can give now: `Ok((bytes, how it was chosen))`, 0 = off. `beside_bytes`:
/// what a loaded engine takes beside the store (its pinned transfer ring and the buffer of its
/// first copies). A budget that was asked for and cannot be honoured is an error that says so
/// with the numbers.
///
/// When the limits of this process are not established (`HostMemory::limits_known`), no
/// default budget is taken (the verified `hc_default_allowed`): the tier is off unless the
/// operator names a budget, which is then checked against what could be read.
pub fn resolve_budget(
    asked: Option<u64>,
    beside_bytes: u64,
    mem: &crate::hostmem::HostMemory,
) -> Result<(u64, String), String> {
    use crate::decisions::{
        hc_beside_pinned, hc_budget_fits, hc_default_allowed, hc_default_budget, hc_default_share,
    };
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let available = mem.available();
    match asked {
        Some(0) => Ok((0, "off (--cache-ram 0)".into())),
        Some(b) => {
            if !hc_budget_fits(b, beside_bytes, available) {
                return Err(format!(
                    "--cache-ram {:.2} GiB cannot be honoured: with {:.2} GiB for the copies of a loaded engine it needs {:.2} GiB, and {:.2} GiB are available ({}). Lower --cache-ram, or free host memory",
                    gib(b),
                    gib(beside_bytes),
                    gib(b.saturating_add(beside_bytes)),
                    gib(available),
                    mem.describe()
                ));
            }
            Ok((b, format!("--cache-ram; {}", mem.describe())))
        }
        None if !hc_default_allowed(mem.limits_known()) => Ok((
            0,
            format!(
                "off: the memory limit of this process is not established ({}), and a default budget could be more than it allows; --cache-ram <GB> turns it on with a budget you name",
                mem.unread.as_deref().unwrap_or("unknown")
            ),
        )),
        None => {
            let b = hc_default_budget(hc_beside_pinned(available, beside_bytes));
            Ok((
                b,
                format!(
                    "the default: one part in {} of the {:.2} GiB available at start; --cache-ram <GB> sets it, 0 turns it off; {}",
                    hc_default_share(),
                    gib(available),
                    mem.describe()
                ),
            ))
        }
    }
}
