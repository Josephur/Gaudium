//! Bounded LRU + command-page-budgeted cache for packed multi-lane trunk writing programs.

use super::layout::{CachedPackedWritingProgram, PackedProgramKey};
use crate::engine::multi_card::program_cache::{
    ensure_idle_for_eviction, PreparedProgramCache, ProgramCacheStats,
};
use crate::engine::multi_card::sram_guard::SramFlightGuard;
use crate::engine::nemochonk::cards::window_fit::Released;
use g2cf_exec::runtime::dag::DagSession;
use std::cell::Cell;

/// Default maximum packed multi-lane programs retained per card stage.
pub(crate) const DEFAULT_PACKED_CACHE_CAPACITY: usize = 16;

/// Default command-page ceiling for packed multi-lane programs (`<= 25%` of the `32,768`-page
/// stock shared command pool so packed shape combinations cannot starve prefill/decode/MTP).
pub(crate) const DEFAULT_PACKED_MAX_COMMAND_PAGES: usize = 8_192;

/// Above this lane count, shift half of the scalar decode share to packed groups so wider
/// multi-stage loads have command-pool room until Lane-as-Data (#1296).
const TRUNK_WIDE_SHARE_LANES: usize = 8;

/// Four time-ordered verify groups can exceed the two-group allowance.
/// Trade one scalar-cache share for packed pages on wider loads.
// TODO(proof #1217): the two trunk shares sum to 16,384 pages and reserve no memory.
pub(crate) fn trunk_page_shares(lanes: usize) -> (usize, usize) {
    let share = DEFAULT_PACKED_MAX_COMMAND_PAGES;
    let extra = if lanes > TRUNK_WIDE_SHARE_LANES { share / 2 } else { 0 };
    (share - extra, share + extra)
}

/// Bounded LRU + page-budgeted cache for [`CachedPackedWritingProgram`]s.
///
/// Enforces BOTH an entry-count ceiling (`capacity`) AND a total SCAL command-page ceiling
/// (`max_command_pages`), failing closed if eviction is attempted while `!flight.is_idle()`.
// TODO(proof #1217): `used_command_pages` equals the exact sum of `entry.command_pages`
// over resident entries; every evicted/released program frees all of its `PreparedDag`s on
// `DagSession` exactly once; no pinned entry is ever evicted.
pub(crate) struct DecodePackedCache {
    inner: PreparedProgramCache<PackedProgramKey, CachedPackedWritingProgram>,
    max_command_pages: usize,
    used_command_pages: usize,
}

impl DecodePackedCache {
    pub(crate) fn new(capacity: usize, max_command_pages: usize) -> Self {
        Self {
            inner: PreparedProgramCache::new(capacity),
            max_command_pages: max_command_pages.max(1),
            used_command_pages: 0,
        }
    }

    pub(crate) fn contains(&self, key: &PackedProgramKey) -> bool {
        self.inner.contains(key)
    }

    pub(crate) fn get_hit(&mut self, key: &PackedProgramKey) -> Option<&CachedPackedWritingProgram> {
        self.inner.get_hit(key)
    }

    pub(crate) fn pin(&mut self, key: PackedProgramKey) -> u32 {
        self.inner.pin(key)
    }

    pub(crate) fn unpin(&mut self, key: PackedProgramKey) -> bool {
        self.inner.unpin(key)
    }

    pub(crate) fn stats(&self) -> ProgramCacheStats {
        self.inner.stats()
    }

    #[cfg(feature = "rapid-stage")]
    pub(crate) fn rapid_pinned_count(&self) -> usize {
        self.inner.pinned_count()
    }

    pub(crate) fn used_command_pages(&self) -> usize {
        self.used_command_pages
    }

    /// Inserts a freshly compiled packed program, evicting idle unpinned LRU entries whenever
    /// either the entry cap or `max_command_pages` would be exceeded.
    pub(in crate::engine::nemochonk::cards) fn try_insert_miss_if_idle(
        &mut self,
        flight: &SramFlightGuard,
        session: &mut DagSession,
        key: PackedProgramKey,
        value: CachedPackedWritingProgram,
        gone: &Released,
    ) -> Result<(), (CachedPackedWritingProgram, String)> {
        let need_pages = value.command_pages;
        if need_pages > self.max_command_pages {
            return Err((
                value,
                format!(
                    "packed program uses {need_pages} command pages > cache budget {}",
                    self.max_command_pages
                ),
            ));
        }

        // First enforce our page budget by evicting oldest idle unpinned entries.
        let budget = self.max_command_pages.saturating_sub(need_pages);
        if self.used_command_pages > budget {
            if let Err(e) = ensure_idle_for_eviction(flight) {
                return Err((value, e));
            }
            let used = Cell::new(self.used_command_pages);
            let ok = self.inner.make_room_if_idle(
                flight,
                &[],
                session,
                |_| used.get() <= budget,
                |s, old| {
                    used.set(used.get().saturating_sub(old.command_pages));
                    gone.note(old.release(s));
                },
            );
            self.used_command_pages = used.get();
            match ok {
                Ok(true) => {}
                Ok(false) => {
                    return Err((
                        value,
                        format!(
                            "packed cache page budget exhausted (used={}, need={need_pages}, max={})",
                            self.used_command_pages, self.max_command_pages
                        ),
                    ));
                }
                Err(e) => return Err((value, e)),
            }
        }

        let used = &mut self.used_command_pages;
        match self.inner.try_insert_miss(key, value, &[], |old| {
            *used = used.saturating_sub(old.command_pages);
            gone.note(old.release(session));
        }) {
            Ok(_) => {
                *used = used.saturating_add(need_pages);
                Ok(())
            }
            Err(e) => Err(e),
        }
    }

    pub(crate) fn make_room_if_idle<C>(
        &mut self,
        flight: &SramFlightGuard,
        ctx: &mut C,
        has_room: impl Fn(&C) -> bool,
        mut release_one: impl FnMut(&mut C, CachedPackedWritingProgram),
    ) -> Result<bool, String> {
        let used = &mut self.used_command_pages;
        self.inner.make_room_if_idle(
            flight,
            &[],
            ctx,
            has_room,
            |c, old| {
                *used = used.saturating_sub(old.command_pages);
                release_one(c, old);
            },
        )
    }

    pub(crate) fn make_room_matching_if_idle<C>(
        &mut self,
        flight: &SramFlightGuard,
        matches: impl Fn(&CachedPackedWritingProgram) -> bool,
        ctx: &mut C,
        has_room: impl Fn(&C) -> bool,
        mut release_one: impl FnMut(&mut C, CachedPackedWritingProgram),
    ) -> Result<bool, String> {
        let used = &mut self.used_command_pages;
        self.inner.make_room_matching_if_idle(
            flight,
            &[],
            |_, v| matches(v),
            ctx,
            has_room,
            |c, old| {
                *used = used.saturating_sub(old.command_pages);
                release_one(c, old);
            },
        )
    }

    pub(crate) fn release_all(&mut self, mut release_one: impl FnMut(CachedPackedWritingProgram)) {
        self.used_command_pages = 0;
        self.inner.release_all(|old| release_one(old));
    }
}
