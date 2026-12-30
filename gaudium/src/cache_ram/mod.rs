//! Host-RAM tier of prefix reuse: the store (`--cache-ram`).
//!
//! Prefix reuse on the device (`engine/prefix_cache.rs`) works while the card still holds a
//! conversation. This store keeps what a later request can resume from in host memory, so a
//! conversation outlives another one in between, a switch of the model on the card and the
//! release of the card. It belongs to the server, not to an engine: an engine that is loaded
//! again finds the entries its predecessor saved, each stamped with the identity of the engine
//! that made it.
//!
//! An entry holds, for one prompt:
//! - the K/V rows of its first whole prefill tiles, one host segment per tile;
//! - the recurrent state after some of those tiles (the positions the engine kept on the
//!   device), one segment each;
//! - optionally the image of the drafter's context rings, with the first position valid in it;
//! - the prompt's tokens and image runs, by which a later prompt is compared with it.
//!
//! The store knows no device. The engine (`engine/host_tier.rs`) asks it where bytes go and
//! copies them through its transfer ring. Every decision here is the decision crate's
//! (`gaudium/decisions/src/host_cache.rs`, and the host-tier section of `gaudium/decisions/src/kv_pool.rs`): which
//! entry a prompt may resume from and where, whether a prompt continues an entry, the life of
//! an entry with its bounded commit, who leaves when the budget is full, and the byte ledger
//! (`allocated + free == budget`, the locked rules of the block pool counted in bytes).
//!
//! Memory: a segment is an anonymous mapping of its own (`hostmem::AnonMap`). The budget is
//! charged for what is mapped, and pages exist only once written. No segment is mapped without
//! a leave (`hostmem::Admitted`): the room an allocation is given ([`HostCache::make_room`])
//! is a leave for its fresh memory, asked for against what the host and the control groups of
//! the process have left at that moment. The memory an engine takes beside the store (its
//! pinned transfer ring, the buffer of its first copies) is asked for here too
//! ([`HostCache::admit_beside`]), because the store can make room for it by evicting.
//! Segments of entries that
//! leave during a save are handed to that save first (a cache that is full evicts on every
//! save, and a segment that is reused costs neither an unmap nor fresh pages: measured on the
//! Gaudi 2 host, memory that was written before takes a copy at about twice the rate of fresh
//! memory); what the save does not take goes back to the system when it ends
//! ([`HostCache::settle`]). A spare segment is taken again only by an allocation of exactly its
//! size, so it counts as memory the save has only then (`hc_spare_credit`); when the host
//! cannot give what an allocation needs, the spare segments of other sizes go back to the
//! system before anything else happens (`hc_spares_return`). Only a segment that was written
//! whole becomes a spare one: a segment a copy did not finish goes back to the system at once,
//! so a spare segment is always memory the process really has. Nothing here is pinned.

use std::collections::BTreeMap;

use crate::core::kv_pool::BlockPoolTracker;
#[cfg(test)]
use crate::engine::qwen3::prefix_cache::ImageId;
use crate::hostmem::{Admitted, AnonMap};
#[cfg(test)]
use crate::decisions::{hc_continue_pick, hc_resume_better, hc_ring_due, hc_save_need};
use crate::decisions::{
    hc_busy, hc_can_evict, hc_evict_before, hc_host_counted, hc_pins, hc_room, hc_spare_credit,
    hc_spares_return, hc_take_now, hc_tiles, hm_fresh, pc_boundary, HcRoom,
};

mod entry;
mod save;
mod shared;
mod stream;
#[cfg(test)]
mod tests;

/// Identity of the engine an entry was made by: a digest of everything that decides the bytes
/// of a row (model files, precisions, context, tile, drafter, kernels).
pub type EngineId = [u64; 2];

pub use gaudium_base::digest::digest128;

pub use entry::{states_due, Block, CacheStats, Found, ReadView, SaveTarget, SavedPrompt};
pub use shared::{resolve_budget, SharedCache, SnapshotStats};

use entry::{Entry, Seg};

/// Where a store reads what the host can give.
#[derive(Debug, Clone, Copy)]
enum HostSource {
    /// Nowhere: the budget alone bounds the store (tests of other things).
    Unasked,
    /// The system, read at every asking (`hostmem::HostMemory::read`).
    Live { budget_named: bool },
    /// A made-up host: asked with the bytes the store has mapped.
    #[cfg(test)]
    Made {
        available: fn(u64) -> u64,
        limits_known: bool,
        budget_named: bool,
    },
}

/// The store. One per server; engines reach it through [`SharedCache`].
#[derive(Debug)]
pub struct HostCache {
    /// Bytes given out and bytes free: the verified block-pool ledger, counted in bytes.
    ledger: BlockPoolTracker,
    entries: BTreeMap<u64, Entry>,
    next_id: u64,
    tick: u64,
    stats: CacheStats,
    verbose: bool,
    /// Where the store reads what the host can give this process now. Read before the store
    /// grows, and before an engine takes memory beside it.
    host: HostSource,
    /// Segments of entries that left during the copy in progress, free for it to take; emptied
    /// by [`Self::settle`]. Not charged to the budget, still the store's memory.
    spare: Vec<Seg>,
}

// SAFETY: the segments are plain host memory owned by the store; the raw pointers it hands out
// are used by the one engine thread that holds the store's lock.
unsafe impl Send for HostCache {}

impl HostCache {
    pub fn new(budget_bytes: u64, verbose: bool) -> Self {
        Self {
            ledger: BlockPoolTracker::new(budget_bytes),
            entries: BTreeMap::new(),
            next_id: 0,
            tick: 0,
            stats: CacheStats {
                budget_bytes,
                ..CacheStats::default()
            },
            verbose,
            host: HostSource::Unasked,
            spare: Vec::new(),
        }
    }

    /// A store that also asks the host what it can give before it grows: a save evicts the
    /// store's own entries first (their memory goes back to the system at once) and is refused
    /// when even that is not enough, so the store never takes memory the host does not have.
    pub fn watching_host(mut self) -> Self {
        self.host = HostSource::Live {
            budget_named: false,
        };
        self
    }

    /// The operator named this store's budget (`--cache-ram <GB>`), or did not. It matters
    /// when a limit of the process cannot be read (`hc_host_counted`).
    pub fn set_budget_named(&mut self, named: bool) {
        if let HostSource::Live { budget_named } = &mut self.host {
            *budget_named = named;
        }
    }

    fn is_budget_named(&self) -> bool {
        matches!(self.host, HostSource::Live { budget_named: true })
    }

    /// A made-up host for tests: `available` is asked with the bytes the store has mapped.
    #[cfg(test)]
    fn set_host(&mut self, available: fn(u64) -> u64) {
        self.host = HostSource::Made {
            available,
            limits_known: true,
            budget_named: false,
        };
    }

    /// One reading of the host: the bytes it has available for this process now, whether the
    /// limits of the process are established, and whether the operator named the budget. The
    /// spare segments are still mapped, so a made-up host is told of them as held.
    fn host_reading(&self) -> (u64, bool, bool) {
        match self.host {
            HostSource::Unasked => (u64::MAX, true, true),
            HostSource::Live { budget_named } => {
                let mem = crate::hostmem::HostMemory::read();
                (mem.available(), mem.limits_known(), budget_named)
            }
            #[cfg(test)]
            HostSource::Made {
                available,
                limits_known,
                budget_named,
            } => (available(self.mapped_bytes()), limits_known, budget_named),
        }
    }

    /// What the host can give this process now, as the store may count it (`hc_host_counted`:
    /// nothing under a limit that could not be read, unless the budget was named).
    /// `u64::MAX`: not asked; the budget alone bounds the store.
    fn host_now(&self) -> u64 {
        let (available, known, named) = self.host_reading();
        hc_host_counted(known, named, available)
    }

    /// Bytes the store has mapped: what its entries hold, and the spare segments of the copy
    /// in progress.
    pub fn mapped_bytes(&self) -> u64 {
        self.ledger.allocated().saturating_add(self.spare_bytes())
    }

    fn spare_bytes(&self) -> u64 {
        self.spare.iter().map(Seg::charged).sum()
    }

    /// Spare segments of exactly `charge` bytes: the ones an allocation of that size takes
    /// again.
    fn spares_of(&self, charge: u64) -> u64 {
        self.spare.iter().filter(|s| s.charged() == charge).count() as u64
    }

    /// Bytes of the spare segments an allocation of `charge` bytes cannot take again.
    fn spare_bytes_not_of(&self, charge: u64) -> u64 {
        self.spare
            .iter()
            .filter(|s| s.charged() != charge)
            .map(Seg::charged)
            .sum()
    }

    /// The spare segments an allocation of `charge` bytes cannot take again go back to the
    /// system now.
    fn return_spares_not_of(&mut self, charge: u64) {
        self.spare.retain(|s| s.charged() == charge);
    }

    /// A copy has ended: the segments it did not take go back to the system. Between copies
    /// the store's memory is what its entries hold.
    pub fn settle(&mut self) {
        self.spare.clear();
    }

    pub fn budget_bytes(&self) -> u64 {
        self.ledger.capacity()
    }

    pub fn held_bytes(&self) -> u64 {
        self.ledger.allocated()
    }

    pub fn stats(&self) -> CacheStats {
        let mut s = self.stats;
        s.budget_bytes = self.ledger.capacity();
        s.held_bytes = self.ledger.allocated();
        s.entries = self.entries.len() as u64;
        s.held_rows = self
            .entries
            .values()
            .map(|e| pc_boundary(hc_tiles(e.life), e.tile))
            .sum();
        s.held_states = self.entries.values().map(|e| e.states.len() as u64).sum();
        s
    }

    pub fn stats_mut(&mut self) -> &mut CacheStats {
        &mut self.stats
    }

    /// Whole tiles entry `id` holds complete (0: no such entry).
    pub fn tiles_of(&self, id: u64) -> u64 {
        self.entries.get(&id).map_or(0, |e| hc_tiles(e.life))
    }

    pub fn contains(&self, id: u64) -> bool {
        self.entries.contains_key(&id)
    }

    /// Bytes a segment for `bytes` is charged.
    pub fn charge_of(bytes: u64) -> u64 {
        AnonMap::mapped_len(bytes)
    }

    /// A segment for `bytes`, charged to the budget: a spare one of that size, which is memory
    /// the store already has, else a fresh mapping taken out of `leave` (the leave
    /// [`Self::make_room`] gave for this allocation; a mapping it does not cover is refused).
    fn alloc(&mut self, bytes: u64, leave: &mut Admitted) -> Option<Seg> {
        let charge = Self::charge_of(bytes);
        self.ledger.alloc(charge).ok()?;
        // a spare segment of this size first: every byte a copy reads later is written by it
        if let Some(i) = self.spare.iter().position(|s| s.charged() == charge) {
            return Some(Seg { sum: None, ..self.spare.swap_remove(i) });
        }
        match AnonMap::stored(bytes, leave) {
            Ok(map) => Some(Seg { map, sum: None }),
            Err(e) => {
                let _ = self.ledger.free_blocks(charge);
                crate::log_behind!("[cache-ram] {e}");
                None
            }
        }
    }

    /// The budget gets the segment's bytes back; the segment itself stays for the copy in
    /// progress to take ([`Self::settle`] unmaps what is left). Only for a segment that was
    /// written whole (it held rows, a state or an image of an entry): a spare segment counts as
    /// memory the process has, which is true of written pages only.
    fn release(&mut self, seg: Seg) {
        let _ = self.ledger.free_blocks(seg.charged());
        self.spare.push(seg);
    }

    /// The budget gets the segment's bytes back and the segment goes back to the system now:
    /// for a segment a copy did not finish. Some of its pages were never written, so it is not
    /// memory the process has and must not be counted as such.
    fn discard(&mut self, seg: Seg) {
        let _ = self.ledger.free_blocks(seg.charged());
        drop(seg);
    }

    fn remove(&mut self, id: u64) {
        if let Some(mut e) = self.entries.remove(&id) {
            // what a copy was still writing (the tiles past the ones the entry holds whole,
            // the piece that is pending) goes back to the system; the rest was written whole
            // and stays for the copy in progress to take
            let whole = (hc_tiles(e.life) as usize).min(e.rows.len());
            let unfinished: Vec<Seg> = e.rows.drain(whole..).chain(e.pending.take()).collect();
            let mut segs: Vec<Seg> = std::mem::take(&mut e.rows);
            segs.extend(e.states.drain(..).map(|(_, s)| s));
            segs.extend(e.ring.take().map(|r| r.seg));
            for s in segs {
                self.release(s);
            }
            for s in unfinished {
                self.discard(s);
            }
        }
    }

    /// Bytes that may leave to make room for `target`: the other entries, and its own positions it can
    /// do without.
    fn evictable(&self, target: Option<u64>) -> u64 {
        let free = |e: &&Entry| hc_can_evict(hc_pins(e.life), hc_busy(e.life), false);
        let others: u64 = self.entries.iter().filter(|(id, _)| Some(**id) != target).map(|(_, e)| e).filter(free).map(Entry::bytes).sum();
        // (what is copied into the target meanwhile is none of its kept positions yet)
        let own: u64 = target.and_then(|id| self.entries.get(&id)).filter(|e| hc_pins(e.life) == 0).map_or(0, |e| e.extras().map(|s| s.1.charged()).sum());
        others + own
    }

    /// Bytes of the positions other entries than `target` can do without.
    fn spare_states(&self, target: u64) -> u64 {
        let free = |e: &&Entry| hc_can_evict(hc_pins(e.life), hc_busy(e.life), false);
        self.entries.iter().filter(|(id, _)| **id != target).map(|(_, e)| e).filter(free).flat_map(Entry::extras).map(|s| s.1.charged()).sum()
    }

    /// Makes room for `count` segments of `seg` charged bytes each in entry `target`, or says
    /// that it cannot. What may be taken at once is the verified `hc_take_now`: the budget's
    /// free bytes, and no more than the host has available plus the spare segments of that size
    /// the allocation takes again (`hc_spare_credit`). When the host cannot give the rest, the
    /// spare segments of other sizes go back to the system first (`hc_spares_return`: they are
    /// mapped memory nothing here can use); then the positions entries can do without leave
    /// ([`Self::drop_state`]), and then the entries used least recently. A request that cannot be met
    /// even so evicts nothing. `extra`: it is for a position the target can do without, for which no
    /// entry leaves, nor any position of its own.
    ///
    /// The room comes as a leave for the fresh memory the allocation maps: what it needs
    /// beyond the spare segments it takes again (`hm_fresh`), admitted against the host figure
    /// this very answer was computed from. `None`: no room.
    fn make_room(&mut self, target: Option<u64>, seg: u64, count: u64, extra: bool) -> Option<Admitted> {
        let need = seg.saturating_mul(count);
        loop {
            let host = self.host_now();
            let reusable = hc_spare_credit(self.spares_of(seg), count, seg);
            let room = hc_room(
                need,
                hc_take_now(self.ledger.free(), host, reusable),
                target.filter(|_| extra).map_or_else(|| self.evictable(target), |id| self.spare_states(id)),
            );
            if room == HcRoom::HcFits {
                return Admitted::ask(hm_fresh(need, reusable), host);
            }
            if hc_spares_return(need, host, reusable, self.spare_bytes_not_of(seg)) {
                self.return_spares_not_of(seg);
                continue;
            }
            if room == HcRoom::HcRefuse || !(self.drop_state(target, extra, need) || !extra && self.evict_one(target, need)) {
                return None;
            }
        }
    }

    /// One kept position leaves that its conversation can do without ([`Entry::extras`]): of the entry
    /// used least recently that has one and that no copy reads or writes, the one nearest the start of
    /// the prompt. With `spare_own` none of `target`'s. `false`: there is none.
    // TODO(proof #1217): an entry with a position to resume from still has its last one
    // afterwards, and an entry that is read, or that another save writes, loses none.
    fn drop_state(&mut self, target: Option<u64>, spare_own: bool, need: u64) -> bool {
        let mut victim: Option<(u64, u64, u64)> = None;
        for (&id, e) in &self.entries {
            let may = if Some(id) == target { !spare_own && hc_pins(e.life) == 0 } else { hc_can_evict(hc_pins(e.life), hc_busy(e.life), false) };
            if !may {
                continue;
            }
            let Some(first) = e.extras().map(|s| s.0).min() else { continue };
            if victim.is_none_or(|(_, _, used)| hc_evict_before(e.used, used)) {
                victim = Some((id, first, e.used));
            }
        }
        let Some((id, tiles, _)) = victim else { return false };
        let e = self.entries.get_mut(&id).expect("entry");
        let i = e.states.iter().position(|s| s.0 == tiles).expect("state");
        let seg = e.states.remove(i).1;
        if self.verbose {
            crate::log_behind!(
                "[cache-ram] entry {id} gives up its position at row {}, {:.2} GiB (room for {:.2} GiB)",
                pc_boundary(tiles, e.tile),
                seg.charged() as f64 / (1u64 << 30) as f64,
                need as f64 / (1u64 << 30) as f64
            );
        }
        self.release(seg);
        self.stats.dropped_states += 1;
        true
    }

    /// The entry used least recently among those that may leave (never `target`, never one a
    /// copy reads or writes) leaves. `false`: there is none.
    fn evict_one(&mut self, target: Option<u64>, need: u64) -> bool {
        let mut victim: Option<(u64, u64)> = None;
        for (&id, e) in &self.entries {
            if !hc_can_evict(hc_pins(e.life), hc_busy(e.life), Some(id) == target) {
                continue;
            }
            if victim.is_none_or(|(_, used)| hc_evict_before(e.used, used)) {
                victim = Some((id, e.used));
            }
        }
        let Some((id, _)) = victim else { return false };
        if self.verbose {
            let e = &self.entries[&id];
            crate::log_behind!(
                "[cache-ram] evicted entry {id}: {} rows, {:.2} GiB (room for {:.2} GiB)",
                pc_boundary(hc_tiles(e.life), e.tile),
                e.bytes() as f64 / (1u64 << 30) as f64,
                need as f64 / (1u64 << 30) as f64
            );
        }
        self.remove(id);
        self.stats.evictions += 1;
        true
    }

    /// Leave for `need` bytes of host memory beside the store's own segments, for `what` (an
    /// engine's pinned transfer ring, the buffer of its first copies): asked for against what
    /// the host has available now. When that is short, the entries used least recently leave
    /// first, as for a save, and their memory goes back to the system at once; what cannot be
    /// had even with every entry gone is refused with the numbers, and nothing leaves for it
    /// (the verified `hc_room`, then `hm_admit`).
    pub fn admit_beside(&mut self, what: &str, need: u64) -> Result<Admitted, String> {
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        loop {
            // one reading for both figures: what is available, and what the entries would
            // give back, which counts only where the reading itself does
            let (available, known, named) = self.host_reading();
            let host = hc_host_counted(known, named, available);
            let evictable = hc_host_counted(known, named, self.evictable(None));
            let refused = |host: u64| {
                format!(
                    "{what} needs {:.2} GiB of host memory, and {:.2} GiB are available now{}",
                    gib(need),
                    gib(host),
                    match evictable {
                        0 => String::new(),
                        b => format!(" (the cache could give back {:.2} GiB)", gib(b)),
                    }
                )
            };
            match hc_room(need, host, evictable) {
                HcRoom::HcFits => return Admitted::ask(need, host).ok_or_else(|| refused(host)),
                HcRoom::HcRefuse => return Err(refused(host)),
                HcRoom::HcEvict => {
                    if !self.drop_state(None, false, need) && !self.evict_one(None, need) {
                        return Err(refused(host));
                    }
                    // the segments go back to the system before the host is asked again
                    self.settle();
                }
            }
        }
    }
}
