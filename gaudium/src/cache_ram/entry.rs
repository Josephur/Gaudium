//! Host-RAM cache entry structures, segment records, public descriptor/view types, and
//! kept-state selection (`states_due`).

use crate::engine::qwen3::prefix_cache::ImageId;
use crate::hostmem::AnonMap;
use crate::verified::{hc_state_due, hc_state_leaves_first, hc_state_wanted, HcEntry};

use super::EngineId;

/// One host segment.
#[derive(Debug)]
pub(super) struct Seg {
    pub(super) map: AnonMap,
    /// Checksum of what was copied here, taken before it was written (`None`: not known).
    pub(super) sum: Option<u64>,
}

impl Seg {
    pub(super) fn charged(&self) -> u64 {
        self.map.len() as u64
    }
}

#[derive(Debug)]
pub(super) struct RingImage {
    pub(super) seg: Seg,
    /// First position whose row in the image is that position's.
    pub(super) from: u64,
    /// Whole tiles the entry held when the image was taken: it holds the prompt's rows up to
    /// there, and serves no resume point past them.
    pub(super) tiles: u64,
}

#[derive(Debug)]
pub(super) struct Entry {
    pub(super) engine: EngineId,
    pub(super) life: HcEntry,
    pub(super) tile: u64,
    /// The prompt the rows belong to (the whole prompt held when the entry was last saved).
    pub(super) tokens: Vec<i32>,
    pub(super) images: Vec<ImageId>,
    /// K/V rows of tile `t` at index `t`; `hc_tiles(life)` of them are complete, a write in
    /// flight has appended more.
    pub(super) rows: Vec<Seg>,
    /// `(whole tiles, state)`, ascending.
    pub(super) states: Vec<(u64, Seg)>,
    /// Where the turn before the last one ended: the last position the entry held when a longer prompt
    /// was saved into it (0: there was none).
    pub(super) turn: u64,
    pub(super) ring: Option<RingImage>,
    /// A state or ring image a write in flight fills.
    pub(super) pending: Option<Seg>,
    /// Tick of the last save or restore.
    pub(super) used: u64,
    /// A prompt that is not whole yet: only the thread that reads its file writes to it, or the lane that
    /// saves it behind a request ([`super::HostCache::fill`]).
    pub(super) incoming: bool,
}

impl Entry {
    /// The kept positions that leave when room is needed, before any conversation does: all but the last
    /// one, which the next turn goes on from, and the one behind the turn before, which a changed last
    /// question goes on from.
    // TODO(rusty-bends-overhaul): the last position of an entry is never among them.
    pub(super) fn extras(&self) -> impl Iterator<Item = &(u64, Seg)> {
        let last = self.states.last().map_or(0, |s| s.0);
        self.states
            .iter()
            .filter(move |s| s.0 != last && s.0 != self.turn)
    }

    pub(super) fn bytes(&self) -> u64 {
        self.rows.iter().map(Seg::charged).sum::<u64>()
            + self.states.iter().map(|(_, s)| s.charged()).sum::<u64>()
            + self.ring.as_ref().map_or(0, |r| r.seg.charged())
            + self.pending.as_ref().map_or(0, Seg::charged)
    }
}

/// Counters of the store since the server started, and its state now.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CacheStats {
    pub budget_bytes: u64,
    pub held_bytes: u64,
    pub entries: u64,
    /// Prompt rows whose K/V rows the entries hold.
    pub held_rows: u64,
    /// Kept positions (recurrent states) the entries hold.
    pub held_states: u64,
    pub saves: u64,
    pub save_bytes: u64,
    pub save_s: f64,
    pub restores: u64,
    pub restore_bytes: u64,
    pub restore_s: f64,
    pub evictions: u64,
    /// Kept positions given up in entries that stayed: for room, or because the card needed their place
    /// before they were copied.
    pub dropped_states: u64,
    /// Saves that found no room even with every other entry gone.
    pub refused: u64,
    /// Saves a waiting request cut short (they go on after it).
    pub yielded: u64,
    /// Copies a request had waited for as long as reading their rows takes, and then no longer: those of
    /// another prompt to host memory (it is read again when it comes back), and those of its own prompt to
    /// the card (it read that prompt itself).
    pub late_saves: u64,
    pub late_restores: u64,
}

/// Where a prompt can resume from host memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Found {
    pub entry: u64,
    /// The kept state to resume from: after this many whole tiles, at this row position.
    pub tiles: u64,
    pub pos: u64,
    /// Common token prefix with the entry's prompt, and what is left of it at the first image
    /// that differs.
    pub lcp: u64,
    pub cap: u64,
}

/// The entry a save writes into.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaveTarget {
    pub entry: u64,
    /// Whole tiles the entry already holds for the prompt being saved.
    pub have_tiles: u64,
    /// Kept positions (whole tiles) it already holds the state of.
    pub have_states: Vec<u64>,
}

/// A prompt an entry holds, as a file could ([`super::HostCache::saved_prompts`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SavedPrompt {
    pub entry: u64,
    pub tokens: Vec<i32>,
    pub images: Vec<ImageId>,
    /// Whole tiles before each of its kept positions, ascending.
    pub states: Vec<u64>,
}

/// Memory of the store that no entry holds yet ([`super::HostCache::take_block`]).
#[derive(Debug)]
pub struct Block {
    pub(super) seg: Seg,
    pub(super) bytes: usize,
}

impl Block {
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: the mapping has at least `bytes` bytes (zero or written before), and is this
        // block's alone.
        unsafe { std::slice::from_raw_parts_mut(self.seg.map.as_mut_ptr(), self.bytes) }
    }
}

// SAFETY: a private mapping with one owner.
unsafe impl Send for Block {}

/// What a restore reads: host pointers, valid until [`super::HostCache::end_read`].
#[derive(Debug, Clone)]
pub struct ReadView {
    /// K/V rows of tile `t` at index `t` (the first `tiles` of the entry).
    pub rows: Vec<*const u8>,
    pub state: *const u8,
    /// The checksums the rows, the state and the ring image were saved with.
    pub row_sums: Vec<Option<u64>>,
    pub state_sum: Option<u64>,
    pub ring_sum: Option<u64>,
    /// The drafter ring image and its first valid position.
    pub ring: Option<(*const u8, u64)>,
    pub tokens: Vec<i32>,
    pub images: Vec<ImageId>,
}

/// Of the kept positions `kept` of a save into an entry that holds the states `have` and rows up
/// to `entry_tiles` whole tiles and keeps at most `cap` positions: the ones whose state the save
/// copies and is charged for (the verified `hc_state_due`). The entry lacks them, its rows reach
/// them, and they are among the `cap` positions furthest into the prompt of everything the entry
/// would then hold; a state that would leave again at the end of the same save is not copied.
pub fn states_due(have: &[u64], kept: &[u64], entry_tiles: u64, cap: u64) -> Vec<u64> {
    // every position the entry would hold if the save copied all it could
    let mut all: Vec<u64> = have.to_vec();
    for &k in kept {
        if hc_state_wanted(all.contains(&k), k, entry_tiles) {
            all.push(k);
        }
    }
    kept.iter()
        .copied()
        .filter(|&k| {
            // positions that leave after this one (`hc_state_leaves_first`, the order of the trim)
            let above = all.iter().filter(|&&u| hc_state_leaves_first(k, u)).count() as u64;
            hc_state_due(have.contains(&k), k, entry_tiles, above, cap)
        })
        .collect()
}
