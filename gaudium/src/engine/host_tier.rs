//! Host-RAM tier of prefix reuse, engine side: what is copied between the device and the store
//! (`cache_ram.rs`), and when.
//!
//! Written once for every engine that resumes prefills from kept positions: an engine describes
//! what its lanes hold ([`LaneLayout`]) and gets a share of the tier per lane from [`build`]. It
//! is a child module of `engine::qwen3` (declared there with `#[path]`), whose own glue is at
//! the end of the file; the Qwen4 engine's is `engine/qwen4/host.rs`.
//!
//! The device tier (`prefix_cache.rs`) resumes a prefill from state the card still holds. This
//! tier keeps a copy of that state in host memory and puts it back when the card has lost it:
//! after another conversation, after another model, after the release of the card. A restore
//! ends with the device and its table in the state they had when the entry was saved (cut to
//! the position the request resumes from), and the request then runs as a device hit: the same
//! tiles, on the same rows, from the same state. Nothing here computes a row.
//!
//! What one saved prefix is, on this card and this engine:
//! - **K/V rows** of the prompt's whole prefill tiles up to its last kept position. They are
//!   positional and lie in every attention layer's caches, chunk by chunk and head by head;
//!   a tile's rows are one host segment, laid out as the device ranges follow each other. Caches
//!   whose rows differ in size (packed codes beside their steps) follow one another in it
//!   ([`RowSet`]).
//! - **The recurrent state** at the kept positions the device holds (a slot each).
//! - **The drafter's context rings**, whole, with the first position valid in them: a drafter
//!   only proposes tokens, so they cannot change the output, but without them a restored turn
//!   would draft from the rows of its own short tail alone.
//!
//! When it is saved: after the response, while no request waits for the card (the server calls
//! the engine's `idle_work`); a save gives way to a request that arrives and goes on after
//! it. A request that is about to overwrite kept positions that are not saved yet copies them
//! out first, and so does the release of the card. A conversation's next turn extends its
//! entry: only the new tiles, the new positions and the rings are copied.
//!
//! When it is restored: when an entry offers a later resume point than the device does and
//! copying is faster than prefilling the rows in between, by the engine's own measured rates
//! (`hc_copy_wins`). Device tiles that still equal the entry's (nothing wrote them since the
//! last copy) are not copied again.
//!
//! Every decision is the verified core's (`verified/host_cache.bend`, the host-tier section of
//! `verified/kv_pool.bend`); the copies go through the transfer ring (`synapse/xfer.rs`).

use std::collections::BTreeMap as Map;
use std::sync::Arc;

use super::prefix_cache::{ImageId, PrefixCache};
use super::*;
use save_behind::Behind;
pub(crate) use save_behind::{Goal, Share};
use crate::cache_ram::{digest128, EngineId, HostCache, SharedCache};
use crate::synapse::xfer::{Piece, XferRing, XferStats};
use crate::verified::{
    hc_cache_span, hc_cache_tiles, hc_calibrate_bytes, hc_clean_hi, hc_clean_join_hi,
    hc_clean_join_lo, hc_clean_lo, hc_copy_wins, hc_layout, hc_loses_unsaved, hc_must_flush,
    hc_new_tiles, hc_piece_dev_off, hc_piece_host_off, hc_piece_inside, hc_piece_len,
    hc_pieces_per_tile, hc_range_end, hc_range_inside, hc_restore_bytes, hc_ring_due,
    hc_ring_floor, hc_ring_restore, hc_rows_added, hc_rows_complete, hc_save_ok, hc_saved_whole,
    hc_tile_bytes, hc_tile_chunk, hc_tile_clean, hc_tile_copied, hc_tile_slot, hc_tiles_fill_chunk,
    pk_offer,
    hc_tiles_per_chunk, hc_written_hi, hc_written_lo, pc_boundary, pc_request_may_reuse, HcLayout,
};

#[path = "save_behind.rs"]
mod save_behind;

/// Tiles whose rows one copy call takes (a waiting request is noticed between ring buffers
/// inside a call; rows are committed tile by tile either way).
const ROUND_TILES: u64 = 64;
/// A prompt read once is saved on the next request's time when what that waits for takes at most the
/// `1 / QUICK_SAVE`th part of reading it again.
const QUICK_SAVE: u128 = 6;

/// A request waits for the save of older positions, whose slots it would write to, for the
/// `1 / QUICK_STATES`th part of its reading at most. The others stay on the card until it is idle, and the
/// request keeps fewer positions of its own.
const QUICK_STATES: u128 = 100;
/// Prompts that left the card unsaved and are remembered, for the case that they come back.
const LOST: usize = 32;
/// A copy below this does not update a measured rate (its fixed costs would dominate).
const RATE_MIN_BYTES: u64 = 32 * 1024 * 1024;
/// The bytes of earlier copies a measured rate stands for at most: a copy of as many counts as much as they do.
const RATE_WEIGHT: u64 = 1 << 30;
/// Rows a step of other lanes writes at most to one that waits, from the row behind its held ones on.
const PARKED_ROWS: u64 = 64;
/// Bytes the rates are first measured with, when the engine is loaded.
const CALIBRATE_BYTES: u64 = 128 * 1024 * 1024;

/// Host bytes the first copies of a loaded engine take at most (the buffer of
/// [`HostTier::calibrate`], mapped and freed again at each load): part of what a server plans
/// beside its store.
pub fn first_copies_bytes() -> u64 {
    crate::hostmem::AnonMap::mapped_len(CALIBRATE_BYTES)
}
/// Rows of a BF16 K/V block: the engine writes cache rows in blocks of this many, so a tile
/// whose rows are to be one range per head is a whole number of them. A cache of another dtype
/// has its own block (`kv_vperm_rows`, [`RowLayout::with_block`]).
const KV_BLOCK_ROWS: u64 = 128;

/// Why an engine that resumes no prefill has no tier.
pub(crate) const NO_REUSE: &str =
    "it keeps no position to resume a prefill from (prefix reuse is off)";

/// How long the card is left idle after a response before the save starts: a request that
/// arrives inside it (a client that answers a tool call at once) never waits for a copy.
/// Tuning, not a rule: the save is correct at any value.
pub const IDLE_GRACE: std::time::Duration = std::time::Duration::from_millis(30);

pub use crate::engine::shared::tier_report::{Rates, Tier, TierFacts, TierReport};

/// What one save did.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SaveReport {
    pub bytes: u64,
    pub ms: f64,
    /// Thread time of its checksums, beside the transfers.
    pub sum_ms: f64,
    /// Everything the device held is in host memory now.
    pub complete: bool,
    /// A waiting request cut it short.
    pub yielded: bool,
}

/// Whether a slice of `most` bytes that copied `done` leaves the next `piece` to the next slice.
// TODO(rusty-bends-overhaul): never for the first piece of a slice, and never without a limit.
fn over(done: u64, piece: u64, most: u64) -> bool {
    done > 0 && done.saturating_add(piece) > most
}

/// The rate `old`, which stands for so many bytes, and the one `new` was copied at, as one.
// TODO(rusty-bends-overhaul): it lies between the two, and stands for RATE_WEIGHT bytes at most.
fn rate_with(old: (u64, u64), new: (u64, u64)) -> (u64, u64) {
    // (so that no product or sum overflows, whatever the clock says)
    let (old, new) = ((old.0, old.1.min(RATE_WEIGHT)), (new.0, new.1.min(1 << 40)));
    let n = u128::from(old.1) + u128::from(new.1);
    if old.0 == 0 || n == 0 {
        return (new.0, new.1.min(RATE_WEIGHT));
    }
    let sum = u128::from(old.0) * u128::from(old.1) + u128::from(new.0) * u128::from(new.1);
    ((sum / n) as u64, n.min(u128::from(RATE_WEIGHT)) as u64)
}

/// `true`: copying `bytes` out takes at most `1 / part` of the time reading `rows` again takes, with both
/// rates known.
// TODO(rusty-bends-overhaul): never `true` for more bytes or fewer rows where it is `false`.
fn copies_within(part: u128, bytes: u64, rows: u64, rates: &Rates) -> bool {
    let (save, read) = (u128::from(bytes) * u128::from(rates.prefill_rows), u128::from(rows) * u128::from(rates.to_host));
    rates.to_host > 0 && rates.prefill_rows > 0 && save.saturating_mul(part) <= read
}

/// [`copies_within`] for a prompt read once.
fn quick_save(bytes: u64, rows: u64, rates: &Rates) -> bool {
    copies_within(QUICK_SAVE, bytes, rows, rates)
}

/// The first half of a prompt that left the card without being saved: its ids and their digest. (Not all
/// of it: the end of a prompt is often written differently in its next turn.)
#[derive(Clone, Copy, PartialEq, Eq)]
struct Lost {
    ids: usize,
    digest: u64,
}

/// The digest of the first `n` ids, for each `n` of `at` that `ids` reach.
fn digests(ids: &[i32], at: &[usize]) -> Vec<(usize, u64)> {
    let most = at.iter().copied().filter(|&n| n <= ids.len()).max().unwrap_or(0);
    let (mut digest, mut out) = (0u64, Vec::new());
    for (i, id) in ids[..most].iter().enumerate() {
        digest = mix64(digest ^ u64::from(*id as u32)).wrapping_add(i as u64);
        if at.contains(&(i + 1)) {
            out.push((i + 1, digest));
        }
    }
    out
}

/// One checksum for each piece a copy moved, in order, of the bytes as they came from the card
/// (to host) or as they went to it (to the device): the same for the same bytes, however a copy
/// cuts them. Empty: the copier takes none, and what it saves is not checked.
pub type Sums = Vec<u64>;

/// The checksum of a block of the store, which `pieces` pieces fill, from theirs at `from` on.
// TODO(rusty-bends-overhaul): blocks that differ in the checksum of one piece differ in theirs.
pub(crate) fn block_sum(sums: &[u64], from: usize, pieces: usize) -> Option<u64> {
    let own = sums.get(from..from + pieces)?;
    Some(own.iter().fold(pieces as u64, |all, &s| mix64(all ^ s)))
}

/// A bijection of 64 bits that spreads each of them over all.
pub(crate) fn mix64(x: u64) -> u64 {
    let x = (x ^ (x >> 30)).wrapping_add(0x9E37_79B9_7F4A_7C15).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// The checksum of a run of bytes: eight sums side by side, each over every eighth word. A copy of
/// gigabytes sums all it moves, so this runs at the speed of the memory, several times that of one
/// CRC-32C after another.
// TODO(rusty-bends-overhaul): every step is a bijection of the sum and of the word, so bytes that
// differ within one word never have the same checksum.
pub(crate) fn bytes_sum(data: &[u8]) -> u64 {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
    let step = |h: &mut u64, w: &[u8; 8]| *h = (*h ^ u64::from_le_bytes(*w)).wrapping_mul(K).rotate_left(29);
    let mut sums: [u64; 8] = std::array::from_fn(|i| K.wrapping_mul(i as u64 + 1));
    let (blocks, rest) = data.as_chunks::<64>();
    for b in blocks {
        let words = b.as_chunks::<8>().0;
        for i in 0..8 {
            step(&mut sums[i], &words[i]);
        }
    }
    let mut last = [0; 64];
    last[..rest.len()].copy_from_slice(rest);
    sums.iter_mut().zip(last.as_chunks::<8>().0).for_each(|(h, w)| step(h, w));
    sums.iter().fold(mix64(data.len() as u64), |all, &h| mix64(all ^ h))
}

/// The device side of a copy (the transfer ring on the card; a plain memory copy in tests).
pub trait Copier {
    /// Device to host. `stop` is asked between ring buffers; returns the pieces complete.
    fn to_host(
        &mut self,
        pieces: &[Piece],
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<(usize, XferStats, Sums), String>;
    /// Host to device; whether all of it is there. `stop` is asked between transfers, and one it cuts short
    /// leaves any part of the pieces written, but no transfer running: nothing of it is written later.
    fn to_device(&mut self, pieces: &[Piece], stop: &mut dyn FnMut() -> bool) -> Result<(bool, XferStats, Sums), String>;
}

/// The transfer ring of a loaded engine as a [`Copier`].
pub(crate) struct RingCopier<'a> {
    pub ring: &'a mut XferRing,
    pub dev: &'a HpuDevice,
}

impl Copier for RingCopier<'_> {
    fn to_host(
        &mut self,
        pieces: &[Piece],
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<(usize, XferStats, Sums), String> {
        // a save reads rows the compute stream wrote: nothing may still be queued on it
        // SAFETY: the stream belongs to `dev`.
        unsafe { self.dev.sync_stream(self.dev.compute_stream()) }
            .map_err(|e| format!("host tier: sync before a save: {e}"))?;
        // SAFETY: the pieces come from `HostTier`: host ranges inside live segments of the
        // store (held under its lock), device ranges inside this engine's planned buffers,
        // which no launch writes between requests.
        unsafe { self.ring.d2h(self.dev, pieces, stop) }
            .map(|(done, st)| (done, st, Sums::new()))
            .map_err(|e| format!("host tier: copy to host: {e}"))
    }

    // (one call of the ring: it is not cut short)
    fn to_device(&mut self, pieces: &[Piece], _: &mut dyn FnMut() -> bool) -> Result<(bool, XferStats, Sums), String> {
        // SAFETY: as above; nothing reads the device ranges until the request's prefill, which
        // is enqueued after this returns.
        unsafe { self.ring.h2d(self.dev, pieces) }
            .map(|st| (true, st, Sums::new()))
            .map_err(|e| format!("host tier: copy to the device: {e}"))
    }
}

/// Where the K/V rows of a prompt lie on the device: every attention layer's key and value
/// cache is `chunks` chunks of `chunk_rows` rows, and inside a chunk each of `heads` heads
/// holds its rows one after the other (`row_bytes` each). Every size and offset of it is the
/// verified core's (`verified/host_cache.bend`, section 16); this type holds the numbers and
/// adds the offsets to addresses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowLayout {
    /// Device address of each cache, in name order.
    pub caches: Vec<u64>,
    pub chunks: u64,
    pub chunk_rows: u64,
    /// Tiles of one chunk (`hc_tiles_per_chunk`); they fill it exactly.
    pub tiles_per_chunk: u64,
    pub heads: u64,
    pub row_bytes: u64,
    pub tile: u64,
    /// Where row 0 of each cache and head is, when it is not at the start of its cache.
    apart: Vec<u64>,
}

impl RowLayout {
    /// The layout of BF16 caches of `cache_bytes` each ([`Self::with_block`] with the BF16 block).
    pub fn new(
        caches: Vec<u64>,
        cache_bytes: u64,
        chunks: u64,
        chunk_rows: u64,
        heads: u64,
        row_bytes: u64,
        tile: u64,
    ) -> Result<Self, String> {
        Self::with_block(caches, cache_bytes, chunks, chunk_rows, heads, row_bytes, tile, KV_BLOCK_ROWS)
    }

    /// The layout of caches of `cache_bytes` each whose V rows are permuted in blocks of `block`
    /// rows. An error says why this engine's caches cannot be copied tile by tile.
    #[allow(clippy::too_many_arguments)]
    pub fn with_block(
        caches: Vec<u64>,
        cache_bytes: u64,
        chunks: u64,
        chunk_rows: u64,
        heads: u64,
        row_bytes: u64,
        tile: u64,
        block: u64,
    ) -> Result<Self, String> {
        // whether these caches can be copied tile by tile is the verified `hc_layout`'s decision
        match hc_layout(
            caches.len() as u64,
            chunks,
            chunk_rows,
            heads,
            row_bytes,
            tile,
            block,
            cache_bytes,
        ) {
            HcLayout::HcLayoutOk => {}
            HcLayout::HcLayoutEmpty => return Err("no K/V caches to copy".into()),
            HcLayout::HcLayoutTile => {
                return Err(format!(
                    "a prefill tile of {tile} rows does not divide a K/V chunk of {chunk_rows} rows into whole {block}-row blocks"
                ))
            }
            HcLayout::HcLayoutSize => {
                return Err(format!(
                    "a K/V cache of {cache_bytes} bytes is not {chunks} chunks x {heads} heads x {chunk_rows} rows x {row_bytes} bytes"
                ))
            }
        }
        // The offsets of a piece count whole tiles of a chunk, so the tiles must fill a chunk
        // exactly (a tile that divides the chunk does); the laws that keep every piece inside
        // its cache are stated for such chunks.
        let tiles_per_chunk = hc_tiles_per_chunk(chunk_rows, tile);
        if !hc_tiles_fill_chunk(tiles_per_chunk, tile, chunk_rows) {
            return Err(format!(
                "{tiles_per_chunk} tiles of {tile} rows do not fill a K/V chunk of {chunk_rows} rows"
            ));
        }
        Ok(Self {
            caches,
            chunks,
            chunk_rows,
            tiles_per_chunk,
            heads,
            row_bytes,
            tile,
            apart: Vec::new(),
        })
    }

    /// The same rows, but row 0 of every cache and head is at `apart` (per cache, per head): an
    /// engine that uses the row at the start of a cache for something else keeps it there.
    pub fn with_first_row(self, apart: Vec<u64>) -> Result<Self, String> {
        let heads = self.caches.len() as u64 * self.heads;
        if apart.len() as u64 != heads || self.tile < 2 {
            return Err(format!("{} places for the first row of {heads} heads", apart.len()));
        }
        Ok(Self { apart, ..self })
    }

    /// Host bytes of one tile's rows.
    pub fn tile_bytes(&self) -> u64 {
        hc_tile_bytes(
            self.caches.len() as u64,
            self.heads,
            self.tile,
            self.row_bytes,
        )
    }

    /// Device ranges of one tile: one per cache and head (two, its first row and the others, when
    /// the first row of the caches lies apart).
    pub fn pieces_per_tile(&self) -> usize {
        hc_pieces_per_tile(self.caches.len() as u64, self.heads) as usize * if self.apart.is_empty() { 1 } else { 2 }
    }

    /// Tiles the caches hold.
    pub fn tiles(&self) -> u64 {
        hc_cache_tiles(self.chunks, self.tiles_per_chunk)
    }

    /// Bytes of one cache.
    pub fn cache_bytes(&self) -> u64 {
        hc_cache_span(
            self.chunks,
            self.heads,
            self.tiles_per_chunk,
            self.tile,
            self.row_bytes,
        )
    }

    /// The device ranges `(address, bytes)` of tile `t`: per cache, per head, the tile's rows of
    /// that head. Where a range starts in its cache and how long it is are `hc_piece_dev_off` and
    /// `hc_piece_len`; a range is used only when `hc_piece_inside` says that the place is the
    /// tile's and one the layout has (its laws then keep the range inside the cache). An error
    /// names a tile the caches have no place for.
    pub(crate) fn tile_ranges(&self, t: u64) -> Result<Vec<(u64, u64)>, String> {
        let (chunk, slot) = (
            hc_tile_chunk(t, self.tiles_per_chunk),
            hc_tile_slot(t, self.tiles_per_chunk),
        );
        let caches = self.caches.len() as u64;
        let len = hc_piece_len(self.tile, self.row_bytes);
        let mut out = Vec::with_capacity(self.pieces_per_tile());
        for (cache, &addr) in self.caches.iter().enumerate() {
            for head in 0..self.heads {
                if !hc_piece_inside(
                    t,
                    chunk,
                    self.chunks,
                    slot,
                    self.tiles_per_chunk,
                    head,
                    self.heads,
                    cache as u64,
                    caches,
                ) {
                    return Err(format!(
                        "host tier: the K/V caches have no place for tile {t} ({} chunks of {} tiles)",
                        self.chunks, self.tiles_per_chunk
                    ));
                }
                let dev_off = hc_piece_dev_off(
                    chunk,
                    slot,
                    head,
                    self.heads,
                    self.tiles_per_chunk,
                    self.tile,
                    self.row_bytes,
                );
                let Some(&apart) = self.apart.get(cache * self.heads as usize + head as usize) else {
                    out.push((addr + dev_off, len));
                    continue;
                };
                // TODO(rusty-bends-overhaul): row 0 alone moves to its own place, and the two
                // ranges are the bytes of the one they stand for, in its order.
                out.push((if t == 0 { apart } else { addr + dev_off }, self.row_bytes));
                out.push((addr + dev_off + self.row_bytes, len - self.row_bytes));
            }
        }
        Ok(out)
    }

    /// Appends the pieces of tile `t`, whose rows live at `host`: per cache, per head, the
    /// tile's rows of that head ([`Self::tile_ranges`]), and where the piece lies in the tile's
    /// segment (`hc_piece_host_off`). An error names a tile the caches have no place for;
    /// nothing was appended for it.
    pub(crate) fn tile_pieces(
        &self,
        t: u64,
        host: *mut u8,
        out: &mut Vec<Piece>,
    ) -> Result<(), String> {
        let ranges = self.tile_ranges(t)?;
        let each = if self.apart.is_empty() { 1 } else { 2 };
        let mut pieces = Vec::with_capacity(ranges.len());
        let mut at = ranges.chunks_exact(each);
        for cache in 0..self.caches.len() as u64 {
            for head in 0..self.heads {
                let Some(own) = at.next() else {
                    return Err(format!("host tier: tile {t} has fewer ranges than pieces"));
                };
                let mut host_off =
                    hc_piece_host_off(cache, head, self.heads, self.tile, self.row_bytes);
                for &(dev, len) in own {
                    pieces.push(Piece {
                        dev,
                        // SAFETY: `host_off + len <= tile_bytes()`, the size of the tile's segment
                        // (`hc_piece_within_segment`; the ranges of a piece fill it in order).
                        host: unsafe { host.add(host_off as usize) },
                        len: len as usize,
                    });
                    host_off += len;
                }
            }
        }
        out.extend(pieces);
        Ok(())
    }
}

/// Where the rows of a prompt lie when its caches differ in the size of a row: one layout per
/// size. A tile's host segment holds the tile's rows of each part, one part behind the other.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowSet {
    parts: Vec<RowLayout>,
}

impl From<RowLayout> for RowSet {
    fn from(rows: RowLayout) -> Self {
        Self { parts: vec![rows] }
    }
}

impl RowSet {
    /// An error says why these caches cannot be copied tile by tile.
    pub fn new(parts: Vec<RowLayout>) -> Result<Self, String> {
        let Some(tile) = parts.first().map(|p| p.tile) else {
            return Err("no K/V caches to copy".into());
        };
        match parts.iter().find(|p| p.tile != tile) {
            Some(p) => Err(format!("its caches are tiled in {tile} and in {} rows", p.tile)),
            None => Ok(Self { parts }),
        }
    }

    pub fn tile(&self) -> u64 {
        self.parts[0].tile
    }

    /// Host bytes of one tile's rows.
    pub fn tile_bytes(&self) -> u64 {
        self.parts.iter().map(RowLayout::tile_bytes).sum()
    }

    /// Device ranges of one tile.
    pub fn pieces_per_tile(&self) -> usize {
        self.parts.iter().map(RowLayout::pieces_per_tile).sum()
    }

    /// Tiles every cache has a place for.
    pub fn tiles(&self) -> u64 {
        self.parts.iter().map(RowLayout::tiles).min().unwrap_or(0)
    }

    /// The device ranges `(address, bytes)` of tile `t` in every cache, in the order of the parts.
    /// An error names a tile some cache has no place for.
    #[cfg(test)]
    pub(crate) fn tile_ranges(&self, t: u64) -> Result<Vec<(u64, u64)>, String> {
        let mut out = Vec::with_capacity(self.pieces_per_tile());
        for p in &self.parts {
            out.extend(p.tile_ranges(t)?);
        }
        Ok(out)
    }

    /// The bytes of the pieces of a tile, in the order [`Self::tile_pieces`] lays them in its segment.
    pub(crate) fn piece_bytes(&self) -> Vec<usize> {
        let of = |p: &RowLayout| {
            let len = hc_piece_len(p.tile, p.row_bytes) as usize;
            let row = p.row_bytes as usize;
            let own = if p.apart.is_empty() { vec![len] } else { vec![row, len - row] };
            std::iter::repeat_n(own, p.caches.len() * p.heads as usize).flatten().collect::<Vec<_>>()
        };
        self.parts.iter().flat_map(of).collect()
    }

    /// Of each run of rows in a tile's segment, one cache's and head's after another, the bytes of a
    /// row.
    pub(crate) fn runs(&self) -> Vec<usize> {
        let of = |p: &RowLayout| std::iter::repeat_n(p.row_bytes as usize, p.caches.len() * p.heads as usize);
        self.parts.iter().flat_map(of).collect()
    }

    /// Address and bytes of one of the caches.
    fn a_cache(&self) -> (u64, u64) {
        let p = &self.parts[0];
        (p.caches[0], p.cache_bytes())
    }

    /// Appends the pieces of tile `t`, whose segment of [`Self::tile_bytes`] is at `host`. An
    /// error names a tile some cache has no place for; nothing was appended for it.
    // TODO(rusty-bends-overhaul): the parts' pieces fill the segment, each byte once: part `i`
    // writes `[sum of the parts before it, + its tile_bytes)`, which its own laws fill.
    pub(crate) fn tile_pieces(
        &self,
        t: u64,
        host: *mut u8,
        out: &mut Vec<Piece>,
    ) -> Result<(), String> {
        let from = out.len();
        let mut off = 0u64;
        for p in &self.parts {
            // SAFETY: `off + p.tile_bytes() <= self.tile_bytes()`, the size of the segment.
            if let Err(e) = p.tile_pieces(t, unsafe { host.add(off as usize) }, out) {
                out.truncate(from);
                return Err(e);
            }
            off += p.tile_bytes();
        }
        Ok(())
    }
}

/// A slice of a restore: the tiles `tiles` of an entry, beside those `was` that the device has of it.
struct Back {
    found: crate::cache_ram::Found,
    was: (u64, u64),
    tiles: std::ops::Range<u64>,
}

/// Whether a block, the pieces `from..from + n` of a copy, is what was saved, as far as both sums are known.
fn same_sum(saved: Option<u64>, sums: &Sums, from: usize, n: usize) -> bool {
    let now = block_sum(sums, from, n);
    saved.is_none() || now.is_none() || saved == now
}

/// Bytes of device ranges `ranges` (`(address, bytes)`) laid one after the other.
pub(crate) fn ranges_bytes(ranges: &[(u64, u64)]) -> u64 {
    ranges
        .iter()
        .fold(0, |end, &(_, bytes)| hc_range_end(end, bytes))
}

/// The most bytes of one piece of a state or of drafter rings, so that a copy of a large one ends soon after
/// it is asked to and goes on where it was.
#[cfg(not(test))]
const PIECE: u64 = 8 << 20;
#[cfg(test)]
const PIECE: u64 = 1 << 10;

/// The device ranges `ranges` in parts of [`PIECE`] at most. The checksum of a block is that of its pieces,
/// so all that copy or check a state take the ranges as they come from here.
// TODO(rusty-bends-overhaul): the parts are the same bytes in the same order.
pub(crate) fn in_pieces(ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let parts = |&(at, bytes): &(u64, u64)| (0..bytes.div_ceil(PIECE)).map(move |i| (at + i * PIECE, PIECE.min(bytes - i * PIECE)));
    ranges.iter().flat_map(parts).collect()
}

/// The pieces of device ranges `ranges` (`(address, bytes)`), whose bytes follow each other at
/// `host` in a segment of `seg_bytes` (`hc_range_end`). A range that would end past the
/// segment is an error (`hc_range_inside`), and no piece is returned.
pub(crate) fn range_pieces(
    ranges: &[(u64, u64)],
    host: *mut u8,
    seg_bytes: u64,
) -> Result<Vec<Piece>, String> {
    let mut off = 0u64;
    let mut out = Vec::with_capacity(ranges.len());
    for &(dev, bytes) in ranges {
        if !hc_range_inside(off, bytes, seg_bytes) {
            return Err(format!(
                "host tier: a device range of {bytes} bytes at offset {off} ends past its segment of {seg_bytes} bytes"
            ));
        }
        out.push(Piece {
            dev,
            // SAFETY: `off + bytes <= seg_bytes`, checked above.
            host: unsafe { host.add(off as usize) },
            len: bytes as usize,
        });
        off = hc_range_end(off, bytes);
    }
    Ok(out)
}

/// The tier of one loaded engine.
pub struct HostTier {
    cache: Arc<SharedCache>,
    id: EngineId,
    rows: RowSet,
    /// Device ranges of each kept-position slot (the state buffers of every recurrent layer).
    slots: Vec<Vec<(u64, u64)>>,
    state_bytes: u64,
    /// Device ranges of the drafter's context rings (empty: no drafter that keeps them).
    ring: Vec<(u64, u64)>,
    ring_bytes: u64,
    /// Device tiles that still equal an entry's: entry -> the interval `[lo, hi)`.
    clean: Map<u64, (u64, u64)>,
    /// The entry whose ring image the device's rings equal.
    ring_owner: Option<u64>,
    /// Prefix parking's offer for the next request ([`Self::set_park_offer`]).
    park_offer: u64,
    /// The device may hold kept positions host memory lacks.
    unsaved: bool,
    rates: Rates,
    /// The bytes behind the two copy rates, to host and to the device, [`RATE_WEIGHT`] at most.
    rated: [u64; 2],
    /// A test's rates, which no clock changes.
    #[cfg(test)]
    fixed: bool,
    last: TierReport,
    /// The running request's rows were restored from host memory.
    restored: bool,
    /// Rows the last finished request took over (0: its prompt was prefilled whole).
    last_reused: u64,
    /// The entry a save that a request cut short was writing.
    partial: Option<u64>,
    /// Whether requests wait only for what they write over of a save ([`save_behind`]), and the prompt
    /// whose save goes on behind one.
    may_wait: bool,
    behind: Option<Behind>,
    /// What [`Self::save_slice`] did since the last request began.
    ahead: SaveReport,
    /// What [`Self::restore_slice`] copied since then, and of which entry.
    back: (u64, XferStats),
    /// Write counts of the entries, shared by every lane's share of the tier (`--parallel`):
    /// each save into an entry raises its count.
    writes: Arc<std::sync::Mutex<Map<u64, u64>>>,
    /// The last prompts that left the card unsaved, of every lane.
    lost: Arc<std::sync::Mutex<std::collections::VecDeque<Lost>>>,
    /// The write count of each entry this share's `clean` range or `ring_owner` was recorded at.
    seen: Map<u64, u64>,
    /// The seconds a request waits by: [`seconds`], or a test's.
    clock: fn() -> f64,
    verbose: bool,
}

/// Seconds since the first call.
fn seconds() -> f64 {
    static START: std::sync::LazyLock<Instant> = std::sync::LazyLock::new(Instant::now);
    START.elapsed().as_secs_f64()
}

impl HostTier {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cache: Arc<SharedCache>,
        id: EngineId,
        rows: impl Into<RowSet>,
        slots: Vec<Vec<(u64, u64)>>,
        ring: Vec<(u64, u64)>,
        verbose: bool,
    ) -> Self {
        let state_bytes = slots.first().map_or(0, |s| ranges_bytes(s));
        let ring_bytes = ranges_bytes(&ring);
        let (slots, ring) = (slots.iter().map(|s| in_pieces(s)).collect(), in_pieces(&ring));
        Self {
            cache,
            id,
            rows: rows.into(),
            slots,
            state_bytes,
            ring,
            ring_bytes,
            clean: Map::new(),
            ring_owner: None,
            park_offer: 0,
            unsaved: false,
            rates: Rates::default(),
            rated: [0; 2],
            #[cfg(test)]
            fixed: false,
            last: TierReport::default(),
            restored: false,
            last_reused: 0,
            partial: None,
            may_wait: false,
            behind: None,
            ahead: SaveReport::default(),
            back: Default::default(),
            writes: Arc::new(std::sync::Mutex::new(Map::new())),
            lost: Default::default(),
            seen: Map::new(),
            clock: seconds,
            verbose,
        }
    }

    pub fn rates(&self) -> Rates {
        self.rates
    }

    /// What this engine's entries are stamped with, how a tile of their rows lies in its segment, and
    /// the ranges of a state, [`in_pieces`].
    pub(crate) fn parts(&self) -> (EngineId, &RowSet, &[(u64, u64)]) {
        (self.id, &self.rows, self.slots.first().map_or(&[], |s| s.as_slice()))
    }

    /// The device may hold kept positions host memory lacks.
    pub fn has_unsaved(&self) -> bool {
        self.unsaved || self.behind.is_some()
    }

    /// What the last request left on the device is not to be saved: some of what a request that
    /// takes it over reads was never written.
    pub fn leave_unsaved(&mut self) {
        self.unsaved = false;
    }

    /// [lanes] This share with the entries' write counts of `other`'s (every lane's share of one
    /// engine counts the same writes), and with the prompts any lane lost.
    pub fn sharing_writes_of(mut self, other: &HostTier) -> Self {
        self.writes = Arc::clone(&other.writes);
        self.lost = Arc::clone(&other.lost);
        self
    }

    /// Forgets the records of entries `store` no longer holds.
    fn forget_gone(&mut self, store: &HostCache) {
        self.clean.retain(|id, _| store.contains(*id));
        self.seen.retain(|id, _| store.contains(*id));
        // (the store first, then the write counts: the order every share takes the two locks in)
        self.writes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|id, _| store.contains(*id));
    }

    /// Forgets what this share recorded of an entry another share has written since (the
    /// verified `ln_tier_record_trusted`): its clean tiles and its ring image.
    fn void_rewritten(&mut self) {
        let writes = self.writes.lock().unwrap_or_else(|e| e.into_inner());
        let count = |id: &u64| writes.get(id).copied().unwrap_or(0);
        let stale: Vec<u64> = self
            .clean
            .keys()
            .chain(self.ring_owner.iter())
            .copied()
            .filter(|id| {
                !crate::verified::ln_tier_record_trusted(
                    self.seen.get(id).copied().unwrap_or(0),
                    count(id),
                )
            })
            .collect();
        drop(writes);
        for id in stale {
            self.clean.remove(&id);
            if self.ring_owner == Some(id) {
                self.ring_owner = None;
            }
            self.seen.remove(&id);
        }
    }

    /// This share writes entry `id`: its count goes up (the verified `ln_tier_write_count`), and
    /// this share's record is of the new one.
    fn note_write(&mut self, id: u64) {
        let mut writes = self.writes.lock().unwrap_or_else(|e| e.into_inner());
        let c = writes.entry(id).or_insert(0);
        *c = crate::verified::ln_tier_write_count(*c);
        self.seen.insert(id, *c);
    }

    /// The device now holds entry `id` as it stands: this share's record is of its current count.
    fn note_read(&mut self, id: u64) {
        let writes = self.writes.lock().unwrap_or_else(|e| e.into_inner());
        self.seen.insert(id, writes.get(&id).copied().unwrap_or(0));
    }

    /// Rates known from elsewhere: they count like the first copies of a load.
    pub fn set_rates(&mut self, rates: Rates) {
        (self.rates, self.rated) = (rates, [CALIBRATE_BYTES; 2]);
    }

    /// Keeps these rates whatever copies and prompts take.
    #[cfg(test)]
    pub(crate) fn fix_rates(&mut self, rates: Rates) {
        (self.rates, self.fixed) = (rates, true);
    }

    /// Whether the rates follow what the clock says.
    fn measures(&self) -> bool {
        #[cfg(test)]
        return !self.fixed;
        #[cfg(not(test))]
        true
    }

    /// A request came whose prompt has not begun: what was done for the last one is not its own.
    pub(crate) fn not_begun(&mut self) {
        self.last = TierReport::default();
    }

    /// What the tier did for the last request.
    pub fn last(&self) -> TierReport {
        self.last
    }

    pub fn facts(&self) -> TierFacts {
        let (bytes_per_row, bytes_per_state) = self.bytes_per_row_and_state();
        TierFacts {
            rates: self.rates,
            bytes_per_row,
            bytes_per_state,
            ring_bytes: self.ring_bytes,
            last: self.last,
        }
    }

    /// Host bytes per saved prompt row (K/V rows only), and per kept position.
    pub fn bytes_per_row_and_state(&self) -> (u64, u64) {
        (
            HostCache::charge_of(self.rows.tile_bytes()) / self.rows.tile().max(1),
            HostCache::charge_of(self.state_bytes),
        )
    }

    /// A copy moves the rate it was measured at towards its own, the more the more it moved: a
    /// short one, which a request cut or whose threads had just started, says little.
    fn note_rate(&mut self, to_host: bool, st: &XferStats) {
        if self.measures() && st.bytes >= RATE_MIN_BYTES && st.rate() > 0 {
            let slot = if to_host { &mut self.rates.to_host } else { &mut self.rates.to_device };
            let behind = &mut self.rated[usize::from(!to_host)];
            (*slot, *behind) = rate_with((*slot, *behind), (st.rate(), st.bytes));
        }
    }

    /// Measures the two copy rates through `copier` with the first bytes of the first K/V
    /// cache, which are read and written back unchanged.
    ///
    /// The host buffer they go through is asked for now, like every other host memory of the
    /// tier (`HostCache::admit_beside`: against what the host has available at this moment,
    /// with the store's entries leaving first when that is short). A buffer that is refused
    /// is an error with the numbers, and the engine serves without the tier.
    pub fn calibrate(&mut self, copier: &mut dyn Copier) -> Result<(), String> {
        let (dev, cache_bytes) = self.rows.a_cache();
        let bytes = hc_calibrate_bytes(CALIBRATE_BYTES, cache_bytes);
        let mut leave = self.cache.admit_beside(
            "the buffer of its first copies",
            crate::hostmem::AnonMap::mapped_len(bytes),
        )?;
        let mut map = crate::hostmem::AnonMap::stored(bytes, &mut leave)?;
        let pieces = [Piece {
            dev,
            host: map.as_mut_ptr(),
            len: bytes as usize,
        }];
        let (_, down, _) = copier.to_host(&pieces, &mut || false)?;
        let (_, up, _) = copier.to_device(&pieces, &mut || false)?;
        self.rates.to_host = down.rate();
        self.rates.to_device = up.rate();
        self.rated = [down.bytes, up.bytes];
        Ok(())
    }

    /// Prefix parking: the position a parked prompt resumes the next request from on the card
    /// (0: none does). The next [`Self::begin_request`] restores only an entry that resumes
    /// further than that. ([lanes] Qwen4 tells it what another lane gives the request.)
    pub fn set_park_offer(&mut self, rows: u64) {
        self.park_offer = rows;
    }

    /// The position a saved prompt lets a request resume at (0: none does), whatever the copy
    /// costs. Changes nothing.
    pub fn offer(&self, prompt: &[i32], images: &[ImageId], wanted: bool) -> u64 {
        let store = self.cache.inner.lock().unwrap_or_else(|e| e.into_inner());
        store
            .find(self.id, self.rows.tile(), prompt, images, wanted, true)
            .map_or(0, |f| f.pos)
    }

    /// [lanes] The device rows of the first `tiles` whole tiles were just replaced by a copy from
    /// another lane (`lanes_rt::fork_prompt`): no entry is known to equal them any more.
    pub fn rows_replaced(&mut self, tiles: u64) {
        for iv in self.clean.values_mut() {
            *iv = (
                hc_clean_lo(iv.0, iv.1, 0, tiles),
                hc_clean_hi(iv.0, iv.1, 0, tiles),
            );
        }
    }

    /// The row the store could take a request on from, for which nothing was moved yet (0: none).
    pub(crate) fn offers(&self, table: &PrefixCache, prompt: &[i32], images: &[ImageId], wanted: bool) -> u64 {
        let store = self.cache.inner.lock().unwrap_or_else(|e| e.into_inner());
        store.find(self.id, self.rows.tile(), prompt, images, wanted, table.enabled()).map_or(0, |f| f.pos)
    }

    /// What [`Self::begin_request`] saves of the held prompt for a request with `prompt`, which shares `cap`
    /// rows with it: nothing (`None`), or all, in at most so many seconds more after `spent_ms` of slices.
    // TODO(rusty-bends-overhaul): a prompt that is lost once is saved whole when it is held again and dropped,
    // if copying it is faster than reading it; one whose copy is slower is never waited for.
    fn due(&self, table: &PrefixCache, prompt: &[i32], cap: u64, spent_ms: f64) -> Option<Option<f64>> {
        let kept_rows = table.kept_rows();
        if hc_must_flush(self.unsaved, self.last_reused, cap, kept_rows) {
            return Some(None);
        }
        if !hc_loses_unsaved(self.unsaved, cap, kept_rows) {
            return None;
        }
        // The request drops kept positions of a prompt that was only ever read whole. One that was lost before
        // is saved whole; for another the request pays only when that is quick, and when it pays for all of it
        // (the rows and the last position), for twice that time at most.
        if !self.save_pays(kept_rows) {
            return None;
        }
        if self.was_lost(table) {
            return Some(None);
        }
        if self.may_wait {
            return quick_save(self.waits_for(table, prompt.len() as u64), kept_rows, &self.rates).then_some(None);
        }
        quick_save(self.copy_bytes(kept_rows), kept_rows, &self.rates)
            .then(|| Some(2.0 * kept_rows as f64 / self.rates.prefill_rows as f64 / QUICK_SAVE as f64 - spent_ms / 1e3))
    }

    /// The seconds reading `rows` rows again takes, as far as this load has measured it: no request waits longer
    /// for a copy that spares these rows.
    fn reading_s(&self, rows: u64) -> Option<f64> {
        (self.rates.prefill_rows > 0).then(|| rows as f64 / self.rates.prefill_rows as f64)
    }

    /// The rows of the held prompt that are read again when nothing more of it is saved.
    fn lost_rows(&self, table: &PrefixCache) -> u64 {
        let (held, images, _) = table.open();
        table.kept_rows().saturating_sub(self.offers(table, held, images, true))
    }

    fn count_late_save(&self) {
        let mut store = self.cache.inner.lock().unwrap_or_else(|e| e.into_inner());
        store.stats_mut().late_saves += 1;
        self.cache.publish(&store);
        if self.verbose {
            eprintln!("[cache-ram] the held prompt is not saved whole: reading it again is as fast as waiting for it longer");
        }
    }

    /// Whether copying a prompt of `rows` rows out whole is faster than reading it again.
    fn save_pays(&self, rows: u64) -> bool {
        hc_copy_wins(self.copy_bytes(rows), self.rates.to_host, rows, self.rates.prefill_rows)
    }

    /// Bytes of `rows` rows, one position and the drafter's rings.
    fn copy_bytes(&self, rows: u64) -> u64 {
        let rows = (rows / self.rows.tile()).saturating_mul(self.rows.tile_bytes());
        rows.saturating_add(self.state_bytes).saturating_add(self.ring_bytes)
    }

    /// With [`Self::saving_behind`]: about the bytes a request with a prompt of `rows` rows waits for when the
    /// held one is saved behind it. That is what is left of the prompt behind an earlier request, and the held
    /// rows it writes over before its first token; also a position when it has no slot to spare for it.
    // TODO(rusty-bends-overhaul): never less for a longer prompt.
    fn waits_for(&self, table: &PrefixCache, rows: u64) -> u64 {
        let tile = self.rows.tile();
        let there = self.partial.and_then(|id| self.clean.get(&id)).filter(|iv| iv.0 == 0).map_or(0, |iv| iv.1);
        let tiles = (table.kept_rows() / tile).min(rows.div_ceil(tile)).saturating_sub(there);
        // (its conversation needs two positions at most, [`Behind`])
        let state = if table.slot_count() > 2 { 0 } else { self.state_bytes };
        tiles.saturating_mul(self.rows.tile_bytes()).saturating_add(state).saturating_add(self.behind_rest())
    }

    /// Whether the held prompt starts as one that left the card unsaved: it came back and was read again.
    fn was_lost(&self, table: &PrefixCache) -> bool {
        let lost = self.lost.lock().unwrap_or_else(|e| e.into_inner());
        let at: Vec<usize> = lost.iter().map(|l| l.ids).collect();
        !at.is_empty() && digests(table.open().0, &at).into_iter().any(|(ids, digest)| lost.contains(&Lost { ids, digest }))
    }

    /// The held prompt leaves the card, and host memory does not have it whole.
    // TODO(rusty-bends-overhaul): no id that only requests with `cache_prompt: false` read goes into a digest.
    fn note_lost(&self, table: &PrefixCache) {
        let (held, _, kept) = table.open();
        let Some(&(tiles, _)) = kept.last() else { return };
        let rows = pc_boundary(tiles, self.rows.tile());
        let Some((ids, digest)) = digests(held, &[rows as usize / 2]).pop() else { return };
        let mut lost = self.lost.lock().unwrap_or_else(|e| e.into_inner());
        lost.retain(|l| *l != Lost { ids, digest });
        lost.truncate(LOST - 1);
        lost.push_front(Lost { ids, digest });
        if self.verbose {
            eprintln!(
                "[cache-ram] a prompt of {rows} rows left the card unsaved: saving it is {:.1} MiB at {:.2} GiB/s, reading it again takes about {:.1} s; {}",
                self.copy_bytes(rows) as f64 / (1u64 << 20) as f64,
                self.rates.to_host as f64 / (1u64 << 30) as f64,
                rows as f64 / self.rates.prefill_rows.max(1) as f64,
                if self.save_pays(rows) { "when it comes back it is read again, and then saved" } else { "a save is not worth it" },
            );
        }
    }

    /// Whether [`Self::begin_request`] would first save something of what the card holds, whole: with
    /// [`Self::saving_behind`] only what the conversation of one still behind an earlier request needs.
    // TODO(rusty-bends-overhaul): true exactly when it copies to host memory before anything else, and
    // not only what the request writes over.
    pub(crate) fn saves_first(&self, table: &PrefixCache, prompt: &[i32], images: &[ImageId], wanted: bool) -> bool {
        (!self.may_wait || self.behind_must()) && self.unsaved
            && self
                .due(table, prompt, table.peek(prompt, images, wanted, false).cap, self.ahead.ms)
                .is_some_and(|most| most.is_none_or(|most| most > 0.0))
    }

    /// What host memory lacks of the held prompt is given up. A save that was cut short before its
    /// first position has left rows nothing can resume from; they go.
    fn lose_unsaved(&mut self, table: &PrefixCache) {
        if self.unsaved {
            self.note_lost(table);
        }
        if let Some(id) = self.partial.take() {
            let mut store = self.cache.inner.lock().unwrap_or_else(|e| e.into_inner());
            store.drop_unresumable(id);
            store.settle();
            self.cache.publish(&store);
            self.clean.remove(&id);
        }
        self.unsaved = false;
    }

    /// The next rows [`Self::restore_slice`] copies, about `most` bytes of whole tiles: none when
    /// [`Self::begin_request`] would restore nothing, or what is left is one slice for it.
    // The tiles lie next to those that equal the entry's, so that these stay one interval. An entry
    // that other lanes write in the meantime is copied again, but not for ever.
    // TODO(rusty-bends-overhaul): every slice adds a tile to the entry's clean interval, and the
    // bytes of all slices of a request stay below twice its rows' and one slice.
    fn next_back(&mut self, table: &PrefixCache, prompt: &[i32], images: &[ImageId], wanted: bool, offer: u64, most: u64) -> Option<Back> {
        if self.ring_bytes > 0 || !pc_request_may_reuse(wanted, false, table.enabled()) || self.saves_first(table, prompt, images, wanted) {
            return None;
        }
        self.void_rewritten();
        let found = self.cache.inner.lock().unwrap_or_else(|e| e.into_inner()).find(self.id, self.rows.tile(), prompt, images, wanted, true)?;
        let tile_bytes = self.rows.tile_bytes();
        let peek = table.peek(prompt, images, wanted, false);
        let known = self.clean.get(&found.entry).map(|&(lo, hi)| (lo, hi.min(found.tiles)));
        let (lo, hi) = known.filter(|&(lo, hi)| lo < hi).unwrap_or((0, 0));
        let left = found.tiles - (hi - lo);
        let bytes = hc_restore_bytes(left, tile_bytes, self.state_bytes, false, 0);
        let done = if self.back.0 == found.entry { self.back.1.bytes } else { 0 };
        let gained = found.pos.saturating_sub(pk_offer(peek.resume, offer));
        let late = self.back.0 == found.entry && self.reading_s(gained).is_some_and(|s| self.back.1.wall_s >= s);
        if late || left == 0 || bytes <= most || done >= 2 * found.tiles * tile_bytes || !hc_copy_wins(bytes, self.rates.to_device, gained, self.rates.prefill_rows) {
            return None;
        }
        let n = (most / tile_bytes).max(1);
        let tiles = if lo > 0 { lo.saturating_sub(n)..lo } else { hi..(hi + n).min(found.tiles) };
        Some(Back { found, was: (lo, hi), tiles })
    }

    /// Whether [`Self::begin_request`] would copy more than `most` bytes back, of which a slice can go
    /// ahead.
    pub(crate) fn restores_first(&mut self, table: &PrefixCache, prompt: &[i32], images: &[ImageId], wanted: bool, offer: u64, most: u64) -> bool {
        self.next_back(table, prompt, images, wanted, offer, most).is_some()
    }

    /// One slice of the rows a request with this prompt will go on from, of about `most` bytes, between
    /// two steps of other lanes. Afterwards the device holds that much of the saved prompt, whatever
    /// request comes next.
    // TODO(rusty-bends-overhaul): no tile counts as the entry's before its checksum was compared.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn restore_slice(&mut self, table: &mut PrefixCache, copier: &mut dyn Copier, prompt: &[i32], images: &[ImageId], wanted: bool, offer: u64, most: u64) -> Result<(), String> {
        if self.may_wait {
            self.make_way(table, copier, prompt, images, wanted, offer)?;
        }
        let Some(Back { found, was, tiles }) = self.next_back(table, prompt, images, wanted, offer, most) else { return Ok(()) };
        let (from, to) = (tiles.start, tiles.end);
        self.lose_unsaved(table);
        self.save_behind(copier, Goal::Tiles(to), &mut || false)?;
        let cache = Arc::clone(&self.cache);
        let mut store = cache.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(view) = store.begin_read(found.entry, found.tiles) else { return Ok(()) };
        let tiles: Vec<u64> = tiles.collect();
        let copied = (|| {
            let mut pieces = Vec::new();
            for &t in &tiles {
                self.rows.tile_pieces(t, view.rows[t as usize] as *mut u8, &mut pieces)?;
            }
            let (_, st, sums) = copier.to_device(&pieces, &mut || false)?;
            Ok((st, self.damaged(&view, &tiles, &sums)))
        })();
        store.end_read(found.entry, matches!(copied, Ok((_, None))));
        store.settle();
        cache.publish(&store);
        let st = match copied {
            Ok((st, None)) => st,
            Ok((_, Some(what))) => {
                self.tell_damaged(found.entry, &what);
                self.torn(table);
                return Ok(());
            }
            Err(e) => {
                self.torn(table);
                return Err(e);
            }
        };
        self.replaced(found.entry, from, to, was);
        self.ring_owner = None;
        self.note_read(found.entry);
        self.note_rate(false, &st);
        let has = [from.min(if was.1 > 0 { was.0 } else { from }), to.max(was.1)].map(|t| pc_boundary(t, self.rows.tile()));
        table.rows_brought(&view.tokens, &view.images, has.into());
        self.parks_at(table.held().0.len() as u64);
        if self.back.0 != found.entry {
            self.back = (found.entry, XferStats::default());
        }
        let all = &mut self.back.1;
        all.bytes += st.bytes;
        all.commands += st.commands;
        all.wall_s += st.wall_s;
        all.sum_s += st.sum_s;
        all.wait_s += st.wait_s;
        Ok(())
    }

    /// The steps of other lanes write to this one from row `row` on while it waits: the tiles there are
    /// those of no entry any more.
    // TODO(rusty-bends-overhaul): no entry's clean interval has a row that such a step writes.
    fn parks_at(&mut self, row: u64) {
        let (from, to) = (hc_written_lo(row, self.rows.tile()), hc_written_hi(row + PARKED_ROWS, self.rows.tile()));
        for iv in self.clean.values_mut() {
            *iv = (hc_clean_lo(iv.0, iv.1, from, to), hc_clean_hi(iv.0, iv.1, from, to));
        }
    }

    /// The device tiles `from..to` hold those of `entry` now and of no other; `was`: its clean ones.
    fn replaced(&mut self, entry: u64, from: u64, to: u64, was: (u64, u64)) {
        for (id, iv) in self.clean.iter_mut() {
            if *id != entry {
                *iv = (hc_clean_lo(iv.0, iv.1, from, to), hc_clean_hi(iv.0, iv.1, from, to));
            }
        }
        self.clean.insert(entry, (hc_clean_join_lo(was.0, was.1, from, to), hc_clean_join_hi(was.0, was.1, from, to)));
    }

    /// A copy to the device failed or brought damaged bytes: what the device holds counts for nothing.
    fn torn(&mut self, table: &mut PrefixCache) {
        table.restore_done(0);
        table.clear();
        self.clean.clear();
        self.ring_owner = None;
        self.unsaved = false;
    }

    /// The first of the copied tiles, the first in `sums`, that is not what was saved.
    fn damaged(&self, view: &crate::cache_ram::ReadView, tiles: &[u64], sums: &Sums) -> Option<String> {
        let (tile, per_tile) = (self.rows.tile(), self.rows.pieces_per_tile());
        let bad = tiles.iter().enumerate().find(|&(i, &t)| !same_sum(view.row_sums[t as usize], sums, i * per_tile, per_tile))?;
        Some(format!("rows {} to {}", pc_boundary(*bad.1, tile), pc_boundary(bad.1 + 1, tile)))
    }

    fn tell_damaged(&self, entry: u64, what: &str) {
        eprintln!("[cache-ram] entry {entry} is damaged: {what} changed in host memory since they were saved (checksum); the saved copy is dropped and the prompt is read again");
    }

    /// Start of a request, before its prefix plan. Copies out kept positions the request is
    /// about to drop when they are not saved yet, then restores from host memory when an entry
    /// offers a later resume point than the device and the copy is worth it. Returns what
    /// [`PrefixCache::plan_from`] takes: `(common token prefix, shared rows)` of the prompt and
    /// the restored entry's prompt, or `None` when nothing was restored.
    pub fn begin_request(
        &mut self,
        table: &mut PrefixCache,
        copier: &mut dyn Copier,
        prompt: &[i32],
        images: &[ImageId],
        wanted: bool,
        rows_zeroed: bool,
    ) -> Result<Option<(u64, u64)>, String> {
        // (what was saved for this request in slices counts as its own)
        let ahead = std::mem::take(&mut self.ahead);
        let (back_of, back) = std::mem::take(&mut self.back);
        self.last = TierReport { save_ms: ahead.ms, save_bytes: ahead.bytes, ..TierReport::default() };
        self.restored = false;
        let park_offer = std::mem::take(&mut self.park_offer);
        // [lanes] nothing of an entry another lane rewrote since is trusted
        self.void_rewritten();
        if rows_zeroed {
            // the reset zeroed the K/V rows: nothing on the device equals anything saved
            self.clean.clear();
            self.ring_owner = None;
            self.unsaved = false;
        }
        let peek = table.peek(prompt, images, wanted, rows_zeroed);
        let kept_rows = table.kept_rows();
        let flush = hc_must_flush(self.unsaved, self.last_reused, peek.cap, kept_rows);
        let loses = !flush && hc_loses_unsaved(self.unsaved, peek.cap, kept_rows);
        if self.may_wait {
            self.make_way(table, copier, prompt, images, wanted, park_offer)?;
        } else if let Some(most) = self.due(table, prompt, peek.cap, ahead.ms) {
            // (for no longer than reading the rows again takes that host memory does not hold)
            let again = self.reading_s(self.lost_rows(table)).filter(|&s| s > 0.0);
            let most = most.into_iter().chain(again).reduce(f64::min);
            let (clock, began) = (self.clock, (self.clock)());
            let rep = self.save(table, copier, &mut || most.is_some_and(|most| clock() - began > most))?;
            self.last.save_ms += rep.ms;
            self.last.save_bytes += rep.bytes;
            if rep.yielded && again.is_some_and(|s| clock() - began > s) {
                self.count_late_save();
                self.lose_unsaved(table);
            }
        }
        if loses {
            self.lose_unsaved(table);
        }

        // a request that may take nothing over from the device (a cold one, or one after the
        // K/V rows were zeroed: its plan forgets the table) gets nothing copied back for it
        if !pc_request_may_reuse(wanted, rows_zeroed, table.enabled()) {
            return Ok(None);
        }
        let tile = self.rows.tile();
        let cache = Arc::clone(&self.cache);
        let mut store = cache.inner.lock().unwrap_or_else(|e| e.into_inner());
        self.forget_gone(&store);
        let Some(found) = store.find(self.id, tile, prompt, images, wanted, table.enabled()) else {
            return Ok(None);
        };
        // what the restore would copy: the entry's tiles the device no longer holds, the state
        // at the resume point, and the drafter rings unless they are still this entry's
        let (lo, hi) = self.clean.get(&found.entry).copied().unwrap_or((0, 0));
        let linked = self.clean.contains_key(&found.entry);
        let copy_tiles: Vec<u64> = (0..found.tiles)
            .filter(|&t| !hc_tile_clean(linked, t, lo, hi))
            .collect();
        let ring_copy = hc_ring_restore(
            self.ring_bytes,
            store.ring_serves(found.entry, found.tiles),
            self.ring_owner == Some(found.entry),
        );
        let bytes = hc_restore_bytes(
            copy_tiles.len() as u64,
            self.rows.tile_bytes(),
            self.state_bytes,
            ring_copy,
            self.ring_bytes,
        );
        // (what the device resumes from without this tier: its own table's position, or a
        // parked prompt's that is about to be copied back on the card)
        let gained = found.pos.saturating_sub(pk_offer(peek.resume, park_offer));
        if !hc_copy_wins(bytes, self.rates.to_device, gained, self.rates.prefill_rows) {
            return Ok(None);
        }
        // (the slices that went ahead of it count too)
        let most_s = self.reading_s(gained).map(|s| if back_of == found.entry { s - back.wall_s } else { s });
        if most_s.is_some_and(|s| s <= 0.0) {
            store.stats_mut().late_restores += 1;
            store.settle();
            cache.publish(&store);
            return Ok(None);
        }
        let Some(view) = store.begin_read(found.entry, found.tiles) else {
            return Ok(None);
        };
        let t0 = Instant::now();
        // the table describes the restored rows from here on; the state's slot is in the
        // middle of a write until the copy has ended
        let ring_from = hc_ring_floor(
            self.ring_bytes,
            view.ring.is_some(),
            view.ring.map_or(0, |(_, from)| from),
            found.pos,
        );
        let slot = table.adopt_restored(&view.tokens, &view.images, found.tiles, ring_from);
        // (what the copy writes over goes first)
        let mut way = self.copy_behind(&mut store, copier, Goal::Tiles(found.tiles), &mut || false);
        if let (Ok(()), Some(s)) = (&way, slot) {
            way = self.copy_behind(&mut store, copier, Goal::Slot(s), &mut || false);
        }
        let pieces = (|| -> Result<Vec<Piece>, String> {
            let mut pieces: Vec<Piece> = Vec::new();
            for &t in &copy_tiles {
                self.rows
                    .tile_pieces(t, view.rows[t as usize] as *mut u8, &mut pieces)?;
            }
            if let Some(s) = slot {
                pieces.extend(range_pieces(
                    &self.slots[s],
                    view.state as *mut u8,
                    self.state_bytes,
                )?);
            }
            if let (true, Some((ptr, _))) = (ring_copy, view.ring) {
                pieces.extend(range_pieces(&self.ring, ptr as *mut u8, self.ring_bytes)?);
            }
            Ok(pieces)
        })();
        let (clock, mut late) = (self.clock, false);
        let res = way.and(pieces).and_then(|pieces| {
            let began = clock();
            let (whole, st, sums) = copier.to_device(&pieces, &mut || most_s.is_some_and(|most| clock() - began >= most))?;
            if !whole {
                late = true;
                return Ok((st, None));
            }
            // every block that was copied against the checksum it was saved with
            let states = slot.map_or(0, |s| self.slots[s].len());
            let behind = copy_tiles.len() * self.rows.pieces_per_tile();
            let bad = self
                .damaged(&view, &copy_tiles, &sums)
                .or_else(|| (states > 0 && !same_sum(view.state_sum, &sums, behind, states)).then(|| format!("the state at row {}", found.pos)))
                .or_else(|| (ring_copy && !same_sum(view.ring_sum, &sums, behind + states, self.ring.len())).then(|| "the drafter's rings".into()));
            Ok((st, bad))
        });
        match res {
            // TODO(rusty-bends-overhaul): no request resumes from a block whose checksum differs.
            Ok((_, Some(what))) => {
                // The card holds a part of a damaged copy: nothing of it counts, and the prompt is
                // read from its first row, which writes over all of it.
                self.tell_damaged(found.entry, &what);
                store.end_read(found.entry, false);
                store.settle();
                cache.publish(&store);
                self.torn(table);
                Ok(None)
            }
            Err(e) => {
                // nothing of a copy that failed may be read later: not the entry, not the
                // device rows it was to fill
                store.end_read(found.entry, false);
                store.settle();
                cache.publish(&store);
                self.torn(table);
                Err(e)
            }
            // TODO(rusty-bends-overhaul): no request goes on from rows of a copy that was not whole.
            Ok((st, None)) if late => {
                // The card holds any part of it: nothing there counts, and the prompt is read from its first
                // row. What host memory holds stays as it was.
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                store.stats_mut().late_restores += 1;
                store.end_read(found.entry, true);
                store.settle();
                cache.publish(&store);
                self.note_rate(false, &st);
                (self.last.restore_ms, self.last.restore_bytes) = (ms, st.bytes);
                if self.verbose {
                    eprintln!("[cache-ram] entry {}: {:.1} MiB came back in {ms:.0} ms, and reading its {gained} rows takes no longer: the prompt is read from its start", found.entry, st.bytes as f64 / (1u64 << 20) as f64);
                }
                self.torn(table);
                Ok(None)
            }
            Ok((mut st, None)) => {
                table.restore_done(found.tiles);
                store.end_read(found.entry, true);
                // the tiles just written are this entry's and no other's
                self.replaced(found.entry, 0, found.tiles, (lo, hi));
                if ring_copy {
                    self.ring_owner = Some(found.entry);
                } else if self.ring_owner != Some(found.entry) {
                    self.ring_owner = None;
                }
                self.note_read(found.entry);
                self.note_rate(false, &st);
                let mut ms = t0.elapsed().as_secs_f64() * 1e3;
                // (with the slices that went ahead)
                if back_of == found.entry {
                    ms += back.wall_s * 1e3;
                    st.bytes += back.bytes;
                    st.wall_s += back.wall_s;
                    st.sum_s += back.sum_s;
                    st.wait_s += back.wait_s;
                }
                let s = store.stats_mut();
                s.restores += 1;
                s.restore_bytes += st.bytes;
                s.restore_s += ms / 1e3;
                store.settle();
                cache.publish(&store);
                self.restored = true;
                self.last.restore_ms = ms;
                self.last.restore_bytes = st.bytes;
                self.last.restore_rows = gained;
                if self.verbose {
                    eprintln!(
                        "[cache-ram] restored entry {}: resume at row {} ({} of {} tiles copied last, {:.1} MiB in {:.1} ms, {:.2} GiB/s, {:.0} ms of thread time for checksums, {:.0} ms in transfers; the device alone offered row {})",
                        found.entry,
                        found.pos,
                        copy_tiles.len(),
                        found.tiles,
                        st.bytes as f64 / (1u64 << 20) as f64,
                        ms,
                        st.rate() as f64 / (1u64 << 30) as f64,
                        st.sum_s * 1e3,
                        st.wait_s * 1e3,
                        peek.resume,
                    );
                }
                Ok(Some((found.lcp, found.cap)))
            }
        }
    }

    /// A request with this prompt comes: the held one is saved behind it, when it is to be saved at all.
    /// Of one that still is behind another request what its conversation needs goes first, and so does what
    /// this request goes on from ([`Self::save_for`]). `offer`: rows it has from elsewhere.
    fn make_way(&mut self, table: &PrefixCache, copier: &mut dyn Copier, prompt: &[i32], images: &[ImageId], wanted: bool, offer: u64) -> Result<(), String> {
        let peek = table.peek(prompt, images, wanted, false);
        let next = self.unsaved && self.due(table, prompt, peek.cap, 0.0).is_some();
        let (t0, before) = (Instant::now(), self.cache_bytes());
        if next {
            self.end_with_must(copier)?;
            self.leave_behind(table);
        }
        if wanted {
            self.save_for(copier, prompt, images, pk_offer(peek.resume, offer))?;
        }
        if self.cache_bytes() > before {
            self.last.save_ms += t0.elapsed().as_secs_f64() * 1e3;
            self.last.save_bytes += self.cache_bytes() - before;
        }
        Ok(())
    }

    /// Bytes this store has taken from the card.
    fn cache_bytes(&self) -> u64 {
        self.cache.inner.lock().unwrap_or_else(|e| e.into_inner()).stats_mut().save_bytes
    }

    /// End of a request: what it wrote no longer equals anything saved, and what it left on the
    /// device is to be saved. `resume`: the row its prefill started at; `written_end`: one past
    /// the last row it may have written; `prefilled` rows took `prefill_s` seconds.
    pub fn end_request(
        &mut self,
        ok: bool,
        resume: u64,
        written_end: u64,
        prefilled: u64,
        prefill_s: f64,
    ) {
        if !ok {
            // the next reset zeroes the rows it may have written
            self.drop_behind();
            self.clean.clear();
            self.ring_owner = None;
            self.unsaved = false;
            return;
        }
        self.end_spare();
        self.last.tier = Tier::of(self.restored, resume);
        self.last_reused = resume;
        let tile = self.rows.tile();
        let (w0, w1) = (
            hc_written_lo(resume, tile),
            hc_written_hi(written_end, tile),
        );
        for iv in self.clean.values_mut() {
            *iv = (
                hc_clean_lo(iv.0, iv.1, w0, w1),
                hc_clean_hi(iv.0, iv.1, w0, w1),
            );
        }
        self.ring_owner = None;
        self.unsaved = true;
        // the prefill rate of this engine, from a prefill of at least one whole tile
        if prefilled >= tile && prefill_s > 0.0 && self.measures() {
            self.rates.prefill_rows = (prefilled as f64 / prefill_s) as u64;
        }
    }

    /// [`Self::end_request`] of a prompt that was read ahead: it leaves nothing new to save, and says
    /// nothing of how a request reads.
    // TODO(rusty-bends-overhaul): what is to be saved behind it was to be saved before it.
    pub(crate) fn end_ahead(&mut self, ok: bool, resume: u64, written_end: u64) {
        let (unsaved, last_reused) = (self.unsaved, self.last_reused);
        self.end_request(ok, resume, written_end, 0, 0.0);
        self.last_reused = last_reused;
        self.unsaved = ok && unsaved;
    }

    /// Copies what the device holds for its prompt and host memory lacks: the rows of the tiles
    /// up to the last kept position, the state at every kept position, the drafter rings.
    /// `stop` is asked between pieces; a save it cuts short has committed what finished and
    /// goes on at the next call.
    pub fn save(
        &mut self,
        table: &PrefixCache,
        copier: &mut dyn Copier,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<SaveReport, String> {
        self.save_within(table, copier, stop, u64::MAX)
    }

    /// One slice of [`Self::save`], of about `bytes`, between two steps of other lanes; the next call
    /// goes on behind it.
    pub(crate) fn save_slice(&mut self, table: &PrefixCache, copier: &mut dyn Copier, bytes: u64) -> Result<(), String> {
        let rep = self.save_within(table, copier, &mut || false, bytes)?;
        self.ahead.ms += rep.ms;
        self.ahead.bytes += rep.bytes;
        self.ahead.sum_ms += rep.sum_ms;
        Ok(())
    }

    /// [`Self::save`], which gives way too before it copied more than `most` bytes, but not before one
    /// tile or state is whole.
    // TODO(rusty-bends-overhaul): every call with work left copies one whole tile, state or ring image,
    // or gives the save up, so slices come to an end.
    fn save_within(&mut self, table: &PrefixCache, copier: &mut dyn Copier, stop: &mut dyn FnMut() -> bool, most: u64) -> Result<SaveReport, String> {
        let mut rep = SaveReport::default();
        if let Some(before) = self.behind.as_ref().map(|b| b.bytes) {
            let t0 = Instant::now();
            self.save_behind(copier, if most < u64::MAX { Goal::Must(most) } else { Goal::Rest(most) }, stop)?;
            rep.ms = t0.elapsed().as_secs_f64() * 1e3;
            if let Some(b) = &self.behind {
                (rep.bytes, rep.yielded) = (b.bytes - before, true);
                return Ok(rep);
            }
            if most < u64::MAX {
                return Ok(rep);
            }
        }
        if !self.unsaved {
            rep.complete = true;
            return Ok(rep);
        }
        // [lanes] nothing of an entry another lane rewrote since is trusted: this save's
        // `note_write` marks this share's record of the entry it opens as current, which a stale
        // record must not survive into, and a record of another entry is dropped here rather
        // than at the next request (test: `a_save_drops_a_record_of_an_entry_another_lane_
        // rewrote_while_this_one_ran`). (Defensive for the tokens today: the entry it opens is cut
        // to the tiles the prompt still shares and its clean range is clipped to them below; the
        // next request's check drops a stale record of any other entry before it is read; and the
        // ring record is always empty here, since `end_request` clears it before any save with
        // work and a save sets it only after copying the rings whole, when nothing is left
        // unsaved.)
        self.void_rewritten();
        // (the drafter's rings are at the held prompt's end: they serve no part of it)
        // TODO(rusty-bends-overhaul): host memory never holds a token, row or state that only requests
        // with `cache_prompt: false` read.
        let (held, images, mut kept) = table.open();
        if self.ring_bytes > 0 && held.len() < table.held().0.len() {
            kept.clear();
        }
        let tile = self.rows.tile();
        let Some(&(upto, _)) = kept.last() else {
            self.unsaved = false;
            rep.complete = true;
            return Ok(rep);
        };
        if !hc_save_ok(upto, tile, held.len() as u64, self.rows.tiles()) {
            self.unsaved = false;
            return Ok(rep);
        }
        let t0 = Instant::now();
        let tile_bytes = self.rows.tile_bytes();
        let per_tile = self.rows.pieces_per_tile();
        let cache = Arc::clone(&self.cache);
        let mut store = cache.inner.lock().unwrap_or_else(|e| e.into_inner());
        self.forget_gone(&store);
        // the store charges the save for what it adds to the entry it continues, and for
        // nothing that entry keeps
        let kept_tiles: Vec<u64> = kept.iter().map(|&(k, _)| k).collect();
        let Some(target) = store.open_save(
            self.id,
            tile,
            tile_bytes,
            held,
            images,
            upto,
            &kept_tiles,
            table.slot_count(),
            self.state_bytes,
            self.ring_bytes,
        ) else {
            // no room for this prefix at all: not asked again until the device holds another
            self.unsaved = false;
            store.settle();
            cache.publish(&store);
            return Ok(rep);
        };
        let entry = target.entry;
        // [lanes] the entry changes: every other lane's record of it is void from now on
        self.note_write(entry);
        // an entry cut to the tiles the prompt shares: its tiles past them are gone
        if let Some(iv) = self.clean.get_mut(&entry) {
            *iv = (
                hc_clean_lo(iv.0, iv.1, target.have_tiles, u64::MAX),
                hc_clean_hi(iv.0, iv.1, target.have_tiles, u64::MAX),
            );
        }
        let mut complete = true;
        let fail = |store: &mut HostCache, this: &mut Self, e: String| -> String {
            store.fail(entry);
            this.clean.remove(&entry);
            if this.ring_owner == Some(entry) {
                this.ring_owner = None;
            }
            store.settle();
            cache.publish(store);
            e
        };

        // rows, tile by tile: a round of the tiles the entry still lacks (`hc_new_tiles`), until
        // none is left or a round stops short
        let mut have = target.have_tiles;
        let mut sliced = false;
        while complete {
            let n = hc_new_tiles(upto, have).min(ROUND_TILES);
            if n == 0 {
                break;
            }
            if rep.bytes >= most {
                (complete, sliced) = (false, true);
                break;
            }
            let n = n.min((most - rep.bytes).div_ceil(tile_bytes));
            let Some(segs) = store.begin_rows(entry, n, tile_bytes) else {
                complete = false;
                break;
            };
            let mut pieces: Vec<Piece> = Vec::with_capacity(n as usize * per_tile);
            for (i, &seg) in segs.iter().enumerate() {
                if let Err(e) = self.rows.tile_pieces(have + i as u64, seg, &mut pieces) {
                    return Err(fail(&mut store, self, e));
                }
            }
            let (done, st, sums) = match copier.to_host(&pieces, stop) {
                Ok(x) => x,
                Err(e) => return Err(fail(&mut store, self, e)),
            };
            // the tiles of the batch whose pieces all arrived (`hc_tile_copied`), in order
            let done_tiles = (0..n)
                .take_while(|&i| hc_tile_copied(i, per_tile as u64, done as u64))
                .count() as u64;
            let now = store.end_rows(entry, have + done_tiles);
            store.sum_rows(entry, have, (0..done_tiles as usize).map(|i| block_sum(&sums, i * per_tile, per_tile)));
            rep.bytes += st.bytes;
            rep.sum_ms += st.sum_s * 1e3;
            self.note_rate(true, &st);
            if hc_rows_added(have, now) {
                let (lo, hi) = self.clean.get(&entry).copied().unwrap_or((have, have));
                self.clean.insert(
                    entry,
                    (
                        hc_clean_join_lo(lo, hi, have, now),
                        hc_clean_join_hi(lo, hi, have, now),
                    ),
                );
            }
            if !hc_rows_complete(now, have + n) {
                complete = false;
                rep.yielded = true;
            }
            have = now;
        }

        // the state at every kept position the entry's rows reach
        if complete && store.contains(entry) {
            // the states the entry lacks and will keep (`hc_state_due`); one that would leave
            // again when the entry is trimmed below is not copied
            let due = crate::cache_ram::states_due(
                &store.states_of(entry),
                &kept_tiles,
                store.tiles_of(entry),
                table.slot_count(),
            );
            // (the furthest first: a save cut short then serves the conversation's next turn)
            for &(k, slot) in kept.iter().rev() {
                if !due.contains(&k) {
                    continue;
                }
                if over(rep.bytes, self.state_bytes, most) {
                    (complete, sliced) = (false, true);
                    break;
                }
                if stop() {
                    complete = false;
                    rep.yielded = true;
                    break;
                }
                // (a position the conversation can do without waits for room nobody else needs)
                let extra = store.is_extra(entry, k, upto);
                let room = if extra { store.begin_extra(entry, self.state_bytes) } else { store.begin_piece(entry, self.state_bytes) };
                let Some(ptr) = room else {
                    if extra {
                        continue;
                    }
                    complete = false;
                    break;
                };
                let pieces = match range_pieces(&self.slots[slot], ptr, self.state_bytes) {
                    Ok(p) => p,
                    Err(e) => return Err(fail(&mut store, self, e)),
                };
                let (done, st, sums) = match copier.to_host(&pieces, stop) {
                    Ok(x) => x,
                    Err(e) => return Err(fail(&mut store, self, e)),
                };
                store.sum_piece(entry, block_sum(&sums, 0, pieces.len()));
                let whole = store.end_state(entry, k, done as u64, pieces.len() as u64);
                rep.bytes += st.bytes;
            rep.sum_ms += st.sum_s * 1e3;
                if !whole {
                    complete = false;
                    rep.yielded = true;
                    break;
                }
            }
            store.trim_states(entry, table.slot_count(), upto);
        }

        // The drafter rings, whole, when the entry's image falls short of what the entry keeps
        // (`hc_ring_due`). That is read from the entry, not from what this call added: a save
        // that gave way before or during this copy takes the image at the next call, although
        // that call finds no tile and no position left to copy.
        let image = store.ring_tiles(entry);
        if store.contains(entry)
            && hc_ring_due(
                self.ring_bytes,
                complete,
                image.is_some(),
                image.unwrap_or(0),
                store.last_state_of(entry),
            )
        {
            if over(rep.bytes, self.ring_bytes, most) {
                (complete, sliced) = (false, true);
            } else if stop() {
                complete = false;
                rep.yielded = true;
            } else if let Some(ptr) = store.begin_piece(entry, self.ring_bytes) {
                let pieces = match range_pieces(&self.ring, ptr, self.ring_bytes) {
                    Ok(p) => p,
                    Err(e) => return Err(fail(&mut store, self, e)),
                };
                let (done, st, sums) = match copier.to_host(&pieces, stop) {
                    Ok(x) => x,
                    Err(e) => return Err(fail(&mut store, self, e)),
                };
                store.sum_piece(entry, block_sum(&sums, 0, pieces.len()));
                let whole =
                    store.end_ring(entry, table.ring_from(), done as u64, pieces.len() as u64);
                rep.bytes += st.bytes;
            rep.sum_ms += st.sum_s * 1e3;
                if whole {
                    self.ring_owner = Some(entry);
                } else {
                    complete = false;
                    rep.yielded = true;
                }
            } else {
                complete = false;
            }
        }

        // complete: nothing was cut short, and the image covers the entry's last kept position
        // (`hc_saved_whole`)
        let image = store.ring_tiles(entry);
        rep.complete = store.contains(entry)
            && hc_saved_whole(
                complete,
                self.ring_bytes,
                image.is_some(),
                image.unwrap_or(0),
                store.last_state_of(entry),
            );
        rep.ms = t0.elapsed().as_secs_f64() * 1e3;
        // a save cut short goes on at the next call; one that found no room does not ask again
        self.unsaved = rep.yielded || sliced;
        self.partial = self.unsaved.then_some(entry);
        let s = store.stats_mut();
        if rep.bytes > 0 {
            s.saves += u64::from(!sliced);
            s.save_bytes += rep.bytes;
            s.save_s += rep.ms / 1e3;
        }
        if rep.yielded {
            s.yielded += 1;
        }
        if self.verbose && !sliced && (rep.bytes > 0 || !rep.complete) {
            // (with the slices before this one)
            let (bytes, ms, sum_ms) = (self.ahead.bytes + rep.bytes, self.ahead.ms + rep.ms, self.ahead.sum_ms + rep.sum_ms);
            eprintln!(
                "[cache-ram] saved into entry {entry}: {} rows, {} kept position(s){}; {:.1} MiB copied in {:.1} ms ({:.2} GiB/s, {:.0} ms of thread time for checksums){}; the cache holds {:.2} of {:.2} GiB in {} entr{}",
                pc_boundary(store.tiles_of(entry), tile),
                store.states_of(entry).len(),
                if store.has_ring(entry) { ", drafter rings" } else { "" },
                bytes as f64 / (1u64 << 20) as f64,
                ms,
                if ms > 0.0 { bytes as f64 / (1u64 << 30) as f64 / (ms / 1e3) } else { 0.0 },
                sum_ms,
                if rep.yielded {
                    " (a request took the card: the rest follows)"
                } else if !rep.complete {
                    " (no room for the rest)"
                } else {
                    ""
                },
                store.held_bytes() as f64 / (1u64 << 30) as f64,
                store.budget_bytes() as f64 / (1u64 << 30) as f64,
                store.stats().entries,
                if store.stats().entries == 1 { "y" } else { "ies" },
            );
        }
        store.settle();
        cache.publish(&store);
        Ok(rep)
    }
}

/// What must be the same on two engines for the bytes of a saved entry to mean the same on
/// both: the K/V caches (how many, their names in the order their rows are laid out in a
/// segment, their chunks, heads, rows and row bytes, for each size of row), the prefill tile, and
/// the sizes of the ranges of a kept position's state and of the drafter's rings, each in copy
/// order. Never a device address: an engine that is loaded again (after the release of the card,
/// after another model) may get its buffers elsewhere, and what it saved before is still its own.
pub fn layout_fingerprint(
    cache_names: &[String],
    rows: &RowSet,
    state: &[(u64, u64)],
    ring: &[(u64, u64)],
) -> String {
    let sizes = |ranges: &[(u64, u64)]| {
        ranges
            .iter()
            .map(|&(_, bytes)| bytes.to_string())
            .collect::<Vec<_>>()
            .join(",")
    };
    let parts: Vec<String> = rows
        .parts
        .iter()
        .map(|p| {
            format!(
                "caches={}|chunks={}|chunk_rows={}|heads={}|row_bytes={}|tile={}",
                p.caches.len(),
                p.chunks,
                p.chunk_rows,
                p.heads,
                p.row_bytes,
                p.tile,
            )
        })
        .collect();
    format!(
        "names=[{}]|{}|state=[{}]|ring=[{}]",
        cache_names.join(","),
        parts.join("+"),
        sizes(state),
        sizes(ring),
    )
}

/// The identity the store stamps entries with: a digest of what decides the bytes of a row or
/// of a state on this engine (`engine`, [`engine_text`]) and of the layout the copies use
/// (`layout`, [`layout_fingerprint`]).
pub fn identity_of(engine: &str, layout: &str) -> EngineId {
    digest128(format!("{engine}|layout={layout}").as_bytes())
}

/// Names, sizes and modification times of the files of `dir` (`all`), or of its weight and
/// configuration files only.
pub(crate) fn files_of(dir: &std::path::Path, all: bool) -> String {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let keep = all
                || name.ends_with(".safetensors")
                || name.ends_with(".json")
                || name.ends_with(".txt");
            let md = e.metadata().ok()?;
            if !md.is_file() {
                return None;
            }
            let mtime = md
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            keep.then(|| format!("{name}:{}:{mtime}", md.len()))
        })
        .collect();
    v.sort();
    v.join(",")
}

/// The FP8 files of a DSpine drafter in `draft_dir`, as a load finds them: its activation-scale
/// table (the one the run options name, else the one in its default FP8 directory) by its
/// content, and the files of that table's directory, which is where the drafter keeps its
/// quantised matrices, by name, size and modification time. A drafter only proposes tokens, so
/// none of this can change an answer; it decides what the saved context rings hold.
pub(super) fn drafter_fp8_text(
    draft_dir: &std::path::Path,
    step: &crate::engine::step_opts::StepOpts,
) -> String {
    let table = spec::dspine::act_table_path(draft_dir, step);
    let content = match std::fs::read(&table) {
        Ok(bytes) => {
            let d = digest128(&bytes);
            format!("{}:{:016x}{:016x}", bytes.len(), d[0], d[1])
        }
        Err(_) => "absent".into(),
    };
    format!(
        "table={content}|files={}",
        table.parent().map_or(String::new(), |d| files_of(d, true))
    )
}

/// Everything that decides the bytes of a row or of a state on a loaded engine, as text: the
/// model's files, the precisions, the context and the tile, the kernels, the drafter, the
/// vision tower.
///
/// Every input is named as the load resolved it, never only as the setting that may name it:
/// the FP8 activation-scale table and the cached FP8 matrices come from the load itself
/// (`Qwen3Engine::fp8_id`: the table as parsed, the cache files as used), wherever the
/// setting, an environment variable or the default place pointed; the prefill levers are the
/// resolved ones; the drafter's FP8 files are read where its load reads them.
pub(super) fn engine_text(cfg: &Qwen3Config, eng: &Qwen3Engine) -> String {
    let drafter = cfg.spec.as_ref().map(|sc| {
        let dir = match &sc.method {
            spec::SpecMethod::DSpine { draft_model } => format!(
                "{}|fp8={}",
                files_of(draft_model, false),
                drafter_fp8_text(draft_model, &cfg.step)
            ),
            spec::SpecMethod::DFlash2 { draft_model }
            | spec::SpecMethod::Assistant { draft_model } => files_of(draft_model, false),
            _ => String::new(),
        };
        format!("{sc:?}|{dir}")
    });
    format!(
        "model={}|files={}|spec={:?}|ctx={}|tile={}|prefill={:?}|precision={:?}|fp8={}|kv8={}|moe_form={:?}|moe_routed={}|reset={:?}|step={:?}|kernels={:?}|kernel_files={}|driver={}|drafter={:?}|ctx_rows={}|vision={}/{}/{}/{:?}",
        cfg.model_dir.display(),
        files_of(&cfg.model_dir, false),
        eng.spec,
        eng.max_ctx,
        eng.prefill_tile,
        // the levers as resolved (`--prefill`, else `GAUDIUM_PREFILL`, else the defaults)
        eng.pf.opts,
        cfg.precision,
        eng.fp8_id,
        // [kv8] the K/V dtype is in `spec`; the scale tables' calibration here
        eng.kv8_id,
        cfg.moe_form,
        cfg.moe_routed,
        cfg.request_reset,
        cfg.step,
        eng.elf_hashes,
        // every kernel and glue file a recipe may be built from (the tower's and the
        // drafter's too): a rebuilt kernel is another engine
        files_of(&cfg.kernels_dir, true),
        eng.driver_version,
        drafter,
        eng.prefix.ctx_rows(),
        cfg.vision_max_patches,
        cfg.vision_max_tokens,
        cfg.vision_gelu_bf16,
        cfg.vision_device,
    )
}

/// What the tier copies of one lane.
pub(crate) struct LaneLayout {
    /// The K/V caches' names, in the order of their rows in a segment.
    pub names: Vec<String>,
    pub rows: RowSet,
    /// The device ranges of each kept position's state.
    pub slots: Vec<Vec<(u64, u64)>>,
    /// The device ranges of the drafter's context rings.
    pub ring: Vec<(u64, u64)>,
}

impl LaneLayout {
    pub(crate) fn fingerprint(&self) -> String {
        layout_fingerprint(
            &self.names,
            &self.rows,
            self.slots.first().map_or(&[][..], |s| s.as_slice()),
            &self.ring,
        )
    }
}

/// The tier of a loaded engine: each lane's share of it, in lane order, and the transfer ring
/// their copies go through. `engine`: what decides the bytes of a row or of a state
/// ([`engine_text`]). One line says what it is, or why this engine has none (`None`).
pub(crate) fn build(
    cache: &Arc<SharedCache>,
    dev: &HpuDevice,
    engine: &str,
    lanes: Result<Vec<LaneLayout>, String>,
    verbose: bool,
) -> Option<(Vec<HostTier>, XferRing)> {
    let off = |why: &str| eprintln!("[cache-ram] off for this engine: {why}");
    // the identity never holds a device address (`layout_fingerprint`); every lane's share has
    // its own addresses and the same layout, so an entry one lane saved is restored into any
    let layout = lanes.and_then(|lanes| {
        let first = lanes.first().ok_or("it has no lane")?.fingerprint();
        match lanes.iter().position(|l| l.fingerprint() != first) {
            Some(i) => Err(format!("lane {i}'s device layout differs from lane 0's")),
            None => Ok((lanes, first)),
        }
    });
    let (lanes, layout) = match layout {
        Ok(l) => l,
        Err(why) => {
            off(&why);
            return None;
        }
    };
    let id = identity_of(engine, &layout);
    // The ring: a few buffers of untouched memory, each mapped for the device on its own (the
    // one pinned host memory of the tier, planned when the server started). An engine that
    // cannot get it serves without the tier: no model fails to load for lack of a cache.
    //
    // Its memory is asked for now, against what the host and the control groups of the
    // process have left at this moment (the plan at start was made before any model was
    // loaded): the store's entries leave first when that is short, and a ring that still
    // does not fit is refused, with the numbers, before a page of it exists.
    let ring_leave = cache.admit_beside(
        "its pinned transfer ring",
        XferRing::planned_bytes(
            crate::synapse::xfer::RING_BUFS,
            crate::synapse::xfer::RING_BUF_BYTES,
        ),
    );
    let ring_leave = match ring_leave {
        Ok(leave) => leave,
        Err(e) => {
            off(&format!("{e} ({})", crate::hostmem::HostMemory::read().describe()));
            return None;
        }
    };
    let t0 = Instant::now();
    let mut xfer = match XferRing::new(
        dev,
        crate::synapse::xfer::RING_BUFS,
        crate::synapse::xfer::RING_BUF_BYTES,
        crate::synapse::xfer::RingKind::MappedHuge,
        crate::synapse::xfer::COPY_THREADS,
        ring_leave,
    ) {
        Ok(x) => x.with_save_threads(crate::synapse::xfer::SAVE_THREADS),
        Err(e) => {
            off(&format!("the pinned transfer ring could not be mapped ({e})"));
            return None;
        }
    };
    let ring_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut shares: Vec<HostTier> = Vec::with_capacity(lanes.len());
    for l in lanes {
        let tier = HostTier::new(Arc::clone(cache), id, l.rows, l.slots, l.ring, verbose);
        let tier = match shares.first() {
            None => {
                let mut tier = tier;
                if let Err(e) = tier.calibrate(&mut RingCopier { ring: &mut xfer, dev }) {
                    off(&format!(
                        "its first copies through the transfer ring could not be made: {e} ({})",
                        crate::hostmem::HostMemory::read().describe()
                    ));
                    return None;
                }
                tier
            }
            Some(first) => {
                let mut tier = tier.sharing_writes_of(first);
                tier.set_rates(first.rates);
                tier
            }
        };
        shares.push(tier);
    }
    if verbose {
        let tier = &shares[0];
        let st = cache.stats();
        let (per_row, per_state) = tier.bytes_per_row_and_state();
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        eprintln!(
            "[cache-ram] on: budget {:.2} GiB ({:.2} GiB held in {} entr{}); {:.1} KiB per saved row + {:.1} MiB per kept position{}; transfer ring {} MiB pinned in {:.1} ms; measured {:.2} GiB/s to host, {:.2} GiB/s to the device",
            gib(st.budget_bytes),
            gib(st.held_bytes),
            st.entries,
            if st.entries == 1 { "y" } else { "ies" },
            per_row as f64 / 1024.0,
            per_state as f64 / (1u64 << 20) as f64,
            if tier.ring_bytes > 0 {
                format!(" + {:.1} MiB of drafter rings", tier.ring_bytes as f64 / (1u64 << 20) as f64)
            } else {
                String::new()
            },
            xfer.pinned_bytes() >> 20,
            ring_ms,
            gib(tier.rates.to_host),
            gib(tier.rates.to_device),
        );
        if shares.len() > 1 {
            eprintln!(
                "[cache-ram] every one of the {} lanes saves and restores through the tier",
                shares.len()
            );
        }
    }
    Some((shares, xfer))
}

/// Whether the card stays without a request for [`IDLE_GRACE`] (`stop`: one waits). A client that
/// sends its next request as soon as it has the answer (a tool loop) must not find the card inside
/// a copy: a save starts only once the card has been idle for a moment, and a request that arrives
/// before that takes the card at once.
pub(crate) fn idle_long_enough(stop: &mut dyn FnMut() -> bool) -> bool {
    let t0 = Instant::now();
    while t0.elapsed() < IDLE_GRACE {
        if stop() {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    true
}

/// Builds the tier of a loaded engine and its transfer ring, when the configuration has a
/// store, the engine reuses prefixes and its buffers can be copied tile by tile.
pub(super) fn attach(eng: &mut Qwen3Engine, cfg: &Qwen3Config) -> Result<(), String> {
    let Some(cache) = cfg.host_cache.clone() else {
        return Ok(());
    };
    if !eng.prefix.enabled() {
        if cfg.verbose {
            eprintln!("[cache-ram] off for this engine: {NO_REUSE}");
        }
        return Ok(());
    }
    if eng.specdec.as_ref().is_some_and(|sd| !sd.copied_rows_ok()) {
        eprintln!("[cache-ram] off for this engine: a copy of a prompt's rows leaves this drafter's context behind");
        return Ok(());
    }
    // [lanes] every lane's share of the tier has its own device addresses
    let n_lanes = eng.lanes.as_ref().map_or(1, |rt| rt.lanes());
    let mut layouts = Vec::with_capacity(n_lanes);
    for lane in 0..n_lanes {
        if n_lanes > 1 {
            super::lanes_rt::activate(eng, lane);
        }
        layouts.push(layout_of_active(eng));
    }
    let layouts = layouts.into_iter().collect::<Result<Vec<_>, String>>();
    let built = build(&cache, &eng.dev, &engine_text(cfg, eng), layouts, cfg.verbose);
    if let Some((shares, xfer)) = built {
        eng.xfer = Some(xfer);
        for (lane, share) in shares.into_iter().enumerate() {
            if n_lanes > 1 {
                super::lanes_rt::activate(eng, lane);
            }
            eng.host = Some(share);
        }
    }
    if n_lanes > 1 {
        super::lanes_rt::activate(eng, 0);
    }
    Ok(())
}

/// The rows of the trunk K/V caches `kv_addr` (one lane's: name -> (address, bytes)) as the
/// engine lays them out: one size, chunk-major, `n_kv_heads` heads of rows in the caches' dtype.
pub(super) fn rows_layout(
    eng: &Qwen3Engine,
    kv_addr: &BTreeMap<String, (u64, u64)>,
) -> Result<RowLayout, String> {
    let caches: Vec<u64> = kv_addr.values().map(|&(a, _)| a).collect();
    let cache_bytes = kv_addr.values().next().map_or(0, |&(_, b)| b);
    if kv_addr.values().any(|&(_, b)| b != cache_bytes) {
        return Err("its K/V caches differ in size".into());
    }
    // [kv8] one head's row of one position in the caches' own dtype, and its V block
    let kv_dt = super::kv8::trunk_dtype(&eng.spec);
    RowLayout::with_block(
        caches,
        cache_bytes,
        eng.max_chunks,
        KV_CHUNK,
        eng.spec.n_kv_heads,
        crate::core::kv_cache::row_bytes(1, eng.spec.head_dim, kv_dt),
        eng.prefill_tile,
        crate::verified::kv_vperm_rows(kv_dt),
    )
}

/// Per-buffer-kind row layouts of `kv_addr` for asymmetric KV caches (`k8v4` has separate K,
/// packed V code, and V scale row sizes; BF16 and FP8 return a single layout).
pub(super) fn rows_layouts(
    eng: &Qwen3Engine,
    kv_addr: &BTreeMap<String, (u64, u64)>,
) -> Result<Vec<RowLayout>, String> {
    let kv_dt = super::kv8::trunk_dtype(&eng.spec);
    if !crate::verified::kv_is_k8v4(kv_dt) {
        return Ok(vec![rows_layout(eng, kv_addr)?]);
    }
    crate::core::kv_cache::check_k8v4_pack(eng.spec.head_dim, KV_CHUNK)?;
    let block = crate::verified::kv_vperm_rows(kv_dt);
    let specs: [(&str, u64); 3] = [
        (
            "_kcache",
            crate::core::kv_cache::k_row_bytes(1, eng.spec.head_dim, kv_dt),
        ),
        (
            "_vcache",
            crate::core::kv_cache::v_code_row_bytes(1, eng.spec.head_dim, kv_dt),
        ),
        (
            "_vscale",
            crate::core::kv_cache::v_scale_row_bytes(1, eng.spec.head_dim, kv_dt),
        ),
    ];
    let mut out = Vec::with_capacity(3);
    for (suffix, row_b) in specs {
        let mut caches = Vec::new();
        let mut cache_bytes = 0u64;
        for (name, &(addr, bytes)) in kv_addr {
            if name.ends_with(suffix) {
                if caches.is_empty() {
                    cache_bytes = bytes;
                } else if bytes != cache_bytes {
                    return Err(format!("its {suffix} caches differ in size"));
                }
                caches.push(addr);
            }
        }
        if caches.is_empty() {
            return Err(format!("missing {suffix} caches for k8v4 layout"));
        }
        out.push(RowLayout::with_block(
            caches,
            cache_bytes,
            eng.max_chunks,
            KV_CHUNK,
            eng.spec.n_kv_heads,
            row_b,
            eng.prefill_tile,
            block,
        )?);
    }
    Ok(out)
}

/// The device ranges of one kept-position slot: the recurrent and conv state of every Gated
/// DeltaNet layer, in layer order (`gdn_state` gives their sizes).
pub(super) fn slot_ranges(
    slot: &super::prefix_slots::SlotAddrs,
    gdn_state: &BTreeMap<usize, GdnLayerState>,
) -> Vec<(u64, u64)> {
    slot.iter()
        .flat_map(|(l, &(s, cs))| {
            let st = &gdn_state[l];
            [(s, st.s_bytes), (cs, st.cs_bytes)]
        })
        .collect()
}

/// What the host tier copies of the active lane: the trunk K/V caches' rows, the kept positions'
/// states and the drafter's context rings.
fn layout_of_active(eng: &Qwen3Engine) -> Result<LaneLayout, String> {
    let names: Vec<String> = eng.kv_addr.keys().cloned().collect();
    let rows = rows_layout(eng, &eng.kv_addr)?.into();
    let slots = eng
        .prefix_slots
        .iter()
        .map(|m| slot_ranges(m, &eng.gdn_state))
        .collect();
    let ring = match eng.specdec.as_ref() {
        Some(sd) if sd.context_rows() > 0 => sd.cache_regions(),
        _ => Vec::new(),
    };
    Ok(LaneLayout { names, rows, slots, ring })
}

/// The end of the engine's request on the active lane: what it wrote no longer equals anything
/// saved; what it left is to be saved (after the response: `idle_work`). Returns the tier's report
/// of the request.
pub(super) fn end_request(
    eng: &mut Qwen3Engine,
    res: &Result<Qwen3GenReport, String>,
    reused: u64,
    written_end: u64,
) -> Option<TierReport> {
    let tier = eng.host.as_mut()?;
    let (prefilled, secs) = res.as_ref().map_or((0, 0.0), |r| {
        (
            (r.prompt_tokens as u64).saturating_sub(reused),
            // the restore is inside the prefill clock, not part of the prefill itself
            (r.ttft_ms - tier.last().restore_ms - tier.last().save_ms).max(0.0) / 1e3,
        )
    });
    let cancelled = res.as_ref().is_ok_and(|r| r.stopped_by_cancel);
    if eng.prefix.reads_ahead() {
        tier.end_ahead(res.is_ok(), reused, written_end);
        return Some(tier.last());
    }
    tier.end_request(
        res.is_ok(),
        reused,
        written_end,
        if cancelled { 0 } else { prefilled },
        secs,
    );
    Some(tier.last())
}

/// [`HostTier::begin_request`] for the engine's request.
pub(super) fn begin_request(
    eng: &mut Qwen3Engine,
    prompt: &[i32],
    wanted: bool,
    rows_zeroed: bool,
) -> Result<Option<(u64, u64)>, String> {
    let Qwen3Engine {
        host,
        xfer,
        prefix,
        prefix_images,
        dev,
        ..
    } = eng;
    let (Some(tier), Some(ring)) = (host.as_mut(), xfer.as_mut()) else {
        return Ok(None);
    };
    tier.begin_request(
        prefix,
        &mut RingCopier { ring, dev },
        prompt,
        prefix_images,
        wanted,
        rows_zeroed,
    )
}

/// The save between requests (`stop`: a request waits) and before the card is released.
pub(super) fn save(
    eng: &mut Qwen3Engine,
    stop: &mut dyn FnMut() -> bool,
) -> Result<SaveReport, String> {
    let Qwen3Engine {
        host,
        xfer,
        prefix,
        dev,
        ..
    } = eng;
    let (Some(tier), Some(ring)) = (host.as_mut(), xfer.as_mut()) else {
        return Ok(SaveReport {
            complete: true,
            ..SaveReport::default()
        });
    };
    tier.save(prefix, &mut RingCopier { ring, dev }, stop)
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: u64 = 512;

    /// A device made of host memory: K/V caches, state slots and drafter rings at made-up
    /// addresses. "Prefilling" a prompt writes, for every row and state, bytes that depend on
    /// the tokens up to there, so two prompts agree exactly where a real prefill would.
    struct FakeDev {
        mem: Vec<u8>,
        layout: RowSet,
        slots: Vec<Vec<(u64, u64)>>,
        ring: Vec<(u64, u64)>,
        /// bytes copied to the device / to the host
        up: u64,
        down: u64,
        fail_next: bool,
        /// Seconds of [`by_hand`] that pass before each buffer.
        wait: f64,
    }

    const BASE: u64 = 0x1000_0000;

    /// 2 caches x 2 chunks x 2 heads x 4096 rows x 16 bytes: `(caches, chunks, chunk rows, heads,
    /// row bytes)` of each size of row.
    const EVEN: &[(u64, u64, u64, u64, u64)] = &[(2, 2, 4096, 2, 16)];
    /// The same caches, a step of 2 bytes for each of their rows, and one key per position in a
    /// single run.
    const MIXED: &[(u64, u64, u64, u64, u64)] =
        &[(2, 2, 4096, 2, 16), (2, 2, 4096, 2, 2), (1, 16, 512, 1, 8)];

    impl FakeDev {
        fn new(n_slots: usize, with_ring: bool) -> Self {
            Self::with_rows(EVEN, n_slots, with_ring)
        }

        fn with_rows(
            rows: &[(u64, u64, u64, u64, u64)],
            n_slots: usize,
            with_ring: bool,
        ) -> Self {
            let mut at = BASE;
            let mut take = |bytes: u64| {
                let a = at;
                at += bytes;
                a
            };
            let layout = RowSet::new(
                rows.iter()
                    .map(|&(caches, chunks, chunk_rows, heads, row_bytes)| {
                        let bytes = chunks * heads * chunk_rows * row_bytes;
                        let at = (0..caches).map(|_| take(bytes)).collect();
                        RowLayout::new(at, bytes, chunks, chunk_rows, heads, row_bytes, T).unwrap()
                    })
                    .collect(),
            )
            .unwrap();
            let slots = (0..n_slots)
                .map(|_| vec![(take(4096), 4096u64), (take(512), 512u64)])
                .collect();
            let ring = if with_ring {
                vec![(take(8192), 8192u64)]
            } else {
                Vec::new()
            };
            Self {
                mem: vec![0u8; (at - BASE) as usize],
                layout,
                slots,
                ring,
                up: 0,
                down: 0,
                fail_next: false,
                wait: 0.0,
            }
        }

        fn at(&mut self, dev: u64, len: usize) -> &mut [u8] {
            let o = (dev - BASE) as usize;
            &mut self.mem[o..o + len]
        }

        /// A value that depends on `tokens[..=pos]`.
        fn mark(tokens: &[i32], pos: usize) -> u64 {
            let mut h = 0x9E37_79B9_7F4A_7C15u64;
            for &t in &tokens[..=pos.min(tokens.len() - 1)] {
                h = (h ^ t as u32 as u64)
                    .wrapping_mul(0x100_0000_01B3)
                    .rotate_left(23);
            }
            h ^ pos as u64
        }

        /// Writes the rows `[from, to)` of `tokens` as a prefill would.
        fn write_rows(&mut self, tokens: &[i32], from: u64, to: u64) {
            let parts = self.layout.parts.clone();
            for row in from..to {
                let v = Self::mark(tokens, row as usize);
                for (p, l) in parts.iter().enumerate() {
                    let (chunk, in_chunk) = (row / l.chunk_rows, row % l.chunk_rows);
                    for (c, &addr) in l.caches.iter().enumerate() {
                        for h in 0..l.heads {
                            let dev = addr
                                + chunk * l.heads * l.chunk_rows * l.row_bytes
                                + (h * l.chunk_rows + in_chunk) * l.row_bytes;
                            let word = v ^ ((c as u64) << 56) ^ (h << 48) ^ p as u64;
                            let bytes = [word.to_le_bytes(), (!word).to_le_bytes()].concat();
                            let n = l.row_bytes as usize;
                            self.at(dev, n).copy_from_slice(&bytes[..n]);
                        }
                    }
                }
            }
        }

        /// Writes the state after `tiles` whole tiles of `tokens` into slot `slot`.
        fn write_state(&mut self, tokens: &[i32], tiles: u64, slot: usize) {
            let v = Self::mark(tokens, (tiles * T) as usize - 1) ^ 0x5555;
            for (dev, bytes) in self.slots[slot].clone() {
                let fill: Vec<u8> = (0..bytes)
                    .map(|i| (v >> (8 * (i % 8))) as u8 ^ i as u8)
                    .collect();
                self.at(dev, bytes as usize).copy_from_slice(&fill);
            }
        }

        fn rows_of(&mut self, from: u64, to: u64) -> Vec<u8> {
            let l = self.layout.clone();
            let mut out = Vec::new();
            for t in from / T..to / T {
                let mut p = Vec::new();
                l.tile_pieces(t, std::ptr::null_mut(), &mut p).unwrap();
                for piece in p {
                    out.extend_from_slice(self.at(piece.dev, piece.len));
                }
            }
            out
        }

        /// The next buffer's time passes: whether the copy is to stop before it.
        fn passes(&self, stop: &mut dyn FnMut() -> bool) -> bool {
            CLOCK.set(CLOCK.get() + self.wait);
            stop()
        }

        fn sums(pieces: &[Piece]) -> Sums {
            let bytes = |p: &Piece| unsafe { std::slice::from_raw_parts(p.host as *const u8, p.len) };
            pieces.iter().map(|p| u64::from(bytes_sum(bytes(p)))).collect()
        }

        fn state_of(&mut self, slot: usize) -> Vec<u8> {
            let mut out = Vec::new();
            for (dev, bytes) in self.slots[slot].clone() {
                out.extend_from_slice(self.at(dev, bytes as usize));
            }
            out
        }
    }

    impl Copier for FakeDev {
        fn to_host(
            &mut self,
            pieces: &[Piece],
            stop: &mut dyn FnMut() -> bool,
        ) -> Result<(usize, XferStats, Sums), String> {
            if std::mem::take(&mut self.fail_next) {
                return Err("device error".into());
            }
            let mut st = XferStats::default();
            let mut done = 0;
            for (i, p) in pieces.iter().enumerate() {
                // a "ring buffer" every 8 pieces
                if i % 8 == 0 && self.passes(stop) {
                    break;
                }
                let src = self.at(p.dev, p.len).as_ptr();
                unsafe { std::ptr::copy_nonoverlapping(src, p.host, p.len) };
                st.bytes += p.len as u64;
                done = i + 1;
            }
            self.down += st.bytes;
            st.wall_s = 1e-3;
            Ok((done, st, Self::sums(&pieces[..done])))
        }

        fn to_device(&mut self, pieces: &[Piece], stop: &mut dyn FnMut() -> bool) -> Result<(bool, XferStats, Sums), String> {
            if std::mem::take(&mut self.fail_next) {
                return Err("device error".into());
            }
            let mut st = XferStats::default();
            let mut whole = true;
            for (i, p) in pieces.iter().enumerate() {
                if i % 8 == 0 && self.passes(stop) {
                    whole = false;
                    break;
                }
                let dst = self.at(p.dev, p.len).as_mut_ptr();
                unsafe { std::ptr::copy_nonoverlapping(p.host as *const u8, dst, p.len) };
                st.bytes += p.len as u64;
            }
            self.up += st.bytes;
            st.wall_s = 1e-3;
            Ok((whole, st, Self::sums(pieces)))
        }
    }

    fn prompt(n: usize, salt: i32) -> Vec<i32> {
        (0..n as i32).map(|i| i.wrapping_mul(31) ^ salt).collect()
    }

    thread_local!(static CLOCK: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) });

    /// A clock that only the copies of a [`FakeDev`] move.
    fn by_hand() -> f64 {
        CLOCK.get()
    }

    struct Rig {
        dev: FakeDev,
        table: PrefixCache,
        tier: HostTier,
        cache: Arc<SharedCache>,
    }

    fn rig_on(cache: Arc<SharedCache>, n_slots: u64, with_ring: bool, id: EngineId) -> Rig {
        rig_of(FakeDev::new(n_slots as usize, with_ring), cache, n_slots, with_ring, id)
    }

    fn rig_of(
        dev: FakeDev,
        cache: Arc<SharedCache>,
        n_slots: u64,
        with_ring: bool,
        id: EngineId,
    ) -> Rig {
        let table = PrefixCache::new(T, n_slots, 1, true, if with_ring { 8960 } else { 0 });
        let mut tier = HostTier::new(
            Arc::clone(&cache),
            id,
            dev.layout.clone(),
            dev.slots.clone(),
            dev.ring.clone(),
            false,
        );
        // rates as measured on the card: a copy is far faster than a prefill
        tier.set_rates(Rates {
            to_host: 10 << 30,
            to_device: 16 << 30,
            prefill_rows: 6500,
        });
        Rig {
            dev,
            table,
            tier,
            cache,
        }
    }

    fn rig(budget: u64, n_slots: u64) -> Rig {
        rig_on(
            Arc::new(SharedCache::new(budget, 0, false, false)),
            n_slots,
            false,
            [7, 7],
        )
    }

    impl Rig {
        /// Runs one request as the engine does: the tier, the plan, a prefill that writes what
        /// a real one would, the end. Returns `(resume, tier report)`.
        fn request(&mut self, p: &[i32], wanted: bool) -> (u64, TierReport) {
            let restored = self
                .tier
                .begin_request(&mut self.table, &mut self.dev, p, &[], wanted, false)
                .unwrap();
            let plan = self.table.plan_from(p, &[], wanted, false, restored);
            let resume = plan.resume;
            self.dev.write_rows(p, resume, p.len() as u64);
            for &(k, slot) in &plan.captures {
                self.dev.write_state(p, k, slot);
            }
            self.table.tiles_done(p, &[], p.len() as u64 / T);
            self.table.prefill_end(p, &[], p.len() as u64);
            // some generated rows past the prompt, as decode writes them
            let written_end = p.len() as u64 + 40;
            let junk = prompt(written_end as usize, -99);
            self.dev.write_rows(&junk, p.len() as u64, written_end);
            self.table.request_end(true, written_end);
            self.tier
                .end_request(true, resume, written_end, p.len() as u64 - resume, 0.5);
            (resume, self.tier.last())
        }

        fn idle(&mut self) -> SaveReport {
            self.tier
                .save(&self.table, &mut self.dev, &mut || false)
                .unwrap()
        }

        /// The device rows and the resume state a cold prefill of `p` up to `resume` leaves.
        fn cold(p: &[i32], resume: u64, n_slots: usize) -> (Vec<u8>, Vec<u8>) {
            let mut d = FakeDev::new(n_slots, false);
            d.write_rows(p, 0, resume);
            d.write_state(p, resume / T, 0);
            (d.rows_of(0, resume), d.state_of(0))
        }

        /// The state the table resumes from for position `resume`.
        fn resume_state(&mut self, resume: u64) -> Vec<u8> {
            let slot = self
                .table
                .held_slots()
                .iter()
                .find(|&&(k, _)| k * T == resume)
                .map(|&(_, s)| s)
                .expect("a slot holds the resume position");
            self.dev.state_of(slot)
        }
    }

    /// A prompt sent with `cache_prompt: false` never comes to host memory, neither while the card is idle
    /// nor when the next request drops it. Of one that goes on from a chat, only the chat's rows do.
    #[test]
    fn a_prompt_that_allows_no_reuse_never_comes_to_host_memory() {
        let mut r = rig(64 << 20, 3);
        let (secret, chat, other) = (prompt(6 * 512 + 100, 1), prompt(5 * 512 + 100, 2), prompt(4 * 512, 3));
        let holds = |r: &Rig, p: &[i32]| {
            let store = r.cache.inner.lock().unwrap();
            store.find([7, 7], T, p, &[], true, true).map_or(0, |f| f.pos)
        };
        r.request(&secret, false);
        assert_eq!((r.idle().bytes, r.cache.stats().entries), (0, 0));
        // (dropped before the card was idle)
        r.request(&secret, false);
        r.request(&chat, true);
        r.idle();
        assert_eq!((holds(&r, &secret), holds(&r, &chat), r.cache.stats().entries), (0, 5 * 512, 1));
        let more = [&chat[..], &prompt(3 * 512, 4)].concat();
        r.request(&more, false);
        r.idle();
        assert_eq!((holds(&r, &more), r.cache.stats().entries, r.cache.stats().held_rows), (5 * 512, 1, 5 * 512));
        // the chat goes on from its own rows, those a cold read writes, on the card and from host memory
        let next = [&chat[..], &prompt(700, 5)].concat();
        for away in [false, true] {
            if away {
                r.request(&secret, false);
            }
            let (resume, report) = r.request(&next, true);
            assert_eq!((resume, report.restore_rows > 0), (5 * 512, away));
            let (rows, state) = Rig::cold(&next, resume, 3);
            assert!(r.dev.rows_of(0, resume) == rows && r.resume_state(resume) == state);
            // (back to the chat alone)
            r.request(&chat, true);
        }
        // the same prompt from a request that allows it
        r.request(&more, true);
        r.idle();
        r.request(&other, false);
        assert_eq!((holds(&r, &more), holds(&r, &other)), (8 * 512, 0));
    }

    #[test]
    fn caches_whose_rows_differ_in_size_go_to_host_memory_and_back() {
        let mixed = |n_slots| FakeDev::with_rows(MIXED, n_slots, false);
        let set = mixed(1).layout;
        // a tile: 2 x 2 pieces of 512 x 16 bytes, as many of 512 x 2, one of 512 x 8
        assert_eq!(set.tile_bytes(), 512 * (4 * 16 + 4 * 2 + 8));
        assert_eq!((set.pieces_per_tile(), set.tiles()), (9, 16));
        // they fill the tile's segment, each byte once, in order
        let mut seg = vec![0u8; set.tile_bytes() as usize];
        let mut pieces = Vec::new();
        set.tile_pieces(9, seg.as_mut_ptr(), &mut pieces).unwrap();
        let mut end = seg.as_mut_ptr();
        for p in &pieces {
            assert_eq!(p.host, end);
            end = unsafe { end.add(p.len) };
        }
        assert_eq!(end as usize - seg.as_ptr() as usize, seg.len());
        // and no device byte belongs to two tiles
        let mut ranges = Vec::new();
        for t in 0..set.tiles() {
            let mut p = Vec::new();
            set.tile_pieces(t, std::ptr::null_mut(), &mut p).unwrap();
            ranges.extend(p.iter().map(|p| (p.dev, p.dev + p.len as u64)));
        }
        ranges.sort_unstable();
        assert!(ranges.windows(2).all(|w| w[0].1 <= w[1].0));
        let held: u64 = ranges.iter().map(|r| r.1 - r.0).sum();
        assert_eq!(held, set.parts.iter().map(|p| p.caches.len() as u64 * p.cache_bytes()).sum());

        let cache = Arc::new(SharedCache::new(256 << 20, 0, false, false));
        let mut r = rig_of(mixed(4), Arc::clone(&cache), 4, false, [7, 7]);
        let a = prompt(9 * 512 + 100, 1);
        r.request(&a, true);
        let rep = r.idle();
        assert!(rep.complete);
        assert!(rep.bytes > 9 * set.tile_bytes());
        let b = prompt(6 * 512 + 50, 2);
        r.request(&b, true);
        assert!(r.idle().complete);
        // the first conversation goes on: every kind of row it resumes from is its own again
        let mut a2 = a.clone();
        a2.extend(prompt(300, 3));
        let (resume, rep) = r.request(&a2, true);
        assert_eq!((resume, rep.tier), (9 * 512, Tier::Host));
        let mut cold = mixed(4);
        cold.write_rows(&a2, 0, resume);
        assert!(r.dev.rows_of(0, resume) == cold.rows_of(0, resume));
        // ... and only in an engine that lays its rows out the same way
        let even = layout_fingerprint(&[], &FakeDev::new(1, false).layout, &[], &[]);
        assert_ne!(layout_fingerprint(&[], &set, &[], &[]), even);
    }

    #[test]
    fn a_set_of_rows_needs_one_tile_and_a_place_in_every_cache() {
        let rows = |chunks: u64, tile: u64| {
            RowLayout::new(vec![BASE], chunks * 4096 * 16, chunks, 4096, 1, 16, tile).unwrap()
        };
        assert!(RowSet::new(Vec::new()).is_err());
        assert!(RowSet::new(vec![rows(2, 512), rows(2, 1024)]).unwrap_err().contains("1024"));
        let set = RowSet::new(vec![rows(2, 512), rows(1, 512)]).unwrap();
        assert_eq!(set.tiles(), 8, "the smaller cache has the fewer places");
        // the first cache has a place for tile 8, the second has none: no piece is left behind
        let mut out = Vec::new();
        assert!(set.tile_pieces(8, std::ptr::null_mut(), &mut out).is_err());
        assert!(out.is_empty());
        assert!(set.tile_pieces(7, std::ptr::null_mut(), &mut out).is_ok());
        assert_eq!(out.len(), set.pieces_per_tile());
    }

    #[test]
    fn rows_that_are_not_to_be_saved_are_not() {
        let mut r = rig(64 << 20, 4);
        let a = prompt(4 * 512 + 100, 1);
        r.request(&a, true);
        assert!(r.tier.has_unsaved());
        r.tier.leave_unsaved();
        let rep = r.idle();
        assert_eq!((rep.bytes, r.cache.stats().entries), (0, 0));
    }

    #[test]
    fn a_lane_never_trusts_its_record_of_an_entry_another_lane_rewrote() {
        // two lanes' shares of one store (one engine): lane B's save cuts and rewrites the entry
        // lane A's device still matches in part
        let cache = Arc::new(SharedCache::new(256 << 20, 0, false, false));
        let mut a = rig_on(Arc::clone(&cache), 4, false, [7, 7]);
        let mut b = rig_on(Arc::clone(&cache), 4, false, [7, 7]);
        b.tier = std::mem::replace(
            &mut b.tier,
            HostTier::new(Arc::clone(&cache), [7, 7], b.dev.layout.clone(), b.dev.slots.clone(), Vec::new(), false),
        )
        .sharing_writes_of(&a.tier);
        let p = prompt(8 * 512 + 100, 1);
        a.request(&p, true);
        assert!(a.idle().complete);
        // B's conversation shares P's first four tiles, then differs
        let mut q = p[..4 * 512].to_vec();
        q.extend(prompt(4 * 512 + 100, 2));
        b.request(&q, true);
        assert!(b.idle().complete);
        assert_eq!(cache.stats().entries, 1, "B's save continued and cut the entry A saved");
        // Q's next turn lands on lane A, whose device still holds P's rows past the fourth tile
        let mut q2 = q.clone();
        q2.extend(prompt(300, 3));
        let restored = a
            .tier
            .begin_request(&mut a.table, &mut a.dev, &q2, &[], true, false)
            .unwrap();
        assert!(restored.is_some());
        let plan = a.table.plan_from(&q2, &[], true, false, restored);
        assert!(plan.resume > 4 * 512, "the entry gives Q's rows back past the shared ones");
        // the rows A resumes from are Q's, as a cold prefill of Q leaves them
        let (rows, state) = Rig::cold(&q2, plan.resume, 4);
        assert!(a.dev.rows_of(0, plan.resume) == rows);
        assert!(a.resume_state(plan.resume) == state);
    }

    #[test]
    fn a_save_drops_a_record_of_an_entry_another_lane_rewrote_while_this_one_ran() {
        // the record check at the start of `HostTier::save`: lane A recorded entry E, ran a
        // request of its own, and lane B rewrote E before A's save; A's save, which writes
        // another entry, must not carry its record of E on
        let cache = Arc::new(SharedCache::new(256 << 20, 0, false, false));
        let mut a = rig_on(Arc::clone(&cache), 4, false, [7, 7]);
        let mut b = rig_on(Arc::clone(&cache), 4, false, [7, 7]);
        b.tier = std::mem::replace(
            &mut b.tier,
            HostTier::new(
                Arc::clone(&cache),
                [7, 7],
                b.dev.layout.clone(),
                b.dev.slots.clone(),
                Vec::new(),
                false,
            ),
        )
        .sharing_writes_of(&a.tier);
        let p = prompt(8 * 512 + 100, 1);
        a.request(&p, true);
        assert!(a.idle().complete);
        let e = *a
            .tier
            .clean
            .keys()
            .next()
            .expect("A recorded the entry it saved");
        // an unrelated request on A: its device keeps P's rows past the ones it wrote, so A
        // still records part of E (its record was trusted when the request began)
        a.request(&prompt(2 * 512 + 100, 5), true);
        assert!(a.tier.has_unsaved());
        let (lo, hi) = a.tier.clean[&e];
        assert!(
            lo < hi && hi == 8,
            "A records E's tiles past the rows it wrote: {lo}..{hi}"
        );
        // meanwhile B saves its conversation into E, which it cuts to the four tiles it shares
        let mut q = p[..4 * 512].to_vec();
        q.extend(prompt(4 * 512 + 100, 2));
        b.request(&q, true);
        assert!(b.idle().complete);
        assert_eq!(cache.stats().entries, 1, "B's save continued and cut E");
        // A's save writes a new entry and drops what it recorded of E: E's tiles there are Q's now
        assert!(a.idle().complete);
        assert_eq!(cache.stats().entries, 2);
        assert!(
            !a.tier.clean.contains_key(&e),
            "a stale record of E survived A's save"
        );
        assert!(!a.tier.seen.contains_key(&e));
        assert!(
            !a.tier.clean.is_empty(),
            "A records the entry it just saved"
        );
    }

    #[test]
    fn a_conversation_comes_back_from_host_memory_after_another_took_the_card() {
        let mut r = rig(64 << 20, 4);
        let a1 = prompt(6 * 512 + 100, 1);
        assert_eq!(r.request(&a1, true).1.tier, Tier::Prefilled);
        assert!(r.idle().complete);
        // another conversation overwrites the first rows
        let b = prompt(3 * 512 + 50, 2);
        assert_eq!(r.request(&b, true).0, 0);
        r.idle();
        // the first one's next turn: the device has nothing of it, host memory does
        let mut a2 = a1.clone();
        a2.extend(prompt(700, 5));
        let up_before = r.dev.up;
        let restored = r
            .tier
            .begin_request(&mut r.table, &mut r.dev, &a2, &[], true, false)
            .unwrap();
        assert!(restored.is_some());
        let rep = r.tier.last();
        let plan = r.table.plan_from(&a2, &[], true, false, restored);
        assert_eq!(plan.resume, 6 * 512);
        // the rows and the state the prefill resumes from are the ones a cold prefill leaves
        let (rows, state) = Rig::cold(&a2, plan.resume, 4);
        assert!(r.dev.rows_of(0, plan.resume) == rows);
        assert!(r.resume_state(plan.resume) == state);
        // only the tiles the other conversation wrote were copied back (4 of 6: its prompt and
        // generated rows reach into the fourth), and one state
        let tile_bytes = r.dev.layout.tile_bytes();
        assert_eq!(r.dev.up - up_before, 4 * tile_bytes + 4608);
        assert_eq!(rep.restore_bytes, 4 * tile_bytes + 4608);
    }

    #[test]
    fn a_reloaded_engine_restores_what_its_predecessor_saved_and_another_engine_does_not() {
        let cache = Arc::new(SharedCache::new(64 << 20, 0, false, false));
        let mut r = rig_on(Arc::clone(&cache), 4, true, [7, 7]);
        let a1 = prompt(5 * 512 + 100, 1);
        r.request(&a1, true);
        assert!(r.idle().complete);
        assert_eq!(cache.stats().entries, 1);
        // the card is released: a new engine of the same identity, an empty device
        let mut r2 = rig_on(Arc::clone(&cache), 4, true, [7, 7]);
        let mut a2 = a1.clone();
        a2.extend(prompt(300, 5));
        let (resume, rep) = r2.request(&a2, true);
        assert_eq!((resume, rep.tier), (5 * 512, Tier::Host));
        // every tile, the state and the rings were copied
        let tile_bytes = r2.dev.layout.tile_bytes();
        assert_eq!(rep.restore_bytes, 5 * tile_bytes + 4608 + 8192);
        // an engine of another identity prefills
        let mut r3 = rig_on(Arc::clone(&cache), 4, true, [7, 8]);
        assert_eq!(r3.request(&a2, true), (0, TierReport::default()));
        // and so does a request that asks for a cold prefill
        let mut r4 = rig_on(Arc::clone(&cache), 4, true, [7, 7]);
        assert_eq!(r4.request(&a2, false).0, 0);
    }

    #[test]
    fn the_next_turn_copies_only_what_is_new_and_a_turn_on_the_device_copies_nothing_back() {
        let mut r = rig(64 << 20, 4);
        let a1 = prompt(4 * 512 + 100, 1);
        r.request(&a1, true);
        r.idle();
        let down1 = r.dev.down;
        let tile_bytes = r.dev.layout.tile_bytes();
        assert_eq!(down1, 4 * tile_bytes + 3 * 4608);
        // the next turn resumes on the device: no restore
        let mut a2 = a1.clone();
        a2.extend(prompt(1100, 5));
        let (resume, rep) = r.request(&a2, true);
        assert_eq!(
            (resume, rep.tier, rep.restore_bytes),
            (4 * 512, Tier::Device, 0)
        );
        assert_eq!(r.dev.up, 0);
        // its save copies the two new tiles and the new positions only
        let rep = r.idle();
        assert!(rep.complete);
        assert_eq!(r.dev.down - down1, rep.bytes);
        assert_eq!(rep.bytes, 2 * tile_bytes + 2 * 4608);
        assert_eq!(r.cache.stats().entries, 1);
        // nothing left to save: the next idle call copies nothing
        assert_eq!(r.idle().bytes, 0);
    }

    #[test]
    fn the_drafter_rings_are_copied_again_only_when_the_entry_grew() {
        let cache = Arc::new(SharedCache::new(64 << 20, 0, false, false));
        let mut r = rig_on(Arc::clone(&cache), 4, true, [7, 7]);
        let a1 = prompt(4 * 512 + 100, 1);
        r.request(&a1, true);
        let tile_bytes = r.dev.layout.tile_bytes();
        // the first save takes the rings with the rows and the positions
        assert_eq!(r.idle().bytes, 4 * tile_bytes + 3 * 4608 + 8192);
        // the same prompt again adds nothing: its save copies nothing, rings included
        r.request(&a1, true);
        let rep = r.idle();
        assert!(rep.complete);
        assert_eq!(rep.bytes, 0);
        // a turn that adds tiles takes the rings again
        let mut a2 = a1.clone();
        a2.extend(prompt(1100, 5));
        r.request(&a2, true);
        assert_eq!(r.idle().bytes, 2 * tile_bytes + 2 * 4608 + 8192);
        // an image serves the positions the entry had when it was taken, and no later one: a
        // save cut short after the new rows leaves the old image for the old positions only
        let mut a3 = a2.clone();
        a3.extend(prompt(1100, 6));
        r.request(&a3, true);
        let mut asked = 0;
        let rep = r
            .tier
            .save(&r.table, &mut r.dev, &mut || {
                asked += 1;
                asked > 3
            })
            .unwrap();
        assert!(rep.yielded);
        let store = cache.inner.lock().unwrap();
        let id = store.find([7, 7], T, &a3, &[], true, true).map(|f| f.entry);
        if let Some(id) = id {
            assert!(store.ring_serves(id, 6));
            assert!(!store.ring_serves(id, 8));
        }
    }

    #[test]
    fn a_save_cut_short_at_the_rings_takes_them_at_the_next_idle_time() {
        // A conversation whose first turn is saved (rows, positions, rings), after its second
        // turn: two new tiles, two new positions, and an image that covers the first turn only.
        let scene = || {
            let cache = Arc::new(SharedCache::new(64 << 20, 0, false, false));
            let mut r = rig_on(Arc::clone(&cache), 4, true, [7, 7]);
            let a1 = prompt(4 * 512 + 100, 1);
            r.request(&a1, true);
            assert!(r.idle().complete);
            let mut a2 = a1.clone();
            a2.extend(prompt(1100, 5));
            r.request(&a2, true);
            // what the drafter's rings hold now
            let (ring_at, ring_len) = r.dev.ring[0];
            r.dev.at(ring_at, ring_len as usize).fill(0xAB);
            (r, a2)
        };
        let tile_bytes = FakeDev::new(1, false).layout.tile_bytes();
        // how often a whole save of that turn asks whether a request waits: the last time but
        // one is the question before the ring copy, the last one is asked inside it
        let asks = {
            let (mut r, _) = scene();
            let mut n = 0usize;
            let rep = r
                .tier
                .save(&r.table, &mut r.dev, &mut || {
                    n += 1;
                    false
                })
                .unwrap();
            assert!(rep.complete);
            assert_eq!(rep.bytes, 2 * tile_bytes + 2 * 4608 + 8192);
            n
        };
        for cut_at in [asks - 1, asks] {
            let (mut r, a2) = scene();
            // a request arrives exactly before the ring copy, or during it
            let mut n = 0usize;
            let rep = r
                .tier
                .save(&r.table, &mut r.dev, &mut || {
                    n += 1;
                    n >= cut_at
                })
                .unwrap();
            assert!(rep.yielded && !rep.complete, "cut at ask {cut_at}");
            assert_eq!(rep.bytes, 2 * tile_bytes + 2 * 4608);
            assert!(r.tier.has_unsaved());
            {
                // the entry holds the new rows and positions, and the old image
                let store = r.cache.inner.lock().unwrap();
                let id = store.find([7, 7], T, &a2, &[], true, true).unwrap().entry;
                assert_eq!((store.tiles_of(id), store.ring_tiles(id)), (6, Some(4)));
                assert!(!store.ring_serves(id, 6));
            }
            // The next idle time finds no tile and no position left to copy. It takes the
            // image all the same, because the one the entry has does not reach its last kept
            // position; only then is the save complete.
            let rep = r.idle();
            assert!(rep.complete, "cut at ask {cut_at}");
            assert_eq!(rep.bytes, 8192);
            assert!(!r.tier.has_unsaved());
            // one more idle time copies nothing
            assert_eq!(r.idle().bytes, 0);
            // the conversation comes back on an engine loaded again: rows, state and rings,
            // and its drafter has the context of the whole restored prefix
            let mut r2 = rig_on(Arc::clone(&r.cache), 4, true, [7, 7]);
            let mut a3 = a2.clone();
            a3.extend(prompt(300, 6));
            let restored = r2
                .tier
                .begin_request(&mut r2.table, &mut r2.dev, &a3, &[], true, false)
                .unwrap();
            assert!(restored.is_some());
            assert_eq!(r2.tier.last().restore_bytes, 6 * tile_bytes + 4608 + 8192);
            let plan = r2.table.plan_from(&a3, &[], true, false, restored);
            assert_eq!((plan.resume, plan.ring_flo), (6 * 512, 0));
            let (ring_at, ring_len) = r2.dev.ring[0];
            assert!(r2
                .dev
                .at(ring_at, ring_len as usize)
                .iter()
                .all(|&b| b == 0xAB));
        }
    }

    #[test]
    fn a_save_does_not_copy_a_position_its_entry_would_drop_at_once() {
        // four slots on the device, so an entry keeps four positions
        let mut r = rig(64 << 20, 4);
        let tile_bytes = r.dev.layout.tile_bytes();
        // three turns of a conversation, each one tile further: the entry keeps the last four
        // positions
        let mut p = prompt(8 * 512 + 100, 1);
        r.request(&p, true);
        assert!(r.idle().complete);
        for turn in 0..2 {
            p.extend(prompt(512, 10 + turn));
            r.request(&p, true);
            assert!(r.idle().complete);
        }
        // Another conversation takes the card. A cold run of the first one's next turn then
        // keeps its own ladder on the device, with a position far back that is not among the
        // entry's last four.
        r.request(&prompt(3 * 512 + 50, 2), true);
        r.idle();
        p.extend(prompt(512, 20));
        // (a link on which no copy back is worth it: the prompt is read from its first row)
        r.tier.fix_rates(Rates { to_device: 1, ..r.tier.rates() });
        assert_eq!(r.request(&p, true).0, 0);
        let on_device: Vec<u64> = r.table.held_slots().iter().map(|&(k, _)| k).collect();
        let entry = {
            let store = r.cache.inner.lock().unwrap();
            let id = store.find([7, 7], T, &p, &[], true, true).unwrap().entry;
            (id, store.states_of(id))
        };
        let early: Vec<u64> = on_device
            .iter()
            .copied()
            .filter(|k| k < entry.1.first().unwrap())
            .collect();
        assert!(
            !early.is_empty(),
            "the device keeps {on_device:?}, the entry {:?}",
            entry.1
        );
        // the save takes the new tile and the new last position, and not the early position
        // (which would be copied and dropped again by every save from here on)
        let rep = r.idle();
        assert!(rep.complete);
        assert_eq!(rep.bytes, tile_bytes + 4608);
        let states = r.cache.inner.lock().unwrap().states_of(entry.0);
        assert_eq!(states.len(), 4);
        assert!(early.iter().all(|k| !states.contains(k)));
        // the same turn again, on the device: nothing is left to copy
        r.request(&p, true);
        let rep = r.idle();
        assert!(rep.complete);
        assert_eq!(rep.bytes, 0);
    }

    #[test]
    fn the_pieces_of_every_tile_lie_where_the_layout_says_inside_cache_and_segment() {
        // (caches, chunks, rows of a chunk, heads, row bytes, tile)
        for (n_caches, chunks, chunk_rows, heads, row_bytes, tile) in [
            (2u64, 2u64, 4096u64, 2u64, 16u64, 512u64),
            (3, 3, 1024, 4, 8, 256),
            (1, 1, 512, 1, 32, 128),
            (2, 5, 2048, 3, 24, 1024),
        ] {
            let cache_bytes = chunks * heads * chunk_rows * row_bytes;
            let at: Vec<u64> = (0..n_caches)
                .map(|c| 0x1000_0000 + c * 3 * cache_bytes)
                .collect();
            let l = RowLayout::new(
                at.clone(),
                cache_bytes,
                chunks,
                chunk_rows,
                heads,
                row_bytes,
                tile,
            )
            .unwrap();
            assert_eq!(l.cache_bytes(), cache_bytes);
            assert_eq!(l.tiles(), chunks * chunk_rows / tile);
            assert_eq!(l.tile_bytes(), n_caches * heads * tile * row_bytes);
            assert_eq!(l.pieces_per_tile() as u64, n_caches * heads);
            let len = tile * row_bytes;
            let mut seg = vec![0u8; l.tile_bytes() as usize];
            let seg_at = seg.as_mut_ptr();
            let mut dev_ranges: Vec<u64> = Vec::new();
            for t in 0..l.tiles() {
                let mut p = Vec::new();
                l.tile_pieces(t, seg_at, &mut p).unwrap();
                assert_eq!(p.len(), l.pieces_per_tile());
                // the arithmetic this replaced, written out
                let row = t * tile;
                let (chunk, in_chunk) = (row / chunk_rows, row % chunk_rows);
                let chunk_bytes = heads * chunk_rows * row_bytes;
                let mut off = 0u64;
                for (c, &addr) in at.iter().enumerate() {
                    for h in 0..heads {
                        let piece = p[c * heads as usize + h as usize];
                        assert_eq!(
                            piece.dev,
                            addr + chunk * chunk_bytes + (h * chunk_rows + in_chunk) * row_bytes
                        );
                        assert_eq!(piece.host as u64 - seg_at as u64, off);
                        assert_eq!(piece.len as u64, len);
                        // inside its cache, and inside the tile's segment
                        assert!(piece.dev >= addr && piece.dev + len <= addr + cache_bytes);
                        assert!(off + len <= l.tile_bytes());
                        dev_ranges.push(piece.dev);
                        off += len;
                    }
                }
                // the pieces of the tile fill its segment without a gap or an overlap
                assert_eq!(off, l.tile_bytes());
            }
            // over all tiles, the pieces cover every cache exactly once
            dev_ranges.sort_unstable();
            let mut expect = Vec::new();
            for &addr in &at {
                expect.extend((0..cache_bytes / len).map(|i| addr + i * len));
            }
            assert!(dev_ranges == expect);
            // a tile the caches have no place for is refused, and nothing is appended for it
            let mut p = Vec::new();
            assert!(l.tile_pieces(l.tiles(), seg_at, &mut p).is_err());
            assert!(l.tile_pieces(l.tiles() + 7, seg_at, &mut p).is_err());
            assert!(p.is_empty());
        }
    }

    #[test]
    fn ranges_of_a_state_follow_each_other_and_never_leave_their_segment() {
        let ranges = [(0x9000u64, 4096u64), (0x100u64, 512), (0x7000, 100)];
        assert_eq!(ranges_bytes(&ranges), 4708);
        let mut seg = vec![0u8; 4708];
        let at = seg.as_mut_ptr();
        let p = range_pieces(&ranges, at, 4708).unwrap();
        let got: Vec<(u64, u64, usize)> = p
            .iter()
            .map(|x| (x.dev, x.host as u64 - at as u64, x.len))
            .collect();
        assert_eq!(
            got,
            vec![(0x9000, 0, 4096), (0x100, 4096, 512), (0x7000, 4608, 100)]
        );
        // a segment one byte short is refused, with no piece to copy
        assert!(range_pieces(&ranges, at, 4707).is_err());
        assert!(range_pieces(&ranges[..2], at, 4607).is_err());
        assert!(range_pieces(&[], at, 0).unwrap().is_empty());
    }

    #[test]
    fn a_request_pays_for_a_save_only_of_a_conversation_that_went_on() {
        let mut r = rig(64 << 20, 4);
        let fast = r.tier.rates();
        r.tier.set_rates(Rates { to_host: 1 << 20, ..fast });
        // a prompt that was prefilled once and is slow to save, then another conversation at once
        // (no idle time): the request pays for nothing, and nothing of the first prompt is kept
        let x = prompt(4 * 512 + 100, 7);
        r.request(&x, true);
        let b = prompt(2 * 512 + 50, 2);
        let (_, rep) = r.request(&b, true);
        assert_eq!((rep.save_bytes, r.dev.down), (0, 0));
        assert_eq!(r.cache.stats().entries, 0);
        // a conversation that went on (its second turn took rows over), then another one at
        // once: its new rows and positions are copied out first, on that request's time
        let a1 = prompt(4 * 512 + 100, 1);
        r.request(&a1, true);
        r.idle();
        let mut a2 = a1.clone();
        a2.extend(prompt(1100, 5));
        assert_eq!(r.request(&a2, true).1.tier, Tier::Device);
        let down = r.dev.down;
        let (_, rep) = r.request(&b, true);
        let tile_bytes = r.dev.layout.tile_bytes();
        assert_eq!(rep.save_bytes, 2 * tile_bytes + 2 * 4608);
        assert_eq!(r.dev.down - down, rep.save_bytes);
        // a request of the conversation the card holds pays for nothing
        let mut b2 = b.clone();
        b2.extend(prompt(600, 3));
        assert_eq!(r.request(&b2, true).1.save_bytes, 0);
        // and the first conversation's third turn comes back from host memory, exactly
        r.idle();
        let mut a3 = a2.clone();
        a3.extend(prompt(200, 6));
        let restored = r
            .tier
            .begin_request(&mut r.table, &mut r.dev, &a3, &[], true, false)
            .unwrap();
        let plan = r.table.plan_from(&a3, &[], true, false, restored);
        assert_eq!(plan.resume, 6 * 512);
        let (rows, state) = Rig::cold(&a3, plan.resume, 4);
        assert!(r.dev.rows_of(0, plan.resume) == rows);
        assert!(r.resume_state(plan.resume) == state);
    }

    #[test]
    fn a_prompt_read_once_is_saved_for_the_next_request_when_that_is_quick() {
        let mut r = rig(64 << 20, 4);
        let a1 = prompt(4 * 512 + 100, 1);
        r.request(&a1, true);
        let b = prompt(2 * 512 + 50, 2);
        let (_, rep) = r.request(&b, true);
        assert!(rep.save_bytes >= 4 * r.dev.layout.tile_bytes() + 4608, "{rep:?}");
        // its second turn comes back from host memory, exactly
        let mut a2 = a1.clone();
        a2.extend(prompt(300, 5));
        let restored = r.tier.begin_request(&mut r.table, &mut r.dev, &a2, &[], true, false).unwrap();
        let plan = r.table.plan_from(&a2, &[], true, false, restored);
        assert_eq!(plan.resume, 4 * 512);
        let (rows, state) = Rig::cold(&a2, plan.resume, 4);
        assert!(r.dev.rows_of(0, plan.resume) == rows && r.resume_state(plan.resume) == state);
        // the rule: a sixth of the time of reading it again, with both rates known
        let rates = |to_host, prefill_rows| Rates { to_host, to_device: 1, prefill_rows };
        assert!(quick_save(1000, 60, &rates(100, 1)) && !quick_save(1001, 60, &rates(100, 1)));
        assert!(!quick_save(0, 80, &rates(0, 1)) && !quick_save(0, 80, &rates(100, 0)));
        assert!(!quick_save(u64::MAX, 1, &rates(1, u64::MAX)));
    }

    /// The first copies of a load are small and may be far off: what decides follows the real ones, also those
    /// behind a request, and stays between the rates it was measured at.
    #[test]
    fn the_rate_follows_the_real_copies() {
        const MIB: u64 = 1 << 20;
        assert_eq!(rate_with((0, 0), (700, 5)), (700, 5));
        // the first copies count as what they moved, and all earlier ones as RATE_WEIGHT bytes at most
        assert_eq!(rate_with((3000, CALIBRATE_BYTES), (1000, 7 * CALIBRATE_BYTES)), (1250, RATE_WEIGHT));
        assert_eq!(rate_with((3000, RATE_WEIGHT), (1000, RATE_WEIGHT)), (2000, RATE_WEIGHT));
        assert_eq!(rate_with((3000, u64::MAX), (u64::MAX, u64::MAX)).1, RATE_WEIGHT);
        let mut r = rig(64 << 20, 4);
        let st = |bytes, wall_s| XferStats { bytes, wall_s, ..Default::default() };
        r.tier.set_rates(Rates { to_host: 3000 * MIB, to_device: 5000 * MIB, prefill_rows: 1 });
        r.tier.note_rate(true, &st(RATE_MIN_BYTES - 1, 10.0));
        assert_eq!(r.tier.rates().to_host, 3000 * MIB, "a short copy says little");
        r.tier.note_rate(true, &st(896 * MIB, 0.896));
        assert_eq!((r.tier.rates().to_host, r.tier.rates().to_device), (1250 * MIB, 5000 * MIB));
        // a prompt saved behind a request, in slices: its copies count as one
        let a = prompt(8 * 512 + 100, 1);
        let mut r = once_read(&a, 8);
        r.tier.begin_request(&mut r.table, &mut r.dev, &prompt(300, 2), &[], true, false).unwrap();
        while r.tier.has_behind() {
            let before = r.dev.down;
            r.tier.save_behind(&mut r.dev, Goal::Rest(1), &mut || false).unwrap();
            assert!(r.dev.down > before || !r.tier.has_behind());
            let moved = r.tier.behind.as_ref().map(|b| b.moved.bytes);
            assert!(moved.is_none_or(|n| n == r.dev.down), "every slice counts");
        }
    }

    /// A load whose first copies were far faster than the real ones saves one prompt behind a request, and no
    /// more: 1,588 MiB that took 2.3 s, as measured on a busy host, against 3.13 GiB/s at the start. Where the
    /// real copies are as fast, the next prompt is saved too.
    #[test]
    fn a_start_rate_that_was_too_high_costs_one_prompt() {
        const MIB: u64 = 1 << 20;
        for (took, saved) in [(2.306, false), (0.4, true)] {
            let mut r = rig(64 << 20, 4);
            r.tier = r.tier.saving_behind();
            let read = |salt| prompt(8 * 512 + 100, salt);
            r.request(&read(1), true);
            r.tier.set_rates(Rates { to_host: 3205 * MIB, to_device: 100 << 30, prefill_rows: 1 });
            // (reading takes so long that a copy at 3,100 MiB/s is just quick enough)
            let wait = r.tier.waits_for(&r.table, read(2).len() as u64);
            let prefill = 8 * 512 * 3100 * MIB / (6 * wait);
            r.tier.rates.prefill_rows = prefill;
            r.request(&read(2), true);
            let behind = r.tier.behind.as_mut().expect("the first prompt is saved behind the second");
            behind.moved = XferStats { bytes: 1588 * MIB, wall_s: took, ..Default::default() };
            r.tier.save_behind(&mut r.dev, Goal::Rest(u64::MAX), &mut || false).unwrap();
            let rate = r.tier.rates().to_host / MIB;
            assert!(if saved { rate > 3100 } else { rate < 1000 }, "{rate} MiB/s");
            r.tier.rates.prefill_rows = prefill;
            r.request(&read(3), true);
            assert_eq!(r.tier.has_behind(), saved, "{took} s");
        }
    }

    /// A card whose every copy to the host is stopped after so many pieces.
    struct Few<'a>(&'a mut FakeDev, usize);

    impl Copier for Few<'_> {
        fn to_host(&mut self, pieces: &[Piece], _: &mut dyn FnMut() -> bool) -> Result<(usize, XferStats, Sums), String> {
            self.0.to_host(&pieces[..pieces.len().min(self.1)], &mut || false)
        }
        fn to_device(&mut self, pieces: &[Piece], stop: &mut dyn FnMut() -> bool) -> Result<(bool, XferStats, Sums), String> {
            self.0.to_device(pieces, stop)
        }
    }

    /// All tiles a request waits for go in one copy. One that is stopped after any number of buffers goes on
    /// where it was, also inside a tile, and copies nothing twice; one that fails leaves whole tiles or nothing.
    #[test]
    fn many_tiles_in_one_copy_arrive_whole_wherever_it_is_stopped() {
        let a = prompt(8 * 512 + 100, 1);
        let next = [&a[..], &prompt(300, 5)].concat();
        let (rows, state) = Rig::cold(&next, 8 * 512, 4);
        let mut inside = 0;
        for most in [1, 2, 3, 5, 9, 30] {
            let mut r = once_read(&a, 8);
            r.tier.begin_request(&mut r.table, &mut r.dev, &prompt(300, 2), &[], true, false).unwrap();
            let all = r.tier.behind_rest();
            let must = r.tier.behind.as_ref().unwrap().left.len() as u64;
            let mut calls = 0;
            while r.tier.has_behind() {
                let mut asked = 0;
                // (one copy a call)
                r.tier.save_behind(&mut Few(&mut r.dev, most), Goal::Rest(u64::MAX), &mut || { asked += 1; asked > 1 }).unwrap();
                inside += u32::from(r.dev.down < 8 * r.tier.rows.tile_bytes() && r.dev.down % r.tier.rows.tile_bytes() != 0);
                calls += 1;
                assert!(calls < 200, "it comes to an end");
            }
            assert_eq!(r.dev.down, all + (must - 1) * r.tier.state_bytes, "nothing twice");
            let mut lane = rig_on(Arc::clone(&r.cache), 4, false, [7, 7]);
            assert_eq!(lane.request(&next, true).0, 8 * 512);
            assert!(lane.dev.rows_of(0, 8 * 512) == rows && lane.resume_state(8 * 512) == state, "{most}");
        }
        assert!(inside > 0, "some copy ended inside a tile");
        // (a copy that fails: the prompt is given up, and no block of it stays charged)
        let mut r = once_read(&a, 8);
        r.tier.begin_request(&mut r.table, &mut r.dev, &prompt(300, 2), &[], true, false).unwrap();
        r.dev.fail_next = true;
        assert!(r.tier.save_behind(&mut r.dev, Goal::Tiles(8), &mut || false).is_err());
        assert!(!r.tier.has_behind());
        assert_eq!((r.cache.stats().entries, r.cache.stats().held_bytes), (0, 0));
    }

    /// A prompt read once whose whole copy takes a third of its reading time, on a card that saves behind the
    /// next request.
    fn once_read(a: &[i32], tiles: u64) -> Rig {
        let mut r = rig(64 << 20, 4);
        r.tier = r.tier.saving_behind();
        // (one row read in a second: the copy of `tiles` tiles and a position takes `tiles * T / 3` seconds)
        let all = r.tier.copy_bytes(tiles * T);
        r.tier.fix_rates(Rates { to_host: 3 * all / (tiles * T) + 1, to_device: 100 << 30, prefill_rows: 1 });
        r.request(a, true);
        r
    }

    /// Requests wait for the copy of a prompt to host memory no longer than reading its rows takes, and one
    /// buffer, over all they write to. Then it is given up: what host memory has of it is true, nothing more is
    /// copied from the rows that are written over, and its next turn is what a cold read gives. While nothing
    /// waits, a copy may take as long as it takes.
    #[test]
    fn no_request_waits_for_a_save_longer_than_reading_takes() {
        let (a, b) = (prompt(8 * 512 + 100, 1), prompt(8 * 512 + 60, 2));
        let next = [&a[..], &prompt(300, 5)].concat();
        // (copies as they were measured are quick, so the prompt is saved)
        let quick = || {
            let mut r = once_read(&a, 8);
            let rates = r.tier.rates();
            r.tier.fix_rates(Rates { to_host: 10 * rates.to_host, ..rates });
            r.tier.clock = by_hand;
            r
        };
        let mut ends = [0, 0];
        for (each, wait) in [1, 8].into_iter().flat_map(|e| [0.0, 1.0, 30.0, 90.0, 300.0, 700.0, 1500.0, 9000.0].map(|w| (e, w))) {
            let mut r = quick();
            r.tier.begin_request(&mut r.table, &mut r.dev, &b, &[], true, false).unwrap();
            assert!(r.tier.has_behind());
            (r.dev.wait, r.dev.down) = (wait, 0);
            let began = by_hand();
            for tiles in (each..=8).step_by(each as usize) {
                r.tier.save_behind(&mut r.dev, Goal::Tiles(tiles), &mut || false).unwrap();
            }
            let (waited, late) = (by_hand() - began, r.cache.stats().late_saves);
            // (a row is read in a second)
            assert!(waited <= 8.0 * 512.0 + wait, "{waited} s, {wait} s a buffer");
            assert_eq!(late == 1, waited >= 8.0 * 512.0, "{waited} s, {wait} s a buffer");
            ends[late as usize] += 1;
            if late == 1 {
                assert!(!r.tier.has_behind());
                // the request writes over the rows: nothing of them is copied any more
                let down = r.dev.down;
                r.dev.write_rows(&b, 0, 8 * 512);
                r.tier.save_behind(&mut r.dev, Goal::Rest(u64::MAX), &mut || false).unwrap();
                assert_eq!(r.dev.down, down);
            } else {
                r.tier.save_behind(&mut r.dev, Goal::Rest(u64::MAX), &mut || false).unwrap();
            }
            let mut lane = rig_on(Arc::clone(&r.cache), 4, false, [7, 7]);
            let resume = lane.request(&next, true).0;
            assert_eq!(resume, if late == 1 { 0 } else { 8 * 512 });
            assert!(lane.dev.rows_of(0, 8 * 512) == Rig::cold(&next, 8 * 512, 4).0, "{wait} s a buffer");
        }
        assert!(ends[0] > 3 && ends[1] > 3, "{ends:?}");
        // nothing waits for these
        let mut r = quick();
        r.tier.begin_request(&mut r.table, &mut r.dev, &b, &[], true, false).unwrap();
        r.dev.wait = 9000.0;
        for _ in 0..3 {
            r.tier.save_behind(&mut r.dev, Goal::Rest(1), &mut || false).unwrap();
        }
        r.tier.save_behind(&mut r.dev, Goal::Rest(u64::MAX), &mut || false).unwrap();
        assert_eq!((r.cache.stats().late_saves, r.cache.stats().held_rows), (0, 8 * 512));
    }

    /// The same for the next turn of a prompt still on its way, and for a card that saves a whole prompt before
    /// the next request: the request reads what does not come in time, and the replies are those of a cold read.
    #[test]
    fn a_turn_whose_own_save_is_late_reads_its_prompt() {
        let (a, b) = (prompt(8 * 512 + 100, 1), prompt(700, 2));
        let next = [&a[..], &prompt(300, 5)].concat();
        for (behind, wait) in [true, false].into_iter().flat_map(|b| [0.0, 9000.0].map(|w| (b, w))) {
            let mut r = if behind { once_read(&a, 8) } else { rig(64 << 20, 4) };
            r.tier.clock = by_hand;
            if behind {
                r.tier.begin_request(&mut r.table, &mut r.dev, &b, &[], true, false).unwrap();
                assert!(r.tier.has_behind());
                r.table.clear();
                r.dev.wait = wait;
            } else {
                // (a conversation that went on: another request saves it first)
                r.request(&a[..4 * 512 + 9], true);
                r.idle();
                r.request(&a, true);
                r.dev.wait = wait;
                r.request(&b, true);
            }
            let (resume, _) = r.request(&next, true);
            let late = wait > 0.0;
            assert_eq!(r.cache.stats().late_saves > 0, late, "{behind}");
            assert!(if late { resume < 8 * 512 } else { resume == 8 * 512 }, "{behind}, {wait}: {resume}");
            assert!(r.dev.rows_of(0, 8 * 512) == Rig::cold(&next, 8 * 512, 4).0, "{behind}, {wait}");
        }
    }

    /// A request whose prompt comes back from host memory waits for it no longer than reading it takes, and one
    /// buffer. Wherever the copy stops, nothing on the card counts then: the prompt is read from its first row,
    /// every row is what a cold read writes, and nothing of the copy comes later. Host memory still has it.
    #[test]
    fn a_restore_that_takes_longer_than_reading_gives_way_to_it() {
        let (a, b) = (prompt(8 * 512 + 100, 1), prompt(9 * 512, 2));
        let next = [&a[..], &prompt(300, 5)].concat();
        let again = [&next[..], &prompt(200, 6)].concat();
        let limit = 8.0 * 512.0 / 6500.0;
        // (both chats are in host memory, and the card holds the second)
        let both = || {
            let mut r = rig(64 << 20, 4);
            let rates = r.tier.rates();
            r.tier.fix_rates(rates);
            r.tier.clock = by_hand;
            for p in [&a, &b] {
                r.request(p, true);
                r.idle();
            }
            r
        };
        let mut ends = [0, 0];
        for wait in (0..40).map(|i| limit * i as f64 / 25.0) {
            let mut r = both();
            let (up, began) = (r.dev.up, by_hand());
            r.dev.wait = wait;
            let (resume, report) = r.request(&next, true);
            let (waited, late) = (by_hand() - began, r.cache.stats().late_restores);
            r.dev.wait = 0.0;
            assert!(waited < limit + 2.0 * wait, "{waited} s, {wait} s a buffer");
            ends[late as usize] += 1;
            assert_eq!((resume, report.tier), if late == 1 { (0, Tier::Prefilled) } else { (8 * 512, Tier::Host) });
            assert_eq!(report.restore_bytes, r.dev.up - up, "what came counts");
            assert_eq!(report.restore_rows > 0, late == 0);
            assert!(r.dev.rows_of(0, 8 * 512) == Rig::cold(&next, 8 * 512, 4).0, "{wait} s a buffer");
            assert!(r.resume_state(8 * 512) == Rig::cold(&next, 8 * 512, 4).1, "{wait} s a buffer");
            // the next turn goes on from the card, and after another chat from host memory
            assert_eq!(r.request(&again, true).0, 8 * 512);
            r.idle();
            r.request(&b, true);
            assert_eq!(r.request(&again, true).1.tier, Tier::Host);
            assert!(r.dev.rows_of(0, 8 * 512) == Rig::cold(&again, 8 * 512, 4).0);
            assert_eq!(r.cache.stats().late_restores, late);
            // a request that ends before it has read a row: the rows of the chat the card held are partly gone,
            // and its next turn does not take them for its own
            let mut r = both();
            r.dev.wait = wait;
            let came = r.tier.begin_request(&mut r.table, &mut r.dev, &next, &[], true, false).unwrap();
            r.dev.wait = 0.0;
            if came.is_none() {
                let more = [&b[..], &prompt(200, 7)].concat();
                assert_eq!(r.request(&more, true).0, 8 * 512);
                assert!(r.dev.rows_of(0, 8 * 512) == Rig::cold(&more, 8 * 512, 4).0, "{wait} s a buffer");
            }
        }
        assert!(ends[0] > 3 && ends[1] > 3, "{ends:?}");
    }

    /// The slices that bring a prompt back ahead of its request count: when they have taken as long as reading,
    /// no more of it comes, and the request goes on from what there is.
    #[test]
    fn slices_that_took_too_long_are_the_last_ones() {
        let (a, b) = (prompt(8 * 512 + 100, 1), prompt(9 * 512, 2));
        let next = [&a[..], &prompt(300, 5)].concat();
        let mut r = rig(64 << 20, 4);
        let bytes = r.tier.rows.tile_bytes();
        r.tier = r.tier.saving_behind();
        r.request(&a, true);
        r.idle();
        r.request(&b, true);
        r.idle();
        r.tier.restore_slice(&mut r.table, &mut r.dev, &next, &[], true, 0, 2 * bytes).unwrap();
        assert!(r.tier.back.1.bytes > 0 && r.tier.restores_first(&r.table, &next, &[], true, 0, bytes));
        r.tier.back.1.wall_s = 1.0;
        let up = r.dev.up;
        assert!(!r.tier.restores_first(&r.table, &next, &[], true, 0, bytes));
        r.tier.restore_slice(&mut r.table, &mut r.dev, &next, &[], true, 0, bytes).unwrap();
        let (resume, report) = r.request(&next, true);
        assert!(resume < 8 * 512 && r.dev.up == up && report.restore_rows == 0, "{resume}");
        assert_eq!(r.cache.stats().late_restores, 1);
        assert!(r.dev.rows_of(0, 8 * 512) == Rig::cold(&next, 8 * 512, 4).0);
    }

    /// What decides is how long the next request waits, and not how long the whole copy takes.
    #[test]
    fn a_prompt_read_once_is_saved_when_the_next_request_hardly_waits() {
        let a = prompt(8 * 512 + 100, 1);
        let next = [&a[..], &prompt(300, 5)].concat();
        for (rows, saved) in [(300, true), (3 * 512, true), (8 * 512, false), (12 * 512, false)] {
            let mut r = once_read(&a, 8);
            let p = prompt(rows, 2);
            let wait = r.tier.waits_for(&r.table, rows as u64);
            r.tier.begin_request(&mut r.table, &mut r.dev, &p, &[], true, false).unwrap();
            assert_eq!((r.tier.has_behind(), r.dev.down), (saved, 0), "{rows}");
            assert_eq!(r.tier.lost.lock().unwrap().len(), usize::from(!saved));
            if saved {
                // it waits for what it writes over, and for nothing else
                r.tier.save_behind(&mut r.dev, Goal::Tiles(rows.div_ceil(512) as u64), &mut || false).unwrap();
                assert_eq!(r.dev.down, wait, "{rows}");
                r.tier.save_behind(&mut r.dev, Goal::Rest(u64::MAX), &mut || false).unwrap();
                assert!(!r.tier.has_behind());
                let mut lane = rig_on(Arc::clone(&r.cache), 4, false, [7, 7]);
                assert_eq!(lane.request(&next, true).0, 8 * 512);
                assert!(lane.dev.rows_of(0, 8 * 512) == Rig::cold(&next, 8 * 512, 4).0, "{rows}");
            }
        }
        // a copy slower than reading is worth nothing, however short the wait
        let mut r = once_read(&a, 8);
        let rates = r.tier.rates();
        r.tier.fix_rates(Rates { to_host: rates.to_host / 4, ..rates });
        r.request(&prompt(100, 2), true);
        assert!(!r.tier.has_behind() && r.cache.stats().held_rows == 0);
    }

    /// What an earlier request left to copy counts for the one that has to wait for it: a short prompt between
    /// two others is given up sooner than the long one before it.
    #[test]
    fn a_short_prompt_does_not_take_the_place_of_a_long_one_still_behind() {
        let (a, short) = (prompt(8 * 512 + 100, 1), prompt(512 + 90, 2));
        let mut r = once_read(&a, 8);
        r.tier.begin_request(&mut r.table, &mut r.dev, &short, &[], true, false).unwrap();
        r.table.plan_from(&short, &[], true, false, None);
        r.tier.save_behind(&mut r.dev, Goal::Tiles(2), &mut || false).unwrap();
        r.table.tiles_done(&short, &[], 1);
        r.table.prefill_end(&short, &[], short.len() as u64);
        r.table.request_end(true, short.len() as u64);
        r.tier.end_request(true, 0, short.len() as u64, 0, 0.0);
        let (down, rest) = (r.dev.down, r.tier.behind_rest());
        assert!(r.table.kept_rows() == 512 && rest > 0);
        r.tier.begin_request(&mut r.table, &mut r.dev, &prompt(400, 3), &[], true, false).unwrap();
        assert!(r.tier.has_behind() && r.dev.down == down && r.tier.behind_rest() == rest, "nothing is waited for");
        r.tier.save_behind(&mut r.dev, Goal::Rest(u64::MAX), &mut || false).unwrap();
        assert_eq!((r.cache.stats().entries, r.cache.stats().held_rows), (1, 8 * 512));
    }

    /// A prompt that was lost once and comes back is a conversation: the next request does not lose it again,
    /// whatever it waits, in this lane or another. One that only looks like it at its start is not.
    #[test]
    fn a_prompt_is_lost_once_at_most() {
        let a = prompt(8 * 512 + 100, 1);
        let long = |salt| prompt(12 * 512, salt);
        // (its second turn is written differently from the end of the first on)
        let second = [&a[..7 * 512 + 9], &prompt(900, 5)].concat();
        for lane in [false, true] {
            let mut r = once_read(&a, 8);
            r.request(&long(2), true);
            assert_eq!(r.cache.stats().held_rows, 0);
            if lane {
                let mut other = once_read(&second, 8);
                other.tier = other.tier.sharing_writes_of(&r.tier);
                r = other;
            } else {
                assert_eq!(r.request(&second, true).0, 0, "it is read again");
            }
            r.tier.begin_request(&mut r.table, &mut r.dev, &long(3), &[], true, false).unwrap();
            assert!(r.tier.has_behind());
            r.tier.save_behind(&mut r.dev, Goal::Rest(u64::MAX), &mut || false).unwrap();
            let mut back = rig_on(Arc::clone(&r.cache), 4, false, [7, 7]);
            let third = [&second[..], &prompt(300, 6)].concat();
            let resume = back.request(&third, true).0;
            assert_eq!(resume, second.len() as u64 / 512 * 512);
            assert!(back.dev.rows_of(0, resume) == Rig::cold(&third, resume, 4).0);
        }
        let mut r = once_read(&a, 8);
        r.request(&long(2), true);
        r.request(&[&a[..3 * 512], &prompt(5 * 512, 7)].concat(), true);
        r.request(&long(3), true);
        assert_eq!(r.cache.stats().held_rows, 0, "it shares less than half");
        // a prompt that allows no reuse is not remembered, nor is one without a kept position
        for (p, wanted) in [(&a[..], false), (&a[..100], true)] {
            let mut r = once_read(p, 8);
            r.tier.lost.lock().unwrap().clear();
            if !wanted {
                r = once_read(&long(4), 8);
                r.request(p, false);
                r.tier.lost.lock().unwrap().clear();
            }
            r.request(&long(2), true);
            assert!(r.tier.lost.lock().unwrap().is_empty(), "{wanted}");
        }
        // the list stays short, the newest first
        let mut r = once_read(&a, 8);
        for salt in 0..LOST as i32 + 9 {
            r.request(&long(100 + salt), true);
            r.request(&long(1000 + salt), true);
        }
        assert_eq!(r.tier.lost.lock().unwrap().len(), LOST);
    }

    /// A prompt whose copy is slower than reading it is given up however often it comes back, so no request
    /// waits for it. One whose copy is faster is saved whole the second time, without a time limit.
    #[test]
    fn a_prompt_lost_before_is_saved_only_when_its_copy_is_faster_than_reading() {
        let (a, b) = (prompt(2 * 512 + 100, 1), prompt(2 * 512 + 50, 2));
        for behind in [true, false] {
            for pays in [true, false] {
                let mut r = rig(64 << 20, 4);
                if behind {
                    r.tier = r.tier.saving_behind();
                }
                // (reading takes 1.5 times as long as the copy, or two thirds of it)
                let all = r.tier.copy_bytes(2 * T);
                let to_host = if pays { all * 3 / (2 * 2 * T) + 1 } else { all * 2 / (3 * 2 * T) };
                r.tier.fix_rates(Rates { to_host, to_device: 100 << 30, prefill_rows: 1 });
                for turn in 0..4 {
                    for p in [&a, &b] {
                        r.request(p, true);
                        assert!(r.tier.unsaved);
                        let due = r.tier.due(&r.table, &prompt(700, 9), 0, 0.0);
                        assert_eq!(due, (pays && turn > 0).then_some(None), "{behind} {pays} {turn}");
                    }
                    if pays && turn == 1 {
                        break;
                    }
                    assert!(!r.tier.has_behind() && r.dev.down == 0 && r.cache.stats().held_rows == 0);
                }
            }
        }
        // a quick save has a time limit the first time; one that was cut there has none the next time
        let mut r = rig(64 << 20, 4);
        r.tier.fix_rates(Rates { to_host: 100 << 30, to_device: 100 << 30, prefill_rows: 1 });
        r.request(&a, true);
        assert!(r.tier.due(&r.table, &b, 0, 0.0).is_some_and(|most| most.is_some()));
        r.tier.note_lost(&r.table);
        assert_eq!(r.tier.due(&r.table, &b, 0, 0.0), Some(None));
    }

    #[test]
    fn the_digest_of_a_prompts_start_depends_on_every_id_of_it() {
        let a = prompt(1000, 1);
        let d = |p: &[i32], n| digests(p, &[n]);
        assert_eq!(d(&a, 600), d(&a[..600], 600));
        assert!(d(&a[..599], 600).is_empty() && digests(&a, &[]).is_empty());
        assert_eq!(digests(&a, &[600, 10]), [d(&a, 10), d(&a, 600)].concat());
        for i in [0, 1, 300, 599] {
            let mut b = a.clone();
            b[i] ^= 1;
            assert_ne!(d(&b, 600), d(&a, 600), "{i}");
        }
        let mut b = a.clone();
        b.swap(5, 6);
        assert_ne!(d(&b, 600), d(&a, 600));
    }

    #[test]
    fn a_save_that_was_cut_short_and_never_finished_leaves_no_rows_behind() {
        let mut r = rig(64 << 20, 4);
        let fast = r.tier.rates();
        r.tier.set_rates(Rates { to_host: 1 << 20, ..fast });
        let a1 = prompt(6 * 512 + 100, 1);
        r.request(&a1, true);
        // the idle save of a prompt that was prefilled once is cut short after some tiles
        let mut asked = 0;
        let rep = r
            .tier
            .save(&r.table, &mut r.dev, &mut || {
                asked += 1;
                asked > 2
            })
            .unwrap();
        assert!(rep.yielded);
        assert_eq!(r.cache.stats().entries, 1);
        // the request that cut it short is another conversation: the device loses the rest,
        // the request does not pay for it, and the rows already copied (nothing could ever
        // resume from them) are given back
        let b = prompt(2 * 512 + 50, 2);
        let (_, rep) = r.request(&b, true);
        assert_eq!(rep.save_bytes, 0);
        assert_eq!(r.cache.stats().entries, 0);
        assert_eq!(r.cache.stats().held_bytes, 0);
    }

    #[test]
    fn a_save_cut_short_by_a_waiting_request_goes_on_later_and_never_shows_half_a_tile() {
        let mut r = rig(64 << 20, 4);
        let a1 = prompt(6 * 512 + 100, 1);
        r.request(&a1, true);
        // a request is waiting after two "ring buffers": the save stops between pieces
        let mut asked = 0;
        let rep = r
            .tier
            .save(&r.table, &mut r.dev, &mut || {
                asked += 1;
                asked > 2
            })
            .unwrap();
        assert!(rep.yielded && !rep.complete);
        // whole tiles only: 16 pieces of 4 per tile
        assert_eq!(r.cache.stats().held_rows, 4 * 512);
        assert_eq!(r.cache.stats().yielded, 1);
        // the rest follows at the next idle call
        let rep = r.idle();
        assert!(rep.complete);
        assert_eq!(r.cache.stats().held_rows, 6 * 512);
        // and the entry restores exactly
        let mut r2 = rig_on(Arc::clone(&r.cache), 4, false, [7, 7]);
        let mut a2 = a1.clone();
        a2.extend(prompt(300, 5));
        let (resume, _) = r2.request(&a2, true);
        assert_eq!(resume, 6 * 512);
        let (rows, _) = Rig::cold(&a2, resume, 4);
        assert!(r2.dev.rows_of(0, resume) == rows);
    }

    /// A state larger than a slice, as the rings of a sliding window are, goes to host memory in as many
    /// slices as it needs, none of them longer than it was given, and comes back as it was.
    #[test]
    fn a_state_larger_than_a_slice_is_saved_in_parts() {
        assert_eq!(in_pieces(&[(5, 2 * PIECE + 3), (9, 0), (7, PIECE)]), [(5, PIECE), (5 + PIECE, PIECE), (5 + 2 * PIECE, 3), (7, PIECE)]);
        for most in [1, PIECE, 3 * PIECE + 5] {
            let mut r = rig(64 << 20, 1);
            r.tier = r.tier.saving_behind();
            let a = prompt(6 * 512 + 100, 1);
            r.request(&a, true);
            let (rows, state) = Rig::cold(&a, 6 * 512, 1);
            // another chat comes: nothing is copied for it but what it writes over
            r.tier.begin_request(&mut r.table, &mut r.dev, &prompt(700, 2), &[], true, false).unwrap();
            let (mut slices, whole) = (0, r.dev.down);
            assert!(r.tier.has_behind() && whole == 0, "{whole}");
            while r.tier.has_behind() {
                let before = r.dev.down;
                r.tier.save_behind(&mut r.dev, Goal::Rest(most), &mut || false).unwrap();
                let took = r.dev.down - before;
                assert!(took > 0 && took <= most.max(16 * 512), "{took} of {most}");
                // (a tile's pieces are 8 KiB in this test, a state's a [`PIECE`])
                slices += u64::from(took <= most.max(PIECE));
            }
            assert!(slices > 4096 / most.max(PIECE), "{slices} slices of {most}");
            let mut back = rig_on(Arc::clone(&r.cache), 1, false, [7, 7]);
            let next = [&a[..], &prompt(300, 4)].concat();
            assert!(back.tier.begin_request(&mut back.table, &mut back.dev, &next, &[], true, false).unwrap().is_some());
            assert!(back.dev.rows_of(0, 6 * 512) == rows && back.dev.state_of(0) == state, "{most}");
        }
    }

    /// A request waits for the save of another prompt only when that has a position it can go on from, past
    /// what the card offers, and the rest of the copy is the shorter way there.
    #[test]
    fn a_request_waits_for_a_save_only_when_it_can_go_on_from_it() {
        let long = prompt(6 * 512 + 100, 1);
        let shares = |rows: usize| [&long[..rows], &prompt(900, 5)].concat();
        let behind = || {
            let mut r = rig(64 << 20, 1);
            r.tier = r.tier.saving_behind();
            r.request(&long, true);
            r.tier.begin_request(&mut r.table, &mut r.dev, &prompt(700, 2), &[], true, false).unwrap();
            r.table.plan_from(&prompt(700, 2), &[], true, false, None);
            // (a part of it has arrived)
            r.tier.save_behind(&mut r.dev, Goal::Tiles(2), &mut || false).unwrap();
            assert!(r.tier.has_behind());
            r
        };
        // it shares three tiles, two of them there, and the one position is after six: no wait, no copy
        let mut r = behind();
        assert!(r.tier.behind_serves(&shares(3 * 512), &[], 0).is_none());
        let before = r.dev.down;
        assert!(r.tier.make_way(&r.table, &mut r.dev, &shares(3 * 512), &[], true, 0).is_ok() && r.tier.has_behind());
        assert_eq!(r.dev.down, before);
        // the whole prompt goes on, unless the card offers as much, or reading it again is faster
        let next = shares(long.len());
        assert!(r.tier.behind_serves(&next, &[], 0).is_some() && r.tier.behind_serves(&next, &[], 5 * 512).is_some());
        assert!(r.tier.behind_serves(&next, &[], 6 * 512).is_none());
        let rates = r.tier.rates();
        r.tier.set_rates(Rates { to_host: 1, ..rates });
        assert!(r.tier.behind_serves(&next, &[], 0).is_none());
        r.tier.set_rates(rates);
        r.tier.make_way(&r.table, &mut r.dev, &next, &[], true, 6 * 512).unwrap();
        assert!(r.tier.has_behind() && r.dev.down == before);
        r.tier.make_way(&r.table, &mut r.dev, &next, &[], true, 0).unwrap();
        assert!(!r.tier.has_behind() && r.dev.down > before);
    }

    /// Once the furthest position of a prompt behind is in host memory, a request that goes on from there
    /// leaves the older ones to come, whichever lane it goes to.
    #[test]
    fn a_request_does_not_wait_for_positions_before_the_one_it_goes_on_from() {
        let long = prompt(6 * 512 + 100, 1);
        let next = [&long[..], &prompt(300, 4)].concat();
        let mut r = rig(64 << 20, 2);
        r.tier = r.tier.saving_behind();
        r.request(&long, true);
        r.tier.begin_request(&mut r.table, &mut r.dev, &prompt(700, 2), &[], true, false).unwrap();
        r.table.plan_from(&prompt(700, 2), &[], true, false, None);
        let there = |r: &Rig| {
            let store = r.cache.inner.lock().unwrap();
            store.find([7, 7], T, &next, &[], true, true).map(|f| (f.pos, store.states_of(f.entry).len()))
        };
        while there(&r).is_none() {
            assert!(r.tier.behind_serves(&next, &[], 0).is_some());
            r.tier.save_behind(&mut r.dev, Goal::Rest(1), &mut || false).unwrap();
        }
        assert_eq!(there(&r), Some((6 * 512, 1)));
        assert!(r.tier.has_behind(), "the older position is still to come");
        let before = r.dev.down;
        assert!(r.tier.behind_serves(&next, &[], 0).is_none());
        r.tier.make_way(&r.table, &mut r.dev, &next, &[], true, 0).unwrap();
        assert!(r.tier.has_behind() && r.dev.down == before);
        // another lane goes on from it, and the rest comes later
        let mut lane = rig_on(Arc::clone(&r.cache), 2, false, [7, 7]);
        assert_eq!(lane.request(&next, true).0, 6 * 512);
        assert!(lane.dev.rows_of(0, 6 * 512) == Rig::cold(&next, 6 * 512, 2).0 && r.dev.down == before);
        r.tier.save_behind(&mut r.dev, Goal::Rest(u64::MAX), &mut || false).unwrap();
        assert!(!r.tier.has_behind() && there(&r) == Some((6 * 512, 2)));
    }

    /// The next request comes before the save behind the last one is done: it waits for the rows and the last
    /// position only, and the older positions not copied yet are given up and counted. The conversation goes
    /// on from its end as it would have.
    #[test]
    fn a_save_behind_gives_older_positions_up_for_the_next_request() {
        let long = prompt(9 * 512 + 100, 1);
        let next = [&long[..], &prompt(300, 4)].concat();
        for copied in [0, 9 * 32 * 1024 + 4096] {
            let mut r = rig(64 << 20, 4);
            r.tier = r.tier.saving_behind();
            r.request(&long, true);
            r.tier.begin_request(&mut r.table, &mut r.dev, &prompt(700, 2), &[], true, false).unwrap();
            let left = r.tier.behind.as_ref().unwrap().left.len() as u64;
            assert!(left == 4 && r.tier.behind_must());
            r.tier.save_behind(&mut r.dev, Goal::Rest(copied), &mut || false).unwrap();
            r.tier.end_with_must(&mut r.dev).unwrap();
            assert!(!r.tier.has_behind() && !r.tier.behind_must());
            let stats = r.cache.stats();
            assert!(stats.dropped_states > 0 && stats.dropped_states + stats.held_states == left, "{stats:?}");
            let state = r.tier.state_bytes;
            assert!(r.dev.down <= stats.held_rows * 64 + (stats.held_states + 1) * state, "{} for {stats:?}", r.dev.down);
            assert_eq!(stats.held_rows, 9 * 512);
            let mut lane = rig_on(Arc::clone(&r.cache), 4, false, [7, 7]);
            assert_eq!(lane.request(&next, true).0, 9 * 512);
            let (rows, state) = Rig::cold(&next, 9 * 512, 4);
            assert!(lane.dev.rows_of(0, 9 * 512) == rows);
            let at = lane.table.open().2.iter().find(|s| s.0 == 9).unwrap().1;
            assert!(lane.dev.state_of(at) == state);
        }
    }

    /// While a prompt behind lacks every position, a request may write to the slot of one its conversation
    /// can do without, and nothing is copied for that. Every other slot is copied first.
    #[test]
    fn a_request_writes_to_the_slot_of_a_position_that_can_go() {
        let mut r = rig(64 << 20, 4);
        r.tier = r.tier.saving_behind();
        r.request(&prompt(9 * 512 + 100, 1), true);
        r.tier.begin_request(&mut r.table, &mut r.dev, &prompt(700, 2), &[], true, false).unwrap();
        let left = r.tier.behind.as_ref().unwrap().left.clone();
        let slots: Vec<usize> = left.iter().map(|s| s.1).collect();
        assert_eq!(slots.len(), 4);
        // (one of its slots is free anyway: none is given up)
        r.tier.spare_one(&[&slots[..], &[99]].concat());
        assert!(slots.iter().all(|&s| r.tier.behind_needs(s)));
        // only the last position is there to write to: it stays
        r.tier.spare_one(&slots[3..]);
        assert!(r.tier.behind_needs(slots[3]));
        // (the one with the fewest rows behind the position before it, the first of them, and not the last)
        assert_eq!(left.iter().map(|s| s.0).collect::<Vec<_>>(), [2, 6, 8, 9]);
        r.tier.spare_one(&slots);
        assert_eq!(slots.iter().filter(|&&s| !r.tier.behind_needs(s)).collect::<Vec<_>>(), [&slots[0]]);
        r.tier.behind.as_mut().unwrap().left[0].0 = 3;
        r.tier.spare_one(&slots);
        assert!(r.tier.behind_needs(slots[0]) && !r.tier.behind_needs(slots[2]), "3 tiles, 3 and 2");
        r.tier.behind.as_mut().unwrap().left[0].0 = 2;
        r.tier.spare_one(&slots);
        // (a request that ends without writing there leaves it to be copied)
        r.tier.end_request(true, 0, 700, 700, 0.1);
        assert!(r.tier.behind_needs(slots[0]));
        r.tier.spare_one(&slots);
        r.tier.before_slot(&mut r.dev, slots[0]).unwrap();
        assert_eq!((r.dev.down, r.cache.stats().dropped_states), (0, 1));
        r.tier.before_slot(&mut r.dev, slots[1]).unwrap();
        assert!(r.dev.down > 0);
        r.tier.save_behind(&mut r.dev, Goal::Rest(u64::MAX), &mut || false).unwrap();
        assert!(!r.tier.has_behind());
        assert_eq!((r.cache.stats().held_states, r.cache.stats().dropped_states), (3, 1));
    }

    /// A request as an engine runs it that saves behind its first token, too short to wait for an older
    /// position. Returns the row it went on from and the bytes it waited for.
    fn request_behind(r: &mut Rig, p: &[i32]) -> (u64, u64) {
        let (down, rows) = (r.dev.down, p.len() as u64);
        let restored = r.tier.begin_request(&mut r.table, &mut r.dev, p, &[], true, false).unwrap();
        r.tier.save_behind(&mut r.dev, Goal::Tiles((rows + 40).div_ceil(T)), &mut || false).unwrap();
        let mut plan = r.table.plan_from(p, &[], true, false, restored);
        if r.tier.has_behind() {
            r.tier.spare_one(&r.table.may_write(&plan));
            r.table.spare_slots(&mut plan, |slot| r.tier.behind_needs(slot), 0);
        }
        r.dev.write_rows(p, plan.resume, rows);
        for &(k, slot) in &plan.captures {
            r.tier.before_slot(&mut r.dev, slot).unwrap();
            r.dev.write_state(p, k, slot);
        }
        let waited = r.dev.down - down;
        r.table.tiles_done(p, &[], rows / T);
        r.table.prefill_end(p, &[], rows);
        r.table.request_end(true, rows + 40);
        r.tier.end_request(true, plan.resume, rows + 40, rows - plan.resume, 0.5);
        (plan.resume, waited)
    }

    /// A chat of four turns, then another one: that one waits for the rows it writes over and for no older
    /// position. Once the card was idle, the chat goes on from any of its turns, edited two or three turns
    /// back. If the next chat comes at once, only what its last turns need is there, and an edited one reads
    /// more again; what it goes on from is right in every case.
    #[test]
    fn older_positions_wait_until_the_card_is_idle() {
        let all = prompt(8 * 512 + 100, 1);
        let turn = |n: usize| &all[..2 * n * 512 + 100];
        // positions of 124 MiB at 2.6 GiB/s, before a request that is read at 9,000 rows a second: none for a
        // prompt of 32K, some for one of 122K
        let rates = Rates { to_host: 2662 << 20, to_device: 1, prefill_rows: 9000 };
        let states = |rows| (1..=8).filter(|n| copies_within(QUICK_STATES, n * (124 << 20), rows, &rates)).count();
        assert_eq!((states(8_000), states(32_000), states(122_000)), (0, 0, 2));
        for idle in [true, false] {
            let mut r = rig(1 << 30, 8);
            r.tier = r.tier.saving_behind();
            // (all rows are copied in a tenth of the time they are read in)
            let to_host = 10 * r.tier.copy_bytes(8 * T) / (8 * T);
            r.tier.fix_rates(Rates { to_host, to_device: 100 << 30, prefill_rows: 1 });
            for n in 1..=4 {
                request_behind(&mut r, turn(n));
            }
            let (_, waited) = request_behind(&mut r, &prompt(8 * 512 + 100, 2));
            assert_eq!(waited, 8 * r.tier.rows.tile_bytes(), "the rows, and no position");
            if idle {
                assert!(r.idle().complete);
                // (the other chat needed one of eight slots for its own last position)
                assert_eq!(r.cache.stats().dropped_states, 1, "the others are postponed, and not dropped");
            }
            request_behind(&mut r, &prompt(8 * 512 + 100, 3));
            assert!(r.idle().complete);
            for back in [1, 2, 3] {
                // (the text of a turn that is edited differs from the end of the turn before it on)
                let edited = [turn(4 - back), &prompt(700, 40 + back as i32)].concat();
                let mut lane = rig_on(Arc::clone(&r.cache), 8, false, [7, 7]);
                let (resume, _) = lane.request(&edited, true);
                println!("idle {idle}, edited {back} turn(s) back: goes on from row {resume} of {}", edited.len());
                assert!(if idle { resume == turn(4 - back).len() as u64 / T * T } else { resume <= turn(4 - back).len() as u64 });
                if resume > 0 {
                    let (rows, state) = Rig::cold(&edited, resume, 8);
                    assert!(lane.dev.rows_of(0, resume) == rows && lane.resume_state(resume) == state);
                }
            }
        }
    }

    /// A prompt behind that is the start of one host memory holds already: only its positions are to come.
    #[test]
    fn a_prompt_behind_may_be_shorter_than_what_host_memory_holds() {
        let long = prompt(7 * 512 + 100, 1);
        let mut first = rig(64 << 20, 2);
        first.request(&long, true);
        assert!(first.idle().complete);
        let mut r = rig_on(Arc::clone(&first.cache), 2, false, [7, 7]);
        r.tier = r.tier.saving_behind();
        // (it reads the start of the long one anew: its last position is after five tiles)
        r.tier.set_rates(Rates { to_device: 1, ..first.tier.rates() });
        r.request(&long[..6 * 512], true);
        r.tier.set_rates(first.tier.rates());
        r.tier.begin_request(&mut r.table, &mut r.dev, &prompt(700, 2), &[], true, false).unwrap();
        r.table.plan_from(&prompt(700, 2), &[], true, false, None);
        assert!(r.tier.has_behind());
        // (one goes on from a position before the last row it shares: here the one after five tiles)
        for (rows, serves) in [(long.len(), true), (6 * 512, true), (5 * 512 + 9, true), (3 * 512, false)] {
            assert_eq!(r.tier.behind_serves(&long[..rows], &[], 0).is_some(), serves, "{rows}");
        }
        r.tier.save_behind(&mut r.dev, Goal::Rest(u64::MAX), &mut || false).unwrap();
        assert!(!r.tier.has_behind());
        let next = &long[..5 * 512 + 9];
        let mut lane = rig_on(Arc::clone(&r.cache), 2, false, [7, 7]);
        assert_eq!(lane.request(next, true).0, 5 * 512);
        assert!(lane.dev.rows_of(0, 5 * 512) == Rig::cold(next, 5 * 512, 2).0);
    }

    /// Slices of any size save what one save does, each of them a whole tile or state at least, and the
    /// request they were for reports them.
    #[test]
    fn a_save_in_slices_ends_with_the_whole_prompt_saved() {
        let (a, b) = (prompt(9 * 512 + 100, 1), prompt(2 * 512, 2));
        for bytes in [1, 5_000, 40_000, u64::MAX] {
            let (mut r, mut whole) = (rig(64 << 20, 4), rig(64 << 20, 4));
            r.request(&a, true);
            whole.request(&a, true);
            whole.idle();
            let mut slices = 0;
            assert!(!r.tier.saves_first(&r.table, &a, &[], true), "its own next turn drops nothing");
            while r.tier.saves_first(&r.table, &b, &[], true) {
                r.tier.save_slice(&r.table, &mut r.dev, bytes).unwrap();
                r.tier.ahead.ms = 0.0; // (this machine may be slow: the time they have is checked below)
                slices += 1;
                assert!(slices <= 9 + 4, "{bytes}");
            }
            assert!(slices > 0 && !r.tier.has_unsaved());
            let (one, other) = (r.cache.stats(), whole.cache.stats());
            assert_eq!((one.held_rows, one.held_bytes, one.entries), (other.held_rows, other.held_bytes, other.entries), "{bytes}");
            let (_, rep) = r.request(&b, true);
            assert_eq!(rep.save_bytes, other.save_bytes);
            let (resume, _) = r.request(&[&a[..], &prompt(300, 5)].concat(), true);
            assert_eq!(resume, 9 * 512);
        }
        // Slices have the time a whole save has: past it a prompt read once goes, one that was gone on
        // with is saved.
        for turns in [1, 2] {
            let mut r = rig(64 << 20, 4);
            for _ in 0..turns {
                r.request(&a, true);
            }
            r.tier.save_slice(&r.table, &mut r.dev, 1).unwrap();
            r.tier.ahead.ms = 1e6;
            assert_eq!(r.tier.saves_first(&r.table, &b, &[], true), turns == 2);
            r.request(&b, true);
            assert!(r.cache.stats().held_rows == if turns == 2 { 9 * 512 } else { 0 }, "{turns}");
        }
    }

    /// Slices of any size bring back what one restore does; another request in the middle of them finds
    /// what the device then holds, and a damaged tile is never gone on from.
    #[test]
    fn a_restore_in_slices_ends_with_the_whole_prompt_back() {
        // (behind a short prompt the end of the long one is still on the device)
        let (a, bs) = (prompt(9 * 512 + 100, 1), [prompt(2 * 512 + 9, 2), prompt(10 * 512 + 9, 2)]);
        let next = [&a[..], &prompt(300, 5)].concat();
        let slice = |r: &mut Rig, p: &[i32], bytes| {
            let more = r.tier.restores_first(&r.table, p, &[], true, 0, bytes);
            if more {
                r.tier.restore_slice(&mut r.table, &mut r.dev, p, &[], true, 0, bytes).unwrap();
            }
            more
        };
        let lost = |b: &[i32]| {
            let mut r = rig(64 << 20, 4);
            r.request(&a, true);
            r.idle();
            r.request(b, true);
            r.idle();
            r
        };
        for (b, bytes) in bs.iter().flat_map(|b| [1, 5_000, 100_000, u64::MAX].map(|n| (b, n))) {
            let (mut r, mut whole) = (lost(b), lost(b));
            let (rows, one) = whole.request(&next, true);
            let mut slices = 0;
            while slice(&mut r, &next, bytes) {
                slices += 1;
                assert!(slices <= 9, "{bytes}");
            }
            assert_eq!(slices > 0, bytes < u64::MAX);
            let (resume, rep) = r.request(&next, true);
            assert_eq!((resume, rep.tier, rep.restore_bytes), (rows, one.tier, one.restore_bytes), "{bytes}");
            assert_eq!((resume, r.cache.stats().restores, r.cache.stats().restore_bytes), (9 * 512, 1, one.restore_bytes));
            assert!(r.dev.rows_of(0, resume) == Rig::cold(&a, resume, 4).0);
            assert!(!slice(&mut r, &next, bytes), "the device holds it");
        }
        // Given up after some slices: the old chat, the new one and a third go on right.
        for (b, n) in bs.iter().flat_map(|b| [1, 2, 3].map(|n| (b, n))) {
            for (other, rows) in [(&next, 9 * 512), (&[&b[..], &prompt(600, 7)].concat(), b.len() as u64 / 512 * 512), (&prompt(3_000, 8), 0)] {
                let mut r = lost(b);
                for _ in 0..n {
                    assert!(slice(&mut r, &next, 1));
                }
                let held = r.table.held().0.to_vec();
                assert!(held == next[..held.len()] && (held.is_empty() || r.dev.rows_of(0, held.len() as u64) == Rig::cold(&a, held.len() as u64, 4).0));
                assert_eq!(held.len(), if b.len() > a.len() { n * 512 } else if n == 3 { 9 * 512 } else { 0 });
                let (resume, _) = r.request(other, true);
                assert_eq!(resume, rows);
                if resume > 0 {
                    let (rows, state) = Rig::cold(other, resume, 4);
                    assert!(r.dev.rows_of(0, resume) == rows && r.resume_state(resume) == state);
                }
            }
        }
        // A tile that changed in host memory.
        let mut r = lost(&bs[1]);
        {
            let mut store = r.cache.inner.lock().unwrap();
            let found = store.find(r.tier.id, 512, &next, &[], true, true).unwrap();
            let at = store.begin_read(found.entry, found.tiles).unwrap().rows[3] as *mut u8;
            // SAFETY: the tile is the store's and nobody else reads it now.
            unsafe { *at ^= 4 };
            store.end_read(found.entry, true);
        }
        let mut slices = 0;
        while slice(&mut r, &next, 1) {
            slices += 1;
        }
        assert_eq!((slices, r.table.held().0.len(), r.cache.stats().entries), (4, 0, 1));
        assert_eq!(r.request(&next, true).0, 0);
    }

    #[test]
    fn a_failed_copy_leaves_no_entry_and_no_device_state_to_read() {
        let mut r = rig(64 << 20, 4);
        let a1 = prompt(4 * 512 + 100, 1);
        r.request(&a1, true);
        r.dev.fail_next = true;
        assert!(r.tier.save(&r.table, &mut r.dev, &mut || false).is_err());
        assert_eq!(r.cache.stats().entries, 0);
        assert_eq!(r.cache.stats().held_bytes, 0);
        // a restore that fails drops the entry and everything the table held
        r.tier.unsaved = true;
        r.idle();
        assert_eq!(r.cache.stats().entries, 1);
        let mut r2 = rig_on(Arc::clone(&r.cache), 4, false, [7, 7]);
        let mut a2 = a1.clone();
        a2.extend(prompt(300, 5));
        r2.dev.fail_next = true;
        assert!(r2
            .tier
            .begin_request(&mut r2.table, &mut r2.dev, &a2, &[], true, false)
            .is_err());
        assert_eq!(r2.cache.stats().entries, 0);
        assert!(r2.table.held_slots().is_empty());
        assert_eq!(r2.table.plan(&a2, &[], true, false).resume, 0);
    }

    #[test]
    fn one_changed_bit_in_host_memory_drops_the_saved_copy_and_the_prompt_is_read_again() {
        // a bit of the first tile's rows, of the last one's, of the state, and of the rings
        for (n, place) in ["first rows", "last rows", "state", "rings"].into_iter().enumerate() {
            let mut r = rig_on(Arc::new(SharedCache::new(64 << 20, 0, false, false)), 4, true, [7, 7]);
            let a1 = prompt(4 * 512 + 100, 1);
            r.request(&a1, true);
            r.idle();
            let mut a2 = a1.clone();
            a2.extend(prompt(300, 5));
            let flip = |bit: u8| {
                let mut store = r.cache.inner.lock().unwrap();
                let (id, tiles) = store.find(r.tier.id, T, &a2, &[], true, true).map(|f| (f.entry, f.tiles)).unwrap();
                let v = store.begin_read(id, tiles).unwrap();
                let at = [v.rows[0], v.rows[tiles as usize - 1], v.state, v.ring.unwrap().0][n] as *mut u8;
                unsafe { *at.add(1000) ^= bit };
                store.end_read(id, true);
            };
            // changed and changed back: the copy is whole, and it is used
            flip(1 << 6);
            flip(1 << 6);
            let mut good = rig_on(Arc::clone(&r.cache), 4, true, [7, 7]);
            assert_eq!(good.request(&a2, true).1.tier, Tier::Host, "{place}");
            flip(1 << 6);
            let mut bad = rig_on(Arc::clone(&r.cache), 4, true, [7, 7]);
            let took = bad.tier.begin_request(&mut bad.table, &mut bad.dev, &a2, &[], true, false);
            assert_eq!(took.unwrap(), None, "{place}");
            assert_eq!((r.cache.stats().entries, r.cache.stats().held_bytes), (0, 0), "{place}");
            assert!(bad.table.held_slots().is_empty());
            assert_eq!(bad.table.plan(&a2, &[], true, false).resume, 0, "{place}");
        }
        let mut data: Vec<u8> = (0..300u32).map(|i| (i * 7) as u8).collect();
        for n in [0, 1, 8, 63, 64, 65, 300] {
            let sum = bytes_sum(&data[..n]);
            assert!((0..n * 8).all(|bit| {
                data[bit / 8] ^= 1 << (bit % 8);
                let other = bytes_sum(&data[..n]);
                data[bit / 8] ^= 1 << (bit % 8);
                other != sum
            }));
            assert!(n == 300 || bytes_sum(&data[..n + 1]) != sum);
        }
        assert!(block_sum(&[1, 2, 3], 1, 2) != block_sum(&[1, 2, 7], 1, 2) && block_sum(&[1], 0, 2).is_none());
    }

    #[test]
    fn a_copy_that_would_take_longer_than_the_prefill_is_not_made() {
        let mut r = rig(64 << 20, 4);
        let a1 = prompt(4 * 512 + 100, 1);
        r.request(&a1, true);
        r.idle();
        let mut r2 = rig_on(Arc::clone(&r.cache), 4, false, [7, 7]);
        // a link so slow that prefilling 2048 rows is faster than copying them
        r2.tier.set_rates(Rates {
            to_host: 1,
            to_device: 1,
            prefill_rows: 6500,
        });
        let mut a2 = a1.clone();
        a2.extend(prompt(300, 5));
        assert_eq!(r2.request(&a2, true), (0, TierReport::default()));
        assert_eq!(r2.dev.up, 0);
    }

    #[test]
    fn a_full_cache_evicts_and_a_prefix_larger_than_the_budget_is_not_saved() {
        // room for about six tiles and their states
        let tile_bytes = FakeDev::new(1, false).layout.tile_bytes();
        let seg = HostCache::charge_of(tile_bytes);
        let state = HostCache::charge_of(4608);
        let mut r = rig(6 * seg + 6 * state, 2);
        let a = prompt(3 * 512 + 100, 1);
        r.request(&a, true);
        assert!(r.idle().complete);
        let b = prompt(3 * 512 + 100, 2);
        r.request(&b, true);
        assert!(r.idle().complete);
        assert_eq!(r.cache.stats().entries, 2);
        // a third conversation has the room of the positions the first two can do without
        r.request(&prompt(3 * 512 + 100, 3), true);
        assert!(r.idle().complete);
        let st = r.cache.stats();
        assert_eq!((st.entries, st.evictions, st.held_states), (3, 0, 3));
        assert!(st.dropped_states > 0);
        // a fourth: the one used least recently leaves
        r.request(&prompt(3 * 512 + 100, 5), true);
        assert!(r.idle().complete);
        let st = r.cache.stats();
        assert_eq!((st.entries, st.evictions), (3, 1));
        assert!(st.held_bytes <= st.budget_bytes);
        // a prefix that cannot fit at all is not saved, evicts nothing and fails no request
        let big = prompt(12 * 512 + 100, 4);
        let (resume, _) = r.request(&big, true);
        assert_eq!(resume, 0);
        let rep = r.idle();
        assert!(!rep.complete && rep.bytes == 0);
        let st = r.cache.stats();
        assert_eq!((st.entries, st.refused), (3, 1));
    }

    #[test]
    fn a_next_turn_fits_a_nearly_full_cache_when_only_its_new_part_does() {
        let tile_bytes = FakeDev::new(1, false).layout.tile_bytes();
        let seg = HostCache::charge_of(tile_bytes);
        let state = HostCache::charge_of(4608);
        // the first turn leaves four tiles and three kept positions; the budget has room for
        // exactly what the next turn adds (two tiles, two positions) and not a byte more
        let cache = Arc::new(SharedCache::new(
            4 * seg + 3 * state + 2 * seg + 2 * state,
            0,
            false,
            false,
        ));
        let mut r = rig_on(Arc::clone(&cache), 4, false, [7, 7]);
        let a1 = prompt(4 * 512 + 100, 1);
        r.request(&a1, true);
        assert!(r.idle().complete);
        assert_eq!(cache.stats().held_bytes, 4 * seg + 3 * state);
        let mut a2 = a1.clone();
        a2.extend(prompt(1100, 5));
        assert_eq!(r.request(&a2, true).0, 4 * 512);
        // The save is charged for the two tiles and the two positions it adds. The positions
        // the entry keeps are in the ledger already: charged again, the save would not fit, the
        // entry would stay at the first turn and the conversation would prefill on its return.
        let rep = r.idle();
        assert!(rep.complete);
        assert_eq!(rep.bytes, 2 * tile_bytes + 2 * 4608);
        let st = cache.stats();
        assert_eq!((st.entries, st.refused, st.evictions), (1, 0, 0));
        assert_eq!(st.held_rows, 6 * 512);
        assert!(st.held_bytes <= st.budget_bytes);
        // it comes back from host memory at its last kept position after the card was released
        let mut r2 = rig_on(Arc::clone(&cache), 4, false, [7, 7]);
        let mut a3 = a2.clone();
        a3.extend(prompt(300, 6));
        let (resume, rep) = r2.request(&a3, true);
        assert_eq!((resume, rep.tier), (6 * 512, Tier::Host));
    }

    #[test]
    fn a_request_after_the_rows_were_zeroed_gets_nothing_copied_back() {
        let mut r = rig(64 << 20, 4);
        let a1 = prompt(6 * 512 + 100, 1);
        r.request(&a1, true);
        assert!(r.idle().complete);
        let b = prompt(3 * 512 + 50, 2);
        r.request(&b, true);
        r.idle();
        // the reset zeroed the K/V rows before this request: its plan forgets the table and
        // prefills everything, so nothing is copied for it
        let mut a2 = a1.clone();
        a2.extend(prompt(700, 5));
        let restored = r
            .tier
            .begin_request(&mut r.table, &mut r.dev, &a2, &[], true, true)
            .unwrap();
        assert!(restored.is_none());
        assert_eq!(r.dev.up, 0);
        let plan = r.table.plan_from(&a2, &[], true, true, restored);
        assert_eq!(plan.resume, 0);
        // the entry is still there for the turn after it
        assert_eq!(r.cache.stats().entries, 2);
    }

    #[test]
    fn the_identity_ignores_device_addresses_and_follows_everything_that_must_match() {
        /// One engine's layout: the K/V caches at `at`, with these dimensions; a kept
        /// position's state ranges and the drafter rings as `(address, bytes)`.
        #[derive(Clone)]
        struct L {
            names: Vec<&'static str>,
            at: Vec<u64>,
            dims: (u64, u64, u64, u64, u64),
            state: Vec<(u64, u64)>,
            ring: Vec<(u64, u64)>,
        }
        fn fingerprint(l: &L) -> String {
            let (chunks, chunk_rows, heads, row_bytes, tile) = l.dims;
            let rows = RowLayout::new(
                l.at.clone(),
                chunks * heads * chunk_rows * row_bytes,
                chunks,
                chunk_rows,
                heads,
                row_bytes,
                tile,
            )
            .unwrap();
            let names: Vec<String> = l.names.iter().map(|n| n.to_string()).collect();
            layout_fingerprint(&names, &rows.into(), &l.state, &l.ring)
        }
        let id = |l: &L| identity_of("the engine", &fingerprint(l));
        let base = L {
            names: vec!["L0_kcache", "L0_vcache"],
            at: vec![0x1000_0000, 0x1400_0000],
            dims: (2, 4096, 2, 16, 512),
            state: vec![(0x2000_0000, 4096), (0x2000_1000, 512)],
            ring: vec![(0x3000_0000, 8192)],
        };
        // the same engine loaded again with every buffer somewhere else: the same identity,
        // so it finds the entries it saved before
        let moved = L {
            at: vec![0x7700_0000, 0x5500_0000],
            state: vec![(0x9000_0000, 4096), (0x4000_0000, 512)],
            ring: vec![(0x1234_5000, 8192)],
            ..base.clone()
        };
        assert_eq!(fingerprint(&moved), fingerprint(&base));
        assert_eq!(id(&moved), id(&base));
        // no address is in what is hashed
        let text = fingerprint(&base);
        for addr in [
            0x1000_0000u64,
            0x1400_0000,
            0x2000_0000,
            0x2000_1000,
            0x3000_0000,
        ] {
            assert!(
                !text.contains(&addr.to_string()) && !text.contains(&format!("{addr:x}")),
                "{text}"
            );
        }
        // each thing that must match for the bytes to mean the same changes it
        let with = |f: &dyn Fn(&mut L)| {
            let mut l = base.clone();
            f(&mut l);
            id(&l)
        };
        let others = [
            // the number of caches
            with(&|l| {
                l.names.push("L1_kcache");
                l.at.push(0x1800_0000);
            }),
            // their order
            with(&|l| l.names.swap(0, 1)),
            // another cache in the same place
            with(&|l| l.names[1] = "L1_kcache"),
            // chunks, rows of a chunk, heads, row bytes, tile
            with(&|l| l.dims.0 = 4),
            with(&|l| l.dims.1 = 8192),
            with(&|l| l.dims.2 = 4),
            with(&|l| l.dims.3 = 32),
            with(&|l| l.dims.4 = 256),
            // the size of a state range, their order, their number
            with(&|l| l.state[0].1 = 8192),
            with(&|l| l.state.swap(0, 1)),
            with(&|l| l.state.push((0x2000_2000, 512))),
            // the rings: their size, and whether there are any
            with(&|l| l.ring[0].1 = 16384),
            with(&|l| l.ring.clear()),
        ];
        for (i, other) in others.iter().enumerate() {
            assert_ne!(*other, id(&base), "change {i} left the identity as it was");
            for (j, third) in others.iter().enumerate().skip(i + 1) {
                assert_ne!(other, third, "changes {i} and {j} give one identity");
            }
        }
        // and so does anything else that decides the bytes (the engine's own text)
        assert_ne!(
            identity_of("another engine", &fingerprint(&base)),
            id(&base)
        );
    }

    #[test]
    fn the_first_copies_ask_for_their_buffer_and_an_engine_that_cannot_have_it_gets_no_tier() {
        use std::sync::atomic::{AtomicU64, Ordering};
        const MIB: u64 = 1 << 20;
        // a made-up host: what it has, less what the store has mapped
        static HOST: AtomicU64 = AtomicU64::new(0);
        fn available(held: u64) -> u64 {
            HOST.load(Ordering::Relaxed).saturating_sub(held)
        }
        HOST.store(64 * MIB, Ordering::Relaxed);
        let cache = Arc::new(SharedCache::on_host(64 * MIB, 0, available));
        let mut r = rig_on(Arc::clone(&cache), 4, false, [7, 7]);
        // the buffer is one huge page here (these caches are small); with room it is taken,
        // the rates are measured, and nothing of it is left
        r.tier.calibrate(&mut r.dev).unwrap();
        assert!(r.dev.down > 0 && r.dev.up == r.dev.down);
        assert_eq!(cache.stats().held_bytes, 0);
        // a conversation is saved
        let p = prompt(3 * 512 + 100, 1);
        r.request(&p, true);
        assert!(r.idle().complete);
        let held = cache.stats().held_bytes;
        assert!(held >= 4 * MIB);
        // The engine is loaded again on a host that has 1 MiB left beside the store: less than
        // the buffer. The store gives way: a position its entry can do without leaves, and the
        // copies are made.
        HOST.store(held + MIB, Ordering::Relaxed);
        let mut r2 = rig_on(Arc::clone(&cache), 4, false, [7, 7]);
        r2.tier.calibrate(&mut r2.dev).unwrap();
        assert!(r2.dev.down > 0);
        assert_eq!(
            (
                cache.stats().entries,
                cache.stats().dropped_states,
                cache.stats().held_bytes
            ),
            (1, 1, held - 2 * MIB)
        );
        // A host that cannot hold the buffer even with the store empty: refused with the
        // numbers before a byte is copied. The engine then serves without the tier.
        HOST.store(MIB, Ordering::Relaxed);
        let mut r3 = rig_on(Arc::clone(&cache), 4, false, [7, 7]);
        let e = r3.tier.calibrate(&mut r3.dev).unwrap_err();
        assert!(
            e.contains("the buffer of its first copies needs 0.00 GiB of host memory, and 0.00 GiB are available now"),
            "{e}"
        );
        assert_eq!((r3.dev.down, r3.dev.up), (0, 0));
        // what a server plans for these copies beside its store
        assert_eq!(first_copies_bytes(), 128 * MIB);
    }

    #[test]
    fn the_identity_follows_the_fp8_table_a_load_reads_wherever_it_is_found() {
        use crate::engine::fp8_pack::{
            act_path_with, act_table_id, default_fp8_dir, ACT_TABLE_FILE,
        };
        let root = std::env::temp_dir().join(format!("gaudium-fp8-id-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let model = root.join("models").join("M");
        let default_place = default_fp8_dir(&model).join(ACT_TABLE_FILE);
        let by_env = root.join("from-env").join("scales.txt");
        let by_setting = root.join("from-setting").join("scales.txt");
        let write = |path: &std::path::Path, k: i32| {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(
                path,
                format!("L0_h {k} 12.5 1.25\nL0_core 2 7 0.5\nL0_h2 3 12 1\nL0_m 1 3 0.25\n"),
            )
            .unwrap();
        };
        for p in [&default_place, &by_env, &by_setting] {
            write(p, 3);
        }
        // the identity of the engine a load gives, from the table that load reads: resolved as
        // the load resolves it, parsed as the load parses it
        let id = |cfg: &Qwen3Config, env: &dyn Fn(&str) -> Option<PathBuf>| {
            let path = act_path_with(cfg, env);
            let act = crate::fp8::load_act_scales(&path).unwrap();
            (
                path,
                identity_of(
                    &format!("the engine|fp8=table={}", act_table_id(&act)),
                    "the layout",
                ),
            )
        };
        let no_env = |_: &str| -> Option<PathBuf> { None };
        let env = {
            let by_env = by_env.clone();
            move |name: &str| (name == "GAUDIUM_FP8_ACT").then(|| by_env.clone())
        };
        let plain = Qwen3Config::new(model.clone(), root.join("kernels"));
        let mut set = plain.clone();
        set.fp8_act = Some(by_setting.clone());
        // (configuration, environment, the file that load reads, the two it does not)
        type Env<'a> = &'a dyn Fn(&str) -> Option<PathBuf>;
        type Case<'a> = (&'a Qwen3Config, Env<'a>, &'a PathBuf, [&'a PathBuf; 2]);
        let cases: [Case; 3] = [
            (&set, &env, &by_setting, [&by_env, &default_place]),
            (&plain, &env, &by_env, [&by_setting, &default_place]),
            (&plain, &no_env, &default_place, [&by_setting, &by_env]),
        ];
        for (cfg, env, read, others) in cases {
            for p in [&default_place, &by_env, &by_setting] {
                write(p, 3);
            }
            let (path, before) = id(cfg, env);
            assert_eq!(&path, read);
            // a table that the load does not read changes nothing
            for other in others {
                write(other, 5);
            }
            assert_eq!(id(cfg, env).1, before, "{}", read.display());
            // the one it reads, with another scale: another engine
            write(read, 4);
            assert_ne!(id(cfg, env).1, before, "{}", read.display());
            // the same scales again: the same engine, whenever the file was written
            write(read, 3);
            assert_eq!(id(cfg, env).1, before, "{}", read.display());
        }
        // the same scales give one identity wherever the table lies; a BF16 load names none
        for p in [&default_place, &by_env, &by_setting] {
            write(p, 3);
        }
        assert_eq!(id(&set, &env).1, id(&plain, &no_env).1);
        assert_eq!(act_table_id(&std::collections::BTreeMap::new()), "none");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_identity_follows_the_drafter_s_fp8_files() {
        use crate::engine::step_opts::StepOpts;
        let root = std::env::temp_dir().join(format!("gaudium-drafter-id-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let draft = root.join("Drafter-b16");
        let fp8_dir = spec::dspine::default_fp8_dir(&draft);
        std::fs::create_dir_all(&draft).unwrap();
        std::fs::create_dir_all(&fp8_dir).unwrap();
        let table = fp8_dir.join(spec::dspine::ACT_TABLE_FILE);
        let opts = StepOpts::default();
        // no table: named as absent
        let none = drafter_fp8_text(&draft, &opts);
        assert!(none.starts_with("table=absent|"), "{none}");
        std::fs::write(&table, "ds_L0_x 3 12 1\n").unwrap();
        let first = drafter_fp8_text(&draft, &opts);
        assert_ne!(first, none);
        // another scale in the table, or another cached matrix beside it: another text
        std::fs::write(&table, "ds_L0_x 4 12 1\n").unwrap();
        let second = drafter_fp8_text(&draft, &opts);
        assert_ne!(second, first);
        std::fs::write(fp8_dir.join("W-0123.w8"), [1u8, 2, 3]).unwrap();
        let third = drafter_fp8_text(&draft, &opts);
        assert_ne!(third, second);
        // a table the run options name is the one that counts
        let elsewhere = root.join("elsewhere").join("ds.txt");
        std::fs::create_dir_all(elsewhere.parent().unwrap()).unwrap();
        std::fs::write(&elsewhere, "ds_L0_x 3 12 1\n").unwrap();
        let named = StepOpts {
            draft_fp8_act: Some(elsewhere.clone()),
            ..StepOpts::default()
        };
        let by_option = drafter_fp8_text(&draft, &named);
        assert_ne!(by_option, third);
        std::fs::write(&table, "ds_L0_x 9 12 1\n").unwrap();
        assert_eq!(drafter_fp8_text(&draft, &named), by_option);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn today_s_tuning_values() {
        // pinned here, not in a law: each may change with measurements
        use crate::synapse::xfer::{COPY_THREADS, RING_BUFS, RING_BUF_BYTES, SAVE_THREADS};
        assert_eq!(IDLE_GRACE, std::time::Duration::from_millis(30));
        assert_eq!((RING_BUFS, RING_BUF_BYTES), (4, 64 << 20));
        assert_eq!((COPY_THREADS, SAVE_THREADS), (2, 6));
        assert_eq!(
            (ROUND_TILES, RATE_MIN_BYTES, CALIBRATE_BYTES),
            (64, 32 << 20, 128 << 20)
        );
        assert_eq!(crate::verified::hc_default_share(), 4);
        // a prompt continues an entry when it shares at least as many tiles as it drops
        use crate::verified::hc_continues;
        assert!(hc_continues(5, 6) && hc_continues(3, 6) && !hc_continues(2, 6));
        // a request pays for a save only of a conversation whose last request took rows over
        use crate::verified::hc_must_flush;
        assert!(hc_must_flush(true, 512, 0, 2048) && !hc_must_flush(true, 0, 0, 2048));
        // the rings are copied when the entry has no image, or one that does not reach its
        // last kept position; a save is whole only when neither is the case
        use crate::verified::hc_ring_short;
        assert!(hc_ring_short(false, 6, 6) && hc_ring_short(true, 4, 6));
        assert!(!hc_ring_short(true, 6, 6) && !hc_ring_short(true, 8, 6));
        assert!(hc_saved_whole(true, 8192, true, 6, 6) && hc_saved_whole(true, 0, false, 0, 6));
        assert!(!hc_saved_whole(true, 8192, true, 4, 6) && !hc_saved_whole(false, 0, false, 0, 6));
        // ... and copied back unless the device's rings are that image already
        assert!(hc_ring_restore(8192, true, false) && !hc_ring_restore(8192, true, true));
        // a restore with an image takes the image's first valid position, one without takes
        // the resume point
        assert_eq!(hc_ring_floor(8192, true, 700, 2048), 700);
        assert_eq!(hc_ring_floor(8192, false, 700, 2048), 2048);
        assert_eq!(hc_ring_floor(0, true, 700, 2048), 2048);
        // tiles of a batch count as copied one whole tile at a time (4 pieces to a tile)
        let copied = |done| (0..3).take_while(|&i| hc_tile_copied(i, 4, done)).count();
        assert_eq!(
            (copied(0), copied(3), copied(4), copied(11), copied(12)),
            (0, 0, 1, 2, 3)
        );
        // a copy wins when it takes less time than the prefill it replaces: 2 GiB at
        // 14 GiB/s against 32,256 rows at 6,500 rows per second
        assert!(hc_copy_wins(2 << 30, 14 << 30, 32_256, 6_500));
        assert!(!hc_copy_wins(2 << 30, 100 << 20, 512, 6_500));
    }

    #[test]
    fn row_layout_follows_the_caches_chunk_by_chunk_and_head_by_head() {
        let l =
            RowLayout::new(vec![1000, 900_000], 2 * 2 * 4096 * 16, 2, 4096, 2, 16, 512).unwrap();
        assert_eq!(l.tile_bytes(), 2 * 2 * 512 * 16);
        assert_eq!((l.pieces_per_tile(), l.tiles()), (4, 16));
        let mut p = Vec::new();
        // tile 9: chunk 1, rows 512..1024 of it
        l.tile_pieces(9, std::ptr::null_mut(), &mut p).unwrap();
        let chunk = 2 * 4096 * 16u64;
        assert_eq!(
            p.iter().map(|x| (x.dev, x.len)).collect::<Vec<_>>(),
            vec![
                (1000 + chunk + 512 * 16, 8192),
                (1000 + chunk + (4096 + 512) * 16, 8192),
                (900_000 + chunk + 512 * 16, 8192),
                (900_000 + chunk + (4096 + 512) * 16, 8192),
            ]
        );
        assert_eq!(p[3].host as usize, 3 * 8192);
        // row 0 of a cache and head at a place of its own: the same host bytes in the same order
        let two = l.clone().with_first_row(vec![5, 6, 7, 8]).unwrap();
        assert_eq!((two.pieces_per_tile(), two.tile_bytes()), (8, l.tile_bytes()));
        for t in [0, 9] {
            let (mut one, mut p) = (Vec::new(), Vec::new());
            l.tile_pieces(t, std::ptr::null_mut(), &mut one).unwrap();
            two.tile_pieces(t, std::ptr::null_mut(), &mut p).unwrap();
            for (i, (whole, p)) in one.iter().zip(p.chunks(2)).enumerate() {
                assert_eq!((p[0].dev, p[0].len), (if t == 0 { 5 + i as u64 } else { whole.dev }, 16));
                assert_eq!((p[1].dev, p[0].len + p[1].len), (whole.dev + 16, whole.len));
                assert_eq!((p[0].host as usize, p[1].host as usize), (whole.host as usize, whole.host as usize + 16));
            }
        }
        assert!(l.clone().with_first_row(vec![5, 6, 7]).is_err());
        // layouts the copies cannot follow are refused with the reason
        assert!(RowLayout::new(vec![0], 2 * 2 * 4096 * 16, 2, 4096, 2, 16, 384).is_err());
        assert!(RowLayout::new(vec![0], 12345, 2, 4096, 2, 16, 512).is_err());
        assert!(RowLayout::new(vec![], 0, 2, 4096, 2, 16, 512).is_err());
        // [kv8] FP8 caches permute V rows in 256-row blocks: a 128-row tile would split one
        let fp8 = crate::verified::kv_vperm_rows(crate::verified::KvDtype::KvFp8);
        assert!(RowLayout::with_block(vec![0], 2 * 2 * 4096 * 16, 2, 4096, 2, 16, 128, fp8).is_err());
        assert!(RowLayout::with_block(vec![0], 2 * 2 * 4096 * 16, 2, 4096, 2, 16, 256, fp8).is_ok());
        assert!(RowLayout::new(vec![0], 2 * 2 * 4096 * 16, 2, 4096, 2, 16, 128).is_ok());
    }
}
