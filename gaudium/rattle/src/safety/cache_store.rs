//! What the prompt cache in host memory holds and how much a save may take, as `rt/src/safety/cache_store.rt` decides
//! it. The states of an entry are numbers in the order of `HcEntry`.
use super::{yes_no, Num};

/// An entry with `tiles` whole tiles, and the tiles that a write is to reach (0 without one). A vacant one has none.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Entry {
    pub state: u8,
    pub tiles: u64,
    pub upto: u64,
}

/// Tiles from `lo` up to `hi`. None where `hi` is not past `lo`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tiles {
    pub lo: u64,
    pub hi: u64,
}

extern "C" {
    fn gr_store_begin_write(e: &Entry, upto: u64, out: &mut Entry);
    fn gr_store_end_write(e: &Entry, done: u64, out: &mut Entry);
    fn gr_store_begin_read(e: &Entry, out: &mut Entry);
    fn gr_store_abort(e: &Entry, out: &mut Entry);
    fn gr_store_read_done(e: &Entry, ok: bool, out: &mut Entry);
    fn gr_store_truncate(e: &Entry, keep: u64, out: &mut Entry);
    fn gr_store_may_read(e: &Entry, tiles: u64) -> bool;
    fn gr_store_in_use(e: &Entry) -> bool;
    fn gr_store_clean_after(was: &Tiles, from: u64, to: u64, out: &mut Tiles);
    fn gr_store_clean_with(was: &Tiles, from: u64, to: u64, out: &mut Tiles);
    fn gr_store_written_tiles(resumed: u64, end: u64, tile: u64, out: &mut Tiles) -> bool;
    fn gr_store_may_save(upto: u64, tile: u64, held: u64, cache: u64) -> u8;
    fn gr_store_room(need: u64, free: u64, evictable: u64) -> u8;
    fn gr_store_under_limit(available: u64, limited: bool, limit: u64, used: u64) -> u64;
    fn gr_store_without(all: u64, part: u64) -> u64;
    fn gr_store_take_now(free: u64, available: u64, again: u64) -> u64;
    fn gr_store_spares_return(need: u64, available: u64, again: u64, spare: u64) -> bool;
    fn gr_store_spare_credit(spare: u64, wanted: u64, each: u64) -> Num;
    fn gr_store_save_need(upto: u64, have: u64, tile_bytes: u64, kept: u64, saved: u64, state_bytes: u64, ring: bool, ring_bytes: u64) -> Num;
    fn gr_store_restore_bytes(tiles: u64, tile_bytes: u64, state_bytes: u64, ring: bool, ring_bytes: u64) -> Num;
    fn gr_store_state_due(saved: bool, at: u64, tiles: u64, above: u64, cap: u64) -> bool;
    fn gr_store_state_kept(done: u64, all: u64, at: u64, tiles: u64) -> bool;
}

// SAFETY, for every call of this file: the library takes plain numbers and structs of them, keeps nothing and never
// panics. What it writes to is a place on the stack.

/// As `hc_begin_write`.
#[inline]
pub fn begin_write(e: &Entry, upto: u64) -> Entry {
    let mut out = Entry::default();
    unsafe { gr_store_begin_write(e, upto, &mut out) };
    out
}

/// As `hc_end_write`.
#[inline]
pub fn end_write(e: &Entry, done: u64) -> Entry {
    let mut out = Entry::default();
    unsafe { gr_store_end_write(e, done, &mut out) };
    out
}

/// As `hc_begin_read`.
#[inline]
pub fn begin_read(e: &Entry) -> Entry {
    let mut out = Entry::default();
    unsafe { gr_store_begin_read(e, &mut out) };
    out
}

/// As `hc_abort`.
#[inline]
pub fn abort(e: &Entry) -> Entry {
    let mut out = Entry::default();
    unsafe { gr_store_abort(e, &mut out) };
    out
}

/// As `hc_read_done`.
#[inline]
pub fn read_done(e: &Entry, ok: bool) -> Entry {
    let mut out = Entry::default();
    unsafe { gr_store_read_done(e, ok, &mut out) };
    out
}

/// As `hc_truncate`.
#[inline]
pub fn truncate(e: &Entry, keep: u64) -> Entry {
    let mut out = Entry::default();
    unsafe { gr_store_truncate(e, keep, &mut out) };
    out
}

/// As `hc_may_read`.
#[inline]
pub fn may_read(e: &Entry, tiles: u64) -> bool {
    unsafe { gr_store_may_read(e, tiles) }
}

/// As `hc_pins` and `hc_busy`.
#[inline]
pub fn in_use(e: &Entry) -> bool {
    unsafe { gr_store_in_use(e) }
}

/// As `hc_clean_lo` and `hc_clean_hi`.
#[inline]
pub fn clean_after(was: &Tiles, from: u64, to: u64) -> Tiles {
    let mut out = Tiles::default();
    unsafe { gr_store_clean_after(was, from, to, &mut out) };
    out
}

/// As `hc_clean_join_lo` and `hc_clean_join_hi`.
#[inline]
pub fn clean_with(was: &Tiles, from: u64, to: u64) -> Tiles {
    let mut out = Tiles::default();
    unsafe { gr_store_clean_with(was, from, to, &mut out) };
    out
}

/// As `hc_written_lo` and `hc_written_hi`.
#[inline]
pub fn written_tiles(resumed: u64, end: u64, tile: u64) -> Option<Tiles> {
    let mut out = Tiles::default();
    unsafe { gr_store_written_tiles(resumed, end, tile, &mut out) }.then_some(out)
}

/// As `hc_save_ok`.
#[inline]
pub fn may_save(upto: u64, tile: u64, held: u64, cache: u64) -> Option<bool> {
    yes_no(unsafe { gr_store_may_save(upto, tile, held, cache) })
}

/// As `hc_room`.
#[inline]
pub fn room(need: u64, free: u64, evictable: u64) -> u8 {
    unsafe { gr_store_room(need, free, evictable) }
}

/// As `hc_chain_step`.
#[inline]
pub fn under_limit(available: u64, limited: bool, limit: u64, used: u64) -> u64 {
    unsafe { gr_store_under_limit(available, limited, limit, used) }
}

/// As `hc_beside_pinned`, `hm_fresh` and `hm_left`.
#[inline]
pub fn without(all: u64, part: u64) -> u64 {
    unsafe { gr_store_without(all, part) }
}

/// As `hc_take_now`.
#[inline]
pub fn take_now(free: u64, available: u64, again: u64) -> u64 {
    unsafe { gr_store_take_now(free, available, again) }
}

/// As `hc_spares_return`.
#[inline]
pub fn spares_return(need: u64, available: u64, again: u64, spare: u64) -> bool {
    unsafe { gr_store_spares_return(need, available, again, spare) }
}

/// As `hc_spare_credit`.
#[inline]
pub fn spare_credit(spare: u64, wanted: u64, each: u64) -> Option<u64> {
    unsafe { gr_store_spare_credit(spare, wanted, each) }.get()
}

/// As `hc_save_need`.
#[inline]
pub fn save_need(upto: u64, have: u64, tile_bytes: u64, kept: u64, saved: u64, state_bytes: u64, ring: bool, ring_bytes: u64) -> Option<u64> {
    unsafe { gr_store_save_need(upto, have, tile_bytes, kept, saved, state_bytes, ring, ring_bytes) }.get()
}

/// As `hc_restore_bytes`.
#[inline]
pub fn restore_bytes(tiles: u64, tile_bytes: u64, state_bytes: u64, ring: bool, ring_bytes: u64) -> Option<u64> {
    unsafe { gr_store_restore_bytes(tiles, tile_bytes, state_bytes, ring, ring_bytes) }.get()
}

/// As `hc_state_due`.
#[inline]
pub fn state_due(saved: bool, at: u64, tiles: u64, above: u64, cap: u64) -> bool {
    unsafe { gr_store_state_due(saved, at, tiles, above, cap) }
}

/// As `hc_state_kept`.
#[inline]
pub fn state_kept(done: u64, all: u64, at: u64, tiles: u64) -> bool {
    unsafe { gr_store_state_kept(done, all, at, tiles) }
}
