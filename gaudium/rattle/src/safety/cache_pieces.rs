//! Where the pieces of a saved prompt lie and how they are copied, as `rt/src/safety/cache_pieces.rt` decides it.
use super::{yes_no, Num};

/// The sizes of a cache of K/V rows that is copied tile by tile.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    pub chunks: u64,
    pub heads: u64,
    pub tiles: u64,
    pub tile: u64,
    pub row: u64,
}

extern "C" {
    fn gr_pieces_piece_bytes(tile: u64, row: u64) -> Num;
    fn gr_pieces_cache_span(l: &Layout) -> Num;
    fn gr_pieces_device_off(chunk: u64, slot: u64, head: u64, l: &Layout) -> Num;
    fn gr_pieces_segment_bytes(caches: u64, heads: u64, tile: u64, row: u64) -> Num;
    fn gr_pieces_host_off(cache: u64, caches: u64, head: u64, heads: u64, tile: u64, row: u64) -> Num;
    fn gr_pieces_piece_inside(t: u64, chunk: u64, slot: u64, head: u64, l: &Layout, cache: u64, caches: u64) -> u8;
    fn gr_pieces_layout(caches: u64, chunks: u64, rows: u64, heads: u64, row: u64, tile: u64, block: u64, bytes: u64) -> u8;
    fn gr_pieces_tile_copied(index: u64, each: u64, done: u64) -> u8;
    fn gr_pieces_range_inside(off: u64, bytes: u64, all: u64) -> u8;
}

// SAFETY, for every call of this file: the library takes plain numbers and structs of them, keeps nothing and never
// panics. What it writes to is a place on the stack.

/// As `hc_piece_len`.
#[inline]
pub fn piece_bytes(tile: u64, row: u64) -> Option<u64> {
    unsafe { gr_pieces_piece_bytes(tile, row) }.get()
}

/// As `hc_cache_span`.
#[inline]
pub fn cache_span(l: &Layout) -> Option<u64> {
    unsafe { gr_pieces_cache_span(l) }.get()
}

/// As `hc_piece_dev_off`.
#[inline]
pub fn device_off(chunk: u64, slot: u64, head: u64, l: &Layout) -> Option<u64> {
    unsafe { gr_pieces_device_off(chunk, slot, head, l) }.get()
}

/// As `hc_tile_bytes`.
#[inline]
pub fn segment_bytes(caches: u64, heads: u64, tile: u64, row: u64) -> Option<u64> {
    unsafe { gr_pieces_segment_bytes(caches, heads, tile, row) }.get()
}

/// As `hc_piece_host_off`.
#[inline]
pub fn host_off(cache: u64, caches: u64, head: u64, heads: u64, tile: u64, row: u64) -> Option<u64> {
    unsafe { gr_pieces_host_off(cache, caches, head, heads, tile, row) }.get()
}

/// As `hc_piece_inside`.
#[inline]
pub fn piece_inside(t: u64, chunk: u64, slot: u64, head: u64, l: &Layout, cache: u64, caches: u64) -> Option<bool> {
    yes_no(unsafe { gr_pieces_piece_inside(t, chunk, slot, head, l, cache, caches) })
}

/// As `hc_layout`.
#[inline]
pub fn layout(caches: u64, chunks: u64, rows: u64, heads: u64, row: u64, tile: u64, block: u64, bytes: u64) -> u8 {
    unsafe { gr_pieces_layout(caches, chunks, rows, heads, row, tile, block, bytes) }
}

/// As `hc_tile_copied`.
#[inline]
pub fn tile_copied(index: u64, each: u64, done: u64) -> Option<bool> {
    yes_no(unsafe { gr_pieces_tile_copied(index, each, done) })
}

/// As `hc_range_inside`.
#[inline]
pub fn range_inside(off: u64, bytes: u64, all: u64) -> Option<bool> {
    yes_no(unsafe { gr_pieces_range_inside(off, bytes, all) })
}
