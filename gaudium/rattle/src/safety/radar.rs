//! Which rows and places the context radar's core is given, as `rt/src/safety/radar.rt` decides it.
use super::{yes_no, Num};

extern "C" {
    fn gr_radar_key_head(head: u64, queries: u64, keys: u64) -> Num;
    fn gr_radar_observer_end(prepared: bool, begun: bool, owner: bool) -> bool;
    fn gr_radar_chunks_for(n: u64, tokens: u64) -> Num;
    fn gr_radar_whole_parts(all: u64, part: u64) -> u64;
    fn gr_radar_chunk_ok(tokens: u64, context: u64, cap: u64, kv_chunk: u64, most: u64) -> u8;
    fn gr_radar_capped(ready: u64, cap: u64) -> u64;
    fn gr_radar_kv_chunk_of(c: u64, per: u64) -> u64;
    fn gr_radar_first_row(c: u64, per: u64, tokens: u64) -> Num;
    fn gr_radar_head_off(chunk: u64, head: u64, heads: u64, bytes: u64) -> Num;
    fn gr_radar_lane_place(lane: u64, per: u64, c: u64) -> Num;
    fn gr_radar_plane_extent(planes: u64, stride: u64, tail: u64, free: u64) -> Num;
    fn gr_radar_live_key_bytes(bf16: bool, groups: u64, context_rows: u64, capacity_rows: u64, chunk_rows: u64, row_bytes: u64) -> u64;
    fn gr_radar_key_word(held: u64, held_bytes: u64, at: u64, bytes: u64) -> Num;
    fn gr_radar_takes_attention(ordered: bool, known: bool, kv: u64, width: u64, per_kv: u64, most_kv: u64, most_row: u64, most_per_kv: u64) -> bool;
    fn gr_radar_takes_hidden(bf16: bool, file_hidden: u64, file_layer: u64, hidden: u64, layers: u64, stride: u64, most: u64) -> u8;
}

// SAFETY, for every call of this file: the library takes plain numbers, keeps nothing and never panics.

/// As `rd_chunks_for`.
#[inline]
pub fn chunks_for(n: u64, tokens: u64) -> Option<u64> {
    unsafe { gr_radar_chunks_for(n, tokens) }.get()
}

/// As `rd_ready`, `rd_per` and `rd_lane_cap`.
#[inline]
pub fn whole_parts(all: u64, part: u64) -> u64 {
    unsafe { gr_radar_whole_parts(all, part) }
}

/// As `rd_chunk_ok`.
#[inline]
pub fn chunk_ok(tokens: u64, context: u64, cap: u64, kv_chunk: u64, most: u64) -> Option<bool> {
    yes_no(unsafe { gr_radar_chunk_ok(tokens, context, cap, kv_chunk, most) })
}

/// As `rd_cap`.
#[inline]
pub fn capped(ready: u64, cap: u64) -> u64 {
    unsafe { gr_radar_capped(ready, cap) }
}

/// As `rd_kv_chunk`.
#[inline]
pub fn kv_chunk_of(c: u64, per: u64) -> u64 {
    unsafe { gr_radar_kv_chunk_of(c, per) }
}

/// As `rd_row0`.
#[inline]
pub fn first_row(c: u64, per: u64, tokens: u64) -> Option<u64> {
    unsafe { gr_radar_first_row(c, per, tokens) }.get()
}

/// As `kv_batch_off`.
#[inline]
pub fn head_off(chunk: u64, head: u64, heads: u64, bytes: u64) -> Option<u64> {
    unsafe { gr_radar_head_off(chunk, head, heads, bytes) }.get()
}

/// As `rd_lane_chunk`.
#[inline]
pub fn lane_place(lane: u64, per: u64, c: u64) -> Option<u64> {
    unsafe { gr_radar_lane_place(lane, per, c) }.get()
}

/// As `rd_key_word`.
#[inline]
pub fn key_word(held: u64, held_bytes: u64, at: u64, bytes: u64) -> Option<u64> {
    unsafe { gr_radar_key_word(held, held_bytes, at, bytes) }.get()
}

/// As `rd_take`.
#[inline]
pub fn takes_attention(ordered: bool, known: bool, kv: u64, width: u64, per_kv: u64, most_kv: u64, most_row: u64, most_per_kv: u64) -> bool {
    unsafe { gr_radar_takes_attention(ordered, known, kv, width, per_kv, most_kv, most_row, most_per_kv) }
}

/// As `it_probes_take`.
#[inline]
pub fn takes_hidden(bf16: bool, file_hidden: u64, file_layer: u64, hidden: u64, layers: u64, stride: u64, most: u64) -> Option<bool> {
    yes_no(unsafe { gr_radar_takes_hidden(bf16, file_hidden, file_layer, hidden, layers, stride, most) })
}

/// As `rd_plane_extent`.
#[inline]
pub fn plane_extent(planes: u64, stride: u64, tail: u64, free: u64) -> Option<u64> {
    unsafe { gr_radar_plane_extent(planes, stride, tail, free) }.get()
}

/// As `rd_live_key_bytes`.
#[inline]
pub fn live_key_bytes(
    bf16: bool,
    groups: u64,
    context_rows: u64,
    capacity_rows: u64,
    chunk_rows: u64,
    row_bytes: u64,
) -> u64 {
    unsafe { gr_radar_live_key_bytes(bf16, groups, context_rows, capacity_rows, chunk_rows, row_bytes) }
}

/// As `rd_observer_end`.
#[inline]
pub fn observer_end(prepared: bool, begun: bool, owner: bool) -> bool {
    unsafe { gr_radar_observer_end(prepared, begun, owner) }
}

/// As `rd_key_head`.
#[inline]
pub fn key_head(head: u64, queries: u64, keys: u64) -> Option<u64> {
    unsafe { gr_radar_key_head(head, queries, keys) }.get()
}
