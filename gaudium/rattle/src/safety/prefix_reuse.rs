//! Which rows and which kept state of an earlier prompt a new one goes on from, as
//! `rt/src/safety/prefix_reuse.rt` decides it. A slot's states are numbers in the order of `PcSlot`.
use super::{yes_no, Num};

/// A slot for the state after `tiles` whole tiles of a prompt. An empty one has 0.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slot {
    pub state: u8,
    pub tiles: u64,
}

extern "C" {
    fn gr_reuse_retain(s: Slot, cap: u64, tile: u64) -> Slot;
    fn gr_reuse_commit_done(s: Slot, done: u64) -> Slot;
    fn gr_reuse_abort(s: Slot) -> Slot;
    fn gr_reuse_victim_class(state: u8, resumed: bool, same_tile: bool) -> u64;
    fn gr_reuse_may_take(new_cost: u64, class: u64, cost: u64) -> bool;
    fn gr_reuse_better_victim(a_class: u64, a_cost: u64, b_class: u64, b_cost: u64) -> bool;
    fn gr_reuse_may_capture(tiles: u64, resumed: u64, prompt: u64, tile: u64) -> u8;
    fn gr_reuse_may_resume(at: u64, shared: u64, prompt: u64, tile: u64, mtp: bool, mtp_upto: u64, ring: bool, ring_upto: u64, saved: u64) -> bool;
    fn gr_reuse_image_limit(same: bool, held: u64, new: u64, later: u64) -> u64;
    fn gr_reuse_ring_from(from: u64, resumed: u64, end: u64, ring: u64) -> u64;
    fn gr_reuse_anchor_tiles(prompt: u64, tile: u64, guard: u64) -> u64;
    fn gr_reuse_boundary(tiles: u64, tile: u64) -> Num;
    fn gr_reuse_save_first(readable: bool, shared: u64, held: u64, tile: u64, parked: u64) -> u64;
    fn gr_reuse_restore_from(shared: u64, tile: u64, held: u64) -> u64;
    fn gr_reuse_may_restore(readable: bool, best: u64, offered: u64, at: u64) -> bool;
    fn gr_reuse_may_evict(pins: u64, busy: bool, target: bool) -> bool;
    fn gr_reuse_transient_read(rows: u64, full: u64, resident: u64) -> bool;
    fn gr_reuse_short_read(rows: u64, full: u64, resident: u64, limit: u64) -> bool;
    fn gr_reuse_physical_width(real_rows: u64, capacity: u64, canonical: u64, resident: u64) -> u64;
}

// SAFETY, for every call of this file: the library takes plain numbers, keeps nothing and never panics.

/// As `pc_retain`. State 255: the slot is none, or its row does not fit 64 bits.
#[inline]
pub fn retain(s: Slot, cap: u64, tile: u64) -> Slot {
    unsafe { gr_reuse_retain(s, cap, tile) }
}

/// As `pc_commit_done`.
#[inline]
pub fn commit_done(s: Slot, done: u64) -> Slot {
    unsafe { gr_reuse_commit_done(s, done) }
}

/// As `pc_abort`.
#[inline]
pub fn abort(s: Slot) -> Slot {
    unsafe { gr_reuse_abort(s) }
}

/// As `pc_victim_class`.
#[inline]
pub fn victim_class(state: u8, resumed: bool, same_tile: bool) -> u64 {
    unsafe { gr_reuse_victim_class(state, resumed, same_tile) }
}

/// As `pc_may_take`.
#[inline]
pub fn may_take(new_cost: u64, class: u64, cost: u64) -> bool {
    unsafe { gr_reuse_may_take(new_cost, class, cost) }
}

/// As `pc_victim_better`.
#[inline]
pub fn better_victim(a_class: u64, a_cost: u64, b_class: u64, b_cost: u64) -> bool {
    unsafe { gr_reuse_better_victim(a_class, a_cost, b_class, b_cost) }
}

/// As `pc_capture_ok`.
#[inline]
pub fn may_capture(tiles: u64, resumed: u64, prompt: u64, tile: u64) -> Option<bool> {
    yes_no(unsafe { gr_reuse_may_capture(tiles, resumed, prompt, tile) })
}

/// As `pfx_reuse_valid`, and with `saved` rows in host memory `hc_resume_valid`.
#[inline]
pub fn may_resume(at: u64, shared: u64, prompt: u64, tile: u64, mtp: bool, mtp_upto: u64, ring: bool, ring_upto: u64, saved: u64) -> bool {
    unsafe { gr_reuse_may_resume(at, shared, prompt, tile, mtp, mtp_upto, ring, ring_upto, saved) }
}

/// As `pc_image_limit`.
#[inline]
pub fn image_limit(same: bool, held: u64, new: u64, later: u64) -> u64 {
    unsafe { gr_reuse_image_limit(same, held, new, later) }
}

/// As `pc_ring_after`.
#[inline]
pub fn ring_from(from: u64, resumed: u64, end: u64, ring: u64) -> u64 {
    unsafe { gr_reuse_ring_from(from, resumed, end, ring) }
}

/// As `pc_anchor_tiles`, with its guard.
#[inline]
pub fn anchor_tiles(prompt: u64, tile: u64, guard: u64) -> u64 {
    unsafe { gr_reuse_anchor_tiles(prompt, tile, guard) }
}

/// As `pc_boundary`.
#[inline]
pub fn boundary(tiles: u64, tile: u64) -> Option<u64> {
    unsafe { gr_reuse_boundary(tiles, tile) }.get()
}

/// As `pk_save_first`.
#[inline]
pub fn save_first(readable: bool, shared: u64, held: u64, tile: u64, parked: u64) -> u64 {
    unsafe { gr_reuse_save_first(readable, shared, held, tile, parked) }
}

/// As `pk_restore_from`.
#[inline]
pub fn restore_from(shared: u64, tile: u64, held: u64) -> u64 {
    unsafe { gr_reuse_restore_from(shared, tile, held) }
}

/// As `pk_restore_pick`.
#[inline]
pub fn may_restore(readable: bool, best: u64, offered: u64, at: u64) -> bool {
    unsafe { gr_reuse_may_restore(readable, best, offered, at) }
}

/// As `hc_can_evict`.
#[inline]
pub fn may_evict(pins: u64, busy: bool, target: bool) -> bool {
    unsafe { gr_reuse_may_evict(pins, busy, target) }
}

/// As `pc_transient_read`.
#[inline]
pub fn transient_read(rows: u64, full: u64, resident: u64) -> bool {
    unsafe { gr_reuse_transient_read(rows, full, resident) }
}

/// As `pc_short_read`.
#[inline]
pub fn short_read(rows: u64, full: u64, resident: u64, limit: u64) -> bool {
    unsafe { gr_reuse_short_read(rows, full, resident, limit) }
}

/// As `pc_physical_width`.
#[inline]
pub fn physical_width(real_rows: u64, capacity: u64, canonical: u64, resident: u64) -> u64 {
    unsafe { gr_reuse_physical_width(real_rows, capacity, canonical, resident) }
}
