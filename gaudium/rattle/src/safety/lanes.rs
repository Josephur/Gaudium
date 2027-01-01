//! The life, the rows and the memory of the slots of an engine, as `rt/src/safety/lanes.rt` decides them. States and
//! events are numbers in the order of `LaneState` and `LaneEvent`. What is none of them gives 255 for a step.
use super::{yes_no, Num};

/// `ln_route_better`: whether a request goes to slot `a` and not to `b`: with the rows that it takes over (`gain`),
/// those that it destroys (`loss`), those that both share, and when a request was last admitted there.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Offer {
    pub gain: u64,
    pub loss: u64,
    pub shared: u64,
    pub used: u64,
}

extern "C" {
    fn gr_lanes_step(state: u8, event: u8) -> u8;
    fn gr_lanes_allows(state: u8, event: u8) -> bool;
    fn gr_lanes_takes_from(state: u8, have: u64, offered: u64) -> bool;
    fn gr_lanes_next_row(cursor: u64, emitted: u64, rows: u64) -> Num;
    fn gr_lanes_stage_off(slots: u64, slot: u64) -> Num;
    fn gr_lanes_pack_end(start: u64, rows: u64) -> Num;
    fn gr_lanes_served(asked: u64, most: u64, batched: bool) -> u64;
    fn gr_lanes_arena_bytes(kv: u64, spec: u64, n: u64) -> Num;
    fn gr_lanes_kept_bytes(each: u64, state: u64, n: u64) -> Num;
    fn gr_lanes_beside(n: u64, each: u64, rest: u64) -> Num;
    fn gr_lanes_buffers_with(before: u64, n: u64, bytes: u64) -> Num;
    fn gr_lanes_shared(total: u64, n: u64, each: u64) -> Num;
    fn gr_lanes_better(a: &Offer, b: &Offer) -> u8;
}

// SAFETY, for every call of this file: the library takes plain numbers and structs of them, keeps nothing and never
// panics. What it writes to is a place on the stack.

/// As `ln_step`.
#[inline]
pub fn step(state: u8, event: u8) -> u8 {
    unsafe { gr_lanes_step(state, event) }
}

/// As `ln_allows`.
#[inline]
pub fn allows(state: u8, event: u8) -> bool {
    unsafe { gr_lanes_allows(state, event) }
}

/// As `ln_fork_takes`.
#[inline]
pub fn takes_from(state: u8, have: u64, offered: u64) -> bool {
    unsafe { gr_lanes_takes_from(state, have, offered) }
}

/// As `ln_lane_cursor_next`.
#[inline]
pub fn next_row(cursor: u64, emitted: u64, rows: u64) -> Option<u64> {
    unsafe { gr_lanes_next_row(cursor, emitted, rows) }.get()
}

/// As `ln_stage_cursor`.
#[inline]
pub fn stage_off(slots: u64, slot: u64) -> Option<u64> {
    unsafe { gr_lanes_stage_off(slots, slot) }.get()
}

/// As `ln_pack_end`.
#[inline]
pub fn pack_end(start: u64, rows: u64) -> Option<u64> {
    unsafe { gr_lanes_pack_end(start, rows) }.get()
}

/// As `ln_served_lanes`.
#[inline]
pub fn served(asked: u64, most: u64, batched: bool) -> u64 {
    unsafe { gr_lanes_served(asked, most, batched) }
}

/// As `ln_lane_arena_bytes`.
#[inline]
pub fn arena_bytes(kv: u64, spec: u64, n: u64) -> Option<u64> {
    unsafe { gr_lanes_arena_bytes(kv, spec, n) }.get()
}

/// As `ln_lane_pfx_bytes`.
#[inline]
pub fn kept_bytes(each: u64, state: u64, n: u64) -> Option<u64> {
    unsafe { gr_lanes_kept_bytes(each, state, n) }.get()
}

/// As `ln_lane_pfx_ask` and `ln_kv_arena_total`.
#[inline]
pub fn beside(n: u64, each: u64, rest: u64) -> Option<u64> {
    unsafe { gr_lanes_beside(n, each, rest) }.get()
}

/// As `ln_lane_bufs_add`.
#[inline]
pub fn buffers_with(before: u64, n: u64, bytes: u64) -> Option<u64> {
    unsafe { gr_lanes_buffers_with(before, n, bytes) }.get()
}

/// As `ln_plan_shared`.
#[inline]
pub fn shared(total: u64, n: u64, each: u64) -> Option<u64> {
    unsafe { gr_lanes_shared(total, n, each) }.get()
}

/// As `ln_route_better`.
#[inline]
pub fn better(a: &Offer, b: &Offer) -> Option<bool> {
    yes_no(unsafe { gr_lanes_better(a, b) })
}
