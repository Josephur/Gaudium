//! The table of the heap meter and what a frame is charged, as `rt/src/safety/heap_table.rt` decides it.
use super::{yes_no, Num};

extern "C" {
    fn gr_table_first_slot(hash: u64, cap: u64) -> u64;
    fn gr_table_next_slot(at: u64, cap: u64) -> Num;
    fn gr_table_moves_back(home: u64, hole: u64, at: u64, cap: u64) -> u8;
    fn gr_table_need(len: u64) -> Num;
    fn gr_table_has_room(len: u64, cap: u64) -> u8;
    fn gr_table_grown(len: u64, cap: u64) -> Num;
    fn gr_table_recharged(charge: u64, old: u64, new: u64) -> Num;
    fn gr_table_charged(live: u64, n: u64) -> Num;
    fn gr_table_rebilled(live: u64, was: u64, now: u64) -> Num;
    fn gr_table_held(top: u64, live: u64, next: u64) -> u64;
    fn gr_table_owns(start: u64, serial: u64, inner: bool, next: u64) -> bool;
}

// SAFETY, for every call of this file: the library takes plain numbers and structs of them, keeps nothing and never
// panics. What it writes to is a place on the stack.

/// As `meter_slot`.
#[inline]
pub fn first_slot(hash: u64, cap: u64) -> u64 {
    unsafe { gr_table_first_slot(hash, cap) }
}

/// As `meter_next`.
#[inline]
pub fn next_slot(at: u64, cap: u64) -> Option<u64> {
    unsafe { gr_table_next_slot(at, cap) }.get()
}

/// As `meter_shifts`.
#[inline]
pub fn moves_back(home: u64, hole: u64, at: u64, cap: u64) -> Option<bool> {
    yes_no(unsafe { gr_table_moves_back(home, hole, at, cap) })
}

/// As `meter_need`.
#[inline]
pub fn need(len: u64) -> Option<u64> {
    unsafe { gr_table_need(len) }.get()
}

/// As `meter_room`.
#[inline]
pub fn has_room(len: u64, cap: u64) -> Option<bool> {
    yes_no(unsafe { gr_table_has_room(len, cap) })
}

/// As `meter_grow`.
#[inline]
pub fn grown(len: u64, cap: u64) -> Option<u64> {
    unsafe { gr_table_grown(len, cap) }.get()
}

/// As `meter_regrow`.
#[inline]
pub fn recharged(charge: u64, old: u64, new: u64) -> Option<u64> {
    unsafe { gr_table_recharged(charge, old, new) }.get()
}

/// As `meter_charge` and `meter_fold`.
#[inline]
pub fn charged(live: u64, n: u64) -> Option<u64> {
    unsafe { gr_table_charged(live, n) }.get()
}

/// As `meter_rebill`.
#[inline]
pub fn rebilled(live: u64, was: u64, now: u64) -> Option<u64> {
    unsafe { gr_table_rebilled(live, was, now) }.get()
}

/// As `meter_hold`.
#[inline]
pub fn held(top: u64, live: u64, next: u64) -> u64 {
    unsafe { gr_table_held(top, live, next) }
}

/// As `meter_owns`.
#[inline]
pub fn owns(start: u64, serial: u64, inner: bool, next: u64) -> bool {
    unsafe { gr_table_owns(start, serial, inner, next) }
}
