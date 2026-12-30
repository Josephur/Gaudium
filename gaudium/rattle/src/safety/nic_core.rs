//! What a network core with our firmware is given, as `rt/src/safety/nic_core.rt` decides it. States, events and
//! requests are numbers in the order of `NcCore`, `NcEvent` and `NcAsk`. What is none of them gives 255 for a step.
use super::{yes_no, Num};

extern "C" {
    fn gr_nic_core_step(state: u8, event: u8) -> u8;
    fn gr_nic_settle(state: u8, seen: bool) -> u8;
    fn gr_nic_admits(state: u8, ask: u8) -> bool;
    fn gr_nic_quiet(state: u8) -> bool;
    fn gr_nic_piece_len(addr: u64, left: u64, span: u64) -> u64;
    fn gr_nic_row_off(row: u64, stride: u64) -> Num;
    fn gr_nic_count_fits(n: u64, each: u64, room: u64) -> bool;
    fn gr_nic_fresh(step: u64, launched: u64, ring: u64) -> u8;
    fn gr_nic_in_window(addr: u64, len: u64, span: u64) -> u8;
    fn gr_nic_window_room(len: u64) -> Num;
    fn gr_nic_window_place(addr: u64, len: u64, span: u64) -> Num;
    fn gr_nic_summary_row(heads: u64, width: u64, pad: u64) -> Num;
    fn gr_nic_query_row(kv: u64, head: u64, t: u64, per_kv: u64, rows: u64) -> Num;
    fn gr_nic_word_inside(obj: u64, word: u64, size: u64) -> u8;
}

// SAFETY, for every call of this file: the library takes plain numbers, keeps nothing and never panics.

/// As `nc_core_step`.
#[inline]
pub fn core_step(state: u8, event: u8) -> u8 {
    unsafe { gr_nic_core_step(state, event) }
}

/// As `nc_settle`.
#[inline]
pub fn settle(state: u8, seen: bool) -> u8 {
    unsafe { gr_nic_settle(state, seen) }
}

/// As `nc_admits`.
#[inline]
pub fn admits(state: u8, ask: u8) -> bool {
    unsafe { gr_nic_admits(state, ask) }
}

/// As `nc_quiet`.
#[inline]
pub fn quiet(state: u8) -> bool {
    unsafe { gr_nic_quiet(state) }
}

/// As `nc_piece_len`.
#[inline]
pub fn piece_len(addr: u64, left: u64, span: u64) -> u64 {
    unsafe { gr_nic_piece_len(addr, left, span) }
}

/// As `nc_row_off`, `nc_rows_bytes` and `fr_obj_offset`.
#[inline]
pub fn row_off(row: u64, stride: u64) -> Option<u64> {
    unsafe { gr_nic_row_off(row, stride) }.get()
}

/// As `nc_count_fits`.
#[inline]
pub fn count_fits(n: u64, each: u64, room: u64) -> bool {
    unsafe { gr_nic_count_fits(n, each, room) }
}

/// As `nc_fresh`.
#[inline]
pub fn fresh(step: u64, launched: u64, ring: u64) -> Option<bool> {
    yes_no(unsafe { gr_nic_fresh(step, launched, ring) })
}

/// As `nc_in_window`.
#[inline]
pub fn in_window(addr: u64, len: u64, span: u64) -> Option<bool> {
    yes_no(unsafe { gr_nic_in_window(addr, len, span) })
}

/// As `nc_window_room`.
#[inline]
pub fn window_room(len: u64) -> Option<u64> {
    unsafe { gr_nic_window_room(len) }.get()
}

/// As `nc_window_place`.
#[inline]
pub fn window_place(addr: u64, len: u64, span: u64) -> Option<u64> {
    unsafe { gr_nic_window_place(addr, len, span) }.get()
}

/// As `rd_row_bytes`.
#[inline]
pub fn summary_row(heads: u64, width: u64, pad: u64) -> Option<u64> {
    unsafe { gr_nic_summary_row(heads, width, pad) }.get()
}

/// As `rd_q_row`.
#[inline]
pub fn query_row(kv: u64, head: u64, t: u64, per_kv: u64, rows: u64) -> Option<u64> {
    unsafe { gr_nic_query_row(kv, head, t, per_kv, rows) }.get()
}

/// As `fr_obj_readable`.
#[inline]
pub fn word_inside(obj: u64, word: u64, size: u64) -> Option<bool> {
    yes_no(unsafe { gr_nic_word_inside(obj, word, size) })
}
