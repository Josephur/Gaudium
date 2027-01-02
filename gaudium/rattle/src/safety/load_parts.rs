//! What a load does about a program that found no room, as `rt/src/safety/load_parts.rt` decides it.
use super::Num;

extern "C" {
    fn gr_load_parts_ahead_switch(raw: *const u8, len: usize) -> u8;
    fn gr_load_parts_waiting(set: bool, on: bool, wide: bool, cached: bool, sync: bool) -> u8;
    fn gr_load_parts_left_out(commands: bool, window: bool, left: bool) -> bool;
    fn gr_load_parts_words_to_take(own: u64, needed: u64, again: bool) -> Num;
}

pub fn ahead_switch(raw: &[u8]) -> Option<bool> {
    // SAFETY: the slice stays live for the call and the library only reads it.
    match unsafe { gr_load_parts_ahead_switch(raw.as_ptr(), raw.len()) } {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

pub fn waiting(request: Option<bool>, wide: bool, cached: bool, sync: bool) -> u8 {
    // SAFETY: only booleans cross the boundary.
    unsafe { gr_load_parts_waiting(request.is_some(), request == Some(true), wide, cached, sync) }
}

/// As `part_left_out`.
#[inline]
pub fn left_out(commands: bool, window: bool, left: bool) -> bool {
    // SAFETY: plain values; the library never panics.
    unsafe { gr_load_parts_left_out(commands, window, left) }
}

/// As `route_words_to_take`.
#[inline]
pub fn words_to_take(own: u64, needed: u64, again: bool) -> Option<u64> {
    // SAFETY: plain values; the library never panics.
    unsafe { gr_load_parts_words_to_take(own, needed, again) }.get()
}
