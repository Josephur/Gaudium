//! What a load does about a program that found no room, as `rt/src/safety/load_parts.rt` decides it.
use super::Num;

extern "C" {
    fn gr_load_parts_left_out(commands: bool, window: bool, left: bool) -> bool;
    fn gr_load_parts_words_to_take(own: u64, needed: u64, again: bool) -> Num;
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
