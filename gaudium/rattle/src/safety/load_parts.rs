//! What a load does about a program that found no room, as `rt/src/safety/load_parts.rt` decides it.
use super::Num;

extern "C" {
    fn gr_load_parts_left_out(commands: bool, window: bool, left: bool) -> bool;
    fn gr_load_parts_words_to_take(own: u64, needed: u64, again: bool) -> Num;
    fn gr_load_parts_routed_copy(wide: bool, reports: bool, same_mme: bool, same_nic: bool) -> bool;
    fn gr_load_parts_session_wide(wanted: u64, reports: bool, has_nic: bool, nic_bytes: u64) -> Num;
}

/// As `routed_copy_matches`.
#[inline]
pub fn routed_copy_matches(wide: bool, reports: bool, same_mme: bool, same_nic: bool) -> bool {
    // SAFETY: plain values. The library never panics.
    unsafe { gr_load_parts_routed_copy(wide, reports, same_mme, same_nic) }
}

/// As `session_wide_bytes`.
#[inline]
pub fn session_wide(wanted: u64, reports: bool, nic: Option<u64>) -> Option<u64> {
    // SAFETY: plain values. The library never panics.
    unsafe { gr_load_parts_session_wide(wanted, reports, nic.is_some(), nic.unwrap_or(0)) }.get()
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
