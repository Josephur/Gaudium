//! The first cache chunk whose prepared values a prefill refreshes.

/// The first canonical chunk to refresh. An unretained view and the initial
/// tile of a request both rebuild history, including a restored prefix.
#[inline]
pub fn prefill_v_first_chunk(retained: bool, pos: u64, resume: u64, width: u64) -> u64 {
    if ((retained) && (((resume) < (pos)))) { { let __a = pos; let __b = width; if __b == 0_u64 { 0_u64 } else { __a / __b } } } else { 0_u64 }
}
