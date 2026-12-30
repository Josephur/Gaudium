//! Inkling 2: the bytes of a tensor and of a whole plan, without overflow.

use crate::tensor_bounds::align_up_or_none;

/// Extent of a dense layout with one more outer dimension: `count` blocks of `each` laid end to end
/// (a tensor's bytes one dimension at a time, starting from its element size; a dense expert width
/// of `count` experts of `each` columns). Refused on u64 overflow.
#[inline]
pub fn ikh_stack(each: u64, count: u64) -> Option<u64> {
    Some((count).checked_mul(each)?)
}

/// Unit (bytes) the device arena hands out buffers in.
#[inline]
pub fn ikh_buf_unit() -> u64 {
    256_u64
}

#[inline]
fn ikh_buf_unit_or_none() -> Option<u64> {
    Some(256_u64)
}

/// Bytes the plan gives one buffer of `n` bytes: at least one unit (no two buffers of a launch share
/// an address), rounded up to a whole number of units. Refused on u64 overflow.
#[inline]
pub fn ikh_buf_bytes(n: u64) -> Option<u64> {
    Some(align_up_or_none((n).max(ikh_buf_unit_or_none()?), ikh_buf_unit_or_none()?)?)
}

/// The plan's total so far (`acc`) with one more buffer of `n` bytes, as the plan allocates it.
/// Refused on u64 overflow.
#[inline]
pub fn ikh_plan_add(acc: u64, n: u64) -> Option<u64> {
    Some((acc).checked_add(ikh_buf_bytes(n)?)?)
}

/// A load's total so far (`acc`) with one more part `b` that is already counted in whole buffers (a
/// ledger total, the shared workspace, a ring copy, the headroom). Refused on u64 overflow.
#[inline]
pub fn ikh_bytes_add(acc: u64, b: u64) -> Option<u64> {
    Some((acc).checked_add(b)?)
}
