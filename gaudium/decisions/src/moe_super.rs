//! The buffers of a routed prefill that runs several tiles layer by layer.

/// Bytes of a buffer of `parts` parts of `tile` rows of `width` bytes.
#[inline]
pub fn msp_bytes(parts: u64, tile: u64, width: u64) -> Option<u64> {
    Some((parts).checked_mul((tile).checked_mul(width)?)?)
}

/// Where part `t` of `rows` rows of `width` bytes starts in its buffer.
#[inline]
pub fn msp_off(t: u64, rows: u64, width: u64) -> Option<u64> {
    Some((t).checked_mul((rows).checked_mul(width)?)?)
}

/// Whether a buffer of `parts` parts sized for `tile` rows has room for part `t` of `rows` rows.
#[inline]
pub fn msp_room(t: u64, parts: u64, rows: u64, tile: u64) -> bool {
    ((((t) < (parts))) && (((rows) <= (tile))))
}
