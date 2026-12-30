//! The size of the prepared values that a prefill keeps.

/// A retained V allocation contains one complete, aligned copy of the graph's
/// prepared V tensor for every full attention layer.
#[inline]
pub fn prefill_v_requested_bytes(layers: u64, layer_bytes: u64) -> Option<u64> {
    Some((layers).checked_mul(layer_bytes)?)
}

#[inline]
pub fn prefill_v_grant_bytes(need: u64, committed: u64, usable: u64) -> u64 {
    if ((need) <= ((usable).saturating_sub(committed))) { need } else { 0_u64 }
}
