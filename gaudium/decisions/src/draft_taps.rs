//! The rows of a drafter's tap buffers that hold no row of the prompt.
//!
//! The rows of a drafter's tap buffers that hold no row of the prompt (`engine::spec`, `zero_padded_taps`).

/// First byte of the range: the end of the tile's own rows.
#[inline]
pub fn dt_pad_from(rows: u64, tile: u64, row: u64) -> u64 {
    ((rows).min(tile)).checked_mul(row).expect("a number past 64 bits")
}

/// Its bytes: the written rows past the tile's own.
#[inline]
pub fn dt_pad_bytes(rows: u64, tile: u64, row: u64) -> u64 {
    ((tile).saturating_sub(rows)).checked_mul(row).expect("a number past 64 bits")
}
