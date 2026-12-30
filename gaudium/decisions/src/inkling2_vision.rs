//! Inkling 2 image input: the tile grid, the tower's sizes and the rows for the prefill.

/// Tiles along one axis from the quotient and remainder of the pixel count by the tile side: one
/// more tile for a remainder (the padded part of the last tile).
#[inline]
pub(crate) fn ikv_side_of(q: u64, r: u64) -> u64 {
    match r {
        0_u64 => q,
        1_u64..=u64::MAX => (1_u64).checked_add(q).expect("a number past 64 bits"),
    }
}

/// Tiles along an axis of `px` pixels with tiles of `tile` pixels: the axis rounded up to whole
/// tiles (the image is padded at its bottom / right, never resized).
#[inline]
pub fn ikv_side(px: u64, tile: u64) -> u64 {
    ikv_side_of({ let __a = px; let __b = tile; if __b == 0_u64 { 0_u64 } else { __a / __b } }, { let __a = px; let __b = tile; if __b == 0_u64 { __a } else { __a % __b } })
}

/// A request's prompt placeholders against its images' features: one row each, no more, no less.
#[inline]
pub fn ikv_rows_match(placeholders: u64, features: u64) -> bool {
    ((placeholders) == (features))
}
