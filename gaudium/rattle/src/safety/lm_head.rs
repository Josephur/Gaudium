//! Which format the output layer of a load gets, or why the load is refused, and the bytes that a program takes for rows
//! of it, as `rt/src/safety/lm_head.rt` decides them. A plan is its place in `LmHeadPlan`: BF16, FP8, refused for tied
//! embeddings, for the family, for the trunk.
use super::Num;

extern "C" {
    fn gr_lm_head_plan(requested: bool, tied: bool, family_ok: bool, trunk_fp8: bool) -> u8;
    fn gr_lm_head_is_fp8(plan: u8) -> bool;
    fn gr_lm_head_refused(plan: u8) -> bool;
    fn gr_lm_head_row_scratch(rows: u64, width: u64, element: u64, needed: bool) -> Num;
}

/// As `lm_head_plan`.
#[inline]
pub fn plan(requested: bool, tied: bool, family_ok: bool, trunk_fp8: bool) -> u8 {
    // SAFETY: plain values; the library keeps nothing and never panics.
    unsafe { gr_lm_head_plan(requested, tied, family_ok, trunk_fp8) }
}

/// As `lm_head_is_fp8`.
#[inline]
pub fn is_fp8(plan: u8) -> bool {
    // SAFETY: as in `plan`.
    unsafe { gr_lm_head_is_fp8(plan) }
}

/// As `lm_head_refused`. A number that is no plan is refused.
#[inline]
pub fn refused(plan: u8) -> bool {
    // SAFETY: as in `plan`.
    unsafe { gr_lm_head_refused(plan) }
}

/// As `row_scratch`.
#[inline]
pub fn row_scratch(rows: u64, width: u64, element: u64, needed: bool) -> Option<u64> {
    // SAFETY: as in `plan`.
    unsafe { gr_lm_head_row_scratch(rows, width, element, needed) }.get()
}
