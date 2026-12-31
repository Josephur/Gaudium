//! Whether a block drafter reads the FP8 output matrix of its target, as `rt/src/safety/draft_head.rt` decides it.

extern "C" {
    fn gr_draft_head_shares(target_fp8: bool, draft_fp8: bool, rows: u64, vocab: u64) -> bool;
}

/// As `ds_shares_head`.
#[inline]
pub fn shares(target_fp8: bool, draft_fp8: bool, rows: u64, vocab: u64) -> bool {
    // SAFETY: plain values; the library keeps nothing and never panics.
    unsafe { gr_draft_head_shares(target_fp8, draft_fp8, rows, vocab) }
}
