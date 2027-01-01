//! Which token each row of a block drafter's readout stands for, and whether the drafter reads the FP8 output matrix of
//! its target, as `rt/src/safety/draft_head.rt` decides it.

extern "C" {
    fn gr_draft_head_token(row: u64, rows: u64, vocab: u64, has_eos: bool, eos: u64) -> u64;
    fn gr_draft_head_shares(target_fp8: bool, draft_fp8: bool, rows: u64, vocab: u64) -> bool;
}

/// As `ds_draft_token`.
#[inline]
pub fn token(row: u64, rows: u64, vocab: u64, eos: Option<u64>) -> u64 {
    // SAFETY: plain values; the library keeps nothing and never panics.
    unsafe { gr_draft_head_token(row, rows, vocab, eos.is_some(), eos.unwrap_or(0)) }
}

/// As `ds_shares_head`.
#[inline]
pub fn shares(target_fp8: bool, draft_fp8: bool, rows: u64, vocab: u64) -> bool {
    // SAFETY: as in `token`.
    unsafe { gr_draft_head_shares(target_fp8, draft_fp8, rows, vocab) }
}
