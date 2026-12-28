//! What names a cached stage program.

use super::wide_moe::ExpertClass;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct DecodeProgramKey {
    pub lane: usize,
    pub sub_rows: u32,
    pub border_row_offset: u32,
    pub ctx_bucket: u32,
    pub want_all_logits: bool,
    pub expert_class: ExpertClass,
}

/// Lane- and position-independent cache key for wide (`T = 17..=1,024`) [`WideMoeSchedule`]
/// sub-programs. Because `WideMoeSchedule` reads only `(r_block_in, r_post_mixer)` and static
/// block weights, one compiled entry per `(block_idx, sub_rows)` serves all tiles, all context
/// lengths `0..1M`, and all lanes with `0.00 ms` host prepare after first use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct WideMoeCacheKey {
    pub block_idx: usize,
    pub sub_rows: u32,
    pub expert_class: ExpertClass,
    pub r_block_in_addr: u64,
    pub r_post_mixer_addr: u64,
    pub r_out_addr: u64,
    pub scratch_addr: u64,
}
