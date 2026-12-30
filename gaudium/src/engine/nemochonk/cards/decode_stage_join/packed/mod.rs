//! Packed multi-lane trunk decode writing step (`M >= 2`, `sum(row_count) <= PACKED_MAX_ROWS`)
//! for arbitrary multi-user NemoChonk Flash-422B and Nano-95B.
//!
//! Runs every stateless weight operation **ONCE** across all `sum(row_count)` packed rows
//! (`Embed`, `WresReadNorm`, `wqkv`/`wo_gate`/`wo`, `wq`/`wk`/`wv`, indexer `wq_b`/`wk`/`weights_proj`,
//! `DenseFfn`, routed `V2 FP8-143` / `BF16` `ShortcutMoe`, `WresWrite[2]`, and `Final LM Head +
//! HeadPick/Lists`), while dispatching stateful per-lane mixers (`GDP` recurrent state/conv and
//! `Sparse MQA` KV/indexer caches) independently per slice `m in 0..M` using each lane's own
//! `LaneStatePlan` spans and each lane's own `ctx_bucket_m`.

mod cache;
mod compile;
mod layout;
mod mixer;
mod plan;
#[cfg(test)]
mod tests;

pub(crate) use cache::{
    trunk_page_shares, DecodePackedCache, DEFAULT_PACKED_CACHE_CAPACITY, DEFAULT_PACKED_MAX_COMMAND_PAGES,
};
pub(in crate::engine::nemochonk::cards) use compile::compile_packed_stage_writing;
pub(crate) use layout::{
    parse_packed_step_env, PackedLaneSlice, PackedProgramKey, PACKED_MAX_ROWS, PACKED_MIN_LANES,
    PACKED_STEP_DEFAULT_ROWS,
};
#[allow(unused_imports)]
pub(crate) use layout::{
    CachedPackedWritingProgram, PackedCtrlLayout, PackedSliceKey, PlannedPackedWriting,
    PACKED_STEP_ENV,
};
#[allow(unused_imports)]
pub(crate) use plan::plan_packed_stage_writing;
