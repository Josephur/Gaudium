//! Reusable prepared-program cache and multi-block DAG joining for Direct-SCAL decode/verify.
//!
//! Eliminates per-token `prepare_tiled_windows_reusing` overhead (~59 ms/token on 4-card Flash)
//! and per-sublayer launch gaps (~6.6 ms across 250 separate launches) by:
//! 1. Moving every per-step changing value (`input_tokens`, `cur_pos`, `valid`, and per-GDP-block
//!    `conv_slot_in`) into ONE fixed-address HBM control slab validated and uploaded in a single
//!    ~256 B transfer before launch (matching Inkling 2 / Gemma 4 Direct).
//! 2. Preparing each stage's programs ONCE per `(lane, sub_rows, border_row_offset, ctx_bucket,
//!    want_all_logits)` via [`PreparedProgramCache`] (model-agnostic bounded LRU container ready
//!    to live in `engine/multi_card/`).
//! 3. Joining adjacent sublayers (`Embed` + up to `MAX_BLOCKS_PER_JOINED_DAG` consecutive
//!    `Mixer + FFN` blocks per `PreparedDag`) and running the whole stage in ONE
//!    `DagSession::run_sequence` call.
//!
//! Safety invariants:
//! - Every static span, alignment, and capacity bound is validated at prepare time.
//! - Every dynamic control word (`cur_pos + sub_rows <= ctx_bucket <= max_ctx`, every token ID
//!   in `0..vocab`, every `conv_slot < 2 * conv_side`) is validated on EVERY step before upload.
//! - Every cached `PreparedDag` is explicitly released via `DagSession::release` on LRU eviction
//!   and on `drain_and_close` before closing the session.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod ctrl;
mod indexer;
mod mixer_input;
mod mtp;
mod mtp_batch;
mod mtp_compile;
mod mtp_prime;
mod mtp_step;
mod scan_len;
mod stage_compile;
mod stage_plan;
mod wide_moe;
#[cfg(test)]
mod mtp_batch_tests;
#[cfg(test)]
mod scan_tests;
#[cfg(test)]
pub(super) mod residency;
#[cfg(test)]
mod tests;

pub(crate) use ctrl::{DecodeProgramKey, WideMoeCacheKey};
pub(crate) use mtp::{
    pinned_row_cat, pinned_row_list, CachedMtpProgram, MtpCtrlLayout, MtpDraftHeadMode,
    MtpProgramKey, MtpProgramKind, MTP_CACHE_MAX_DEPTH,
};
pub(crate) use mtp_prime::{
    mtp_prime_max_rows_for_scratch, mtp_prime_only_bytes_needed, plan_mtp_prime_only_dag,
    probe_mtp_prime_only_dag, MtpPrimeCtrlLayout, MTP_PRIME_BATCH_WIDTHS,
};
pub(crate) use mtp_batch::{
    batch_chunk_sizes, MtpBatchCtrlLayout, MtpBatchDraftInput, MtpBatchKey, MtpBatchLaneKey,
    MTP_BATCH_MAX_LANES, MTP_BATCH_MIN_LANES,
};
pub(super) use mtp_batch::compile_cached_mtp_batch_program;
pub(crate) use stage_plan::{JoinedNodeGroup, PinnedLauncher, StageDecodeUnit};
pub(crate) use scan_len::{step_ctx_bucket, FINE_SCAN_ENV};
pub(crate) use wide_moe::ExpertClass;
pub(super) use mixer_input::{MixerFormats, MixerInput};
pub(super) use indexer::{
    decode_indexer_scan, emit_sparse_qkv, emit_sparse_steps,
    lower_decode_indexer, push_dsa_step, push_unique_span,
};
pub(super) use mtp_compile::compile_cached_mtp_program;
pub(super) use stage_compile::{dummy_launch, ProbeLauncher};
pub(super) use wide_moe::{open_wide_moe_schedule, prepare_wide_moe_program};
pub use crate::engine::multi_card::program_cache::{
    ctx_bucket_for, PreparedProgramCache, ProgramCacheStats, DEFAULT_CACHE_CAPACITY,
    MIN_FREE_CMD_PAGES_FOR_COMPILE,
};
#[cfg(test)]
pub(crate) use mtp::MtpDecodeUnit;
#[cfg(test)]
pub(crate) use mtp_batch::plan_cached_mtp_batch_program;
#[cfg(test)]
pub(crate) use mtp_compile::{plan_cached_mtp_program, plan_cached_mtp_program_with_v2};
#[cfg(test)]
pub(crate) use stage_plan::plan_joined_stage_decode;

/// Maximum consecutive logical blocks joined into one `PreparedDag` (keeps command pages compact
/// under `stock-sram`'s 128-slot completion depth while collapsing ~69 DAGs/stage down to ~4).
pub(crate) const MAX_BLOCKS_PER_JOINED_DAG: usize = 4;
