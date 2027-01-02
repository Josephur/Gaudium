//! Cached and fused wide-prefill stage programs (D1 + R1 Finding #11) for NemoChonk Direct-SCAL.
//!
//! Reuses [`PreparedProgramCache`], [`ctx_bucket_for`], and [`PinnedLauncher`] from
//! [`super::decode_cache`] without modifying the decode/MTP cache path:
//! 1. Compiles each chunk-aligned wide prefill segment (`sub_rows >= 32`, `sub_rows % 16 == 0`,
//!    `cur_pos % 16 == 0`, e.g. canonical `T = 1,024`, `512`, `256`, `64`) ONCE per
//!    `(lane, sub_rows, border_row_offset, ctx_bucket, state_parity, conv_slot_in, want_all_hidden,
//!    want_last_row_head)`. Consecutive prepared DAGs run as a sequence between wide expert steps
//!    with one fixed-address HBM control-slab upload (`s_toks`, `s_cur_4`, `s_slot_full`).
//! 2. Fuses each GDP block (`4 MME projs + gdp_gate + 1..4 x (D2 prepja+prepjb + GdpTile(256) +
//!    post) + wo + fused wres`) into ONE `PreparedDag` (reusing ONE `GdpTile` work buffer via
//!    `GdpTile::reuse_spans`), cutting 240 GDP DAGs -> 40 across Flash.
//! 3. Fuses each Sparse MQA block (`idx_prep + HBM-fused scan + QKV` in 1 DAG at `<= 32K`, or
//!    `idx_prep + QKV` + SRAM-stream panels at `> 32K`, with panel zero joined to prep in time order).
//!    Each attention wave includes `wo + fused wres`. Shared blocks attach QKV to wave zero.
//! 4. Folds in R1 Finding #11 ([`super::wres_fused`]): collapses every BF16 Mixer -> FFN boundary
//!    (2 stream passes -> 1 via `nc_wres_wr_rn`) and every BF16 FFN -> next block boundary
//!    (3 stream passes -> 1 via `nc_wres_wr2_rn2` / `nc_wres_wr_rn2` / `nc_wres_wr2_rn`), keeping
//!    every output bit-for-bit identical to the uncached wide path and to `T = 1`.
//! 5. Obeys the SRAM arena join rule agreed with N2: Mixer and MoE/FFN run in separate
//!    `PreparedDag`s so transient SRAM drains between `*` DSA and `E` MoE phases.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod compile;
mod layout;
mod mask;
pub(super) use mask::stage_cache;
mod options;
mod order;
mod page_budget;
mod plan;
mod plan_dense;
mod plan_dsa;
mod plan_gdp;
mod record;
mod roles;
mod split;
mod tile_options;
#[cfg(test)]
mod tests;

pub(super) use compile::compile_cached_prefill_program;
pub(crate) use compile::{can_use_cached_prefill, PrefillDonor};
pub(crate) use layout::{
    CachedPrefillProgram, CachedPrefillStep, PrefillDagKind, PrefillFixedKey, PrefillProgramKey,
    DEFAULT_PREFILL_CACHE_CAPACITY,
};
#[cfg(feature = "rapid-stage")]
pub(crate) use layout::{release_fixed_if_unique, CachedPrefillFixed};
#[cfg(test)]
pub(crate) use layout::{PrefillCtrlLayout, WideMoeStepSpec};
#[allow(unused_imports)]
pub(crate) use layout::{PlannedPrefillDag, PlannedSplitLoop, PlannedStagePrefill};
pub(crate) use options::PrefillOptions;
pub(crate) use roles::{Role, Roles};
#[allow(unused_imports)]
pub(crate) use options::WaveOrder;
#[allow(unused_imports)]
pub(crate) use order::PrefillDagOrder;
#[allow(unused_imports)]
pub(crate) use page_budget::{stage_pages, StagePages, POOL_PAGES};
#[cfg(test)]
pub(crate) use page_budget::pool_pages;
#[allow(unused_imports)]
pub(crate) use plan::plan_cached_stage_prefill;
#[allow(unused_imports)]
pub(crate) use tile_options::{
    MixerSplit, TileOptions, ADAPTIVE_ENV, LANE_TILES, SHORT_TILE_ROWS, SPLIT_ENV,
};
