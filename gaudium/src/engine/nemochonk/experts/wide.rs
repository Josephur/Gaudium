//! Unified MXFP4 MoE execution for ALL widths `T = 1..=1,024` using ONE arithmetic path
//! (`nc_route -> nc_wave_plan -> moe_mgather -> overlapped mxfp4_deq_sel + CompactTrain MME w1 ->
//! nc_relu2[_p2] -> overlapped mxfp4_deq_sel + CompactTrain MME w2 -> direct_mcomb_pieces`).
//!
//! Single waves use distinct outputs. Cached prompt chains reuse the two
//! weight buffers and the activation after their readers finish. Each wave
//! retains separate Compact destinations until the mixed program retires.
//! The plain pre/post programs use windowed compute.
//!
//! Because every width `T = 1..=1,024` runs the exact same unpacked BF16 `BLayout::Kn` piece
//! geometry `(p_w1, p_w2)`, the exact same MME BF16 FMA reduction with `slot_rows <= 32`, the
//! exact same clamped ReLU^2, and the exact same ascending-ID FP32 combine (`direct_mcomb_pieces`),
//! every token's output is **bit-identical** across `T = 1, 4, 8, 32, 37, 256, 1,024`, mixed tiles,
//! and across both bank storage modes:
//! - **B1 (`BankStorage::HbmDoubleBuffer`)**: runs on `open_compact_mme_reports` (`dca3b856`),
//!   disjoint rotating BF16 banks inside the HBM scratch arena (`T = 1` runs in **1 single
//!   `PreparedDag`** on both Nano and Flash with zero inter-DAG gaps).
//! - **B2 (`BankStorage::SramBDoubleBuffer`)**: runs on `open_compact_mme_sram_b` (`26d0a54a`),
//!   two rotating BF16 banks inside the caller's transient 48 MiB SRAM arena (`0..42 MiB`,
//!   zero persistent SRAM bytes across phases). On Flash wide tiles (`T >= 32`) where `W = 2`
//!   SRAM waves would exceed the wave budget (and where HBM `W = 16` is faster on silicon
//!   anyway), automatically stages into its HBM scratch banks with identical 0-bit arithmetic.

mod chain;
mod prompt_train;
mod banks;
mod combine;
mod joined;
mod mtp;
mod mtp_inline;
mod paired_v2;
mod pieces;
mod plan;
mod plan_v2;
mod post_v2;
mod programs;
mod programs_v2;
mod routed;
mod schedule;
mod sram;
mod steps_v2;
#[cfg(test)]
mod joined_tests;
#[cfg(test)]
mod paired_tests;
#[cfg(test)]
pub(crate) use paired_tests::reading_pages;
#[cfg(test)]
mod tests;

pub(crate) use chain::{allow_auto_chain, chained_scratch, prefill_chain_from_env};
pub use joined::{joined_bf16_plan, JoinedWords, JOINED_BF16_MAX_ROWS};
pub use mtp::WideMtpSchedule;
pub use mtp_inline::emit_bf16_sram_mtp_moe_inline;
pub use paired_v2::check_v2_overlap;
pub(crate) use paired_v2::v2_overlap;
pub use plan::{WideMoeScratchLayout, WidePlan};
pub(crate) use plan_v2::{session_mme_pair_caps, v2_compact_mme_from_env, V2Dispatch};
pub use plan_v2::{
    estimate_v2_moe_block_pages, parse_prefill_slot_h, parse_v2_compact_mme_env,
    v2_compact_route_reason, v2_fp8_128_short_rows_active, v2_fp8_compact_128_short_rows_active,
    V2ScratchLayout, V2WidePlan, DEFAULT_PREFILL_SLOT_H, PREFILL_SLOT_H_ENV,
    SUPPORTED_PREFILL_SLOT_H, V2_COMPACT_MIN_ROWS, V2_COMPACT_MME_ENV, V2_MAX_WIDE_MOE_ROWS,
    V2_SRAM_BANK_MAX_BYTES,
};
pub use schedule::{V2JoinedInput, V2JoinedOutput, WideMoeSchedule};
pub use sram::{ExpertSramMap, ExpertSramUser, SramPhase, SramReservation};

use crate::engine::nemochonk::experts::weights::{LiveExpertSpans, V2Fp8WeightSpans};
use g2cf_exec::arena::Span;

/// Maximum token rows per unified wide MoE pass (`WidePlan` / `V2WidePlan` / `WideMoeSchedule`).
/// Supports canonical `1,024` as well as opt-in large-tile prefill (`2,048` and `4,096`) while
/// keeping `slot_rows <= 32` (`m_fp8 <= 64`) for 0-bit-exact arithmetic across every width.
// TODO(proof #1217): every pooled tensor view and V2 slot_meta index for
// rows <= MAX_WIDE_MOE_ROWS fits within V2_MAX_SLOTS (2048), MAX_COMPACT_TRAINS_TOTAL (480),
// and signed 32-bit TPC tensor coordinates.
pub const MAX_WIDE_MOE_ROWS: u32 = 4_096;

/// Transient per-bank SRAM budget (`21 MiB` per bank = `42 MiB` for 2 rotating banks inside the
/// shared `46 MiB` transient SRAM arena).
pub const SRAM_BANK_BUDGET_BYTES: u64 = 21 << 20;

/// Canonical transient SRAM arena size (`46 MiB`, 128-byte aligned, `0 B` persistent across phases).
pub const EXPERT_SRAM_ARENA_BYTES: u64 = 46 << 20;

/// Standing two-class exactness seam (`EXPERT-RACE.md`):
/// - `Reading`: every prompt token (including short tail tiles `T = 1..=1,024`), always executed
///   by the reading arithmetic (`0` differing bits across `T = 1, 4, 8, 32, 37, 256, 1,024` and
///   mixed tile boundaries).
/// - `Writing`: every generated token (`T = 1..=64`, decode + drafts + concurrent lanes), always
///   executed by the writing arithmetic (`0` differing bits across widths and lanes). Kept
///   strictly separate from `Reading` so `Writing` can swap independently without touching
///   `Reading` or callers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeExecClass {
    Reading,
    Writing,
}

/// Selectable routed-expert backend behind [`WideMoeSchedule`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WideMoeBackend {
    /// V2 FP8-143 SRAM-B (or HBM double-buffer) living-row compacted experts using
    /// `prepare_tiled_windows_reusing` (no `CompactTrain`, works on `open_compact_mme_reports`).
    V2Fp8(V2Fp8WeightSpans),
    /// Fallback BF16 `CompactTrain` path (full uncompacted or load-time dead-channel compacted).
    Bf16Fallback(Option<LiveExpertSpans>),
}

/// Where the rotating unpacked BF16 expert weight banks live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BankStorage {
    /// B1: disjoint rotating BF16 banks inside HBM scratch (`open_compact_mme_reports` / `dca3b856`).
    HbmDoubleBuffer,
    /// B2: two rotating BF16 banks inside transient SRAM (`open_compact_mme_sram_b` / `26d0a54a`).
    /// Fails closed if `sram_arena` is outside Gaudi 2 SRAM, misaligned, or smaller than required.
    SramBDoubleBuffer { sram_arena: Span },
}

impl BankStorage {
    pub const fn wants_sram(self) -> bool {
        matches!(self, Self::SramBDoubleBuffer { .. })
    }
}

/// Caller options for unified wide MXFP4 MoE emission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WideMoeOptions {
    pub storage: BankStorage,
    /// Verified at upload by `upload_moe_block_weights_checked`: `[w1_all_normal, w2_all_normal]`.
    /// When true for a pool, sets `MXFP4_FAST_NORMAL_FLAG | MXFP4_MME_ZERO_FLAG` on `mxfp4_deq_sel`;
    /// when false, falls back to the generic exact 4,096-pair decode path (never guesses).
    pub scales_normal: [bool; 2],
}

impl Default for WideMoeOptions {
    fn default() -> Self {
        Self { storage: BankStorage::HbmDoubleBuffer, scales_normal: [false, false] }
    }
}
