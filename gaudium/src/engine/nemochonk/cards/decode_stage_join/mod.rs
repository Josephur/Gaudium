//! Whole-stage unified WRITING program builder for NemoChonk Direct-SCAL (`T = 1..=64`).
//!
//! Collapses an entire pipeline stage (`Embed` + all `GDP` / `Sparse MQA` / `Dense FFN` /
//! `V2 FP8-143 Shortcut MoE` blocks + optional `Final LM Head`) into **ONE cached `PreparedDag`**
//! per stage and row count for `T = 1, 2, 3, 4, 5, 8` (4 programs across a 4-card Flash step
//! instead of 260–380+) and minimal `PreparedDag`s for `T = 16, 64`, with zero differing bits:
//!
//! 1. **Stage-uniform rotating V2 SRAM banks (`0..21 MiB`, `21..42 MiB`, `0 B` persistent):**
//!    Every V2 MoE block on the stage declares the same bank span via
//!    [`WideMoeSchedule::emit_v2_into_stage`], carrying explicit `prev_bank_readers` WAR edges
//!    across blocks so `Dag::with_tiled_reuse` accepts heterogeneous `d_exp_live` (`2,304..7,168`)
//!    inside one single `PreparedDag`.
//! 2. **R1 #11 fused wide-residual boundaries (`nc_wres_wr[2]_rn[2]`):**
//!    Fuses sublayer stream writes with the next sublayer's read+norm(s) across consecutive blocks
//!    and Final Head, turning 2–3 passes over `{D, S, T}` into 1 launch (0 bit diffs).
//! 3. **Sub-chunked GDP control slab (`T = 1..=64` regardless of `conv_side`):**
//!    Runs 1 `gdp_preps + gdp_grid` pass when `T <= conv_side` (preserving exact drafted rollback)
//!    and `ceil(T / min(conv_side, 16))` sequential sub-chunks inside the same DAG for wider
//!    writing widths (`T = 5, 8, 16, 64`), eliminating any `conv_side` fallback cliff.
//! 4. **Disjoint block-packed FP32 LM Head (`[cols, rows, n_col_blocks]`):**
//!    Collapses the 33 separate Final Head DAGs at `rows > 1` into 0 extra DAGs inside the last
//!    stage's single `PreparedDag` without reading `output_w` more than once (0 bit diffs).

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod compile;
mod priority;
mod burst;
mod exact;
mod helpers;
mod layout;
pub mod packed;
mod plan;
mod observed;
pub(super) use observed::StepReaders;
mod plan_head;
mod plan_mixer;
mod residual;
#[cfg(test)]
mod card_tests;
#[cfg(test)]
mod exact_order_tests;
#[cfg(test)]
mod format_tests;
#[cfg(test)]
mod exact_tests;
#[cfg(test)]
mod tests;

pub(super) use compile::{compile_unified_stage_writing, order_shape, shape_digest, StageOrder, STAGE_ORDER_ENV};
pub(super) use exact::{require_bf16_join, BF16_JOIN_ENV};
pub(crate) use layout::{
    decode_blocked_fp32_logits, kept_scores, listable, CachedUnifiedWritingProgram,
    HeadLogitsLayout, HeadPick, HeadPickKind, V2MoeBlockCounts, UNIFIED_WRITING_MAX_ROWS,
};
#[allow(unused_imports)]
pub(crate) use layout::{
    bind_stage_v2_weights, PlannedUnifiedWriting, UnifiedCtrlLayout, HEAD_F32_COL_BLOCK,
    MAX_JOINED_STAGE_NODES,
};
#[allow(unused_imports)]
pub(crate) use plan::plan_unified_stage_writing;
