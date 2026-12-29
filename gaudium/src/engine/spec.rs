//! Speculative decoding of the dense Qwen3 / Qwen3.5 / Qwen3.8 family: the graph of a verify step of several
//! rows with a gated DeltaNet checkpoint per row and acceptance on the card, and the drafters' graphs.
//!
//! This is a child module of `engine::qwen3` (declared there with `#[path]`), so it reuses that
//! module's private graph helpers without widening their visibility.
//!
//! One launch of a step recipe `g_spec_*_T{T}_C{nch}` does, for `T = K + 1` rows:
//! - **verify**: row 0 = the last accepted token, rows `1..=K` = drafts; embed -> every trunk
//!   layer over `T` rows (causal attention writing KV rows `cursor .. cursor + T`; Gated DeltaNet
//!   layers starting from checkpoint slot `a_in[0]` of the previous step's state ring and writing
//!   one state checkpoint per row into the other ring) -> final norm -> `lm_head` -> argmax;
//! - **accept** (`gaudium_accept_t`): the longest draft prefix with `ids[i + 1] == tokens[i]` ->
//!   `a_out` (row to resume from), `cursor_out = cursor + a + 1`, `emitted` (accepted drafts, then
//!   the bonus token `tokens[a]`, then `-1`);
//! - **draft** (optional, a device drafter such as DSpine): the drafter's context update for the
//!   verified rows and its next block -> `next_ids` (row 0 = the bonus token).
//!
//! All step state stays on the card and alternates between two buffers by step parity (`ids` /
//! `next_ids`, `cursor` / `cursor_out`, `a_in` / `a_out`, `emitted`, the two DeltaNet state
//! rings), so the host only launches, waits, and reads the `emitted` row. With a device drafter
//! nothing the host launches depends on a device value, so the next step is enqueued while the
//! current one runs.
//!
//! Exactness: tokens are always the verify argmax chain, so the stream equals the engine's own
//! non-speculative `K = 0` stream whatever the drafts are; a wrong draft only shortens the
//! accepted prefix. Rows after the accepted prefix leave KV rows and state checkpoints behind
//! that the next step overwrites (KV) or never selects (checkpoints).
//!
//! Sampled requests run the same loop on a second recipe family (`g_spec_*s_T{T}_C{nch}`): the
//! on-card sampler (`engine::sampler`) replaces the argmax, so verify row `i` at cursor `c`
//! draws the token at sequence index `c + i + 1` with that index's noise. The token at an index
//! is a function of (prefix, seed, index) only, so the accept kernel is unchanged ("draft equals
//! the row's token") and the stream equals the `K = 0` stream of the same seed by construction.
//! Greedy requests never launch that family; their graphs and fingerprints are untouched.

use super::*;

pub use crate::engine::shared::drafts::dflash2;
#[path = "spec_dflash2_step.rs"]
pub mod dflash2_step;
#[cfg(test)]
#[path = "spec_dflash2_tests.rs"]
pub(crate) mod dflash2_tests;
#[cfg(test)]
#[path = "spec_dspine_tests.rs"]
pub(crate) mod dspine_tests;
pub use crate::engine::shared::drafts::dspine;
// --- mtptree: the MTP drafter and tree verify ---
#[path = "mtp.rs"]
pub mod mtp;
#[path = "tree_step.rs"]
pub mod tree_step;
// --- step: checkpoint-free DeltaNet verify rows (`--gdn-verify replay`) ---
#[path = "spec_replay.rs"]
pub mod replay;
// --- step: DeltaNet verify rows on the MME (`--gdn-verify mme`, not token-identical) ---
#[path = "spec_vmme.rs"]
pub mod vmme;
// --- lookup: prompt-lookup rows of the chain drafters, and the host's own search ---
pub use crate::engine::shared::spec::lookup;
// --- the parts of this file by meaning (each a child module in `spec/`) ---
#[cfg(test)]
#[path = "spec/tests.rs"]
mod tests;
#[path = "spec/verification.rs"]
mod verification;
pub use self::verification::*;

pub use crate::engine::shared::spec::{
    info::SpecInfo,
    method::{OracleRequest, SpecConfig, SpecMethod, SPEC_MAX_ROWS},
    share::{LaneShare, SharedWidth},
    stats::SpecStats,
    width::WidthPolicy,
};

/// Row recurrence with vector-loaded gate scalars (checkpoint form; served by the step glue).
pub const GDNV_ELF: &str = "GAUDIUM_GDNV_ELF";

