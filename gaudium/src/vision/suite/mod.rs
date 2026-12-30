//! The vision regression suite (`gaudium --vision-suite <suite.json>`): every speculative method
//! with fixed images, checked against the engine's own K=0 stream (AGENTS.md section 7).
//!
//! The suite file (`gaudium/tests/vision_suite/suite.json`) lists the fixed image cases, a text
//! request, the sampler settings and the rows: models, each with its methods (K=0 and every
//! drafter). A row is one child process `gaudium --generate`, run one after another; this
//! process never opens the card, it only waits for each child to exit before it starts the
//! next. One child serves, on one engine load:
//!
//! 1. the text request, on an engine that has never seen an image;
//! 2. every image case (its images given to that request only);
//! 3. the text request again (`--after-prompt-file`): an image request leaves no state behind
//!    when these tokens equal those of step 1;
//!
//! each request under every sampler setting (greedy and seeded sampled), each run preceded by
//! its K=0 reference on the same engine (`--compare-k0`). Per row the suite checks:
//! - **identity**: every run is token-identical to its K=0 reference; an opt-in method (a draft
//!   tree) may fork only at a traced tie of the BF16 logits (the run's margin trace);
//! - **semantics**: every answer (decoded with the model's tokenizer) holds one of the accepted
//!   words of every expected group, so a stream that is identical but wrong still fails;
//! - **after**: step 3 gives step 1's tokens under every sampler setting.
//!
//! The verdict is the verified `vs_identity_ok` / `vs_row_ok` (`gaudium/decisions/src/vision_suite.rs`);
//! this module parses, runs processes and reads text. A new model family or drafter (Gemma 4
//! and its `-assistant` drafter) is a further `models` entry or `methods` entry of the suite
//! file; nothing here is specific to one.

use std::time::Duration;

mod judge;
mod manifest;
mod parse;
mod runner;
#[cfg(test)]
mod tests;

pub use judge::{judge, judge_with_plan, RowPlan, RowResult};
#[cfg(test)]
pub(crate) use runner::row_process;
pub use manifest::{Expect, ImageCase, Method, ModelRow, Suite};
pub use parse::{
    answer_ok, bf16_ulp, classify, near_tie, parse_child_stderr, ChildReport, IdentityLine,
    RunReport,
};
pub use runner::{child_args, child_command, run, table_line, ChildCommand, SuiteOptions};

/// Pause between two rows: the next child opens the card only after the previous one exited
/// and the driver has finished releasing the device.
pub(super) const SETTLE: Duration = Duration::from_secs(3);
