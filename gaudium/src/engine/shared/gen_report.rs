//! What one request reports when it ends.

use crate::engine::shared::fork_record::ForkRecord;

#[derive(Debug, Clone, Default)]
pub struct Qwen3GenReport {
    pub prompt_tokens: usize,
    pub generated_tokens: Vec<i32>,
    pub ttft_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_ms: f64,
    pub decode_tok_s: f64,
    pub ms_per_step: f64,
    pub stopped_by_eos: bool,
    pub stopped_by_cancel: bool,
    /// Teacher-forced positions where the engine's greedy token differed from the forced one.
    pub forks: Vec<ForkRecord>,
    /// Sum of exact f64 negative log-likelihoods across teacher-forced positions (`0.0` when unset).
    pub teacher_nll_sum: f64,
    /// Number of teacher-forced positions included in `teacher_nll_sum`.
    pub teacher_nll_count: u64,
    /// Decode launches after the first token (`K = 0`: one per token).
    pub launches: u64,
    /// Decode tokens per launch (`K = 0`: 1.0).
    pub tokens_per_launch: f64,
    /// Decode method label, e.g. `K=0 BF16 greedy` or `dspine K=15 BF16 greedy`.
    pub method: String,
    /// Speculative runs: `P(draft i accepted | verified)` per draft position; empty at `K = 0`.
    pub accept_per_pos: Vec<f64>,
    /// Speculative runs: drafts verified over the request, and how many of them were accepted.
    pub drafted: u64,
    pub draft_accepted: u64,
    /// `sample_check`: rows sampled again on the host, and how many differed from the card.
    pub sample_check_rows: u64,
    pub sample_check_mismatches: u64,
    /// Host-sampled rows the parent drew from the card's top-64 shortlist, and rows it read in
    /// full (a request or row the shortlist cannot decide exactly). Qwen4 Direct only.
    pub shortlist_rows: u64,
    pub full_rows: u64,
    /// Part of `ttft_ms` spent loading or compiling recipes this request used for the first
    /// time in the process (a prefill tile length, a step family).
    pub ttft_recipe_ms: f64,
    /// Prompt rows taken over from the previous request (not prefilled); 0 = a cold prefill.
    /// `prefill_tok_s` counts the rows that were prefilled.
    pub reused_tokens: u64,
    /// Rows of the prompt that equal the prompt the engine held (0 without prefix reuse).
    pub prefix_common: u64,
    /// Where the reused rows came from, and what the host-RAM tier copied for this request
    /// (`None`: the engine has no host tier).
    pub host_tier: Option<crate::engine::shared::tier_report::TierReport>,
    /// What prefix parking copied for this request (`None`: the engine parks nothing).
    pub park: Option<crate::engine::shared::park::ParkReport>,
}
