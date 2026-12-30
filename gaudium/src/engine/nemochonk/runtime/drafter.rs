//! Generic speculative drafter slot and built-in 3-deep MTP drafter for NemoChonk.
//!
//! Keeps the drafter slot generic ([`NemoDrafter`]) so:
//! - Flash runs its built-in 1-block, 3-deep MTP drafter (own experts + sparse attention),
//! - Nano can run either its built-in MTP drafter or published external drafters
//!   (`DSpine`, `DFlash2`), and
//! - Flash can immediately load a future DSpine/DFlash2 drafter without scheduler changes.
//!
//! Exactness invariant (AGENTS.md §5):
//! For the same weight and KV formats and identical sampling seed/params, every drafter
//! verified through [`verify_draft_block`] emits the exact same token sequence, token for
//! token, as `K = 0` decoding.

use crate::engine::nemochonk::block::BoundaryBytes;
use crate::engine::nemochonk::spec::NemoChonkSpec;
use crate::engine::shared::spec::lookup::{prompt_lookup_min, SuffixLookup};
use crate::json::{parse_json, JsonValue};
use std::path::Path;

/// Default depth of NemoChonk's built-in Multi-Token Prediction block.
pub const DEFAULT_MTP_DEPTH: usize = 3;

/// Family-owned Direct drafting facts shared between loaded engines and pre-load server planning.
pub(crate) const DIRECT_DRAFTING: crate::engine::shared::spec::DirectDrafting =
    crate::engine::shared::spec::DirectDrafting {
        samples: true,
        multi_lane_width: None,
        fixed_widths: &[("mtp", &[DEFAULT_MTP_DEPTH as u64])],
        beside_widths: None,
        lookup: Some(lookup_drafts),
    };

/// The most drafts this process lets a prompt lookup put in a step beside `kind`.
fn lookup_drafts(kind: &str) -> u64 {
    let width = if kind == "mtp" { super::engine::lookup_max_from_env().unwrap_or(0) } else { 0 };
    longest_lookup(width, prompt_lookup_min()) as u64
}

/// A lookup of `width` drafts that is on only with a shortest match `min`.
pub(crate) fn longest_lookup(width: usize, min: Option<usize>) -> usize {
    min.map_or(0, |_| width)
}

/// Identifies which speculative drafter occupies the generic drafter slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrafterKind {
    /// Speculation disabled (`K = 0`).
    None,
    /// Built-in 1-block Multi-Token Prediction drafter run autoregressively `depth` steps
    /// (NemoChonk default: `depth = 3`).
    BuiltInMtp { depth: usize },
    /// External DSpine block drafter (e.g. `b8` -> 7 drafted tokens per step).
    DSpine { block_size: usize },
    /// External DFlash2 block drafter (e.g. `b16` -> 15 drafted tokens per step).
    DFlash2 { block_size: usize },
    /// Lossless host-side prompt lookup alone (uses shared `SuffixLookup`).
    PromptLookup { max_draft: usize },
}

impl DrafterKind {
    /// Maximum number of draft tokens proposed per target verify step (`0` for `None`).
    pub const fn max_draft_k(self) -> usize {
        match self {
            Self::None => 0,
            Self::BuiltInMtp { depth } => depth,
            Self::DSpine { block_size } | Self::DFlash2 { block_size } => {
                block_size.saturating_sub(1)
            }
            Self::PromptLookup { max_draft } => max_draft,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::BuiltInMtp { .. } => "mtp",
            Self::DSpine { .. } => "dspine",
            Self::DFlash2 { .. } => "dflash2",
            Self::PromptLookup { .. } => "lookup",
        }
    }
}

/// Geometry and measured memory profile of a drafter, read from checkpoint metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DrafterSpec {
    pub kind: DrafterKind,
    /// Resident weights and per-lane state bytes placed on the last card (`rank == N - 1`).
    pub bytes: BoundaryBytes,
}

impl DrafterSpec {
    pub fn none() -> Self {
        Self { kind: DrafterKind::None, bytes: BoundaryBytes::default() }
    }
}

/// Per-step context handed to a drafter on the last stage after the target model produces
/// `anchor_token` at `anchor_pos`.
#[derive(Clone, Copy, Debug)]
pub struct DraftContext<'a> {
    pub lane: usize,
    /// Sequence position of `anchor_token`.
    pub anchor_pos: u64,
    /// Last committed target token (`t_0`).
    pub anchor_token: i32,
    /// Remaining generation budget (`max_tokens - emitted_so_far`, >= 1).
    pub remaining_tokens: usize,
    /// Remaining context room (`max_ctx - (anchor_pos + 1)`).
    pub remaining_ctx: u64,
    /// Stop token IDs: drafting stops immediately if a draft proposes a stop token.
    pub eos_tokens: &'a [i32],
}

impl DraftContext<'_> {
    /// Maximum number of draft tokens that can legally be verified without overflowing
    /// `remaining_tokens` or `remaining_ctx`.
    // TODO(rusty-bends-overhaul): capped draft count never causes target verify to exceed max_ctx or max_tokens.
    pub fn allowed_drafts(&self, drafter_max_k: usize) -> usize {
        // Target verify runs `1` anchor + `k` drafts and can emit up to `1 + k` tokens,
        // consuming up to `1 + k` context positions. Since the anchor itself produces 1 token,
        // `k` is bounded by `remaining_tokens - 1` and `remaining_ctx`.
        let by_budget = self.remaining_tokens.saturating_sub(1);
        let by_ctx = usize::try_from(self.remaining_ctx).unwrap_or(usize::MAX);
        drafter_max_k.min(by_budget).min(by_ctx)
    }
}

/// Generic drafter slot interface implemented by built-in MTP, DSpine, and DFlash2.
pub trait NemoDrafter: Send {
    fn kind(&self) -> DrafterKind;

    /// Measured bytes placed on card `N - 1` for the N-card placement planner.
    fn plan_bytes(&self) -> BoundaryBytes;

    /// Proposes `0..=ctx.allowed_drafts(self.kind().max_draft_k())` candidate tokens
    /// following `ctx.anchor_token`.
    fn propose(&mut self, ctx: &DraftContext<'_>) -> Result<Vec<i32>, String>;

    /// Seeds a lane's committed history after prompt prefill (used by prompt lookup and
    /// context-aware drafters). Never pass speculative or padded tokens here.
    fn feed_prompt(&mut self, _lane: usize, _prompt_tokens: &[i32]) -> Result<(), String> {
        Ok(())
    }

    /// Reports the verification outcome (`drafted`, `accepted`) of the most recent step on
    /// `lane` so adaptive selectors (prompt lookup vs neural drafter) can adjust cleanly.
    fn observe_verify(&mut self, _lane: usize, _drafted: usize, _accepted: usize) {}

    /// Notifies the drafter which tokens were committed after verification and the lane's new
    /// committed sequence position (`new_pos`), so it can advance or roll back its own state.
    fn commit(&mut self, lane: usize, committed_tokens: &[i32], new_pos: u64) -> Result<(), String>;

    /// Resets a lane's drafter state (new request or cancellation).
    fn reset_lane(&mut self, lane: usize) -> Result<(), String>;
}

/// No-op drafter for `K = 0`.
pub struct NullDrafter;

impl NemoDrafter for NullDrafter {
    fn kind(&self) -> DrafterKind {
        DrafterKind::None
    }
    fn plan_bytes(&self) -> BoundaryBytes {
        BoundaryBytes::default()
    }
    fn propose(&mut self, _ctx: &DraftContext<'_>) -> Result<Vec<i32>, String> {
        Ok(Vec::new())
    }
    fn commit(&mut self, _lane: usize, _committed: &[i32], _new_pos: u64) -> Result<(), String> {
        Ok(())
    }
    fn reset_lane(&mut self, _lane: usize) -> Result<(), String> {
        Ok(())
    }
}

/// Outcome of verifying a drafted block `[anchor, d_1, ..., d_k]` against target picks
/// `[p_0, p_1, ..., p_k]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyOutcome {
    /// Committed tokens to emit in exact order (always `1..=1 + drafts.len()`).
    pub committed: Vec<i32>,
    /// Number of draft tokens proposed (`drafts.len()`).
    pub drafted: usize,
    /// Number of draft tokens accepted (`0..=drafts.len()`).
    pub accepted: usize,
    /// True if a stop/EOS token was encountered among `committed` (generation should stop).
    pub hit_eos: bool,
    /// Committed sequence position after this step (`start_pos + committed.len() as u64`).
    pub new_pos: u64,
    /// Whether target KV / recurrent state must roll back from `start_pos + 1 + drafted` to `new_pos`.
    pub needs_rollback: bool,
}

/// Verifies target picks `target_picks` (length `1 + drafts.len()`) produced by running the
/// target model on `[anchor, drafts[0], ..., drafts[k-1]]` starting at `start_pos`.
///
/// Exact token-for-token equivalence invariant (AGENTS.md §5):
/// - `target_picks[0]` is the target's choice given `anchor` (identical to K=0 at `start_pos`).
/// - For each `i in 0..drafts.len()`:
///   - `committed` appends `target_picks[i]`.
///   - If `target_picks[i]` is in `eos_tokens` or `committed.len() == remaining_tokens`, stop.
///   - If `target_picks[i] == drafts[i]`, draft `i` is accepted and we verify `target_picks[i + 1]`,
///     which was computed conditioned on the exact same accepted prefix `[..., anchor, drafts[0..=i]]`.
///   - Otherwise, stop immediately: `target_picks[i]` is the exact K=0 token at that position,
///     and `target_picks[i + 1..]` are discarded while the lane rolls back to `new_pos`.
/// - If all `drafts.len()` drafts match (and neither EOS nor `remaining_tokens` stopped us),
///   append the bonus token `target_picks[drafts.len()]`.
// TODO(rusty-bends-overhaul): for every draft vector (including all-wrong, partial, all-right,
// and mid-block EOS), committed tokens equal sequential K=0 target picks token for token.
pub fn verify_draft_block(
    start_pos: u64,
    drafts: &[i32],
    target_picks: &[i32],
    eos_tokens: &[i32],
    remaining_tokens: usize,
) -> Result<VerifyOutcome, String> {
    if target_picks.len() != drafts.len() + 1 {
        return Err(format!(
            "verify_draft_block length mismatch: {} target picks for {} drafts (expected {})",
            target_picks.len(),
            drafts.len(),
            drafts.len() + 1
        ));
    }
    if remaining_tokens == 0 {
        return Err("verify_draft_block called with remaining_tokens == 0".into());
    }

    let mut committed = Vec::with_capacity(target_picks.len().min(remaining_tokens));
    let mut accepted = 0usize;
    let mut hit_eos = false;

    for (i, &draft_tok) in drafts.iter().enumerate() {
        let pick = target_picks[i];
        committed.push(pick);
        if pick == draft_tok {
            accepted += 1;
        }
        if eos_tokens.contains(&pick) {
            hit_eos = true;
            break;
        }
        if committed.len() == remaining_tokens {
            break;
        }
        if pick != draft_tok {
            break;
        }
    }

    // All drafts matched and we haven't hit EOS or token limit: take the bonus token.
    if !hit_eos && accepted == drafts.len() && committed.len() < remaining_tokens {
        let bonus = target_picks[drafts.len()];
        committed.push(bonus);
        if eos_tokens.contains(&bonus) {
            hit_eos = true;
        }
    }

    let executed_rows = (drafts.len() + 1) as u64;
    let committed_rows = committed.len() as u64;
    let new_pos = start_pos
        .checked_add(committed_rows)
        .ok_or("verify_draft_block position overflow")?;
    // Rollback is needed whenever target executed rows beyond the committed tokens (rejected
    // drafts or mid-block EOS/limit).
    let needs_rollback = committed_rows < executed_rows;

    Ok(VerifyOutcome {
        committed,
        drafted: drafts.len(),
        accepted,
        hit_eos,
        new_pos,
        needs_rollback,
    })
}

/// Step function invoked once per autoregressive MTP depth step (`0..depth`) inside
/// [`BuiltInMtpDrafter`].
///
/// On a live card, this runs the compiled MTP Direct-SCAL DAG (1 block: own 512 MXFP4 experts +
/// sparse attention + head readout) on card `N - 1`. In host tests, a mock/reference predictor
/// implements this trait.
pub trait MtpBlockRunner: Send {
    /// Runs one autoregressive step of the built-in MTP block for `lane` at `pos`, conditioned
    /// on `prev_token`, returning the predicted next draft token.
    fn step_mtp(&mut self, lane: usize, pos: u64, prev_token: i32) -> Result<i32, String>;

    /// Rewinds or advances the MTP block's own sparse-attention K/V cursor for `lane` to `pos`.
    fn set_cursor(&mut self, lane: usize, pos: u64) -> Result<(), String>;

    /// Clears the MTP block's state for `lane`.
    fn reset_lane(&mut self, lane: usize) -> Result<(), String>;
}

/// Built-in 1-block, `depth`-deep (default 3) Multi-Token Prediction drafter for NemoChonk.
pub struct BuiltInMtpDrafter<R: MtpBlockRunner> {
    depth: usize,
    bytes: BoundaryBytes,
    runner: R,
    lane_cursors: Vec<u64>,
}

impl<R: MtpBlockRunner> BuiltInMtpDrafter<R> {
    pub fn new(depth: usize, lanes: usize, bytes: BoundaryBytes, runner: R) -> Result<Self, String> {
        if depth == 0 {
            return Err("BuiltInMtpDrafter requires depth >= 1".into());
        }
        if lanes == 0 {
            return Err("BuiltInMtpDrafter requires lanes >= 1".into());
        }
        Ok(Self { depth, bytes, runner, lane_cursors: vec![0; lanes] })
    }

    pub fn runner_mut(&mut self) -> &mut R {
        &mut self.runner
    }
}

impl<R: MtpBlockRunner> NemoDrafter for BuiltInMtpDrafter<R> {
    fn kind(&self) -> DrafterKind {
        DrafterKind::BuiltInMtp { depth: self.depth }
    }

    fn plan_bytes(&self) -> BoundaryBytes {
        self.bytes
    }

    fn propose(&mut self, ctx: &DraftContext<'_>) -> Result<Vec<i32>, String> {
        let k = ctx.allowed_drafts(self.depth);
        if k == 0 {
            return Ok(Vec::new());
        }
        if ctx.lane >= self.lane_cursors.len() {
            return Err(format!("MTP propose invalid lane {}", ctx.lane));
        }
        let mut drafts = Vec::with_capacity(k);
        let mut prev = ctx.anchor_token;
        let mut pos = ctx.anchor_pos;
        for _ in 0..k {
            let next = self.runner.step_mtp(ctx.lane, pos, prev)?;
            drafts.push(next);
            pos = pos.checked_add(1).ok_or("MTP draft pos overflow")?;
            prev = next;
            // Stop drafting once an EOS token is predicted (no point proposing past EOS).
            if ctx.eos_tokens.contains(&next) {
                break;
            }
        }
        Ok(drafts)
    }

    fn commit(&mut self, lane: usize, _committed: &[i32], new_pos: u64) -> Result<(), String> {
        if lane >= self.lane_cursors.len() {
            return Err(format!("MTP commit invalid lane {lane}"));
        }
        self.lane_cursors[lane] = new_pos;
        self.runner.set_cursor(lane, new_pos)
    }

    fn reset_lane(&mut self, lane: usize) -> Result<(), String> {
        if lane >= self.lane_cursors.len() {
            return Err(format!("MTP reset invalid lane {lane}"));
        }
        self.lane_cursors[lane] = 0;
        self.runner.reset_lane(lane)
    }
}

/// Config-driven description of an external block drafter (`DFlash2` or `DSpine`) parsed from
/// `<draft_dir>/config.json` without hardcoding any model width, layer count, tap list, or block
/// size. Supports Nano's published drafters (`NemoChonk-Nano-95B-A7B-DFlash2`,
/// `NemoChonk-Nano-95B-A7B-Preview-DSpine-b8`) and any future Flash drafter identically.
#[derive(Clone, Debug, PartialEq)]
pub struct ExternalDrafterConfig {
    pub kind: DrafterKind,
    pub block_size: usize,
    pub num_layers: usize,
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub vocab_size: u64,
    pub num_attention_heads: u64,
    pub num_kv_heads: u64,
    pub head_dim: u64,
    pub mask_token_id: i32,
    pub sliding_window: u64,
    pub target_layer_ids: Vec<usize>,
    /// DSpine code bridge dimensions (`None` for DFlash2).
    pub code_size: Option<u64>,
    pub bridge_rank: Option<u64>,
}

impl ExternalDrafterConfig {
    /// Reads `<draft_dir>/config.json` and validates its geometry against `target`.
    pub fn from_dir(dir: &Path, target: &NemoChonkSpec) -> Result<Self, String> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("read drafter config {}: {e}", path.display()))?;
        Self::from_json(&text, target)
    }

    /// Parses a DFlash2 or DSpine `config.json` and validates compatibility against `target`.
    // TODO(rusty-bends-overhaul): every external drafter accepted matches target hidden_size,
    // vocab_size, has block_size >= 2, and taps only valid target layer indices.
    pub fn from_json(text: &str, target: &NemoChonkSpec) -> Result<Self, String> {
        let j = parse_json(text).map_err(|e| format!("external drafter config: {e}"))?;
        let dc = j
            .get("dflash_config")
            .ok_or_else(|| "external drafter config: missing dflash_config".to_string())?;
        let u64_at = |o: &JsonValue, key: &str| -> Result<u64, String> {
            o.get(key)
                .and_then(JsonValue::as_u64)
                .ok_or_else(|| format!("external drafter config: missing integer '{key}'"))
        };

        let is_dflash2 = dc.get("conv_group_size").is_some() || dc.get("selector_rank").is_some();
        let is_dspine = j.get("dspine_config").is_some()
            || dc.get("selected_prefix_code_bridge").is_some()
            || j.get("architectures")
                .and_then(JsonValue::as_array)
                .is_some_and(|a| {
                    a.iter()
                        .filter_map(JsonValue::as_str)
                        .any(|s| s.contains("DSpine"))
                });
        if is_dflash2 == is_dspine {
            return Err(
                "external drafter config: expected either DFlash2 (conv_group_size/selector_rank) \
                 or DSpine (dspine_config / selected_prefix_code_bridge)"
                    .into(),
            );
        }

        let block_size = dc
            .get("block_size")
            .or_else(|| j.get("block_size"))
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| "external drafter config: missing block_size".to_string())?
            as usize;
        if block_size < 2 {
            return Err(format!(
                "external drafter config: block_size must be >= 2, got {block_size}"
            ));
        }
        let kind = if is_dflash2 {
            DrafterKind::DFlash2 { block_size }
        } else {
            DrafterKind::DSpine { block_size }
        };

        let num_layers = u64_at(&j, "num_hidden_layers")? as usize;
        if num_layers == 0 {
            return Err("external drafter config: num_hidden_layers must be >= 1".into());
        }
        let hidden_size = u64_at(&j, "hidden_size")?;
        let intermediate_size = u64_at(&j, "intermediate_size")?;
        let vocab_size = u64_at(&j, "vocab_size")?;
        let num_attention_heads = u64_at(&j, "num_attention_heads")?;
        let num_kv_heads = u64_at(&j, "num_key_value_heads")?;
        let head_dim = j
            .get("head_dim")
            .and_then(JsonValue::as_u64)
            .unwrap_or_else(|| hidden_size.checked_div(num_attention_heads).unwrap_or(0));
        if num_attention_heads == 0
            || num_kv_heads == 0
            || !num_attention_heads.is_multiple_of(num_kv_heads)
            || head_dim == 0
        {
            return Err(format!(
                "external drafter config: invalid head geometry heads={num_attention_heads}, \
                 kv_heads={num_kv_heads}, head_dim={head_dim}"
            ));
        }

        let mask_token_id = dc
            .get("mask_token_id")
            .or_else(|| j.get("mask_token_id"))
            .and_then(JsonValue::as_i64)
            .ok_or_else(|| "external drafter config: missing mask_token_id".to_string())?
            as i32;
        let sliding_window = j
            .get("sliding_window")
            .and_then(JsonValue::as_u64)
            .unwrap_or(target.max_position_embeddings);
        let target_layer_ids: Vec<usize> = dc
            .get("target_layer_ids")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "external drafter config: missing dflash_config.target_layer_ids".to_string())?
            .iter()
            .filter_map(|v| v.as_u64().map(|x| x as usize))
            .collect();
        if target_layer_ids.is_empty() {
            return Err("external drafter config: target_layer_ids is empty".into());
        }

        // Validate against target NemoChonk checkpoint without hardcoding Nano or Flash dims.
        if hidden_size != target.dim {
            return Err(format!(
                "external drafter hidden_size {hidden_size} != target dim {}",
                target.dim
            ));
        }
        if vocab_size != target.vocab_size {
            return Err(format!(
                "external drafter vocab_size {vocab_size} != target vocab_size {}",
                target.vocab_size
            ));
        }
        let max_target_idx = target.n_sublayers.max(target.num_blocks);
        if let Some(&bad) = target_layer_ids.iter().find(|&&t| t >= max_target_idx) {
            return Err(format!(
                "external drafter tap layer {bad} out of range for target ({max_target_idx} layers)"
            ));
        }

        let (code_size, bridge_rank) = if let Some(ds) = j.get("dspine_config") {
            (
                ds.get("message_size").and_then(JsonValue::as_u64),
                ds.get("transfer_rank").and_then(JsonValue::as_u64),
            )
        } else if let Some(br) = dc.get("selected_prefix_code_bridge") {
            (
                br.get("code_size").and_then(JsonValue::as_u64),
                br.get("rank").and_then(JsonValue::as_u64),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            kind,
            block_size,
            num_layers,
            hidden_size,
            intermediate_size,
            vocab_size,
            num_attention_heads,
            num_kv_heads,
            head_dim,
            mask_token_id,
            sliding_window,
            target_layer_ids,
            code_size,
            bridge_rank,
        })
    }

    /// Estimates resident HBM bytes on card `N - 1` (weights + context K/V rings for `lanes`
    /// lanes + tap projection) directly from the parsed config dimensions.
    pub fn plan_bytes(&self, max_ctx: u64, lanes: usize) -> BoundaryBytes {
        let d = self.hidden_size;
        let inter = self.intermediate_size;
        let q_dim = self.num_attention_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let taps = self.target_layer_ids.len() as u64;

        // Tap fusion FC: (taps * d -> d) + norms, BF16 (2 B/param).
        let tap_fc_bytes = taps * d * d * 2 + d * 4;
        // Per drafter layer: Q/K/V/O + SwiGLU (gate/up/down) + bridge/conv overhead, BF16.
        let per_layer_attn = (q_dim + 2 * kv_dim) * d * 2 + q_dim * d * 2;
        let per_layer_mlp = 3 * d * inter * 2;
        let per_layer_extra = match (self.code_size, self.bridge_rank) {
            (Some(c), Some(r)) => (d * r + r * c) * 4,
            _ => d * 64,
        };
        let weights = tap_fc_bytes + (self.num_layers as u64) * (per_layer_attn + per_layer_mlp + per_layer_extra);

        // Per-lane context K/V ring bounded by sliding_window.min(max_ctx).
        let ctx_rows = self.sliding_window.min(max_ctx).saturating_add(self.block_size as u64);
        let state_per_lane = (self.num_layers as u64) * 2 * ctx_rows * kv_dim * 2;
        let scratch = (self.block_size as u64) * (d + q_dim + inter) * 4 * (lanes.max(1) as u64);
        BoundaryBytes {
            weights,
            state_per_lane,
            step_scratch: scratch,
            tile_scratch: scratch,
            ..Default::default()
        }
    }
}

/// Pure host-side lossless prompt lookup drafter built directly on Gaudium's shared
/// [`SuffixLookup`] (`engine::spec_lookup`).
pub struct PromptLookupDrafter {
    max_draft: usize,
    min_match: usize,
    vocab: i32,
    lanes: Vec<SuffixLookup>,
}

impl PromptLookupDrafter {
    pub fn new(lanes: usize, max_draft: usize, min_match: usize, vocab: i32) -> Result<Self, String> {
        if lanes == 0 {
            return Err("PromptLookupDrafter requires lanes >= 1".into());
        }
        Ok(Self {
            max_draft,
            min_match: min_match.max(SuffixLookup::GRAM),
            vocab,
            lanes: (0..lanes).map(|_| SuffixLookup::default()).collect(),
        })
    }
}

impl NemoDrafter for PromptLookupDrafter {
    fn kind(&self) -> DrafterKind {
        DrafterKind::PromptLookup { max_draft: self.max_draft }
    }

    fn plan_bytes(&self) -> BoundaryBytes {
        BoundaryBytes::default()
    }

    fn feed_prompt(&mut self, lane: usize, prompt_tokens: &[i32]) -> Result<(), String> {
        let lk = self
            .lanes
            .get_mut(lane)
            .ok_or_else(|| format!("prompt lookup invalid lane {lane}"))?;
        *lk = SuffixLookup::new(prompt_tokens);
        Ok(())
    }

    fn propose(&mut self, ctx: &DraftContext<'_>) -> Result<Vec<i32>, String> {
        let k = ctx.allowed_drafts(self.max_draft);
        if k == 0 {
            return Ok(Vec::new());
        }
        let lk = self
            .lanes
            .get(ctx.lane)
            .ok_or_else(|| format!("prompt lookup invalid lane {}", ctx.lane))?;
        let Some(mut cand) = lk.propose(k, self.min_match, self.vocab) else {
            return Ok(Vec::new());
        };
        if let Some(eos_at) = cand.iter().position(|t| ctx.eos_tokens.contains(t)) {
            cand.truncate(eos_at + 1);
        }
        Ok(cand)
    }

    fn commit(&mut self, lane: usize, committed_tokens: &[i32], _new_pos: u64) -> Result<(), String> {
        let lk = self
            .lanes
            .get_mut(lane)
            .ok_or_else(|| format!("prompt lookup invalid lane {lane}"))?;
        for &tok in committed_tokens {
            lk.push(tok);
        }
        Ok(())
    }

    fn reset_lane(&mut self, lane: usize) -> Result<(), String> {
        let lk = self
            .lanes
            .get_mut(lane)
            .ok_or_else(|| format!("prompt lookup invalid lane {lane}"))?;
        *lk = SuffixLookup::default();
        Ok(())
    }
}

/// Which source generated the most recent draft block for a lane inside [`AdaptiveDrafter`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DraftSource {
    #[default]
    None,
    PromptLookup,
    NeuralDrafter,
}

/// Measured-speed adaptive draft-depth controller (`0..=max_depth`).
///
/// Tracks per-depth EMA cycle latency (`ms_by_k[d]`) and per-lane censored geometric single-step
/// acceptance probability (`q_ema`, updated via `accepted / min(accepted + 1, drafted)`). Within
/// 2–3 steps of poor acceptance (such as a high-entropy prompt at `T = 1.0`), picks
/// `argmax_{d in 0..=max_k} E[tokens(d)] / est_ms(d)` (requiring a >= 3% win over `K = 0`) and
/// steps down to fewer drafts or `K = 0` so speculation is never clearly slower than `K = 0`.
/// When paused below `max_depth`, probes one depth higher every `probe_interval` steps (default 8)
/// so low-entropy stretches recover full draft depth automatically.
#[derive(Clone, Debug)]
pub struct AdaptiveDepthController {
    max_depth: usize,
    ms_ema: Vec<Option<f64>>,
    q_ema: f64,
    obs_count: u64,
    current_depth: usize,
    steps_since_probe: u32,
    base_probe_interval: u32,
    probe_interval: u32,
    last_was_probe: bool,
    fallback_events: u64,
    probe_events: u64,
}

impl AdaptiveDepthController {
    pub const DEFAULT_PROBE_INTERVAL: u32 = 8;
    pub const MAX_PROBE_INTERVAL: u32 = 32;

    pub fn new(max_depth: usize) -> Self {
        Self {
            max_depth,
            ms_ema: vec![None; max_depth + 1],
            q_ema: 0.75,
            obs_count: 0,
            current_depth: max_depth,
            steps_since_probe: 0,
            base_probe_interval: Self::DEFAULT_PROBE_INTERVAL,
            probe_interval: Self::DEFAULT_PROBE_INTERVAL,
            last_was_probe: false,
            fallback_events: 0,
            probe_events: 0,
        }
    }

    pub fn with_probe_interval(mut self, interval: u32) -> Self {
        let base = interval.max(1);
        self.base_probe_interval = base;
        self.probe_interval = base;
        self
    }

    /// Seeds hardware cycle-time measurements from another lane / prior steps on the same cluster.
    pub fn seed_ms_table(&mut self, shared_ms: &[Option<f64>]) {
        for (dst, &src) in self.ms_ema.iter_mut().zip(shared_ms.iter()) {
            if src.is_some() {
                *dst = src;
            }
        }
    }

    pub fn ms_table(&self) -> &[Option<f64>] {
        &self.ms_ema
    }

    pub fn current_depth(&self) -> usize {
        self.current_depth
    }

    pub fn q_ema(&self) -> f64 {
        self.q_ema
    }

    pub fn fallback_events(&self) -> u64 {
        self.fallback_events
    }

    pub fn probe_events(&self) -> u64 {
        self.probe_events
    }

    pub fn reset_lane(&mut self) {
        // Keep learned hardware `ms_ema` across requests on the same card cluster; reset only
        // per-request acceptance state.
        self.q_ema = 0.75;
        self.obs_count = 0;
        self.current_depth = self.max_depth;
        self.steps_since_probe = 0;
        self.probe_interval = self.base_probe_interval;
        self.last_was_probe = false;
    }

    /// Expected emitted tokens per launch at draft depth `d` under geometric acceptance `q`.
    #[inline]
    pub fn expected_tokens(d: usize, q: f64) -> f64 {
        let q = q.clamp(0.0, 1.0);
        let mut sum = 1.0;
        let mut p = q;
        for _ in 0..d {
            sum += p;
            p *= q;
        }
        sum
    }

    /// Estimated cycle latency (ms) at depth `d`, using exact measured EMA when available and
    /// linear interpolation/extrapolation from measured depths otherwise.
    pub fn est_ms(&self, d: usize) -> f64 {
        if let Some(Some(ms)) = self.ms_ema.get(d) {
            return ms.max(1e-3);
        }
        const DEFAULT_SLOPE_RATIO: f64 = 0.42;
        if let Some(Some(ms0)) = self.ms_ema.first() {
            // Find any measured k > 0 to fit real hardware slope `ms(k) - ms(0)`.
            if let Some((k, msk)) = self
                .ms_ema
                .iter()
                .enumerate()
                .skip(1)
                .filter_map(|(k, v)| v.map(|ms| (k, ms)))
                .min_by_key(|&(k, _)| k.abs_diff(d))
            {
                let slope = ((msk - ms0) / k as f64).max(0.0);
                return (ms0 + slope * d as f64).max(1e-3);
            }
            return (ms0 * (1.0 + DEFAULT_SLOPE_RATIO * d as f64)).max(1e-3);
        }
        if let Some((k, msk)) = self
            .ms_ema
            .iter()
            .enumerate()
            .skip(1)
            .filter_map(|(k, v)| v.map(|ms| (k, ms)))
            .min_by_key(|&(k, _)| k.abs_diff(d))
        {
            let est_ms0 = msk / (1.0 + DEFAULT_SLOPE_RATIO * k as f64);
            return (est_ms0 * (1.0 + DEFAULT_SLOPE_RATIO * d as f64)).max(1e-3);
        }
        1.0 + DEFAULT_SLOPE_RATIO * d as f64
    }

    /// Returns the draft depth (`0..=max_allowed`) to propose for the next decode step.
    pub fn next_depth(&mut self, max_allowed: usize) -> usize {
        let cap = self.max_depth.min(max_allowed);
        if cap == 0 {
            self.last_was_probe = false;
            return 0;
        }
        if self.current_depth < cap {
            self.steps_since_probe = self.steps_since_probe.saturating_add(1);
            if self.steps_since_probe >= self.probe_interval {
                self.steps_since_probe = 0;
                self.probe_events = self.probe_events.saturating_add(1);
                self.last_was_probe = true;
                return (self.current_depth + 1).min(cap);
            }
        }
        self.last_was_probe = false;
        self.current_depth.min(cap)
    }

    /// Updates measured cycle latency and acceptance EMA after one verify cycle and re-selects
    /// the highest-throughput draft depth (`0..=max_depth`).
    pub fn observe(
        &mut self,
        drafted: usize,
        accepted: usize,
        cycle_ms: f64,
        clipped_by_limit: bool,
    ) {
        if cycle_ms.is_finite() && cycle_ms > 0.0 && drafted < self.ms_ema.len() {
            self.ms_ema[drafted] = Some(match self.ms_ema[drafted] {
                None => cycle_ms,
                Some(prev) => {
                    // Guard against one-off host CPU load spikes or cache-miss outliers poisoning
                    // the learned hardware latency table.
                    let clamped = if cycle_ms > prev * 3.0 { prev * 1.5 } else { cycle_ms };
                    prev * 0.70 + clamped * 0.30
                }
            });
        }
        if drafted > 0 && !clipped_by_limit {
            let trials = (accepted + 1).min(drafted) as f64;
            let sample_q = (accepted as f64 / trials).clamp(0.0, 1.0);
            let alpha = if self.obs_count < 3 { 0.55 } else { 0.35 };
            self.q_ema = (1.0 - alpha) * self.q_ema + alpha * sample_q;
            self.obs_count = self.obs_count.saturating_add(1);
        }
        let was_probe = std::mem::take(&mut self.last_was_probe);
        if self.obs_count >= 2 {
            let tps0 = 1.0 / self.est_ms(0);
            // Require >= 3% measured gain over K=0 so ties / noisy prompts stay on K=0.
            let mut best_tps = tps0 * 1.03;
            let mut best_d = 0usize;
            for d in 1..=self.max_depth {
                let tps = Self::expected_tokens(d, self.q_ema) / self.est_ms(d);
                if tps > best_tps {
                    best_tps = tps;
                    best_d = d;
                }
            }
            let prev_depth = self.current_depth;
            if best_d < prev_depth {
                self.fallback_events = self.fallback_events.saturating_add(1);
            }
            if was_probe {
                if best_d > prev_depth {
                    self.probe_interval = self.base_probe_interval;
                } else {
                    let cap = Self::MAX_PROBE_INTERVAL.max(self.base_probe_interval);
                    self.probe_interval = self.probe_interval.saturating_mul(2).min(cap);
                }
            }
            self.current_depth = best_d;
            if best_d == self.max_depth {
                self.steps_since_probe = 0;
                self.probe_interval = self.base_probe_interval;
            }
        }
    }
}

#[derive(Clone, Debug)]
struct LaneLookupState {
    lookup: SuffixLookup,
    last_source: DraftSource,
    cooldown_steps: u8,
    miss_streak: u8,
    depth_ctrl: AdaptiveDepthController,
}

impl LaneLookupState {
    fn new(max_depth: usize) -> Self {
        Self {
            lookup: SuffixLookup::default(),
            last_source: DraftSource::None,
            cooldown_steps: 0,
            miss_streak: 0,
            depth_ctrl: AdaptiveDepthController::new(max_depth),
        }
    }
}

/// Telemetry counters for [`AdaptiveDrafter`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdaptiveDraftStats {
    pub lookup_steps: u64,
    pub lookup_drafted: u64,
    pub lookup_accepted: u64,
    pub neural_steps: u64,
    pub neural_drafted: u64,
    pub neural_accepted: u64,
    pub depth_fallbacks: u64,
    pub depth_probes: u64,
}

/// Combines Gaudium's lossless [`SuffixLookup`] prompt lookup with any [`NemoDrafter`]
/// (built-in 3-deep MTP, DSpine, or DFlash2), choosing per step like Gaudium's other models:
/// - On a repeating suffix (`match_len >= min_match` and not in cooldown), prompt lookup
///   proposes drafts immediately and skips invoking the neural drafter (`0` card draft latency).
/// - Otherwise the neural drafter proposes its block.
/// - If prompt lookup yields 2 consecutive poor steps (`accepted * 2 < drafted`), it enters a
///   short cooldown (`4` steps) so non-repeating text stays on the neural drafter.
/// - Every token is still verified by [`verify_draft_block`], guaranteeing exact `K = 0` output
///   under both greedy and seeded sampling.
pub struct AdaptiveDrafter<D: NemoDrafter> {
    inner: D,
    vocab: i32,
    lookup_min: Option<usize>,
    lanes: Vec<LaneLookupState>,
    stats: AdaptiveDraftStats,
}

impl<D: NemoDrafter> AdaptiveDrafter<D> {
    /// Creates an adaptive drafter respecting `GAUDIUM_DIRECT_PROMPT_LOOKUP` (`prompt_lookup_min()`).
    pub fn new(inner: D, lanes: usize, vocab: i32) -> Result<Self, String> {
        Self::with_lookup_min(inner, lanes, vocab, prompt_lookup_min())
    }

    /// Explicit `lookup_min` (`None` disables prompt lookup; `Some(n)` enables at `>= n.max(4)`).
    pub fn with_lookup_min(
        inner: D,
        lanes: usize,
        vocab: i32,
        lookup_min: Option<usize>,
    ) -> Result<Self, String> {
        if lanes == 0 {
            return Err("AdaptiveDrafter requires lanes >= 1".into());
        }
        let max_depth = inner.kind().max_draft_k();
        Ok(Self {
            inner,
            vocab,
            lookup_min: lookup_min.map(|n| n.max(SuffixLookup::GRAM)),
            lanes: (0..lanes).map(|_| LaneLookupState::new(max_depth)).collect(),
            stats: AdaptiveDraftStats::default(),
        })
    }

    pub fn stats(&self) -> AdaptiveDraftStats {
        let mut s = self.stats;
        s.depth_fallbacks = self.lanes.iter().map(|l| l.depth_ctrl.fallback_events()).sum();
        s.depth_probes = self.lanes.iter().map(|l| l.depth_ctrl.probe_events()).sum();
        s
    }

    pub fn active_depth(&self, lane: usize) -> usize {
        self.lanes.get(lane).map_or(0, |l| l.depth_ctrl.current_depth())
    }

    /// Reports verification outcome together with measured cycle time (ms) so the neural draft
    /// depth adapts automatically to real throughput vs `K = 0`.
    pub fn observe_verify_timed(
        &mut self,
        lane: usize,
        drafted: usize,
        accepted: usize,
        cycle_ms: f64,
        clipped_by_limit: bool,
    ) {
        if let Some(st) = self.lanes.get_mut(lane) {
            match st.last_source {
                DraftSource::PromptLookup => {
                    self.stats.lookup_drafted += drafted as u64;
                    self.stats.lookup_accepted += accepted as u64;
                    if drafted > 0 && accepted * 2 < drafted {
                        st.miss_streak = st.miss_streak.saturating_add(1);
                        if st.miss_streak >= 2 {
                            st.cooldown_steps = 4;
                            st.miss_streak = 0;
                        }
                    } else {
                        st.miss_streak = 0;
                    }
                }
                DraftSource::NeuralDrafter => {
                    self.stats.neural_drafted += drafted as u64;
                    self.stats.neural_accepted += accepted as u64;
                    st.depth_ctrl
                        .observe(drafted, accepted, cycle_ms, clipped_by_limit);
                }
                DraftSource::None => {
                    if drafted == 0 && cycle_ms > 0.0 {
                        st.depth_ctrl.observe(0, 0, cycle_ms, clipped_by_limit);
                    }
                }
            }
            st.last_source = DraftSource::None;
        }
        self.inner.observe_verify(lane, drafted, accepted);
    }

    pub fn inner(&self) -> &D {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut D {
        &mut self.inner
    }
}

impl<D: NemoDrafter> NemoDrafter for AdaptiveDrafter<D> {
    fn kind(&self) -> DrafterKind {
        self.inner.kind()
    }

    fn plan_bytes(&self) -> BoundaryBytes {
        self.inner.plan_bytes()
    }

    fn feed_prompt(&mut self, lane: usize, prompt_tokens: &[i32]) -> Result<(), String> {
        let st = self
            .lanes
            .get_mut(lane)
            .ok_or_else(|| format!("AdaptiveDrafter invalid lane {lane}"))?;
        st.lookup = SuffixLookup::new(prompt_tokens);
        st.last_source = DraftSource::None;
        st.cooldown_steps = 0;
        st.miss_streak = 0;
        st.depth_ctrl.reset_lane();
        self.inner.feed_prompt(lane, prompt_tokens)
    }

    fn propose(&mut self, ctx: &DraftContext<'_>) -> Result<Vec<i32>, String> {
        let max_k = ctx.allowed_drafts(self.inner.kind().max_draft_k().max(DEFAULT_MTP_DEPTH));
        let st = self
            .lanes
            .get_mut(ctx.lane)
            .ok_or_else(|| format!("AdaptiveDrafter invalid lane {}", ctx.lane))?;

        if max_k > 0 {
            if let Some(min_match) = self.lookup_min {
                if st.cooldown_steps > 0 {
                    st.cooldown_steps -= 1;
                } else if let Some(mut cand) = st.lookup.propose(max_k, min_match, self.vocab) {
                    if let Some(eos_at) = cand.iter().position(|t| ctx.eos_tokens.contains(t)) {
                        cand.truncate(eos_at + 1);
                    }
                    if !cand.is_empty() {
                        st.last_source = DraftSource::PromptLookup;
                        self.stats.lookup_steps += 1;
                        return Ok(cand);
                    }
                }
            }
        }

        let neural_cap = ctx.allowed_drafts(self.inner.kind().max_draft_k());
        let chosen_k = st.depth_ctrl.next_depth(neural_cap);
        if chosen_k == 0 {
            st.last_source = DraftSource::None;
            return Ok(Vec::new());
        }
        let mut drafts = self.inner.propose(ctx)?;
        if drafts.len() > chosen_k {
            drafts.truncate(chosen_k);
        }
        st.last_source = if drafts.is_empty() {
            DraftSource::None
        } else {
            self.stats.neural_steps += 1;
            DraftSource::NeuralDrafter
        };
        Ok(drafts)
    }

    fn observe_verify(&mut self, lane: usize, drafted: usize, accepted: usize) {
        self.observe_verify_timed(lane, drafted, accepted, 0.0, false);
    }

    fn commit(&mut self, lane: usize, committed_tokens: &[i32], new_pos: u64) -> Result<(), String> {
        let st = self
            .lanes
            .get_mut(lane)
            .ok_or_else(|| format!("AdaptiveDrafter invalid lane {lane}"))?;
        for &tok in committed_tokens {
            st.lookup.push(tok);
        }
        self.inner.commit(lane, committed_tokens, new_pos)
    }

    fn reset_lane(&mut self, lane: usize) -> Result<(), String> {
        let st = self
            .lanes
            .get_mut(lane)
            .ok_or_else(|| format!("AdaptiveDrafter invalid lane {lane}"))?;
        st.lookup = SuffixLookup::default();
        st.last_source = DraftSource::None;
        st.cooldown_steps = 0;
        st.miss_streak = 0;
        st.depth_ctrl.reset_lane();
        self.inner.reset_lane(lane)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic stateful target language model for verifying strict K=0 == drafted equivalence.
    struct ToyTarget {
        /// Deterministic sequence generated from (pos, prev_token) when state is consistent.
        eos: i32,
        pos: u64,
        history: Vec<i32>,
    }

    impl ToyTarget {
        fn new(eos: i32) -> Self {
            Self { eos, pos: 0, history: Vec::new() }
        }

        fn next_token(pos: u64, prev: i32, eos: i32) -> i32 {
            // Deterministic hash-like rule; hits EOS at pos == 25.
            if pos == 25 {
                return eos;
            }
            ((pos as i32).wrapping_mul(17).wrapping_add(prev.wrapping_mul(31)) & 0x7fff) + 1
        }

        fn step_rows(&mut self, tokens: &[i32]) -> Vec<i32> {
            let mut picks = Vec::with_capacity(tokens.len());
            for &t in tokens {
                self.history.push(t);
                let p = Self::next_token(self.pos, t, self.eos);
                self.pos += 1;
                picks.push(p);
            }
            picks
        }

        fn rollback(&mut self, new_pos: u64) {
            self.pos = new_pos;
            self.history.truncate(new_pos as usize);
        }
    }

    struct ToyMtpRunner {
        /// Pattern controlling whether draft step `s` matches the true target (`true`) or diverges (`false`).
        match_pattern: Vec<bool>,
        eos: i32,
        calls: usize,
        cursors: Vec<u64>,
    }

    impl MtpBlockRunner for ToyMtpRunner {
        fn step_mtp(&mut self, _lane: usize, pos: u64, prev_token: i32) -> Result<i32, String> {
            let exact = ToyTarget::next_token(pos, prev_token, self.eos);
            let want_match = self.match_pattern[self.calls % self.match_pattern.len()];
            self.calls += 1;
            Ok(if want_match { exact } else { exact.wrapping_add(7) })
        }
        fn set_cursor(&mut self, lane: usize, pos: u64) -> Result<(), String> {
            self.cursors[lane] = pos;
            Ok(())
        }
        fn reset_lane(&mut self, lane: usize) -> Result<(), String> {
            self.cursors[lane] = 0;
            Ok(())
        }
    }

    /// Generic external block drafter mock (DSpine / DFlash2) proving slot generality.
    struct ToyBlockDrafter {
        kind: DrafterKind,
        eos: i32,
        always_match: bool,
    }

    impl NemoDrafter for ToyBlockDrafter {
        fn kind(&self) -> DrafterKind {
            self.kind
        }
        fn plan_bytes(&self) -> BoundaryBytes {
            BoundaryBytes { weights: 1 << 30, ..Default::default() }
        }
        fn propose(&mut self, ctx: &DraftContext<'_>) -> Result<Vec<i32>, String> {
            let k = ctx.allowed_drafts(self.kind.max_draft_k());
            let mut out = Vec::with_capacity(k);
            let mut prev = ctx.anchor_token;
            let mut pos = ctx.anchor_pos;
            for i in 0..k {
                let exact = ToyTarget::next_token(pos, prev, self.eos);
                let tok = if self.always_match || i % 2 == 0 { exact } else { exact + 3 };
                out.push(tok);
                prev = tok;
                pos += 1;
            }
            Ok(out)
        }
        fn commit(&mut self, _lane: usize, _committed: &[i32], _new_pos: u64) -> Result<(), String> {
            Ok(())
        }
        fn reset_lane(&mut self, _lane: usize) -> Result<(), String> {
            Ok(())
        }
    }

    fn run_generation(
        drafter: &mut dyn NemoDrafter,
        first_token: i32,
        max_tokens: usize,
        max_ctx: u64,
        eos: i32,
    ) -> (Vec<i32>, usize, usize) {
        let mut target = ToyTarget::new(eos);
        let mut emitted = Vec::new();
        let mut anchor = first_token;
        let mut total_drafted = 0usize;
        let mut total_accepted = 0usize;
        drafter.reset_lane(0).unwrap();

        while emitted.len() < max_tokens {
            let rem = max_tokens - emitted.len();
            let rem_ctx = max_ctx.saturating_sub(target.pos + 1);
            let ctx = DraftContext {
                lane: 0,
                anchor_pos: target.pos,
                anchor_token: anchor,
                remaining_tokens: rem,
                remaining_ctx: rem_ctx,
                eos_tokens: &[eos],
            };
            let drafts = drafter.propose(&ctx).unwrap();
            let mut verify_in = Vec::with_capacity(1 + drafts.len());
            verify_in.push(anchor);
            verify_in.extend_from_slice(&drafts);

            let start_pos = target.pos;
            let picks = target.step_rows(&verify_in);
            let outcome = verify_draft_block(start_pos, &drafts, &picks, &[eos], rem).unwrap();
            if outcome.needs_rollback {
                target.rollback(outcome.new_pos);
            }
            drafter.commit(0, &outcome.committed, outcome.new_pos).unwrap();
            total_drafted += outcome.drafted;
            total_accepted += outcome.accepted;
            anchor = *outcome.committed.last().unwrap();
            emitted.extend_from_slice(&outcome.committed);
            if outcome.hit_eos {
                break;
            }
        }
        (emitted, total_drafted, total_accepted)
    }

    #[test]
    fn mtp_3deep_and_generic_dspine_dflash2_match_k0_token_for_token() {
        let eos = 99_999;
        for max_tokens in [1, 4, 15, 40] {
            let (k0, d0, a0) = run_generation(&mut NullDrafter, 42, max_tokens, 128, eos);
            assert_eq!((d0, a0), (0, 0));

            // Built-in 3-deep MTP: 100% match, 0% match, and mixed partial acceptance!
            for pattern in [vec![true], vec![false], vec![true, false, true], vec![true, true, false]] {
                let runner = ToyMtpRunner { match_pattern: pattern.clone(), eos, calls: 0, cursors: vec![0] };
                let mut mtp = BuiltInMtpDrafter::new(DEFAULT_MTP_DEPTH, 1, BoundaryBytes::default(), runner).unwrap();
                let (got, drafted, accepted) = run_generation(&mut mtp, 42, max_tokens, 128, eos);
                assert_eq!(got, k0, "MTP pattern {pattern:?} max_tokens={max_tokens} diverged from K=0");
                if pattern == vec![true] && max_tokens > 4 {
                    assert!(accepted > 0 && accepted == drafted);
                }
            }

            // Generic slot: DSpine (b8 -> K=7) and DFlash2 (b16 -> K=15) both match K=0 identically.
            for (kind, always_match) in [
                (DrafterKind::DSpine { block_size: 8 }, true),
                (DrafterKind::DSpine { block_size: 8 }, false),
                (DrafterKind::DFlash2 { block_size: 16 }, true),
                (DrafterKind::DFlash2 { block_size: 16 }, false),
            ] {
                let mut d = ToyBlockDrafter { kind, eos, always_match };
                let (got, _, _) = run_generation(&mut d, 42, max_tokens, 128, eos);
                assert_eq!(got, k0, "{kind:?} always_match={always_match} diverged from K=0");
            }
        }
    }

    /// Deterministic seeded target: samples from a pseudo-distribution keyed strictly by
    /// `(seed, pos, history_hash)`, modeling seeded sampling where identical prefix + seed
    /// yields the identical sampled token under both K=0 and verified speculation.
    struct SeededTarget {
        seed: u64,
        eos: i32,
        pos: u64,
        history: Vec<i32>,
    }

    impl SeededTarget {
        fn new(seed: u64, prompt: &[i32], eos: i32) -> Self {
            Self { seed, eos, pos: prompt.len() as u64, history: prompt.to_vec() }
        }

        fn sample_at(&self, pos: u64, prefix: &[i32]) -> i32 {
            // Repeating span when the tail matches a known prompt pattern, plus seeded choice.
            if pos == 60 {
                return self.eos;
            }
            let tail = prefix.len();
            if tail >= 6 && prefix[tail - 6..tail] == [10, 11, 12, 13, 14, 15] {
                return 16;
            }
            if tail >= 6 && prefix[tail - 6..tail] == [11, 12, 13, 14, 15, 16] {
                return 17;
            }
            if tail >= 6 && prefix[tail - 6..tail] == [12, 13, 14, 15, 16, 17] {
                return 18;
            }
            let mut h = self.seed ^ pos.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            for &t in prefix.iter().rev().take(8) {
                h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ (t as u64);
            }
            ((h >> 17) as i32 & 0x3f) + 10
        }

        fn step_rows(&mut self, tokens: &[i32]) -> Vec<i32> {
            let mut picks = Vec::with_capacity(tokens.len());
            for &t in tokens {
                self.history.push(t);
                let p = self.sample_at(self.pos, &self.history);
                self.pos += 1;
                picks.push(p);
            }
            picks
        }

        fn rollback(&mut self, new_pos: u64) {
            self.pos = new_pos;
            self.history.truncate(new_pos as usize);
        }
    }

    #[test]
    fn adaptive_mtp_and_prompt_lookup_match_k0_under_seeded_sampling() {
        let eos = 99_999;
        // Prompt contains the exact repeating pattern [10..=18] earlier so prompt lookup fires!
        let prompt = vec![1, 2, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 10, 11, 12, 13, 14];
        let seed = 0xdead_beef_cafe_1234;

        let run_seeded = |drafter: &mut dyn NemoDrafter| -> Vec<i32> {
            let mut target = SeededTarget::new(seed, &prompt, eos);
            drafter.reset_lane(0).unwrap();
            drafter.feed_prompt(0, &prompt).unwrap();
            let mut emitted = Vec::new();
            let mut anchor = 15i32; // completes [10,11,12,13,14,15] -> lookup predicts [16,17,18]
            drafter.commit(0, &[anchor], target.pos).unwrap();
            emitted.push(anchor);
            while emitted.len() < 32 {
                let rem = 32 - emitted.len();
                let ctx = DraftContext {
                    lane: 0,
                    anchor_pos: target.pos,
                    anchor_token: anchor,
                    remaining_tokens: rem,
                    remaining_ctx: 256u64.saturating_sub(target.pos + 1),
                    eos_tokens: &[eos],
                };
                let drafts = drafter.propose(&ctx).unwrap();
                let mut verify_in = Vec::with_capacity(1 + drafts.len());
                verify_in.push(anchor);
                verify_in.extend_from_slice(&drafts);
                let start_pos = target.pos;
                let picks = target.step_rows(&verify_in);
                let outcome = verify_draft_block(start_pos, &drafts, &picks, &[eos], rem).unwrap();
                if outcome.needs_rollback {
                    target.rollback(outcome.new_pos);
                }
                drafter.observe_verify(0, outcome.drafted, outcome.accepted);
                drafter.commit(0, &outcome.committed, outcome.new_pos).unwrap();
                anchor = *outcome.committed.last().unwrap();
                emitted.extend_from_slice(&outcome.committed);
                if outcome.hit_eos {
                    break;
                }
            }
            emitted
        };

        let k0 = run_seeded(&mut NullDrafter);
        let mut pure_lookup = PromptLookupDrafter::new(1, 3, 5, 131_072).unwrap();
        assert_eq!(run_seeded(&mut pure_lookup), k0);

        let runner = ToyMtpRunner { match_pattern: vec![true, false, true], eos, calls: 0, cursors: vec![0] };
        let mtp = BuiltInMtpDrafter::new(DEFAULT_MTP_DEPTH, 1, BoundaryBytes::default(), runner).unwrap();
        let mut adaptive = AdaptiveDrafter::with_lookup_min(mtp, 1, 131_072, Some(5)).unwrap();
        let got = run_seeded(&mut adaptive);
        assert_eq!(got, k0, "AdaptiveDrafter (MTP + prompt lookup) must match K=0 token for token");
        assert!(adaptive.stats().lookup_steps >= 1, "expected prompt lookup to fire on repeating span");
        assert!(adaptive.stats().lookup_accepted >= 3, "expected repeating suffix tokens accepted via lookup");
        assert!(adaptive.stats().neural_steps >= 1, "expected MTP to handle non-repeating steps");
    }

    #[test]
    fn external_drafter_config_parses_nano_and_flash_dflash2_and_dspine_generically() {
        let nano = crate::engine::nemochonk::spec::tests::nano_spec_for_tests();
        let flash = crate::engine::nemochonk::spec::tests::flash_spec_for_tests();

        let nano_dflash2_json = r#"{
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 3072,
            "intermediate_size": 12288,
            "vocab_size": 262144,
            "num_hidden_layers": 5,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "sliding_window": 4096,
            "dflash_config": {
                "block_size": 16,
                "mask_token_id": 999,
                "conv_group_size": 16,
                "conv_kernel_size": 4,
                "selector_rank": 256,
                "selector_top_k": 32,
                "tap_mode": "block_readout",
                "target_layer_ids": [0, 10, 19, 29, 39]
            }
        }"#;
        let df = ExternalDrafterConfig::from_json(nano_dflash2_json, &nano).unwrap();
        assert_eq!(df.kind, DrafterKind::DFlash2 { block_size: 16 });
        assert_eq!(df.kind.max_draft_k(), 15);
        assert_eq!(df.target_layer_ids, vec![0, 10, 19, 29, 39]);
        assert!(df.plan_bytes(1_048_576, 1).weights > 0);
        // Same Nano drafter MUST be refused for Flash (width mismatch)!
        assert!(ExternalDrafterConfig::from_json(nano_dflash2_json, &flash).unwrap_err().contains("hidden_size"));

        // Exact schema of chaples55/NemoChonk-Nano-95B-A7B-Preview-DSpine-b8 (`dspine_config`).
        let nano_dspine_json = r#"{
            "architectures": ["DSpineDraftModel"],
            "block_size": 8,
            "hidden_size": 3072,
            "intermediate_size": 9216,
            "vocab_size": 262144,
            "num_hidden_layers": 5,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "sliding_window": null,
            "dflash_config": {
                "mask_token_id": 11,
                "target_layer_ids": [4, 12, 20, 28, 36]
            },
            "dspine_config": {
                "transfer_rank": 768,
                "message_size": 384,
                "top_k": 16
            }
        }"#;
        let ds_nano = ExternalDrafterConfig::from_json(nano_dspine_json, &nano).unwrap();
        assert_eq!(ds_nano.kind, DrafterKind::DSpine { block_size: 8 });
        assert_eq!(ds_nano.kind.max_draft_k(), 7);
        assert_eq!((ds_nano.code_size, ds_nano.bridge_rank), (Some(384), Some(768)));

        // Hypothetical future Flash DSpine-b8 loads with zero hardcoded Flash sizes!
        let flash_dspine_json = r#"{
            "architectures": ["DSpineDraftModel"],
            "block_size": 8,
            "hidden_size": 5632,
            "intermediate_size": 14336,
            "vocab_size": 262144,
            "num_hidden_layers": 6,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "sliding_window": 8192,
            "dflash_config": {
                "mask_token_id": 11,
                "selected_prefix_code_bridge": { "code_size": 1024, "rank": 256 },
                "target_layer_ids": [2, 14, 26, 38, 50]
            }
        }"#;
        let ds = ExternalDrafterConfig::from_json(flash_dspine_json, &flash).unwrap();
        assert_eq!(ds.kind, DrafterKind::DSpine { block_size: 8 });
        assert_eq!(ds.kind.max_draft_k(), 7);
        assert_eq!(ds.code_size, Some(1024));
        assert!(ds.plan_bytes(1_048_576, 4).state_per_lane > 0);
    }

    #[test]
    fn adaptive_depth_controller_falls_back_on_high_entropy_and_recovers_on_easy_text() {
        // Real Flash-422B measured cycle times (ms): K=0 48.0, MTP-1 75.8, MTP-2 94.5, MTP-3 117.0.
        let mut ctrl = AdaptiveDepthController::new(3).with_probe_interval(4);
        assert_eq!(ctrl.next_depth(3), 3);

        // Two poor high-entropy steps (0/3, 1/3 at 117 ms) -> MUST fall back to K=0 within 2 steps!
        ctrl.observe(3, 0, 117.0, false);
        ctrl.observe(3, 1, 117.0, false);
        assert_eq!(ctrl.current_depth(), 0, "high-entropy T=1.0 must drop to K=0 cleanly");
        assert!(ctrl.fallback_events() >= 1);

        // During K=0 stretch it stays at 0 for 3 steps, then probes d=1 on step 4!
        assert_eq!(ctrl.next_depth(3), 0);
        ctrl.observe(0, 0, 48.0, false);
        assert_eq!(ctrl.next_depth(3), 0);
        ctrl.observe(0, 0, 48.0, false);
        assert_eq!(ctrl.next_depth(3), 0);
        ctrl.observe(0, 0, 48.0, false);
        assert_eq!(ctrl.next_depth(3), 1, "periodic recovery probe must fire");
        assert_eq!(ctrl.probe_events(), 1);

        // Now text turns low-entropy (100% acceptance): controller ramps right back up to d=3!
        ctrl.observe(1, 1, 75.8, false);
        ctrl.observe(2, 2, 94.5, false);
        ctrl.observe(3, 3, 107.1, false);
        assert_eq!(ctrl.current_depth(), 3, "easy text must recover full MTP-3 depth");
    }

    #[test]
    fn adaptive_depth_controller_picks_intermediate_depth_when_optimal() {
        // Medium acceptance (~0.68): with Flash times [48, 75.8, 94.5, 117.0],
        // d=0: 20.8, d=1: 22.1, d=2: 22.6, d=3: 21.0 tok/s -> picks d=2 over d=3 and K=0!
        let mut ctrl = AdaptiveDepthController::new(3);
        ctrl.seed_ms_table(&[Some(48.0), Some(75.8), Some(94.5), Some(117.0)]);
        for _ in 0..8 {
            ctrl.observe(3, 2, 117.0, false); // trials = 3 -> sample_q = 2/3 = 0.667
        }
        assert!(
            matches!(ctrl.current_depth(), 1 | 2),
            "medium acceptance should pick optimal intermediate depth, got {}",
            ctrl.current_depth()
        );
    }

    #[test]
    fn adaptive_depth_controller_backs_off_probes_on_sustained_high_entropy() {
        let mut ctrl = AdaptiveDepthController::new(3).with_probe_interval(4);
        ctrl.seed_ms_table(&[Some(48.0), Some(75.8), Some(94.5), Some(117.0)]);
        // Drop to K=0 on sustained 0% acceptance.
        ctrl.observe(3, 0, 117.0, false);
        ctrl.observe(3, 0, 117.0, false);
        assert_eq!(ctrl.current_depth(), 0);

        // Probe #1 fires after 4 steps, fails (0/1) -> backs off to interval 8!
        for _ in 0..3 {
            assert_eq!(ctrl.next_depth(3), 0);
            ctrl.observe(0, 0, 48.0, false);
        }
        assert_eq!(ctrl.next_depth(3), 1);
        ctrl.observe(1, 0, 75.8, false);
        assert_eq!(ctrl.current_depth(), 0);
        assert_eq!(ctrl.probe_interval, 8);

        // Probe #2 fires after 8 steps, fails (0/1) -> backs off to interval 16!
        for _ in 0..7 {
            assert_eq!(ctrl.next_depth(3), 0);
            ctrl.observe(0, 0, 48.0, false);
        }
        assert_eq!(ctrl.next_depth(3), 1);
        ctrl.observe(1, 0, 75.8, false);
        assert_eq!(ctrl.probe_interval, 16);

        // Also verify outlier host-load spike does not poison ms_ema[0].
        ctrl.observe(0, 0, 500.0, false);
        assert!(ctrl.est_ms(0) < 60.0, "outlier spike must be clamped, got {}", ctrl.est_ms(0));
    }
}
